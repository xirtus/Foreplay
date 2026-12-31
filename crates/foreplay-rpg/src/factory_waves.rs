//! Factory Automation, Power Grid, Tech Research, Horde Wave Director & Scorestreaks
//! (`foreplay-rpg::factory_waves`).
//!
//! Synthesizes the Hyper Gamedev Suite subsystems discovered across
//! `Tags_FactoryResearch.ini`, `Tags_WaveSystem.ini`, and `Tags_Scorestreaks.ini`:
//! - **`BeltTransportLine`**: Factorio-grade $O(1)$ gap-list compressed conveyor line storing
//!   `(item_id, gap_to_ahead)` entries so advancing a 10,000-slot free-flowing or backed-up
//!   conveyor updates only the leading/active gap in $O(1)$ without touching every item.
//! - **`MachineSleepBitset`**: Hardware-friendly `u64`-word bitset tracking awake vs. sleeping
//!   (`Idle` / `OutputFull` / `TurnedOff` / `LockedRecipe`) machines, paired with
//!   `FactoryNetwork::advance_analytical_tier3` for `WorldDirector` Tier-3 background simulation.
//! - **`FactoryNetwork`**: Miners, smelters, assemblers, storage buffers, generators, and
//!   research labs linked by finite-throughput conveyor belts (`items_per_tick`), with
//!   real-time generation-vs-demand brownout throttling (`satisfaction_ratio` in `0.0..=1.0`).
//! - **`TechResearchTree`**: Prerequisite-DAG research progression consuming pack/ingredient
//!   costs (`Red_Pack`, `Blue_Pack`, `Yellow_Pack`, etc.) to unlock factory recipes and tags.
//! - **`HordeWaveDirector`**: Point-budgeted wave spawner with escalating threat weights,
//!   boss-wave cadence, concurrent alive caps, and grace intermissions.
//! - **`ScorestreakTracker`**: Call-of-Duty / Hyper-style point-threshold streak rewards
//!   accumulating from kills, assists, and objectives without resetting on assists, and
//!   resetting cleanly on death.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bevy_ecs::prelude::{Component, Resource};
use foreplay_abilities::GameplayTagContainer;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{DeterministicRng, Inventory, ItemStack, RecipeIngredient};

/// Errors returned by factory automation, tech research, and wave/streak operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FactoryError {
    #[error("machine `{0}` already exists in factory network")]
    DuplicateMachine(String),
    #[error("unknown machine `{0}` in factory network")]
    UnknownMachine(String),
    #[error("belt `{0}` already exists in factory network")]
    DuplicateBelt(String),
    #[error("unknown factory recipe `{0}`")]
    UnknownRecipe(String),
    #[error("recipe `{0}` requires locked technology `{1}`")]
    LockedRecipe(String, String),
    #[error("unknown technology `{0}`")]
    UnknownTech(String),
    #[error("technology `{0}` is already researched")]
    TechAlreadyCompleted(String),
    #[error("technology `{0}` is missing prerequisite `{1}`")]
    MissingTechPrerequisite(String, String),
    #[error("belt endpoint `{0}` does not exist")]
    InvalidBeltEndpoint(String),
    #[error("insufficient research packs `{item_id}` (need {needed}, have {available})")]
    InsufficientResearchPacks {
        item_id: String,
        needed: u32,
        available: u32,
    },
}

/// Power generator fuel/source category mirroring `CraftingStations.Machines.PowerGenerator.*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GeneratorKind {
    BiomassBurner,
    CoalGenerator,
    FuelGenerator,
    GeothermalGenerator,
    SolarPanel,
    WindTurbine,
    NuclearPowerPlant,
}

/// Operational telemetry state for a factory machine (inspired by `E_Production_State`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProductionState {
    TurnedOn,
    TurnedOff,
    Idle,
    Brownout,
    OutputFull,
    LockedRecipe,
}

/// Machine specialization within a [`FactoryNetwork`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MachineKind {
    /// Extracts raw resources up to `base_rate_per_tick` items per unthrottled tick.
    Miner {
        resource_item_id: String,
        base_rate_per_tick: f64,
    },
    /// Smelts raw ore/inputs via an assigned [`FactoryRecipe`].
    Smelter {
        recipe_id: Option<String>,
        speed_multiplier: f64,
    },
    /// Assembles multi-ingredient components/ammo/packs via an assigned [`FactoryRecipe`].
    Assembler {
        recipe_id: Option<String>,
        speed_multiplier: f64,
    },
    /// Supplies electrical power (`power_gen_mw`) to the grid, optionally consuming fuel.
    Generator {
        kind: GeneratorKind,
        fuel_item_id: Option<String>,
        ticks_per_fuel: f64,
        fuel_progress: f64,
    },
    /// Passive storage buffer; incoming items immediately become available to outgoing belts.
    Storage,
    /// Consumes research packs from its input buffer to advance an active technology node.
    ResearchLab {
        active_tech_id: Option<String>,
        packs_per_tick: f64,
    },
}

/// Conveyor belt tier mirroring `Items.Structure.Transport.Item.Belt.*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BeltTier {
    Mk1,
    Mk2,
    Mk3,
    Custom(u32),
}

impl BeltTier {
    /// Default item throughput per simulation tick for standard belt tiers.
    #[must_use]
    pub const fn default_items_per_tick(self) -> u32 {
        match self {
            Self::Mk1 => 1,
            Self::Mk2 => 2,
            Self::Mk3 => 4,
            Self::Custom(rate) => rate,
        }
    }
}

/// Directed conveyor link transporting items between two [`MachineNode`]s at a capped rate.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeltLink {
    pub id: String,
    pub from_machine: String,
    pub to_machine: String,
    pub tier: BeltTier,
    pub items_per_tick: u32,
    #[serde(default)]
    pub item_filter: Option<String>,
    pub enabled: bool,
    pub moved_last_tick: u32,
    pub total_moved: u64,
}

impl BeltLink {
    /// Creates an enabled belt link using the tier's default `items_per_tick` throughput.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        from_machine: impl Into<String>,
        to_machine: impl Into<String>,
        tier: BeltTier,
    ) -> Self {
        Self {
            id: id.into(),
            from_machine: from_machine.into(),
            to_machine: to_machine.into(),
            tier,
            items_per_tick: tier.default_items_per_tick(),
            item_filter: None,
            enabled: true,
            moved_last_tick: 0,
            total_moved: 0,
        }
    }

    /// Overrides the finite per-tick item throughput (`items_per_tick`).
    #[must_use]
    pub const fn with_items_per_tick(mut self, items_per_tick: u32) -> Self {
        self.items_per_tick = items_per_tick;
        self
    }

    /// Restricts this belt link to transport only `item_id`.
    #[must_use]
    pub fn with_filter(mut self, item_id: impl Into<String>) -> Self {
        self.item_filter = Some(item_id.into());
        self
    }
}

/// Automated machine recipe for smelters and assemblers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FactoryRecipe {
    pub id: String,
    pub inputs: Vec<RecipeIngredient>,
    pub outputs: Vec<ItemStack>,
    pub ticks_required: f64,
    #[serde(default)]
    pub required_tech: Option<String>,
}

/// Node in a [`FactoryNetwork`] representing a miner, smelter, assembler, generator, storage, or lab.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MachineNode {
    pub id: String,
    pub name: String,
    pub kind: MachineKind,
    pub enabled: bool,
    pub power_draw_mw: f64,
    pub power_gen_mw: f64,
    pub buffer_capacity: u32,
    pub input_buffer: BTreeMap<String, u32>,
    pub output_buffer: BTreeMap<String, u32>,
    pub craft_progress: f64,
    pub in_progress_craft: bool,
    pub state: ProductionState,
}

impl MachineNode {
    /// Creates an electric miner node.
    #[must_use]
    pub fn miner(
        id: impl Into<String>,
        resource_item_id: impl Into<String>,
        base_rate_per_tick: f64,
        power_draw_mw: f64,
        buffer_capacity: u32,
    ) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            kind: MachineKind::Miner {
                resource_item_id: resource_item_id.into(),
                base_rate_per_tick: base_rate_per_tick.max(0.0),
            },
            enabled: true,
            power_draw_mw: power_draw_mw.max(0.0),
            power_gen_mw: 0.0,
            buffer_capacity: buffer_capacity.max(1),
            input_buffer: BTreeMap::new(),
            output_buffer: BTreeMap::new(),
            craft_progress: 0.0,
            in_progress_craft: false,
            state: ProductionState::Idle,
        }
    }

    /// Creates a smelter node assigned an optional recipe ID.
    #[must_use]
    pub fn smelter(
        id: impl Into<String>,
        recipe_id: Option<String>,
        speed_multiplier: f64,
        power_draw_mw: f64,
        buffer_capacity: u32,
    ) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            kind: MachineKind::Smelter {
                recipe_id,
                speed_multiplier: speed_multiplier.max(0.0),
            },
            enabled: true,
            power_draw_mw: power_draw_mw.max(0.0),
            power_gen_mw: 0.0,
            buffer_capacity: buffer_capacity.max(1),
            input_buffer: BTreeMap::new(),
            output_buffer: BTreeMap::new(),
            craft_progress: 0.0,
            in_progress_craft: false,
            state: ProductionState::Idle,
        }
    }

    /// Creates an assembler node assigned an optional recipe ID.
    #[must_use]
    pub fn assembler(
        id: impl Into<String>,
        recipe_id: Option<String>,
        speed_multiplier: f64,
        power_draw_mw: f64,
        buffer_capacity: u32,
    ) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            kind: MachineKind::Assembler {
                recipe_id,
                speed_multiplier: speed_multiplier.max(0.0),
            },
            enabled: true,
            power_draw_mw: power_draw_mw.max(0.0),
            power_gen_mw: 0.0,
            buffer_capacity: buffer_capacity.max(1),
            input_buffer: BTreeMap::new(),
            output_buffer: BTreeMap::new(),
            craft_progress: 0.0,
            in_progress_craft: false,
            state: ProductionState::Idle,
        }
    }

    /// Creates a power generator node (without mandatory fuel unless configured via [`Self::with_fuel`]).
    #[must_use]
    pub fn generator(id: impl Into<String>, kind: GeneratorKind, power_gen_mw: f64) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            kind: MachineKind::Generator {
                kind,
                fuel_item_id: None,
                ticks_per_fuel: 0.0,
                fuel_progress: 0.0,
            },
            enabled: true,
            power_draw_mw: 0.0,
            power_gen_mw: power_gen_mw.max(0.0),
            buffer_capacity: 64,
            input_buffer: BTreeMap::new(),
            output_buffer: BTreeMap::new(),
            craft_progress: 0.0,
            in_progress_craft: false,
            state: ProductionState::TurnedOn,
        }
    }

    /// Configures fuel consumption on a [`MachineKind::Generator`] node.
    #[must_use]
    pub fn with_fuel(mut self, fuel_item_id: impl Into<String>, ticks_per_fuel: f64) -> Self {
        if let MachineKind::Generator {
            fuel_item_id: slot,
            ticks_per_fuel: tpf,
            ..
        } = &mut self.kind
        {
            *slot = Some(fuel_item_id.into());
            *tpf = ticks_per_fuel.max(1.0);
        }
        self
    }

    /// Creates a passive storage container node.
    #[must_use]
    pub fn storage(id: impl Into<String>, buffer_capacity: u32) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            kind: MachineKind::Storage,
            enabled: true,
            power_draw_mw: 0.0,
            power_gen_mw: 0.0,
            buffer_capacity: buffer_capacity.max(1),
            input_buffer: BTreeMap::new(),
            output_buffer: BTreeMap::new(),
            craft_progress: 0.0,
            in_progress_craft: false,
            state: ProductionState::TurnedOn,
        }
    }

    /// Creates an automated research lab node consuming packs for `active_tech_id`.
    #[must_use]
    pub fn research_lab(
        id: impl Into<String>,
        active_tech_id: Option<String>,
        packs_per_tick: f64,
        power_draw_mw: f64,
        buffer_capacity: u32,
    ) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            kind: MachineKind::ResearchLab {
                active_tech_id,
                packs_per_tick: packs_per_tick.max(0.0),
            },
            enabled: true,
            power_draw_mw: power_draw_mw.max(0.0),
            power_gen_mw: 0.0,
            buffer_capacity: buffer_capacity.max(1),
            input_buffer: BTreeMap::new(),
            output_buffer: BTreeMap::new(),
            craft_progress: 0.0,
            in_progress_craft: false,
            state: ProductionState::Idle,
        }
    }

    /// Total items currently held in `input_buffer`.
    #[must_use]
    pub fn total_input_items(&self) -> u32 {
        self.input_buffer.values().copied().sum()
    }

    /// Total items currently held in `output_buffer`.
    #[must_use]
    pub fn total_output_items(&self) -> u32 {
        self.output_buffer.values().copied().sum()
    }

    /// Inserts `quantity` items into `input_buffer`, returning how many were accepted.
    pub fn push_input(&mut self, item_id: &str, quantity: u32) -> u32 {
        if quantity == 0 {
            return 0;
        }
        let used = if matches!(self.kind, MachineKind::Storage) {
            self.total_output_items()
        } else {
            self.total_input_items()
        };
        let room = self.buffer_capacity.saturating_sub(used);
        let accepted = quantity.min(room);
        if accepted > 0 {
            let target = if matches!(self.kind, MachineKind::Storage) {
                &mut self.output_buffer
            } else {
                &mut self.input_buffer
            };
            *target.entry(item_id.to_string()).or_insert(0) += accepted;
        }
        accepted
    }

    /// Count of `item_id` in `input_buffer` (or `output_buffer` for storage nodes).
    #[must_use]
    pub fn input_count(&self, item_id: &str) -> u32 {
        if matches!(self.kind, MachineKind::Storage) {
            self.output_buffer.get(item_id).copied().unwrap_or(0)
        } else {
            self.input_buffer.get(item_id).copied().unwrap_or(0)
        }
    }

    /// Count of `item_id` in `output_buffer`.
    #[must_use]
    pub fn output_count(&self, item_id: &str) -> u32 {
        self.output_buffer.get(item_id).copied().unwrap_or(0)
    }
}

/// Default simulation tick rate (`60 Hz`) used by [`FactoryNetwork::advance_analytical_tier3`].
pub const DEFAULT_ANALYTICAL_TICKS_PER_SEC: f64 = 60.0;

fn default_analytical_ticks_per_sec() -> f64 {
    DEFAULT_ANALYTICAL_TICKS_PER_SEC
}

/// Single item slot entry inside a gap-compressed [`BeltTransportLine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BeltEntry {
    pub item_id: u32,
    /// Empty slots immediately ahead of this item:
    /// - For the leading item (`entries[0]`), distance to the belt exit (`0` = ready to pop).
    /// - For subsequent items (`entries[i]`, `i >= 1`), empty slots separating it from `entries[i - 1]`.
    pub gap_to_ahead: u32,
}

/// `Factorio`-grade $O(1)$ gap-list compressed conveyor belt line.
///
/// Stores `(item_id, gap_to_ahead)` entries plus cached `tail_gap` and `internal_gap_sum`.
/// Advancing a 10,000-slot free-flowing conveyor decrements only the front item's `gap_to_ahead`
/// and increments `tail_gap` in $O(1)$; advancing a 10,000-slot fully backed-up conveyor checks
/// `head_gap == 0 && internal_gap_sum == 0` and exits immediately in $O(1)$.
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeltTransportLine {
    total_slots: u32,
    tail_gap: u32,
    internal_gap_sum: u32,
    first_internal_gap_idx: usize,
    entries: VecDeque<BeltEntry>,
    #[serde(default)]
    total_pushed: u64,
    #[serde(default)]
    total_popped: u64,
}

impl Default for BeltTransportLine {
    fn default() -> Self {
        Self::new(16)
    }
}

impl BeltTransportLine {
    /// Creates an empty gap-compressed belt line of `total_slots` capacity (clamped to `>= 1`).
    #[must_use]
    pub fn new(total_slots: u32) -> Self {
        let cap = total_slots.max(1);
        Self {
            total_slots: cap,
            tail_gap: cap,
            internal_gap_sum: 0,
            first_internal_gap_idx: 1,
            entries: VecDeque::new(),
            total_pushed: 0,
            total_popped: 0,
        }
    }

    /// Total discrete item slots along this conveyor line.
    #[must_use]
    pub const fn total_slots(&self) -> u32 {
        self.total_slots
    }

    /// Number of items currently residing on this belt line.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no items are currently on the belt.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if every slot on the belt is occupied (`len == total_slots`).
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.entries.len() as u32 >= self.total_slots
    }

    /// Empty slots remaining behind the trailing item (at the belt entry).
    #[must_use]
    pub const fn tail_gap(&self) -> u32 {
        self.tail_gap
    }

    /// Empty slots ahead of the leading item before the belt exit (`total_slots` when empty).
    #[must_use]
    pub fn head_gap(&self) -> u32 {
        self.entries
            .front()
            .map_or(self.total_slots, |e| e.gap_to_ahead)
    }

    /// Sum of internal gaps behind the leading item (`0` when fully backed up or empty).
    #[must_use]
    pub const fn internal_gap_sum(&self) -> u32 {
        self.internal_gap_sum
    }

    /// Returns `true` if an item sits at the belt exit (`head_gap == 0`) ready to pop.
    #[must_use]
    pub fn is_front_ready(&self) -> bool {
        self.entries.front().is_some_and(|e| e.gap_to_ahead == 0)
    }

    /// Total items ever pushed onto this belt line.
    #[must_use]
    pub const fn total_pushed(&self) -> u64 {
        self.total_pushed
    }

    /// Total items ever popped from this belt line.
    #[must_use]
    pub const fn total_popped(&self) -> u64 {
        self.total_popped
    }

    /// Read-only view of the compressed `(item_id, gap_to_ahead)` entries (front = head/exit).
    #[must_use]
    pub fn entries(&self) -> &VecDeque<BeltEntry> {
        &self.entries
    }

    /// Inserts `item_id` at the belt entry slot (`tail_gap >= 1`).
    ///
    /// Runs in strict $O(1)$ time. Returns `false` if the entry slot is occupied (`tail_gap == 0`).
    pub fn try_push_back(&mut self, item_id: u32) -> bool {
        if self.tail_gap == 0 {
            return false;
        }
        let gap = self.tail_gap - 1;
        let was_empty = self.entries.is_empty();
        self.entries.push_back(BeltEntry {
            item_id,
            gap_to_ahead: gap,
        });
        self.tail_gap = 0;
        if was_empty {
            self.first_internal_gap_idx = 1;
        } else {
            self.internal_gap_sum += gap;
            if gap > 0 {
                let back_idx = self.entries.len() - 1;
                self.first_internal_gap_idx = self.first_internal_gap_idx.min(back_idx).max(1);
            }
        }
        self.total_pushed = self.total_pushed.saturating_add(1);
        true
    }

    /// Advances items along the belt by up to `steps` slots without iterating all entries.
    ///
    /// - Empty belts return `0` in $O(1)$.
    /// - Free-flowing belts with `head_gap >= steps` update only `entries[0].gap_to_ahead` and
    ///   `tail_gap` in $O(1)$.
    /// - Fully backed-up belts (`head_gap == 0 && internal_gap_sum == 0`) return `0` in $O(1)$.
    ///
    /// Returns the total slot steps advanced across active segments.
    pub fn advance(&mut self, steps: u32) -> u32 {
        if steps == 0 || self.entries.is_empty() {
            return 0;
        }
        let mut remaining = steps;
        let mut total_shifted = 0_u32;

        while remaining > 0 {
            let head_gap = self.entries[0].gap_to_ahead;
            if head_gap > 0 {
                let take = remaining.min(head_gap);
                self.entries[0].gap_to_ahead -= take;
                self.tail_gap += take;
                remaining -= take;
                total_shifted += take;
                continue;
            }

            // Head is blocked at the exit; if zero internal gaps exist, the whole train is packed.
            if self.internal_gap_sum == 0 {
                break;
            }

            let mut idx = self.first_internal_gap_idx.max(1);
            while idx < self.entries.len() && self.entries[idx].gap_to_ahead == 0 {
                idx += 1;
            }
            if idx >= self.entries.len() {
                self.first_internal_gap_idx = self.entries.len();
                break;
            }
            let take = remaining.min(self.entries[idx].gap_to_ahead);
            self.entries[idx].gap_to_ahead -= take;
            self.internal_gap_sum -= take;
            self.tail_gap += take;
            remaining -= take;
            total_shifted += take;
            if self.entries[idx].gap_to_ahead == 0 {
                self.first_internal_gap_idx = idx + 1;
            } else {
                self.first_internal_gap_idx = idx;
            }
        }

        total_shifted
    }

    /// Removes and returns the leading `item_id` when it has reached the belt exit (`head_gap == 0`).
    ///
    /// Runs in strict $O(1)$ time.
    pub fn try_pop_front(&mut self) -> Option<u32> {
        if !self.is_front_ready() {
            return None;
        }
        let popped = self.entries.pop_front()?;
        if let Some(new_front) = self.entries.front_mut() {
            let old_gap = new_front.gap_to_ahead;
            self.internal_gap_sum -= old_gap;
            new_front.gap_to_ahead = old_gap + 1;
            self.first_internal_gap_idx = self.first_internal_gap_idx.saturating_sub(1).max(1);
        } else {
            self.tail_gap += 1;
            self.internal_gap_sum = 0;
            self.first_internal_gap_idx = 1;
        }
        self.total_popped = self.total_popped.saturating_add(1);
        Some(popped.item_id)
    }

    /// Expands `(item_id, slot_from_entry)` positions for rendering or inspection (`0` = entry, `total_slots - 1` = exit).
    #[must_use]
    pub fn item_positions(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(self.entries.len());
        let mut cursor_from_exit = 0_u32;
        for entry in &self.entries {
            cursor_from_exit += entry.gap_to_ahead;
            let slot_from_entry = self.total_slots - 1 - cursor_from_exit;
            out.push((entry.item_id, slot_from_entry));
            cursor_from_exit += 1;
        }
        out
    }
}

/// Bitset tracking awake (`1`) vs. sleeping (`0`: `Idle` / `OutputFull` / `TurnedOff` / `LockedRecipe`)
/// machines in a [`FactoryNetwork`], skipping sleeping chunks in 64-machine hardware words.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineSleepBitset {
    words: Vec<u64>,
    machine_count: usize,
}

impl MachineSleepBitset {
    /// Creates a bitset covering `machine_count` machines (all initially sleeping).
    #[must_use]
    pub fn new(machine_count: usize) -> Self {
        let word_count = machine_count.div_ceil(64);
        Self {
            words: vec![0; word_count],
            machine_count,
        }
    }

    /// Creates a bitset covering `machine_count` machines with every slot initially awake.
    #[must_use]
    pub fn with_all_awake(machine_count: usize) -> Self {
        let mut bitset = Self::new(machine_count);
        for i in 0..machine_count {
            bitset.wake(i);
        }
        bitset
    }

    /// Resizes the bitset to `machine_count`, preserving existing bits up to the new length.
    pub fn resize(&mut self, machine_count: usize) {
        let word_count = machine_count.div_ceil(64);
        self.words.resize(word_count, 0);
        self.machine_count = machine_count;
        let rem = machine_count % 64;
        if rem != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1_u64 << rem) - 1;
        }
    }

    /// Total machines tracked by this bitset.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.machine_count
    }

    /// Returns `true` when zero machines are tracked.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.machine_count == 0
    }

    /// Marks machine `idx` awake (`true`) or sleeping (`false`).
    pub fn set_awake(&mut self, idx: usize, awake: bool) {
        if idx >= self.machine_count {
            return;
        }
        let word = idx / 64;
        let bit = 1_u64 << (idx % 64);
        if awake {
            self.words[word] |= bit;
        } else {
            self.words[word] &= !bit;
        }
    }

    /// Wakes machine `idx`.
    pub fn wake(&mut self, idx: usize) {
        self.set_awake(idx, true);
    }

    /// Sleeps machine `idx`.
    pub fn sleep(&mut self, idx: usize) {
        self.set_awake(idx, false);
    }

    /// Returns `true` if machine `idx` is currently awake.
    #[must_use]
    pub fn is_awake(&self, idx: usize) -> bool {
        if idx >= self.machine_count {
            return false;
        }
        let word = idx / 64;
        let bit = 1_u64 << (idx % 64);
        (self.words[word] & bit) != 0
    }

    /// Total awake machines using fast `count_ones` popcount across 64-bit words.
    #[must_use]
    pub fn awake_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Total sleeping machines.
    #[must_use]
    pub fn sleeping_count(&self) -> usize {
        self.machine_count.saturating_sub(self.awake_count())
    }

    /// Raw packed 64-bit bitset words (`1` = awake, `0` = sleeping).
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Iterates indices of awake machines in ascending order via `trailing_zeros`.
    pub fn iter_awake(&self) -> impl Iterator<Item = usize> + '_ {
        self.words
            .iter()
            .enumerate()
            .flat_map(|(word_idx, &word)| AwakeWordIter {
                base: word_idx * 64,
                word,
                limit: self.machine_count,
            })
    }
}

struct AwakeWordIter {
    base: usize,
    word: u64,
    limit: usize,
}

impl Iterator for AwakeWordIter {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.word == 0 {
            return None;
        }
        let tz = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        let idx = self.base + tz;
        (idx < self.limit).then_some(idx)
    }
}

/// Telemetry returned by [`FactoryNetwork::advance_analytical_tier3`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AnalyticalTier3Report {
    pub dt_secs: f64,
    pub effective_ticks: f64,
    pub satisfaction_ratio: f64,
    pub items_produced: BTreeMap<String, u32>,
    pub items_moved_on_belts: u32,
    pub awake_machines: usize,
    pub sleeping_machines: usize,
}

/// Telemetry returned by [`FactoryNetwork::tick`] and [`FactoryNetwork::tick_with_research`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FactoryTickReport {
    pub tick: u64,
    pub total_generation_mw: f64,
    pub total_demand_mw: f64,
    pub satisfaction_ratio: f64,
    pub is_brownout: bool,
    pub items_moved_on_belts: u32,
    pub items_produced: BTreeMap<String, u32>,
    pub completed_research: Vec<String>,
}

/// Non-serialized runtime scratch & validated endpoint cache for [`FactoryNetwork`].
/// Always compares equal so `PartialEq` ignores transient caches after serde round-trips.
#[derive(Clone, Debug, Default)]
struct FactoryRuntimeCache {
    belt_endpoints: Vec<(usize, usize)>,
    slot_meta: Vec<u64>,
    scratch_id: String,
    scratch_multi: Vec<(String, u32)>,
}

impl PartialEq for FactoryRuntimeCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

const SLOT_FLAG_HAS_OUT: u64 = 1 << 32;
const SLOT_FLAG_IS_STORAGE: u64 = 1 << 33;
const SLOT_FLAG_AWAKE: u64 = 1 << 34;
const SLOT_ROOM_MASK: u64 = u32::MAX as u64;
const INVALID_ENDPOINT: (usize, usize) = (usize::MAX, usize::MAX);

/// Deterministic factory simulation network managing machines, belt links, and power grids.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FactoryNetwork {
    pub tick_count: u64,
    pub machines: BTreeMap<String, MachineNode>,
    pub belts: BTreeMap<String, BeltLink>,
    #[serde(default)]
    pub belt_lines: BTreeMap<String, BeltTransportLine>,
    pub recipes: BTreeMap<String, FactoryRecipe>,
    pub last_satisfaction_ratio: f64,
    #[serde(default = "default_analytical_ticks_per_sec")]
    pub analytical_ticks_per_sec: f64,
    #[serde(default)]
    sleep_bitset: MachineSleepBitset,
    #[serde(default)]
    machine_order: Vec<String>,
    #[serde(default)]
    last_unlocked_recipe_count: usize,
    #[serde(skip)]
    runtime_cache: FactoryRuntimeCache,
}

impl FactoryNetwork {
    /// Creates an empty factory network.
    #[must_use]
    pub fn new() -> Self {
        Self {
            last_satisfaction_ratio: 1.0,
            analytical_ticks_per_sec: DEFAULT_ANALYTICAL_TICKS_PER_SEC,
            ..Self::default()
        }
    }

    /// Configures the simulation ticks-per-second rate used by [`Self::advance_analytical_tier3`].
    #[must_use]
    pub fn with_analytical_ticks_per_sec(mut self, ticks_per_sec: f64) -> Self {
        if ticks_per_sec.is_finite() && ticks_per_sec > 0.0 {
            self.analytical_ticks_per_sec = ticks_per_sec;
        }
        self
    }

    /// Registers a recipe that smelters and assemblers can execute.
    pub fn register_recipe(&mut self, recipe: FactoryRecipe) {
        self.recipes.insert(recipe.id.clone(), recipe);
    }

    /// Adds a machine node to the network and marks it awake in [`MachineSleepBitset`].
    pub fn add_machine(&mut self, node: MachineNode) -> Result<(), FactoryError> {
        if self.machines.contains_key(&node.id) {
            return Err(FactoryError::DuplicateMachine(node.id));
        }
        let id = node.id.clone();
        self.machines.insert(id.clone(), node);
        self.rebuild_sleep_index_preserving_state();
        self.wake_machine(&id);
        Ok(())
    }

    /// Adds a gap-compressed [`BeltTransportLine`] keyed by `id`.
    pub fn add_belt_line(&mut self, id: impl Into<String>, line: BeltTransportLine) {
        self.belt_lines.insert(id.into(), line);
    }

    /// Adds a directed belt link between two existing machines.
    pub fn add_belt(&mut self, belt: BeltLink) -> Result<(), FactoryError> {
        if self.belts.contains_key(&belt.id) {
            return Err(FactoryError::DuplicateBelt(belt.id));
        }
        if !self.machines.contains_key(&belt.from_machine) {
            return Err(FactoryError::InvalidBeltEndpoint(belt.from_machine));
        }
        if !self.machines.contains_key(&belt.to_machine) {
            return Err(FactoryError::InvalidBeltEndpoint(belt.to_machine));
        }
        self.wake_machine(&belt.from_machine);
        self.wake_machine(&belt.to_machine);
        self.belts.insert(belt.id.clone(), belt);
        Ok(())
    }

    /// Returns a reference to a machine by ID.
    #[must_use]
    pub fn machine(&self, id: &str) -> Option<&MachineNode> {
        self.machines.get(id)
    }

    /// Returns a mutable reference to a machine by ID, automatically waking it in [`MachineSleepBitset`].
    pub fn machine_mut(&mut self, id: &str) -> Option<&mut MachineNode> {
        self.ensure_sleep_index_synced();
        self.wake_machine(id);
        self.machines.get_mut(id)
    }

    /// Returns a read-only view of the network's [`MachineSleepBitset`].
    #[must_use]
    pub fn sleep_bitset(&self) -> &MachineSleepBitset {
        &self.sleep_bitset
    }

    /// Returns `true` if machine `id` is currently marked awake in [`MachineSleepBitset`].
    #[must_use]
    pub fn is_machine_awake(&self, id: &str) -> bool {
        self.machine_order
            .binary_search_by(|k| k.as_str().cmp(id))
            .ok()
            .is_some_and(|idx| self.sleep_bitset.is_awake(idx))
    }

    /// Explicitly wakes machine `id` in [`MachineSleepBitset`].
    pub fn wake_machine(&mut self, id: &str) {
        self.ensure_sleep_index_synced();
        if let Ok(idx) = self.machine_order.binary_search_by(|k| k.as_str().cmp(id)) {
            self.sleep_bitset.wake(idx);
        }
    }

    fn ensure_sleep_index_synced(&mut self) {
        if self.machine_order.len() != self.machines.len()
            || self.sleep_bitset.len() != self.machines.len()
        {
            self.rebuild_sleep_index_preserving_state();
        }
    }

    fn rebuild_sleep_index_preserving_state(&mut self) {
        let mut prev_awake = BTreeMap::new();
        for (idx, id) in self.machine_order.iter().enumerate() {
            prev_awake.insert(id.clone(), self.sleep_bitset.is_awake(idx));
        }
        self.machine_order = self.machines.keys().cloned().collect();
        self.sleep_bitset = MachineSleepBitset::new(self.machine_order.len());
        for (idx, id) in self.machine_order.iter().enumerate() {
            let awake = prev_awake.get(id).copied().unwrap_or(true);
            self.sleep_bitset.set_awake(idx, awake);
        }
    }

    fn should_machine_sleep(machine: &MachineNode) -> bool {
        match machine.state {
            ProductionState::Idle
            | ProductionState::OutputFull
            | ProductionState::TurnedOff
            | ProductionState::LockedRecipe => true,
            ProductionState::TurnedOn => {
                matches!(machine.kind, MachineKind::Storage) && machine.input_buffer.is_empty()
            }
            ProductionState::Brownout => false,
        }
    }

    /// Computes instantaneous grid power telemetry `(total_generation_mw, total_demand_mw, satisfaction_ratio)`.
    #[must_use]
    pub fn evaluate_power_grid(&self) -> (f64, f64, f64) {
        let mut generation = 0.0;
        let mut demand = 0.0;

        for m in self.machines.values() {
            if !m.enabled {
                continue;
            }
            if let MachineKind::Generator {
                fuel_item_id,
                fuel_progress,
                ..
            } = &m.kind
            {
                let has_power_fuel = match fuel_item_id {
                    None => true,
                    Some(fid) => {
                        *fuel_progress > 0.0 || m.input_buffer.get(fid).copied().unwrap_or(0) > 0
                    }
                };
                if has_power_fuel {
                    generation += m.power_gen_mw.max(0.0);
                }
            } else {
                demand += m.power_draw_mw.max(0.0);
            }
        }

        let ratio = if demand <= 1e-9 {
            1.0
        } else {
            (generation / demand).clamp(0.0, 1.0)
        };
        (generation, demand, ratio)
    }

    #[inline]
    fn add_qty(map: &mut BTreeMap<String, u32>, key: &str, delta: u32) {
        if let Some(slot) = map.get_mut(key) {
            *slot += delta;
        } else {
            map.insert(key.to_owned(), delta);
        }
    }

    #[inline]
    fn pack_slot_meta(dest_room: u32, has_out: bool, is_storage: bool, awake: bool) -> u64 {
        u64::from(dest_room)
            | if has_out { SLOT_FLAG_HAS_OUT } else { 0 }
            | if is_storage { SLOT_FLAG_IS_STORAGE } else { 0 }
            | if awake { SLOT_FLAG_AWAKE } else { 0 }
    }

    #[inline]
    fn refresh_belt_endpoints_meta(
        slot_meta: &mut [u64],
        sleep_bitset: &mut MachineSleepBitset,
        fi: usize,
        ti: usize,
        from_mut: &MachineNode,
        moved: u32,
    ) {
        let fmeta = slot_meta[fi];
        let tmeta = slot_meta[ti];
        let new_dest_room = ((tmeta & SLOT_ROOM_MASK) as u32).saturating_sub(moved);
        let mut next_tmeta = (tmeta & !SLOT_ROOM_MASK) | u64::from(new_dest_room);
        if (tmeta & SLOT_FLAG_IS_STORAGE) != 0 {
            next_tmeta |= SLOT_FLAG_HAS_OUT;
        }
        slot_meta[ti] = next_tmeta;

        let mut next_fmeta = fmeta;
        if from_mut.output_buffer.is_empty() {
            next_fmeta &= !SLOT_FLAG_HAS_OUT;
        }
        if (fmeta & SLOT_FLAG_IS_STORAGE) != 0 {
            let used: u32 = from_mut.output_buffer.values().sum();
            let src_room = from_mut.buffer_capacity.saturating_sub(used);
            next_fmeta = (next_fmeta & !SLOT_ROOM_MASK) | u64::from(src_room);
        }
        slot_meta[fi] = next_fmeta;

        if (fmeta & SLOT_FLAG_AWAKE) == 0 {
            sleep_bitset.wake(fi);
            slot_meta[fi] |= SLOT_FLAG_AWAKE;
        }
        if (tmeta & SLOT_FLAG_AWAKE) == 0 {
            sleep_bitset.wake(ti);
            slot_meta[ti] |= SLOT_FLAG_AWAKE;
        }
    }

    #[inline]
    fn two_mut<T>(slice: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
        assert!(a != b, "belt endpoint indices must be distinct");
        if a < b {
            let (left, right) = slice.split_at_mut(b);
            (&mut left[a], &mut right[0])
        } else {
            let (left, right) = slice.split_at_mut(a);
            (&mut right[0], &mut left[b])
        }
    }

    #[inline]
    fn resolve_belt_endpoints(
        b_idx: usize,
        belt: &BeltLink,
        machine_order: &[String],
        cache: &mut [(usize, usize)],
    ) -> Option<(usize, usize)> {
        let from = belt.from_machine.as_str();
        let to = belt.to_machine.as_str();
        if let Some(&(fi, ti)) = cache.get(b_idx)
            && fi < machine_order.len()
            && ti < machine_order.len()
            && machine_order[fi] == from
            && machine_order[ti] == to
        {
            return Some((fi, ti));
        }
        let fi = machine_order.binary_search_by(|k| k.as_str().cmp(from)).ok()?;
        let ti = machine_order.binary_search_by(|k| k.as_str().cmp(to)).ok()?;
        if let Some(slot) = cache.get_mut(b_idx) {
            *slot = (fi, ti);
        }
        Some((fi, ti))
    }

    #[inline]
    fn accumulate_power(m: &MachineNode, generation: &mut f64, demand: &mut f64) {
        if !m.enabled {
            return;
        }
        if let MachineKind::Generator {
            fuel_item_id,
            fuel_progress,
            ..
        } = &m.kind
        {
            let has_power_fuel = match fuel_item_id {
                None => true,
                Some(fid) => {
                    *fuel_progress > 0.0 || m.input_buffer.get(fid).copied().unwrap_or(0) > 0
                }
            };
            if has_power_fuel {
                *generation += m.power_gen_mw.max(0.0);
            }
        } else {
            *demand += m.power_draw_mw.max(0.0);
        }
    }

    /// Advances the factory simulation by 1 tick without technology gating.
    pub fn tick(&mut self) -> FactoryTickReport {
        self.step_internal(None)
    }

    /// Advances the factory simulation by 1 tick, enforcing technology unlocks and advancing
    /// automated [`MachineKind::ResearchLab`] machines against `tech_tree`.
    pub fn tick_with_research(&mut self, tech_tree: &mut TechResearchTree) -> FactoryTickReport {
        self.step_internal(Some(tech_tree))
    }

    fn step_internal(&mut self, mut tech_tree: Option<&mut TechResearchTree>) -> FactoryTickReport {
        self.tick_count += 1;
        if let Some(report) = self.try_step_internal(tech_tree.as_deref_mut()) {
            return report;
        }
        self.rebuild_sleep_index_preserving_state();
        self.runtime_cache.belt_endpoints.clear();
        self.try_step_internal(tech_tree)
            .expect("sleep index matches machines immediately after rebuild")
    }

    fn try_step_internal(
        &mut self,
        mut tech_tree: Option<&mut TechResearchTree>,
    ) -> Option<FactoryTickReport> {
        let Self {
            tick_count,
            machines,
            belts,
            belt_lines,
            recipes,
            last_satisfaction_ratio,
            sleep_bitset,
            machine_order,
            last_unlocked_recipe_count,
            runtime_cache,
            ..
        } = self;

        if machine_order.len() != machines.len() || sleep_bitset.len() != machines.len() {
            return None;
        }

        // Single BTreeMap traversal per tick: verify key sync, collect flat `&mut MachineNode`
        // slice (eliminating all Phase 2 BTreeMap lookups), and accumulate power totals.
        let mut total_generation_mw = 0.0;
        let mut total_demand_mw = 0.0;
        let mut slots: Vec<&mut MachineNode> = Vec::with_capacity(machines.len());
        for (idx, (key, m)) in machines.iter_mut().enumerate() {
            if key != &machine_order[idx] {
                return None;
            }
            Self::accumulate_power(m, &mut total_generation_mw, &mut total_demand_mw);
            slots.push(m);
        }

        let satisfaction_ratio = if total_demand_mw <= 1e-9 {
            1.0
        } else {
            (total_generation_mw / total_demand_mw).clamp(0.0, 1.0)
        };
        let prev_ratio = *last_satisfaction_ratio;
        *last_satisfaction_ratio = satisfaction_ratio;
        let is_brownout = total_demand_mw > 1e-9 && satisfaction_ratio < 1.0 - 1e-9;

        let power_changed = (satisfaction_ratio - prev_ratio).abs() > 1e-9;
        let current_unlocked = tech_tree.as_ref().map_or(0, |t| t.unlocked_recipes.len());
        let tech_changed = current_unlocked != *last_unlocked_recipe_count;
        *last_unlocked_recipe_count = current_unlocked;

        if power_changed || tech_changed {
            for (idx, m) in slots.iter().enumerate() {
                let wake_for_power = power_changed
                    && m.enabled
                    && m.power_draw_mw > 1e-9
                    && matches!(
                        m.state,
                        ProductionState::Brownout | ProductionState::TurnedOn
                    );
                let wake_for_tech = tech_changed
                    && matches!(
                        m.state,
                        ProductionState::LockedRecipe | ProductionState::Idle
                    );
                if wake_for_power || wake_for_tech {
                    sleep_bitset.wake(idx);
                }
            }
        }

        let mut items_produced: BTreeMap<String, u32> = BTreeMap::new();
        let mut completed_research: Vec<String> = Vec::new();

        // Phase 1: Step awake machines straight through flat `slots`, packing Phase 2 metadata
        // into one reused Vec<u64>.
        let slot_meta = &mut runtime_cache.slot_meta;
        slot_meta.clear();
        slot_meta.reserve(slots.len());
        for (idx, machine) in slots.iter_mut().enumerate() {
            let is_storage = matches!(machine.kind, MachineKind::Storage);
            if sleep_bitset.is_awake(idx) {
                if !machine.enabled {
                    machine.state = ProductionState::TurnedOff;
                    sleep_bitset.sleep(idx);
                } else {
                    let requires_power = machine.power_draw_mw > 1e-9;
                    if requires_power && satisfaction_ratio <= 1e-9 {
                        machine.state = ProductionState::Brownout;
                    } else {
                        let effective_ratio = if requires_power {
                            satisfaction_ratio
                        } else {
                            1.0
                        };

                        let MachineNode {
                            kind,
                            input_buffer,
                            output_buffer,
                            buffer_capacity,
                            craft_progress,
                            in_progress_craft,
                            state,
                            ..
                        } = &mut **machine;

                        match kind {
                            MachineKind::Generator {
                                fuel_item_id,
                                ticks_per_fuel,
                                fuel_progress,
                                ..
                            } => {
                                if let Some(fid) = fuel_item_id {
                                    if *fuel_progress <= 0.0
                                        && let Some(avail) = input_buffer.get_mut(fid)
                                        && *avail > 0
                                    {
                                        *avail -= 1;
                                        if *avail == 0 {
                                            input_buffer.remove(fid);
                                        }
                                        *fuel_progress = (*ticks_per_fuel).max(1.0);
                                    }
                                    if *fuel_progress > 0.0 {
                                        *fuel_progress = (*fuel_progress - 1.0).max(0.0);
                                        *state = ProductionState::TurnedOn;
                                    } else {
                                        *state = ProductionState::Idle;
                                    }
                                } else {
                                    *state = ProductionState::TurnedOn;
                                }
                            }
                            MachineKind::Storage => {
                                if !input_buffer.is_empty() {
                                    let drained = std::mem::take(input_buffer);
                                    for (item, qty) in drained {
                                        *output_buffer.entry(item).or_insert(0) += qty;
                                    }
                                }
                                *state = ProductionState::TurnedOn;
                            }
                            MachineKind::Miner {
                                resource_item_id,
                                base_rate_per_tick,
                            } => {
                                let used: u32 = output_buffer.values().sum();
                                if used >= *buffer_capacity {
                                    *state = ProductionState::OutputFull;
                                } else {
                                    *craft_progress += *base_rate_per_tick * effective_ratio;
                                    let mut cur_used = used;
                                    let mut minted = 0_u32;
                                    while *craft_progress >= 1.0 - 1e-9
                                        && cur_used < *buffer_capacity
                                    {
                                        *craft_progress = (*craft_progress - 1.0).max(0.0);
                                        cur_used += 1;
                                        minted += 1;
                                    }
                                    if minted > 0 {
                                        Self::add_qty(
                                            output_buffer,
                                            resource_item_id.as_str(),
                                            minted,
                                        );
                                        Self::add_qty(
                                            &mut items_produced,
                                            resource_item_id.as_str(),
                                            minted,
                                        );
                                    }
                                    if cur_used >= *buffer_capacity {
                                        *craft_progress = craft_progress.min(1.0);
                                        *state = ProductionState::OutputFull;
                                    } else if is_brownout && requires_power {
                                        *state = ProductionState::Brownout;
                                    } else {
                                        *state = ProductionState::TurnedOn;
                                    }
                                }
                            }
                            MachineKind::Smelter {
                                recipe_id,
                                speed_multiplier,
                            }
                            | MachineKind::Assembler {
                                recipe_id,
                                speed_multiplier,
                            } => {
                                if let Some(rid) = recipe_id.as_deref() {
                                    if let Some(recipe) = recipes.get(rid) {
                                        let recipe_unlocked =
                                            match (&recipe.required_tech, &tech_tree) {
                                                (Some(tech_id), Some(tree)) => {
                                                    tree.is_unlocked(tech_id)
                                                }
                                                (Some(_), None) => false,
                                                (None, _) => true,
                                            };

                                        if !recipe_unlocked {
                                            *state = ProductionState::LockedRecipe;
                                        } else {
                                            Self::step_recipe_fields(
                                                input_buffer,
                                                output_buffer,
                                                *buffer_capacity,
                                                craft_progress,
                                                in_progress_craft,
                                                state,
                                                recipe,
                                                *speed_multiplier * effective_ratio,
                                                is_brownout && requires_power,
                                                &mut items_produced,
                                            );
                                        }
                                    } else {
                                        *state = ProductionState::Idle;
                                    }
                                } else {
                                    *state = ProductionState::Idle;
                                }
                            }
                            MachineKind::ResearchLab {
                                active_tech_id,
                                packs_per_tick,
                            } => {
                                if let (Some(tech_id), Some(tree)) =
                                    (active_tech_id.as_deref(), tech_tree.as_deref_mut())
                                {
                                    if tree.can_research(tech_id).is_ok() {
                                        *craft_progress += *packs_per_tick * effective_ratio;
                                        let mut any_consumed = false;
                                        while *craft_progress >= 1.0 - 1e-9 {
                                            let consumed = Self::try_consume_one_pack_for_tech(
                                                input_buffer,
                                                tech_id,
                                                tree,
                                                &mut completed_research,
                                            );
                                            if !consumed {
                                                *craft_progress = craft_progress.min(1.0);
                                                break;
                                            }
                                            any_consumed = true;
                                            *craft_progress = (*craft_progress - 1.0).max(0.0);
                                        }
                                        *state = if !any_consumed && *craft_progress < 1.0 {
                                            if is_brownout && requires_power {
                                                ProductionState::Brownout
                                            } else {
                                                ProductionState::Idle
                                            }
                                        } else if is_brownout && requires_power {
                                            ProductionState::Brownout
                                        } else {
                                            ProductionState::TurnedOn
                                        };
                                    } else {
                                        *state = ProductionState::Idle;
                                    }
                                } else {
                                    *state = ProductionState::Idle;
                                }
                            }
                        }

                        let sleep_now = Self::should_machine_sleep(machine);
                        sleep_bitset.set_awake(idx, !sleep_now);
                    }
                }
            }
            let used: u32 = if is_storage {
                machine.output_buffer.values().sum()
            } else {
                machine.input_buffer.values().sum()
            };
            slot_meta.push(Self::pack_slot_meta(
                machine.buffer_capacity.saturating_sub(used),
                !machine.output_buffer.is_empty(),
                is_storage,
                sleep_bitset.is_awake(idx),
            ));
        }

        // If a research lab completed a technology during Phase 1, wake any locked-recipe machines.
        if !completed_research.is_empty() {
            if let Some(tree) = tech_tree.as_ref() {
                *last_unlocked_recipe_count = tree.unlocked_recipes.len();
            }
            for (idx, m) in slots.iter().enumerate() {
                if matches!(m.state, ProductionState::LockedRecipe) {
                    sleep_bitset.wake(idx);
                    slot_meta[idx] |= SLOT_FLAG_AWAKE;
                }
            }
        }

        // Phase 2: Execute finite-throughput belt transfers directly via validated endpoint cache
        // and `slots` split_at_mut (0 BTreeMap lookups and 0 binary searches in steady state).
        let belt_endpoints = &mut runtime_cache.belt_endpoints;
        if belt_endpoints.len() != belts.len() {
            belt_endpoints.clear();
            belt_endpoints.resize(belts.len(), INVALID_ENDPOINT);
        }
        let mut items_moved_on_belts = 0_u32;
        let scratch_id = &mut runtime_cache.scratch_id;
        let scratch_multi = &mut runtime_cache.scratch_multi;
        for (b_idx, belt) in belts.values_mut().enumerate() {
            belt.moved_last_tick = 0;

            if belt.enabled && belt.items_per_tick > 0 && belt.from_machine != belt.to_machine {
                let Some((fi, ti)) =
                    Self::resolve_belt_endpoints(b_idx, belt, machine_order, belt_endpoints)
                else {
                    continue;
                };
                if fi == ti {
                    continue;
                }
                let fmeta = slot_meta[fi];
                let tmeta = slot_meta[ti];
                let dest_room = (tmeta & SLOT_ROOM_MASK) as u32;
                if (fmeta & SLOT_FLAG_HAS_OUT) == 0 || dest_room == 0 {
                    continue;
                }
                let (from_mut, to_mut) = Self::two_mut(&mut slots, fi, ti);
                let moved = Self::transfer_along_belt_refs(
                    from_mut,
                    to_mut,
                    (tmeta & SLOT_FLAG_IS_STORAGE) != 0,
                    belt.item_filter.as_deref(),
                    belt.items_per_tick.min(dest_room),
                    scratch_id,
                    scratch_multi,
                );
                belt.moved_last_tick = moved;
                belt.total_moved += u64::from(moved);
                items_moved_on_belts += moved;
                if moved > 0 {
                    Self::refresh_belt_endpoints_meta(
                        slot_meta,
                        sleep_bitset,
                        fi,
                        ti,
                        from_mut,
                        moved,
                    );
                }
            }
        }

        // Phase 3: Advance any standalone O(1) gap-compressed BeltTransportLine instances.
        for line in belt_lines.values_mut() {
            let _ = line.advance(1);
        }

        Some(FactoryTickReport {
            tick: *tick_count,
            total_generation_mw,
            total_demand_mw,
            satisfaction_ratio,
            is_brownout,
            items_moved_on_belts,
            items_produced,
            completed_research,
        })
    }

    /// `WorldDirector` Tier-3 background simulation (`DirectorTier::Tier3BackgroundSim`):
    /// advances production, fuel drain, and steady-state belt throughput analytically over `dt_secs`
    /// in $O(M + B)$ time without iterating tick-by-tick.
    pub fn advance_analytical_tier3(&mut self, dt_secs: f64) -> AnalyticalTier3Report {
        let dt = if dt_secs.is_finite() && dt_secs > 0.0 {
            dt_secs
        } else {
            0.0
        };
        let tps =
            if self.analytical_ticks_per_sec.is_finite() && self.analytical_ticks_per_sec > 0.0 {
                self.analytical_ticks_per_sec
            } else {
                DEFAULT_ANALYTICAL_TICKS_PER_SEC
            };
        let effective_ticks = dt * tps;

        if effective_ticks <= 0.0 {
            self.ensure_sleep_index_synced();
            let (_, _, satisfaction_ratio) = self.evaluate_power_grid();
            self.last_satisfaction_ratio = satisfaction_ratio;
            return AnalyticalTier3Report {
                dt_secs: dt,
                effective_ticks,
                satisfaction_ratio,
                items_produced: BTreeMap::new(),
                items_moved_on_belts: 0,
                awake_machines: self.sleep_bitset.awake_count(),
                sleeping_machines: self.sleep_bitset.sleeping_count(),
            };
        }

        self.tick_count = self
            .tick_count
            .saturating_add(effective_ticks.round().max(1.0) as u64);

        if let Some(report) = self.try_advance_analytical_tier3(dt, effective_ticks) {
            return report;
        }
        self.rebuild_sleep_index_preserving_state();
        self.runtime_cache.belt_endpoints.clear();
        self.try_advance_analytical_tier3(dt, effective_ticks)
            .expect("sleep index matches machines immediately after rebuild")
    }

    fn try_advance_analytical_tier3(
        &mut self,
        dt: f64,
        effective_ticks: f64,
    ) -> Option<AnalyticalTier3Report> {
        let Self {
            machines,
            belts,
            belt_lines,
            recipes,
            last_satisfaction_ratio,
            sleep_bitset,
            machine_order,
            runtime_cache,
            ..
        } = self;

        if machine_order.len() != machines.len() || sleep_bitset.len() != machines.len() {
            return None;
        }

        let mut total_generation_mw = 0.0;
        let mut total_demand_mw = 0.0;
        let mut slots: Vec<&mut MachineNode> = Vec::with_capacity(machines.len());
        for (idx, (key, m)) in machines.iter_mut().enumerate() {
            if key != &machine_order[idx] {
                return None;
            }
            Self::accumulate_power(m, &mut total_generation_mw, &mut total_demand_mw);
            slots.push(m);
        }

        let satisfaction_ratio = if total_demand_mw <= 1e-9 {
            1.0
        } else {
            (total_generation_mw / total_demand_mw).clamp(0.0, 1.0)
        };
        *last_satisfaction_ratio = satisfaction_ratio;

        let mut items_produced: BTreeMap<String, u32> = BTreeMap::new();
        let mut items_moved_on_belts = 0_u32;

        // Analytical machine pass directly over `slots`, packing Phase 2 metadata into one Vec<u64>.
        let slot_meta = &mut runtime_cache.slot_meta;
        slot_meta.clear();
        slot_meta.reserve(slots.len());
        for (idx, machine) in slots.iter_mut().enumerate() {
            let is_storage = matches!(machine.kind, MachineKind::Storage);
            if sleep_bitset.is_awake(idx) {
                if !machine.enabled {
                    machine.state = ProductionState::TurnedOff;
                    sleep_bitset.sleep(idx);
                } else {
                    let requires_power = machine.power_draw_mw > 1e-9;
                    if requires_power && satisfaction_ratio <= 1e-9 {
                        machine.state = ProductionState::Brownout;
                    } else {
                        let eff_ratio = if requires_power {
                            satisfaction_ratio
                        } else {
                            1.0
                        };

                        let MachineNode {
                            kind,
                            input_buffer,
                            output_buffer,
                            buffer_capacity,
                            craft_progress,
                            in_progress_craft,
                            state,
                            ..
                        } = &mut **machine;

                        match kind {
                            MachineKind::Generator {
                                fuel_item_id,
                                ticks_per_fuel,
                                fuel_progress,
                                ..
                            } => {
                                if let Some(fid) = fuel_item_id {
                                    let tpf = (*ticks_per_fuel).max(1.0);
                                    let mut rem_ticks = effective_ticks;
                                    if *fuel_progress > 0.0 {
                                        let burn = rem_ticks.min(*fuel_progress);
                                        *fuel_progress -= burn;
                                        rem_ticks -= burn;
                                    }
                                    if rem_ticks > 0.0
                                        && let Some(avail) = input_buffer.get_mut(fid)
                                        && *avail > 0
                                    {
                                        let total_fuel_ticks = f64::from(*avail) * tpf;
                                        if rem_ticks >= total_fuel_ticks {
                                            *avail = 0;
                                            *fuel_progress = 0.0;
                                        } else {
                                            let whole_consumed = (rem_ticks / tpf).floor() as u32;
                                            let leftover_ticks =
                                                rem_ticks - f64::from(whole_consumed) * tpf;
                                            *avail = avail.saturating_sub(whole_consumed);
                                            if leftover_ticks > 1e-9 && *avail > 0 {
                                                *avail -= 1;
                                                *fuel_progress = (tpf - leftover_ticks).max(0.0);
                                            }
                                        }
                                        if *avail == 0 {
                                            input_buffer.remove(fid);
                                        }
                                    }
                                    *state = if *fuel_progress > 0.0
                                        || input_buffer.get(fid).copied().unwrap_or(0) > 0
                                    {
                                        ProductionState::TurnedOn
                                    } else {
                                        ProductionState::Idle
                                    };
                                } else {
                                    *state = ProductionState::TurnedOn;
                                }
                            }
                            MachineKind::Miner {
                                resource_item_id,
                                base_rate_per_tick,
                            } => {
                                let used: u32 = output_buffer.values().sum();
                                let room = buffer_capacity.saturating_sub(used);
                                if room == 0 {
                                    *state = ProductionState::OutputFull;
                                } else {
                                    let total_prog = *craft_progress
                                        + *base_rate_per_tick * eff_ratio * effective_ticks;
                                    let whole = (total_prog.floor().max(0.0) as u32).min(room);
                                    *craft_progress = if whole >= room {
                                        0.0
                                    } else {
                                        (total_prog - f64::from(whole)).max(0.0)
                                    };
                                    if whole > 0 {
                                        Self::add_qty(
                                            output_buffer,
                                            resource_item_id.as_str(),
                                            whole,
                                        );
                                        Self::add_qty(
                                            &mut items_produced,
                                            resource_item_id.as_str(),
                                            whole,
                                        );
                                    }
                                    *state = if used + whole >= *buffer_capacity {
                                        ProductionState::OutputFull
                                    } else if requires_power && eff_ratio < 1.0 - 1e-9 {
                                        ProductionState::Brownout
                                    } else {
                                        ProductionState::TurnedOn
                                    };
                                }
                            }
                            MachineKind::Smelter {
                                recipe_id,
                                speed_multiplier,
                            }
                            | MachineKind::Assembler {
                                recipe_id,
                                speed_multiplier,
                            } => {
                                if let Some(rid) = recipe_id.as_deref()
                                    && let Some(recipe) = recipes.get(rid)
                                {
                                    if recipe.required_tech.is_some() {
                                        *state = ProductionState::LockedRecipe;
                                    } else {
                                        let ticks_req = recipe.ticks_required.max(1e-6);
                                        let out_batch: u32 =
                                            recipe.outputs.iter().map(|s| s.quantity).sum();
                                        let out_used: u32 = output_buffer.values().sum();
                                        let room = buffer_capacity.saturating_sub(out_used);
                                        let max_by_room =
                                            room.checked_div(out_batch).unwrap_or(u32::MAX);
                                        let max_by_inputs = recipe
                                            .inputs
                                            .iter()
                                            .filter(|ing| ing.quantity > 0)
                                            .map(|ing| {
                                                input_buffer
                                                    .get(&ing.item_id)
                                                    .copied()
                                                    .unwrap_or(0)
                                                    / ing.quantity
                                            })
                                            .min()
                                            .unwrap_or(u32::MAX);
                                        let in_flight = u32::from(*in_progress_craft);
                                        let total_possible =
                                            max_by_room.min(max_by_inputs + in_flight);
                                        if total_possible == 0 {
                                            *state = if max_by_room == 0 {
                                                ProductionState::OutputFull
                                            } else {
                                                ProductionState::Idle
                                            };
                                        } else {
                                            let total_prog = *craft_progress
                                                + *speed_multiplier * eff_ratio * effective_ticks;
                                            let crafts =
                                                ((total_prog / ticks_req).floor().max(0.0) as u32)
                                                    .min(total_possible);
                                            let new_inputs_needed =
                                                crafts.saturating_sub(in_flight);
                                            for ing in &recipe.inputs {
                                                let consume =
                                                    ing.quantity.saturating_mul(new_inputs_needed);
                                                if consume > 0
                                                    && let Some(slot) =
                                                        input_buffer.get_mut(&ing.item_id)
                                                {
                                                    *slot = slot.saturating_sub(consume);
                                                    if *slot == 0 {
                                                        input_buffer.remove(&ing.item_id);
                                                    }
                                                }
                                            }
                                            if crafts >= in_flight {
                                                *in_progress_craft = false;
                                            }
                                            *craft_progress = if crafts >= total_possible {
                                                0.0
                                            } else {
                                                (total_prog - f64::from(crafts) * ticks_req)
                                                    .max(0.0)
                                            };
                                            let mut added_out = 0_u32;
                                            for out in &recipe.outputs {
                                                let prod = out.quantity.saturating_mul(crafts);
                                                if prod > 0 {
                                                    added_out = added_out.saturating_add(prod);
                                                    Self::add_qty(
                                                        output_buffer,
                                                        out.item_id.as_str(),
                                                        prod,
                                                    );
                                                    Self::add_qty(
                                                        &mut items_produced,
                                                        out.item_id.as_str(),
                                                        prod,
                                                    );
                                                }
                                            }
                                            *state = if out_used.saturating_add(added_out)
                                                >= *buffer_capacity
                                            {
                                                ProductionState::OutputFull
                                            } else if crafts < total_possible {
                                                ProductionState::TurnedOn
                                            } else {
                                                ProductionState::Idle
                                            };
                                        }
                                    }
                                } else {
                                    *state = ProductionState::Idle;
                                }
                            }
                            MachineKind::Storage => {
                                if !input_buffer.is_empty() {
                                    let drained = std::mem::take(input_buffer);
                                    for (item, qty) in drained {
                                        *output_buffer.entry(item).or_insert(0) += qty;
                                    }
                                }
                                *state = ProductionState::TurnedOn;
                            }
                            MachineKind::ResearchLab { .. } => {
                                *state = ProductionState::Idle;
                            }
                        }

                        let sleep_now = Self::should_machine_sleep(machine);
                        sleep_bitset.set_awake(idx, !sleep_now);
                    }
                }
            }
            let used: u32 = if is_storage {
                machine.output_buffer.values().sum()
            } else {
                machine.input_buffer.values().sum()
            };
            slot_meta.push(Self::pack_slot_meta(
                machine.buffer_capacity.saturating_sub(used),
                !machine.output_buffer.is_empty(),
                is_storage,
                sleep_bitset.is_awake(idx),
            ));
        }

        // Single-pass analytical belt forwarding via validated endpoint cache and `slots`.
        let belt_endpoints = &mut runtime_cache.belt_endpoints;
        if belt_endpoints.len() != belts.len() {
            belt_endpoints.clear();
            belt_endpoints.resize(belts.len(), INVALID_ENDPOINT);
        }
        let scratch_id = &mut runtime_cache.scratch_id;
        let scratch_multi = &mut runtime_cache.scratch_multi;
        for (b_idx, belt) in belts.values_mut().enumerate() {
            belt.moved_last_tick = 0;
            if belt.enabled && belt.items_per_tick > 0 && belt.from_machine != belt.to_machine {
                let cap = (f64::from(belt.items_per_tick) * effective_ticks)
                    .floor()
                    .max(0.0) as u32;
                if cap == 0 {
                    continue;
                }
                let Some((fi, ti)) =
                    Self::resolve_belt_endpoints(b_idx, belt, machine_order, belt_endpoints)
                else {
                    continue;
                };
                if fi == ti {
                    continue;
                }
                let fmeta = slot_meta[fi];
                let tmeta = slot_meta[ti];
                let dest_room = (tmeta & SLOT_ROOM_MASK) as u32;
                if (fmeta & SLOT_FLAG_HAS_OUT) == 0 || dest_room == 0 {
                    continue;
                }
                let (from_mut, to_mut) = Self::two_mut(&mut slots, fi, ti);
                let moved = Self::transfer_along_belt_refs(
                    from_mut,
                    to_mut,
                    (tmeta & SLOT_FLAG_IS_STORAGE) != 0,
                    belt.item_filter.as_deref(),
                    cap.min(dest_room),
                    scratch_id,
                    scratch_multi,
                );
                belt.moved_last_tick = moved;
                belt.total_moved = belt.total_moved.saturating_add(u64::from(moved));
                items_moved_on_belts = items_moved_on_belts.saturating_add(moved);
                if moved > 0 {
                    Self::refresh_belt_endpoints_meta(
                        slot_meta,
                        sleep_bitset,
                        fi,
                        ti,
                        from_mut,
                        moved,
                    );
                }
            }
        }

        // Advance any attached O(1) BeltTransportLines by `effective_ticks`.
        let line_steps = effective_ticks.floor().max(0.0) as u32;
        if line_steps > 0 {
            for line in belt_lines.values_mut() {
                let _ = line.advance(line_steps);
            }
        }

        Some(AnalyticalTier3Report {
            dt_secs: dt,
            effective_ticks,
            satisfaction_ratio,
            items_produced,
            items_moved_on_belts,
            awake_machines: sleep_bitset.awake_count(),
            sleeping_machines: sleep_bitset.sleeping_count(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_recipe_fields(
        input_buffer: &mut BTreeMap<String, u32>,
        output_buffer: &mut BTreeMap<String, u32>,
        buffer_capacity: u32,
        craft_progress: &mut f64,
        in_progress_craft: &mut bool,
        state: &mut ProductionState,
        recipe: &FactoryRecipe,
        progress_delta: f64,
        is_brownout: bool,
        items_produced: &mut BTreeMap<String, u32>,
    ) {
        let ticks_needed = recipe.ticks_required.max(1e-6);
        let output_batch_total: u32 = recipe.outputs.iter().map(|s| s.quantity).sum();
        let mut out_used: u32 = output_buffer.values().sum();

        if !*in_progress_craft {
            let has_inputs = recipe.inputs.iter().all(|ing| {
                input_buffer.get(&ing.item_id).copied().unwrap_or(0) >= ing.quantity
            });
            let room = buffer_capacity.saturating_sub(out_used);
            if !has_inputs {
                *state = ProductionState::Idle;
                return;
            }
            if room < output_batch_total {
                *state = ProductionState::OutputFull;
                return;
            }
            for ing in &recipe.inputs {
                if ing.quantity == 0 {
                    continue;
                }
                if let Some(count) = input_buffer.get_mut(&ing.item_id) {
                    *count -= ing.quantity;
                    if *count == 0 {
                        input_buffer.remove(&ing.item_id);
                    }
                }
            }
            *in_progress_craft = true;
        }

        *craft_progress += progress_delta;

        while *in_progress_craft && *craft_progress >= ticks_needed - 1e-9 {
            let room = buffer_capacity.saturating_sub(out_used);
            if room < output_batch_total {
                *craft_progress = ticks_needed;
                *state = ProductionState::OutputFull;
                return;
            }

            *craft_progress = (*craft_progress - ticks_needed).max(0.0);
            *in_progress_craft = false;

            for out in &recipe.outputs {
                if out.quantity > 0 {
                    out_used += out.quantity;
                    Self::add_qty(output_buffer, out.item_id.as_str(), out.quantity);
                    Self::add_qty(items_produced, out.item_id.as_str(), out.quantity);
                }
            }

            let has_next_inputs = recipe.inputs.iter().all(|ing| {
                input_buffer.get(&ing.item_id).copied().unwrap_or(0) >= ing.quantity
            });
            let next_room = buffer_capacity.saturating_sub(out_used);
            if has_next_inputs && next_room >= output_batch_total && *craft_progress > 1e-9 {
                for ing in &recipe.inputs {
                    if let Some(count) = input_buffer.get_mut(&ing.item_id) {
                        *count -= ing.quantity;
                        if *count == 0 {
                            input_buffer.remove(&ing.item_id);
                        }
                    }
                }
                *in_progress_craft = true;
            }
        }

        *state = if is_brownout {
            ProductionState::Brownout
        } else {
            ProductionState::TurnedOn
        };
    }

    fn try_consume_one_pack_for_tech(
        input_buffer: &mut BTreeMap<String, u32>,
        tech_id: &str,
        tree: &mut TechResearchTree,
        completed_research: &mut Vec<String>,
    ) -> bool {
        let Some(needed_items) = tree.remaining_costs(tech_id) else {
            return false;
        };
        for (item_id, needed) in needed_items {
            if needed == 0 {
                continue;
            }
            if let Some(avail) = input_buffer.get_mut(&item_id)
                && *avail > 0
            {
                *avail -= 1;
                if *avail == 0 {
                    input_buffer.remove(&item_id);
                }
                if let Ok(done) = tree.contribute_packs(tech_id, &item_id, 1)
                    && done
                {
                    completed_research.push(tech_id.to_string());
                }
                return true;
            }
        }
        false
    }

    fn transfer_along_belt_refs(
        from_mut: &mut MachineNode,
        to_mut: &mut MachineNode,
        to_is_storage: bool,
        item_filter: Option<&str>,
        budget: u32,
        scratch_id: &mut String,
        scratch_multi: &mut Vec<(String, u32)>,
    ) -> u32 {
        if budget == 0 || from_mut.output_buffer.is_empty() {
            return 0;
        }
        let target_buf = if to_is_storage {
            &mut to_mut.output_buffer
        } else {
            &mut to_mut.input_buffer
        };

        if let Some(filter) = item_filter {
            let take = {
                let Some(slot) = from_mut.output_buffer.get_mut(filter) else {
                    return 0;
                };
                let take = (*slot).min(budget);
                *slot -= take;
                if *slot == 0 {
                    from_mut.output_buffer.remove(filter);
                }
                take
            };
            if take == 0 {
                return 0;
            }
            Self::add_qty(target_buf, filter, take);
            return take;
        }

        if from_mut.output_buffer.len() == 1 {
            let (take, empty) = if let Some((item_id, qty)) = from_mut.output_buffer.iter_mut().next() {
                let take = (*qty).min(budget);
                if take == 0 {
                    return 0;
                }
                scratch_id.clear();
                scratch_id.push_str(item_id.as_str());
                *qty -= take;
                (take, *qty == 0)
            } else {
                return 0;
            };
            if empty {
                from_mut.output_buffer.clear();
            }
            Self::add_qty(target_buf, scratch_id.as_str(), take);
            return take;
        }

        let mut rem = budget;
        scratch_multi.clear();
        for (item_id, &qty) in &from_mut.output_buffer {
            let take = qty.min(rem);
            if take > 0 {
                scratch_multi.push((item_id.clone(), take));
                rem -= take;
                if rem == 0 {
                    break;
                }
            }
        }
        if scratch_multi.is_empty() {
            return 0;
        }
        let mut total_moved = 0_u32;
        for (item_id, qty) in scratch_multi.iter() {
            if let Some(slot) = from_mut.output_buffer.get_mut(item_id) {
                *slot -= *qty;
                if *slot == 0 {
                    from_mut.output_buffer.remove(item_id);
                }
                total_moved += *qty;
            }
        }
        for (item_id, qty) in scratch_multi.drain(..) {
            *target_buf.entry(item_id).or_insert(0) += qty;
        }
        total_moved
    }


}

/// Research discipline mirroring `Factory.Research.Category.*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ResearchCategory {
    Logistics,
    Power,
    Production,
    Research,
}

/// Single technology node in a [`TechResearchTree`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TechNode {
    pub id: String,
    pub name: String,
    pub category: ResearchCategory,
    #[serde(default)]
    pub prerequisites: Vec<String>,
    pub costs: Vec<RecipeIngredient>,
    #[serde(default)]
    pub progress_submitted: BTreeMap<String, u32>,
    #[serde(default)]
    pub unlocked_recipes: Vec<String>,
    #[serde(default)]
    pub unlocked_tags: Vec<String>,
    pub completed: bool,
}

impl TechNode {
    /// Creates an uncompleted technology node with the given research pack costs and recipe unlocks.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        category: ResearchCategory,
        prerequisites: Vec<String>,
        costs: Vec<RecipeIngredient>,
        unlocked_recipes: Vec<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            category,
            prerequisites,
            costs,
            progress_submitted: BTreeMap::new(),
            unlocked_recipes,
            unlocked_tags: Vec::new(),
            completed: false,
        }
    }

    /// Attaches gameplay tags unlocked upon completing this technology.
    #[must_use]
    pub fn with_unlocked_tags(mut self, tags: Vec<String>) -> Self {
        self.unlocked_tags = tags;
        self
    }

    /// Returns `true` when all pack/ingredient costs have been satisfied.
    #[must_use]
    pub fn is_cost_satisfied(&self) -> bool {
        self.costs.iter().all(|c| {
            self.progress_submitted
                .get(&c.item_id)
                .copied()
                .unwrap_or(0)
                >= c.quantity
        })
    }
}

/// Prerequisite-DAG technology progression unlocking factory recipes and gameplay tags.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TechResearchTree {
    pub nodes: BTreeMap<String, TechNode>,
    pub unlocked_recipes: BTreeSet<String>,
    pub unlocked_tags: GameplayTagContainer,
}

impl TechResearchTree {
    /// Creates an empty technology research tree.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a technology node.
    pub fn register(&mut self, node: TechNode) {
        if node.completed {
            for r in &node.unlocked_recipes {
                self.unlocked_recipes.insert(r.clone());
            }
            for t in &node.unlocked_tags {
                self.unlocked_tags.insert(t.as_str().into());
            }
        }
        self.nodes.insert(node.id.clone(), node);
    }

    /// Validates that `tech_id` exists, is not already completed, and has all prerequisites researched.
    pub fn can_research(&self, tech_id: &str) -> Result<(), FactoryError> {
        let node = self
            .nodes
            .get(tech_id)
            .ok_or_else(|| FactoryError::UnknownTech(tech_id.to_string()))?;
        if node.completed {
            return Err(FactoryError::TechAlreadyCompleted(tech_id.to_string()));
        }
        for prereq in &node.prerequisites {
            let done = self.nodes.get(prereq).is_some_and(|n| n.completed);
            if !done {
                return Err(FactoryError::MissingTechPrerequisite(
                    tech_id.to_string(),
                    prereq.clone(),
                ));
            }
        }
        Ok(())
    }

    /// Returns `true` if `tech_id` has been completed.
    #[must_use]
    pub fn is_unlocked(&self, tech_id: &str) -> bool {
        self.nodes.get(tech_id).is_some_and(|n| n.completed)
    }

    /// Returns `true` if `recipe_id` has been unlocked by researched technologies.
    #[must_use]
    pub fn is_recipe_unlocked(&self, recipe_id: &str) -> bool {
        self.unlocked_recipes.contains(recipe_id)
    }

    /// Returns remaining `(item_id, missing_qty)` pairs needed to complete `tech_id`.
    #[must_use]
    pub fn remaining_costs(&self, tech_id: &str) -> Option<Vec<(String, u32)>> {
        let node = self.nodes.get(tech_id)?;
        let out = node
            .costs
            .iter()
            .filter_map(|c| {
                let submitted = node
                    .progress_submitted
                    .get(&c.item_id)
                    .copied()
                    .unwrap_or(0);
                let rem = c.quantity.saturating_sub(submitted);
                (rem > 0).then_some((c.item_id.clone(), rem))
            })
            .collect();
        Some(out)
    }

    /// Contributes `quantity` units of research pack `item_id` toward `tech_id`.
    ///
    /// Returns `Ok(true)` if the technology completed on this call.
    pub fn contribute_packs(
        &mut self,
        tech_id: &str,
        item_id: &str,
        quantity: u32,
    ) -> Result<bool, FactoryError> {
        self.can_research(tech_id)?;

        let node = self
            .nodes
            .get_mut(tech_id)
            .ok_or_else(|| FactoryError::UnknownTech(tech_id.to_string()))?;

        if let Some(cost) = node.costs.iter().find(|c| c.item_id == item_id) {
            let entry = node
                .progress_submitted
                .entry(item_id.to_string())
                .or_insert(0);
            *entry = (*entry).saturating_add(quantity).min(cost.quantity);
        }

        if node.is_cost_satisfied() {
            node.completed = true;
            let recipes = node.unlocked_recipes.clone();
            let tags = node.unlocked_tags.clone();
            for r in recipes {
                self.unlocked_recipes.insert(r);
            }
            for t in tags {
                self.unlocked_tags.insert(t.as_str().into());
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Atomically consumes all remaining research packs required by `tech_id` from `inventory`
    /// and completes the technology.
    pub fn unlock_from_inventory(
        &mut self,
        tech_id: &str,
        inventory: &mut Inventory,
    ) -> Result<(), FactoryError> {
        self.can_research(tech_id)?;
        let remaining = self
            .remaining_costs(tech_id)
            .ok_or_else(|| FactoryError::UnknownTech(tech_id.to_string()))?;

        for (item_id, needed) in &remaining {
            let available = inventory.count(item_id);
            if available < *needed {
                return Err(FactoryError::InsufficientResearchPacks {
                    item_id: item_id.clone(),
                    needed: *needed,
                    available,
                });
            }
        }

        for (item_id, needed) in remaining {
            if needed > 0 {
                let _ = inventory.remove_item(&item_id, needed);
                let _ = self.contribute_packs(tech_id, &item_id, needed)?;
            }
        }

        if let Some(node) = self.nodes.get_mut(tech_id)
            && !node.completed
            && node.is_cost_satisfied()
        {
            node.completed = true;
            let recipes = node.unlocked_recipes.clone();
            let tags = node.unlocked_tags.clone();
            for r in recipes {
                self.unlocked_recipes.insert(r);
            }
            for t in tags {
                self.unlocked_tags.insert(t.as_str().into());
            }
        }

        Ok(())
    }
}

/// Enemy definition used by [`HordeWaveDirector`] point-budget wave composition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnemyArchetype {
    pub id: String,
    pub threat_weight: u32,
    pub min_wave: u32,
    pub is_boss: bool,
    pub spawn_weight: u32,
}

/// Current lifecycle phase of a [`HordeWaveDirector`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum WavePhase {
    Idle,
    Intermission { remaining_secs: f32 },
    Active,
    Completed,
}

/// Tuning parameters for [`HordeWaveDirector`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaveConfig {
    pub base_point_budget: u32,
    pub budget_per_wave_linear: u32,
    pub budget_growth_factor: f32,
    /// Boss wave occurs whenever `boss_wave_interval > 0 && wave % boss_wave_interval == 0`.
    pub boss_wave_interval: u32,
    pub boss_budget_multiplier: f32,
    pub grace_intermission_secs: f32,
    pub max_concurrent_alive: usize,
    pub spawn_interval_secs: f32,
    pub max_waves: Option<u32>,
}

impl Default for WaveConfig {
    fn default() -> Self {
        Self {
            base_point_budget: 10,
            budget_per_wave_linear: 5,
            budget_growth_factor: 1.15,
            boss_wave_interval: 5,
            boss_budget_multiplier: 1.5,
            grace_intermission_secs: 10.0,
            max_concurrent_alive: 24,
            spawn_interval_secs: 0.75,
            max_waves: None,
        }
    }
}

/// Concrete spawn instruction emitted by [`HordeWaveDirector`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpawnCommand {
    pub wave: u32,
    pub archetype_id: String,
    pub threat_weight: u32,
    pub is_boss: bool,
    pub spawn_point_index: usize,
}

/// Events emitted by [`HordeWaveDirector`] (mirrors `Wave.Events.On AI Die` / `On All AI Dead`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WaveEvent {
    WaveStarted {
        wave: u32,
        budget: u32,
        is_boss_wave: bool,
    },
    EnemySpawned(SpawnCommand),
    EnemyDied {
        archetype_id: String,
        remaining_alive: usize,
        remaining_budget: u32,
    },
    WaveCleared {
        wave: u32,
    },
    IntermissionStarted {
        next_wave: u32,
        duration_secs: f32,
    },
    MatchVictory {
        final_wave: u32,
    },
}

/// Deterministic point-budgeted horde/zombie wave director with boss cadence and grace intermissions.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HordeWaveDirector {
    pub config: WaveConfig,
    pub archetypes: Vec<EnemyArchetype>,
    pub spawn_point_count: usize,
    rng: DeterministicRng,
    current_wave: u32,
    most_waves_survived: u32,
    phase: WavePhase,
    remaining_budget: u32,
    alive_enemies: usize,
    spawn_timer: f32,
    boss_pending_this_wave: bool,
    total_kills: u64,
}

impl HordeWaveDirector {
    /// Creates a new deterministic [`HordeWaveDirector`].
    #[must_use]
    pub fn new(
        config: WaveConfig,
        archetypes: Vec<EnemyArchetype>,
        spawn_point_count: usize,
        seed: u64,
    ) -> Self {
        Self {
            config,
            archetypes,
            spawn_point_count: spawn_point_count.max(1),
            rng: DeterministicRng::new(seed),
            current_wave: 0,
            most_waves_survived: 0,
            phase: WavePhase::Idle,
            remaining_budget: 0,
            alive_enemies: 0,
            spawn_timer: 0.0,
            boss_pending_this_wave: false,
            total_kills: 0,
        }
    }

    #[must_use]
    pub const fn current_wave(&self) -> u32 {
        self.current_wave
    }

    #[must_use]
    pub const fn most_waves_survived(&self) -> u32 {
        self.most_waves_survived
    }

    #[must_use]
    pub const fn phase(&self) -> WavePhase {
        self.phase
    }

    #[must_use]
    pub const fn remaining_budget(&self) -> u32 {
        self.remaining_budget
    }

    #[must_use]
    pub const fn alive_enemies(&self) -> usize {
        self.alive_enemies
    }

    #[must_use]
    pub const fn total_kills(&self) -> u64 {
        self.total_kills
    }

    /// Returns `true` when `wave` falls on the configured boss cadence.
    #[must_use]
    pub const fn is_boss_wave(&self, wave: u32) -> bool {
        wave > 0
            && self.config.boss_wave_interval > 0
            && wave.is_multiple_of(self.config.boss_wave_interval)
    }

    /// Computes the total point budget allocated for `wave`.
    #[must_use]
    pub fn compute_wave_budget(&self, wave: u32) -> u32 {
        if wave == 0 {
            return 0;
        }
        let exp = (wave - 1) as i32;
        let scaled =
            (self.config.base_point_budget as f32) * self.config.budget_growth_factor.powi(exp);
        let linear = (self.config.budget_per_wave_linear as f32) * ((wave - 1) as f32);
        let mut total = (scaled + linear).round().max(1.0);
        if self.is_boss_wave(wave) {
            total *= self.config.boss_budget_multiplier.max(1.0);
        }
        total.round().max(1.0) as u32
    }

    /// Starts Wave 1 immediately.
    pub fn start(&mut self) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        self.begin_wave(1, &mut events);
        events
    }

    /// Starts in a grace intermission preceding Wave 1.
    pub fn start_with_intermission(&mut self) -> Vec<WaveEvent> {
        let duration = self.config.grace_intermission_secs.max(0.0);
        self.current_wave = 0;
        self.phase = WavePhase::Intermission {
            remaining_secs: duration,
        };
        vec![WaveEvent::IntermissionStarted {
            next_wave: 1,
            duration_secs: duration,
        }]
    }

    /// Skips any active grace intermission and begins the next wave immediately.
    pub fn skip_intermission(&mut self) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        if matches!(self.phase, WavePhase::Intermission { .. }) {
            let next_wave = self.current_wave + 1;
            self.begin_wave(next_wave, &mut events);
        }
        events
    }

    /// Advances intermission countdowns and spawns budget-permitted enemies.
    pub fn tick(&mut self, dt_secs: f32) -> Vec<WaveEvent> {
        let dt = dt_secs.max(0.0);
        let mut events = Vec::new();

        match self.phase {
            WavePhase::Idle | WavePhase::Completed => return events,
            WavePhase::Intermission { remaining_secs } => {
                let next_rem = remaining_secs - dt;
                if next_rem <= 0.0 {
                    let next_wave = self.current_wave + 1;
                    self.begin_wave(next_wave, &mut events);
                } else {
                    self.phase = WavePhase::Intermission {
                        remaining_secs: next_rem,
                    };
                    return events;
                }
            }
            WavePhase::Active => {}
        }

        if self.phase == WavePhase::Active {
            self.spawn_timer = (self.spawn_timer - dt).max(0.0);
            while self.spawn_timer <= 0.0
                && self.remaining_budget > 0
                && self.alive_enemies < self.config.max_concurrent_alive.max(1)
            {
                if let Some(cmd) = self.try_spend_next_spawn() {
                    self.alive_enemies += 1;
                    events.push(WaveEvent::EnemySpawned(cmd));
                    self.spawn_timer += self.config.spawn_interval_secs.max(0.01);
                    if self.config.spawn_interval_secs <= 0.0 {
                        // Allow instant burst fills when spawn_interval_secs == 0.0.
                        self.spawn_timer = 0.0;
                    }
                } else {
                    // Remaining budget cannot afford any eligible archetype; close remainder cleanly.
                    self.remaining_budget = 0;
                    break;
                }
            }

            if self.remaining_budget == 0 && self.alive_enemies == 0 {
                self.finish_active_wave(&mut events);
            }
        }

        events
    }

    /// Notifies the director that an enemy died (mirrors `Wave.Events.On AI Die`).
    pub fn notify_enemy_died(&mut self, archetype_id: &str) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        if self.alive_enemies > 0 {
            self.alive_enemies -= 1;
            self.total_kills += 1;
        }
        events.push(WaveEvent::EnemyDied {
            archetype_id: archetype_id.to_string(),
            remaining_alive: self.alive_enemies,
            remaining_budget: self.remaining_budget,
        });

        // Clear any unspendable dust remaining in budget when last enemy falls.
        if self.phase == WavePhase::Active
            && self.alive_enemies == 0
            && !self.has_affordable_archetype()
        {
            self.remaining_budget = 0;
            self.finish_active_wave(&mut events);
        }

        events
    }

    fn begin_wave(&mut self, wave: u32, events: &mut Vec<WaveEvent>) {
        if let Some(max_w) = self.config.max_waves
            && wave > max_w
        {
            self.phase = WavePhase::Completed;
            events.push(WaveEvent::MatchVictory { final_wave: max_w });
            return;
        }

        let is_boss = self.is_boss_wave(wave);
        let budget = self.compute_wave_budget(wave);
        self.current_wave = wave;
        self.phase = WavePhase::Active;
        self.remaining_budget = budget;
        self.alive_enemies = 0;
        self.spawn_timer = 0.0;
        self.boss_pending_this_wave = is_boss;

        events.push(WaveEvent::WaveStarted {
            wave,
            budget,
            is_boss_wave: is_boss,
        });
    }

    fn finish_active_wave(&mut self, events: &mut Vec<WaveEvent>) {
        let cleared_wave = self.current_wave;
        self.most_waves_survived = self.most_waves_survived.max(cleared_wave);
        events.push(WaveEvent::WaveCleared { wave: cleared_wave });

        if let Some(max_w) = self.config.max_waves
            && cleared_wave >= max_w
        {
            self.phase = WavePhase::Completed;
            events.push(WaveEvent::MatchVictory {
                final_wave: cleared_wave,
            });
            return;
        }

        let duration = self.config.grace_intermission_secs.max(0.0);
        self.phase = WavePhase::Intermission {
            remaining_secs: duration,
        };
        events.push(WaveEvent::IntermissionStarted {
            next_wave: cleared_wave + 1,
            duration_secs: duration,
        });
    }

    fn has_affordable_archetype(&self) -> bool {
        self.archetypes.iter().any(|a| {
            a.min_wave <= self.current_wave
                && a.threat_weight > 0
                && a.threat_weight <= self.remaining_budget
        })
    }

    fn try_spend_next_spawn(&mut self) -> Option<SpawnCommand> {
        let wave = self.current_wave;
        let budget = self.remaining_budget;

        let mut candidates: Vec<&EnemyArchetype> = if self.boss_pending_this_wave {
            let bosses: Vec<&EnemyArchetype> = self
                .archetypes
                .iter()
                .filter(|a| {
                    a.is_boss
                        && a.min_wave <= wave
                        && a.threat_weight > 0
                        && a.threat_weight <= budget
                })
                .collect();
            if !bosses.is_empty() {
                bosses
            } else {
                self.boss_pending_this_wave = false;
                Self::eligible_non_boss_or_any(&self.archetypes, wave, budget)
            }
        } else {
            Self::eligible_non_boss_or_any(&self.archetypes, wave, budget)
        };

        if candidates.is_empty() {
            return None;
        }

        candidates.sort_by(|a, b| a.id.cmp(&b.id));
        let total_w: u64 = candidates
            .iter()
            .map(|a| u64::from(a.spawn_weight.max(1)))
            .sum();
        let mut pick = self.rng.next_u64() % total_w;
        let mut chosen = candidates[0];
        for cand in candidates {
            let w = u64::from(cand.spawn_weight.max(1));
            if pick < w {
                chosen = cand;
                break;
            }
            pick -= w;
        }

        let chosen_id = chosen.id.clone();
        let chosen_weight = chosen.threat_weight;
        let chosen_is_boss = chosen.is_boss;

        let spawn_point_index = (self.rng.next_u64() as usize) % self.spawn_point_count.max(1);
        let cmd = SpawnCommand {
            wave,
            archetype_id: chosen_id,
            threat_weight: chosen_weight,
            is_boss: chosen_is_boss,
            spawn_point_index,
        };

        self.remaining_budget -= chosen_weight;
        if chosen_is_boss {
            self.boss_pending_this_wave = false;
        }
        Some(cmd)
    }

    fn eligible_non_boss_or_any(
        archetypes: &[EnemyArchetype],
        wave: u32,
        budget: u32,
    ) -> Vec<&EnemyArchetype> {
        let non_boss: Vec<&EnemyArchetype> = archetypes
            .iter()
            .filter(|a| {
                !a.is_boss && a.min_wave <= wave && a.threat_weight > 0 && a.threat_weight <= budget
            })
            .collect();
        if !non_boss.is_empty() {
            non_boss
        } else {
            archetypes
                .iter()
                .filter(|a| a.min_wave <= wave && a.threat_weight > 0 && a.threat_weight <= budget)
                .collect()
        }
    }
}

/// Scoring event feeding into [`ScorestreakTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScoreEvent {
    Kill { points: u32 },
    Assist { points: u32 },
    Objective { points: u32 },
    Bonus { points: u32 },
}

impl ScoreEvent {
    #[must_use]
    pub const fn points(self) -> u32 {
        match self {
            Self::Kill { points }
            | Self::Assist { points }
            | Self::Objective { points }
            | Self::Bonus { points } => points,
        }
    }
}

/// Tactical scorestreak reward unlocked at a cumulative single-life point threshold.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ScorestreakReward {
    pub id: String,
    pub name: String,
    pub point_threshold: u32,
}

/// Emitted whenever a [`ScorestreakReward`] threshold is reached.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScorestreakUnlockEvent {
    pub reward_id: String,
    pub name: String,
    pub threshold: u32,
    pub current_points: u32,
}

/// Configuration controlling scorestreak reset and wrap-around rules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScorestreakConfig {
    /// If `true`, unredeemed earned rewards are cleared on death; if `false` (default CoD rule),
    /// only streak point progress and per-life unlock tracking reset while earned charges remain usable.
    pub clear_ready_on_death: bool,
    /// If `true`, crossing the highest configured threshold resets `current_points` by that max
    /// threshold to allow looping streaks within a single life.
    pub loop_on_max_threshold: bool,
}

/// Call-of-Duty / Hyper-style scorestreak tracker accumulating points across kills, assists,
/// and objectives without resetting on assists, and resetting cleanly on death.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScorestreakTracker {
    pub config: ScorestreakConfig,
    /// Configured rewards sorted deterministically by `(point_threshold, id)`.
    pub rewards: Vec<ScorestreakReward>,
    current_points: u32,
    lifetime_points: u64,
    kills_this_life: u32,
    assists_this_life: u32,
    deaths: u32,
    unlocked_this_life: BTreeSet<String>,
    ready_queue: VecDeque<String>,
}

impl ScorestreakTracker {
    /// Creates a new tracker with the given rewards sorted by ascending `point_threshold`.
    #[must_use]
    pub fn new(mut rewards: Vec<ScorestreakReward>, config: ScorestreakConfig) -> Self {
        rewards.sort_by(|a, b| {
            a.point_threshold
                .cmp(&b.point_threshold)
                .then_with(|| a.id.cmp(&b.id))
        });
        Self {
            config,
            rewards,
            current_points: 0,
            lifetime_points: 0,
            kills_this_life: 0,
            assists_this_life: 0,
            deaths: 0,
            unlocked_this_life: BTreeSet::new(),
            ready_queue: VecDeque::new(),
        }
    }

    #[must_use]
    pub const fn current_points(&self) -> u32 {
        self.current_points
    }

    #[must_use]
    pub const fn lifetime_points(&self) -> u64 {
        self.lifetime_points
    }

    #[must_use]
    pub const fn kills_this_life(&self) -> u32 {
        self.kills_this_life
    }

    #[must_use]
    pub const fn assists_this_life(&self) -> u32 {
        self.assists_this_life
    }

    #[must_use]
    pub const fn deaths(&self) -> u32 {
        self.deaths
    }

    /// Returns `true` if `reward_id` has been unlocked during the current life.
    #[must_use]
    pub fn is_unlocked_this_life(&self, reward_id: &str) -> bool {
        self.unlocked_this_life.contains(reward_id)
    }

    /// Returns the ordered queue of ready-to-activate reward IDs.
    #[must_use]
    pub fn ready_rewards(&self) -> &VecDeque<String> {
        &self.ready_queue
    }

    /// Records a combat or objective score event without resetting on assists, returning any newly
    /// unlocked tactical rewards in ascending threshold order.
    pub fn record_event(&mut self, event: ScoreEvent) -> Vec<ScorestreakUnlockEvent> {
        let pts = event.points();
        match event {
            ScoreEvent::Kill { .. } => {
                self.kills_this_life = self.kills_this_life.saturating_add(1)
            }
            ScoreEvent::Assist { .. } => {
                // Assists contribute points and preserve the active streak cleanly.
                self.assists_this_life = self.assists_this_life.saturating_add(1);
            }
            ScoreEvent::Objective { .. } | ScoreEvent::Bonus { .. } => {}
        }

        self.current_points = self.current_points.saturating_add(pts);
        self.lifetime_points = self.lifetime_points.saturating_add(u64::from(pts));

        let mut unlocks = Vec::new();
        self.evaluate_thresholds(&mut unlocks);

        if self.config.loop_on_max_threshold
            && let Some(max_t) = self.rewards.last().map(|r| r.point_threshold)
            && max_t > 0
        {
            while self.current_points >= max_t {
                self.current_points -= max_t;
                self.unlocked_this_life.clear();
                self.evaluate_thresholds(&mut unlocks);
            }
        }

        unlocks
    }

    fn evaluate_thresholds(&mut self, unlocks: &mut Vec<ScorestreakUnlockEvent>) {
        for reward in &self.rewards {
            if self.current_points >= reward.point_threshold
                && self.unlocked_this_life.insert(reward.id.clone())
            {
                self.ready_queue.push_back(reward.id.clone());
                unlocks.push(ScorestreakUnlockEvent {
                    reward_id: reward.id.clone(),
                    name: reward.name.clone(),
                    threshold: reward.point_threshold,
                    current_points: self.current_points,
                });
            }
        }
    }

    /// Activates/deploys the next matching `reward_id` from `ready_queue`.
    pub fn consume_reward(&mut self, reward_id: &str) -> bool {
        if let Some(pos) = self.ready_queue.iter().position(|id| id == reward_id) {
            self.ready_queue.remove(pos);
            true
        } else {
            false
        }
    }

    /// Pops the oldest ready reward from `ready_queue`.
    pub fn pop_next_ready(&mut self) -> Option<String> {
        self.ready_queue.pop_front()
    }

    /// Resets single-life scorestreak progression cleanly on player death.
    pub fn on_death(&mut self) {
        self.deaths = self.deaths.saturating_add(1);
        self.current_points = 0;
        self.kills_this_life = 0;
        self.assists_this_life = 0;
        self.unlocked_this_life.clear();
        if self.config.clear_ready_on_death {
            self.ready_queue.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ItemCatalog, ItemCategory, ItemDef, ItemRarity};

    fn research_catalog() -> ItemCatalog {
        let mut catalog = ItemCatalog::new();
        for (id, name) in [
            ("Items.Resource.Research.Red_Pack", "Red Science Pack"),
            ("Items.Resource.Research.Blue_Pack", "Blue Science Pack"),
            ("Items.Resource.Research.Yellow_Pack", "Yellow Science Pack"),
        ] {
            catalog.register(ItemDef {
                id: id.into(),
                name: name.into(),
                category: ItemCategory::Material,
                rarity: ItemRarity::Uncommon,
                max_stack: 100,
                weight: 0.2,
                equip_slot: None,
                equip_effects: vec![],
                granted_ability: None,
            });
        }
        catalog
    }

    #[test]
    fn factory_network_belt_throughput_brownout_throttle_and_tech_unlocks() {
        let mut net = FactoryNetwork::new();

        // Recipes: iron_ore -> iron_plate (always available); copper+iron -> ammo (tech-gated)
        net.register_recipe(FactoryRecipe {
            id: "smelt_iron".into(),
            inputs: vec![RecipeIngredient {
                item_id: "iron_ore".into(),
                quantity: 1,
            }],
            outputs: vec![ItemStack {
                item_id: "iron_plate".into(),
                quantity: 1,
            }],
            ticks_required: 1.0,
            required_tech: None,
        });
        net.register_recipe(FactoryRecipe {
            id: "Recipe.Factory.Ammo_9mm".into(),
            inputs: vec![RecipeIngredient {
                item_id: "iron_plate".into(),
                quantity: 2,
            }],
            outputs: vec![ItemStack {
                item_id: "ammo_9mm".into(),
                quantity: 4,
            }],
            ticks_required: 1.0,
            required_tech: Some("Factory.Research.Technology.Assembly".into()),
        });

        // Machines: 50 MW BiomassBurner, Miner (30 MW), Smelter (30 MW), Assembler (40 MW) -> 100 MW demand
        net.add_machine(MachineNode::generator(
            "gen_1",
            GeneratorKind::BiomassBurner,
            50.0,
        ))
        .unwrap();
        net.add_machine(MachineNode::miner("miner_1", "iron_ore", 2.0, 30.0, 64))
            .unwrap();
        net.add_machine(MachineNode::smelter(
            "smelter_1",
            Some("smelt_iron".into()),
            1.0,
            30.0,
            64,
        ))
        .unwrap();
        net.add_machine(MachineNode::assembler(
            "assembler_1",
            Some("Recipe.Factory.Ammo_9mm".into()),
            1.0,
            40.0,
            64,
        ))
        .unwrap();
        net.add_machine(MachineNode::storage("box_1", 128)).unwrap();

        // Belts with finite throughput: Mk1 = 1 item/tick, Mk2 = 2 items/tick
        net.add_belt(BeltLink::new(
            "b_mine_smelt",
            "miner_1",
            "smelter_1",
            BeltTier::Mk1,
        ))
        .unwrap();
        net.add_belt(BeltLink::new(
            "b_smelt_assem",
            "smelter_1",
            "assembler_1",
            BeltTier::Mk2,
        ))
        .unwrap();
        net.add_belt(BeltLink::new(
            "b_assem_box",
            "assembler_1",
            "box_1",
            BeltTier::Mk2,
        ))
        .unwrap();

        let mut tree = TechResearchTree::new();
        tree.register(TechNode::new(
            "Factory.Research.Technology.Metallurgy",
            "Metallurgy",
            ResearchCategory::Production,
            vec![],
            vec![RecipeIngredient {
                item_id: "Items.Resource.Research.Red_Pack".into(),
                quantity: 5,
            }],
            vec!["smelt_iron".into()],
        ));
        tree.register(
            TechNode::new(
                "Factory.Research.Technology.Assembly",
                "Assembly",
                ResearchCategory::Production,
                vec!["Factory.Research.Technology.Metallurgy".into()],
                vec![RecipeIngredient {
                    item_id: "Items.Resource.Research.Red_Pack".into(),
                    quantity: 5,
                }],
                vec!["Recipe.Factory.Ammo_9mm".into()],
            )
            .with_unlocked_tags(vec!["Guides.Factory.Research.Unlocked".into()]),
        );

        // Cannot research Assembly before prerequisite Metallurgy.
        assert_eq!(
            tree.can_research("Factory.Research.Technology.Assembly"),
            Err(FactoryError::MissingTechPrerequisite(
                "Factory.Research.Technology.Assembly".into(),
                "Factory.Research.Technology.Metallurgy".into()
            ))
        );

        // Tick 1 under 50% brownout (50 MW / 100 MW): miner rate 2.0 * 0.5 = 1.0 ore/tick.
        let r1 = net.tick_with_research(&mut tree);
        assert!(r1.is_brownout);
        assert!((r1.satisfaction_ratio - 0.5).abs() < 1e-9);
        assert_eq!(r1.items_produced.get("iron_ore").copied(), Some(1));
        assert_eq!(r1.items_moved_on_belts, 1);
        assert_eq!(net.machine("smelter_1").unwrap().input_count("iron_ore"), 1);

        // Tick 2: smelter at 0.5 speed starts smelting 1 ore (progress = 0.5 < 1.0), assembler is locked.
        let r2 = net.tick_with_research(&mut tree);
        assert_eq!(r2.items_produced.get("iron_plate").copied(), None);
        assert_eq!(
            net.machine("assembler_1").unwrap().state,
            ProductionState::LockedRecipe
        );

        // Tick 3: smelter completes 1 iron_plate (0.5 + 0.5 = 1.0) and belt moves it to assembler_1.
        let r3 = net.tick_with_research(&mut tree);
        assert_eq!(r3.items_produced.get("iron_plate").copied(), Some(1));
        assert_eq!(
            net.machine("assembler_1")
                .unwrap()
                .input_count("iron_plate"),
            1
        );

        // Add a 100 MW CoalGenerator -> full 100% power satisfaction, no brownout!
        net.add_machine(MachineNode::generator(
            "gen_coal",
            GeneratorKind::CoalGenerator,
            100.0,
        ))
        .unwrap();

        // Research Metallurgy via Inventory and Assembly via automated ResearchLab!
        let catalog = research_catalog();
        let mut inv = Inventory::new(10, 100.0);
        inv.add_item("Items.Resource.Research.Red_Pack", 5, &catalog)
            .unwrap();
        tree.unlock_from_inventory("Factory.Research.Technology.Metallurgy", &mut inv)
            .unwrap();
        assert_eq!(inv.count("Items.Resource.Research.Red_Pack"), 0);
        assert!(tree.is_unlocked("Factory.Research.Technology.Metallurgy"));

        let mut lab = MachineNode::research_lab(
            "lab_1",
            Some("Factory.Research.Technology.Assembly".into()),
            2.0,
            10.0,
            32,
        );
        lab.push_input("Items.Resource.Research.Red_Pack", 5);
        net.add_machine(lab).unwrap();

        // Run ticks until Assembly unlocks and assembler_1 ships ammo_9mm into storage box_1.
        let mut unlocked_assembly = false;
        for _ in 0..8 {
            let rep = net.tick_with_research(&mut tree);
            assert!(!rep.is_brownout);
            assert!((rep.satisfaction_ratio - 1.0).abs() < 1e-9);
            if rep
                .completed_research
                .contains(&"Factory.Research.Technology.Assembly".to_string())
            {
                unlocked_assembly = true;
            }
        }
        assert!(unlocked_assembly);
        assert!(tree.is_recipe_unlocked("Recipe.Factory.Ammo_9mm"));
        assert!(net.machine("box_1").unwrap().output_count("ammo_9mm") >= 4);

        // Belt finite-throughput test: stock miner with 10 ore and disabled mining -> Mk1 moves 1/tick.
        net.machine_mut("miner_1").unwrap().enabled = false;
        net.machine_mut("miner_1")
            .unwrap()
            .output_buffer
            .insert("iron_ore".into(), 10);
        let _ = net.tick_with_research(&mut tree);
        assert_eq!(net.belts.get("b_mine_smelt").unwrap().moved_last_tick, 1);
        assert_eq!(net.machine("miner_1").unwrap().output_count("iron_ore"), 9);
    }

    #[test]
    fn horde_wave_director_escalates_spawns_boss_waves_and_grace_intermissions() {
        let archetypes = vec![
            EnemyArchetype {
                id: "shambler".into(),
                threat_weight: 2,
                min_wave: 1,
                is_boss: false,
                spawn_weight: 70,
            },
            EnemyArchetype {
                id: "sprinter".into(),
                threat_weight: 4,
                min_wave: 2,
                is_boss: false,
                spawn_weight: 30,
            },
            EnemyArchetype {
                id: "abomination_boss".into(),
                threat_weight: 10,
                min_wave: 3,
                is_boss: true,
                spawn_weight: 100,
            },
        ];

        let cfg = WaveConfig {
            base_point_budget: 6,
            budget_per_wave_linear: 4,
            budget_growth_factor: 1.2,
            boss_wave_interval: 3,
            boss_budget_multiplier: 1.5,
            grace_intermission_secs: 5.0,
            max_concurrent_alive: 12,
            spawn_interval_secs: 0.0,
            max_waves: Some(3),
        };

        let mut dir_a = HordeWaveDirector::new(cfg.clone(), archetypes.clone(), 4, 999);
        let mut dir_b = HordeWaveDirector::new(cfg, archetypes, 4, 999);

        // Start wave 1 and verify deterministic spawn symmetry.
        let s1_a = dir_a.start();
        let s1_b = dir_b.start();
        assert_eq!(s1_a, s1_b);
        let t1_a = dir_a.tick(0.1);
        let t1_b = dir_b.tick(0.1);
        assert_eq!(t1_a, t1_b);

        let spawned_w1: Vec<SpawnCommand> = t1_a
            .iter()
            .filter_map(|e| match e {
                WaveEvent::EnemySpawned(cmd) => Some(cmd.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(spawned_w1.len(), 3); // budget 6 / weight 2 = 3 shamblers
        assert_eq!(dir_a.alive_enemies(), 3);

        // Kill all wave 1 enemies -> enters 5.0s grace intermission.
        let mut cleared_w1 = false;
        for cmd in &spawned_w1 {
            let evs = dir_a.notify_enemy_died(&cmd.archetype_id);
            if evs.contains(&WaveEvent::WaveCleared { wave: 1 }) {
                cleared_w1 = true;
            }
        }
        assert!(cleared_w1);
        assert_eq!(dir_a.most_waves_survived(), 1);
        assert!(matches!(
            dir_a.phase(),
            WavePhase::Intermission { remaining_secs } if (remaining_secs - 5.0).abs() < 1e-5
        ));

        // During grace intermission (3.0s elapsed), zero enemies spawn.
        let mid_grace = dir_a.tick(3.0);
        assert!(mid_grace.is_empty());

        // Remaining 2.0s completes intermission and launches Wave 2 with higher budget.
        let wave2_evs = dir_a.tick(2.0);
        assert!(wave2_evs.iter().any(|e| matches!(
            e,
            WaveEvent::WaveStarted {
                wave: 2,
                budget,
                is_boss_wave: false
            } if *budget > 6
        )));

        // Clear Wave 2 by killing alive enemies.
        while dir_a.alive_enemies() > 0 {
            dir_a.notify_enemy_died("shambler");
        }
        assert!(matches!(dir_a.phase(), WavePhase::Intermission { .. }));

        // Skip intermission straight into Wave 3 (boss wave!).
        let boss_start = dir_a.skip_intermission();
        assert!(boss_start.iter().any(|e| matches!(
            e,
            WaveEvent::WaveStarted {
                wave: 3,
                is_boss_wave: true,
                ..
            }
        )));
        let boss_spawns = dir_a.tick(0.1);
        assert!(boss_spawns.iter().any(|e| matches!(
            e,
            WaveEvent::EnemySpawned(cmd) if cmd.is_boss && cmd.archetype_id == "abomination_boss"
        )));

        // Clear Wave 3 -> MatchVictory!
        let mut victory = false;
        while dir_a.alive_enemies() > 0 {
            let evs = dir_a.notify_enemy_died("abomination_boss");
            if evs.contains(&WaveEvent::MatchVictory { final_wave: 3 }) {
                victory = true;
            }
        }
        assert!(victory);
        assert_eq!(dir_a.phase(), WavePhase::Completed);
        assert_eq!(dir_a.most_waves_survived(), 3);
    }

    #[test]
    fn scorestreak_tracker_keeps_assists_and_resets_cleanly_on_death() {
        let rewards = vec![
            ScorestreakReward {
                id: "Scorestreak.Sentry Gun".into(),
                name: "Sentry Gun".into(),
                point_threshold: 700,
            },
            ScorestreakReward {
                id: "Scorestreak.UAV".into(),
                name: "UAV".into(),
                point_threshold: 400,
            },
            ScorestreakReward {
                id: "Scorestreak.VTOL Warship".into(),
                name: "VTOL Warship".into(),
                point_threshold: 1200,
            },
        ];

        let mut tracker = ScorestreakTracker::new(
            rewards,
            ScorestreakConfig {
                clear_ready_on_death: false,
                loop_on_max_threshold: false,
            },
        );

        // 2 kills (200) + 1 assist (50) + 1 objective (150) = 400 -> unlocks UAV without reset!
        assert!(
            tracker
                .record_event(ScoreEvent::Kill { points: 100 })
                .is_empty()
        );
        assert!(
            tracker
                .record_event(ScoreEvent::Kill { points: 100 })
                .is_empty()
        );
        assert!(
            tracker
                .record_event(ScoreEvent::Assist { points: 50 })
                .is_empty()
        );
        assert_eq!(tracker.current_points(), 250);
        assert_eq!(tracker.assists_this_life(), 1);

        let uav_unlock = tracker.record_event(ScoreEvent::Objective { points: 150 });
        assert_eq!(uav_unlock.len(), 1);
        assert_eq!(uav_unlock[0].reward_id, "Scorestreak.UAV");
        assert!(tracker.is_unlocked_this_life("Scorestreak.UAV"));

        // Further assists continue advancing streak to Sentry Gun (700) without resetting.
        let sentry_unlock = tracker.record_event(ScoreEvent::Assist { points: 300 });
        assert_eq!(sentry_unlock.len(), 1);
        assert_eq!(sentry_unlock[0].reward_id, "Scorestreak.Sentry Gun");
        assert_eq!(tracker.current_points(), 700);
        assert_eq!(tracker.kills_this_life(), 2);
        assert_eq!(tracker.assists_this_life(), 2);

        // Consume UAV; Sentry Gun remains queued.
        assert!(tracker.consume_reward("Scorestreak.UAV"));
        assert!(!tracker.consume_reward("Scorestreak.UAV"));
        assert_eq!(
            tracker.ready_rewards().front().map(String::as_str),
            Some("Scorestreak.Sentry Gun")
        );

        // Death resets current streak points & per-life unlock flags cleanly, while lifetime_points
        // and earned ready_rewards (when clear_ready_on_death == false) persist.
        tracker.on_death();
        assert_eq!(tracker.deaths(), 1);
        assert_eq!(tracker.current_points(), 0);
        assert_eq!(tracker.kills_this_life(), 0);
        assert_eq!(tracker.assists_this_life(), 0);
        assert!(!tracker.is_unlocked_this_life("Scorestreak.UAV"));
        assert_eq!(tracker.lifetime_points(), 700);
        assert_eq!(
            tracker.pop_next_ready().as_deref(),
            Some("Scorestreak.Sentry Gun")
        );

        // Next life can earn UAV cleanly again at 400 pts.
        let life2_unlock = tracker.record_event(ScoreEvent::Kill { points: 400 });
        assert_eq!(life2_unlock.len(), 1);
        assert_eq!(life2_unlock[0].reward_id, "Scorestreak.UAV");

        // Test clear_ready_on_death == true variant as well.
        tracker.config.clear_ready_on_death = true;
        tracker.on_death();
        assert!(tracker.ready_rewards().is_empty());
        assert_eq!(tracker.current_points(), 0);
    }

    #[test]
    fn fueled_generator_blackout_belt_filter_and_backpressure() {
        let mut net = FactoryNetwork::new();
        let mut burner = MachineNode::generator("burner", GeneratorKind::CoalGenerator, 40.0)
            .with_fuel("coal", 2.0);
        burner.push_input("coal", 1);
        net.add_machine(burner).unwrap();

        let mut miner = MachineNode::miner("miner", "copper_ore", 1.0, 20.0, 4);
        miner.output_buffer.insert("stone".into(), 3);
        net.add_machine(miner).unwrap();

        net.add_machine(MachineNode::storage("copper_bin", 2))
            .unwrap();
        net.add_belt(
            BeltLink::new("copper_only", "miner", "copper_bin", BeltTier::Mk3)
                .with_filter("copper_ore"),
        )
        .unwrap();

        // Tick 1: coal fuels 2 ticks; miner produces 1 copper_ore -> belt moves only copper_ore (ignores stone).
        let r1 = net.tick();
        assert!((r1.satisfaction_ratio - 1.0).abs() < 1e-9);
        assert_eq!(
            net.machine("copper_bin")
                .unwrap()
                .output_count("copper_ore"),
            1
        );
        assert_eq!(net.machine("copper_bin").unwrap().output_count("stone"), 0);

        // Tick 2: last tick of fuel; copper_bin fills to capacity 2.
        let r2 = net.tick();
        assert!((r2.satisfaction_ratio - 1.0).abs() < 1e-9);
        assert_eq!(
            net.machine("copper_bin")
                .unwrap()
                .output_count("copper_ore"),
            2
        );

        // Tick 3: fuel exhausted -> total blackout (satisfaction_ratio == 0.0) and miner stalls.
        let r3 = net.tick();
        assert_eq!(r3.satisfaction_ratio, 0.0);
        assert!(r3.is_brownout);
        assert_eq!(
            net.machine("miner").unwrap().state,
            ProductionState::Brownout
        );
        assert_eq!(r3.items_moved_on_belts, 0); // copper_bin is full (backpressure)
    }

    #[test]
    fn looping_scorestreaks_and_serde_roundtrip() {
        let rewards = vec![
            ScorestreakReward {
                id: "uav".into(),
                name: "UAV".into(),
                point_threshold: 300,
            },
            ScorestreakReward {
                id: "chopper".into(),
                name: "Chopper Gunner".into(),
                point_threshold: 600,
            },
        ];
        let mut tracker = ScorestreakTracker::new(
            rewards,
            ScorestreakConfig {
                clear_ready_on_death: false,
                loop_on_max_threshold: true,
            },
        );

        let evs = tracker.record_event(ScoreEvent::Objective { points: 900 });
        // 900 crosses 300 (uav), 600 (chopper), wraps 900-600=300 -> crosses 300 (uav) again!
        assert_eq!(evs.len(), 3);
        assert_eq!(evs[0].reward_id, "uav");
        assert_eq!(evs[1].reward_id, "chopper");
        assert_eq!(evs[2].reward_id, "uav");
        assert_eq!(tracker.current_points(), 300);

        let json = serde_json::to_string(&tracker).unwrap();
        let restored: ScorestreakTracker = serde_json::from_str(&json).unwrap();
        assert_eq!(tracker, restored);
    }

    #[test]
    fn belt_transport_line_o1_gap_compression_conserves_items_across_10000_slots() {
        // 1. Free-flowing 10,000-slot belt with 100 items: advance updates only head_gap & tail_gap.
        let mut free_belt = BeltTransportLine::new(10_000);
        for id in 1..=100_u32 {
            assert!(free_belt.try_push_back(id));
            assert_eq!(free_belt.advance(1), 1);
        }
        assert_eq!(free_belt.len(), 100);
        assert_eq!(free_belt.head_gap(), 9_899);
        assert_eq!(free_belt.internal_gap_sum(), 0);
        assert_eq!(free_belt.tail_gap(), 1);

        // Advance the entire remaining 9,899 slots in a single O(1) step!
        assert_eq!(free_belt.advance(9_899), 9_899);
        assert!(free_belt.is_front_ready());
        assert_eq!(free_belt.head_gap(), 0);
        assert_eq!(free_belt.tail_gap(), 9_900);

        // Pop all 100 items in strict FIFO order without losing or reordering any entry.
        let mut popped = Vec::new();
        while let Some(item_id) = free_belt.try_pop_front() {
            popped.push(item_id);
            let _ = free_belt.advance(1);
        }
        assert_eq!(popped, (1..=100_u32).collect::<Vec<_>>());
        assert!(free_belt.is_empty());
        assert_eq!(free_belt.tail_gap(), 10_000);

        // 2. Backed-up 10,000-slot belt: completely packed with zero gaps -> advance exits in O(1).
        let mut packed = BeltTransportLine::new(10_000);
        for id in 0..10_000_u32 {
            assert!(packed.try_push_back(id));
            let _ = packed.advance(1);
        }
        assert!(packed.is_full());
        assert!(!packed.try_push_back(99_999));
        assert_eq!(packed.head_gap(), 0);
        assert_eq!(packed.internal_gap_sum(), 0);
        assert_eq!(packed.tail_gap(), 0);
        assert_eq!(packed.advance(500), 0);

        // Pop front item -> frees 1 slot at head; advance 1 shifts entire 9,999-item train in O(1)!
        assert_eq!(packed.try_pop_front(), Some(0));
        assert_eq!(packed.head_gap(), 1);
        assert_eq!(packed.advance(1), 1);
        assert_eq!(packed.head_gap(), 0);
        assert_eq!(packed.tail_gap(), 1);
        assert!(packed.try_push_back(10_000));
        assert_eq!(packed.len(), 10_000);

        // 3. Mixed gaps catch up deterministically and conserve total_slots invariant.
        let mut mixed = BeltTransportLine::new(20);
        assert!(mixed.try_push_back(10));
        assert_eq!(mixed.advance(10), 10);
        assert!(mixed.try_push_back(20));
        assert_eq!(mixed.advance(15), 15);
        assert_eq!(mixed.head_gap(), 0);
        assert_eq!(mixed.internal_gap_sum(), 3);
        assert_eq!(mixed.item_positions(), vec![(10, 19), (20, 15)]);
        assert_eq!(mixed.advance(5), 3);
        assert_eq!(mixed.internal_gap_sum(), 0);
        assert_eq!(mixed.item_positions(), vec![(10, 19), (20, 18)]);
        assert_eq!(slots_invariant(&mixed), 20);
        assert_eq!(mixed.try_pop_front(), Some(10));
        assert_eq!(mixed.advance(1), 1);
        assert_eq!(mixed.try_pop_front(), Some(20));
        assert_eq!(slots_invariant(&mixed), 20);
    }

    fn slots_invariant(line: &BeltTransportLine) -> u32 {
        if line.is_empty() {
            line.tail_gap()
        } else {
            (line.len() as u32) + line.head_gap() + line.internal_gap_sum() + line.tail_gap()
        }
    }

    #[test]
    fn machine_sleep_bitset_sleeps_idle_and_full_machines_and_advances_analytical_tier3() {
        let mut bitset = MachineSleepBitset::new(130);
        assert_eq!(bitset.len(), 130);
        assert_eq!(bitset.awake_count(), 0);
        bitset.wake(3);
        bitset.wake(65);
        bitset.wake(129);
        assert_eq!(bitset.awake_count(), 3);
        assert_eq!(bitset.sleeping_count(), 127);
        assert_eq!(bitset.iter_awake().collect::<Vec<_>>(), vec![3, 65, 129]);
        bitset.sleep(65);
        assert_eq!(bitset.iter_awake().collect::<Vec<_>>(), vec![3, 129]);

        let mut net = FactoryNetwork::new().with_analytical_ticks_per_sec(1.0);
        net.add_machine(MachineNode::generator(
            "gen",
            GeneratorKind::SolarPanel,
            100.0,
        ))
        .unwrap();
        net.add_machine(MachineNode::miner("miner", "iron_ore", 2.0, 20.0, 10))
            .unwrap();
        // Idle smelter with no recipe or input goes to sleep on tick 1.
        net.add_machine(MachineNode::smelter("idle_smelter", None, 1.0, 10.0, 10))
            .unwrap();
        // Disabled miner goes to sleep immediately.
        let mut disabled = MachineNode::miner("off_miner", "copper_ore", 1.0, 10.0, 10);
        disabled.enabled = false;
        net.add_machine(disabled).unwrap();

        let _ = net.tick();
        assert!(!net.is_machine_awake("idle_smelter"));
        assert!(!net.is_machine_awake("off_miner"));
        assert!(net.is_machine_awake("miner"));

        // Run miner until its 10-slot output buffer fills -> miner sleeps as OutputFull!
        for _ in 0..5 {
            let _ = net.tick();
        }
        assert_eq!(
            net.machine("miner").unwrap().state,
            ProductionState::OutputFull
        );
        assert!(!net.is_machine_awake("miner"));

        // Add a storage box + belt from miner -> belt drains miner & wakes it up automatically!
        net.add_machine(MachineNode::storage("storage", 100))
            .unwrap();
        net.add_belt(BeltLink::new("b_out", "miner", "storage", BeltTier::Mk2))
            .unwrap();
        let rep = net.tick();
        assert_eq!(rep.items_moved_on_belts, 2);
        assert!(net.is_machine_awake("miner"));

        // Tier-3 analytical simulation advances 20 seconds (= 20 ticks at 1.0 Hz) in O(M+B).
        let tier3 = net.advance_analytical_tier3(20.0);
        assert!((tier3.effective_ticks - 20.0).abs() < 1e-9);
        assert!((tier3.satisfaction_ratio - 1.0).abs() < 1e-9);
        assert!(tier3.items_produced.get("iron_ore").copied().unwrap_or(0) >= 2);
        assert!(net.machine("storage").unwrap().output_count("iron_ore") >= 10);
    }

    #[test]
    fn factory_network_fan_in_external_key_swap_and_belt_cache_stay_exact() {
        let mut net = FactoryNetwork::new().with_analytical_ticks_per_sec(1.0);
        net.add_machine(MachineNode::generator(
            "gen",
            GeneratorKind::SolarPanel,
            100.0,
        ))
        .unwrap();
        for id in ["m1", "m2", "m3"] {
            let mut m = MachineNode::miner(id, "iron_ore", 5.0, 5.0, 50);
            m.output_buffer.insert("iron_ore".into(), 10);
            net.add_machine(m).unwrap();
        }
        net.add_machine(MachineNode::storage("store", 7)).unwrap();
        net.add_belt(BeltLink::new("b1", "m1", "store", BeltTier::Mk3))
            .unwrap();
        net.add_belt(BeltLink::new("b2", "m2", "store", BeltTier::Mk3))
            .unwrap();
        net.add_belt(BeltLink::new("b3", "m3", "store", BeltTier::Mk3))
            .unwrap();

        // Warm runtime cache and verify fan-in respects storage capacity strictly.
        let r1 = net.tick();
        assert_eq!(r1.items_moved_on_belts, 7);
        assert_eq!(net.machine("store").unwrap().output_count("iron_ore"), 7);

        // External mutation 1: swap machine key at the EXACT SAME map length & retarget belt.
        let old = net.machines.remove("m2").unwrap();
        net.machines.insert("z2".into(), old);
        net.belts.get_mut("b2").unwrap().from_machine = "z2".into();
        let _ = net.tick();
        assert_eq!(net.machine("store").unwrap().output_count("iron_ore"), 7);
        assert!(net.is_machine_awake("z2"));

        // External mutation 2: add store2 & retarget b2 to it, exercising Tier-3 cache refresh.
        let mut store2 = MachineNode::storage("store2", 20);
        store2.output_buffer.insert("copper_ore".into(), 1);
        net.machines.insert("store2".into(), store2);
        net.belts.get_mut("b2").unwrap().to_machine = "store2".into();

        let r2 = net.advance_analytical_tier3(1.0);
        assert_eq!(net.machine("store").unwrap().output_count("iron_ore"), 7);
        assert!(net.machine("store2").unwrap().output_count("iron_ore") > 0);
        assert!(r2.items_moved_on_belts > 0);

        // PartialEq must ignore the skipped runtime_cache after serde round-trip.
        let json = serde_json::to_string(&net).unwrap();
        let decoded: FactoryNetwork = serde_json::from_str(&json).unwrap();
        assert_eq!(net, decoded);
    }

    #[test]
    fn storage_relay_and_refill_refresh_endpoint_meta_in_tick_and_tier3() {
        for use_tier3 in [false, true] {
            let mut net = FactoryNetwork::new().with_analytical_ticks_per_sec(1.0);
            let mut a = MachineNode::miner("a", "iron_ore", 0.0, 0.0, 20);
            a.output_buffer.insert("iron_ore".into(), 5);
            net.add_machine(a).unwrap();
            // Empty intermediate storage B chained A -> B -> C.
            net.add_machine(MachineNode::storage("b", 5)).unwrap();
            net.add_machine(MachineNode::storage("c", 10)).unwrap();
            net.add_belt(BeltLink::new("ab", "a", "b", BeltTier::Mk3)).unwrap();
            net.add_belt(BeltLink::new("bc", "b", "c", BeltTier::Mk3)).unwrap();

            // Belt order: ab delivers into empty B, then bc must see B's output flag the same tick.
            if use_tier3 {
                let _ = net.advance_analytical_tier3(1.0);
            } else {
                let _ = net.tick();
            }
            assert_eq!(net.machine("a").unwrap().output_count("iron_ore"), 1, "tier3={use_tier3}");
            assert_eq!(net.machine("b").unwrap().output_count("iron_ore"), 0, "tier3={use_tier3}");
            assert_eq!(net.machine("c").unwrap().output_count("iron_ore"), 4, "tier3={use_tier3}");

            // Full storage source B drained by B -> C must regain room for A -> B in the same tick.
            let mut net2 = FactoryNetwork::new().with_analytical_ticks_per_sec(1.0);
            let mut src_a = MachineNode::miner("a", "iron_ore", 0.0, 0.0, 20);
            src_a.output_buffer.insert("iron_ore".into(), 5);
            net2.add_machine(src_a).unwrap();
            let mut full_b = MachineNode::storage("b", 4);
            full_b.output_buffer.insert("iron_ore".into(), 4);
            net2.add_machine(full_b).unwrap();
            net2.add_machine(MachineNode::storage("c", 10)).unwrap();
            net2.add_belt(BeltLink::new("1_bc", "b", "c", BeltTier::Mk3)).unwrap();
            net2.add_belt(BeltLink::new("2_ab", "a", "b", BeltTier::Mk3)).unwrap();

            if use_tier3 {
                let _ = net2.advance_analytical_tier3(1.0);
            } else {
                let _ = net2.tick();
            }
            assert_eq!(net2.machine("c").unwrap().output_count("iron_ore"), 4, "tier3={use_tier3}");
            assert_eq!(net2.machine("b").unwrap().output_count("iron_ore"), 4, "tier3={use_tier3}");
            assert_eq!(net2.machine("a").unwrap().output_count("iron_ore"), 1, "tier3={use_tier3}");
        }
    }
}
