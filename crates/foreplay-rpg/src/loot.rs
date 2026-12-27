use serde::{Deserialize, Serialize};

use crate::ItemStack;
use crate::digest::Fnv1a64;

const fn default_spawn_chance() -> f32 {
    1.0
}

/// Sanitizes an independent loot spawn probability into `[0.0, 1.0]`.
///
/// Non-finite (`NaN`, `±Inf`) or negative values clamp safely to `0.0`.
#[inline]
#[must_use]
pub fn sanitize_spawn_chance(spawn_chance: f32) -> f32 {
    if spawn_chance.is_finite() {
        spawn_chance.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Zero-dependency deterministic SplitMix64 PRNG for cross-platform reproducible loot rolls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic uniform floating-point sample in `[0.0, 1.0)`.
    #[must_use]
    pub fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn next_range_u32(&mut self, min_inclusive: u32, max_inclusive: u32) -> u32 {
        let lo = min_inclusive.min(max_inclusive);
        let hi = min_inclusive.max(max_inclusive);
        let span = u64::from(hi - lo) + 1;
        lo + (self.next_u64() % span) as u32
    }
}

/// Weighted and independent-chance drop entry inside a `LootTable` (Hyper `F_Loot`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LootEntry {
    pub item_id: String,
    pub min_quantity: u32,
    pub max_quantity: u32,
    pub weight: u32,
    /// Independent Hyper `F_Loot` spawn probability (`0.0..=1.0`; defaults to `1.0`).
    #[serde(default = "default_spawn_chance")]
    pub spawn_chance: f32,
}

impl Default for LootEntry {
    fn default() -> Self {
        Self {
            item_id: String::new(),
            min_quantity: 1,
            max_quantity: 1,
            weight: 1,
            spawn_chance: 1.0,
        }
    }
}

impl LootEntry {
    /// Creates a `LootEntry` with `spawn_chance = 1.0`.
    #[must_use]
    pub fn new(
        item_id: impl Into<String>,
        min_quantity: u32,
        max_quantity: u32,
        weight: u32,
    ) -> Self {
        Self {
            item_id: item_id.into(),
            min_quantity,
            max_quantity,
            weight,
            spawn_chance: 1.0,
        }
    }

    /// Sets the independent `F_Loot` spawn probability, sanitized into `[0.0, 1.0]`.
    #[must_use]
    pub fn with_spawn_chance(mut self, spawn_chance: f32) -> Self {
        self.spawn_chance = sanitize_spawn_chance(spawn_chance);
        self
    }

    /// Returns the sanitized spawn probability in `[0.0, 1.0]`.
    #[must_use]
    pub fn effective_spawn_chance(&self) -> f32 {
        sanitize_spawn_chance(self.spawn_chance)
    }
}

/// Deterministic seeded weighted & Hyper `F_Loot` independent-chance loot table.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LootTable {
    pub id: String,
    pub entries: Vec<LootEntry>,
}

impl LootTable {
    /// Computes a deterministic 64-bit FNV-1a digest over this loot table definition.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("LootTable");
        h.write_str(&self.id);
        h.write_usize(self.entries.len());
        for entry in &self.entries {
            h.write_str(&entry.item_id);
            h.write_u32(entry.min_quantity);
            h.write_u32(entry.max_quantity);
            h.write_u32(entry.weight);
            h.write_f32(entry.effective_spawn_chance());
        }
        h.finish()
    }

    /// Performs `rolls` deterministic weighted rolls seeded by `seed`.
    pub fn roll(&self, seed: u64, rolls: u32) -> Vec<ItemStack> {
        let total_weight: u64 = self
            .entries
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(u64::from(e.weight)));
        if total_weight == 0 || rolls == 0 {
            return Vec::new();
        }

        let mut rng = DeterministicRng::new(seed);
        let mut out = Vec::with_capacity(rolls as usize);

        for _ in 0..rolls {
            let mut pick = rng.next_u64() % total_weight;
            for entry in &self.entries {
                let w = u64::from(entry.weight);
                if w == 0 {
                    continue;
                }
                if pick < w {
                    let qty = rng.next_range_u32(entry.min_quantity, entry.max_quantity);
                    if qty > 0 {
                        out.push(ItemStack {
                            item_id: entry.item_id.clone(),
                            quantity: qty,
                        });
                    }
                    break;
                }
                pick -= w;
            }
        }
        out
    }

    /// Performs a Hyper `F_Loot` (`ItemAllocator`) independent seeded draw across every entry.
    ///
    /// Each entry rolls once against its sanitized [`LootEntry::spawn_chance`] (`[0.0, 1.0]`).
    /// Entries that pass draw an inclusive quantity in `[min_quantity, max_quantity]`.
    #[must_use]
    pub fn seeded_drawn(&self, seed: u64) -> Vec<ItemStack> {
        if self.entries.is_empty() {
            return Vec::new();
        }

        let mut rng = DeterministicRng::new(seed);
        let mut out = Vec::new();

        for entry in &self.entries {
            let chance = entry.effective_spawn_chance();
            let roll = rng.next_f64_unit();
            if chance > 0.0 && (chance >= 1.0 || roll < f64::from(chance)) {
                let qty = rng.next_range_u32(entry.min_quantity, entry.max_quantity);
                if qty > 0 {
                    out.push(ItemStack {
                        item_id: entry.item_id.clone(),
                        quantity: qty,
                    });
                }
            }
        }
        out
    }

    /// Alias for [`Self::seeded_drawn`] matching Hyper `F_Loot` roll semantics.
    #[must_use]
    pub fn roll_hyper_loot(&self, seed: u64) -> Vec<ItemStack> {
        self.seeded_drawn(seed)
    }
}
