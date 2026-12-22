use serde::{Deserialize, Serialize};

use crate::ItemStack;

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

    pub fn next_range_u32(&mut self, min_inclusive: u32, max_inclusive: u32) -> u32 {
        let lo = min_inclusive.min(max_inclusive);
        let hi = min_inclusive.max(max_inclusive);
        let span = u64::from(hi - lo) + 1;
        lo + (self.next_u64() % span) as u32
    }
}

/// Weighted drop entry inside a `LootTable`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LootEntry {
    pub item_id: String,
    pub min_quantity: u32,
    pub max_quantity: u32,
    pub weight: u32,
}

/// Deterministic seeded weighted loot table.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LootTable {
    pub id: String,
    pub entries: Vec<LootEntry>,
}

impl LootTable {
    /// Performs `rolls` deterministic weighted rolls seeded by `seed`.
    pub fn roll(&self, seed: u64, rolls: u32) -> Vec<ItemStack> {
        let total_weight: u64 = self.entries.iter().map(|e| u64::from(e.weight)).sum();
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
}
