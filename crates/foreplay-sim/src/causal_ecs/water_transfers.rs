// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;

use bevy_ecs::prelude::Resource;
use foreplay_core::causal_field::{
    FieldCellCoord, GaussianWaterDeposit, WaterDepositReceipt, WorldField,
};

/// Stable identity and scheduled simulation tick for one transfer from a water source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WaterTransferKey {
    pub tick: u64,
    pub source_id: u64,
    pub sequence: u32,
}

/// A scheduled, finite water volume directed at cells on a single receiver layer.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledWaterTransfer {
    pub deposit: GaussianWaterDeposit,
    pub receivers: Vec<FieldCellCoord>,
}

/// Ordered results returned to the producer. A missing receipt indicates invalid input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterTransferOutcome {
    pub key: WaterTransferKey,
    pub receipt: Option<WaterDepositReceipt>,
}

/// Opt-in causal event buffer. Producers drain outcomes to recover residual water.
#[derive(Resource, Debug, Default)]
pub struct CausalWaterTransfers {
    pending: BTreeMap<WaterTransferKey, ScheduledWaterTransfer>,
    closed_through: Option<u64>,
    outcomes: Vec<WaterTransferOutcome>,
}

impl CausalWaterTransfers {
    /// Schedule a transfer once. Returns false for a duplicate or a closed tick.
    pub fn schedule(&mut self, key: WaterTransferKey, transfer: ScheduledWaterTransfer) -> bool {
        if self.closed_through.is_some_and(|tick| key.tick <= tick) {
            return false;
        }
        if let std::collections::btree_map::Entry::Vacant(entry) = self.pending.entry(key) {
            entry.insert(transfer);
            true
        } else {
            false
        }
    }

    /// Drain receipts for all transfers applied since the last read.
    pub fn drain_outcomes(&mut self) -> impl Iterator<Item = WaterTransferOutcome> + '_ {
        self.outcomes.drain(..)
    }

    pub(super) fn commit_through(&mut self, tick: u64, field: &mut WorldField) {
        if self
            .closed_through
            .is_some_and(|closed_tick| tick <= closed_tick)
        {
            return;
        }
        while let Some((key, _)) = self.pending.first_key_value() {
            if key.tick > tick {
                break;
            }
            let (key, transfer) = self
                .pending
                .pop_first()
                .expect("first transfer was present");
            self.outcomes.push(WaterTransferOutcome {
                key,
                receipt: field.deposit_gaussian_water(transfer.deposit, &transfer.receivers),
            });
        }
        self.closed_through = Some(tick);
    }
}
