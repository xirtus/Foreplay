// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 2 — **Reversible Causal Ledger** (`Ctrl+Z` any town history!).
//!
//! Stores compact `32`-byte reversible deltas tagged with `cause_id` so a game,
//! detective mechanic, or designer tool can scrub backward to any tick, verify
//! bit-exact state restoration, and fork deterministic counterfactual timelines.

/// Compact reversible delta (`32 B` exact).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct LedgerEntry {
    pub tick: u32,
    pub cause_id: u32,
    pub slot: u32,
    pub kind: u32,
    pub before: i64,
    pub after: i64,
}

const _: () = assert!(std::mem::size_of::<LedgerEntry>() == 32);

/// Append-only reversible delta log over a private monotonic `state` vector.
#[derive(Clone, Debug, Default)]
pub struct CausalLedger {
    state: Vec<i64>,
    log: Vec<LedgerEntry>,
    tick: u32,
}

impl CausalLedger {
    #[must_use]
    pub fn new(initial: Vec<i64>) -> Self {
        Self {
            state: initial,
            log: Vec::new(),
            tick: 0,
        }
    }

    #[must_use]
    pub fn state(&self) -> &[i64] {
        &self.state
    }

    #[must_use]
    pub fn log(&self) -> &[LedgerEntry] {
        &self.log
    }

    #[must_use]
    pub const fn tick(&self) -> u32 {
        self.tick
    }

    /// Applies a single reversible delta to `state[slot]`.
    /// Returns `false` if `slot` is out of bounds, exceeds `u32::MAX`, or `tick == u32::MAX`.
    pub fn apply(&mut self, cause_id: u32, slot: usize, kind: u32, after: i64) -> bool {
        let (Ok(slot_u32), Some(next_tick)) = (u32::try_from(slot), self.tick.checked_add(1))
        else {
            return false;
        };
        let Some(cur) = self.state.get_mut(slot) else {
            return false;
        };
        let before = *cur;
        *cur = after;
        self.tick = next_tick;
        self.log.push(LedgerEntry {
            tick: next_tick,
            cause_id,
            slot: slot_u32,
            kind,
            before,
            after,
        });
        true
    }

    /// Rewinds strictly in reverse order back to `target_tick`.
    /// Returns number of undone entries.
    pub fn rewind_to(&mut self, target_tick: u32) -> usize {
        let mut undone = 0usize;
        while let Some(entry) = self.log.pop_if(|e| e.tick > target_tick) {
            if let Some(slot) = self.state.get_mut(entry.slot as usize) {
                *slot = entry.before;
            }
            undone += 1;
        }
        self.tick = self.log.last().map_or(0, |e| e.tick);
        undone
    }

    /// Forks a counterfactual timeline at `target_tick`, leaving `self` untouched.
    #[must_use]
    pub fn fork_at(&self, target_tick: u32) -> Self {
        let mut forked = self.clone();
        forked.rewind_to(target_tick);
        forked
    }

    /// Bit-exact FNV-1a checksum over the current state vector and tick.
    #[must_use]
    pub fn checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &b in &self.tick.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &v in &self.state {
            for &b in &v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}
