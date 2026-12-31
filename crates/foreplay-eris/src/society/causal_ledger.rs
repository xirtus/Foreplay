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

/// Compact forensic summary of mutations recorded across `(from_tick, to_tick]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerTickDiff {
    pub from_tick: u32,
    pub to_tick: u32,
    pub entry_count: usize,
    pub distinct_slots: usize,
    pub net_delta: i128,
}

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

    /// Forks a counterfactual timeline at `target_tick`, cloning only the
    /// `tick <= target_tick` log prefix (`O(K)` log copy) and leaving `self` untouched.
    #[must_use]
    pub fn fork_at(&self, target_tick: u32) -> Self {
        let keep_len = self.log.partition_point(|e| e.tick <= target_tick);
        let mut state = self.state.clone();
        for entry in self.log[keep_len..].iter().rev() {
            if let Some(slot) = state.get_mut(entry.slot as usize) {
                *slot = entry.before;
            }
        }
        let log = self.log[..keep_len].to_vec();
        let tick = log.last().map_or(0, |e| e.tick);
        Self { state, log, tick }
    }

    /// Zero-allocation forensic iterator over all logged entries tagged with `cause_id`.
    #[must_use]
    pub fn entries_for_cause(&self, cause_id: u32) -> impl Iterator<Item = &LedgerEntry> {
        self.log.iter().filter(move |e| e.cause_id == cause_id)
    }

    /// Zero-allocation forensic iterator over all logged entries touching `slot`.
    #[must_use]
    pub fn entries_for_slot(&self, slot: u32) -> impl Iterator<Item = &LedgerEntry> {
        self.log.iter().filter(move |e| e.slot == slot)
    }

    /// Summarizes all entries recorded across `(from_tick, to_tick]` without mutating
    /// the ledger (`O(log N + K)`, zero heap allocations when all touched slots `< 64`).
    #[must_use]
    pub fn diff_ticks(&self, from_tick: u32, to_tick: u32) -> LedgerTickDiff {
        if from_tick >= to_tick {
            return LedgerTickDiff {
                from_tick,
                to_tick,
                entry_count: 0,
                distinct_slots: 0,
                net_delta: 0,
            };
        }
        let start = self.log.partition_point(|e| e.tick <= from_tick);
        let end = start + self.log[start..].partition_point(|e| e.tick <= to_tick);
        let window = &self.log[start..end];

        let mut low_mask = 0_u64;
        let mut high_slots: Vec<u32> = Vec::new();
        let mut net_delta = 0_i128;
        for entry in window {
            net_delta =
                net_delta.saturating_add(i128::from(entry.after) - i128::from(entry.before));
            if entry.slot < 64 {
                low_mask |= 1_u64 << entry.slot;
            } else {
                high_slots.push(entry.slot);
            }
        }
        let mut distinct_slots = low_mask.count_ones() as usize;
        if !high_slots.is_empty() {
            high_slots.sort_unstable();
            high_slots.dedup();
            distinct_slots += high_slots.len();
        }
        LedgerTickDiff {
            from_tick,
            to_tick,
            entry_count: window.len(),
            distinct_slots,
            net_delta,
        }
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

#[cfg(test)]
mod wave4_tests {
    use super::*;

    #[test]
    fn forensic_queries_and_prefix_fork_at_parity() {
        let mut initial = vec![0_i64; 70];
        initial[0] = 100;
        initial[1] = 200;
        initial[65] = 50;
        let mut ledger = CausalLedger::new(initial);

        assert!(ledger.apply(10, 0, 1, 150)); // tick 1: slot 0 (+50)
        assert!(ledger.apply(20, 1, 2, 175)); // tick 2: slot 1 (-25)
        assert!(ledger.apply(10, 0, 1, 120)); // tick 3: slot 0 (-30)
        assert!(ledger.apply(30, 65, 3, 90)); // tick 4: slot 65 (+40)
        assert!(ledger.apply(20, 65, 3, 80)); // tick 5: slot 65 (-10)
        assert!(ledger.apply(10, 2, 4, -15)); // tick 6: slot 2 (-15)
        assert!(!ledger.apply(1, 999, 1, 0));
        assert_eq!(ledger.tick(), 6);
        assert_eq!(ledger.log().len(), 6);

        // Forensic iterators by cause and slot.
        let cause10: Vec<u32> = ledger.entries_for_cause(10).map(|e| e.tick).collect();
        let cause20: Vec<u32> = ledger.entries_for_cause(20).map(|e| e.tick).collect();
        let cause30: Vec<u32> = ledger.entries_for_cause(30).map(|e| e.tick).collect();
        assert_eq!(cause10, vec![1, 3, 6]);
        assert_eq!(cause20, vec![2, 5]);
        assert_eq!(cause30, vec![4]);
        assert_eq!(ledger.entries_for_cause(999).count(), 0);

        let slot0: Vec<(u32, i64, i64)> = ledger
            .entries_for_slot(0)
            .map(|e| (e.tick, e.before, e.after))
            .collect();
        let slot65: Vec<(u32, i64, i64)> = ledger
            .entries_for_slot(65)
            .map(|e| (e.tick, e.before, e.after))
            .collect();
        assert_eq!(slot0, vec![(1, 100, 150), (3, 150, 120)]);
        assert_eq!(slot65, vec![(4, 50, 90), (5, 90, 80)]);
        assert_eq!(ledger.entries_for_slot(99).count(), 0);

        // Tick-range diffs across both low (< 64) and high (>= 64) slot paths.
        assert_eq!(
            ledger.diff_ticks(0, 3),
            LedgerTickDiff {
                from_tick: 0,
                to_tick: 3,
                entry_count: 3,
                distinct_slots: 2,
                net_delta: -5,
            }
        );
        assert_eq!(
            ledger.diff_ticks(2, 6),
            LedgerTickDiff {
                from_tick: 2,
                to_tick: 6,
                entry_count: 4,
                distinct_slots: 3,
                net_delta: -15,
            }
        );
        assert_eq!(
            ledger.diff_ticks(5, 2),
            LedgerTickDiff {
                from_tick: 5,
                to_tick: 2,
                entry_count: 0,
                distinct_slots: 0,
                net_delta: 0,
            }
        );

        // Prefix fork_at must match clone + rewind_to bit-for-bit without mutating self.
        let orig_checksum = ledger.checksum();
        let orig_state = ledger.state().to_vec();
        let orig_log = ledger.log().to_vec();
        for target in 0..=7u32 {
            let forked = ledger.fork_at(target);
            let mut rewound = ledger.clone();
            rewound.rewind_to(target);
            assert_eq!(forked.tick(), rewound.tick());
            assert_eq!(forked.state(), rewound.state());
            assert_eq!(forked.log(), rewound.log());
            assert_eq!(forked.checksum(), rewound.checksum());
            assert_eq!(forked.log().len(), (target as usize).min(orig_log.len()));
        }
        assert_eq!(ledger.tick(), 6);
        assert_eq!(ledger.state(), orig_state.as_slice());
        assert_eq!(ledger.log(), orig_log.as_slice());
        assert_eq!(ledger.checksum(), orig_checksum);

        // Counterfactual fork diverges cleanly from main timeline.
        let mut alt = ledger.fork_at(3);
        assert_eq!(alt.state()[0], 120);
        assert_eq!(alt.state()[65], 50);
        assert!(alt.apply(77, 65, 9, 500));
        assert_eq!(alt.tick(), 4);
        assert_eq!(alt.state()[65], 500);
        assert_eq!(ledger.state()[65], 80);
    }
}
