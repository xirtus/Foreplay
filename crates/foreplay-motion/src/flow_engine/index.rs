// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Feature search trait implemented by brute-force fallback and KD/Ball-tree SoA indexes.

use crate::database::DIMS;

/// Query descriptor for sub-microsecond motion-matching pose search.
#[derive(Clone, Copy, Debug)]
pub struct SearchQuery {
    pub features: [f32; DIMS],
    /// Bitmask of permitted clip groups (`u64::MAX` = all clips).
    pub allowed_groups: u64,
    pub allow_sideways: bool,
    /// Optional upper bound (`current_cost - stay_bias`) for early branch pruning.
    pub max_cost: f32,
}

impl Default for SearchQuery {
    fn default() -> Self {
        Self {
            features: [0.0; DIMS],
            allowed_groups: u64::MAX,
            allow_sideways: true,
            max_cost: f32::INFINITY,
        }
    }
}

/// Result of a single nearest-neighbor motion-matching search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchHit {
    pub frame: usize,
    pub cost: f32,
    pub visited_blocks: u32,
}

/// Abstract index enabling swap-in replacement of `Database::search`'s O(N) scan.
pub trait FeatureIndex {
    fn search(&self, query: &SearchQuery) -> SearchHit;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
