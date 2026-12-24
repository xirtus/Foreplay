//! Deterministic Zero-Stutter Wave-Function-Collapse (WFC) City & Interior World Synthesizer
//! (`foreplay-core::wfc_world`, `MPL-2.0`).
//!
//! Uses `u64` possibility bitmasks per grid cell (up to 64 tile rules per tileset) with
//! precomputed cardinal socket compatibility tables and a fixed-capacity ring-buffer queue
//! for **O(1) bitwise constraint propagation** with zero heap allocation per propagation step.
//!
//! Determinism & streaming guarantees:
//! - Shannon-entropy cell selection with `SplitMix64` tie-breaking.
//! - Deterministic seed-advance retry on contradiction (`backtracks` tracked in receipt).
//! - Any synthesized world compresses down to an 8-byte 64-bit seed footprint
//!   (`WfcGrid::to_seed_footprint_bytes()`) that reproduces a bit-exact `state_hash`.

use serde::{Deserialize, Serialize};
use std::time::Instant;

// ============================================================================
// Socket Constants & Deterministic Hashing
// ============================================================================

/// Cardinal edge socket identifier used for WFC tile adjacency constraints.
pub type WfcSocket = u8;

/// Open air, courtyard, lot, or open room floor edge.
pub const SOCKET_OPEN: WfcSocket = 0;
/// Roadway or narrow corridor passage edge.
pub const SOCKET_ROAD: WfcSocket = 1;
/// Solid wall, building facade, or stone barrier edge.
pub const SOCKET_WALL: WfcSocket = 2;
/// Doorway, storefront entrance, or archway edge.
pub const SOCKET_DOOR: WfcSocket = 3;
/// Open paved plaza or grand chamber floor edge.
pub const SOCKET_PLAZA: WfcSocket = 4;

/// Maximum number of tile rules supported by a single `u64` bitmask tileset.
pub const WFC_MAX_TILES: usize = 64;

/// Cardinal direction indices matching `sockets_nesw`: `[North, East, South, West]`.
const DIR_NORTH: usize = 0;
const DIR_EAST: usize = 1;
const DIR_SOUTH: usize = 2;
const DIR_WEST: usize = 3;

/// 64-bit golden-ratio Weyl increment (`floor(2^64 / phi)`).
const GOLDEN_RATIO_64: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic SplitMix64 mixing function.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(GOLDEN_RATIO_64);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Converts a 64-bit hash into a deterministic `f64` in `[0.0, 1.0)`.
#[inline]
fn hash_to_unit_f64(hash: u64) -> f64 {
    ((hash >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Returns the opposite cardinal direction index (`N<->S`, `E<->W`).
#[inline]
const fn opposite_dir(dir: usize) -> usize {
    (dir + 2) & 3
}

// ============================================================================
// Tile Rule & Bitmask TileSet
// ============================================================================

/// Single WFC tile prototype with cardinal sockets `[North, East, South, West]`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WfcTileRule {
    /// Stable tile rule identifier.
    pub id: u16,
    /// Human-readable tile name for diagnostics and editor inspection.
    pub name: &'static str,
    /// Cardinal edge sockets ordered `[North, East, South, West]`.
    pub sockets_nesw: [WfcSocket; 4],
    /// Relative selection weight (must be finite and strictly positive).
    pub weight: f32,
    /// Whether this tile spawns destructible geometry (e.g., alley walls, barricades, pillars).
    pub is_destructible: bool,
    /// Mesh/prefab identifier for downstream instancing.
    pub mesh_prefab_id: u32,
}

/// Precomputed WFC tileset supporting up to 64 tile rules with O(1) bitwise compatibility lookup.
#[derive(Clone, PartialEq, Debug)]
pub struct WfcTileSet {
    rules: Vec<WfcTileRule>,
    /// `compat[tile_idx][dir]` is a `u64` bitmask of all tile indices allowed in direction `dir`.
    compat: Vec<[u64; 4]>,
    /// Cached `f64` weights for Shannon entropy calculation.
    weights: Vec<f64>,
    /// Cached `w * ln(w)` terms for Shannon entropy calculation.
    weight_log_weights: Vec<f64>,
    /// Bitmask with bits `0..rules.len()` set.
    all_mask: u64,
}

impl WfcTileSet {
    /// Constructs a validated `WfcTileSet` (1..=64 rules) and precomputes directional
    /// compatibility bitmasks for zero-allocation arc-consistency propagation.
    pub fn new(rules: Vec<WfcTileRule>) -> Result<Self, &'static str> {
        if rules.is_empty() {
            return Err("WFC tileset must contain at least one tile rule");
        }
        if rules.len() > WFC_MAX_TILES {
            return Err("WFC tileset supports at most 64 tile rules");
        }

        let mut weights = Vec::with_capacity(rules.len());
        let mut weight_log_weights = Vec::with_capacity(rules.len());
        for rule in &rules {
            if !rule.weight.is_finite() || rule.weight <= 0.0 {
                return Err("WFC tile rule weight must be finite and strictly positive");
            }
            let w = f64::from(rule.weight);
            weights.push(w);
            weight_log_weights.push(w * w.ln());
        }

        let mut compat = vec![[0u64; 4]; rules.len()];
        for (a_rule, compat_row) in rules.iter().zip(compat.iter_mut()) {
            for (dir, compat_slot) in compat_row.iter_mut().enumerate() {
                let opp = opposite_dir(dir);
                let mut mask = 0u64;
                for (b_idx, b_rule) in rules.iter().enumerate() {
                    if a_rule.sockets_nesw[dir] == b_rule.sockets_nesw[opp] {
                        mask |= 1u64 << b_idx;
                    }
                }
                *compat_slot = mask;
            }
        }

        let all_mask = if rules.len() == WFC_MAX_TILES {
            u64::MAX
        } else {
            (1u64 << rules.len()) - 1
        };

        Ok(Self {
            rules,
            compat,
            weights,
            weight_log_weights,
            all_mask,
        })
    }

    /// Returns all tile rules in this tileset.
    #[must_use]
    pub fn rules(&self) -> &[WfcTileRule] {
        &self.rules
    }

    /// Returns the number of tile rules in this tileset.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` if the tileset has no rules.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Returns the bitmask representing all valid tiles in this tileset.
    #[must_use]
    pub const fn all_tiles_mask(&self) -> u64 {
        self.all_mask
    }

    /// Returns the bitmask of tiles compatible with `tile_index` in cardinal direction `dir`
    /// (`0 = North, 1 = East, 2 = South, 3 = West`).
    #[must_use]
    pub fn compatible_mask(&self, tile_index: usize, dir: usize) -> u64 {
        if tile_index < self.compat.len() && dir < 4 {
            self.compat[tile_index][dir]
        } else {
            0
        }
    }

    /// Looks up a tile rule by its bit index (`0..self.len()`).
    #[must_use]
    pub fn tile_by_index(&self, index: usize) -> Option<&WfcTileRule> {
        self.rules.get(index)
    }

    /// Built-in urban city-block preset featuring roads, intersections, corners, plazas,
    /// buildings, storefronts, and destructible alley walls/barricades.
    #[must_use]
    pub fn urban_city_block() -> Self {
        const O: WfcSocket = SOCKET_OPEN;
        const R: WfcSocket = SOCKET_ROAD;
        const W: WfcSocket = SOCKET_WALL;
        const D: WfcSocket = SOCKET_DOOR;
        const P: WfcSocket = SOCKET_PLAZA;

        let specs: &[(&'static str, [WfcSocket; 4], f32, bool, u32)] = &[
            // Roads, intersections, tees, corners, and cul-de-sacs
            ("road_straight_ns", [R, O, R, O], 2.5, false, 1001),
            ("road_straight_ew", [O, R, O, R], 2.5, false, 1002),
            ("road_intersection_4", [R, R, R, R], 1.2, false, 1003),
            ("road_tee_n", [R, R, O, R], 1.5, false, 1004),
            ("road_tee_e", [R, R, R, O], 1.5, false, 1005),
            ("road_tee_s", [O, R, R, R], 1.5, false, 1006),
            ("road_tee_w", [R, O, R, R], 1.5, false, 1007),
            ("road_corner_ne", [R, R, O, O], 1.8, false, 1008),
            ("road_corner_es", [O, R, R, O], 1.8, false, 1009),
            ("road_corner_sw", [O, O, R, R], 1.8, false, 1010),
            ("road_corner_wn", [R, O, O, R], 1.8, false, 1011),
            ("road_culdesac_n", [R, O, O, O], 0.6, false, 1012),
            ("road_culdesac_e", [O, R, O, O], 0.6, false, 1013),
            ("road_culdesac_s", [O, O, R, O], 0.6, false, 1014),
            ("road_culdesac_w", [O, O, O, R], 0.6, false, 1015),
            // Open lots & plazas
            ("open_lot", [O, O, O, O], 2.0, false, 1100),
            ("plaza_center", [P, P, P, P], 1.8, false, 1101),
            ("plaza_edge_n", [O, P, P, P], 1.4, false, 1102),
            ("plaza_edge_e", [P, O, P, P], 1.4, false, 1103),
            ("plaza_edge_s", [P, P, O, P], 1.4, false, 1104),
            ("plaza_edge_w", [P, P, P, O], 1.4, false, 1105),
            ("plaza_corner_ne", [O, O, P, P], 1.2, false, 1106),
            ("plaza_corner_es", [P, O, O, P], 1.2, false, 1107),
            ("plaza_corner_sw", [P, P, O, O], 1.2, false, 1108),
            ("plaza_corner_wn", [O, P, P, O], 1.2, false, 1109),
            ("plaza_strip_ns", [P, O, P, O], 0.9, false, 1110),
            ("plaza_strip_ew", [O, P, O, P], 0.9, false, 1111),
            ("plaza_cap_n", [P, O, O, O], 0.7, false, 1112),
            ("plaza_cap_e", [O, P, O, O], 0.7, false, 1113),
            ("plaza_cap_s", [O, O, P, O], 0.7, false, 1114),
            ("plaza_cap_w", [O, O, O, P], 0.7, false, 1115),
            ("plaza_road_link_n", [R, O, P, O], 1.0, false, 1116),
            ("plaza_road_link_s", [P, O, R, O], 1.0, false, 1117),
            ("plaza_road_link_e", [O, R, O, P], 1.0, false, 1118),
            ("plaza_road_link_w", [O, P, O, R], 1.0, false, 1119),
            // Buildings & storefronts
            ("building_core", [W, W, W, W], 2.2, false, 1200),
            ("building_facade_n", [O, W, W, W], 1.5, false, 1201),
            ("building_facade_e", [W, O, W, W], 1.5, false, 1202),
            ("building_facade_s", [W, W, O, W], 1.5, false, 1203),
            ("building_facade_w", [W, W, W, O], 1.5, false, 1204),
            ("building_corner_ne", [O, O, W, W], 1.3, false, 1205),
            ("building_corner_es", [W, O, O, W], 1.3, false, 1206),
            ("building_corner_sw", [W, W, O, O], 1.3, false, 1207),
            ("building_corner_wn", [O, W, W, O], 1.3, false, 1208),
            ("building_storefront_n", [D, W, W, W], 1.2, false, 1209),
            ("building_storefront_e", [W, D, W, W], 1.2, false, 1210),
            ("building_storefront_s", [W, W, D, W], 1.2, false, 1211),
            ("building_storefront_w", [W, W, W, D], 1.2, false, 1212),
            ("sidewalk_entry_n", [O, O, D, O], 1.2, false, 1213),
            ("sidewalk_entry_e", [O, O, O, D], 1.2, false, 1214),
            ("sidewalk_entry_s", [D, O, O, O], 1.2, false, 1215),
            ("sidewalk_entry_w", [O, D, O, O], 1.2, false, 1216),
            // Destructible alley walls, crumbling ends, barricades, and gates
            ("destructible_alley_wall_ns", [W, O, W, O], 1.6, true, 1300),
            ("destructible_alley_wall_ew", [O, W, O, W], 1.6, true, 1301),
            ("destructible_alley_cap_n", [W, O, O, O], 1.0, true, 1302),
            ("destructible_alley_cap_e", [O, W, O, O], 1.0, true, 1303),
            ("destructible_alley_cap_s", [O, O, W, O], 1.0, true, 1304),
            ("destructible_alley_cap_w", [O, O, O, W], 1.0, true, 1305),
            (
                "destructible_alley_barricade",
                [O, O, O, O],
                1.1,
                true,
                1306,
            ),
            ("destructible_alley_gate_n", [D, O, O, O], 0.9, true, 1307),
            ("destructible_alley_gate_e", [O, D, O, O], 0.9, true, 1308),
            ("destructible_alley_gate_s", [O, O, D, O], 0.9, true, 1309),
            ("destructible_alley_gate_w", [O, O, O, D], 0.9, true, 1310),
        ];

        let rules = specs
            .iter()
            .enumerate()
            .map(
                |(i, &(name, sockets_nesw, weight, is_destructible, mesh_prefab_id))| WfcTileRule {
                    id: i as u16,
                    name,
                    sockets_nesw,
                    weight,
                    is_destructible,
                    mesh_prefab_id,
                },
            )
            .collect();

        Self::new(rules).expect("urban_city_block preset must be valid")
    }

    /// Built-in dungeon interior preset featuring corridors, rooms, doorways,
    /// destructible pillars/secret dead-ends, and solid stone blocks.
    #[must_use]
    pub fn dungeon_interior() -> Self {
        const O: WfcSocket = SOCKET_OPEN;
        const R: WfcSocket = SOCKET_ROAD;
        const W: WfcSocket = SOCKET_WALL;
        const D: WfcSocket = SOCKET_DOOR;

        let specs: &[(&'static str, [WfcSocket; 4], f32, bool, u32)] = &[
            // Solid stone
            ("solid_stone", [W, W, W, W], 3.0, false, 2000),
            // Corridors
            ("corridor_ns", [R, W, R, W], 2.5, false, 2001),
            ("corridor_ew", [W, R, W, R], 2.5, false, 2002),
            ("corridor_cross", [R, R, R, R], 1.2, false, 2003),
            ("corridor_tee_n", [R, R, W, R], 1.4, false, 2004),
            ("corridor_tee_e", [R, R, R, W], 1.4, false, 2005),
            ("corridor_tee_s", [W, R, R, R], 1.4, false, 2006),
            ("corridor_tee_w", [R, W, R, R], 1.4, false, 2007),
            ("corridor_corner_ne", [R, R, W, W], 1.8, false, 2008),
            ("corridor_corner_es", [W, R, R, W], 1.8, false, 2009),
            ("corridor_corner_sw", [W, W, R, R], 1.8, false, 2010),
            ("corridor_corner_wn", [R, W, W, R], 1.8, false, 2011),
            ("corridor_secret_deadend_n", [R, W, W, W], 0.8, true, 2012),
            ("corridor_secret_deadend_e", [W, R, W, W], 0.8, true, 2013),
            ("corridor_secret_deadend_s", [W, W, R, W], 0.8, true, 2014),
            ("corridor_secret_deadend_w", [W, W, W, R], 0.8, true, 2015),
            // Rooms & pillars
            ("room_floor", [O, O, O, O], 2.4, false, 2100),
            ("room_pillar", [O, O, O, O], 1.2, true, 2101),
            ("room_wall_n", [W, O, O, O], 1.8, false, 2102),
            ("room_wall_e", [O, W, O, O], 1.8, false, 2103),
            ("room_wall_s", [O, O, W, O], 1.8, false, 2104),
            ("room_wall_w", [O, O, O, W], 1.8, false, 2105),
            ("room_corner_ne", [W, W, O, O], 1.5, false, 2106),
            ("room_corner_es", [O, W, W, O], 1.5, false, 2107),
            ("room_corner_sw", [O, O, W, W], 1.5, false, 2108),
            ("room_corner_wn", [W, O, O, W], 1.5, false, 2109),
            ("room_hall_ns", [O, W, O, W], 1.2, false, 2110),
            ("room_hall_ew", [W, O, W, O], 1.2, false, 2111),
            ("room_alcove_n", [O, W, W, W], 0.9, false, 2112),
            ("room_alcove_e", [W, O, W, W], 0.9, false, 2113),
            ("room_alcove_s", [W, W, O, W], 0.9, false, 2114),
            ("room_alcove_w", [W, W, W, O], 0.9, false, 2115),
            // Doorways & destructible gates
            ("doorway_corridor_n", [R, W, D, W], 1.3, true, 2200),
            ("doorway_corridor_e", [W, R, W, D], 1.3, true, 2201),
            ("doorway_corridor_s", [D, W, R, W], 1.3, true, 2202),
            ("doorway_corridor_w", [W, D, W, R], 1.3, true, 2203),
            ("room_door_n", [D, O, O, O], 1.3, false, 2204),
            ("room_door_e", [O, D, O, O], 1.3, false, 2205),
            ("room_door_s", [O, O, D, O], 1.3, false, 2206),
            ("room_door_w", [O, O, O, D], 1.3, false, 2207),
            ("door_cap_n", [D, W, W, W], 0.5, true, 2208),
            ("door_cap_e", [W, D, W, W], 0.5, true, 2209),
            ("door_cap_s", [W, W, D, W], 0.5, true, 2210),
            ("door_cap_w", [W, W, W, D], 0.5, true, 2211),
        ];

        let rules = specs
            .iter()
            .enumerate()
            .map(
                |(i, &(name, sockets_nesw, weight, is_destructible, mesh_prefab_id))| WfcTileRule {
                    id: i as u16,
                    name,
                    sockets_nesw,
                    weight,
                    is_destructible,
                    mesh_prefab_id,
                },
            )
            .collect();

        Self::new(rules).expect("dungeon_interior preset must be valid")
    }
}

// ============================================================================
// Synthesized Grid & Receipt
// ============================================================================

/// Telemetry and determinism receipt produced by [`WfcWorldSynthesizer::synthesize`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct WfcSynthesisReceipt {
    /// Master 64-bit seed used to synthesize this grid.
    pub seed: u64,
    /// Grid width in cells.
    pub width: usize,
    /// Grid height in cells.
    pub height: usize,
    /// Total cells collapsed in the final valid grid (`width * height`).
    pub cells_collapsed: usize,
    /// Number of contradiction retries before finding a valid solution.
    pub backtracks: usize,
    /// Number of collapsed cells whose tile rule has `is_destructible == true`.
    pub destructible_tiles: usize,
    /// Deterministic 64-bit hash over `(width, height, tile_ids...)`.
    pub state_hash: u64,
    /// Wall-clock synthesis duration in microseconds.
    pub elapsed_us: u64,
}

/// Fully collapsed deterministic WFC tile grid.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct WfcGrid {
    /// Master 64-bit seed that reproduces this grid bit-for-bit.
    pub seed: u64,
    /// Grid width in cells.
    pub width: usize,
    /// Grid height in cells.
    pub height: usize,
    /// Row-major (`y * width + x`) tile indices into the [`WfcTileSet`].
    pub tile_indices: Vec<u16>,
}

impl WfcGrid {
    /// Returns the tile index at `(x, y)`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, x: usize, y: usize) -> Option<u16> {
        if x < self.width && y < self.height {
            self.tile_indices.get(y * self.width + x).copied()
        } else {
            None
        }
    }

    /// Returns the resolved [`WfcTileRule`] at `(x, y)` for the given tileset.
    #[must_use]
    pub fn tile_rule<'a>(
        &self,
        x: usize,
        y: usize,
        tileset: &'a WfcTileSet,
    ) -> Option<&'a WfcTileRule> {
        let idx = self.get(x, y)? as usize;
        tileset.tile_by_index(idx)
    }

    /// Verifies that 100% of neighboring cardinal sockets match across the entire grid.
    #[must_use]
    pub fn verify_all_adjacencies(&self, tileset: &WfcTileSet) -> bool {
        let Some(expected_len) = self.width.checked_mul(self.height) else {
            return false;
        };
        if self.tile_indices.len() != expected_len {
            return false;
        }
        let rule_count = tileset.len();
        if rule_count == 0 {
            return false;
        }

        for y in 0..self.height {
            for x in 0..self.width {
                let idx = self.tile_indices[y * self.width + x] as usize;
                let Some(tile) = tileset.tile_by_index(idx) else {
                    return false;
                };

                if x + 1 < self.width {
                    let east_idx = self.tile_indices[y * self.width + (x + 1)] as usize;
                    let Some(east_tile) = tileset.tile_by_index(east_idx) else {
                        return false;
                    };
                    if tile.sockets_nesw[DIR_EAST] != east_tile.sockets_nesw[DIR_WEST] {
                        return false;
                    }
                }

                if y + 1 < self.height {
                    let south_idx = self.tile_indices[(y + 1) * self.width + x] as usize;
                    let Some(south_tile) = tileset.tile_by_index(south_idx) else {
                        return false;
                    };
                    if tile.sockets_nesw[DIR_SOUTH] != south_tile.sockets_nesw[DIR_NORTH] {
                        return false;
                    }
                }
            }
        }

        true
    }

    /// Returns the compact 8-byte little-endian seed footprint that reproduces this world.
    #[must_use]
    pub const fn to_seed_footprint_bytes(&self) -> [u8; 8] {
        self.seed.to_le_bytes()
    }

    /// Computes a deterministic 64-bit state hash over grid dimensions and collapsed tile IDs.
    #[must_use]
    pub fn state_hash(&self, tileset: &WfcTileSet) -> u64 {
        let mut h = splitmix64((self.width as u64).rotate_left(32) ^ (self.height as u64));
        for &tile_idx in &self.tile_indices {
            let tile_id = tileset
                .tile_by_index(tile_idx as usize)
                .map_or(tile_idx, |r| r.id);
            h = splitmix64(h ^ u64::from(tile_id));
        }
        h
    }
}

// ============================================================================
// Wave-Function-Collapse World Synthesizer
// ============================================================================

/// Zero-stutter deterministic WFC world synthesizer using `u64` bitmask arc-consistency.
#[derive(Clone, Copy, Default, Debug)]
pub struct WfcWorldSynthesizer;

impl WfcWorldSynthesizer {
    /// Synthesizes a contradiction-free `width x height` world grid from `seed` and `tileset`.
    ///
    /// Uses Shannon-entropy cell selection with `SplitMix64` tie-breaking, fixed-capacity
    /// ring-buffer queue propagation (zero heap allocation per propagation step), and
    /// deterministic seed-advance retries up to `max_attempts`.
    pub fn synthesize(
        seed: u64,
        width: usize,
        height: usize,
        tileset: &WfcTileSet,
        max_attempts: usize,
    ) -> Result<(WfcGrid, WfcSynthesisReceipt), &'static str> {
        if width == 0 || height == 0 {
            return Err("WFC grid dimensions must be non-zero");
        }
        if tileset.is_empty() {
            return Err("WFC tileset must contain at least one rule");
        }
        if max_attempts == 0 {
            return Err("WFC max_attempts must be at least 1");
        }
        let total_cells = width
            .checked_mul(height)
            .ok_or("WFC grid dimensions overflow")?;

        let start = Instant::now();
        let all_mask = tileset.all_tiles_mask();

        // Pre-allocate all scratch buffers once so propagation steps perform zero allocations.
        let mut wave = vec![all_mask; total_cells];
        let mut queue = vec![0usize; total_cells];
        let mut in_queue = vec![false; total_cells];

        for attempt in 0..max_attempts {
            let mut rng_state = splitmix64(seed ^ (attempt as u64).wrapping_mul(GOLDEN_RATIO_64));
            wave.fill(all_mask);
            in_queue.fill(false);

            let mut contradiction = false;

            loop {
                // 1. Observe: select uncollapsed cell with minimum Shannon entropy (+ tiny noise).
                let mut best_cell: Option<usize> = None;
                let mut best_score = f64::INFINITY;

                for (cell_idx, &mask) in wave.iter().enumerate() {
                    let count = mask.count_ones();
                    if count == 0 {
                        contradiction = true;
                        break;
                    }
                    if count == 1 {
                        continue;
                    }

                    let entropy = shannon_entropy(mask, tileset);
                    let noise_hash =
                        splitmix64(rng_state ^ (cell_idx as u64).wrapping_mul(GOLDEN_RATIO_64));
                    let score = entropy + hash_to_unit_f64(noise_hash) * 1e-6;
                    if score < best_score {
                        best_score = score;
                        best_cell = Some(cell_idx);
                    }
                }

                if contradiction {
                    break;
                }

                let Some(cell_idx) = best_cell else {
                    // All cells collapsed to a single valid tile!
                    break;
                };

                // 2. Collapse: weighted deterministic draw from the selected cell's mask.
                rng_state = splitmix64(rng_state);
                let chosen_tile = sample_weighted_tile(wave[cell_idx], tileset, rng_state);
                wave[cell_idx] = 1u64 << chosen_tile;

                // 3. Propagate: fixed-capacity ring-buffer arc-consistency (zero heap alloc).
                let mut q_head = 0usize;
                let mut q_tail = 0usize;
                let mut q_len = 0usize;

                queue[q_tail] = cell_idx;
                q_tail = (q_tail + 1) % total_cells;
                q_len += 1;
                in_queue[cell_idx] = true;

                while q_len > 0 {
                    let curr = queue[q_head];
                    q_head = (q_head + 1) % total_cells;
                    q_len -= 1;
                    in_queue[curr] = false;

                    let curr_mask = wave[curr];
                    let cx = curr % width;
                    let cy = curr / width;

                    let neighbors: [(usize, Option<usize>); 4] = [
                        (DIR_NORTH, cy.checked_sub(1).map(|ny| ny * width + cx)),
                        (
                            DIR_EAST,
                            if cx + 1 < width {
                                Some(cy * width + (cx + 1))
                            } else {
                                None
                            },
                        ),
                        (
                            DIR_SOUTH,
                            if cy + 1 < height {
                                Some((cy + 1) * width + cx)
                            } else {
                                None
                            },
                        ),
                        (DIR_WEST, cx.checked_sub(1).map(|nx| cy * width + nx)),
                    ];

                    for (dir, maybe_neighbor) in neighbors {
                        let Some(n_idx) = maybe_neighbor else {
                            continue;
                        };
                        let old_n_mask = wave[n_idx];

                        let mut allowed = 0u64;
                        let mut bits = curr_mask;
                        while bits != 0 {
                            let t_idx = bits.trailing_zeros() as usize;
                            allowed |= tileset.compat[t_idx][dir];
                            bits &= bits - 1;
                        }

                        let new_n_mask = old_n_mask & allowed;
                        if new_n_mask == 0 {
                            contradiction = true;
                            break;
                        }
                        if new_n_mask != old_n_mask {
                            wave[n_idx] = new_n_mask;
                            if !in_queue[n_idx] {
                                queue[q_tail] = n_idx;
                                q_tail = (q_tail + 1) % total_cells;
                                q_len += 1;
                                in_queue[n_idx] = true;
                            }
                        }
                    }

                    if contradiction {
                        // Clear remaining `in_queue` flags touched during this propagation.
                        while q_len > 0 {
                            let rem = queue[q_head];
                            q_head = (q_head + 1) % total_cells;
                            q_len -= 1;
                            in_queue[rem] = false;
                        }
                        break;
                    }
                }

                if contradiction {
                    break;
                }
            }

            if !contradiction {
                let mut tile_indices = Vec::with_capacity(total_cells);
                let mut destructible_tiles = 0usize;
                for &mask in &wave {
                    let tile_idx = mask.trailing_zeros() as usize;
                    if tileset.rules[tile_idx].is_destructible {
                        destructible_tiles += 1;
                    }
                    tile_indices.push(tile_idx as u16);
                }

                let grid = WfcGrid {
                    seed,
                    width,
                    height,
                    tile_indices,
                };
                let state_hash = grid.state_hash(tileset);
                let elapsed_us = start.elapsed().as_micros() as u64;

                let receipt = WfcSynthesisReceipt {
                    seed,
                    width,
                    height,
                    cells_collapsed: total_cells,
                    backtracks: attempt,
                    destructible_tiles,
                    state_hash,
                    elapsed_us,
                };

                return Ok((grid, receipt));
            }
        }

        Err("WFC synthesis exceeded max_attempts without finding a contradiction-free grid")
    }
}

/// Computes Shannon entropy `ln(sum_w) - sum(w * ln(w)) / sum_w` for a non-empty possibility mask.
#[inline]
fn shannon_entropy(mask: u64, tileset: &WfcTileSet) -> f64 {
    let mut sum_w = 0.0_f64;
    let mut sum_w_ln_w = 0.0_f64;
    let mut bits = mask;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        sum_w += tileset.weights[idx];
        sum_w_ln_w += tileset.weight_log_weights[idx];
        bits &= bits - 1;
    }
    sum_w.ln() - (sum_w_ln_w / sum_w)
}

/// Deterministically samples one set bit index from `mask` proportional to tile weights.
#[inline]
fn sample_weighted_tile(mask: u64, tileset: &WfcTileSet, rng_state: u64) -> usize {
    let mut total_w = 0.0_f64;
    let mut bits = mask;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        total_w += tileset.weights[idx];
        bits &= bits - 1;
    }

    let threshold = hash_to_unit_f64(rng_state) * total_w;
    let mut accum = 0.0_f64;
    let mut last_idx = mask.trailing_zeros() as usize;
    let mut scan = mask;
    while scan != 0 {
        let idx = scan.trailing_zeros() as usize;
        last_idx = idx;
        accum += tileset.weights[idx];
        if accum > threshold {
            return idx;
        }
        scan &= scan - 1;
    }
    last_idx
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wfc_urban_city_block_synthesizes_16x16_deterministically_with_valid_sockets() {
        let tileset = WfcTileSet::urban_city_block();
        assert!(tileset.len() <= WFC_MAX_TILES);

        let seed = 0x5EED_C17E_2026_0001u64;
        let (grid_a, receipt_a) = WfcWorldSynthesizer::synthesize(seed, 16, 16, &tileset, 64)
            .expect("16x16 urban city block should synthesize");
        let (grid_b, receipt_b) = WfcWorldSynthesizer::synthesize(seed, 16, 16, &tileset, 64)
            .expect("repeated 16x16 urban city block synthesis should succeed");

        assert_eq!(receipt_a.width, 16);
        assert_eq!(receipt_a.height, 16);
        assert_eq!(receipt_a.cells_collapsed, 256);
        assert_eq!(grid_a, grid_b);
        assert_eq!(receipt_a.state_hash, receipt_b.state_hash);
        assert_eq!(receipt_a.backtracks, receipt_b.backtracks);
        assert_eq!(receipt_a.destructible_tiles, receipt_b.destructible_tiles);
        assert!(
            grid_a.verify_all_adjacencies(&tileset),
            "every cardinal neighbor socket in the 16x16 urban city block must match"
        );
        assert_eq!(grid_a.to_seed_footprint_bytes().len(), 8);
    }

    #[test]
    fn wfc_dungeon_interior_reproduces_bit_exact_hash_from_64bit_seed() {
        let tileset = WfcTileSet::dungeon_interior();
        assert!(tileset.len() <= WFC_MAX_TILES);

        let original_seed = 0xD006_E000_CAFE_BABEu64;
        let (grid_first, receipt_first) =
            WfcWorldSynthesizer::synthesize(original_seed, 16, 16, &tileset, 64)
                .expect("16x16 dungeon interior should synthesize");
        assert!(grid_first.verify_all_adjacencies(&tileset));

        // Serialize to 8-byte seed footprint and reconstruct from those 8 bytes alone.
        let footprint: [u8; 8] = grid_first.to_seed_footprint_bytes();
        assert_eq!(footprint.len(), 8);
        let recovered_seed = u64::from_le_bytes(footprint);
        assert_eq!(recovered_seed, original_seed);

        let (grid_replayed, receipt_replayed) =
            WfcWorldSynthesizer::synthesize(recovered_seed, 16, 16, &tileset, 64)
                .expect("replayed 16x16 dungeon interior should synthesize");

        assert!(grid_replayed.verify_all_adjacencies(&tileset));
        assert_eq!(grid_first.tile_indices, grid_replayed.tile_indices);
        assert_eq!(receipt_first.state_hash, receipt_replayed.state_hash);
        assert_eq!(receipt_first.cells_collapsed, 256);
        assert_eq!(receipt_replayed.cells_collapsed, 256);

        // Verify a distinct seed produces a different hash.
        let (_grid_other, receipt_other) =
            WfcWorldSynthesizer::synthesize(original_seed ^ 0x1, 16, 16, &tileset, 64)
                .expect("alternate seed dungeon interior should synthesize");
        assert_ne!(receipt_first.state_hash, receipt_other.state_hash);
    }
}
