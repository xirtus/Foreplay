//! Pure-math 2D/XZ RVO2/ORCA crowd avoidance with zero per-tick heap allocations.
//!
//! Uses a reusable counting-sort CSR uniform spatial grid (with safe hash-grid fallback
//! for extreme coordinates), grid-sorted SoA streaming, fixed-capacity stack buffers for
//! ORCA half-plane constraints, and a deterministic 2D linear program solver (van den Berg
//! et al.) so dense NPC crowds separate cleanly without collisions, NaN contagion, or
//! per-frame allocator churn.

use std::cell::RefCell;

use bevy_math::Vec2;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::serde_math;

mod transport;
pub use transport::{
    CrowdGaussian, CrowdSourceCohort, CrowdTargetCohort, CrowdTransportAssignment,
    CrowdTransportError, CrowdTransportPlan, CrowdTransportRoute, plan_crowd_transport,
};

/// Maximum number of neighbor ORCA constraints considered per agent on the stack (zero heap alloc).
pub const MAX_ORCA_NEIGHBORS: usize = 32;

const ORCA_EPSILON: f32 = 1e-5;

/// Below this agent count, a direct stack scan beats CSR grid setup with zero heap touches.
const DIRECT_SCAN_THRESHOLD: usize = 24;

/// Upper bound on dense uniform grid cell count (`256 * 256`); wider worlds use CSR spatial hash.
const MAX_DENSE_GRID_CELLS: usize = 65_536;

/// Maximum cell dimension on either axis for dense uniform grids.
const MAX_DENSE_GRID_DIM: usize = 4_096;

/// Safe bound on quantized `i64` cell coordinates (`|coord / cell| < 4.5e18`) preventing
/// any float-to-int saturation or debug integer overflow when probing `(ix +/- 2, iy +/- 2)`.
const MAX_QUANTIZED_CELL_COORD: f64 = 4.5e18;

/// Average agents per `neighbor_dist x neighbor_dist` cell above which adaptive half-cell
/// ring-pruning beats 3x3 coalesced scanning.
const HALF_CELL_DENSITY_THRESHOLD: f64 = 8.0;

/// Kinematic crowd agent on the 2D / XZ navigation plane.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrowdAgent {
    pub id: EntityId,
    #[serde(with = "serde_math::vec2")]
    pub position: Vec2,
    #[serde(with = "serde_math::vec2")]
    pub velocity: Vec2,
    #[serde(with = "serde_math::vec2")]
    pub preferred_velocity: Vec2,
    pub radius: f32,
    pub max_speed: f32,
}

/// Tuning parameters for [`CrowdAvoidance`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrowdConfig {
    /// Maximum distance at which neighboring agents generate ORCA constraints.
    pub neighbor_dist: f32,
    /// Look-ahead time horizon (seconds) for reciprocal velocity obstacles.
    pub time_horizon: f32,
    /// Fixed simulation step (seconds) used for collision recovery and integration.
    pub dt: f32,
    /// Small extra safety margin added to combined radii for discrete-step robustness.
    pub safety_margin: f32,
}

impl Default for CrowdConfig {
    fn default() -> Self {
        Self {
            neighbor_dist: 8.0,
            time_horizon: 2.0,
            dt: 1.0 / 60.0,
            safety_margin: 0.02,
        }
    }
}

impl CrowdConfig {
    /// Exports crowd steering parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.crowd.neighbor_dist"),
                intent: "Crowd avoidance neighbor detection radius".to_string(),
                unit: "meters".to_string(),
                min: 0.5,
                max: 50.0,
                default_value: f64::from(self.neighbor_dist),
            },
            FeelSpecKnob {
                key: format!("{prefix}.crowd.time_horizon"),
                intent: "RVO2 look-ahead time horizon".to_string(),
                unit: "seconds".to_string(),
                min: 0.1,
                max: 10.0,
                default_value: f64::from(self.time_horizon),
            },
            FeelSpecKnob {
                key: format!("{prefix}.crowd.safety_margin"),
                intent: "Extra radial clearance margin between crowd agents".to_string(),
                unit: "meters".to_string(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.safety_margin),
            },
        ]
    }
}

/// Reusable zero-allocation counting-sort CSR spatial grid scratch buffer for [`CrowdAvoidance`].
///
/// After the first call warms up buffer capacities, subsequent ticks perform zero heap
/// allocations while streaming grid-sorted SoA attributes linearly through L1 cache.
#[derive(Clone, Debug, Default)]
pub struct CrowdGridScratch {
    cell_starts: Vec<u32>,
    cell_cursor: Vec<u32>,
    agent_cell: Vec<u32>,
    agent_hash_xy: Vec<(i64, i64)>,
    sorted_indices: Vec<u32>,
    pos_x: Vec<f32>,
    pos_y: Vec<f32>,
    vel_x: Vec<f32>,
    vel_y: Vec<f32>,
    radius: Vec<f32>,
    agent_id: Vec<u64>,
    extreme_agents: Vec<u32>,
    sep_agent_disp: Vec<f32>,
    sep_cell_dirty: Vec<u8>,
    sep_candidates: Vec<usize>,
}

impl CrowdGridScratch {
    /// Creates an empty reusable scratch buffer (grows lazily on first use).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a scratch buffer pre-sized for `agent_capacity` agents and `cell_capacity` cells.
    pub fn with_capacity(agent_capacity: usize, cell_capacity: usize) -> Self {
        Self {
            cell_starts: Vec::with_capacity(cell_capacity + 1),
            cell_cursor: Vec::with_capacity(cell_capacity),
            agent_cell: Vec::with_capacity(agent_capacity),
            agent_hash_xy: Vec::with_capacity(agent_capacity),
            sorted_indices: Vec::with_capacity(agent_capacity),
            pos_x: Vec::with_capacity(agent_capacity),
            pos_y: Vec::with_capacity(agent_capacity),
            vel_x: Vec::with_capacity(agent_capacity),
            vel_y: Vec::with_capacity(agent_capacity),
            radius: Vec::with_capacity(agent_capacity),
            agent_id: Vec::with_capacity(agent_capacity),
            extreme_agents: Vec::new(),
            sep_agent_disp: Vec::with_capacity(agent_capacity),
            sep_cell_dirty: Vec::with_capacity(cell_capacity),
            sep_candidates: Vec::with_capacity(32),
        }
    }
}

thread_local! {
    static CROWD_GRID_SCRATCH: RefCell<CrowdGridScratch> = RefCell::new(CrowdGridScratch::new());
}

#[derive(Clone, Copy, Debug)]
enum GridLayout {
    Empty,
    Dense {
        min_x: f64,
        min_y: f64,
        cell_size: f64,
        width: usize,
        height: usize,
        half_cell: bool,
    },
    Hashed {
        mask: usize,
    },
}

#[inline]
fn hash_cell(ix: i64, iy: i64, mask: usize) -> usize {
    let h = (ix as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((iy as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    ((h ^ (h >> 32)) as usize) & mask
}

#[inline]
fn is_valid_orca_agent(agent: &CrowdAgent) -> bool {
    agent.position.is_finite() && agent.velocity.is_finite() && agent.radius.is_finite()
}

#[inline]
fn is_valid_sep_agent(agent: &CrowdAgent) -> bool {
    agent.position.is_finite() && agent.radius.is_finite()
}

#[inline]
fn sanitize_positive_config(value: f32, min_val: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.max(min_val)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_non_neg_config(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

/// Directed half-plane `det(direction, v - point) >= 0`.
#[derive(Clone, Copy, Debug, Default)]
struct OrcaLine {
    point: Vec2,
    direction: Vec2,
}

#[inline]
fn det(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Stack-resident top-`MAX_ORCA_NEIGHBORS` collector with deterministic `(dist_sq, orig_idx)`
/// tie-breaking, cached worst-entry fast rejection, and CSR slot tracking for zero-gather SoA.
struct TopNeighbors {
    indices: [u32; MAX_ORCA_NEIGHBORS],
    slots: [u32; MAX_ORCA_NEIGHBORS],
    dists: [f32; MAX_ORCA_NEIGHBORS],
    count: usize,
    worst_slot: usize,
    worst_dist: f32,
    worst_idx: u32,
}

impl TopNeighbors {
    #[inline]
    fn new() -> Self {
        Self {
            indices: [0; MAX_ORCA_NEIGHBORS],
            slots: [0; MAX_ORCA_NEIGHBORS],
            dists: [f32::INFINITY; MAX_ORCA_NEIGHBORS],
            count: 0,
            worst_slot: 0,
            worst_dist: f32::INFINITY,
            worst_idx: u32::MAX,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.count = 0;
        self.worst_slot = 0;
        self.worst_dist = f32::INFINITY;
        self.worst_idx = u32::MAX;
    }

    #[inline]
    fn consider(&mut self, orig_idx: u32, csr_slot: u32, d_sq: f32) {
        if self.count < MAX_ORCA_NEIGHBORS {
            self.indices[self.count] = orig_idx;
            self.slots[self.count] = csr_slot;
            self.dists[self.count] = d_sq;
            self.count += 1;
            if self.count == MAX_ORCA_NEIGHBORS {
                self.recompute_worst();
            }
        } else if d_sq < self.worst_dist || (d_sq == self.worst_dist && orig_idx < self.worst_idx) {
            self.indices[self.worst_slot] = orig_idx;
            self.slots[self.worst_slot] = csr_slot;
            self.dists[self.worst_slot] = d_sq;
            self.recompute_worst();
        }
    }

    #[inline]
    fn recompute_worst(&mut self) {
        let mut ws = 0usize;
        let mut wd = self.dists[0];
        let mut wi = self.indices[0];
        for slot in 1..MAX_ORCA_NEIGHBORS {
            let d = self.dists[slot];
            let idx = self.indices[slot];
            if d > wd || (d == wd && idx > wi) {
                wd = d;
                wi = idx;
                ws = slot;
            }
        }
        self.worst_slot = ws;
        self.worst_dist = wd;
        self.worst_idx = wi;
    }

    #[inline]
    fn sort_deterministic(&mut self) {
        for i in 1..self.count {
            let idx = self.indices[i];
            let csr_slot = self.slots[i];
            let dist = self.dists[i];
            let mut k = i;
            while k > 0
                && (self.dists[k - 1] > dist
                    || (self.dists[k - 1] == dist && self.indices[k - 1] > idx))
            {
                self.indices[k] = self.indices[k - 1];
                self.slots[k] = self.slots[k - 1];
                self.dists[k] = self.dists[k - 1];
                k -= 1;
            }
            self.indices[k] = idx;
            self.slots[k] = csr_slot;
            self.dists[k] = dist;
        }
    }
}

/// Builds a counting-sort CSR spatial grid in `scratch` over valid agents in `agents`.
///
/// When `pack_orca_soa` is `true`, uses [`is_valid_orca_agent`] and packs full grid-sorted SoA
/// (`pos_x`, `pos_y`, `vel_x`, `vel_y`, `radius`, `agent_id`), optionally adapting to half-cell
/// resolution when `allow_adaptive_half_cell` is set and density exceeds
/// [`HALF_CELL_DENSITY_THRESHOLD`]. Otherwise uses [`is_valid_sep_agent`] and packs
/// `pos_x`, `pos_y`, `radius`.
fn build_csr_grid(
    agents: &[CrowdAgent],
    base_cell_size: f64,
    pack_orca_soa: bool,
    allow_adaptive_half_cell: bool,
    scratch: &mut CrowdGridScratch,
) -> GridLayout {
    let count = agents.len();
    scratch.extreme_agents.clear();
    scratch.agent_cell.clear();
    scratch.agent_cell.resize(count, u32::MAX);

    let base_inv_cell = 1.0_f64 / base_cell_size;

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut valid_count = 0usize;

    for (i, a) in agents.iter().enumerate() {
        let valid = if pack_orca_soa {
            is_valid_orca_agent(a)
        } else {
            is_valid_sep_agent(a)
        };
        if !valid {
            continue;
        }
        let px = f64::from(a.position.x);
        let py = f64::from(a.position.y);
        if (px * base_inv_cell).abs() >= MAX_QUANTIZED_CELL_COORD * 0.5
            || (py * base_inv_cell).abs() >= MAX_QUANTIZED_CELL_COORD * 0.5
        {
            scratch.extreme_agents.push(i as u32);
            continue;
        }
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
        valid_count += 1;
    }

    if valid_count == 0 {
        scratch.sorted_indices.clear();
        scratch.pos_x.clear();
        scratch.pos_y.clear();
        scratch.radius.clear();
        return GridLayout::Empty;
    }

    let base_span_x = (max_x - min_x) * base_inv_cell;
    let base_span_y = (max_y - min_y) * base_inv_cell;

    let base_fits_dense = base_span_x.is_finite()
        && base_span_y.is_finite()
        && base_span_x < (MAX_DENSE_GRID_DIM as f64 - 1.0)
        && base_span_y < (MAX_DENSE_GRID_DIM as f64 - 1.0)
        && {
            let w = (base_span_x.floor() as usize).saturating_add(1);
            let h = (base_span_y.floor() as usize).saturating_add(1);
            w.saturating_mul(h) <= MAX_DENSE_GRID_CELLS
        };

    if base_fits_dense {
        let base_w = (base_span_x.floor() as usize).saturating_add(1);
        let base_h = (base_span_y.floor() as usize).saturating_add(1);
        let avg_per_cell = (valid_count as f64) / ((base_w * base_h) as f64);

        let mut cell_size = base_cell_size;
        let mut inv_cell = base_inv_cell;
        let mut width = base_w;
        let mut height = base_h;
        let mut half_cell = false;

        if allow_adaptive_half_cell && avg_per_cell > HALF_CELL_DENSITY_THRESHOLD {
            let cand_cell = base_cell_size * 0.5;
            let cand_inv = 1.0_f64 / cand_cell;
            let sx = (max_x - min_x) * cand_inv;
            let sy = (max_y - min_y) * cand_inv;
            if sx < (MAX_DENSE_GRID_DIM as f64 - 1.0) && sy < (MAX_DENSE_GRID_DIM as f64 - 1.0) {
                let cw = (sx.floor() as usize).saturating_add(1);
                let ch = (sy.floor() as usize).saturating_add(1);
                if cw.saturating_mul(ch) <= MAX_DENSE_GRID_CELLS {
                    cell_size = cand_cell;
                    inv_cell = cand_inv;
                    width = cw;
                    height = ch;
                    half_cell = true;
                }
            }
        }

        let num_cells = width * height;
        scratch.cell_starts.clear();
        scratch.cell_starts.resize(num_cells + 1, 0);

        for (i, a) in agents.iter().enumerate() {
            let valid = if pack_orca_soa {
                is_valid_orca_agent(a)
            } else {
                is_valid_sep_agent(a)
            };
            if !valid {
                continue;
            }
            let px = f64::from(a.position.x);
            let py = f64::from(a.position.y);
            if (px * base_inv_cell).abs() >= MAX_QUANTIZED_CELL_COORD * 0.5
                || (py * base_inv_cell).abs() >= MAX_QUANTIZED_CELL_COORD * 0.5
            {
                continue;
            }
            let cx = (((px - min_x) * inv_cell).floor() as usize).min(width - 1);
            let cy = (((py - min_y) * inv_cell).floor() as usize).min(height - 1);
            let cid = cy * width + cx;
            scratch.agent_cell[i] = cid as u32;
            scratch.cell_starts[cid + 1] += 1;
        }

        for c in 0..num_cells {
            scratch.cell_starts[c + 1] += scratch.cell_starts[c];
        }
        scratch.cell_cursor.clear();
        scratch
            .cell_cursor
            .extend_from_slice(&scratch.cell_starts[..num_cells]);

        scratch.sorted_indices.resize(valid_count, 0);
        scratch.pos_x.resize(valid_count, 0.0);
        scratch.pos_y.resize(valid_count, 0.0);
        scratch.radius.resize(valid_count, 0.0);
        if pack_orca_soa {
            scratch.vel_x.resize(valid_count, 0.0);
            scratch.vel_y.resize(valid_count, 0.0);
            scratch.agent_id.resize(valid_count, 0);
        }

        for (i, a) in agents.iter().enumerate() {
            let cid = scratch.agent_cell[i];
            if cid == u32::MAX {
                continue;
            }
            let dst = scratch.cell_cursor[cid as usize] as usize;
            scratch.cell_cursor[cid as usize] = (dst + 1) as u32;
            scratch.sorted_indices[dst] = i as u32;
            scratch.pos_x[dst] = a.position.x;
            scratch.pos_y[dst] = a.position.y;
            scratch.radius[dst] = a.radius.max(0.0);
            if pack_orca_soa {
                scratch.vel_x[dst] = a.velocity.x;
                scratch.vel_y[dst] = a.velocity.y;
                scratch.agent_id[dst] = a.id.0;
            }
        }

        GridLayout::Dense {
            min_x,
            min_y,
            cell_size,
            width,
            height,
            half_cell,
        }
    } else {
        let bucket_count = (valid_count.saturating_mul(2))
            .next_power_of_two()
            .clamp(64, MAX_DENSE_GRID_CELLS);
        let mask = bucket_count - 1;

        scratch.cell_starts.clear();
        scratch.cell_starts.resize(bucket_count + 1, 0);
        scratch.agent_hash_xy.clear();
        scratch.agent_hash_xy.resize(count, (0, 0));

        for (i, a) in agents.iter().enumerate() {
            let valid = if pack_orca_soa {
                is_valid_orca_agent(a)
            } else {
                is_valid_sep_agent(a)
            };
            if !valid {
                continue;
            }
            let px = f64::from(a.position.x) * base_inv_cell;
            let py = f64::from(a.position.y) * base_inv_cell;
            if px.abs() >= MAX_QUANTIZED_CELL_COORD * 0.5
                || py.abs() >= MAX_QUANTIZED_CELL_COORD * 0.5
            {
                continue;
            }
            let ix = px.floor() as i64;
            let iy = py.floor() as i64;
            let bucket = hash_cell(ix, iy, mask);
            scratch.agent_hash_xy[i] = (ix, iy);
            scratch.agent_cell[i] = bucket as u32;
            scratch.cell_starts[bucket + 1] += 1;
        }

        for b in 0..bucket_count {
            scratch.cell_starts[b + 1] += scratch.cell_starts[b];
        }
        scratch.cell_cursor.clear();
        scratch
            .cell_cursor
            .extend_from_slice(&scratch.cell_starts[..bucket_count]);

        scratch.sorted_indices.resize(valid_count, 0);
        scratch.pos_x.resize(valid_count, 0.0);
        scratch.pos_y.resize(valid_count, 0.0);
        scratch.radius.resize(valid_count, 0.0);
        if pack_orca_soa {
            scratch.vel_x.resize(valid_count, 0.0);
            scratch.vel_y.resize(valid_count, 0.0);
            scratch.agent_id.resize(valid_count, 0);
        }

        for (i, a) in agents.iter().enumerate() {
            let bucket = scratch.agent_cell[i];
            if bucket == u32::MAX {
                continue;
            }
            let dst = scratch.cell_cursor[bucket as usize] as usize;
            scratch.cell_cursor[bucket as usize] = (dst + 1) as u32;
            scratch.sorted_indices[dst] = i as u32;
            scratch.pos_x[dst] = a.position.x;
            scratch.pos_y[dst] = a.position.y;
            scratch.radius[dst] = a.radius.max(0.0);
            if pack_orca_soa {
                scratch.vel_x[dst] = a.velocity.x;
                scratch.vel_y[dst] = a.velocity.y;
                scratch.agent_id[dst] = a.id.0;
            }
        }

        GridLayout::Hashed { mask }
    }
}

/// Deterministic, zero-allocation RVO2 / ORCA crowd steering solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CrowdAvoidance {
    pub config: CrowdConfig,
}

impl CrowdAvoidance {
    pub fn new(config: CrowdConfig) -> Self {
        Self { config }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn build_orca_line(
        agent_pos: Vec2,
        agent_vel: Vec2,
        agent_radius: f32,
        agent_id: u64,
        other_pos: Vec2,
        other_vel: Vec2,
        other_radius: f32,
        other_id: u64,
        inv_time_horizon: f32,
        inv_time_step: f32,
        safety_margin: f32,
    ) -> Option<OrcaLine> {
        let rel_pos = other_pos - agent_pos;
        let rel_vel = agent_vel - other_vel;
        let dist_sq = rel_pos.length_squared();
        if !dist_sq.is_finite() || !rel_vel.is_finite() {
            return None;
        }
        let combined_radius = agent_radius + other_radius + safety_margin;
        let combined_radius_sq = combined_radius * combined_radius;

        let (direction, u) = if dist_sq > combined_radius_sq {
            let w = rel_vel - inv_time_horizon * rel_pos;
            let w_len_sq = w.length_squared();
            let dot_product1 = w.dot(rel_pos);

            if dot_product1 < 0.0 && dot_product1 * dot_product1 > combined_radius_sq * w_len_sq {
                let w_len = w_len_sq.sqrt();
                let unit_w = if w_len > ORCA_EPSILON {
                    w / w_len
                } else {
                    Vec2::X
                };
                let dir = Vec2::new(unit_w.y, -unit_w.x);
                let u_vec = (combined_radius * inv_time_horizon - w_len) * unit_w;
                (dir, u_vec)
            } else {
                let leg = (dist_sq - combined_radius_sq).max(0.0).sqrt();
                let dir = if det(rel_pos, w) >= -1e-4 {
                    Vec2::new(
                        rel_pos.x * leg - rel_pos.y * combined_radius,
                        rel_pos.x * combined_radius + rel_pos.y * leg,
                    ) / dist_sq
                } else {
                    -Vec2::new(
                        rel_pos.x * leg + rel_pos.y * combined_radius,
                        -rel_pos.x * combined_radius + rel_pos.y * leg,
                    ) / dist_sq
                };
                let dot_product2 = rel_vel.dot(dir);
                let u_vec = dot_product2 * dir - rel_vel;
                (dir, u_vec)
            }
        } else {
            let w = rel_vel - inv_time_step * rel_pos;
            let w_len = w.length();
            let unit_w = if w_len > ORCA_EPSILON {
                w / w_len
            } else {
                let angle = if agent_id < other_id {
                    0.0
                } else {
                    std::f32::consts::PI
                };
                Vec2::new(angle.cos(), angle.sin())
            };
            let dir = Vec2::new(unit_w.y, -unit_w.x);
            let u_vec = (combined_radius * inv_time_step - w_len) * unit_w;
            (dir, u_vec)
        };

        let point = agent_vel + 0.5 * u;
        if point.is_finite() && direction.is_finite() {
            Some(OrcaLine { point, direction })
        } else {
            None
        }
    }

    #[inline]
    fn finish_orca_lp(
        preferred_velocity: Vec2,
        raw_max_speed: f32,
        lines: &[OrcaLine],
        proj_lines: &mut [OrcaLine; MAX_ORCA_NEIGHBORS],
    ) -> Vec2 {
        let max_speed = sanitize_non_neg_config(raw_max_speed);
        let pref_raw = if preferred_velocity.is_finite() {
            preferred_velocity
        } else {
            Vec2::ZERO
        };
        let max_speed_sq = max_speed * max_speed;
        let pref_len_sq = pref_raw.length_squared();
        let mut pref = if !pref_len_sq.is_finite() {
            let max_abs = pref_raw.x.abs().max(pref_raw.y.abs());
            if max_abs > 0.0 {
                (pref_raw / max_abs).normalize_or_zero() * max_speed
            } else {
                Vec2::ZERO
            }
        } else if !max_speed_sq.is_finite() {
            pref_raw
        } else if pref_len_sq > max_speed_sq {
            pref_raw.normalize_or_zero() * max_speed
        } else {
            pref_raw
        };

        let line_count = lines.len();
        if line_count > 0 && pref.length_squared() > ORCA_EPSILON {
            let right_tangent = Vec2::new(pref.y, -pref.x);
            let biased = pref + 0.08 * right_tangent;
            let pref_len = pref.length();
            pref = biased.normalize_or_zero() * pref_len;
        }

        let mut new_vel = pref;
        let line_fail = linear_program_2(lines, max_speed, pref, false, &mut new_vel);
        if line_fail < line_count {
            linear_program_3(lines, line_fail, max_speed, &mut new_vel, proj_lines);
        }
        if new_vel.is_finite() {
            new_vel
        } else {
            Vec2::ZERO
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_orca_from_agents(
        agent: &CrowdAgent,
        agents: &[CrowdAgent],
        top: &mut TopNeighbors,
        lines: &mut [OrcaLine; MAX_ORCA_NEIGHBORS],
        proj_lines: &mut [OrcaLine; MAX_ORCA_NEIGHBORS],
        inv_time_horizon: f32,
        inv_time_step: f32,
        safety_margin: f32,
    ) -> Vec2 {
        top.sort_deterministic();
        let mut line_count = 0usize;
        let agent_radius = agent.radius.max(0.0);

        for &j_u32 in &top.indices[..top.count] {
            let other = agents[j_u32 as usize];
            if let Some(line) = Self::build_orca_line(
                agent.position,
                agent.velocity,
                agent_radius,
                agent.id.0,
                other.position,
                other.velocity,
                other.radius.max(0.0),
                other.id.0,
                inv_time_horizon,
                inv_time_step,
                safety_margin,
            ) {
                lines[line_count] = line;
                line_count += 1;
            }
        }

        Self::finish_orca_lp(
            agent.preferred_velocity,
            agent.max_speed,
            &lines[..line_count],
            proj_lines,
        )
    }

    /// Zero-gather ORCA solver reading agent & neighbor attributes straight from L1-hot
    /// grid-sorted SoA. Sentinel `csr_slot == u32::MAX` falls back to `agents[orig_idx]`
    /// (only reachable when `extreme_agents` is non-empty).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_orca_from_soa(
        agent: &CrowdAgent,
        agent_slot: usize,
        agents: &[CrowdAgent],
        scratch: &CrowdGridScratch,
        top: &mut TopNeighbors,
        lines: &mut [OrcaLine; MAX_ORCA_NEIGHBORS],
        proj_lines: &mut [OrcaLine; MAX_ORCA_NEIGHBORS],
        inv_time_horizon: f32,
        inv_time_step: f32,
        safety_margin: f32,
    ) -> Vec2 {
        top.sort_deterministic();
        let mut line_count = 0usize;

        let pos_x = &scratch.pos_x;
        let pos_y = &scratch.pos_y;
        let vel_x = &scratch.vel_x;
        let vel_y = &scratch.vel_y;
        let radius = &scratch.radius;
        let agent_id = &scratch.agent_id;
        let has_extreme = !scratch.extreme_agents.is_empty();

        let a_pos = Vec2::new(pos_x[agent_slot], pos_y[agent_slot]);
        let a_vel = Vec2::new(vel_x[agent_slot], vel_y[agent_slot]);
        let a_rad = radius[agent_slot];
        let a_id = agent_id[agent_slot];

        for m in 0..top.count {
            let slot = top.slots[m];
            let (o_pos, o_vel, o_rad, o_id) = if !has_extreme || slot != u32::MAX {
                let s = slot as usize;
                (
                    Vec2::new(pos_x[s], pos_y[s]),
                    Vec2::new(vel_x[s], vel_y[s]),
                    radius[s],
                    agent_id[s],
                )
            } else {
                let o = agents[top.indices[m] as usize];
                (o.position, o.velocity, o.radius.max(0.0), o.id.0)
            };

            if let Some(line) = Self::build_orca_line(
                a_pos,
                a_vel,
                a_rad,
                a_id,
                o_pos,
                o_vel,
                o_rad,
                o_id,
                inv_time_horizon,
                inv_time_step,
                safety_margin,
            ) {
                lines[line_count] = line;
                line_count += 1;
            }
        }

        Self::finish_orca_lp(
            agent.preferred_velocity,
            agent.max_speed,
            &lines[..line_count],
            proj_lines,
        )
    }

    /// Computes a collision-free steering velocity for `agents[agent_idx]` with zero heap allocations.
    pub fn compute_agent_velocity(&self, agent_idx: usize, agents: &[CrowdAgent]) -> Vec2 {
        let Some(&agent) = agents.get(agent_idx) else {
            return Vec2::ZERO;
        };
        if !is_valid_orca_agent(&agent) {
            return Vec2::ZERO;
        }

        let inv_time_horizon = 1.0 / sanitize_positive_config(self.config.time_horizon, 1e-4, 2.0);
        let inv_time_step = 1.0 / sanitize_positive_config(self.config.dt, 1e-4, 1.0 / 60.0);
        let safety_margin = sanitize_non_neg_config(self.config.safety_margin);
        let neighbor_dist = sanitize_non_neg_config(self.config.neighbor_dist);
        let neighbor_dist_sq = neighbor_dist * neighbor_dist;

        let mut top = TopNeighbors::new();
        let mut lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
        let mut proj_lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
        for (j, other) in agents.iter().enumerate() {
            if j == agent_idx || !is_valid_orca_agent(other) {
                continue;
            }
            let d_sq = (other.position - agent.position).length_squared();
            if !d_sq.is_finite() || d_sq > neighbor_dist_sq {
                continue;
            }
            top.consider(j as u32, u32::MAX, d_sq);
        }

        Self::solve_orca_from_agents(
            &agent,
            agents,
            &mut top,
            &mut lines,
            &mut proj_lines,
            inv_time_horizon,
            inv_time_step,
            safety_margin,
        )
    }

    /// Computes steering velocities for all agents into `out_velocities` using a reusable
    /// [`CrowdGridScratch`] (zero per-tick heap allocations after warmup).
    pub fn step_velocities_with_scratch(
        &self,
        agents: &[CrowdAgent],
        out_velocities: &mut [Vec2],
        scratch: &mut CrowdGridScratch,
    ) {
        let count = agents.len().min(out_velocities.len());
        if count == 0 {
            return;
        }
        let out_velocities = &mut out_velocities[..count];

        let neighbor_dist = sanitize_non_neg_config(self.config.neighbor_dist);
        let neighbor_dist_sq = neighbor_dist * neighbor_dist;

        if count <= DIRECT_SCAN_THRESHOLD || !neighbor_dist_sq.is_finite() {
            for (i, out_vel) in out_velocities.iter_mut().enumerate() {
                *out_vel = self.compute_agent_velocity(i, agents);
            }
            return;
        }

        let inv_time_horizon = 1.0 / sanitize_positive_config(self.config.time_horizon, 1e-4, 2.0);
        let inv_time_step = 1.0 / sanitize_positive_config(self.config.dt, 1e-4, 1.0 / 60.0);
        let safety_margin = sanitize_non_neg_config(self.config.safety_margin);

        let base_cell = if neighbor_dist > 0.0 {
            f64::from(neighbor_dist) * 1.0001
        } else {
            1.0_f64
        };

        let layout = build_csr_grid(agents, base_cell, true, true, scratch);

        out_velocities.fill(Vec2::ZERO);

        let mut top = TopNeighbors::new();
        let mut lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
        let mut proj_lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];

        match layout {
            GridLayout::Empty => {}
            GridLayout::Dense {
                min_x,
                min_y,
                cell_size,
                width,
                height,
                half_cell,
            } => {
                let starts = &scratch.cell_starts;
                let pos_x = &scratch.pos_x;
                let pos_y = &scratch.pos_y;
                let sorted_indices = &scratch.sorted_indices;
                let extreme = &scratch.extreme_agents;

                if !half_cell {
                    // Sparse / medium density: 3-row coalesced full-SoA cell-order traversal.
                    for cy in 0..height {
                        let y_lo = cy.saturating_sub(1);
                        let y_hi = (cy + 1).min(height - 1);
                        let row_offset = cy * width;

                        for cx in 0..width {
                            let cid = row_offset + cx;
                            let cell_lo = starts[cid] as usize;
                            let cell_hi = starts[cid + 1] as usize;
                            if cell_lo == cell_hi {
                                continue;
                            }

                            let x_lo = cx.saturating_sub(1);
                            let x_hi = (cx + 1).min(width - 1);

                            let mut row_ranges = [(0usize, 0usize); 3];
                            let mut range_count = 0usize;
                            for ny in y_lo..=y_hi {
                                let base = ny * width;
                                let r_start = starts[base + x_lo] as usize;
                                let r_end = starts[base + x_hi + 1] as usize;
                                if r_start < r_end {
                                    row_ranges[range_count] = (r_start, r_end);
                                    range_count += 1;
                                }
                            }

                            for k in cell_lo..cell_hi {
                                let i_u32 = sorted_indices[k];
                                let i = i_u32 as usize;
                                if i >= count {
                                    continue;
                                }
                                let ax = pos_x[k];
                                let ay = pos_y[k];
                                top.reset();
                                let mut cutoff_sq = neighbor_dist_sq;

                                for &(r_start, r_end) in &row_ranges[..range_count] {
                                    let sx = &pos_x[r_start..r_end];
                                    let sy = &pos_y[r_start..r_end];
                                    let sidx = &sorted_indices[r_start..r_end];
                                    for m in 0..sx.len() {
                                        let dx = sx[m] - ax;
                                        let dy = sy[m] - ay;
                                        let d_sq = dx * dx + dy * dy;
                                        if d_sq <= cutoff_sq {
                                            let slot = r_start + m;
                                            if slot != k {
                                                top.consider(sidx[m], slot as u32, d_sq);
                                                if top.count == MAX_ORCA_NEIGHBORS {
                                                    cutoff_sq = top.worst_dist;
                                                }
                                            }
                                        }
                                    }
                                }

                                if !extreme.is_empty() {
                                    let agent_pos = Vec2::new(ax, ay);
                                    for &ej in extreme {
                                        if ej == i_u32 {
                                            continue;
                                        }
                                        let d_sq = (agents[ej as usize].position - agent_pos)
                                            .length_squared();
                                        if d_sq <= cutoff_sq {
                                            top.consider(ej, u32::MAX, d_sq);
                                            if top.count == MAX_ORCA_NEIGHBORS {
                                                cutoff_sq = top.worst_dist;
                                            }
                                        }
                                    }
                                }

                                out_velocities[i] = Self::solve_orca_from_soa(
                                    &agents[i],
                                    k,
                                    agents,
                                    scratch,
                                    &mut top,
                                    &mut lines,
                                    &mut proj_lines,
                                    inv_time_horizon,
                                    inv_time_step,
                                    safety_margin,
                                );
                            }
                        }
                    }
                } else {
                    // Dense plaza: half-cell inner 3x3 + exact conservative outer-ring pruning.
                    for cy in 0..height {
                        let y_in_lo = cy.saturating_sub(1);
                        let y_in_hi = (cy + 1).min(height - 1);
                        let row_off = cy * width;
                        let has_bot = cy >= 2;
                        let has_top = cy + 2 < height;
                        let bot_edge = min_y + ((cy.saturating_sub(1)) as f64) * cell_size;
                        let top_edge = min_y + ((cy + 2) as f64) * cell_size;

                        for cx in 0..width {
                            let cid = row_off + cx;
                            let cell_lo = starts[cid] as usize;
                            let cell_hi = starts[cid + 1] as usize;
                            if cell_lo == cell_hi {
                                continue;
                            }
                            let x_in_lo = cx.saturating_sub(1);
                            let x_in_hi = (cx + 1).min(width - 1);

                            let mut inner_ranges = [(0usize, 0usize); 3];
                            let mut inner_cnt = 0usize;
                            for ny in y_in_lo..=y_in_hi {
                                let base = ny * width;
                                let r0 = starts[base + x_in_lo] as usize;
                                let r1 = starts[base + x_in_hi + 1] as usize;
                                if r0 < r1 {
                                    inner_ranges[inner_cnt] = (r0, r1);
                                    inner_cnt += 1;
                                }
                            }

                            let has_left = cx >= 2;
                            let has_right = cx + 2 < width;
                            let x_out_lo = cx.saturating_sub(2);
                            let x_out_hi = (cx + 2).min(width - 1);
                            let left_edge = min_x + ((cx.saturating_sub(1)) as f64) * cell_size;
                            let right_edge = min_x + ((cx + 2) as f64) * cell_size;

                            for k in cell_lo..cell_hi {
                                let i_u32 = sorted_indices[k];
                                let i = i_u32 as usize;
                                if i >= count {
                                    continue;
                                }
                                let ax = pos_x[k];
                                let ay = pos_y[k];
                                top.reset();
                                let mut cutoff_sq = neighbor_dist_sq;

                                for &(r0, r1) in &inner_ranges[..inner_cnt] {
                                    let sx = &pos_x[r0..r1];
                                    let sy = &pos_y[r0..r1];
                                    let sidx = &sorted_indices[r0..r1];
                                    for m in 0..sx.len() {
                                        let dx = sx[m] - ax;
                                        let dy = sy[m] - ay;
                                        let d_sq = dx * dx + dy * dy;
                                        if d_sq <= cutoff_sq {
                                            let slot = r0 + m;
                                            if slot != k {
                                                top.consider(sidx[m], slot as u32, d_sq);
                                                if top.count == MAX_ORCA_NEIGHBORS {
                                                    cutoff_sq = top.worst_dist;
                                                }
                                            }
                                        }
                                    }
                                }

                                let ax64 = f64::from(ax);
                                let ay64 = f64::from(ay);

                                let scan_outer =
                                    |r0: usize, r1: usize, top: &mut TopNeighbors, cutoff: &mut f32| {
                                        let sx = &pos_x[r0..r1];
                                        let sy = &pos_y[r0..r1];
                                        let sidx = &sorted_indices[r0..r1];
                                        let mut csq = *cutoff;
                                        for m in 0..sx.len() {
                                            let dx = sx[m] - ax;
                                            let dy = sy[m] - ay;
                                            let d_sq = dx * dx + dy * dy;
                                            if d_sq <= csq {
                                                top.consider(sidx[m], (r0 + m) as u32, d_sq);
                                                if top.count == MAX_ORCA_NEIGHBORS {
                                                    csq = top.worst_dist;
                                                }
                                            }
                                        }
                                        *cutoff = csq;
                                    };

                                if has_bot {
                                    let d = (ay64 - bot_edge) * 0.9999;
                                    if d <= 0.0 || d * d <= f64::from(cutoff_sq) {
                                        let base = (cy - 2) * width;
                                        let r0 = starts[base + x_out_lo] as usize;
                                        let r1 = starts[base + x_out_hi + 1] as usize;
                                        if r0 < r1 {
                                            scan_outer(r0, r1, &mut top, &mut cutoff_sq);
                                        }
                                    }
                                }
                                if has_top {
                                    let d = (top_edge - ay64) * 0.9999;
                                    if d <= 0.0 || d * d <= f64::from(cutoff_sq) {
                                        let base = (cy + 2) * width;
                                        let r0 = starts[base + x_out_lo] as usize;
                                        let r1 = starts[base + x_out_hi + 1] as usize;
                                        if r0 < r1 {
                                            scan_outer(r0, r1, &mut top, &mut cutoff_sq);
                                        }
                                    }
                                }
                                if has_left {
                                    let d = (ax64 - left_edge) * 0.9999;
                                    if d <= 0.0 || d * d <= f64::from(cutoff_sq) {
                                        let nx = cx - 2;
                                        for ny in y_in_lo..=y_in_hi {
                                            let c = ny * width + nx;
                                            let r0 = starts[c] as usize;
                                            let r1 = starts[c + 1] as usize;
                                            if r0 < r1 {
                                                scan_outer(r0, r1, &mut top, &mut cutoff_sq);
                                            }
                                        }
                                    }
                                }
                                if has_right {
                                    let d = (right_edge - ax64) * 0.9999;
                                    if d <= 0.0 || d * d <= f64::from(cutoff_sq) {
                                        let nx = cx + 2;
                                        for ny in y_in_lo..=y_in_hi {
                                            let c = ny * width + nx;
                                            let r0 = starts[c] as usize;
                                            let r1 = starts[c + 1] as usize;
                                            if r0 < r1 {
                                                scan_outer(r0, r1, &mut top, &mut cutoff_sq);
                                            }
                                        }
                                    }
                                }

                                if !extreme.is_empty() {
                                    let agent_pos = Vec2::new(ax, ay);
                                    for &ej in extreme {
                                        if ej == i_u32 {
                                            continue;
                                        }
                                        let d_sq = (agents[ej as usize].position - agent_pos)
                                            .length_squared();
                                        if d_sq <= cutoff_sq {
                                            top.consider(ej, u32::MAX, d_sq);
                                            if top.count == MAX_ORCA_NEIGHBORS {
                                                cutoff_sq = top.worst_dist;
                                            }
                                        }
                                    }
                                }

                                out_velocities[i] = Self::solve_orca_from_soa(
                                    &agents[i],
                                    k,
                                    agents,
                                    scratch,
                                    &mut top,
                                    &mut lines,
                                    &mut proj_lines,
                                    inv_time_horizon,
                                    inv_time_step,
                                    safety_margin,
                                );
                            }
                        }
                    }
                }
            }
            GridLayout::Hashed { mask } => {
                let starts = &scratch.cell_starts;
                let pos_x = &scratch.pos_x;
                let pos_y = &scratch.pos_y;
                let sorted_indices = &scratch.sorted_indices;
                let hash_xy = &scratch.agent_hash_xy;
                let extreme = &scratch.extreme_agents;

                for k in 0..sorted_indices.len() {
                    let i_u32 = sorted_indices[k];
                    let i = i_u32 as usize;
                    if i >= count {
                        continue;
                    }
                    let ax = pos_x[k];
                    let ay = pos_y[k];
                    let (ix, iy) = hash_xy[i];
                    top.reset();
                    let mut cutoff_sq = neighbor_dist_sq;

                    let mut visited = [usize::MAX; 9];
                    let mut visited_len = 0usize;

                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            let b = hash_cell(ix.wrapping_add(dx), iy.wrapping_add(dy), mask);
                            if visited[..visited_len].contains(&b) {
                                continue;
                            }
                            visited[visited_len] = b;
                            visited_len += 1;

                            let r_start = starts[b] as usize;
                            let r_end = starts[b + 1] as usize;
                            let sx = &pos_x[r_start..r_end];
                            let sy = &pos_y[r_start..r_end];
                            let sidx = &sorted_indices[r_start..r_end];
                            for m in 0..sx.len() {
                                let ddx = sx[m] - ax;
                                let ddy = sy[m] - ay;
                                let d_sq = ddx * ddx + ddy * ddy;
                                if d_sq <= cutoff_sq {
                                    let slot = r_start + m;
                                    if slot != k {
                                        top.consider(sidx[m], slot as u32, d_sq);
                                        if top.count == MAX_ORCA_NEIGHBORS {
                                            cutoff_sq = top.worst_dist;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if !extreme.is_empty() {
                        let agent_pos = Vec2::new(ax, ay);
                        for &ej in extreme {
                            if ej == i_u32 {
                                continue;
                            }
                            let d_sq =
                                (agents[ej as usize].position - agent_pos).length_squared();
                            if d_sq <= cutoff_sq {
                                top.consider(ej, u32::MAX, d_sq);
                                if top.count == MAX_ORCA_NEIGHBORS {
                                    cutoff_sq = top.worst_dist;
                                }
                            }
                        }
                    }

                    out_velocities[i] = Self::solve_orca_from_soa(
                        &agents[i],
                        k,
                        agents,
                        scratch,
                        &mut top,
                        &mut lines,
                        &mut proj_lines,
                        inv_time_horizon,
                        inv_time_step,
                        safety_margin,
                    );
                }
            }
        }

        for &ei in &scratch.extreme_agents {
            let i = ei as usize;
            if i < count {
                out_velocities[i] = self.compute_agent_velocity(i, agents);
            }
        }
    }

    /// Computes steering velocities for all agents into `out_velocities` with zero per-tick
    /// heap allocations (reusing a thread-local [`CrowdGridScratch`]).
    pub fn step_velocities(&self, agents: &[CrowdAgent], out_velocities: &mut [Vec2]) {
        let count = agents.len().min(out_velocities.len());
        if count <= DIRECT_SCAN_THRESHOLD {
            for (i, out_vel) in out_velocities.iter_mut().enumerate().take(count) {
                *out_vel = self.compute_agent_velocity(i, agents);
            }
            return;
        }
        CROWD_GRID_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.step_velocities_with_scratch(agents, out_velocities, &mut scratch);
            } else {
                let mut local = CrowdGridScratch::new();
                self.step_velocities_with_scratch(agents, out_velocities, &mut local);
            }
        });
    }

    /// Computes velocities into `scratch_velocities`, updates agent velocities & positions,
    /// and resolves any residual discrete-step overlap deterministically using `scratch`
    /// (zero per-tick heap allocations after warmup).
    pub fn step_positions_with_scratch(
        &self,
        agents: &mut [CrowdAgent],
        scratch_velocities: &mut [Vec2],
        scratch: &mut CrowdGridScratch,
    ) {
        let count = agents.len().min(scratch_velocities.len());
        if count == 0 {
            return;
        }
        let agents = &mut agents[..count];
        let scratch_velocities = &mut scratch_velocities[..count];

        self.step_velocities_with_scratch(agents, scratch_velocities, scratch);

        let dt = sanitize_non_neg_config(self.config.dt);
        let mut max_radius = 0.0_f32;
        for i in 0..count {
            let vel = scratch_velocities[i];
            if agents[i].position.is_finite() && vel.is_finite() {
                agents[i].velocity = vel;
                let next_pos = agents[i].position + vel * dt;
                if next_pos.is_finite() {
                    agents[i].position = next_pos;
                }
            } else {
                agents[i].velocity = Vec2::ZERO;
            }
            if is_valid_sep_agent(&agents[i]) {
                max_radius = max_radius.max(agents[i].radius.max(0.0));
            }
        }

        if count <= 1 || max_radius <= 0.0 {
            return;
        }

        let max_pair_dist = 2.0 * max_radius;
        if count <= DIRECT_SCAN_THRESHOLD
            || !max_pair_dist.is_finite()
            || !(max_pair_dist * max_pair_dist).is_finite()
        {
            direct_hard_separation(agents);
            return;
        }

        // Separation cell size >= max(4 * max_radius, 0.5 * neighbor_dist) gives wide
        // displacement headroom (keeping stencil_r = 1) while staying compact in L1/L2 cache.
        let neighbor_dist = sanitize_non_neg_config(self.config.neighbor_dist);
        let sep_cell_size = (f64::from(max_radius) * 4.0)
            .max(f64::from(neighbor_dist) * 0.5)
            .max(1e-3)
            * 1.0001;
        let layout = build_csr_grid(agents, sep_cell_size, false, false, scratch);

        match layout {
            GridLayout::Empty => {
                if !scratch.extreme_agents.is_empty() {
                    direct_hard_separation_subset(agents, &scratch.extreme_agents);
                }
            }
            GridLayout::Dense {
                min_x,
                min_y,
                cell_size,
                width,
                height,
                ..
            } => {
                let inv_sep_cell = 1.0_f64 / cell_size;
                let num_cells = width * height;
                scratch.sep_cell_dirty.clear();
                scratch.sep_cell_dirty.resize(num_cells, 0);

                // Pass 1: Branchless half-stencil cell-order scan (checks every candidate pair
                // exactly once, streaming L1-hot SoA slices with zero `j <= i` branches).
                // In steady-state crowds with zero overlaps, we return immediately after this pass!
                let mut any_overlap = false;
                let mut min_overlap_i = usize::MAX;
                {
                    let starts = &scratch.cell_starts;
                    let pos_x = &scratch.pos_x;
                    let pos_y = &scratch.pos_y;
                    let rad = &scratch.radius;
                    let sorted_indices = &scratch.sorted_indices;
                    let dirty = &mut scratch.sep_cell_dirty;

                    for cy in 0..height {
                        let row_off = cy * width;
                        let has_next_row = cy + 1 < height;
                        let next_row_off = row_off + width;

                        for cx in 0..width {
                            let cid = row_off + cx;
                            let c_lo = starts[cid] as usize;
                            let c_hi = starts[cid + 1] as usize;
                            if c_lo == c_hi {
                                continue;
                            }

                            // 1a. Intra-cell upper triangle (zero `j <= i` branches).
                            for a in c_lo..c_hi {
                                let ax = pos_x[a];
                                let ay = pos_y[a];
                                let ra = rad[a];
                                for b in (a + 1)..c_hi {
                                    let dx = pos_x[b] - ax;
                                    let dy = pos_y[b] - ay;
                                    let min_d = ra + rad[b];
                                    if dx * dx + dy * dy < min_d * min_d {
                                        any_overlap = true;
                                        dirty[cid] = 1;
                                        min_overlap_i = min_overlap_i
                                            .min(sorted_indices[a] as usize)
                                            .min(sorted_indices[b] as usize);
                                    }
                                }
                            }

                            // 1b. Forward neighbor cell (cx + 1, cy).
                            if cx + 1 < width {
                                let n_cid = cid + 1;
                                let n_lo = starts[n_cid] as usize;
                                let n_hi = starts[n_cid + 1] as usize;
                                if n_lo < n_hi {
                                    for a in c_lo..c_hi {
                                        let ax = pos_x[a];
                                        let ay = pos_y[a];
                                        let ra = rad[a];
                                        for b in n_lo..n_hi {
                                            let dx = pos_x[b] - ax;
                                            let dy = pos_y[b] - ay;
                                            let min_d = ra + rad[b];
                                            if dx * dx + dy * dy < min_d * min_d {
                                                any_overlap = true;
                                                dirty[cid] = 1;
                                                dirty[n_cid] = 1;
                                                min_overlap_i = min_overlap_i
                                                    .min(sorted_indices[a] as usize)
                                                    .min(sorted_indices[b] as usize);
                                            }
                                        }
                                    }
                                }
                            }

                            // 1c. Forward row above: contiguous slice [cx-1 ..= cx+1] on row cy+1.
                            if has_next_row {
                                let x_lo = cx.saturating_sub(1);
                                let x_hi = (cx + 1).min(width - 1);
                                let n_lo = starts[next_row_off + x_lo] as usize;
                                let n_hi = starts[next_row_off + x_hi + 1] as usize;
                                if n_lo < n_hi {
                                    for a in c_lo..c_hi {
                                        let ax = pos_x[a];
                                        let ay = pos_y[a];
                                        let ra = rad[a];
                                        for b in n_lo..n_hi {
                                            let dx = pos_x[b] - ax;
                                            let dy = pos_y[b] - ay;
                                            let min_d = ra + rad[b];
                                            if dx * dx + dy * dy < min_d * min_d {
                                                any_overlap = true;
                                                dirty[cid] = 1;
                                                let b_cid =
                                                    scratch.agent_cell[sorted_indices[b] as usize]
                                                        as usize;
                                                dirty[b_cid] = 1;
                                                min_overlap_i = min_overlap_i
                                                    .min(sorted_indices[a] as usize)
                                                    .min(sorted_indices[b] as usize);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if !scratch.extreme_agents.is_empty() {
                    any_overlap = true;
                    min_overlap_i = 0;
                }

                if !any_overlap {
                    return;
                }

                // Pass 2: Resolve only dirty cells in exact lexicographical (i, j) B0 order.
                scratch.sep_agent_disp.clear();
                scratch.sep_agent_disp.resize(count, 0.0);
                let mut max_disp = 0.0_f32;
                let sep_cell_f32 = sep_cell_size as f32;

                for i in min_overlap_i..count {
                    let cid = scratch.agent_cell[i];
                    if cid == u32::MAX {
                        if is_valid_sep_agent(&agents[i]) {
                            direct_hard_separation_for_agent_dense(
                                agents,
                                i,
                                i + 1,
                                &mut scratch.sep_agent_disp,
                                &mut max_disp,
                                &mut scratch.sep_cell_dirty,
                                &scratch.agent_cell,
                                min_x,
                                min_y,
                                inv_sep_cell,
                                width,
                                height,
                                max_pair_dist,
                                sep_cell_f32,
                            );
                        }
                        continue;
                    }
                    if scratch.sep_cell_dirty[cid as usize] == 0 {
                        continue;
                    }

                    let pi = agents[i].position;
                    let r_i = agents[i].radius.max(0.0);
                    if !pi.is_finite() {
                        continue;
                    }

                    let reach = max_pair_dist + scratch.sep_agent_disp[i] + max_disp;
                    let stencil_r = if reach <= sep_cell_f32 {
                        1usize
                    } else {
                        ((reach / sep_cell_f32).ceil() as usize).max(1)
                    };

                    if stencil_r > 4 {
                        direct_hard_separation_for_agent_dense(
                            agents,
                            i,
                            i + 1,
                            &mut scratch.sep_agent_disp,
                            &mut max_disp,
                            &mut scratch.sep_cell_dirty,
                            &scratch.agent_cell,
                            min_x,
                            min_y,
                            inv_sep_cell,
                            width,
                            height,
                            max_pair_dist,
                            sep_cell_f32,
                        );
                        continue;
                    }

                    let cx = (cid as usize) % width;
                    let cy = (cid as usize) / width;
                    let y_lo = cy.saturating_sub(stencil_r);
                    let y_hi = (cy + stencil_r).min(height - 1);
                    let x_lo = cx.saturating_sub(stencil_r);
                    let x_hi = (cx + stencil_r).min(width - 1);

                    // First verify at least one j > i currently overlaps i; only then gather all
                    // stencil j > i (complete set for chain pushes) and apply exact B0 pushes.
                    let mut has_any = false;
                    {
                        let starts = &scratch.cell_starts;
                        let pos_x = &scratch.pos_x;
                        let pos_y = &scratch.pos_y;
                        let rad = &scratch.radius;
                        let sorted_indices = &scratch.sorted_indices;
                        let disp_pad = max_disp + 1e-4;
                        'dprobe: for ny in y_lo..=y_hi {
                            let base = ny * width;
                            let r_start = starts[base + x_lo] as usize;
                            let r_end = starts[base + x_hi + 1] as usize;
                            let sx = &pos_x[r_start..r_end];
                            let sy = &pos_y[r_start..r_end];
                            let sr = &rad[r_start..r_end];
                            let sidx = &sorted_indices[r_start..r_end];
                            for m in 0..sx.len() {
                                let j = sidx[m] as usize;
                                if j <= i {
                                    continue;
                                }
                                let dx = sx[m] - pi.x;
                                let dy = sy[m] - pi.y;
                                let bound = r_i + sr[m] + disp_pad;
                                if dx * dx + dy * dy >= bound * bound {
                                    continue;
                                }
                                let delta = agents[j].position - pi;
                                let min_d = r_i + sr[m];
                                let d_sq = delta.length_squared();
                                if min_d > 0.0 && d_sq.is_finite() && d_sq < min_d * min_d {
                                    has_any = true;
                                    break 'dprobe;
                                }
                            }
                        }
                        if !has_any {
                            for &ej in &scratch.extreme_agents {
                                let j = ej as usize;
                                if j <= i {
                                    continue;
                                }
                                let delta = agents[j].position - pi;
                                let min_d = r_i + agents[j].radius.max(0.0);
                                let d_sq = delta.length_squared();
                                if min_d > 0.0 && d_sq.is_finite() && d_sq < min_d * min_d {
                                    has_any = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !has_any {
                        continue;
                    }

                    scratch.sep_candidates.clear();
                    for ny in y_lo..=y_hi {
                        let base = ny * width;
                        let r_start = scratch.cell_starts[base + x_lo] as usize;
                        let r_end = scratch.cell_starts[base + x_hi + 1] as usize;
                        for &idx in &scratch.sorted_indices[r_start..r_end] {
                            let j = idx as usize;
                            if j > i {
                                scratch.sep_candidates.push(j);
                            }
                        }
                    }
                    for &ej in &scratch.extreme_agents {
                        let j = ej as usize;
                        if j > i {
                            scratch.sep_candidates.push(j);
                        }
                    }

                    scratch.sep_candidates.sort_unstable();

                    let mut fallback_from: Option<usize> = None;
                    let sep_candidates = &scratch.sep_candidates;
                    let sep_agent_disp = &mut scratch.sep_agent_disp;
                    let sep_cell_dirty = &mut scratch.sep_cell_dirty;
                    let agent_cell = &scratch.agent_cell;
                    for &j in sep_candidates {
                        let push_mag = separate_pair(agents, i, j);
                        if push_mag > 0.0 {
                            sep_agent_disp[i] += push_mag;
                            sep_agent_disp[j] += push_mag;
                            max_disp = max_disp.max(sep_agent_disp[i]).max(sep_agent_disp[j]);
                            mark_dirty_for_moved_agent(
                                agents[j].position,
                                agent_cell[j],
                                sep_cell_dirty,
                                min_x,
                                min_y,
                                inv_sep_cell,
                                width,
                                height,
                                max_pair_dist,
                                max_disp,
                                sep_cell_f32,
                            );
                            if max_pair_dist + sep_agent_disp[i] + max_disp
                                > (stencil_r as f32) * sep_cell_f32
                            {
                                fallback_from = Some(j + 1);
                                break;
                            }
                        }
                    }
                    if let Some(start_j) = fallback_from {
                        direct_hard_separation_for_agent_dense(
                            agents,
                            i,
                            start_j,
                            sep_agent_disp,
                            &mut max_disp,
                            sep_cell_dirty,
                            agent_cell,
                            min_x,
                            min_y,
                            inv_sep_cell,
                            width,
                            height,
                            max_pair_dist,
                            sep_cell_f32,
                        );
                    }
                }
            }
            GridLayout::Hashed { mask } => {
                scratch.sep_agent_disp.clear();
                scratch.sep_agent_disp.resize(count, 0.0);
                let mut max_disp = 0.0_f32;
                let sep_cell_f32 = sep_cell_size as f32;

                for i in 0..count {
                    let bucket = scratch.agent_cell[i];
                    if bucket == u32::MAX {
                        if is_valid_sep_agent(&agents[i]) {
                            direct_hard_separation_for_agent_tracked(
                                agents,
                                i,
                                i + 1,
                                &mut scratch.sep_agent_disp,
                                &mut max_disp,
                            );
                        }
                        continue;
                    }
                    if max_pair_dist + scratch.sep_agent_disp[i] + max_disp > sep_cell_f32 {
                        direct_hard_separation_for_agent_tracked(
                            agents,
                            i,
                            i + 1,
                            &mut scratch.sep_agent_disp,
                            &mut max_disp,
                        );
                        continue;
                    }

                    let pi = agents[i].position;
                    let r_i = agents[i].radius.max(0.0);
                    let (ix, iy) = scratch.agent_hash_xy[i];

                    let starts = &scratch.cell_starts;
                    let pos_x = &scratch.pos_x;
                    let pos_y = &scratch.pos_y;
                    let rad = &scratch.radius;
                    let sorted_indices = &scratch.sorted_indices;

                    let mut visited = [usize::MAX; 9];
                    let mut visited_len = 0usize;
                    let mut has_overlap = false;

                    'hprobe: for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            let b = hash_cell(ix.wrapping_add(dx), iy.wrapping_add(dy), mask);
                            if visited[..visited_len].contains(&b) {
                                continue;
                            }
                            visited[visited_len] = b;
                            visited_len += 1;

                            let r_start = starts[b] as usize;
                            let r_end = starts[b + 1] as usize;
                            let sx = &pos_x[r_start..r_end];
                            let sy = &pos_y[r_start..r_end];
                            let sr = &rad[r_start..r_end];
                            let sidx = &sorted_indices[r_start..r_end];
                            let disp_pad = max_disp + 1e-4;
                            for m in 0..sx.len() {
                                let j = sidx[m] as usize;
                                if j <= i {
                                    continue;
                                }
                                let ddx = sx[m] - pi.x;
                                let ddy = sy[m] - pi.y;
                                let bound = r_i + sr[m] + disp_pad;
                                if ddx * ddx + ddy * ddy >= bound * bound {
                                    continue;
                                }
                                let delta = agents[j].position - pi;
                                let min_d = r_i + sr[m];
                                let d_sq = delta.length_squared();
                                if min_d > 0.0 && d_sq.is_finite() && d_sq < min_d * min_d {
                                    has_overlap = true;
                                    break 'hprobe;
                                }
                            }
                        }
                    }

                    if !has_overlap && !scratch.extreme_agents.is_empty() {
                        for &ej in &scratch.extreme_agents {
                            let j = ej as usize;
                            if j <= i {
                                continue;
                            }
                            let delta = agents[j].position - pi;
                            let min_d = r_i + agents[j].radius.max(0.0);
                            let d_sq = delta.length_squared();
                            if min_d > 0.0 && d_sq.is_finite() && d_sq < min_d * min_d {
                                has_overlap = true;
                                break;
                            }
                        }
                    }

                    if !has_overlap {
                        continue;
                    }

                    scratch.sep_candidates.clear();
                    visited_len = 0;
                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            let b = hash_cell(ix.wrapping_add(dx), iy.wrapping_add(dy), mask);
                            if visited[..visited_len].contains(&b) {
                                continue;
                            }
                            visited[visited_len] = b;
                            visited_len += 1;
                            let r_start = starts[b] as usize;
                            let r_end = starts[b + 1] as usize;
                            for &idx in &sorted_indices[r_start..r_end] {
                                let j = idx as usize;
                                if j > i {
                                    scratch.sep_candidates.push(j);
                                }
                            }
                        }
                    }
                    for &ej in &scratch.extreme_agents {
                        let j = ej as usize;
                        if j > i {
                            scratch.sep_candidates.push(j);
                        }
                    }
                    scratch.sep_candidates.sort_unstable();

                    let mut fallback_from: Option<usize> = None;
                    for &j in &scratch.sep_candidates {
                        let push_mag = separate_pair(agents, i, j);
                        if push_mag > 0.0 {
                            scratch.sep_agent_disp[i] += push_mag;
                            scratch.sep_agent_disp[j] += push_mag;
                            max_disp = max_disp
                                .max(scratch.sep_agent_disp[i])
                                .max(scratch.sep_agent_disp[j]);
                            if max_pair_dist + scratch.sep_agent_disp[i] + max_disp > sep_cell_f32 {
                                fallback_from = Some(j + 1);
                                break;
                            }
                        }
                    }
                    if let Some(start_j) = fallback_from {
                        direct_hard_separation_for_agent_tracked(
                            agents,
                            i,
                            start_j,
                            &mut scratch.sep_agent_disp,
                            &mut max_disp,
                        );
                    }
                }
            }
        }
    }

    /// Computes velocities into `scratch_velocities`, updates agent velocities & positions,
    /// and resolves any residual discrete-step overlap deterministically (zero per-tick heap
    /// allocations via a thread-local [`CrowdGridScratch`]).
    pub fn step_positions(&self, agents: &mut [CrowdAgent], scratch_velocities: &mut [Vec2]) {
        let count = agents.len().min(scratch_velocities.len());
        if count <= DIRECT_SCAN_THRESHOLD {
            let mut local_scratch = CrowdGridScratch::new();
            self.step_positions_with_scratch(agents, scratch_velocities, &mut local_scratch);
            return;
        }
        CROWD_GRID_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.step_positions_with_scratch(agents, scratch_velocities, &mut scratch);
            } else {
                let mut local = CrowdGridScratch::new();
                self.step_positions_with_scratch(agents, scratch_velocities, &mut local);
            }
        });
    }
}

#[inline]
fn separate_pair(agents: &mut [CrowdAgent], i: usize, j: usize) -> f32 {
    if !is_valid_sep_agent(&agents[i]) || !is_valid_sep_agent(&agents[j]) {
        return 0.0;
    }
    let delta = agents[j].position - agents[i].position;
    let min_dist = agents[i].radius.max(0.0) + agents[j].radius.max(0.0);
    if min_dist <= 0.0 {
        return 0.0;
    }
    let dist_sq = delta.length_squared();
    if !dist_sq.is_finite() || dist_sq >= min_dist * min_dist {
        return 0.0;
    }
    let dist = dist_sq.sqrt();
    let normal = if dist > ORCA_EPSILON {
        delta / dist
    } else {
        Vec2::X
    };
    let push_mag = 0.5 * (min_dist - dist + 1e-4);
    let push = push_mag * normal;
    if push.is_finite() {
        agents[i].position -= push;
        agents[j].position += push;
        push_mag
    } else {
        0.0
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn mark_dirty_for_moved_agent(
    pos: Vec2,
    orig_cid: u32,
    sep_cell_dirty: &mut [u8],
    min_x: f64,
    min_y: f64,
    inv_cell: f64,
    width: usize,
    height: usize,
    max_pair_dist: f32,
    max_disp: f32,
    sep_cell_f32: f32,
) {
    let reach = max_pair_dist + max_disp;
    let mark_r = if reach <= sep_cell_f32 {
        1usize
    } else {
        ((reach / sep_cell_f32).ceil() as usize).max(1)
    };
    if mark_r > 4 {
        sep_cell_dirty.fill(1);
        return;
    }
    if orig_cid != u32::MAX {
        let ox = (orig_cid as usize) % width;
        let oy = (orig_cid as usize) / width;
        for ny in oy.saturating_sub(mark_r)..=(oy + mark_r).min(height - 1) {
            let row = ny * width;
            for nx in ox.saturating_sub(mark_r)..=(ox + mark_r).min(width - 1) {
                sep_cell_dirty[row + nx] = 1;
            }
        }
    }
    if pos.is_finite() {
        let cur_x = ((f64::from(pos.x) - min_x) * inv_cell)
            .floor()
            .clamp(0.0, (width - 1) as f64) as usize;
        let cur_y = ((f64::from(pos.y) - min_y) * inv_cell)
            .floor()
            .clamp(0.0, (height - 1) as f64) as usize;
        for ny in cur_y.saturating_sub(mark_r)..=(cur_y + mark_r).min(height - 1) {
            let row = ny * width;
            for nx in cur_x.saturating_sub(mark_r)..=(cur_x + mark_r).min(width - 1) {
                sep_cell_dirty[row + nx] = 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn direct_hard_separation_for_agent_dense(
    agents: &mut [CrowdAgent],
    i: usize,
    start_j: usize,
    sep_agent_disp: &mut [f32],
    max_disp: &mut f32,
    sep_cell_dirty: &mut [u8],
    agent_cell: &[u32],
    min_x: f64,
    min_y: f64,
    inv_cell: f64,
    width: usize,
    height: usize,
    max_pair_dist: f32,
    sep_cell_f32: f32,
) {
    for j in start_j..agents.len() {
        let push_mag = separate_pair(agents, i, j);
        if push_mag > 0.0 {
            sep_agent_disp[i] += push_mag;
            sep_agent_disp[j] += push_mag;
            *max_disp = (*max_disp).max(sep_agent_disp[i]).max(sep_agent_disp[j]);
            mark_dirty_for_moved_agent(
                agents[j].position,
                agent_cell[j],
                sep_cell_dirty,
                min_x,
                min_y,
                inv_cell,
                width,
                height,
                max_pair_dist,
                *max_disp,
                sep_cell_f32,
            );
        }
    }
}

fn direct_hard_separation_for_agent_tracked(
    agents: &mut [CrowdAgent],
    i: usize,
    start_j: usize,
    sep_agent_disp: &mut [f32],
    max_disp: &mut f32,
) {
    for j in start_j..agents.len() {
        let push_mag = separate_pair(agents, i, j);
        if push_mag > 0.0 {
            sep_agent_disp[i] += push_mag;
            sep_agent_disp[j] += push_mag;
            *max_disp = (*max_disp).max(sep_agent_disp[i]).max(sep_agent_disp[j]);
        }
    }
}

fn direct_hard_separation_for_agent(agents: &mut [CrowdAgent], i: usize, start_j: usize) {
    for j in start_j..agents.len() {
        let _ = separate_pair(agents, i, j);
    }
}

fn direct_hard_separation(agents: &mut [CrowdAgent]) {
    let count = agents.len();
    for i in 0..count {
        if !is_valid_sep_agent(&agents[i]) {
            continue;
        }
        direct_hard_separation_for_agent(agents, i, i + 1);
    }
}

fn direct_hard_separation_subset(agents: &mut [CrowdAgent], indices: &[u32]) {
    for (pos_a, &ia) in indices.iter().enumerate() {
        let i = ia as usize;
        for &ib in &indices[(pos_a + 1)..] {
            let j = ib as usize;
            let (lo, hi) = if i < j { (i, j) } else { (j, i) };
            let _ = separate_pair(agents, lo, hi);
        }
    }
}

fn linear_program_1(
    lines: &[OrcaLine],
    line_no: usize,
    radius: f32,
    opt_velocity: Vec2,
    direction_opt: bool,
    result: &mut Vec2,
) -> bool {
    let line = lines[line_no];
    // Re-center line anchor orthogonally to the origin in f64 so |point| <= radius when feasible,
    // eliminating catastrophic cancellation from far-off near-parallel intersections in lp3.
    let d_x = f64::from(line.direction.x);
    let d_y = f64::from(line.direction.y);
    let d_len = (d_x * d_x + d_y * d_y).sqrt();
    if d_len <= f64::EPSILON {
        return false;
    }
    let inv_d_len = 1.0 / d_len;
    let d_x = d_x * inv_d_len;
    let d_y = d_y * inv_d_len;
    let p_x = f64::from(line.point.x);
    let p_y = f64::from(line.point.y);
    let dp = p_x * d_x + p_y * d_y;
    let perp_x = p_x - dp * d_x;
    let perp_y = p_y - dp * d_y;
    let r = f64::from(radius);
    let discriminant = r * r - (perp_x * perp_x + perp_y * perp_y);
    if discriminant < 0.0 {
        return false;
    }

    let sqrt_discriminant = discriminant.sqrt();
    let mut t_left = -sqrt_discriminant;
    let mut t_right = sqrt_discriminant;

    for other in &lines[..line_no] {
        let od_x = f64::from(other.direction.x);
        let od_y = f64::from(other.direction.y);
        let op_x = f64::from(other.point.x);
        let op_y = f64::from(other.point.y);
        let denominator = d_x * od_y - d_y * od_x;
        let numerator = od_x * (perp_y - op_y) - od_y * (perp_x - op_x);

        if denominator.abs() <= f64::from(ORCA_EPSILON) {
            if numerator < 0.0 {
                return false;
            }
            continue;
        }

        let t = numerator / denominator;
        if denominator >= 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }

        if t_left > t_right {
            return false;
        }
    }

    let t = if direction_opt {
        if f64::from(opt_velocity.x) * d_x + f64::from(opt_velocity.y) * d_y > 0.0 {
            t_right
        } else {
            t_left
        }
    } else {
        ((f64::from(opt_velocity.x) - perp_x) * d_x + (f64::from(opt_velocity.y) - perp_y) * d_y)
            .clamp(t_left, t_right)
    };
    *result = Vec2::new((perp_x + t * d_x) as f32, (perp_y + t * d_y) as f32);

    true
}

fn linear_program_2(
    lines: &[OrcaLine],
    radius: f32,
    opt_velocity: Vec2,
    direction_opt: bool,
    result: &mut Vec2,
) -> usize {
    if direction_opt {
        *result = opt_velocity * radius;
    } else if opt_velocity.length_squared() > radius * radius {
        *result = opt_velocity.normalize_or_zero() * radius;
    } else {
        *result = opt_velocity;
    }

    for (i, line) in lines.iter().enumerate() {
        if det(line.direction, line.point - *result) > 0.0 {
            let temp_result = *result;
            if !linear_program_1(lines, i, radius, opt_velocity, direction_opt, result) {
                *result = temp_result;
                return i;
            }
        }
    }

    lines.len()
}

fn linear_program_3(
    lines: &[OrcaLine],
    begin_line: usize,
    radius: f32,
    result: &mut Vec2,
    proj_lines: &mut [OrcaLine; MAX_ORCA_NEIGHBORS],
) {
    let mut distance = 0.0f32;

    for i in begin_line..lines.len() {
        if det(lines[i].direction, lines[i].point - *result) > distance {
            let mut proj_count = 0usize;
            let di_x = f64::from(lines[i].direction.x);
            let di_y = f64::from(lines[i].direction.y);
            let pi_x = f64::from(lines[i].point.x);
            let pi_y = f64::from(lines[i].point.y);
            for other in &lines[..i] {
                let dj_x = f64::from(other.direction.x);
                let dj_y = f64::from(other.direction.y);
                let pj_x = f64::from(other.point.x);
                let pj_y = f64::from(other.point.y);
                let determinant = di_x * dj_y - di_y * dj_x;
                let (pt_x, pt_y) = if determinant.abs() <= f64::from(ORCA_EPSILON) {
                    if di_x * dj_x + di_y * dj_y > 0.0 {
                        continue;
                    }
                    (0.5 * (pi_x + pj_x), 0.5 * (pi_y + pj_y))
                } else {
                    let s = (dj_x * (pi_y - pj_y) - dj_y * (pi_x - pj_x)) / determinant;
                    (pi_x + s * di_x, pi_y + s * di_y)
                };
                let raw_x = dj_x - di_x;
                let raw_y = dj_y - di_y;
                let raw_len = (raw_x * raw_x + raw_y * raw_y).sqrt();
                if raw_len <= f64::EPSILON {
                    continue;
                }
                let inv_raw_len = 1.0 / raw_len;
                let dir_x = raw_x * inv_raw_len;
                let dir_y = raw_y * inv_raw_len;
                // Store the point on the projected line closest to the origin so f32 conversion
                // preserves full precision even when lines[i] and lines[j] are nearly parallel.
                let dp = pt_x * dir_x + pt_y * dir_y;
                let perp_x = pt_x - dp * dir_x;
                let perp_y = pt_y - dp * dir_y;
                if proj_count < MAX_ORCA_NEIGHBORS {
                    proj_lines[proj_count] = OrcaLine {
                        point: Vec2::new(perp_x as f32, perp_y as f32),
                        direction: Vec2::new(dir_x as f32, dir_y as f32),
                    };
                    proj_count += 1;
                }
            }

            let temp_result = *result;
            let opt_dir = Vec2::new(-lines[i].direction.y, lines[i].direction.x);
            if linear_program_2(&proj_lines[..proj_count], radius, opt_dir, true, result)
                < proj_count
            {
                *result = temp_result;
            }
            distance = det(lines[i].direction, lines[i].point - *result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact unmodified B0 O(N^2) reference oracle for parity verification on finite inputs.
    fn b0_step_velocities(crowd: &CrowdAvoidance, agents: &[CrowdAgent], out: &mut [Vec2]) {
        let count = agents.len().min(out.len());
        let inv_time_horizon = 1.0 / crowd.config.time_horizon.max(1e-4);
        let inv_time_step = 1.0 / crowd.config.dt.max(1e-4);
        let neighbor_dist_sq = crowd.config.neighbor_dist * crowd.config.neighbor_dist;
        let safety_margin = crowd.config.safety_margin.max(0.0);

        let mut top = TopNeighbors::new();
        let mut lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
        let mut proj_lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];

        for (agent_idx, out_vel) in out.iter_mut().enumerate().take(count) {
            let agent = agents[agent_idx];
            let mut nearest_indices = [0u32; MAX_ORCA_NEIGHBORS];
            let mut nearest_dists = [f32::INFINITY; MAX_ORCA_NEIGHBORS];
            let mut neighbor_count = 0usize;

            for (j, other) in agents.iter().enumerate().take(count) {
                if j == agent_idx {
                    continue;
                }
                let d_sq = (other.position - agent.position).length_squared();
                if d_sq > neighbor_dist_sq {
                    continue;
                }
                if neighbor_count < MAX_ORCA_NEIGHBORS {
                    nearest_indices[neighbor_count] = j as u32;
                    nearest_dists[neighbor_count] = d_sq;
                    neighbor_count += 1;
                } else {
                    let mut worst_slot = 0usize;
                    let mut worst_dist = nearest_dists[0];
                    for (slot, &dist) in nearest_dists.iter().enumerate().skip(1) {
                        if dist > worst_dist {
                            worst_dist = dist;
                            worst_slot = slot;
                        }
                    }
                    if d_sq < worst_dist {
                        nearest_indices[worst_slot] = j as u32;
                        nearest_dists[worst_slot] = d_sq;
                    }
                }
            }

            top.indices = nearest_indices;
            top.dists = nearest_dists;
            top.count = neighbor_count;
            *out_vel = CrowdAvoidance::solve_orca_from_agents(
                &agent,
                &agents[..count],
                &mut top,
                &mut lines,
                &mut proj_lines,
                inv_time_horizon,
                inv_time_step,
                safety_margin,
            );
        }
    }

    fn b0_step_positions(
        crowd: &CrowdAvoidance,
        agents: &mut [CrowdAgent],
        scratch_velocities: &mut [Vec2],
    ) {
        let count = agents.len().min(scratch_velocities.len());
        b0_step_velocities(crowd, &agents[..count], &mut scratch_velocities[..count]);
        let dt = crowd.config.dt.max(0.0);
        for i in 0..count {
            agents[i].velocity = scratch_velocities[i];
            agents[i].position += agents[i].velocity * dt;
        }
        for i in 0..count {
            for j in (i + 1)..count {
                let delta = agents[j].position - agents[i].position;
                let min_dist = agents[i].radius + agents[j].radius;
                let dist_sq = delta.length_squared();
                if dist_sq < min_dist * min_dist {
                    let dist = dist_sq.sqrt();
                    let normal = if dist > ORCA_EPSILON {
                        delta / dist
                    } else {
                        Vec2::X
                    };
                    let push = 0.5 * (min_dist - dist + 1e-4) * normal;
                    agents[i].position -= push;
                    agents[j].position += push;
                }
            }
        }
    }

    /// Bet C1 (killed): CSR Index Grid with indirect `agents[j]` gathers and 9-cell loop.
    fn bet_c1_step_velocities(
        crowd: &CrowdAvoidance,
        agents: &[CrowdAgent],
        out: &mut [Vec2],
        scratch: &mut CrowdGridScratch,
    ) {
        let count = agents.len().min(out.len());
        let agents = &agents[..count];
        let out = &mut out[..count];
        let inv_time_horizon = 1.0 / sanitize_positive_config(crowd.config.time_horizon, 1e-4, 2.0);
        let inv_time_step = 1.0 / sanitize_positive_config(crowd.config.dt, 1e-4, 1.0 / 60.0);
        let safety_margin = sanitize_non_neg_config(crowd.config.safety_margin);
        let neighbor_dist = sanitize_non_neg_config(crowd.config.neighbor_dist);
        let neighbor_dist_sq = neighbor_dist * neighbor_dist;
        let cell_size = f64::from(neighbor_dist).max(1e-3) * 1.0001;

        let layout = build_csr_grid(agents, cell_size, false, false, scratch);
        if let GridLayout::Dense { width, height, .. } = layout {
            let starts = &scratch.cell_starts;
            let sorted = &scratch.sorted_indices;
            let mut top = TopNeighbors::new();
            let mut lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
            let mut proj_lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
            for i in 0..count {
                let i_u32 = i as u32;
                let cid = scratch.agent_cell[i] as usize;
                let cx = cid % width;
                let cy = cid / width;
                let y_lo = cy.saturating_sub(1);
                let y_hi = (cy + 1).min(height - 1);
                let x_lo = cx.saturating_sub(1);
                let x_hi = (cx + 1).min(width - 1);
                let pos_i = agents[i].position;
                top.reset();
                for ny in y_lo..=y_hi {
                    let row = ny * width;
                    for nx in x_lo..=x_hi {
                        let c = row + nx;
                        for &jj in &sorted[starts[c] as usize..starts[c + 1] as usize] {
                            if jj == i_u32 {
                                continue;
                            }
                            let d_sq = (agents[jj as usize].position - pos_i).length_squared();
                            if !d_sq.is_finite() || d_sq > neighbor_dist_sq {
                                continue;
                            }
                            top.consider(jj, u32::MAX, d_sq);
                        }
                    }
                }
                out[i] = CrowdAvoidance::solve_orca_from_agents(
                    &agents[i],
                    agents,
                    &mut top,
                    &mut lines,
                    &mut proj_lines,
                    inv_time_horizon,
                    inv_time_step,
                    safety_margin,
                );
            }
        }
    }

    /// Bet C2-pos-only (raced): 3-row coalesced `pos_x/pos_y` SoA without full velocity/radius SoA.
    fn bet_c2_pos_only_step_velocities(
        crowd: &CrowdAvoidance,
        agents: &[CrowdAgent],
        out: &mut [Vec2],
        scratch: &mut CrowdGridScratch,
    ) {
        let count = agents.len().min(out.len());
        let agents = &agents[..count];
        let out = &mut out[..count];
        let inv_time_horizon = 1.0 / sanitize_positive_config(crowd.config.time_horizon, 1e-4, 2.0);
        let inv_time_step = 1.0 / sanitize_positive_config(crowd.config.dt, 1e-4, 1.0 / 60.0);
        let safety_margin = sanitize_non_neg_config(crowd.config.safety_margin);
        let neighbor_dist = sanitize_non_neg_config(crowd.config.neighbor_dist);
        let neighbor_dist_sq = neighbor_dist * neighbor_dist;
        let cell_size = f64::from(neighbor_dist).max(1e-3) * 1.0001;

        let layout = build_csr_grid(agents, cell_size, false, false, scratch);
        if let GridLayout::Dense { width, height, .. } = layout {
            let starts = &scratch.cell_starts;
            let pos_x = &scratch.pos_x;
            let pos_y = &scratch.pos_y;
            let sorted = &scratch.sorted_indices;
            let mut top = TopNeighbors::new();
            let mut lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
            let mut proj_lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
            for cy in 0..height {
                let y_lo = cy.saturating_sub(1);
                let y_hi = (cy + 1).min(height - 1);
                let row_off = cy * width;
                for cx in 0..width {
                    let cid = row_off + cx;
                    let c_lo = starts[cid] as usize;
                    let c_hi = starts[cid + 1] as usize;
                    if c_lo == c_hi {
                        continue;
                    }
                    let x_lo = cx.saturating_sub(1);
                    let x_hi = (cx + 1).min(width - 1);
                    let mut ranges = [(0usize, 0usize); 3];
                    let mut rcnt = 0usize;
                    for ny in y_lo..=y_hi {
                        let base = ny * width;
                        let r0 = starts[base + x_lo] as usize;
                        let r1 = starts[base + x_hi + 1] as usize;
                        if r0 < r1 {
                            ranges[rcnt] = (r0, r1);
                            rcnt += 1;
                        }
                    }
                    for k in c_lo..c_hi {
                        let i = sorted[k] as usize;
                        let ax = pos_x[k];
                        let ay = pos_y[k];
                        top.reset();
                        let mut csq = neighbor_dist_sq;
                        for &(r0, r1) in &ranges[..rcnt] {
                            let sx = &pos_x[r0..r1];
                            let sy = &pos_y[r0..r1];
                            let sidx = &sorted[r0..r1];
                            for m in 0..sx.len() {
                                let dx = sx[m] - ax;
                                let dy = sy[m] - ay;
                                let d_sq = dx * dx + dy * dy;
                                if d_sq <= csq && (r0 + m) != k {
                                    top.consider(sidx[m], u32::MAX, d_sq);
                                    if top.count == MAX_ORCA_NEIGHBORS {
                                        csq = top.worst_dist;
                                    }
                                }
                            }
                        }
                        out[i] = CrowdAvoidance::solve_orca_from_agents(
                            &agents[i],
                            agents,
                            &mut top,
                            &mut lines,
                            &mut proj_lines,
                            inv_time_horizon,
                            inv_time_step,
                            safety_margin,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn orca_near_parallel_lp3_stays_within_max_speed() {
        let radius = 7.135_445_f32;
        let dir = Vec2::new(-0.492_069_36, 0.870_556);
        let far_point = Vec2::new(-1052.7345, 1850.9791);
        let lines = [OrcaLine {
            point: far_point,
            direction: dir,
        }];
        let mut res = Vec2::ZERO;
        let ok = linear_program_1(&lines, 0, radius, Vec2::new(-dir.y, dir.x), true, &mut res);
        assert!(ok, "line intersects disk and must be feasible");
        assert!(
            res.length() <= radius + 1e-4,
            "far-anchor lp1 exceeded radius: {} > {}",
            res.length(),
            radius
        );

        let crowd = CrowdAvoidance::new(CrowdConfig {
            neighbor_dist: 8.0,
            time_horizon: 1.5,
            dt: 1.0 / 30.0,
            safety_margin: 0.05,
        });
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = |lo: f32, hi: f32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            lo + ((state as u32) as f32 / (u32::MAX as f32)) * (hi - lo)
        };
        for _ in 0..4_000 {
            let max_speed = next_f32(0.5, 10.0);
            let mut agents: Vec<CrowdAgent> = (0..6)
                .map(|i| CrowdAgent {
                    id: EntityId(i as u64 + 1),
                    position: Vec2::new(next_f32(-8.0, 8.0), next_f32(-8.0, 8.0)),
                    velocity: Vec2::ZERO,
                    preferred_velocity: Vec2::new(next_f32(-8.0, 8.0), next_f32(-8.0, 8.0)),
                    radius: 0.5,
                    max_speed,
                })
                .collect();
            let mut scratch = vec![Vec2::ZERO; agents.len()];
            for _ in 0..4 {
                crowd.step_positions(&mut agents, &mut scratch);
                for a in &agents {
                    assert!(a.velocity.is_finite() && a.position.is_finite());
                    assert!(
                        a.velocity.length() <= a.max_speed + 1e-4,
                        "velocity {} exceeded max_speed {}",
                        a.velocity.length(),
                        a.max_speed
                    );
                }
            }
        }
    }

    fn make_crowd_scenario(n: usize, dense_plaza: bool) -> (CrowdAvoidance, Vec<CrowdAgent>) {
        let density = if dense_plaza { 0.35_f32 } else { 0.015_f32 };
        let side = (n as f32 / density).sqrt();
        let neighbor_dist = if dense_plaza { 6.0_f32 } else { 8.0_f32 };
        let crowd = CrowdAvoidance::new(CrowdConfig {
            neighbor_dist,
            time_horizon: 2.0,
            dt: 1.0 / 60.0,
            safety_margin: 0.02,
        });

        let mut state: u64 = if dense_plaza {
            0x243f_6a88_85a3_08d3
        } else {
            0x1319_8a2e_0370_7344
        };
        let mut next_f32 = |lo: f32, hi: f32| -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            lo + ((state as u32) as f32 / (u32::MAX as f32)) * (hi - lo)
        };

        let mut agents = Vec::with_capacity(n);
        for i in 0..n {
            let pos = Vec2::new(next_f32(0.0, side), next_f32(0.0, side));
            let angle = next_f32(0.0, std::f32::consts::TAU);
            let speed = next_f32(1.2, 3.0);
            let dir = Vec2::new(angle.cos(), angle.sin());
            agents.push(CrowdAgent {
                id: EntityId(i as u64 + 1),
                position: pos,
                velocity: dir * (speed * 0.5),
                preferred_velocity: dir * speed,
                radius: 0.45,
                max_speed: 3.0,
            });
        }
        (crowd, agents)
    }

    #[test]
    fn grid_exact_parity_vs_b0_at_n64_and_n256_multi_tick() {
        for &n in &[64_usize, 256] {
            for &dense in &[true, false] {
                let (crowd, init) = make_crowd_scenario(n, dense);
                let mut a_b0 = init.clone();
                let mut a_grid = init;
                let mut vel_b0 = vec![Vec2::ZERO; n];
                let mut vel_grid = vec![Vec2::ZERO; n];

                for tick in 0..8 {
                    b0_step_velocities(&crowd, &a_b0, &mut vel_b0);
                    crowd.step_velocities(&a_grid, &mut vel_grid);
                    assert_eq!(
                        vel_grid, vel_b0,
                        "step_velocities mismatch at N={n} dense={dense} tick={tick}"
                    );

                    b0_step_positions(&crowd, &mut a_b0, &mut vel_b0);
                    crowd.step_positions(&mut a_grid, &mut vel_grid);
                    assert_eq!(
                        a_grid, a_b0,
                        "step_positions mismatch at N={n} dense={dense} tick={tick}"
                    );
                }
            }
        }
    }

    #[test]
    fn nan_and_inf_agent_zero_contagion_to_healthy_neighbors() {
        let (crowd, init) = make_crowd_scenario(64, true);

        let mut vel_agents = init.clone();
        vel_agents[0].position = Vec2::new(f32::NAN, 1.0);
        vel_agents[7].position = Vec2::new(f32::INFINITY, f32::NEG_INFINITY);
        vel_agents[19].velocity = Vec2::new(f32::NAN, 0.0);
        vel_agents[33].radius = f32::INFINITY;
        vel_agents[51].preferred_velocity = Vec2::new(f32::NAN, f32::INFINITY);

        let mut vel_ref_agents = init.clone();
        vel_ref_agents[51].preferred_velocity = Vec2::ZERO;
        let vel_ref: Vec<CrowdAgent> = vel_ref_agents
            .iter()
            .enumerate()
            .filter(|(idx, _)| !matches!(idx, 0 | 7 | 19 | 33))
            .map(|(_, &a)| a)
            .collect();

        let mut out_all = vec![Vec2::ZERO; vel_agents.len()];
        let mut out_ref = vec![Vec2::ZERO; vel_ref.len()];
        crowd.step_velocities(&vel_agents, &mut out_all);
        crowd.step_velocities(&vel_ref, &mut out_ref);

        let mut ref_i = 0usize;
        for (idx, &v) in out_all.iter().enumerate() {
            assert!(
                v.is_finite(),
                "step_velocities emitted non-finite velocity for agent {idx}: {v:?}"
            );
            if matches!(idx, 0 | 7 | 19 | 33) {
                assert_eq!(v, Vec2::ZERO);
            } else {
                assert_eq!(
                    v, out_ref[ref_i],
                    "healthy agent {idx} velocity altered by NaN/Inf peer"
                );
                ref_i += 1;
            }
        }

        let mut pos_agents = init.clone();
        pos_agents[0].position = Vec2::new(f32::NAN, 1.0);
        pos_agents[7].position = Vec2::new(f32::INFINITY, f32::NEG_INFINITY);
        pos_agents[33].radius = f32::INFINITY;
        pos_agents[51].preferred_velocity = Vec2::new(f32::NAN, f32::INFINITY);

        let mut pos_ref_init = init;
        pos_ref_init[51].preferred_velocity = Vec2::ZERO;
        let mut expected_healthy: Vec<CrowdAgent> = pos_ref_init
            .iter()
            .enumerate()
            .filter(|(idx, _)| !matches!(idx, 0 | 7 | 33))
            .map(|(_, &a)| a)
            .collect();

        let mut scratch_all = vec![Vec2::ZERO; pos_agents.len()];
        let mut scratch_exp = vec![Vec2::ZERO; expected_healthy.len()];

        for _tick in 0..4 {
            crowd.step_positions(&mut pos_agents, &mut scratch_all);
            crowd.step_positions(&mut expected_healthy, &mut scratch_exp);

            let mut exp_i = 0usize;
            for (idx, a) in pos_agents.iter().enumerate() {
                if matches!(idx, 0 | 7 | 33) {
                    assert!(
                        a.velocity.is_finite(),
                        "poisoned agent {idx} emitted non-finite velocity: {:?}",
                        a.velocity
                    );
                    continue;
                }
                assert!(
                    a.position.is_finite() && a.velocity.is_finite(),
                    "healthy agent {idx} was poisoned: pos={:?} vel={:?}",
                    a.position,
                    a.velocity
                );
                assert_eq!(
                    a.position, expected_healthy[exp_i].position,
                    "healthy agent {idx} trajectory altered by NaN/Inf peer"
                );
                assert_eq!(
                    a.velocity, expected_healthy[exp_i].velocity,
                    "healthy agent {idx} velocity altered by NaN/Inf peer"
                );
                exp_i += 1;
            }
        }
    }

    #[test]
    fn extreme_coordinates_and_degenerate_configs_no_overflow() {
        let mut agents = vec![
            CrowdAgent {
                id: EntityId(1),
                position: Vec2::new(1e15, -1e15),
                velocity: Vec2::new(1.0, 0.0),
                preferred_velocity: Vec2::new(1.0, 0.0),
                radius: 0.5,
                max_speed: 3.0,
            },
            CrowdAgent {
                id: EntityId(2),
                position: Vec2::new(-1e15, 1e15),
                velocity: Vec2::new(-1.0, 0.0),
                preferred_velocity: Vec2::new(-1.0, 0.0),
                radius: 0.5,
                max_speed: 3.0,
            },
            CrowdAgent {
                id: EntityId(3),
                position: Vec2::new(1e30, -1e30),
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::new(0.0, 1.0),
                radius: -2.0,
                max_speed: 3.0,
            },
            CrowdAgent {
                id: EntityId(4),
                position: Vec2::new(-1e30, 1e30),
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::new(0.0, -1.0),
                radius: 0.5,
                max_speed: 3.0,
            },
        ];
        for k in 0..32 {
            agents.push(CrowdAgent {
                id: EntityId(10 + k as u64),
                position: Vec2::new((k % 8) as f32 * 2.0, (k / 8) as f32 * 2.0),
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::new(1.5, 0.5),
                radius: if k % 5 == 0 { -0.5 } else { 0.45 },
                max_speed: 3.0,
            });
        }

        for neighbor_dist in [0.0_f32, -4.0, 8.0] {
            let crowd = CrowdAvoidance::new(CrowdConfig {
                neighbor_dist,
                time_horizon: 2.0,
                dt: 1.0 / 60.0,
                safety_margin: 0.02,
            });
            let mut copy = agents.clone();
            let mut scratch = vec![Vec2::ZERO; copy.len()];
            crowd.step_positions(&mut copy, &mut scratch);
            for a in &copy {
                assert!(
                    a.position.is_finite() && a.velocity.is_finite(),
                    "non-finite output for neighbor_dist={neighbor_dist}: {a:?}"
                );
            }
        }
    }

    #[test]
    fn empty_and_single_agent_crowd() {
        let crowd = CrowdAvoidance::default();
        let mut empty: Vec<CrowdAgent> = Vec::new();
        let mut empty_vel: Vec<Vec2> = Vec::new();
        crowd.step_velocities(&empty, &mut empty_vel);
        crowd.step_positions(&mut empty, &mut empty_vel);

        let mut single = [CrowdAgent {
            id: EntityId(1),
            position: Vec2::new(1.0, 2.0),
            velocity: Vec2::ZERO,
            preferred_velocity: Vec2::new(2.0, 0.0),
            radius: 0.5,
            max_speed: 3.0,
        }];
        let mut single_vel = [Vec2::ZERO; 1];
        crowd.step_positions(&mut single, &mut single_vel);
        assert_eq!(single[0].velocity, Vec2::new(2.0, 0.0));
        assert!((single[0].position.x - (1.0 + 2.0 / 60.0)).abs() < 1e-6);
    }

    #[test]
    fn pileup_chain_separation_and_zero_alloc_scratch_reuse() {
        let crowd = CrowdAvoidance::new(CrowdConfig {
            neighbor_dist: 6.0,
            time_horizon: 2.0,
            dt: 1.0 / 60.0,
            safety_margin: 0.02,
        });
        let mut init = Vec::with_capacity(64);
        // 32 agents stacked on near-coincident positions + 32 nearby agents.
        for i in 0..64 {
            let pos = if i < 32 {
                Vec2::new((i % 4) as f32 * 0.05, (i / 4) as f32 * 0.05)
            } else {
                let k = i - 32;
                Vec2::new((k % 8) as f32 * 1.2 - 3.0, (k / 8) as f32 * 1.2 - 2.0)
            };
            init.push(CrowdAgent {
                id: EntityId(i as u64 + 1),
                position: pos,
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::new(1.0, -0.5),
                radius: 0.45,
                max_speed: 3.0,
            });
        }

        let mut a_b0 = init.clone();
        let mut a_grid = init;
        let mut v_b0 = vec![Vec2::ZERO; 64];
        let mut v_grid = vec![Vec2::ZERO; 64];
        let mut scratch = CrowdGridScratch::with_capacity(64, 256);

        for tick in 0..6 {
            b0_step_positions(&crowd, &mut a_b0, &mut v_b0);
            crowd.step_positions_with_scratch(&mut a_grid, &mut v_grid, &mut scratch);
            assert_eq!(a_grid, a_b0, "pileup parity mismatch on tick {tick}");
        }

        // Verify zero buffer reallocation after steady-state warmup.
        let (steady_crowd, steady_init) = make_crowd_scenario(128, false);
        let mut steady_scratch = CrowdGridScratch::new();
        let mut steady_vel = vec![Vec2::ZERO; 128];
        steady_crowd.step_velocities_with_scratch(&steady_init, &mut steady_vel, &mut steady_scratch);
        let caps_before = (
            steady_scratch.cell_starts.capacity(),
            steady_scratch.cell_cursor.capacity(),
            steady_scratch.sorted_indices.capacity(),
            steady_scratch.pos_x.capacity(),
            steady_scratch.pos_y.capacity(),
            steady_scratch.vel_x.capacity(),
            steady_scratch.vel_y.capacity(),
        );
        for _ in 0..10 {
            steady_crowd.step_velocities_with_scratch(
                &steady_init,
                &mut steady_vel,
                &mut steady_scratch,
            );
        }
        let caps_after = (
            steady_scratch.cell_starts.capacity(),
            steady_scratch.cell_cursor.capacity(),
            steady_scratch.sorted_indices.capacity(),
            steady_scratch.pos_x.capacity(),
            steady_scratch.pos_y.capacity(),
            steady_scratch.vel_x.capacity(),
            steady_scratch.vel_y.capacity(),
        );
        assert_eq!(
            caps_before, caps_after,
            "CrowdGridScratch reallocated during steady-state ticks"
        );
    }

    #[test]
    fn chain_push_cross_cell_dirty_marking_and_fallback_exact_parity_vs_b0() {
        // 1. Dense cross-cell chain push into an initially clean cell (`a < j`):
        //    `sep_cell_size = max(4 * 1.0, 0.5 * 4.0) * 1.0001 = 4.0004`, anchor min_x = 0.0.
        //    Agents 0..=5 and j=29 ALL start in cx = 0 (`x <= 3.968`). After i = 0..=5 run,
        //    agent a=18 at x = 8.01 (cx = 2, two cells away from cx = 0) is still untouched,
        //    while j=29 has been chain-pushed to x ~= 6.28 (cx = 1), overlapping a=18!
        //    Without current-cell dirty marking, cx = 2 stays clean and (18, 29) is missed.
        let crowd = CrowdAvoidance::new(CrowdConfig {
            neighbor_dist: 4.0,
            time_horizon: 2.0,
            dt: 0.0, // dt = 0 isolates pure hard-separation pass against exact B0!
            safety_margin: 0.0,
        });
        let mut init = Vec::with_capacity(32);
        for i in 0..32 {
            let (pos, rad) = match i {
                0 => (Vec2::new(2.619, 0.0), 1.0), // all 0..=5 in cx = 0
                1 => (Vec2::new(3.478, 0.0), 1.0),
                2 => (Vec2::new(2.039, 0.0), 1.0),
                3 => (Vec2::new(3.889, 0.0), 1.0),
                4 => (Vec2::new(2.230, 0.0), 1.0),
                5 => (Vec2::new(2.582, 0.0), 1.0),
                6..=17 => (Vec2::new(0.0, 20.0 + (i as f32) * 3.0), 0.5),
                18 => (Vec2::new(8.01, 0.0), 1.0), // clean cell cx = 2, index a = 18 < j = 29
                19..=28 => (Vec2::new(15.0 + ((i - 19) as f32) * 3.0, 20.0), 0.5),
                29 => (Vec2::new(3.968, 0.0), 1.0), // starts in cx = 0, chain-pushed to ~6.28 in cx = 1
                _ => (Vec2::new(30.0, (i as f32) * 3.0), 0.5),
            };
            init.push(CrowdAgent {
                id: EntityId(i as u64 + 1),
                position: pos,
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::ZERO,
                radius: rad,
                max_speed: 3.0,
            });
        }

        let mut a_b0 = init.clone();
        let mut a_grid = init;
        let mut v_b0 = vec![Vec2::ZERO; a_b0.len()];
        let mut v_grid = vec![Vec2::ZERO; a_grid.len()];
        b0_step_positions(&crowd, &mut a_b0, &mut v_b0);
        crowd.step_positions(&mut a_grid, &mut v_grid);
        // Confirm agent 29 actually crossed out of cx = 0 and collided with clean agent 18 (cx = 2).
        assert!(
            a_b0[18].position.x > 8.10,
            "test setup must trigger cross-cell push on clean agent 18: {:?}",
            a_b0[18].position
        );
        assert_eq!(
            a_grid, a_b0,
            "Dense cross-cell chain push into initially clean cell diverged from B0"
        );

        // 2. Dense fallback_from + stencil_r > 4 parity: 26 coincident heavy agents + clean
        //    downstream bystanders spanning multiple cells.
        let crowd_dense_fb = CrowdAvoidance::new(CrowdConfig {
            neighbor_dist: 2.0,
            time_horizon: 2.0,
            dt: 1.0 / 60.0,
            safety_margin: 0.02,
        });
        let mut fb_init = Vec::with_capacity(40);
        for i in 0..40 {
            let pos = if i < 26 {
                Vec2::new((i % 2) as f32 * 0.01, (i / 2) as f32 * 0.01)
            } else {
                Vec2::new(4.5 + ((i - 26) as f32) * 0.9, 0.0)
            };
            fb_init.push(CrowdAgent {
                id: EntityId(i as u64 + 1),
                position: pos,
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::new(1.5, 0.0),
                radius: 0.6,
                max_speed: 3.0,
            });
        }
        let mut fb_b0 = fb_init.clone();
        let mut fb_grid = fb_init;
        let mut fb_vb0 = vec![Vec2::ZERO; fb_b0.len()];
        let mut fb_vgrid = vec![Vec2::ZERO; fb_grid.len()];
        for tick in 0..4 {
            b0_step_positions(&crowd_dense_fb, &mut fb_b0, &mut fb_vb0);
            crowd_dense_fb.step_positions(&mut fb_grid, &mut fb_vgrid);
            assert_eq!(
                fb_grid, fb_b0,
                "Dense fallback_from / stencil_r > 4 diverged from B0 on tick {tick}"
            );
        }

        // 3. Hashed grid fallback_from + tracked displacement parity: pileup at origin plus
        //    a far-away outlier at (1e12, 1e12) forcing GridLayout::Hashed.
        let mut hash_init = Vec::with_capacity(34);
        for i in 0..33 {
            let pos = if i < 20 {
                Vec2::new((i % 3) as f32 * 0.02, (i / 3) as f32 * 0.02)
            } else {
                Vec2::new(2.5 + ((i - 20) as f32) * 0.85, 0.0)
            };
            hash_init.push(CrowdAgent {
                id: EntityId(i as u64 + 1),
                position: pos,
                velocity: Vec2::ZERO,
                preferred_velocity: Vec2::new(1.0, 0.2),
                radius: 0.6,
                max_speed: 3.0,
            });
        }
        hash_init.push(CrowdAgent {
            id: EntityId(999),
            position: Vec2::new(1e12, 1e12),
            velocity: Vec2::ZERO,
            preferred_velocity: Vec2::ZERO,
            radius: 0.6,
            max_speed: 3.0,
        });
        let mut hb0 = hash_init.clone();
        let mut hgrid = hash_init;
        let mut hvb0 = vec![Vec2::ZERO; hb0.len()];
        let mut hvgrid = vec![Vec2::ZERO; hgrid.len()];
        for tick in 0..4 {
            b0_step_positions(&crowd_dense_fb, &mut hb0, &mut hvb0);
            crowd_dense_fb.step_positions(&mut hgrid, &mut hvgrid);
            assert_eq!(
                hgrid, hb0,
                "Hashed fallback_from / tracked displacement diverged from B0 on tick {tick}"
            );
        }
    }

    #[test]
    fn partial_out_velocities_retains_all_agents_as_neighbors() {
        let config = CrowdConfig {
            neighbor_dist: 4.0,
            time_horizon: 2.0,
            dt: 1.0 / 60.0,
            safety_margin: 0.0,
        };
        let crowd = CrowdAvoidance::new(config);
        let make_agent = |id: u64, pos: Vec2, pref: Vec2| CrowdAgent {
            id: EntityId(id),
            position: pos,
            velocity: pref,
            preferred_velocity: pref,
            radius: 0.6,
            max_speed: 3.0,
        };

        // Place 26 agents with index 25 directly overlapping agent 0.
        // All other agents are spaced well outside neighbor_dist.
        let mut agents: Vec<CrowdAgent> = (0..26)
            .map(|i| make_agent(i as u64, Vec2::new(i as f32 * 20.0, 0.0), Vec2::X))
            .collect();
        agents[25] = make_agent(25, Vec2::new(0.4, 0.0), -Vec2::X);

        let expected_0 = crowd.compute_agent_velocity(0, &agents);
        let expected_only_prefix = crowd.compute_agent_velocity(0, &agents[..25]);
        assert_ne!(expected_0, expected_only_prefix);

        let mut out_24 = vec![Vec2::ZERO; 24];
        crowd.step_velocities(&agents, &mut out_24);
        assert_eq!(out_24[0], expected_0);

        let mut out_25 = vec![Vec2::ZERO; 25];
        crowd.step_velocities(&agents, &mut out_25);
        for (i, &vel) in out_25.iter().enumerate() {
            assert_eq!(
                vel,
                crowd.compute_agent_velocity(i, &agents),
                "step_velocities(25 slots) diverged for agent {i}"
            );
        }

        // Also cover direct scratch call, Hashed layout, and extreme_agents at index >= count.
        let mut scratch = CrowdGridScratch::new();
        let mut out_25_scratch = vec![Vec2::ZERO; 25];
        crowd.step_velocities_with_scratch(&agents, &mut out_25_scratch, &mut scratch);
        assert_eq!(out_25_scratch, out_25);

        let mut hash_agents: Vec<CrowdAgent> = (0..26)
            .map(|i| make_agent(i as u64, Vec2::new(i as f32 * 10_000.0, 0.0), Vec2::X))
            .collect();
        hash_agents[25] = make_agent(25, Vec2::new(0.4, 0.0), -Vec2::X);
        let mut out_hash = vec![Vec2::ZERO; 25];
        crowd.step_velocities_with_scratch(&hash_agents, &mut out_hash, &mut scratch);
        assert_eq!(out_hash[0], crowd.compute_agent_velocity(0, &hash_agents));

        // Cover Dense half-cell plaza path with an overlapping agent at index >= count.
        let mut dense_agents: Vec<CrowdAgent> = (0..26)
            .map(|i| {
                make_agent(
                    i as u64,
                    Vec2::new((i % 5) as f32 * 0.2, (i / 5) as f32 * 0.2),
                    Vec2::X,
                )
            })
            .collect();
        dense_agents[25] = make_agent(25, Vec2::new(0.05, 0.0), -Vec2::X);
        let mut out_dense = vec![Vec2::ZERO; 25];
        crowd.step_velocities_with_scratch(&dense_agents, &mut out_dense, &mut scratch);
        for (i, &vel) in out_dense.iter().enumerate() {
            assert_eq!(
                vel,
                crowd.compute_agent_velocity(i, &dense_agents),
                "dense half-cell partial output diverged for agent {i}"
            );
        }

        // Ensure extreme agent beyond output slice does not panic and still affects agent 0.
        let mut extreme_agents = agents.clone();
        extreme_agents.push(make_agent(26, Vec2::new(1e30, 0.0), Vec2::X));
        let mut out_extreme = vec![Vec2::ZERO; 25];
        crowd.step_velocities_with_scratch(&extreme_agents, &mut out_extreme, &mut scratch);
        assert_eq!(
            out_extreme[0],
            crowd.compute_agent_velocity(0, &extreme_agents)
        );
    }

    #[test]
    #[ignore]
    fn bench_crowd_race_all_bets() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut scratch_c1 = CrowdGridScratch::new();
        let mut scratch_c2 = CrowdGridScratch::new();
        let mut scratch_c3 = CrowdGridScratch::new();

        for &dense in &[true, false] {
            let label = if dense { "dense_plaza" } else { "spread_town" };
            for &n in &[250_usize, 1_000, 4_000] {
                let (crowd, init_agents) = make_crowd_scenario(n, dense);
                let iters = match n {
                    250 => 60,
                    1_000 => 20,
                    _ => 7,
                };

                // Exact parity check against B0 on every single race scenario!
                let mut v_b0 = vec![Vec2::ZERO; n];
                let mut v_c1 = vec![Vec2::ZERO; n];
                let mut v_c2 = vec![Vec2::ZERO; n];
                let mut v_c3 = vec![Vec2::ZERO; n];
                b0_step_velocities(&crowd, &init_agents, &mut v_b0);
                bet_c1_step_velocities(&crowd, &init_agents, &mut v_c1, &mut scratch_c1);
                bet_c2_pos_only_step_velocities(&crowd, &init_agents, &mut v_c2, &mut scratch_c2);
                crowd.step_velocities_with_scratch(&init_agents, &mut v_c3, &mut scratch_c3);
                assert_eq!(v_c1, v_b0, "C1 mismatch {label} N={n}");
                assert_eq!(v_c2, v_b0, "C2-pos mismatch {label} N={n}");
                assert_eq!(v_c3, v_b0, "C3-fullSoA mismatch {label} N={n}");

                let mut p_b0 = init_agents.clone();
                let mut p_c3 = init_agents.clone();
                let mut tmp = vec![Vec2::ZERO; n];
                b0_step_positions(&crowd, &mut p_b0, &mut tmp);
                crowd.step_positions_with_scratch(&mut p_c3, &mut tmp, &mut scratch_c3);
                assert_eq!(p_c3, p_b0, "C3 step_positions mismatch {label} N={n}");

                // Race step_velocities: C1 vs C2-pos-only vs C3-adaptive-fullSoA
                let mut t_c1 = Vec::with_capacity(iters);
                let mut t_c2 = Vec::with_capacity(iters);
                let mut t_c3 = Vec::with_capacity(iters);
                let mut t_pos = Vec::with_capacity(iters);

                for _ in 0..iters {
                    let t0 = Instant::now();
                    bet_c1_step_velocities(
                        &crowd,
                        black_box(&init_agents),
                        black_box(&mut v_c1),
                        &mut scratch_c1,
                    );
                    t_c1.push(t0.elapsed().as_secs_f64() * 1e6);

                    let t0 = Instant::now();
                    bet_c2_pos_only_step_velocities(
                        &crowd,
                        black_box(&init_agents),
                        black_box(&mut v_c2),
                        &mut scratch_c2,
                    );
                    t_c2.push(t0.elapsed().as_secs_f64() * 1e6);

                    let t0 = Instant::now();
                    crowd.step_velocities_with_scratch(
                        black_box(&init_agents),
                        black_box(&mut v_c3),
                        &mut scratch_c3,
                    );
                    t_c3.push(t0.elapsed().as_secs_f64() * 1e6);

                    let mut agents_copy = init_agents.clone();
                    let t0 = Instant::now();
                    crowd.step_positions_with_scratch(
                        black_box(&mut agents_copy),
                        black_box(&mut tmp),
                        &mut scratch_c3,
                    );
                    t_pos.push(t0.elapsed().as_secs_f64() * 1e6);
                    black_box(agents_copy[0].position);
                }

                t_c1.sort_by(|a, b| a.total_cmp(b));
                t_c2.sort_by(|a, b| a.total_cmp(b));
                t_c3.sort_by(|a, b| a.total_cmp(b));
                t_pos.sort_by(|a, b| a.total_cmp(b));

                println!(
                    "RACE {label:11} N={n:4} | C1={:7.1} | C2-posSoA={:7.1} | C3-fullSoA={:7.1} us | C3 step_pos={:7.1} us (min={:7.1}) | sep~={:6.1} us",
                    t_c1[iters / 2],
                    t_c2[iters / 2],
                    t_c3[iters / 2],
                    t_pos[iters / 2],
                    t_pos[0],
                    (t_pos[iters / 2] - t_c3[iters / 2]).max(0.0),
                );
            }
        }

        // Also benchmark realistic steady-state crowds (jittered non-overlapping plaza & town).
        for &(label, density, n_dist) in &[
            ("plaza_steady", 0.15_f32, 6.0_f32),
            ("town_steady", 0.015_f32, 8.0_f32),
            ("open_world", 0.004_f32, 8.0_f32),
        ] {
            let n = 4_000_usize;
            let side = (n as f32 / density).sqrt();
            let crowd = CrowdAvoidance::new(CrowdConfig {
                neighbor_dist: n_dist,
                time_horizon: 2.0,
                dt: 1.0 / 60.0,
                safety_margin: 0.02,
            });
            let mut state: u64 = 0x517c_c1b7_2722_0a95;
            let mut next_f32 = |lo: f32, hi: f32| -> f32 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                lo + ((state as u32) as f32 / (u32::MAX as f32)) * (hi - lo)
            };
            let cols = (n as f32).sqrt().ceil() as usize;
            let step = side / (cols as f32);
            let mut init_agents: Vec<CrowdAgent> = (0..n)
                .map(|i| {
                    let gx = (i % cols) as f32;
                    let gy = (i / cols) as f32;
                    let jitter = (step - 1.1).max(0.0) * 0.45;
                    let pos = Vec2::new(
                        (gx + 0.5) * step + next_f32(-jitter, jitter),
                        (gy + 0.5) * step + next_f32(-jitter, jitter),
                    );
                    let angle = next_f32(0.0, std::f32::consts::TAU);
                    let speed = next_f32(1.2, 2.5);
                    let dir = Vec2::new(angle.cos(), angle.sin());
                    CrowdAgent {
                        id: EntityId(i as u64 + 1),
                        position: pos,
                        velocity: dir * speed,
                        preferred_velocity: dir * speed,
                        radius: 0.45,
                        max_speed: 3.0,
                    }
                })
                .collect();
            let mut tmp = vec![Vec2::ZERO; n];
            // 2 warmup ticks for steady-state walking flow.
            for _ in 0..2 {
                crowd.step_positions_with_scratch(&mut init_agents, &mut tmp, &mut scratch_c3);
            }

            let mut v_b0 = vec![Vec2::ZERO; n];
            let mut v_c1 = vec![Vec2::ZERO; n];
            let mut v_c2 = vec![Vec2::ZERO; n];
            let mut v_c3 = vec![Vec2::ZERO; n];

            let t0 = Instant::now();
            b0_step_velocities(&crowd, black_box(&init_agents), black_box(&mut v_b0));
            let b0_vel = t0.elapsed().as_secs_f64() * 1e6;

            let mut p_b0 = init_agents.clone();
            let t0 = Instant::now();
            b0_step_positions(&crowd, black_box(&mut p_b0), black_box(&mut tmp));
            let b0_pos = t0.elapsed().as_secs_f64() * 1e6;

            let iters = 7;
            let mut t_c1 = Vec::with_capacity(iters);
            let mut t_c2 = Vec::with_capacity(iters);
            let mut t_c3 = Vec::with_capacity(iters);
            let mut t_pos = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                bet_c1_step_velocities(
                    &crowd,
                    black_box(&init_agents),
                    black_box(&mut v_c1),
                    &mut scratch_c1,
                );
                t_c1.push(t0.elapsed().as_secs_f64() * 1e6);

                let t0 = Instant::now();
                bet_c2_pos_only_step_velocities(
                    &crowd,
                    black_box(&init_agents),
                    black_box(&mut v_c2),
                    &mut scratch_c2,
                );
                t_c2.push(t0.elapsed().as_secs_f64() * 1e6);

                let t0 = Instant::now();
                crowd.step_velocities_with_scratch(
                    black_box(&init_agents),
                    black_box(&mut v_c3),
                    &mut scratch_c3,
                );
                t_c3.push(t0.elapsed().as_secs_f64() * 1e6);

                let mut p_c3 = init_agents.clone();
                let t0 = Instant::now();
                crowd.step_positions_with_scratch(
                    black_box(&mut p_c3),
                    black_box(&mut tmp),
                    &mut scratch_c3,
                );
                t_pos.push(t0.elapsed().as_secs_f64() * 1e6);
                if t_pos.len() == 1 {
                    assert_eq!(v_c1, v_b0);
                    assert_eq!(v_c2, v_b0);
                    assert_eq!(v_c3, v_b0);
                    assert_eq!(p_c3, p_b0);
                }
            }
            t_c1.sort_by(|a, b| a.total_cmp(b));
            t_c2.sort_by(|a, b| a.total_cmp(b));
            t_c3.sort_by(|a, b| a.total_cmp(b));
            t_pos.sort_by(|a, b| a.total_cmp(b));
            println!(
                "STEADY {label:12} N=4000 | B0 vel={b0_vel:7.1} pos={b0_pos:7.1} | C1={:6.1} C2-pos={:6.1} C3-full={:6.1} | C3 pos={:6.1} (vel {:.1}x / pos {:.1}x)",
                t_c1[iters / 2],
                t_c2[iters / 2],
                t_c3[iters / 2],
                t_pos[iters / 2],
                b0_vel / t_c3[iters / 2],
                b0_pos / t_pos[iters / 2],
            );
        }
    }
}
