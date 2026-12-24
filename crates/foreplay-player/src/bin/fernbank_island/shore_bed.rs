// SPDX-License-Identifier: MPL-2.0

//! Surf Cove's granular shore bed — the authoritative, support-keyed height
//! delta field for the active 48 x 32 m study.
//!
//! The bed is a dense 0.10 m grid (480 x 320 = 153 600 cells) over the same
//! domain as the 0.40 m Neptune reach. `delta` is metres added to the current
//! bed (`bed_height`); an all-zero field is exactly the pre-T5 shoreline.
//! Height is the authoritative state. `packing` is a bounded (0..=1) extra
//! material state, and every mutation is booked in [`BedLedger`] so callers can
//! close the volume budget without a second water grid.
//!
//! Two mutation paths exist:
//! * [`ShoreBed::stamp_foot`] carves an asymmetric boot-shaped cut with a raised
//!   rim from a [`FootPlacement`]. Cut and rim volumes are balanced exactly
//!   (within the sampled field), and the cut/rim targets stay inside the
//!   accepted 10–30 mm / 2–8 mm bands.
//! * [`ShoreBed::step_water`] samples Neptune depth and flux, derives a
//!   Manning boundary shear and a Meyer–Peter–Müller-like excess-threshold
//!   transport budget, moves material to a downstream neighbour while keeping
//!   the volume ledger closed, and relaxes steep delta slopes downhill.
//!
//! The field never allocates another water solver. After the bed changes,
//! `grid.bed_height` is refreshed so the next `grid.step` reacts to it.

use bevy_math::Vec2;
use neptune::ShallowWaterGrid;

use super::shore_tracks::FootPlacement;

/// Dense shore-bed resolution. Boot geometry (0.30 x 0.135 m) resolves as a
/// 3 x 1.35 cell cut at this spacing.
pub(super) const CELL_M: f32 = 0.10;
pub(super) const WIDTH: usize = 480;
pub(super) const HEIGHT: usize = 320;
pub(super) const ORIGIN_M: Vec2 = Vec2::new(-24.0, -24.0);

/// Hard bounds on the height delta. The cut floor is deeper than the deepest
/// single wet boot (30 mm) so a fresh stamp is never clipped; the fill ceiling
/// bounds repeated stamps and deposition.
pub(super) const MAX_CUT_M: f32 = 0.06;
pub(super) const MAX_FILL_M: f32 = 0.04;

// Boot geometry. Targets are chosen from the wetness of the sand at the foot.
const CUT_DRY_M: f32 = 0.015;
const CUT_WET_ADD_M: f32 = 0.012;
const RIM_DRY_M: f32 = 0.005;
const RIM_WET_ADD_M: f32 = 0.003;
const CUT_EDGE_M: f32 = 0.018;
const RIM_WIDTH_M: f32 = 0.13;
const RIM_RAMP_M: f32 = 0.010;
const MIN_CUT_TARGET_M: f32 = 0.010;
const MAX_CUT_TARGET_M: f32 = 0.030;
const MIN_RIM_TARGET_M: f32 = 0.002;
const MAX_RIM_TARGET_M: f32 = 0.008;

// Water-driven bedload. Manning boundary shear with a 0.3 mm sand grain gives
// tau_c ~= 0.228 Pa; the excess is capped and the per-tick removal is capped so
// a thin swash sheet can never dig a runaway hole in one frame.
const GRAVITY: f32 = 9.81;
const WATER_DENSITY: f32 = 1000.0;
const SEDIMENT_DENSITY: f32 = 2650.0;
const MANNING_N: f32 = 0.025;
const GRAIN_DIAMETER_M: f32 = 0.0003;
const SHIELDS_CRITICAL: f32 = 0.047;
const EROSION_RATE_MPS: f32 = 0.00015;
const MAX_EROSION_PER_TICK_M: f32 = 0.00005;
const MAX_SHEAR_EXCESS: f32 = 4.0;
const MIN_FLOW_DEPTH_M: f32 = 0.008;
const MIN_FLOW_SPEED_MPS: f32 = 0.12;
/// Fixed-rock moat probe: local erosion at rock faces stays at the original
/// calibrated strength (2x the unstamped-sand budget).
const ROCK_MOAT_EROSION_GAIN: f32 = 2.0;
/// Quiet background: undisturbed open beach transports at 5% of the reference
/// budget. The first capture at the reference rate moved ~22 m³ in 1200 ticks
/// and left visible horizontal sand terraces in the 01/07 views; 5% keeps the
/// outer beach visually unchanged while the rock moat and footprint wash
/// (below, 100% budget on cells holding a height anomaly) stay active.
pub(super) const BACKGROUND_EROSION_SCALE: f32 = 0.05;
/// A negative delta deeper than this is a real footprint-scale cut and keeps
/// the reference erosion budget for flow washout.
const FOOTPRINT_CUT_EROSION_THRESHOLD_M: f32 = 0.0025;

/// Sand hand-tool bounds: every brush is validated before it can mutate.
const TOOL_RADIUS_MIN_M: f32 = 0.05;
const TOOL_RADIUS_MAX_M: f32 = 2.5;
const TOOL_MAX_DIG_DEPTH_M: f32 = 0.20;
const TOOL_MAX_POUR_PEAK_M: f32 = 0.12;
const TOOL_MAX_WALL_HEIGHT_M: f32 = 0.10;
const TOOL_MAX_RADIUS_M: f32 = 2.5;

// Angle-of-repose relaxation: tan(31 deg) dry sand, a quarter of the excess
// height transfers per neighbour pair each tick. Conservation is pairwise.
const AVALANCHE_TAN: f32 = 0.60;
const AVALANCHE_RELAX: f32 = 0.25;

/// Testability: the critical Shields shear for the chosen grain.
const TAU_CRITICAL_PA: f32 =
    SHIELDS_CRITICAL * (SEDIMENT_DENSITY - WATER_DENSITY) * GRAVITY * GRAIN_DIAMETER_M;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct BedLedger {
    /// Gross sand cut out by boots (positive magnitude, m³).
    pub stamp_cut_m3: f64,
    /// Gross rim sand raised by boots (positive magnitude, m³).
    pub stamp_fill_m3: f64,
    /// Gross flow erosion (positive magnitude, m³).
    pub flow_eroded_m3: f64,
    /// Gross downstream deposition (positive magnitude, m³).
    pub flow_deposited_m3: f64,
    /// Gross material moved downhill by angle-of-repose relaxation (m³).
    pub avalanche_moved_m3: f64,
    /// Subset of flow erosion within one coarse cell of a solid rock.
    pub rock_scour_eroded_m3: f64,
    pub stamp_count: u32,
    pub flow_ticks: u32,
    // --- T6 sand hand tools (all handled by ShoreBed) ----------------------
    /// Sand removed by `dig` (positive magnitude, m³).
    pub tool_dig_m3: f64,
    /// Sand placed by `pour_heap` / `wall_line` from a counted source budget.
    pub tool_place_m3: f64,
    /// Sand cut by `rill` (positive magnitude, m³).
    pub tool_rill_m3: f64,
    /// Gross sand moved by `smooth` (informational; net is zero).
    pub tool_smooth_moved_m3: f64,
    /// Total source budget actually spent by bucket-fed tools.
    pub tool_source_spent_m3: f64,
    pub tool_operations: u32,
}

impl BedLedger {
    /// Net bed volume implied by the ledger: fill minus cut. Avalanche and
    /// smoothing move material without net gain and are not part of this sum.
    pub(super) fn net_volume_m3(&self) -> f64 {
        self.stamp_fill_m3 + self.flow_deposited_m3 + self.tool_place_m3
            - self.stamp_cut_m3
            - self.flow_eroded_m3
            - self.tool_dig_m3
            - self.tool_rill_m3
    }
}

/// The five hand tools operate on the dense ShoreBed field only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SandToolKind {
    Dig,
    Pour,
    Flatten,
    Wall,
    Rill,
}

impl SandToolKind {
    pub(super) fn label(self) -> &'static str {
        match self {
            SandToolKind::Dig => "dig",
            SandToolKind::Pour => "pour_heap",
            SandToolKind::Flatten => "smooth",
            SandToolKind::Wall => "wall_line",
            SandToolKind::Rill => "rill",
        }
    }
}

/// One applied (or refused) sand-tool event. A refused receipt has
/// `applied = false` and the field is bit-identical before/after.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct SandToolReceipt {
    pub applied: bool,
    pub kind: Option<SandToolKind>,
    /// Actual volume this call authored (removed / placed / redistributed), m³.
    pub volume_m3: f64,
    /// Source budget the caller supplied for bucket-fed tools.
    pub source_budget_m3: f64,
    /// Unused source budget that remains in the caller's bucket.
    pub returned_m3: f64,
    pub cells: u32,
    /// Largest height change applied by this call, metres.
    pub peak_change_m: f32,
    pub closure_error_m3: f64,
    pub revision: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct FootStampStats {
    pub applied: bool,
    pub cut_depth_m: f32,
    pub rim_height_m: f32,
    pub cut_volume_m3: f64,
    pub rim_volume_m3: f64,
    pub cut_cells: u32,
    pub rim_cells: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ShoreBedSnapshot {
    pub width: usize,
    pub height: usize,
    pub cell_m: f32,
    pub origin_m: [f32; 2],
    pub delta: Vec<f32>,
    pub packing: Vec<f32>,
    pub tick: u32,
    pub revision: u32,
    pub ledger: BedLedger,
}

#[derive(Clone, Debug)]
pub(super) struct ShoreBed {
    width: usize,
    height: usize,
    cell: f32,
    origin: Vec2,
    /// Authoritative height change in metres (negative = cut).
    delta: Vec<f32>,
    /// Bounded bedding/packing state: 0 grown, 1 fully packed.
    packing: Vec<f32>,
    /// Supporting base bed height at cell centres (only used for slopes).
    base: Vec<f32>,
    /// Cells covered by full-height solid rock. Never edited.
    solid: Vec<bool>,
    tick: u32,
    revision: u32,
    ledger: BedLedger,
    last_foot: FootStampStats,
    footprint_count: u32,
    last_tool: SandToolReceipt,
    max_cut_depth_m: f32,
    max_rim_height_m: f32,
    // --- Neptune binding (set by `bind_grid`) -----------------------------
    bound: bool,
    per: usize,
    coarse_width: usize,
    coarse_height: usize,
    grid_base_bed: Vec<f32>,
    rock_moat: Vec<bool>,
    rock_moat_cells: usize,
    // --- diagnostics refreshed by step_water -------------------------------
    transport_active_cells: usize,
    max_shear_pa: f32,
    max_shear_excess: f32,
    packing_max: f32,
}

impl ShoreBed {
    /// Build a validated field. `base` is sampled once per cell centre and must
    /// be finite everywhere.
    pub(super) fn new(
        width: usize,
        height: usize,
        cell: f32,
        origin: Vec2,
        base: impl Fn(f32, f32) -> f32,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!("shore bed dims {width}x{height} are too small"));
        }
        if !(cell.is_finite() && cell > 0.0) {
            return Err(format!("shore bed cell {cell} must be positive and finite"));
        }
        if !origin.is_finite() {
            return Err("shore bed origin must be finite".into());
        }
        let count = width
            .checked_mul(height)
            .ok_or_else(|| "shore bed dims overflow".to_owned())?;
        let mut base_values = Vec::with_capacity(count);
        for row in 0..height {
            for column in 0..width {
                let x = origin.x + (column as f32 + 0.5) * cell;
                let z = origin.y + (row as f32 + 0.5) * cell;
                let h = base(x, z);
                if !h.is_finite() {
                    return Err(format!("shore bed base height at ({x}, {z}) is not finite"));
                }
                base_values.push(h);
            }
        }
        Ok(Self {
            width,
            height,
            cell,
            origin,
            delta: vec![0.0; count],
            packing: vec![0.0; count],
            base: base_values,
            solid: vec![false; count],
            tick: 0,
            revision: 0,
            ledger: BedLedger::default(),
            last_foot: FootStampStats::default(),
            footprint_count: 0,
            last_tool: SandToolReceipt::default(),
            max_cut_depth_m: 0.0,
            max_rim_height_m: 0.0,
            bound: false,
            per: 0,
            coarse_width: 0,
            coarse_height: 0,
            grid_base_bed: Vec::new(),
            rock_moat: Vec::new(),
            rock_moat_cells: 0,
            transport_active_cells: 0,
            max_shear_pa: 0.0,
            max_shear_excess: 0.0,
            packing_max: 0.0,
        })
    }

    /// The Surf Cove field, aligned exactly with the 0.40 m Neptune reach.
    pub(super) fn new_for_shore(base: impl Fn(f32, f32) -> f32) -> Result<Self, String> {
        Self::new(WIDTH, HEIGHT, CELL_M, ORIGIN_M, base)
    }

    pub(super) fn width(&self) -> usize {
        self.width
    }
    pub(super) fn height(&self) -> usize {
        self.height
    }
    pub(super) fn cell_size(&self) -> f32 {
        self.cell
    }
    pub(super) fn origin(&self) -> Vec2 {
        self.origin
    }
    pub(super) fn tick(&self) -> u32 {
        self.tick
    }
    pub(super) fn revision(&self) -> u32 {
        self.revision
    }
    pub(super) fn delta(&self) -> &[f32] {
        &self.delta
    }
    pub(super) fn packing(&self) -> &[f32] {
        &self.packing
    }
    pub(super) fn ledger(&self) -> BedLedger {
        self.ledger
    }
    pub(super) fn last_foot(&self) -> FootStampStats {
        self.last_foot
    }
    pub(super) fn last_tool(&self) -> SandToolReceipt {
        self.last_tool
    }
    pub(super) fn footprint_count(&self) -> u32 {
        self.footprint_count
    }
    pub(super) fn max_cut_depth_m(&self) -> f32 {
        self.max_cut_depth_m
    }
    pub(super) fn max_rim_height_m(&self) -> f32 {
        self.max_rim_height_m
    }
    pub(super) fn transport_active_cells(&self) -> usize {
        self.transport_active_cells
    }
    pub(super) fn max_shear_pa(&self) -> f32 {
        self.max_shear_pa
    }
    pub(super) fn max_shear_excess(&self) -> f32 {
        self.max_shear_excess
    }
    pub(super) fn rock_moat_cells(&self) -> usize {
        self.rock_moat_cells
    }
    pub(super) fn rock_scour_eroded_m3(&self) -> f64 {
        self.ledger.rock_scour_eroded_m3
    }

    pub(super) fn is_solid(&self) -> &[bool] {
        &self.solid
    }

    fn index(&self, column: usize, row: usize) -> usize {
        row * self.width + column
    }

    /// Bilinear height delta at a world position. Outside the study domain the
    /// delta is zero: the field never edits the wider island terrain.
    pub(super) fn sample_delta(&self, x: f32, z: f32) -> f32 {
        if !x.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let fx = (x - self.origin.x) / self.cell - 0.5;
        let fz = (z - self.origin.y) / self.cell - 0.5;
        if fx < -0.5
            || fz < -0.5
            || fx > (self.width - 1) as f32 + 0.5
            || fz > (self.height - 1) as f32 + 0.5
        {
            return 0.0;
        }
        let fx = fx.clamp(0.0, (self.width - 1) as f32);
        let fz = fz.clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let a = self.delta[self.index(x0, z0)];
        let b = self.delta[self.index(x1, z0)];
        let c = self.delta[self.index(x0, z1)];
        let d = self.delta[self.index(x1, z1)];
        (a + (b - a) * tx) * (1.0 - tz) + (c + (d - c) * tx) * tz
    }

    /// Base bed + delta at a world position (bilinear over cell centres).
    pub(super) fn sample_surface(&self, x: f32, z: f32) -> f32 {
        self.sample_base(x, z) + self.sample_delta(x, z)
    }

    fn sample_base(&self, x: f32, z: f32) -> f32 {
        if !x.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let fx = ((x - self.origin.x) / self.cell - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fz = ((z - self.origin.y) / self.cell - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let a = self.base[self.index(x0, z0)];
        let b = self.base[self.index(x1, z0)];
        let c = self.base[self.index(x0, z1)];
        let d = self.base[self.index(x1, z1)];
        (a + (b - a) * tx) * (1.0 - tz) + (c + (d - c) * tx) * tz
    }

    /// Central-difference gradient of the height delta at a world position.
    pub(super) fn sample_gradient(&self, x: f32, z: f32) -> (f32, f32) {
        let h = self.cell;
        let dx = (self.sample_delta(x + h, z) - self.sample_delta(x - h, z)) / (2.0 * h);
        let dz = (self.sample_delta(x, z + h) - self.sample_delta(x, z - h)) / (2.0 * h);
        (dx, dz)
    }

    /// Gradient of the full bed surface (base + height delta); used to pick
    /// the downhill direction of a rill stroke.
    pub(super) fn surface_gradient(&self, x: f32, z: f32) -> (f32, f32) {
        let h = self.cell;
        let dx = (self.sample_surface(x + h, z) - self.sample_surface(x - h, z)) / (2.0 * h);
        let dz = (self.sample_surface(x, z + h) - self.sample_surface(x, z - h)) / (2.0 * h);
        (dx, dz)
    }

    /// Total height-delta volume currently stored in the field.
    pub(super) fn integrated_volume_m3(&self) -> f64 {
        self.delta.iter().map(|&d| f64::from(d)).sum::<f64>() * f64::from(self.cell).powi(2)
    }

    /// Absolute volume disagreement between the stored field and the ledger.
    pub(super) fn closure_error_m3(&self) -> f64 {
        self.integrated_volume_m3() - self.ledger.net_volume_m3()
    }

    pub(super) fn delta_min_max(&self) -> (f32, f32) {
        self.delta
            .iter()
            .copied()
            .fold((0.0_f32, 0.0_f32), |(lo, hi), d| (lo.min(d), hi.max(d)))
    }

    pub(super) fn packing_max(&self) -> f32 {
        self.packing.iter().copied().fold(0.0_f32, f32::max)
    }

    /// Validate dimensions, finiteness and bounds. Returns `Err` with the first
    /// invalid cell coordinate.
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.width < 2 || self.height < 2 || self.delta.len() != self.width * self.height {
            return Err("shore bed dimensions and storage disagree".into());
        }
        if !(self.cell.is_finite() && self.cell > 0.0) || !self.origin.is_finite() {
            return Err("shore bed geometry is not finite".into());
        }
        for (i, &d) in self.delta.iter().enumerate() {
            if !d.is_finite() || d < -MAX_CUT_M - 1e-5 || d > MAX_FILL_M + 1e-5 {
                return Err(format!(
                    "shore bed delta at ({}, {}) is invalid: {d}",
                    i % self.width,
                    i / self.width
                ));
            }
            if self.solid.get(i).copied().unwrap_or(false) && d != 0.0 {
                return Err(format!(
                    "solid rock cell ({}, {}) was edited by the shore bed",
                    i % self.width,
                    i / self.width
                ));
            }
        }
        for &p in &self.packing {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(format!("shore bed packing is invalid: {p}"));
            }
        }
        Ok(())
    }

    /// Deterministic FNV-1a hash over the mutable state (delta, packing, tick,
    /// revision and ledger). Two identical runs produce the same value.
    pub(super) fn state_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for &d in &self.delta {
            eat(&d.to_bits().to_le_bytes());
        }
        for &p in &self.packing {
            eat(&p.to_bits().to_le_bytes());
        }
        eat(&self.tick.to_le_bytes());
        eat(&self.revision.to_le_bytes());
        for v in [
            self.ledger.stamp_cut_m3,
            self.ledger.stamp_fill_m3,
            self.ledger.flow_eroded_m3,
            self.ledger.flow_deposited_m3,
            self.ledger.avalanche_moved_m3,
            self.ledger.rock_scour_eroded_m3,
            self.ledger.tool_dig_m3,
            self.ledger.tool_place_m3,
            self.ledger.tool_rill_m3,
            self.ledger.tool_smooth_moved_m3,
            self.ledger.tool_source_spent_m3,
        ] {
            eat(&v.to_bits().to_le_bytes());
        }
        eat(&self.ledger.tool_operations.to_le_bytes());
        hash
    }

    pub(super) fn state_hash_hex(&self) -> String {
        format!("{:016x}", self.state_hash())
    }

    pub(super) fn snapshot(&self) -> ShoreBedSnapshot {
        ShoreBedSnapshot {
            width: self.width,
            height: self.height,
            cell_m: self.cell,
            origin_m: self.origin.to_array(),
            delta: self.delta.clone(),
            packing: self.packing.clone(),
            tick: self.tick,
            revision: self.revision,
            ledger: self.ledger,
        }
    }

    pub(super) fn restore(&mut self, snapshot: ShoreBedSnapshot) -> Result<(), String> {
        if snapshot.width != self.width
            || snapshot.height != self.height
            || snapshot.cell_m != self.cell
            || snapshot.origin_m != self.origin.to_array()
            || snapshot.delta.len() != self.delta.len()
            || snapshot.packing.len() != self.packing.len()
        {
            return Err("shore bed snapshot dimensions do not match this field".into());
        }
        self.delta = snapshot.delta;
        self.packing = snapshot.packing;
        self.tick = snapshot.tick;
        self.revision = snapshot.revision;
        self.ledger = snapshot.ledger;
        self.validate()
    }

    /// Attach the bed to an aligned Neptune reach: cache the base bed heights,
    /// mark solid rock cells and the rock-moat ring. The grid and bed domains
    /// must coincide exactly; `grid.cell_size` must be an integer multiple of
    /// the dense bed spacing.
    pub(super) fn bind_grid(&mut self, grid: &ShallowWaterGrid) -> Result<(), String> {
        if grid.width < 2 || grid.height < 2 {
            return Err("shore bed grid too small".into());
        }
        let grid_right = grid.origin_xz.x + grid.width as f32 * grid.cell_size;
        let grid_far = grid.origin_xz.y + grid.height as f32 * grid.cell_size;
        let bed_right = self.origin.x + self.width as f32 * self.cell;
        let bed_far = self.origin.y + self.height as f32 * self.cell;
        let aligned = (grid.origin_xz.x - self.origin.x).abs() < 1e-4
            && (grid.origin_xz.y - self.origin.y).abs() < 1e-4
            && (grid_right - bed_right).abs() < 1e-3
            && (grid_far - bed_far).abs() < 1e-3;
        let per = (grid.cell_size / self.cell).round() as usize;
        if !aligned
            || per == 0
            || per * grid.width != self.width
            || per * grid.height != self.height
            || (per as f32 * self.cell - grid.cell_size).abs() > 1e-3
        {
            return Err(format!(
                "shore bed {}x{} at {} m does not tile the {}x{} Neptune reach at {} m",
                self.width, self.height, self.cell, grid.width, grid.height, grid.cell_size
            ));
        }
        self.per = per;
        self.coarse_width = grid.width;
        self.coarse_height = grid.height;
        self.grid_base_bed = grid.bed_height.clone();
        if self.grid_base_bed.len() != grid.width * grid.height
            || self.grid_base_bed.iter().any(|h| !h.is_finite())
        {
            return Err("Neptune bed heights are not finite".into());
        }
        self.solid.fill(false);
        let mut rock_moat = vec![false; grid.width * grid.height];
        for cz in 0..grid.height {
            for cx in 0..grid.width {
                let solid = grid.is_cell_solid(cx, cz);
                if solid {
                    for bz in 0..per {
                        for bx in 0..per {
                            let column = cx * per + bx;
                            let row = cz * per + bz;
                            let index = self.index(column, row);
                            self.solid[index] = true;
                        }
                    }
                    // A solid bed cell must never carry an edit.
                    for bz in 0..per {
                        for bx in 0..per {
                            let index = self.index(cx * per + bx, cz * per + bz);
                            self.delta[index] = 0.0;
                            self.packing[index] = 0.0;
                        }
                    }
                }
            }
        }
        let count_solid = |cx: usize, cz: usize| grid.is_cell_solid(cx, cz);
        for cz in 0..grid.height {
            for cx in 0..grid.width {
                if grid.is_cell_solid(cx, cz) {
                    continue;
                }
                let neighbours = [
                    (cx.wrapping_sub(1), cz),
                    (cx + 1, cz),
                    (cx, cz.wrapping_sub(1)),
                    (cx, cz + 1),
                ];
                let mut near = false;
                for (nx, nz) in neighbours {
                    if nx < grid.width && nz < grid.height && count_solid(nx, nz) {
                        near = true;
                        break;
                    }
                }
                rock_moat[cz * grid.width + cx] = near;
            }
        }
        self.rock_moat_cells = rock_moat.iter().filter(|&&v| v).count();
        self.rock_moat = rock_moat;
        self.bound = true;
        Ok(())
    }

    pub(super) fn is_bound(&self) -> bool {
        self.bound
    }

    /// Restore the bed's tick label after a deterministic staging burst that
    /// intentionally used increasing trail ticks (the capture records the sim
    /// tick, and the next `step_water` also sets this field).
    pub(super) fn set_tick(&mut self, tick: u32) {
        self.tick = tick;
    }

    fn subcell_solid(&self, index: usize) -> bool {
        self.solid[index]
    }

    /// Stamp one boot from a foot event (the `TrackTrail::step` cadence supplies
    /// centre, heading, gait side and the sand wetness at the foot).
    ///
    /// The cut and the raised rim are volume-balanced. The raw shape is tuned
    /// for a 0.30 m boot with a 0.135 m forefoot; after sampling the balancing
    /// scales are restricted so the deepest sampled cut stays in 10–30 mm and
    /// the highest sampled rim in 2–8 mm.
    pub(super) fn stamp_foot(&mut self, foot: &FootPlacement) -> FootStampStats {
        let empty = FootStampStats::default();
        if !foot.center.is_finite() || !foot.heading.is_finite() {
            return empty;
        }
        let heading_len = foot.heading.length();
        if !(heading_len.is_finite() && heading_len > 1e-6) {
            return empty;
        }
        let heading = foot.heading / heading_len;
        let right = Vec2::new(heading.y, -heading.x);
        let wetness = foot.wetness.clamp(0.0, 1.0);
        let depth_target = CUT_DRY_M + CUT_WET_ADD_M * wetness;
        let rim_target = RIM_DRY_M + RIM_WET_ADD_M * wetness;
        let side = if foot.left { -1.0 } else { 1.0 };

        // At 0.10 m spacing the cut is at most +/-0.15 m along the heading and
        // the rim reaches ~0.20 m across. A 7 x 7 window around the foot's cell
        // is ample and keeps the stamp O(1).
        let centre_column = ((foot.center.x - self.origin.x) / self.cell).floor() as i32;
        let centre_row = ((foot.center.y - self.origin.y) / self.cell).floor() as i32;
        let mut entries: Vec<(usize, f32, f32)> = Vec::with_capacity(49);
        let mut cut_total = 0.0_f32;
        let mut rim_total = 0.0_f32;
        let mut max_cut_raw = 0.0_f32;
        let mut max_rim_raw = 0.0_f32;

        for dr in -3..=3 {
            for dc in -3..=3 {
                let column = centre_column + dc;
                let row = centre_row + dr;
                if column < 0 || row < 0 || column >= self.width as i32 || row >= self.height as i32
                {
                    continue;
                }
                let column = column as usize;
                let row = row as usize;
                let index = self.index(column, row);
                if self.subcell_solid(index) {
                    continue;
                }
                let x = self.origin.x + (column as f32 + 0.5) * self.cell;
                let z = self.origin.y + (row as f32 + 0.5) * self.cell;
                let dx = x - foot.center.x;
                let dz = z - foot.center.y;
                let along = dx * heading.x + dz * heading.y;
                let mut across = dx * right.x + dz * right.y;
                if foot.left {
                    across = -across;
                }
                // A slight ball-of-foot offset mirrored by gait side makes the
                // left and right tracks visibly different.
                across -= side * 0.006 * smoothstep(-0.02, 0.12, along);
                let d = boot_signed_distance(along, across);
                if d < 0.0 {
                    let t = (-d / CUT_EDGE_M).clamp(0.0, 1.0);
                    let profile = t * t * (3.0 - 2.0 * t);
                    let depth_scale = 0.86 + 0.24 * smoothstep(-0.10, 0.10, along);
                    let cut = depth_target * profile * depth_scale;
                    if cut > 0.0 {
                        cut_total += cut;
                        max_cut_raw = max_cut_raw.max(cut);
                        entries.push((index, cut, 0.0));
                    }
                } else if d < RIM_WIDTH_M {
                    let t = d / RIM_WIDTH_M;
                    let profile = (1.0 - t).powf(1.4) * smoothstep(0.0, RIM_RAMP_M, d);
                    let rim = rim_target * profile;
                    if rim > 0.0 {
                        rim_total += rim;
                        max_rim_raw = max_rim_raw.max(rim);
                        entries.push((index, 0.0, rim));
                    }
                }
            }
        }
        if cut_total <= 0.0 || rim_total <= 0.0 || max_cut_raw <= 0.0 || max_rim_raw <= 0.0 {
            return empty;
        }

        // Pick a rim scale `s` such that cut_scale = rim_total*s/cut_total
        // balances volumes and both sampled maxima stay in their accepted band.
        let cut_ratio = rim_total / cut_total;
        let cut_s_lo = MIN_CUT_TARGET_M / (max_cut_raw * cut_ratio);
        let cut_s_hi = MAX_CUT_TARGET_M / (max_cut_raw * cut_ratio);
        let rim_s_lo = MIN_RIM_TARGET_M / max_rim_raw;
        let rim_s_hi = MAX_RIM_TARGET_M / max_rim_raw;
        let lo = cut_s_lo.max(rim_s_lo);
        let hi = cut_s_hi.min(rim_s_hi);
        let rim_scale0 = if lo <= hi {
            1.0_f32.clamp(lo, hi)
        } else {
            // Unreachable for the tuned shape; fall back to the best volume
            // balance within the rim band.
            1.0_f32.clamp(rim_s_lo, rim_s_hi.max(rim_s_lo))
        };
        let cut_scale0 = cut_ratio * rim_scale0;

        // Respect the field bounds. Scaling both sides by the same factor keeps
        // the volume balance while never clipping a single cell independently.
        let mut factor = 1.0_f32;
        for &(index, cut, rim) in &entries {
            if cut > 0.0 {
                let allowed = (self.delta[index] + MAX_CUT_M) / (cut * cut_scale0);
                factor = factor.min(allowed.max(0.0));
            }
            if rim > 0.0 {
                let allowed = (MAX_FILL_M - self.delta[index]) / (rim * rim_scale0);
                factor = factor.min(allowed.max(0.0));
            }
        }
        if !(factor.is_finite() && factor > 0.0) {
            return empty;
        }
        let cut_scale = cut_scale0 * factor;
        let rim_scale = rim_scale0 * factor;

        let mut applied_cut = 0.0_f64;
        let mut applied_rim = 0.0_f64;
        let mut cut_depth = 0.0_f32;
        let mut rim_height = 0.0_f32;
        let mut cut_cells = 0_u32;
        let mut rim_cells = 0_u32;
        let area = f64::from(self.cell).powi(2);
        for &(index, cut, rim) in &entries {
            if cut > 0.0 {
                let value = cut * cut_scale;
                self.delta[index] -= value;
                applied_cut += f64::from(value) * area;
                cut_depth = cut_depth.max(value);
                cut_cells += 1;
                // Sinking loads compact the grains under the sole.
                let pack = (self.packing[index]
                    + (value / 0.020) * 0.30 * (1.0 - self.packing[index]))
                    .clamp(0.0, 1.0);
                self.packing[index] = pack;
                self.packing_max = self.packing_max.max(pack);
            }
            if rim > 0.0 {
                let value = rim * rim_scale;
                self.delta[index] += value;
                applied_rim += f64::from(value) * area;
                rim_height = rim_height.max(value);
                rim_cells += 1;
            }
        }

        self.ledger.stamp_cut_m3 += applied_cut;
        self.ledger.stamp_fill_m3 += applied_rim;
        self.ledger.stamp_count += 1;
        self.footprint_count += 1;
        self.max_cut_depth_m = self.max_cut_depth_m.max(cut_depth);
        self.max_rim_height_m = self.max_rim_height_m.max(rim_height);
        self.tick = self.tick.max(foot.tick);
        self.revision = self.revision.wrapping_add(1);
        self.last_foot = FootStampStats {
            applied: true,
            cut_depth_m: cut_depth,
            rim_height_m: rim_height,
            cut_volume_m3: applied_cut,
            rim_volume_m3: applied_rim,
            cut_cells,
            rim_cells,
        };
        self.last_foot
    }

    // -----------------------------------------------------------------------
    // T6 hand tools. All are deterministic, bounded, volume-ledgered edits of
    // the dense ShoreBed field. `dig`/`rill` remove sand; `pour_heap`/
    // `wall_line` place sand from an explicit caller-supplied source budget;
    // `smooth` redistributes locally with zero net volume.
    // -----------------------------------------------------------------------

    #[inline]
    fn area_m2(&self) -> f64 {
        f64::from(self.cell).powi(2)
    }

    fn center_in_bounds(&self, p: Vec2) -> bool {
        p.is_finite()
            && p.x >= self.origin.x
            && p.y >= self.origin.y
            && p.x <= self.origin.x + self.width as f32 * self.cell
            && p.y <= self.origin.y + self.height as f32 * self.cell
    }

    fn brush_span(&self, center: Vec2, radius: f32) -> (usize, usize, usize, usize) {
        let last_x = self.width as i32 - 1;
        let last_z = self.height as i32 - 1;
        let x0 = (((center.x - radius - self.origin.x) / self.cell).floor() as i32)
            .clamp(0, last_x) as usize;
        let x1 = (((center.x + radius - self.origin.x) / self.cell).ceil() as i32)
            .clamp(0, last_x) as usize;
        let z0 = (((center.y - radius - self.origin.y) / self.cell).floor() as i32)
            .clamp(0, last_z) as usize;
        let z1 = (((center.y + radius - self.origin.y) / self.cell).ceil() as i32)
            .clamp(0, last_z) as usize;
        (x0, x1, z0, z1)
    }

    fn cell_center_x(&self, column: usize) -> f32 {
        self.origin.x + (column as f32 + 0.5) * self.cell
    }

    fn cell_center_z(&self, row: usize) -> f32 {
        self.origin.y + (row as f32 + 0.5) * self.cell
    }

    fn reject_tool(&self, kind: SandToolKind) -> SandToolReceipt {
        SandToolReceipt {
            applied: false,
            kind: Some(kind),
            closure_error_m3: self.closure_error_m3(),
            revision: self.revision,
            ..Default::default()
        }
    }

    fn reject_budget_tool(&self, kind: SandToolKind, budget_m3: f64) -> SandToolReceipt {
        let safe = if budget_m3.is_finite() && budget_m3 > 0.0 {
            budget_m3
        } else {
            0.0
        };
        SandToolReceipt {
            applied: false,
            kind: Some(kind),
            source_budget_m3: safe,
            returned_m3: safe,
            closure_error_m3: self.closure_error_m3(),
            revision: self.revision,
            ..Default::default()
        }
    }

    fn finish_tool(
        &mut self,
        kind: SandToolKind,
        volume_m3: f64,
        source_budget_m3: f64,
        returned_m3: f64,
        cells: u32,
        peak_change_m: f32,
    ) -> SandToolReceipt {
        self.ledger.tool_operations = self.ledger.tool_operations.wrapping_add(1);
        self.revision = self.revision.wrapping_add(1);
        let receipt = SandToolReceipt {
            applied: true,
            kind: Some(kind),
            volume_m3,
            source_budget_m3,
            returned_m3,
            cells,
            peak_change_m,
            closure_error_m3: self.closure_error_m3(),
            revision: self.revision,
        };
        self.last_tool = receipt;
        receipt
    }

    /// Dig a circular brush hole. Removes up to `depth_m` at the centre with a
    /// quartic bowl profile, clipped so no cell goes below `-MAX_CUT_M`. The
    /// removed volume is returned in the receipt as a loose pile for a caller's
    /// counted bucket; `tool_dig_m3` records it in the ledger.
    pub(super) fn dig(&mut self, center: Vec2, radius_m: f32, depth_m: f32) -> SandToolReceipt {
        if !self.center_in_bounds(center)
            || !(radius_m.is_finite()
                && (TOOL_RADIUS_MIN_M..=TOOL_RADIUS_MAX_M).contains(&radius_m))
            || !(depth_m.is_finite() && depth_m > 0.0 && depth_m <= TOOL_MAX_DIG_DEPTH_M)
        {
            return self.reject_tool(SandToolKind::Dig);
        }
        let area = self.area_m2();
        let (x0, x1, z0, z1) = self.brush_span(center, radius_m);
        let mut removed = 0.0_f64;
        let mut cells = 0_u32;
        let mut peak = 0.0_f32;
        for row in z0..=z1 {
            let wz = self.cell_center_z(row);
            for column in x0..=x1 {
                let wx = self.cell_center_x(column);
                let dx = wx - center.x;
                let dz = wz - center.y;
                let r2 = (dx * dx + dz * dz) / (radius_m * radius_m);
                if r2 >= 1.0 {
                    continue;
                }
                let index = self.index(column, row);
                if self.solid[index] {
                    continue;
                }
                let profile = (1.0 - r2).powi(2);
                let drop = (depth_m * profile).min(self.delta[index] + MAX_CUT_M);
                if drop > 0.0 {
                    self.delta[index] -= drop;
                    removed += f64::from(drop) * area;
                    cells += 1;
                    peak = peak.max(drop);
                    self.packing[index] *= 1.0 - 0.5 * profile;
                }
            }
        }
        if removed <= 0.0 {
            return self.reject_tool(SandToolKind::Dig);
        }
        self.ledger.tool_dig_m3 += removed;
        self.finish_tool(SandToolKind::Dig, removed, 0.0, 0.0, cells, peak)
    }

    /// Add a smooth mound from a counted source budget. `budget_m3` is the
    /// maximum volume this call may take from the caller's bucket; the unused
    /// remainder is returned in `returned_m3`. Never unbounded.
    pub(super) fn pour_heap(
        &mut self,
        center: Vec2,
        radius_m: f32,
        peak_m: f32,
        budget_m3: f64,
    ) -> SandToolReceipt {
        if !self.center_in_bounds(center)
            || !(radius_m.is_finite()
                && (TOOL_RADIUS_MIN_M..=TOOL_RADIUS_MAX_M).contains(&radius_m))
            || !(peak_m.is_finite() && peak_m > 0.0 && peak_m <= TOOL_MAX_POUR_PEAK_M)
            || !(budget_m3.is_finite() && budget_m3 > 0.0)
        {
            return self.reject_budget_tool(SandToolKind::Pour, budget_m3);
        }
        let area = self.area_m2();
        let (x0, x1, z0, z1) = self.brush_span(center, radius_m);
        let mut sum_w = 0.0_f32;
        for row in z0..=z1 {
            let wz = self.cell_center_z(row);
            for column in x0..=x1 {
                let index = self.index(column, row);
                if self.solid[index] {
                    continue;
                }
                let wx = self.cell_center_x(column);
                let dx = wx - center.x;
                let dz = wz - center.y;
                let r2 = (dx * dx + dz * dz) / (radius_m * radius_m);
                if r2 < 1.0 {
                    sum_w += (1.0 - r2).powi(2);
                }
            }
        }
        if sum_w <= 0.0 {
            return self.reject_budget_tool(SandToolKind::Pour, budget_m3);
        }
        let nominal = f64::from(peak_m) * f64::from(sum_w) * area;
        let scale = if nominal > budget_m3 {
            (budget_m3 / nominal) as f32
        } else {
            1.0
        };
        let mut placed = 0.0_f64;
        let mut remaining = budget_m3;
        let mut cells = 0_u32;
        let mut peak = 0.0_f32;
        for row in z0..=z1 {
            let wz = self.cell_center_z(row);
            for column in x0..=x1 {
                let wx = self.cell_center_x(column);
                let dx = wx - center.x;
                let dz = wz - center.y;
                let r2 = (dx * dx + dz * dz) / (radius_m * radius_m);
                if r2 >= 1.0 {
                    continue;
                }
                let index = self.index(column, row);
                if self.solid[index] {
                    continue;
                }
                let add = peak_m * (1.0 - r2).powi(2) * scale;
                let headroom = (MAX_FILL_M - self.delta[index]).max(0.0);
                let mut take = add.min(headroom).min((remaining / area) as f32);
                // f32 rounding can push the last cell a hair past the f64
                // budget; step one ULP down until it fits exactly.
                let mut used = f64::from(take) * area;
                if used > remaining && take > 0.0 {
                    take = f32::from_bits(take.to_bits().saturating_sub(1));
                    used = f64::from(take) * area;
                }
                if take > 0.0 && used <= remaining {
                    self.delta[index] += take;
                    placed += used;
                    remaining -= used;
                    cells += 1;
                    peak = peak.max(take);
                }
            }
        }
        if placed <= 0.0 {
            return self.reject_budget_tool(SandToolKind::Pour, budget_m3);
        }
        let returned = (budget_m3 - placed).max(0.0);
        self.ledger.tool_place_m3 += placed;
        self.ledger.tool_source_spent_m3 += placed;
        self.finish_tool(SandToolKind::Pour, placed, budget_m3, returned, cells, peak)
    }

    /// Locally flatten/smooth the bed toward the brush-weighted mean. Volume is
    /// conserved (the weighted mean is preserved); the tiny f32 residual is
    /// absorbed by the heaviest cell so the ledger net stays exact.
    pub(super) fn smooth(
        &mut self,
        center: Vec2,
        radius_m: f32,
        strength: f32,
    ) -> SandToolReceipt {
        if !self.center_in_bounds(center)
            || !(radius_m.is_finite()
                && (TOOL_RADIUS_MIN_M..=TOOL_RADIUS_MAX_M).contains(&radius_m))
            || !(strength.is_finite() && strength > 0.0 && strength <= 1.0)
        {
            return self.reject_tool(SandToolKind::Flatten);
        }
        let area = self.area_m2();
        let (x0, x1, z0, z1) = self.brush_span(center, radius_m);
        let mut cells: Vec<(usize, f32)> = Vec::new();
        let mut total_w = 0.0_f32;
        let mut weighted = 0.0_f32;
        for row in z0..=z1 {
            let wz = self.cell_center_z(row);
            for column in x0..=x1 {
                let wx = self.cell_center_x(column);
                let dx = wx - center.x;
                let dz = wz - center.y;
                let r2 = (dx * dx + dz * dz) / (radius_m * radius_m);
                if r2 >= 1.0 {
                    continue;
                }
                let index = self.index(column, row);
                if self.solid[index] {
                    continue;
                }
                let w = (1.0 - r2).powi(2);
                cells.push((index, w));
                total_w += w;
                weighted += w * self.delta[index];
            }
        }
        if cells.is_empty() || total_w <= 0.0 {
            return self.reject_tool(SandToolKind::Flatten);
        }
        let mean = weighted / total_w;
        let mut net = 0.0_f64;
        let mut moved = 0.0_f64;
        let mut peak = 0.0_f32;
        let mut best = (cells[0].0, cells[0].1);
        for &(index, w) in &cells {
            if w > best.1 {
                best = (index, w);
            }
            let old = self.delta[index];
            let change = strength * w * (mean - old);
            if change == 0.0 {
                continue;
            }
            let new = old + change;
            self.delta[index] = new;
            let dv = f64::from(new - old) * area;
            net += dv;
            if dv > 0.0 {
                moved += dv;
            }
            peak = peak.max(change.abs());
        }
        // Absorb f32 rounding so the smooth keeps the ledger net unchanged.
        if net != 0.0 {
            let adjust = (net / area) as f32;
            self.delta[best.0] -= adjust;
        }
        self.ledger.tool_smooth_moved_m3 += moved;
        self.finish_tool(SandToolKind::Flatten, moved, 0.0, 0.0, cells.len() as u32, peak)
    }

    /// Raise a cohesive small sand wall along a segment from wet sand, using a
    /// counted source budget. The cross-section is rounded; every cell is
    /// clipped to `MAX_FILL_M` and the unused budget is returned.
    pub(super) fn wall_line(
        &mut self,
        from: Vec2,
        to: Vec2,
        width_m: f32,
        height_m: f32,
        wetness: f32,
        budget_m3: f64,
    ) -> SandToolReceipt {
        let clean = self.center_in_bounds(from)
            && self.center_in_bounds(to)
            && width_m.is_finite()
            && (0.04..=0.80).contains(&width_m)
            && height_m.is_finite()
            && height_m > 0.0
            && height_m <= TOOL_MAX_WALL_HEIGHT_M
            && wetness.is_finite()
            && (0.0..=1.0).contains(&wetness)
            && budget_m3.is_finite()
            && budget_m3 > 0.0;
        if !clean {
            return self.reject_budget_tool(SandToolKind::Wall, budget_m3);
        }
        let segment = to - from;
        let length = segment.length();
        if !(length.is_finite() && length >= 0.10 && length <= 3.0) {
            return self.reject_budget_tool(SandToolKind::Wall, budget_m3);
        }
        let dir = segment / length;
        let half_w = width_m * 0.5;
        let area = self.area_m2();
        let center = from.lerp(to, 0.5);
        let (x0, x1, z0, z1) = self.brush_span(center, length * 0.5 + half_w);
        let mut sum_w = 0.0_f32;
        for row in z0..=z1 {
            let wz = self.cell_center_z(row);
            for column in x0..=x1 {
                let index = self.index(column, row);
                if self.solid[index] {
                    continue;
                }
                let wx = self.cell_center_x(column);
                let wxz = Vec2::new(wx - from.x, wz - from.y);
                let along = wxz.dot(dir);
                let across = wxz.x * dir.y - wxz.y * dir.x;
                if along < 0.0 || along > length || across.abs() >= half_w {
                    continue;
                }
                let v = across / half_w;
                sum_w += (1.0 - v * v).powi(2);
            }
        }
        if sum_w <= 0.0 {
            return self.reject_budget_tool(SandToolKind::Wall, budget_m3);
        }
        let nominal = f64::from(height_m) * f64::from(sum_w) * area;
        let scale = if nominal > budget_m3 {
            (budget_m3 / nominal) as f32
        } else {
            1.0
        };
        let mut placed = 0.0_f64;
        let mut remaining = budget_m3;
        let mut cells = 0_u32;
        let mut peak = 0.0_f32;
        for row in z0..=z1 {
            let wz = self.cell_center_z(row);
            for column in x0..=x1 {
                let index = self.index(column, row);
                if self.solid[index] {
                    continue;
                }
                let wx = self.cell_center_x(column);
                let wxz = Vec2::new(wx - from.x, wz - from.y);
                let along = wxz.dot(dir);
                let across = wxz.x * dir.y - wxz.y * dir.x;
                if along < 0.0 || along > length || across.abs() >= half_w {
                    continue;
                }
                let v = across / half_w;
                let add = height_m * (1.0 - v * v).powi(2) * scale;
                let headroom = (MAX_FILL_M - self.delta[index]).max(0.0);
                let mut take = add.min(headroom).min((remaining / area) as f32);
                let mut used = f64::from(take) * area;
                if used > remaining && take > 0.0 {
                    take = f32::from_bits(take.to_bits().saturating_sub(1));
                    used = f64::from(take) * area;
                }
                if take > 0.0 && used <= remaining {
                    self.delta[index] += take;
                    self.packing[index] = self
                        .packing[index]
                        .max((0.25 + 0.45 * wetness).clamp(0.0, 1.0));
                    placed += used;
                    remaining -= used;
                    cells += 1;
                    peak = peak.max(take);
                }
            }
        }
        if placed <= 0.0 {
            return self.reject_budget_tool(SandToolKind::Wall, budget_m3);
        }
        self.packing_max = self.packing.iter().copied().fold(0.0_f32, f32::max);
        let returned = (budget_m3 - placed).max(0.0);
        self.ledger.tool_place_m3 += placed;
        self.ledger.tool_source_spent_m3 += placed;
        self.finish_tool(SandToolKind::Wall, placed, budget_m3, returned, cells, peak)
    }

    /// Brush-cut a narrow rill groove along a short segment. With
    /// `direction = None` the groove runs downhill from the full-surface
    /// gradient at `start`; otherwise the caller's direction is used. The cut
    /// volume is ledgered exactly like flow erosion (`tool_rill_m3`).
    pub(super) fn rill(
        &mut self,
        start: Vec2,
        direction: Option<Vec2>,
        length_m: f32,
        width_m: f32,
        depth_m: f32,
    ) -> SandToolReceipt {
        let shape_ok = self.center_in_bounds(start)
            && length_m.is_finite()
            && (0.10..=2.0).contains(&length_m)
            && width_m.is_finite()
            && (0.04..=0.60).contains(&width_m)
            && depth_m.is_finite()
            && depth_m > 0.0
            && depth_m <= 0.05;
        if !shape_ok {
            return self.reject_tool(SandToolKind::Rill);
        }
        let dir = match direction {
            Some(d) => {
                if !d.is_finite() || d.length() <= 1e-6 {
                    return self.reject_tool(SandToolKind::Rill);
                }
                d / d.length()
            }
            None => {
                let (gx, gz) = self.surface_gradient(start.x, start.y);
                let magnitude = (gx * gx + gz * gz).sqrt();
                if magnitude.is_finite() && magnitude > 1e-6 {
                    Vec2::new(-gx / magnitude, -gz / magnitude)
                } else {
                    Vec2::new(0.0, 1.0)
                }
            }
        };
        let end = start + dir * length_m;
        if !self.center_in_bounds(end) {
            return self.reject_tool(SandToolKind::Rill);
        }
        let half_w = width_m * 0.5;
        let area = self.area_m2();
        let center = start.lerp(end, 0.5);
        let (x0, x1, z0, z1) = self.brush_span(center, length_m * 0.5 + half_w);
        let mut removed = 0.0_f64;
        let mut cells = 0_u32;
        let mut peak = 0.0_f32;
        for row in z0..=z1 {
            let wz = self.cell_center_z(row);
            for column in x0..=x1 {
                let wx = self.cell_center_x(column);
                let rx = wx - start.x;
                let rz = wz - start.y;
                let along = rx * dir.x + rz * dir.y;
                if along < 0.0 || along > length_m {
                    continue;
                }
                let across = rx * dir.y - rz * dir.x;
                let v = across / half_w;
                if v.abs() >= 1.0 {
                    continue;
                }
                let index = self.index(column, row);
                if self.solid[index] {
                    continue;
                }
                let u = along / length_m;
                let ends = smoothstep(0.0, 0.12, u) * (1.0 - smoothstep(0.88, 1.0, u));
                let core = (1.0 - v * v).powi(2);
                let cut = depth_m * core * ends;
                let take = cut.min(self.delta[index] + MAX_CUT_M);
                if take > 0.0 {
                    self.delta[index] -= take;
                    removed += f64::from(take) * area;
                    cells += 1;
                    peak = peak.max(take);
                }
            }
        }
        if removed <= 0.0 {
            return self.reject_tool(SandToolKind::Rill);
        }
        self.ledger.tool_rill_m3 += removed;
        self.finish_tool(SandToolKind::Rill, removed, 0.0, 0.0, cells, peak)
    }

    /// Advance water-driven erosion/deposition, the angle-of-repose sweep and
    /// the Neptune bed feedback for one fixed tick.
    ///
    /// Bed changes never touch `water_depth` directly: the shallow-water volume
    /// ledger stays unchanged, while the refreshed `bed_height` makes the next
    /// solve react through the usual pressure gradient.
    pub(super) fn step_water(
        &mut self,
        grid: &mut ShallowWaterGrid,
        dt: f32,
        tick: u32,
    ) -> Result<(), String> {
        if !self.bound {
            return Err("shore bed is not bound to a Neptune grid".into());
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err("shore bed step arguments are invalid".into());
        }
        self.tick = tick;
        let cw = self.coarse_width;
        let ch = self.coarse_height;
        let per = self.per;
        let cell_area = grid.cell_size * grid.cell_size;
        let mut budgets = vec![0.0_f32; cw * ch];
        let mut directions = vec![(0.0_f32, 0.0_f32); cw * ch];
        let mut active = 0_usize;
        let mut max_shear = 0.0_f32;
        let mut max_excess = 0.0_f32;

        for cz in 0..ch {
            for cx in 0..cw {
                let index = cz * cw + cx;
                if grid.is_cell_solid(cx, cz) {
                    continue;
                }
                let h = grid.water_depth[index];
                if !h.is_finite() || h < MIN_FLOW_DEPTH_M {
                    continue;
                }
                let qx_before = if cx > 0 { grid.flux_x[index - 1] } else { 0.0 };
                let qz_before = if cz > 0 { grid.flux_z[index - cw] } else { 0.0 };
                let ux = 0.5 * (grid.flux_x[index] + qx_before) / h.max(0.04);
                let uz = 0.5 * (grid.flux_z[index] + qz_before) / h.max(0.04);
                let speed = (ux * ux + uz * uz).sqrt();
                if !speed.is_finite() || speed < MIN_FLOW_SPEED_MPS {
                    continue;
                }
                // Manning boundary shear: u*^2 = g n^2 U^2 / h^(1/3).
                let u_star_sq = GRAVITY * MANNING_N * MANNING_N * speed * speed / h.cbrt();
                let tau = WATER_DENSITY * u_star_sq;
                max_shear = max_shear.max(tau);
                let excess =
                    ((tau - TAU_CRITICAL_PA) / TAU_CRITICAL_PA).clamp(0.0, MAX_SHEAR_EXCESS);
                max_excess = max_excess.max(excess);
                if excess <= 0.0 {
                    continue;
                }
                // Meyer–Peter–Müller-like: transport scales with excess^1.5.
                let base_budget =
                    (EROSION_RATE_MPS * excess.powf(1.5) * dt).min(MAX_EROSION_PER_TICK_M);
                let budget = if self.rock_moat[index] {
                    base_budget * ROCK_MOAT_EROSION_GAIN
                } else if self.coarse_has_footprint_cut(cx, cz, per) {
                    // A footprint-scale cut keeps the reference budget so flow
                    // still washes it at the calibrated foot-scale. Only a
                    // negative delta triggers this, so rock-moat / background
                    // deposits cannot re-ignite full-strength erosion
                    // downstream.
                    base_budget
                } else {
                    base_budget * BACKGROUND_EROSION_SCALE
                };
                if budget <= 0.0 {
                    continue;
                }
                budgets[index] = budget;
                directions[index] = (ux / speed, uz / speed);
                active += 1;
            }
        }

        let mut eroded = 0.0_f64;
        let mut deposited = 0.0_f64;
        let mut rock_scour = 0.0_f64;
        for cz in 0..ch {
            for cx in 0..cw {
                let index = cz * cw + cx;
                let budget_depth = budgets[index];
                if budget_depth <= 0.0 {
                    continue;
                }
                let (dx, dz) = directions[index];
                let ax = dx.abs();
                let az = dz.abs();
                let norm = ax + az;
                if norm <= 0.0 {
                    continue;
                }
                let step_x = if dx >= 0.0 { 1_i32 } else { -1 };
                let step_z = if dz >= 0.0 { 1_i32 } else { -1 };
                let candidates = [
                    (cx as i32 + step_x, cz as i32, ax / norm),
                    (cx as i32, cz as i32 + step_z, az / norm),
                ];
                let mut valid = [(0_usize, 0.0_f32); 2];
                let mut valid_count = 0;
                let mut weight_sum = 0.0_f32;
                for (tx, tz, weight) in candidates {
                    if weight <= 0.0 || tx < 0 || tz < 0 || tx >= cw as i32 || tz >= ch as i32 {
                        continue;
                    }
                    let tx = tx as usize;
                    let tz = tz as usize;
                    if grid.is_cell_solid(tx, tz) {
                        continue;
                    }
                    valid[valid_count] = (tz * cw + tx, weight);
                    valid_count += 1;
                    weight_sum += weight;
                }
                if valid_count == 0 || weight_sum <= 0.0 {
                    // Nowhere legal to put the eroded sand: leave the bed alone
                    // so the volume budget cannot leak.
                    continue;
                }
                let mut headroom = 0.0_f64;
                for &(target, _) in &valid[..valid_count] {
                    headroom += self.coarse_headroom_m3(target % cw, target / cw, per);
                }
                let target_volume = (f64::from(budget_depth) * f64::from(cell_area)).min(headroom);
                if target_volume <= 0.0 {
                    continue;
                }
                let (eroded_cell, local_deposited) = self.erode_coarse(cx, cz, target_volume, per);
                if eroded_cell <= 0.0 {
                    continue;
                }
                eroded += eroded_cell;
                deposited += local_deposited;
                if self.rock_moat[index] {
                    rock_scour += eroded_cell - local_deposited;
                }
                let outflow = eroded_cell - local_deposited;
                if outflow <= 0.0 {
                    continue;
                }
                for &(target, weight) in &valid[..valid_count] {
                    let share = outflow * f64::from(weight / weight_sum);
                    deposited += self.deposit_coarse(target % cw, target / cw, share, per);
                }
            }
        }

        let avalanche_moved = self.avalanche_sweep(AVALANCHE_TAN);
        self.ledger.flow_eroded_m3 += eroded;
        self.ledger.flow_deposited_m3 += deposited;
        self.ledger.rock_scour_eroded_m3 += rock_scour;
        if eroded > 0.0 || deposited > 0.0 || avalanche_moved > 0.0 {
            self.ledger.flow_ticks += 1;
            self.revision = self.revision.wrapping_add(1);
        }
        self.transport_active_cells = active;
        self.max_shear_pa = self.max_shear_pa.max(max_shear);
        self.max_shear_excess = self.max_shear_excess.max(max_excess);
        // Refresh the coarse Neptune bed so the next solve sees the same field
        // the renderer draws. Solid rock cells are left untouched.
        for cz in 0..ch {
            for cx in 0..cw {
                if grid.is_cell_solid(cx, cz) {
                    continue;
                }
                let index = cz * cw + cx;
                let point = grid.cell_world_center(cx, cz);
                grid.bed_height[index] =
                    self.grid_base_bed[index] + self.sample_delta(point.x, point.y);
            }
        }
        Ok(())
    }

    /// True when a dense subcell of this coarse cell carries a footprint-scale
    /// cut (negative delta deeper than 2.5 mm). Named cuts get the reference
    /// erosion budget; background and rock-moat deposits (positive delta) do
    /// not re-trigger it.
    fn coarse_has_footprint_cut(&self, cx: usize, cz: usize, per: usize) -> bool {
        for bz in 0..per {
            for bx in 0..per {
                let index = self.index(cx * per + bx, cz * per + bz);
                if self.delta[index] < -FOOTPRINT_CUT_EROSION_THRESHOLD_M {
                    return true;
                }
            }
        }
        false
    }

    /// Move up to `budget_m3` of sand inside one coarse cell. First sand from
    /// local highs (positive delta) fills local lows (negative delta) — this is
    /// the real, volume-conserving washout of a boot cut. Only the material
    /// that no local low can take (plus uniform base-bed erosion once the
    /// anomaly is gone) leaves the cell. Returns `(eroded, deposited_local)`.
    fn erode_coarse(&mut self, cx: usize, cz: usize, budget_m3: f64, per: usize) -> (f64, f64) {
        let mut cells = [0_usize; 16];
        let mut count = 0_usize;
        for bz in 0..per {
            for bx in 0..per {
                let index = self.index(cx * per + bx, cz * per + bz);
                if self.subcell_solid(index) {
                    continue;
                }
                cells[count] = index;
                count += 1;
            }
        }
        if count == 0 {
            return (0.0, 0.0);
        }
        let area_cell = f64::from(self.cell).powi(2);
        let mut eroded = 0.0_f64;
        let mut local_deposited = 0.0_f64;
        let mut budget = budget_m3;

        // 1. Local smoothing: move material from raised rim to adjacent cut.
        let mut positive = 0.0_f32;
        let mut negative = 0.0_f32;
        for &index in &cells[..count] {
            let d = self.delta[index];
            if d > 0.0 {
                positive += d;
            } else if d < 0.0 {
                negative -= d;
            }
        }
        let positive_volume = f64::from(positive) * area_cell;
        let negative_volume = f64::from(negative) * area_cell;
        if budget > 0.0 && positive_volume > 0.0 && negative_volume > 0.0 {
            let moved = positive_volume.min(negative_volume).min(budget);
            let positive_scale = (moved / positive_volume) as f32;
            let negative_scale = (moved / negative_volume) as f32;
            for &index in &cells[..count] {
                let d = self.delta[index];
                if d > 0.0 {
                    self.delta[index] = d - d * positive_scale;
                } else if d < 0.0 {
                    self.delta[index] = d + (-d) * negative_scale;
                }
            }
            eroded += moved;
            local_deposited += moved;
            budget -= moved;
        }

        // 2. Erode whatever raised material is left (the rim offcut).
        if budget > 0.0 {
            let mut raised = 0.0_f32;
            for &index in &cells[..count] {
                raised += self.delta[index].max(0.0);
            }
            let raised_volume = f64::from(raised) * area_cell;
            if raised_volume > 0.0 {
                let moved = raised_volume.min(budget);
                let scale = (moved / raised_volume) as f32;
                for &index in &cells[..count] {
                    let d = self.delta[index];
                    if d > 0.0 {
                        self.delta[index] = d - d * scale;
                    }
                }
                eroded += moved;
                budget -= moved;
            }
        }

        // 3. The undisturbed base bed can also be lowered, down to the floor.
        if budget > 0.0 {
            let extra = (budget / (count as f64 * area_cell)) as f32;
            if extra > 0.0 && extra.is_finite() {
                for &index in &cells[..count] {
                    let floor = -MAX_CUT_M;
                    let take = extra.min((self.delta[index] - floor).max(0.0));
                    self.delta[index] -= take;
                    eroded += f64::from(take) * area_cell;
                }
            }
        }
        (eroded, local_deposited)
    }

    fn coarse_headroom_m3(&self, cx: usize, cz: usize, per: usize) -> f64 {
        let area_cell = f64::from(self.cell).powi(2);
        let mut headroom = 0.0_f64;
        for bz in 0..per {
            for bx in 0..per {
                let index = self.index(cx * per + bx, cz * per + bz);
                if !self.subcell_solid(index) {
                    headroom += f64::from((MAX_FILL_M - self.delta[index]).max(0.0)) * area_cell;
                }
            }
        }
        headroom
    }

    /// Deposit `volume_m3` evenly over the non-solid subcells of a coarse cell.
    /// Returns the volume actually stored (never more than the headroom).
    fn deposit_coarse(&mut self, cx: usize, cz: usize, volume_m3: f64, per: usize) -> f64 {
        if volume_m3 <= 0.0 {
            return 0.0;
        }
        let mut cells = [0_usize; 16];
        let mut count = 0_usize;
        for bz in 0..per {
            for bx in 0..per {
                let index = self.index(cx * per + bx, cz * per + bz);
                if self.subcell_solid(index) {
                    continue;
                }
                cells[count] = index;
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        let area_cell = f64::from(self.cell).powi(2);
        let add = (volume_m3 / (count as f64 * area_cell)) as f32;
        if !(add.is_finite() && add > 0.0) {
            return 0.0;
        }
        let mut stored = 0.0_f64;
        for slot in 0..count {
            let index = cells[slot];
            let space = (MAX_FILL_M - self.delta[index]).max(0.0);
            let value = add.min(space);
            self.delta[index] += value;
            stored += f64::from(value) * area_cell;
        }
        stored
    }

    /// One angle-of-repose sweep over 4-neighbour pairs. `tan_repose` is the
    /// tangent of the dry material's repose angle. Pair transfers conserve
    /// volume exactly and are bounded to a quarter of the excess per tick.
    pub(super) fn avalanche_sweep(&mut self, tan_repose: f32) -> f64 {
        if !(tan_repose.is_finite() && tan_repose > 0.0) {
            return 0.0;
        }
        let limit = tan_repose * self.cell;
        let mut moved = 0.0_f64;
        let area = f64::from(self.cell).powi(2);
        for row in 0..self.height {
            for column in 0..self.width {
                let i = self.index(column, row);
                if self.solid[i] {
                    continue;
                }
                let neighbours = [
                    if column + 1 < self.width {
                        Some(i + 1)
                    } else {
                        None
                    },
                    if row + 1 < self.height {
                        Some(i + self.width)
                    } else {
                        None
                    },
                ];
                for j in neighbours {
                    let Some(j) = j else { continue };
                    if self.solid[j] {
                        continue;
                    }
                    let height_i = self.base[i] + self.delta[i];
                    let height_j = self.base[j] + self.delta[j];
                    let difference = height_i - height_j;
                    let excess = difference.abs() - limit;
                    if excess <= 0.0 {
                        continue;
                    }
                    let transfer = (excess * AVALANCHE_RELAX).min(difference.abs() * 0.5);
                    if transfer <= 0.0 {
                        continue;
                    }
                    if difference > 0.0 {
                        self.delta[i] -= transfer;
                        self.delta[j] += transfer;
                    } else {
                        self.delta[j] -= transfer;
                        self.delta[i] += transfer;
                    }
                    moved += f64::from(transfer) * area;
                }
            }
        }
        self.ledger.avalanche_moved_m3 += moved;
        moved
    }

    /// Restore `grid.bed_height` to the untouched base bed. Used by the
    /// capture harness's read-only mode: the bed field still erodes, avalanches
    /// and renders, but the live Neptune solve does not see the edits. Verify
    /// and the live study keep the default feedback path.
    pub(super) fn restore_grid_bed_to_base(&self, grid: &mut ShallowWaterGrid) {
        if self.bound && grid.bed_height.len() == self.grid_base_bed.len() {
            grid.bed_height.copy_from_slice(&self.grid_base_bed);
        }
    }

    /// Restore `grid.bed_height` from the immutable base plus the current
    /// bilinear delta (used by `step_water`, exposed for checkpoint-free tests).
    pub(super) fn sync_grid_bed(&self, grid: &mut ShallowWaterGrid) {
        if !self.bound {
            return;
        }
        for cz in 0..grid.height {
            for cx in 0..grid.width {
                if grid.is_cell_solid(cx, cz) {
                    continue;
                }
                let index = cz * grid.width + cx;
                let point = grid.cell_world_center(cx, cz);
                grid.bed_height[index] =
                    self.grid_base_bed[index] + self.sample_delta(point.x, point.y);
            }
        }
    }
}

/// Signed-distance-like measure to the asymmetric boot sole outline; negative
/// inside the print. The union of a wide toe ellipse and a narrower heel
/// ellipse is the boot shape; left/right offsets are applied by the caller.
fn boot_signed_distance(along: f32, across: f32) -> f32 {
    let fore_u = (along - 0.045) / 0.105;
    let fore_v = across / 0.068;
    let fore = ((fore_u * fore_u + fore_v * fore_v).sqrt() - 1.0) * 0.068;
    let heel_u = (along + 0.085) / 0.065;
    let heel_v = across / 0.047;
    let heel = ((heel_u * heel_u + heel_v * heel_v).sqrt() - 1.0) * 0.047;
    fore.min(heel)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 120;
    const H: usize = 80;

    fn bed() -> ShoreBed {
        ShoreBed::new_for_shore(|x, z| super::super::rocky_shore_sim::bed_height(x, z))
            .expect("shore bed fixture")
    }

    fn fixture_grid() -> ShallowWaterGrid {
        let mut grid = ShallowWaterGrid::new(W, H, 0.4, Vec2::new(-24.0, -24.0), 0.0);
        for row in 0..H {
            for column in 0..W {
                let p = grid.cell_world_center(column, row);
                grid.bed_height[row * W + column] =
                    super::super::rocky_shore_sim::bed_height(p.x, p.y);
                grid.water_depth[row * W + column] = 0.0;
            }
        }
        grid
    }

    fn wet_bed_stamp(bed: &mut ShoreBed, center: Vec2, wetness: f32) -> FootStampStats {
        let foot = FootPlacement {
            center,
            heading: Vec2::new(1.0, 0.0),
            wetness,
            left: false,
            tick: 1,
        };
        bed.stamp_foot(&foot)
    }

    #[test]
    fn zero_delta_reproduces_the_untouched_bed() {
        let bed = bed();
        assert_eq!(bed.width(), 480);
        assert_eq!(bed.height(), 320);
        assert_eq!(bed.cell_size(), 0.10);
        for &(x, z) in &[
            (0.0_f32, 0.0_f32),
            (-23.8, -23.8),
            (1.23, 2.71),
            (23.99, 7.99),
        ] {
            assert_eq!(bed.sample_delta(x, z), 0.0);
            assert_eq!(bed.sample_surface(x, z), bed.sample_surface(x, z));
        }
        assert_eq!(bed.sample_delta(1000.0, 1000.0), 0.0);
        assert_eq!(bed.integrated_volume_m3(), 0.0);
        assert_eq!(bed.closure_error_m3(), 0.0);
        assert_eq!(bed.tick(), 0);
        assert_eq!(bed.revision(), 0);
        assert_eq!(bed.footprint_count(), 0);
        bed.validate().expect("fresh shore bed is valid");
    }

    #[test]
    fn rejects_invalid_dimensions_and_base_values() {
        assert!(ShoreBed::new(1, 4, 0.1, Vec2::ZERO, |_, _| 0.0).is_err());
        assert!(ShoreBed::new(4, 4, 0.0, Vec2::ZERO, |_, _| 0.0).is_err());
        assert!(ShoreBed::new(4, 4, f32::NAN, Vec2::ZERO, |_, _| 0.0).is_err());
        assert!(ShoreBed::new(4, 4, 0.1, Vec2::splat(f32::INFINITY), |_, _| 0.0).is_err());
        assert!(ShoreBed::new(4, 4, 0.1, Vec2::ZERO, |_, _| f32::NAN).is_err());
    }

    #[test]
    fn boot_stamp_cuts_rims_and_balances_volume() {
        let mut bed = bed();
        // A cell centre so the discrete sample lands on the deepest part.
        let center = Vec2::new(-2.0 + 0.05, 2.0 + 0.05);
        let result = wet_bed_stamp(&mut bed, center, 0.95);
        assert!(result.applied);
        assert!(
            result.cut_depth_m >= 0.010 && result.cut_depth_m <= 0.030,
            "cut {} mm",
            result.cut_depth_m * 1000.0
        );
        assert!(
            result.rim_height_m >= 0.002 && result.rim_height_m <= 0.008,
            "rim {} mm",
            result.rim_height_m * 1000.0
        );
        let (lo, hi) = bed.delta_min_max();
        assert!(lo < -0.010, "cut should be present in the field: {lo}");
        assert!(hi > 0.002, "rim should be present in the field: {hi}");
        assert!(lo >= -MAX_CUT_M && hi <= MAX_FILL_M);
        assert!(bed.delta().iter().all(|d| d.is_finite()));
        assert!(bed.packing().iter().all(|p| (0.0..=1.0).contains(p)));
        assert!(bed.packing_max() > 0.0);
        bed.validate().expect("stamped bed is valid");

        // Cut volume, rim volume and the stored field all close on each other.
        let cut = result.cut_volume_m3;
        let rim = result.rim_volume_m3;
        assert!(cut > 0.0 && rim > 0.0);
        assert!(
            (cut - rim).abs() / cut.max(1e-12) <= 0.005,
            "cut {cut} vs rim {rim}"
        );
        let integral = bed.integrated_volume_m3();
        assert!(
            integral.abs() / cut <= 0.005,
            "stored field net {integral} vs cut {cut}"
        );
        assert!(bed.closure_error_m3().abs() <= 0.005 * cut);
        assert_eq!(bed.footprint_count(), 1);
        assert_eq!(bed.tick(), 1);

        // The outline is asymmetric: wide forefoot, narrower heel.
        assert!(boot_signed_distance(0.045, 0.060) < 0.0);
        assert!(boot_signed_distance(-0.085, 0.060) > 0.0);

        let snap = bed.snapshot();
        let mut restored = ShoreBed::new_for_shore(super::super::rocky_shore_sim::bed_height)
            .expect("snapshot fixture");
        restored.restore(snap.clone()).expect("snapshot restores");
        assert_eq!(restored.state_hash(), bed.state_hash());
        assert_eq!(restored.snapshot(), snap);
    }

    #[test]
    fn dry_stamp_is_shallower_and_repeat_boots_respect_bounds() {
        let mut dry = bed();
        let mut wet = bed();
        let center = Vec2::new(-2.05, 2.05);
        let d = wet_bed_stamp(&mut dry, center, 0.0);
        let w = wet_bed_stamp(&mut wet, center, 1.0);
        assert!(d.applied && w.applied);
        assert!(d.cut_depth_m < w.cut_depth_m);
        assert!(d.cut_depth_m >= 0.010 && d.cut_depth_m <= 0.030);
        assert!(w.cut_depth_m <= 0.030);

        // Repeated boots on the same spot never leave the documented bounds
        // and never make a negative "depth" (water stays >= 0 in the fixture).
        for _ in 0..40 {
            let _ = wet_bed_stamp(&mut wet, center, 1.0);
        }
        wet.validate().expect("repeated boots keep bounds");
        let (lo, _) = wet.delta_min_max();
        assert!(lo >= -MAX_CUT_M - 1e-5);
        assert!(wet.footprint_count() >= 2 && wet.footprint_count() <= 41);
    }

    #[test]
    fn quiet_fixture_keeps_footprints_for_sixty_seconds() {
        let mut bed = bed();
        let mut grid = fixture_grid();
        bed.bind_grid(&grid).expect("bind");
        let center = Vec2::new(-2.05, 2.05);
        let before = wet_bed_stamp(&mut bed, center, 0.8);
        assert!(before.applied);
        let cut_before = -bed.sample_delta(center.x, center.y);
        assert!(cut_before > 0.0);

        // 60 s at 60 Hz with no water: nothing should touch the field.
        for i in 1..=3600_u32 {
            bed.step_water(&mut grid, 1.0 / 60.0, i)
                .expect("quiet step");
        }
        let cut_after = -bed.sample_delta(center.x, center.y);
        assert!(
            cut_after / cut_before >= 0.70,
            "quiet persistence {cut_after} vs {cut_before}"
        );
        assert_eq!(bed.ledger().flow_eroded_m3, 0.0);
        assert_eq!(bed.ledger().flow_deposited_m3, 0.0);
        assert_eq!(bed.ledger().avalanche_moved_m3, 0.0);
        bed.validate().expect("quiet bed stays valid");
    }

    fn flow_grid() -> ShallowWaterGrid {
        let mut grid = fixture_grid();
        // A shallow, fast sheet crossing the footprint. The bed step samples
        // depth + flux exactly as contact memory does.
        for row in 0..H {
            for column in 0..W {
                let p = grid.cell_world_center(column, row);
                if p.y > 1.0 && p.y < 3.5 {
                    let i = row * W + column;
                    grid.water_depth[i] = 0.12;
                    // A stronger controlled sheet exercises the washout law;
                    // the calm background stays quiet at this same rate.
                    grid.flux_x[i] = 0.70;
                }
            }
        }
        grid
    }

    #[test]
    fn flow_washes_the_footprint_and_closes_the_volume_ledger() {
        let mut bed = bed();
        let mut grid = flow_grid();
        bed.bind_grid(&grid).expect("bind");
        let center = Vec2::new(-2.05, 2.05);
        let _ = wet_bed_stamp(&mut bed, center, 0.9);
        let cut_before = -bed.sample_delta(center.x, center.y);
        let water_before: f64 = grid.water_depth.iter().map(|&d| f64::from(d)).sum();
        assert!(cut_before > 0.010);

        let mut saw_erosion = false;
        for tick in 1..=480_u32 {
            bed.step_water(&mut grid, 1.0 / 60.0, tick)
                .expect("flow step");
            saw_erosion |= bed.ledger().flow_eroded_m3 > 0.0;
        }
        assert!(saw_erosion, "flow fixture never transported bed material");
        let cut_after = -bed.sample_delta(center.x, center.y);
        assert!(
            cut_after < cut_before * 0.97,
            "water should begin washing the print within 8 s: {cut_after} vs {cut_before}"
        );
        let water_after: f64 = grid.water_depth.iter().map(|&d| f64::from(d)).sum();
        assert_eq!(
            water_before, water_after,
            "bed edits must not touch water_depth"
        );
        let ledger = bed.ledger();
        assert!(ledger.flow_eroded_m3 > 0.0);
        assert!(
            (ledger.flow_eroded_m3 - ledger.flow_deposited_m3).abs()
                <= 1e-9 + 1e-6 * ledger.flow_eroded_m3
        );
        let closure = bed.closure_error_m3();
        assert!(
            closure.abs() <= 1e-6 + 1e-3 * ledger.flow_eroded_m3.max(ledger.stamp_cut_m3),
            "closure {closure}"
        );
        bed.validate().expect("flow bed stays bounded");
    }

    #[test]
    fn long_flow_sweep_does_not_run_away_or_produce_nan() {
        let mut bed = bed();
        let mut grid = flow_grid();
        bed.bind_grid(&grid).expect("bind");
        let _ = wet_bed_stamp(&mut bed, Vec2::new(-2.05, 2.05), 0.9);
        for tick in 1..=1200_u32 {
            bed.step_water(&mut grid, 1.0 / 60.0, tick)
                .expect("sweep step");
            if tick % 60 == 0 {
                assert!(bed.delta().iter().all(|d| d.is_finite()));
                assert!(bed.validate().is_ok());
            }
        }
        let (lo, hi) = bed.delta_min_max();
        assert!(lo >= -MAX_CUT_M - 1e-5 && hi <= MAX_FILL_M + 1e-5);
        let ledger = bed.ledger();
        assert!(ledger.flow_eroded_m3 > 0.0);
        assert!(
            ledger.flow_eroded_m3 <= 1200.0 * 0.04 * 9600.0 * 1e-3,
            "unexpected gross erosion volume {}",
            ledger.flow_eroded_m3
        );
        let closure = bed.closure_error_m3();
        assert!(
            closure.abs() <= 1e-5 + 1e-3 * ledger.flow_eroded_m3.max(ledger.stamp_cut_m3),
            "closure {closure}"
        );
        bed.validate().expect("after 1200 ticks the bed is valid");
    }

    #[test]
    fn solid_rock_cell_never_loses_bed_height() {
        let mut grid = fixture_grid();
        let block_cx = W / 2 - 1;
        let block_cz = ((2.2 - grid.origin_xz.y) / grid.cell_size) as usize - 1;
        {
            let obstacles = grid.enable_obstacles();
            // A 3 x 3 solid cell block inside the flowing strip.
            for dz in 0..3 {
                for dx in 0..3 {
                    obstacles.set_cell(block_cx + dx, block_cz + dz, true, 1.0, Vec2::ZERO);
                }
            }
        }
        let mut bed = bed();
        bed.bind_grid(&grid).expect("bind");
        let solid_mask = bed.is_solid().to_vec();
        assert!(solid_mask.iter().any(|&s| s));
        // Give the surrounding non-solid bed a known height delta so erosion
        // has something to do.
        let _ = wet_bed_stamp(&mut bed, Vec2::new(-2.05, 2.05), 0.9);
        let solid_before: Vec<f32> = bed
            .delta()
            .iter()
            .zip(&solid_mask)
            .filter(|(_, s)| **s)
            .map(|(d, _)| *d)
            .collect();
        assert!(solid_before.iter().all(|&d| d == 0.0));
        for row in 0..H {
            for column in 0..W {
                let p = grid.cell_world_center(column, row);
                if p.y > 1.0 && p.y < 3.5 && !grid.is_cell_solid(column, row) {
                    let i = row * W + column;
                    grid.water_depth[i] = 0.12;
                    // A stronger controlled sheet exercises the washout law;
                    // the calm background stays quiet at this same rate.
                    grid.flux_x[i] = 0.70;
                }
            }
        }
        for tick in 1..=600_u32 {
            bed.step_water(&mut grid, 1.0 / 60.0, tick)
                .expect("rock flow step");
        }
        assert!(bed.ledger().flow_eroded_m3 > 0.0);
        for (index, &solid) in solid_mask.iter().enumerate() {
            if solid {
                assert_eq!(bed.delta()[index], 0.0, "solid cell {index} was edited");
            }
        }
        // Grid bed under a solid cell is never rewritten either.
        for row in 0..H {
            for column in 0..W {
                if grid.is_cell_solid(column, row) {
                    let point = grid.cell_world_center(column, row);
                    assert_eq!(
                        grid.bed_height[row * W + column],
                        super::super::rocky_shore_sim::bed_height(point.x, point.y)
                    );
                }
            }
        }
        assert!(bed.rock_moat_cells() > 0);
        assert!(bed.rock_scour_eroded_m3() >= 0.0);
        bed.validate().expect("rock flow bed is valid");
    }

    #[test]
    fn avalanche_moves_a_tall_pile_downhill_conserving_volume() {
        let mut bed = bed();
        let center = Vec2::new(0.05, 2.05);
        let cx = ((center.x - bed.origin.x) / bed.cell) as usize;
        let cz = ((center.y - bed.origin.y) / bed.cell) as usize;
        let i = bed.index(cx, cz);
        bed.delta[i] = MAX_FILL_M;
        bed.delta[i + bed.width] = -0.04;
        let before_low = bed.delta[i + bed.width];
        let before = bed.integrated_volume_m3();
        let before_peak = bed.delta[i];
        let mut moved = 0.0;
        for _ in 0..30 {
            moved += bed.avalanche_sweep(AVALANCHE_TAN);
        }
        assert!(moved > 0.0, "tall pile should slump");
        assert!(bed.delta[i] < before_peak);
        assert!((bed.integrated_volume_m3() - before).abs() < 1e-6);
        // Material moved into the downhill neighbour (it is less of a pit).
        assert!(bed.delta[i + bed.width] > before_low);
        bed.validate().expect("slumped bed is valid");
    }

    #[test]
    fn identical_runs_are_deterministic_and_snapshots_match() {
        fn run() -> (ShoreBed, ShallowWaterGrid) {
            let mut bed = bed();
            let mut grid = flow_grid();
            bed.bind_grid(&grid).expect("bind");
            for k in 0..4 {
                let foot = FootPlacement {
                    center: Vec2::new(-3.0 + k as f32 * 0.55, 2.05),
                    heading: Vec2::new(1.0, 0.0),
                    wetness: 0.8,
                    left: k % 2 == 0,
                    tick: k as u32,
                };
                bed.stamp_foot(&foot);
            }
            for tick in 1..=180_u32 {
                bed.step_water(&mut grid, 1.0 / 60.0, tick).expect("step");
            }
            (bed, grid)
        }
        let (a, ga) = run();
        let (b, gb) = run();
        assert_eq!(a.state_hash(), b.state_hash());
        assert_eq!(a.state_hash_hex(), b.state_hash_hex());
        assert_eq!(a.snapshot(), b.snapshot());
        assert_eq!(a.ledger(), b.ledger());
        assert_eq!(ga.bed_height, gb.bed_height);
        assert!(a.delta().iter().all(|d| d.is_finite()));

        let snapshot = a.snapshot();
        let mut restored = ShoreBed::new_for_shore(super::super::rocky_shore_sim::bed_height)
            .expect("restore fixture");
        restored.restore(snapshot.clone()).expect("restore");
        assert_eq!(restored.state_hash(), a.state_hash());
        // Snapshot dims must match.
        let mut other = ShoreBed::new(8, 8, 0.1, Vec2::ZERO, |_, _| 0.0).unwrap();
        assert!(other.restore(snapshot).is_err());
    }

    #[test]
    fn grid_bed_feedback_matches_the_dense_field() {
        let mut bed = bed();
        let mut grid = fixture_grid();
        bed.bind_grid(&grid).expect("bind");
        let center = Vec2::new(-2.2, 2.2);
        let _ = wet_bed_stamp(&mut bed, center, 0.9);
        bed.sync_grid_bed(&mut grid);
        let column = ((center.x - grid.origin_xz.x) / grid.cell_size) as usize;
        let row = ((center.y - grid.origin_xz.y) / grid.cell_size) as usize;
        let index = row * W + column;
        let expected = bed.sample_delta(
            grid.cell_world_center(column, row).x,
            grid.cell_world_center(column, row).y,
        );
        assert!(
            (grid.bed_height[index]
                - (super::super::rocky_shore_sim::bed_height(
                    grid.cell_world_center(column, row).x,
                    grid.cell_world_center(column, row).y,
                ) + expected))
                .abs()
                < 1e-6
        );
        assert!(expected < 0.0, "grid bed should see the cut");
    }

    #[test]
    fn dig_cuts_a_bounded_bowl_and_ledger_closes() {
        let mut bed = bed();
        let center = Vec2::new(-2.0, 2.0);
        let before = bed.integrated_volume_m3();
        let r = bed.dig(center, 0.35, 0.03);
        assert!(r.applied);
        assert_eq!(r.kind, Some(SandToolKind::Dig));
        assert!(r.volume_m3 > 0.0);
        assert!(r.peak_change_m <= 0.03 + 1e-6);
        assert!(r.peak_change_m >= 0.02);
        assert!(bed.sample_delta(center.x, center.y) < -0.02);
        assert!(bed.integrated_volume_m3() < before);
        assert!((before - bed.integrated_volume_m3() - r.volume_m3).abs() < 1e-8);
        let ledger = bed.ledger();
        assert!((ledger.tool_dig_m3 - r.volume_m3).abs() < 1e-9);
        assert_eq!(ledger.tool_operations, 1);
        assert!(bed.closure_error_m3().abs() < 1e-7);
        assert!(bed.validate().is_ok());

        // Repeated digging can never cross the bed floor.
        for _ in 0..20 {
            let _ = bed.dig(center, 0.35, 0.03);
        }
        let (lo, _) = bed.delta_min_max();
        assert!(lo >= -MAX_CUT_M - 1e-5);
        assert!(bed.validate().is_ok());
        assert!(bed.closure_error_m3().abs() < 1e-6);
    }

    #[test]
    fn pour_heap_never_exceeds_its_counted_source_budget() {
        let mut bed = bed();
        let center = Vec2::new(-2.0, 2.0);
        let budget = 0.0008_f64;
        let r = bed.pour_heap(center, 0.40, 0.05, budget);
        assert!(r.applied);
        assert_eq!(r.kind, Some(SandToolKind::Pour));
        assert!(r.volume_m3 > 0.0 && r.volume_m3 <= budget + 1e-12);
        assert!((r.source_budget_m3 - budget).abs() < 1e-12);
        assert!((r.returned_m3 - (budget - r.volume_m3)).abs() < 1e-12);
        assert!((r.source_budget_m3 - r.volume_m3 - r.returned_m3).abs() < 1e-12);
        assert!(bed.sample_delta(center.x, center.y) > 0.0);
        assert!(bed.closure_error_m3().abs() < 1e-7);
        let l = bed.ledger();
        assert!((l.tool_place_m3 - r.volume_m3).abs() < 1e-9);
        assert!((l.tool_source_spent_m3 - r.volume_m3).abs() < 1e-9);
        assert!(bed.validate().is_ok());

        // A budget smaller than the nominal mound still bounds the deposit.
        let mut bed2 = ShoreBed::new_for_shore(super::super::rocky_shore_sim::bed_height)
            .expect("second pour fixture");
        let r2 = bed2.pour_heap(center, 0.40, 0.05, 0.0002);
        assert!(r2.applied && r2.volume_m3 <= 0.0002 + 1e-12);
        assert!(r2.returned_m3 >= 0.0);
        assert!(bed2.validate().is_ok());
    }

    #[test]
    fn smooth_conserves_volume_and_reduces_the_peak() {
        let mut bed = bed();
        let center = Vec2::new(-2.0, 2.0);
        let _ = bed.pour_heap(center, 0.35, 0.05, 0.0012);
        let before = bed.integrated_volume_m3();
        let (_, peak_before) = bed.delta_min_max();
        let r = bed.smooth(center, 0.35, 0.8);
        assert!(r.applied);
        assert_eq!(r.kind, Some(SandToolKind::Flatten));
        assert!(r.volume_m3 > 0.0);
        let after = bed.integrated_volume_m3();
        assert!((after - before).abs() < 1e-8, "smooth net {after} vs {before}");
        let (_, peak_after) = bed.delta_min_max();
        assert!(peak_after < peak_before);
        assert!(bed.ledger().tool_smooth_moved_m3 > 0.0);
        assert!(bed.closure_error_m3().abs() < 1e-7);
        assert!(bed.validate().is_ok());
    }

    #[test]
    fn wall_line_is_bounded_and_closed_against_its_source_budget() {
        let mut bed = bed();
        let budget = 0.0012_f64;
        let from = Vec2::new(-2.4, 2.0);
        let to = Vec2::new(-1.2, 2.2);
        let r = bed.wall_line(from, to, 0.16, 0.05, 0.8, budget);
        assert!(r.applied);
        assert_eq!(r.kind, Some(SandToolKind::Wall));
        assert!(r.volume_m3 > 0.0 && r.volume_m3 <= budget + 1e-12);
        assert!((r.source_budget_m3 - r.volume_m3 - r.returned_m3).abs() < 1e-12);
        assert!(r.peak_change_m <= 0.05 + 1e-5);
        let (_, hi) = bed.delta_min_max();
        assert!(hi <= MAX_FILL_M + 1e-6 && hi > 0.01);
        assert!(bed.closure_error_m3().abs() < 1e-7);
        assert!(bed.validate().is_ok());
        assert!(bed.packing_max() > 0.0);

        let snap = bed.snapshot();
        let bad = bed.wall_line(from, to, 0.0, 0.05, 0.8, budget);
        assert!(!bad.applied);
        assert_eq!(bed.snapshot(), snap);
    }

    #[test]
    fn rill_runs_downhill_and_ledgers_its_cut_volume() {
        let mut bed = bed();
        let start = Vec2::new(0.5, 2.6);
        let (gx, gz) = bed.surface_gradient(start.x, start.y);
        let gradient = (gx * gx + gz * gz).sqrt();
        assert!(gradient > 1e-4);
        let downhill = Vec2::new(-gx / gradient, -gz / gradient);
        assert!(downhill.y < -0.5, "expected a seaward downhill: {downhill:?}");
        let before = bed.integrated_volume_m3();
        let r = bed.rill(start, None, 0.6, 0.14, 0.02);
        assert!(r.applied);
        assert_eq!(r.kind, Some(SandToolKind::Rill));
        assert!(r.volume_m3 > 0.0);
        assert!((bed.integrated_volume_m3() - before + r.volume_m3).abs() < 1e-8);
        assert!((bed.ledger().tool_rill_m3 - r.volume_m3).abs() < 1e-9);
        assert!(bed.closure_error_m3().abs() < 1e-7);
        let probe = start + downhill * 0.30;
        assert!(bed.sample_delta(probe.x, probe.y) < -0.001);
        let uphill = start - downhill * 0.30;
        assert!(bed.sample_delta(uphill.x, uphill.y) > -0.001);
        bed.validate().expect("rill bed is valid");

        // An explicit direction is honoured.
        let mut bed2 = ShoreBed::new_for_shore(super::super::rocky_shore_sim::bed_height)
            .expect("second rill fixture");
        let r2 = bed2.rill(Vec2::new(-2.0, 2.0), Some(Vec2::new(1.0, 0.0)), 0.5, 0.12, 0.015);
        assert!(r2.applied);
        assert!(bed2.sample_delta(-1.7, 2.0) < -0.001);
    }

    #[test]
    fn invalid_tool_arguments_are_rejected_without_mutation() {
        let mut bed = bed();
        let snap = bed.snapshot();
        let cases = [
            bed.dig(Vec2::new(f32::NAN, 0.0), 0.3, 0.02),
            bed.dig(Vec2::new(99.0, 0.0), 0.3, 0.02),
            bed.dig(Vec2::new(0.0, 0.0), -1.0, 0.02),
            bed.dig(Vec2::new(0.0, 0.0), 0.3, f32::NAN),
            bed.pour_heap(Vec2::new(0.0, 0.0), 0.3, 0.02, f64::NAN),
            bed.pour_heap(Vec2::new(0.0, 0.0), 0.3, 0.02, -1.0),
            bed.wall_line(Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), 0.0, 0.03, 0.5, 0.001),
            bed.rill(Vec2::new(0.0, 0.0), Some(Vec2::ZERO), 0.5, 0.1, 0.02),
            bed.rill(Vec2::new(0.0, 0.0), None, 100.0, 0.1, 0.02),
        ];
        for r in cases {
            assert!(!r.applied);
        }
        assert_eq!(bed.snapshot(), snap);
        assert_eq!(bed.ledger().tool_operations, 0);
        assert_eq!(bed.last_tool(), SandToolReceipt::default());
    }

    #[test]
    fn sand_tools_are_deterministic_and_snapshot_round_trips() {
        fn run() -> ShoreBed {
            let mut b = bed();
            let c = Vec2::new(-2.0, 2.0);
            let dig = b.dig(c, 0.3, 0.02);
            let _ = b.pour_heap(c, 0.3, 0.04, dig.volume_m3);
            let _ = b.smooth(c, 0.35, 0.5);
            let _ = b.wall_line(
                Vec2::new(-2.4, 2.0),
                Vec2::new(-1.2, 2.2),
                0.14,
                0.04,
                0.6,
                0.001,
            );
            let _ = b.rill(Vec2::new(0.4, 2.2), None, 0.5, 0.12, 0.02);
            b
        }
        let a = run();
        let b = run();
        assert_eq!(a.state_hash(), b.state_hash());
        assert_eq!(a.snapshot(), b.snapshot());
        assert_eq!(a.ledger().tool_operations, 5);
        assert!(a.closure_error_m3().abs() < 1e-6);
        assert!(a.validate().is_ok());

        let snapshot = a.snapshot();
        let mut restored = ShoreBed::new_for_shore(super::super::rocky_shore_sim::bed_height)
            .expect("restore fixture");
        restored.restore(snapshot).expect("tool snapshot restores");
        assert_eq!(restored.state_hash(), a.state_hash());
    }
}
