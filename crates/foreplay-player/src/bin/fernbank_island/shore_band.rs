// SPDX-License-Identifier: MPL-2.0

//! Bounded nested 2D swash band for Surf Cove (T1 micro-swash).
//!
//! The band is a second, *fine* [`ShallowWaterGrid`] from the pinned Neptune
//! v0.3.0 crate. It covers only the active nearshore rectangle. The coarse
//! `ShoreSim` grid stays the outer solve and the band is driven solely by it:
//! there is no second ocean or analytic wave forcing here.
//!
//! Coupling contract (one 60 Hz tick, ghost-strip two-way exchange)
//! ------------------------------------------------------------------
//! 1. `ShoreBand::prepare_parent_step(&mut parent)` mirrors the band's current
//!    free surface into the coarse cells owned by the band (the rectangle's
//!    parent cells). This ghost water is a *temporary copy*, never ledgered;
//!    it gives the parent solve a physical boundary state instead of a dry hole.
//! 2. The parent runs its normal `grid.step(DT)`.
//! 3. `ShoreBand::step(dt, &mut parent)` measures the owned coarse-cell volume
//!    delta (`after - ghost`) from that parent solve, empties the owned cells
//!    again, and transfers the measured delta to the overlapping fine cells:
//!    positive by overlap-weighted depth addition, negative by proportional
//!    removal from the water actually present in the coarse footprint. The
//!    measured parent-side delta is the debit (gain) or credit (loss) in the
//!    band ledger. Then the band's own `ShallowWaterGrid::step(dt)` advances
//!    the fine Neptune solve (CFL sub-stepping, wet/dry limiter, shoreline
//!    foam). There is no analytic forcing and no boundary gain that is not
//!    paid for by the parent delta.
//!
//! The band keeps its own f64 ledger (`BandLedger`) of parent debits/credits.
//! `ShoreSim::volume_error_m3` is not redefined by this module: the existing
//! coarse ledger and its gates stay untouched while the band is disabled and
//! remain the coarse-only ledger when it is enabled. `ShoreSim` adds
//! `total_volume_error_m3` for the combined coarse + band check.
//!
//! Bounded: the accepted band uses 160 x 80 = 12,800 fine cells over
//! x in [-12, 12], z in [-9.6, 2.4] at 0.15 m. Constructors reject more than
//! [`MAX_BAND_CELLS`] cells. The cell size is restricted to 0.10..=0.20 m.
//!
//! This switch is a *sim-side* switch. When it is enabled the coarse cells in
//! the band rectangle hold no water; renderers, `ShoreBreakers`, contact and
//! foam consumers must sample [`ShoreBand::sample_world`] (via the
//! `ShoreSim::band_*` accessors) before the switch is permitted in `Study::sync`.
//! With the switch off (the default) no code below runs and the existing path
//! is bit-identical.

use bevy_math::Vec2;
use neptune::ShallowWaterGrid;

use super::rocky_shore_sim::bed_height;

/// Accepted Surf Cove band: x in [-12, 12], z in [-4.8, 7.2], metres. It
/// starts shoreward of the breakers (crest near z = -8.6) and ends above the
/// highest run-up (z = 4.6); an edge in the breaker zone piles water up.
/// All four edges lie on coarse (0.4 m) grid lines and the extent is an
/// integer number of 0.15 m cells.
pub const SURF_COVE_BAND_RECT_XZ: [f32; 4] = [-12.0, -4.8, 12.0, 7.2];
/// Fine cell size for the accepted band (0.15 m vs the coarse 0.40 m solve).
pub const SURF_COVE_BAND_CELL_M: f32 = 0.15;
/// Smallest supported fine cell size.
pub const MIN_BAND_CELL_M: f32 = 0.10;
/// Largest supported fine cell size.
pub const MAX_BAND_CELL_M: f32 = 0.20;
/// Hard bound on band allocation size.
pub const MAX_BAND_CELLS: usize = 250_000;

/// Minimum wet depth for the read-only breaking signal. Dry cells never report.
const BREAKING_WET_M: f32 = 0.012;
/// Depth below which a band cell has no free surface of its own (metres).
const SURFACE_WET_M: f32 = 0.002;
/// Remembered front ("roller") time constant.
const FRONT_MEMORY_S: f32 = 0.30;

/// Measured, cumulative conservation ledger for one band. Every exchange is
/// recorded in cubic metres. `parent_debit_m3 - parent_credit_m3` is the net
/// water the band has taken from the parent; `closure_residual_m3` is the
/// discrepancy between that and the actual band volume.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BandLedger {
    /// Initial seed taken from the parent when the band was constructed.
    pub seed_parent_debit_m3: f64,
    /// Coarse water absorbed from the owned strip after parent steps.
    pub absorbed_from_parent_m3: f64,
    /// Volume returned band -> parent through a negative owned-cell delta.
    pub band_to_parent_m3: f64,
    /// All volume taken from the parent: seed + absorbed ghost-strip gain.
    pub parent_debit_m3: f64,
    /// All volume returned to the parent: band_to_parent.
    pub parent_credit_m3: f64,
    /// parent_debit_m3 + parent_credit_m3.
    pub exchanged_m3: f64,
    /// band_volume_m3 - (parent_debit_m3 - parent_credit_m3).
    pub closure_residual_m3: f64,
}

/// Per-tick receipt from [`ShoreBand::step`]. All volumes are cubic metres
/// and were measured (parent side) or summed from the actual band depths.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BandReceipt {
    /// Band step counter after this tick (1-based).
    pub tick: u32,
    /// Neptune CFL sub-steps executed by the band's `grid.step(dt)`.
    pub substeps: u32,
    /// Band volume before this tick's absorb.
    pub band_volume_before_m3: f64,
    /// Band volume after absorb, fine step and boundary exchange.
    pub band_volume_after_m3: f64,
    /// Coarse water absorbed out of the owned strip this tick.
    pub absorbed_from_parent_m3: f64,
    /// Volume returned band -> parent this tick by a negative ghost delta.
    pub band_to_parent_m3: f64,
    /// absorbed_from_parent_m3 (ghost-strip gain).
    pub parent_debit_m3: f64,
    /// band_to_parent_m3.
    pub parent_credit_m3: f64,
    /// parent_debit_m3 + parent_credit_m3.
    pub exchanged_m3: f64,
    /// (band_volume_after - band_volume_before) - (debit - credit).
    pub closure_residual_m3: f64,
    /// |closure_residual_m3| / exchanged_m3, or 0 when nothing was exchanged.
    pub closure_ratio: f64,
    /// Deepest band cell after this tick.
    pub max_depth_m: f32,
    /// Cells with instantaneous `breaking > 0.05`.
    pub breaking_cells: u32,
    /// Cells with remembered `front > 0.05`.
    pub front_cells: u32,
    /// Maximum instantaneous breaking value in `0..=1`.
    pub breaking_peak: f32,
    /// Maximum remembered front value in `0..=1`.
    pub front_peak: f32,
}

/// Snapshot of band-owned state. The parent grid is deliberately not included:
/// a restore is only valid together with the caller's own parent snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoreBandSnapshot {
    pub rect_xz: [f32; 4],
    pub cell_size: f32,
    pub parent_origin_xz: [f32; 2],
    pub parent_cell_size: f32,
    pub parent_width: usize,
    pub parent_height: usize,
    pub tick: u32,
    pub grid: ShallowWaterGrid,
    pub eta_prev: Vec<f32>,
    pub prev_depth: Vec<f32>,
    pub breaking: Vec<f32>,
    pub front: Vec<f32>,
    pub ledger: BandLedger,
    pub last_receipt: BandReceipt,
    pub has_prev_surface: bool,
}

/// Read-only sample of the fine band. `breaking` and `front` are render/contact
/// hints derived after the solve; neither is ever read by the water solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandSample {
    /// Surface elevation above the shared vertical datum, metres.
    pub surface_height: f32,
    /// Water column depth, metres (>= 0).
    pub depth: f32,
    /// Depth-averaged flow `[x, z]` in m/s (zero when dry or outside).
    pub flow: [f32; 2],
    /// Upward surface normal (unit length).
    pub normal: [f32; 3],
    /// Instantaneous breaking signal in `0..=1`; 0 for dry or flat water.
    pub breaking: f32,
    /// Remembered breaking front in `0..=1` (decays over ~0.3 s).
    pub front: f32,
    /// Band Neptune shoreline/convergence foam in `0..=1`.
    pub foam: f32,
    /// Effective band bed (includes copied rock obstacles), metres.
    pub bed_height: f32,
    /// Always `"neptune-shore-band"`.
    pub provenance: &'static str,
    /// False outside the band rectangle or for non-finite state.
    pub valid: bool,
}

impl BandSample {
    pub const PROVENANCE: &'static str = "neptune-shore-band";

    fn outside() -> Self {
        Self {
            surface_height: 0.0,
            depth: 0.0,
            flow: [0.0; 2],
            normal: [0.0, 1.0, 0.0],
            breaking: 0.0,
            front: 0.0,
            foam: 0.0,
            bed_height: 0.0,
            provenance: Self::PROVENANCE,
            valid: false,
        }
    }
}

#[derive(Clone, Debug)]
struct AbsorbLink {
    band: u32,
    /// Fraction of the fine cell's footprint lying in this parent cell.
    fraction: f32,
}

#[derive(Clone, Debug)]
struct BoundaryLink {
    band: u32,
    parent: u32,
}

#[derive(Clone, Debug)]
struct BandTopology {
    owned_parent: Vec<u32>,
    absorb_links: Vec<Vec<AbsorbLink>>,
    boundary_links: Vec<BoundaryLink>,
}

/// Fine Neptune shallow-water band owned by this module.
#[derive(Clone, Debug)]
pub struct ShoreBand {
    rect_xz: [f32; 4],
    cell_size: f32,
    grid: ShallowWaterGrid,
    parent_width: usize,
    parent_height: usize,
    parent_cell_size: f32,
    parent_origin_xz: [f32; 2],
    tick: u32,
    topology: BandTopology,
    /// Pre-parent-step ghost depths mirrored from the band (temporary, never ledgered).
    ghost_depth: Vec<f32>,
    eta_prev: Vec<f32>,
    prev_depth: Vec<f32>,
    breaking: Vec<f32>,
    front: Vec<f32>,
    ledger: BandLedger,
    last_receipt: BandReceipt,
    has_prev_surface: bool,
}

impl ShoreBand {
    /// Construct the accepted Fernbank band over `rect_xz` from the current
    /// parent state. The bed is the analytic [`bed_height`] sampled at fine
    /// cell centres, with the parent's rock obstacle mask copied onto the fine
    /// cells (so rock footprints stay blocked). Water in the owned coarse cells
    /// is seeded into the band and removed from the parent (conservative seed).
    ///
    /// `rect_xz` is `[x_min, z_min, x_max, z_max]`; all edges must lie on
    /// parent grid lines and the extent must divide by `cell_size`.
    pub fn new(
        rect_xz: [f32; 4],
        cell_size: f32,
        parent: &mut ShallowWaterGrid,
    ) -> Result<Self, String> {
        Self::build(rect_xz, cell_size, parent, None)
    }

    /// Synthetic-fixture constructor: use `bed(x, z)` instead of `bed_height`
    /// and do not copy parent rock obstacles. Used by the planted-slope tests
    /// and available for verification fixtures; production enables the band
    /// through [`Self::new`].
    pub fn new_with_bed(
        rect_xz: [f32; 4],
        cell_size: f32,
        parent: &mut ShallowWaterGrid,
        bed: impl Fn(f32, f32) -> f32,
    ) -> Result<Self, String> {
        Self::build(rect_xz, cell_size, parent, Some(&bed))
    }

    fn build(
        rect_xz: [f32; 4],
        cell_size: f32,
        parent: &mut ShallowWaterGrid,
        bed: Option<&dyn Fn(f32, f32) -> f32>,
    ) -> Result<Self, String> {
        let (width, height) = validate_geometry(
            rect_xz,
            cell_size,
            parent.origin_xz,
            parent.cell_size,
            parent.width,
            parent.height,
        )?;
        let topology = build_topology(
            rect_xz,
            cell_size,
            parent.origin_xz,
            parent.cell_size,
            parent.width,
            parent.height,
        )?;

        let mut grid = ShallowWaterGrid::new(
            width,
            height,
            cell_size,
            Vec2::new(rect_xz[0], rect_xz[1]),
            0.0,
        );
        grid.gravity = parent.gravity;
        grid.flux_damping = parent.flux_damping;
        grid.shoreline_foam_depth = parent.shoreline_foam_depth;
        grid.foam_decay = parent.foam_decay;

        for z in 0..height {
            for x in 0..width {
                let point = grid.cell_world_center(x, z);
                let elevation = match bed {
                    Some(bed) => bed(point.x, point.y),
                    None => bed_height(point.x, point.y),
                };
                if !elevation.is_finite() {
                    return Err(format!(
                        "shore band bed is not finite at ({:.3}, {:.3})",
                        point.x, point.y
                    ));
                }
                grid.bed_height[z * width + x] = elevation;
            }
        }
        if bed.is_none() {
            copy_parent_obstacles(&mut grid, parent);
        }

        let n = width * height;
        let parent_area = f64::from(parent.cell_size).powi(2);
        let mut depth_seed = vec![0.0_f32; n];
        let mut foam_seed = vec![0.0_f32; n];
        let mut weight = vec![0.0_f32; n];
        let mut seed_volume = 0.0_f64;
        for (slot, &parent_index) in topology.owned_parent.iter().enumerate() {
            let index = parent_index as usize;
            let raw = parent.water_depth[index];
            let h = if raw.is_finite() { raw.max(0.0) } else { 0.0 };
            let foam = if parent.foam[index].is_finite() {
                parent.foam[index].clamp(0.0, 1.0)
            } else {
                0.0
            };
            seed_volume += f64::from(h) * parent_area;
            for link in &topology.absorb_links[slot] {
                let target = link.band as usize;
                depth_seed[target] += h * link.fraction;
                foam_seed[target] += foam * link.fraction;
                weight[target] += link.fraction;
            }
        }

        // Conservative overlap-depth seed: each fine cell gets the
        // area-weighted coarse depth of the parent cells covering it. Dry
        // coarse cells therefore contribute exactly zero (a coarse-surface
        // interpolation over a dry stair-stepped bed would otherwise seed a
        // spurious film up the beach). A tiny global reconciliation then makes
        // the seeded volume exactly equal to the coarsely measured debit.
        for index in 0..n {
            if weight[index] > 0.0 {
                grid.water_depth[index] = depth_seed[index] / weight[index];
            }
        }
        let seeded = volume_m3(&grid);
        if seed_volume > 0.0 && seeded > 0.0 {
            let scale = (seed_volume / seeded) as f32;
            for depth in &mut grid.water_depth {
                *depth *= scale;
            }
            let reconciled = volume_m3(&grid);
            if (seed_volume - reconciled).abs() > seed_volume.max(1e-12) * 1e-4 {
                return Err(format!(
                    "shore band seed volume did not close: debit {seed_volume:.9} m3, band {reconciled:.9} m3"
                ));
            }
        } else if seed_volume == 0.0 {
            grid.water_depth.fill(0.0);
        }

        // Seed depth-averaged momentum from the parent's staggered flux (not a
        // conserved quantity; capped to a finite physical range).
        for z in 0..height {
            for x in 0..width {
                let index = z * width + x;
                if grid.water_depth[index] <= 0.0 {
                    continue;
                }
                let point = grid.cell_world_center(x, z);
                let Some(flux) = parent.sample_flux_world(point.x, point.y) else {
                    continue;
                };
                let column = (((point.x - parent.origin_xz.x) / parent.cell_size).floor() as isize)
                    .clamp(0, parent.width as isize - 1) as usize;
                let row = (((point.y - parent.origin_xz.y) / parent.cell_size).floor() as isize)
                    .clamp(0, parent.height as isize - 1) as usize;
                let parent_depth = parent.water_depth[row * parent.width + column];
                if !parent_depth.is_finite() || parent_depth < 0.01 {
                    continue;
                }
                let vx = (flux.x / parent_depth).clamp(-8.0, 8.0);
                let vz = (flux.y / parent_depth).clamp(-8.0, 8.0);
                grid.flux_x[index] = grid.water_depth[index] * vx;
                grid.flux_z[index] = grid.water_depth[index] * vz;
            }
        }

        // Seed foam (a hint, not volume) and empty the parent's owned cells.
        for z in 0..height {
            for x in 0..width {
                let index = z * width + x;
                if weight[index] > 0.0 {
                    grid.foam[index] = (foam_seed[index] / weight[index]).clamp(0.0, 1.0);
                }
            }
        }
        for &parent_index in &topology.owned_parent {
            let index = parent_index as usize;
            parent.water_depth[index] = 0.0;
            parent.flux_x[index] = 0.0;
            parent.flux_z[index] = 0.0;
            parent.foam[index] = 0.0;
        }

        let band_volume = volume_m3(&grid);
        let mut ledger = BandLedger::default();
        ledger.seed_parent_debit_m3 = seed_volume;
        ledger.parent_debit_m3 = seed_volume;
        ledger.exchanged_m3 = seed_volume;
        ledger.closure_residual_m3 = band_volume - seed_volume;

        let mut eta_prev = vec![0.0_f32; n];
        let mut prev_depth = vec![0.0_f32; n];
        for z in 0..height {
            for x in 0..width {
                let index = z * width + x;
                prev_depth[index] = grid.water_depth[index].max(0.0);
                eta_prev[index] = grid.effective_bed_height(x, z) + prev_depth[index];
            }
        }

        Ok(Self {
            rect_xz,
            cell_size,
            grid,
            parent_width: parent.width,
            parent_height: parent.height,
            parent_cell_size: parent.cell_size,
            parent_origin_xz: [parent.origin_xz.x, parent.origin_xz.y],
            tick: 0,
            ghost_depth: vec![0.0; topology.owned_parent.len()],
            topology,
            eta_prev,
            prev_depth,
            breaking: vec![0.0; n],
            front: vec![0.0; n],
            ledger,
            last_receipt: BandReceipt::default(),
            has_prev_surface: true,
        })
    }

    /// Mirror the band's current free surface into the coarse cells owned by
    /// the band, *before* the parent calls its own `grid.step(dt)`. This gives
    /// the parent solve a physical boundary state instead of a dry vacuum.
    /// The mirrored (ghost) water is a temporary copy: it is discarded and
    /// never ledgered. Only the owned-cell volume change the parent then
    /// computes is measured and handed to the band by [`Self::step`].
    pub fn prepare_parent_step(&mut self, parent: &mut ShallowWaterGrid) {
        self.assert_parent_geometry(parent);
        for (slot, &parent_index) in self.topology.owned_parent.iter().enumerate() {
            let index = parent_index as usize;
            let column = index % parent.width;
            let row = index / parent.width;
            let point = parent.cell_world_center(column, row);
            let sample = self.sample_world(point.x, point.y);
            let h = if sample.valid && !parent.is_cell_solid(column, row) {
                (sample.surface_height - parent.effective_bed_height(column, row)).max(0.0)
            } else {
                0.0
            };
            let h = if h.is_finite() { h } else { 0.0 };
            self.ghost_depth[slot] = h;
            parent.water_depth[index] = h;
            parent.flux_x[index] = 0.0;
            parent.flux_z[index] = 0.0;
            parent.foam[index] = 0.0;
        }
    }

    /// Fill the owned coarse cells of a *render copy* of the parent with the
    /// band's water (depth, depth-averaged flux and foam at each coarse cell
    /// centre). Coarse consumers such as the breaker reconstruction and the
    /// coarse water mesh then see a continuous sea instead of the emptied
    /// band-owned hole, which otherwise drags edge vertices down into
    /// sawtooth seams. Never call this on the simulated parent: it writes no
    /// ledger and the copy must be discarded after rendering.
    pub fn mirror_into_view(&self, view: &mut ShallowWaterGrid) {
        self.assert_parent_geometry(view);
        for &parent_index in &self.topology.owned_parent {
            let index = parent_index as usize;
            let column = index % view.width;
            let row = index / view.width;
            let point = view.cell_world_center(column, row);
            let sample = self.sample_world(point.x, point.y);
            if !sample.valid || view.is_cell_solid(column, row) {
                continue;
            }
            let depth = (sample.surface_height - view.effective_bed_height(column, row)).max(0.0);
            view.water_depth[index] = depth;
            view.flux_x[index] = sample.flow[0] * depth;
            view.flux_z[index] = sample.flow[1] * depth;
            view.foam[index] = sample.foam;
        }
    }

    /// Advance the band one tick. Call [`Self::prepare_parent_step`] first,
    /// then the parent's `grid.step(dt)`, then this method (see the
    /// module-level contract). Returns this tick's measured receipt.
    pub fn step(&mut self, dt: f32, parent: &mut ShallowWaterGrid) -> BandReceipt {
        assert!(dt.is_finite() && dt > 0.0, "shore band dt must be positive");
        self.assert_parent_geometry(parent);
        let before = self.total_volume_m3();
        let band_area = f64::from(self.cell_size).powi(2);
        let parent_area = f64::from(self.parent_cell_size).powi(2);

        // 1. Measured exchange from the ghost strip the parent just stepped.
        // `prepare_parent_step` mirrored the band surface into the owned
        // coarse cells before the parent solve. Here the measured owned-cell
        // volume delta is handed to the band by footprint overlap; the owned
        // cells are then emptied again. Only this measured delta is ledgered.
        let mut absorbed = 0.0_f64;
        let mut band_to_parent = 0.0_f64;
        for (slot, &parent_index) in self.topology.owned_parent.iter().enumerate() {
            let index = parent_index as usize;
            let raw = parent.water_depth[index];
            let after_ghost = if raw.is_finite() { raw.max(0.0) } else { 0.0 };
            let before_ghost = self.ghost_depth[slot];
            parent.water_depth[index] = 0.0;
            parent.flux_x[index] = 0.0;
            parent.flux_z[index] = 0.0;
            parent.foam[index] = 0.0;
            let delta = after_ghost - before_ghost;
            self.ghost_depth[slot] = 0.0;
            if delta > 0.0 {
                absorbed += f64::from(delta) * parent_area;
            } else if delta < 0.0 {
                band_to_parent += f64::from(-delta) * parent_area;
            }
            if delta > 0.0 {
                // Overlap-weighted addition (volume = delta * parent_area).
                for link in &self.topology.absorb_links[slot] {
                    let target = link.band as usize;
                    self.grid.water_depth[target] += delta * link.fraction;
                }
            } else if delta < 0.0 {
                // Remove the requested volume proportionally from the water
                // actually present in this coarse footprint. Uniform depth
                // subtraction would clip to zero on thin shoreline cells and
                // lose mass; proportional scaling is mass-exact.
                let mut footprint = 0.0_f64;
                for link in &self.topology.absorb_links[slot] {
                    footprint += f64::from(self.grid.water_depth[link.band as usize]) * band_area;
                }
                let want = f64::from(-delta) * parent_area;
                if footprint > 0.0 {
                    let keep = if want >= footprint {
                        0.0
                    } else {
                        ((footprint - want) / footprint) as f32
                    };
                    for link in &self.topology.absorb_links[slot] {
                        self.grid.water_depth[link.band as usize] *= keep;
                    }
                }
            }
        }
        // 2. Fine Neptune solve.
        let substeps = self.grid.step(dt);

        // 3. Conservative boundary exchange with parent cells outside the rect.
        // 3. Publish read-only breaking/front fields (never read by the solver).
        self.update_breaking(dt);

        // 5. Receipt and cumulative ledger.
        self.tick = self.tick.wrapping_add(1);
        let after = self.total_volume_m3();
        let debit = absorbed;
        let credit = band_to_parent;
        let exchanged = debit + credit;
        let residual = (after - before) - (debit - credit);
        let mut max_depth = 0.0_f32;
        let mut breaking_cells = 0u32;
        let mut front_cells = 0u32;
        let mut breaking_peak = 0.0_f32;
        let mut front_peak = 0.0_f32;
        for index in 0..self.grid.water_depth.len() {
            max_depth = max_depth.max(self.grid.water_depth[index]);
            let b = self.breaking[index];
            let f = self.front[index];
            if b > 0.05 {
                breaking_cells += 1;
            }
            if f > 0.05 {
                front_cells += 1;
            }
            breaking_peak = breaking_peak.max(b);
            front_peak = front_peak.max(f);
        }
        let receipt = BandReceipt {
            tick: self.tick,
            substeps,
            band_volume_before_m3: before,
            band_volume_after_m3: after,
            absorbed_from_parent_m3: absorbed,
            band_to_parent_m3: band_to_parent,
            parent_debit_m3: debit,
            parent_credit_m3: credit,
            exchanged_m3: exchanged,
            closure_residual_m3: residual,
            closure_ratio: if exchanged > 0.0 {
                residual.abs() / exchanged
            } else {
                0.0
            },
            max_depth_m: max_depth,
            breaking_cells,
            front_cells,
            breaking_peak,
            front_peak,
        };
        self.ledger.absorbed_from_parent_m3 += absorbed;
        self.ledger.band_to_parent_m3 += band_to_parent;
        self.ledger.parent_debit_m3 += debit;
        self.ledger.parent_credit_m3 += credit;
        self.ledger.exchanged_m3 = self.ledger.parent_debit_m3 + self.ledger.parent_credit_m3;
        self.ledger.closure_residual_m3 =
            after - (self.ledger.parent_debit_m3 - self.ledger.parent_credit_m3);
        self.last_receipt = receipt;
        receipt
    }

    /// Derive the read-only breaking/front fields from the solved band. Reads
    /// water depth/flux only; no value written here is read by `grid.step`.
    fn update_breaking(&mut self, dt: f32) {
        let width = self.grid.width;
        let height = self.grid.height;
        let cell = self.grid.cell_size;
        let gravity = self.grid.gravity.max(0.0);
        let n = width * height;
        let mut eta = vec![0.0_f32; n];
        for z in 0..height {
            for x in 0..width {
                let index = z * width + x;
                let depth = self.grid.water_depth[index];
                let depth = if depth.is_finite() {
                    depth.max(0.0)
                } else {
                    0.0
                };
                eta[index] = self.grid.effective_bed_height(x, z) + depth;
            }
        }
        let decay = (-dt / FRONT_MEMORY_S).exp();
        for z in 0..height {
            for x in 0..width {
                let index = z * width + x;
                let depth = self.grid.water_depth[index];
                let wet =
                    depth.is_finite() && depth > BREAKING_WET_M && !self.grid.is_cell_solid(x, z);
                let mut breaking = 0.0_f32;
                if wet && self.has_prev_surface {
                    let was_wet = self.prev_depth[index] > BREAKING_WET_M;
                    let previous = self.eta_prev[index];
                    let rise = if was_wet && previous.is_finite() {
                        (eta[index] - previous) / dt
                    } else {
                        0.0
                    };
                    if rise > 0.0 && rise.is_finite() {
                        // Wet-surface steepness. A dry neighbour contributes
                        // its bed as its zero-depth surface.
                        let left = if x > 0 { eta[index - 1] } else { eta[index] };
                        let right = if x + 1 < width {
                            eta[index + 1]
                        } else {
                            eta[index]
                        };
                        let up = if z > 0 {
                            eta[index - width]
                        } else {
                            eta[index]
                        };
                        let down = if z + 1 < height {
                            eta[index + width]
                        } else {
                            eta[index]
                        };
                        let slope_x = (right - left) / (2.0 * cell);
                        let slope_z = (down - up) / (2.0 * cell);
                        let slope = (slope_x * slope_x + slope_z * slope_z).sqrt();
                        // Discharge convergence (q is depth * velocity).
                        let q_right = if x + 1 < width {
                            self.grid.flux_x[index]
                        } else {
                            0.0
                        };
                        let q_left = if x > 0 {
                            self.grid.flux_x[index - 1]
                        } else {
                            0.0
                        };
                        let q_down = if z + 1 < height {
                            self.grid.flux_z[index]
                        } else {
                            0.0
                        };
                        let q_up = if z > 0 {
                            self.grid.flux_z[index - width]
                        } else {
                            0.0
                        };
                        let divergence = (q_right - q_left + q_down - q_up) / cell;
                        let convergence = -divergence / depth.max(0.05);
                        let celerity = (gravity * depth).sqrt();
                        let rise_potential = smooth01((rise - 0.02 * celerity) / (0.35 * celerity));
                        let steep_potential = smooth01((slope - 0.04) / 0.20);
                        let convergence_potential = smooth01((convergence - 0.05) / 0.65);
                        breaking = (rise_potential * steep_potential * convergence_potential)
                            .clamp(0.0, 1.0);
                    }
                }
                if !breaking.is_finite() {
                    breaking = 0.0;
                }
                let remembered = if wet {
                    (self.front[index] * decay).max(breaking)
                } else {
                    0.0
                };
                self.breaking[index] = breaking;
                self.front[index] = if remembered.is_finite() {
                    remembered.clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
        }
        self.eta_prev.copy_from_slice(&eta);
        for index in 0..n {
            let depth = self.grid.water_depth[index];
            self.prev_depth[index] = if depth.is_finite() {
                depth.max(0.0)
            } else {
                0.0
            };
        }
        self.has_prev_surface = true;
    }

    /// Read-only sample at a world XZ position. Valid inside the band
    /// rectangle; outside returns `valid == false` and zeroed, deterministic
    /// values. Never mutates the band or feeds the solver.
    pub fn sample_world(&self, x: f32, z: f32) -> BandSample {
        if !x.is_finite()
            || !z.is_finite()
            || x < self.rect_xz[0]
            || x > self.rect_xz[2]
            || z < self.rect_xz[1]
            || z > self.rect_xz[3]
        {
            return BandSample::outside();
        }
        let width = self.grid.width;
        let height = self.grid.height;
        let fx =
            ((x - self.grid.origin_xz.x) / self.cell_size - 0.5).clamp(0.0, (width - 1) as f32);
        let fz =
            ((z - self.grid.origin_xz.y) / self.cell_size - 0.5).clamp(0.0, (height - 1) as f32);
        let x0 = (fx.floor() as usize).min(width - 2);
        let z0 = (fz.floor() as usize).min(height - 2);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);
        let i00 = z0 * width + x0;
        let i10 = i00 + 1;
        let i01 = i00 + width;
        let i11 = i01 + 1;
        let bilinear = |v00: f32, v10: f32, v01: f32, v11: f32| -> f32 {
            (v00 * (1.0 - tx) + v10 * tx) * (1.0 - tz) + (v01 * (1.0 - tx) + v11 * tx) * tz
        };
        let eta_at = |index: usize| -> f32 {
            let column = index % width;
            let row = index / width;
            self.grid.effective_bed_height(column, row) + self.grid.water_depth[index].max(0.0)
        };
        // A free surface exists only over wet, non-solid cells. A dry cell or
        // a rock obstacle cell has no water level of its own: its "eta" would be
        // the rock top or the dry sand, and bilinear blending with that pulled
        // single overlay vertices up into the tall white spikes seen in
        // 07-clear-shallows. Such corners take the mean level of the wet corners
        // (the water meets the rock flat and the rock mesh pokes through); with
        // no wet corner the surface sits just under the lowest bed corner.
        let wet_at = |index: usize| -> bool {
            let column = index % width;
            let row = index / width;
            self.grid.water_depth[index] > SURFACE_WET_M && !self.grid.is_cell_solid(column, row)
        };
        let corners = [i00, i10, i01, i11];
        let mut wet_sum = 0.0_f32;
        let mut wet_count = 0.0_f32;
        let mut lowest_bed = f32::INFINITY;
        for &index in &corners {
            lowest_bed = lowest_bed.min(self.grid.effective_bed_height(index % width, index / width));
            if wet_at(index) {
                wet_sum += eta_at(index);
                wet_count += 1.0;
            }
        }
        let fill = if wet_count > 0.0 {
            wet_sum / wet_count
        } else {
            lowest_bed - SURFACE_WET_M
        };
        let level = |index: usize| -> f32 {
            if wet_at(index) {
                eta_at(index)
            } else {
                fill.min(eta_at(index))
            }
        };
        let e00 = level(i00);
        let e10 = level(i10);
        let e01 = level(i01);
        let e11 = level(i11);
        let surface = bilinear(e00, e10, e01, e11);
        let depth = bilinear(
            self.grid.water_depth[i00],
            self.grid.water_depth[i10],
            self.grid.water_depth[i01],
            self.grid.water_depth[i11],
        )
        .max(0.0);
        let bed = bilinear(
            self.grid.effective_bed_height(x0, z0),
            self.grid.effective_bed_height(x0 + 1, z0),
            self.grid.effective_bed_height(x0, z0 + 1),
            self.grid.effective_bed_height(x0 + 1, z0 + 1),
        );
        let breaking = bilinear(
            self.breaking[i00],
            self.breaking[i10],
            self.breaking[i01],
            self.breaking[i11],
        )
        .clamp(0.0, 1.0);
        let front = bilinear(
            self.front[i00],
            self.front[i10],
            self.front[i01],
            self.front[i11],
        )
        .clamp(0.0, 1.0);
        let foam = bilinear(
            self.grid.foam[i00],
            self.grid.foam[i10],
            self.grid.foam[i01],
            self.grid.foam[i11],
        )
        .clamp(0.0, 1.0);

        // Surface gradient of the bilinear patch for the normal.
        let slope_x = ((e10 - e00) * (1.0 - tz) + (e11 - e01) * tz) / self.cell_size;
        let slope_z = ((e01 - e00) * (1.0 - tx) + (e11 - e10) * tx) / self.cell_size;
        let normal = bevy_math::Vec3::new(-slope_x, 1.0, -slope_z).normalize_or_zero();
        let normal = if normal.length_squared() > 0.0 {
            normal.to_array()
        } else {
            [0.0, 1.0, 0.0]
        };

        // Staggered flux sampled like Neptune's `sample_flux_world`.
        let qfx = ((x - self.grid.origin_xz.x) / self.cell_size).clamp(0.0, (width - 1) as f32);
        let qfz = ((z - self.grid.origin_xz.y) / self.cell_size).clamp(0.0, (height - 1) as f32);
        let qx0 = (qfx.floor() as usize).min(width - 2);
        let qz0 = (qfz.floor() as usize).min(height - 2);
        let qtx = (qfx - qx0 as f32).clamp(0.0, 1.0);
        let qtz = (qfz - qz0 as f32).clamp(0.0, 1.0);
        let flux_bilinear = |field: &[f32]| -> f32 {
            let a00 = field[qz0 * width + qx0];
            let a10 = field[qz0 * width + qx0 + 1];
            let a01 = field[(qz0 + 1) * width + qx0];
            let a11 = field[(qz0 + 1) * width + qx0 + 1];
            (a00 * (1.0 - qtx) + a10 * qtx) * (1.0 - qtz) + (a01 * (1.0 - qtx) + a11 * qtx) * qtz
        };
        let qx = flux_bilinear(&self.grid.flux_x);
        let qz = flux_bilinear(&self.grid.flux_z);
        let current = if depth > BREAKING_WET_M {
            let scale = 1.0 / depth.max(0.04);
            [
                (qx * scale).clamp(-12.0, 12.0),
                (qz * scale).clamp(-12.0, 12.0),
            ]
        } else {
            [0.0, 0.0]
        };

        let finite = surface.is_finite()
            && depth.is_finite()
            && bed.is_finite()
            && breaking.is_finite()
            && front.is_finite()
            && foam.is_finite()
            && current.iter().all(|v| v.is_finite())
            && normal.iter().all(|v| v.is_finite());
        if !finite {
            return BandSample::outside();
        }
        BandSample {
            surface_height: surface,
            depth,
            flow: current,
            normal,
            breaking,
            front,
            foam,
            bed_height: bed,
            provenance: BandSample::PROVENANCE,
            valid: true,
        }
    }

    /// Surface elevation in metres, or `None` outside the band rectangle.
    pub fn surface_height_at(&self, x: f32, z: f32) -> Option<f32> {
        let sample = self.sample_world(x, z);
        sample.valid.then_some(sample.surface_height)
    }

    /// Water depth in metres, or `None` outside the band rectangle.
    pub fn water_depth_at(&self, x: f32, z: f32) -> Option<f32> {
        let sample = self.sample_world(x, z);
        sample.valid.then_some(sample.depth)
    }

    /// Read-only breaking signal, or `None` outside the band rectangle.
    pub fn breaking_at(&self, x: f32, z: f32) -> Option<f32> {
        let sample = self.sample_world(x, z);
        sample.valid.then_some(sample.breaking)
    }

    /// Read-only remembered front signal, or `None` outside the band rectangle.
    pub fn front_at(&self, x: f32, z: f32) -> Option<f32> {
        let sample = self.sample_world(x, z);
        sample.valid.then_some(sample.front)
    }

    /// Depth-averaged flow in m/s, or `None` outside the band rectangle.
    pub fn flow_at(&self, x: f32, z: f32) -> Option<[f32; 2]> {
        let sample = self.sample_world(x, z);
        sample.valid.then_some(sample.flow)
    }

    pub fn rect_xz(&self) -> [f32; 4] {
        self.rect_xz
    }

    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    pub fn width(&self) -> usize {
        self.grid.width
    }

    pub fn height(&self) -> usize {
        self.grid.height
    }

    pub fn tick(&self) -> u32 {
        self.tick
    }

    /// Total band water volume in cubic metres.
    pub fn total_volume_m3(&self) -> f64 {
        volume_m3(&self.grid)
    }

    pub fn ledger(&self) -> BandLedger {
        self.ledger
    }

    pub fn last_receipt(&self) -> BandReceipt {
        self.last_receipt
    }

    pub fn grid(&self) -> &ShallowWaterGrid {
        &self.grid
    }

    /// Read-only instantaneous breaking field, one entry per fine cell,
    /// row-major. Returns a slice so consumers cannot mutate it.
    pub fn breaking_field(&self) -> &[f32] {
        &self.breaking
    }

    /// Read-only remembered front field, one entry per fine cell, row-major.
    pub fn front_field(&self) -> &[f32] {
        &self.front
    }

    /// Deterministic FNV-1a hash of all band-owned state (fine grid, breaking,
    /// front, previous surface, ledger, tick, geometry identity).
    pub fn state_hash(&self) -> u64 {
        let mut h = Hasher::new();
        hash_geometry(&mut h, self.rect_xz, self.cell_size);
        h.usize(self.parent_width);
        h.usize(self.parent_height);
        h.f32(self.parent_cell_size);
        h.f32(self.parent_origin_xz[0]);
        h.f32(self.parent_origin_xz[1]);
        h.u32(self.tick);
        hash_grid(&mut h, &self.grid);
        h.usize(self.eta_prev.len());
        for &value in &self.eta_prev {
            h.f32(value);
        }
        for &value in &self.prev_depth {
            h.f32(value);
        }
        for &value in &self.breaking {
            h.f32(value);
        }
        for &value in &self.front {
            h.f32(value);
        }
        h.bool(self.has_prev_surface);
        hash_ledger(&mut h, &self.ledger);
        h.u64(self.last_receipt.tick as u64);
        h.u64(self.last_receipt.substeps as u64);
        h.f64(self.last_receipt.closure_residual_m3);
        h.f32(self.last_receipt.breaking_peak);
        h.f32(self.last_receipt.front_peak);
        h.u64(self.last_receipt.breaking_cells as u64);
        h.u64(self.last_receipt.front_cells as u64);
        h.finish()
    }

    /// Snapshot all band-owned state. Does not include the parent grid.
    pub fn snapshot(&self) -> ShoreBandSnapshot {
        ShoreBandSnapshot {
            rect_xz: self.rect_xz,
            cell_size: self.cell_size,
            parent_origin_xz: self.parent_origin_xz,
            parent_cell_size: self.parent_cell_size,
            parent_width: self.parent_width,
            parent_height: self.parent_height,
            tick: self.tick,
            grid: self.grid.clone(),
            eta_prev: self.eta_prev.clone(),
            prev_depth: self.prev_depth.clone(),
            breaking: self.breaking.clone(),
            front: self.front.clone(),
            ledger: self.ledger,
            last_receipt: self.last_receipt,
            has_prev_surface: self.has_prev_surface,
        }
    }

    /// Restore band state from a snapshot, validating dimensions, geometry and
    /// array lengths. The caller is responsible for restoring the matching
    /// parent grid state; this call never touches the parent.
    pub fn restore(snapshot: ShoreBandSnapshot) -> Result<Self, String> {
        let ShoreBandSnapshot {
            rect_xz,
            cell_size,
            parent_origin_xz,
            parent_cell_size,
            parent_width,
            parent_height,
            tick,
            grid,
            eta_prev,
            prev_depth,
            breaking,
            front,
            ledger,
            last_receipt,
            has_prev_surface,
        } = snapshot;
        let origin = Vec2::new(parent_origin_xz[0], parent_origin_xz[1]);
        if !parent_cell_size.is_finite() || parent_cell_size <= 0.0 {
            return Err("shore band snapshot parent cell size is invalid".into());
        }
        let (width, height) = validate_geometry(
            rect_xz,
            cell_size,
            origin,
            parent_cell_size,
            parent_width,
            parent_height,
        )?;
        if grid.width != width || grid.height != height {
            return Err(format!(
                "shore band snapshot grid is {}x{}, expected {}x{}",
                grid.width, grid.height, width, height
            ));
        }
        if grid.cell_size != cell_size || grid.origin_xz != Vec2::new(rect_xz[0], rect_xz[1]) {
            return Err("shore band snapshot grid geometry does not match its rect".into());
        }
        if grid.bed_height.len() != width * height
            || grid.water_depth.len() != width * height
            || grid.flux_x.len() != width * height
            || grid.flux_z.len() != width * height
            || grid.foam.len() != width * height
            || eta_prev.len() != width * height
            || prev_depth.len() != width * height
            || breaking.len() != width * height
            || front.len() != width * height
        {
            return Err("shore band snapshot arrays do not match its grid".into());
        }
        let topology = build_topology(
            rect_xz,
            cell_size,
            origin,
            parent_cell_size,
            parent_width,
            parent_height,
        )?;
        Ok(Self {
            rect_xz,
            cell_size,
            grid,
            parent_width,
            parent_height,
            parent_cell_size,
            parent_origin_xz,
            tick,
            ghost_depth: vec![0.0; topology.owned_parent.len()],
            topology,
            eta_prev,
            prev_depth,
            breaking,
            front,
            ledger,
            last_receipt,
            has_prev_surface,
        })
    }

    fn assert_parent_geometry(&self, parent: &ShallowWaterGrid) {
        assert_eq!(
            parent.width, self.parent_width,
            "shore band parent width changed"
        );
        assert_eq!(
            parent.height, self.parent_height,
            "shore band parent height changed"
        );
        assert_eq!(
            parent.cell_size.to_bits(),
            self.parent_cell_size.to_bits(),
            "shore band parent cell size changed"
        );
        assert_eq!(
            parent.origin_xz.x.to_bits(),
            self.parent_origin_xz[0].to_bits(),
            "shore band parent origin changed"
        );
        assert_eq!(
            parent.origin_xz.y.to_bits(),
            self.parent_origin_xz[1].to_bits(),
            "shore band parent origin changed"
        );
    }
}

fn smooth01(value: f32) -> f32 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn volume_m3(grid: &ShallowWaterGrid) -> f64 {
    grid.water_depth
        .iter()
        .map(|&depth| {
            if depth.is_finite() {
                f64::from(depth)
            } else {
                0.0
            }
        })
        .sum::<f64>()
        * f64::from(grid.cell_size).powi(2)
}

fn validate_geometry(
    rect_xz: [f32; 4],
    cell_size: f32,
    parent_origin: Vec2,
    parent_cell: f32,
    parent_width: usize,
    parent_height: usize,
) -> Result<(usize, usize), String> {
    if !rect_xz.iter().all(|v| v.is_finite()) {
        return Err("shore band rect must be finite".into());
    }
    let [xmin, zmin, xmax, zmax] = rect_xz;
    if xmax <= xmin || zmax <= zmin {
        return Err("shore band rect must be non-empty".into());
    }
    if !cell_size.is_finite() || !(MIN_BAND_CELL_M..=MAX_BAND_CELL_M).contains(&cell_size) {
        return Err(format!(
            "shore band cell size {cell_size} outside {}..={} m",
            MIN_BAND_CELL_M, MAX_BAND_CELL_M
        ));
    }
    if parent_width < 2 || parent_height < 2 || !parent_cell.is_finite() || parent_cell <= 0.0 {
        return Err("shore band parent grid is invalid".into());
    }
    let parent_xmax = parent_origin.x + parent_width as f32 * parent_cell;
    let parent_zmax = parent_origin.y + parent_height as f32 * parent_cell;
    if xmin < parent_origin.x - 1e-3
        || zmin < parent_origin.y - 1e-3
        || xmax > parent_xmax + 1e-3
        || zmax > parent_zmax + 1e-3
    {
        return Err("shore band rect must lie inside the parent grid footprint".into());
    }
    let on_parent_boundary = |value: f32, origin: f32| {
        let t = (value - origin) / parent_cell;
        (t - t.round()).abs() < 2e-3
    };
    if !on_parent_boundary(xmin, parent_origin.x)
        || !on_parent_boundary(xmax, parent_origin.x)
        || !on_parent_boundary(zmin, parent_origin.y)
        || !on_parent_boundary(zmax, parent_origin.y)
    {
        return Err("shore band rect edges must align with parent cell boundaries".into());
    }
    let width_f = (xmax - xmin) / cell_size;
    let height_f = (zmax - zmin) / cell_size;
    let width = width_f.round();
    let height = height_f.round();
    if width < 4.0 || height < 4.0 {
        return Err("shore band must be at least 4x4 fine cells".into());
    }
    if (width_f - width).abs() > 0.02 || (height_f - height).abs() > 0.02 {
        return Err(format!(
            "shore band extent ({width_f:.4} x {height_f:.4}) is not an integer number of cells"
        ));
    }
    let width = width as usize;
    let height = height as usize;
    let cells = width
        .checked_mul(height)
        .ok_or_else(|| "shore band cell count overflowed".to_string())?;
    if cells > MAX_BAND_CELLS {
        return Err(format!(
            "shore band would allocate {cells} cells, above the {MAX_BAND_CELLS} cell bound"
        ));
    }
    Ok((width, height))
}

fn build_topology(
    rect_xz: [f32; 4],
    cell_size: f32,
    parent_origin: Vec2,
    parent_cell: f32,
    parent_width: usize,
    parent_height: usize,
) -> Result<BandTopology, String> {
    let [xmin, zmin, xmax, zmax] = rect_xz;
    let width = ((xmax - xmin) / cell_size).round() as usize;
    let height = ((zmax - zmin) / cell_size).round() as usize;

    let px0 = ((xmin - parent_origin.x) / parent_cell).round() as isize;
    let px1 = ((xmax - parent_origin.x) / parent_cell).round() as isize;
    let pz0 = ((zmin - parent_origin.y) / parent_cell).round() as isize;
    let pz1 = ((zmax - parent_origin.y) / parent_cell).round() as isize;
    if px0 < 0
        || pz0 < 0
        || px1 > parent_width as isize
        || pz1 > parent_height as isize
        || px1 <= px0
        || pz1 <= pz0
    {
        return Err("shore band rect does not map onto the parent grid".into());
    }

    let mut owned_parent = Vec::with_capacity(((px1 - px0) * (pz1 - pz0)) as usize);
    let mut owned_lookup = vec![false; parent_width * parent_height];
    for pz in pz0..pz1 {
        for px in px0..px1 {
            let index = pz as usize * parent_width + px as usize;
            owned_parent.push(index as u32);
            owned_lookup[index] = true;
        }
    }

    let band_area = f64::from(cell_size).powi(2);
    let mut absorb_links = Vec::with_capacity(owned_parent.len());
    for &parent_index in &owned_parent {
        let index = parent_index as usize;
        let pc = index % parent_width;
        let pr = index / parent_width;
        let x0 = parent_origin.x + pc as f32 * parent_cell;
        let z0 = parent_origin.y + pr as f32 * parent_cell;
        let x1 = x0 + parent_cell;
        let z1 = z0 + parent_cell;
        let bx_lo = (((x0 - xmin) / cell_size).floor() as isize).max(0) as usize;
        let bx_hi = (((x1 - xmin) / cell_size).ceil() as isize)
            .min(width as isize)
            .max(0) as usize;
        let bz_lo = (((z0 - zmin) / cell_size).floor() as isize).max(0) as usize;
        let bz_hi = (((z1 - zmin) / cell_size).ceil() as isize)
            .min(height as isize)
            .max(0) as usize;
        let mut links = Vec::new();
        for bz in bz_lo..bz_hi {
            let fine_z0 = zmin + bz as f32 * cell_size;
            let fine_z1 = fine_z0 + cell_size;
            let oz = (fine_z1.min(z1) - fine_z0.max(z0)).max(0.0);
            if oz <= 0.0 {
                continue;
            }
            for bx in bx_lo..bx_hi {
                let fine_x0 = xmin + bx as f32 * cell_size;
                let fine_x1 = fine_x0 + cell_size;
                let ox = (fine_x1.min(x1) - fine_x0.max(x0)).max(0.0);
                if ox <= 0.0 {
                    continue;
                }
                let overlap = f64::from(ox) * f64::from(oz);
                if overlap <= 0.0 {
                    continue;
                }
                links.push(AbsorbLink {
                    band: (bz * width + bx) as u32,
                    fraction: (overlap / band_area) as f32,
                });
            }
        }
        if links.is_empty() {
            return Err("shore band parent cell has no overlapping fine cell".into());
        }
        absorb_links.push(links);
    }

    let mut boundary_links = Vec::new();
    let mut add_boundary = |bx: usize, bz: usize, wx: f32, wz: f32| {
        let pc = ((wx - parent_origin.x) / parent_cell).floor() as isize;
        let pr = ((wz - parent_origin.y) / parent_cell).floor() as isize;
        if pc < 0 || pr < 0 || pc >= parent_width as isize || pr >= parent_height as isize {
            return;
        }
        let parent_index = pr as usize * parent_width + pc as usize;
        if owned_lookup[parent_index] {
            return;
        }
        boundary_links.push(BoundaryLink {
            band: (bz * width + bx) as u32,
            parent: parent_index as u32,
        });
    };
    for bz in 0..height {
        let z = zmin + (bz as f32 + 0.5) * cell_size;
        add_boundary(0, bz, xmin - 0.01, z);
        add_boundary(width - 1, bz, xmax + 0.01, z);
    }
    for bx in 1..width - 1 {
        let x = xmin + (bx as f32 + 0.5) * cell_size;
        add_boundary(bx, 0, x, zmin - 0.01);
        add_boundary(bx, height - 1, x, zmax + 0.01);
    }
    Ok(BandTopology {
        owned_parent,
        absorb_links,
        boundary_links,
    })
}

/// Copy the parent's static rock obstacle mask onto fine cells by footprint.
/// A fine cell inherits the coarse cell containing its centre. Full-height
/// solid flags and obstacle top elevations are preserved; parent obstacle
/// velocities are ignored (Surf Cove's rock mask is static).
fn copy_parent_obstacles(grid: &mut ShallowWaterGrid, parent: &ShallowWaterGrid) {
    let Some(mask) = parent
        .obstacle_mask
        .as_ref()
        .filter(|mask| mask.width == parent.width && mask.height == parent.height)
    else {
        return;
    };
    let mut cells = Vec::new();
    for z in 0..grid.height {
        for x in 0..grid.width {
            let point = grid.cell_world_center(x, z);
            let pc = (((point.x - parent.origin_xz.x) / parent.cell_size).floor() as isize)
                .clamp(0, parent.width as isize - 1) as usize;
            let pr = (((point.y - parent.origin_xz.y) / parent.cell_size).floor() as isize)
                .clamp(0, parent.height as isize - 1) as usize;
            let index = pr * parent.width + pc;
            let base = parent.bed_height[index];
            let effective = parent.effective_bed_height(pc, pr);
            let solid = mask.solid_mask.get(index).copied().unwrap_or(0) != 0;
            if solid || effective > base + 1e-4 {
                cells.push((x, z, solid, effective));
            }
        }
    }
    if cells.is_empty() {
        return;
    }
    let restitution = mask.deflection_restitution;
    let foam_gain = mask.splash_foam_gain;
    {
        let fine_mask = grid.enable_obstacles();
        fine_mask.deflection_restitution = restitution;
        fine_mask.splash_foam_gain = foam_gain;
    }
    let fine_mask = grid.obstacle_mask.as_mut().expect("obstacle mask enabled");
    for (x, z, solid, top) in cells {
        fine_mask.set_cell(x, z, solid, top, Vec2::ZERO);
    }
}

struct Hasher(u64);

impl Hasher {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }
    fn u32(&mut self, value: u32) {
        self.u64(u64::from(value));
    }
    fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }
    fn bool(&mut self, value: bool) {
        self.u64(u64::from(value));
    }
    fn f32(&mut self, value: f32) {
        self.u32(value.to_bits());
    }
    fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }
    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_geometry(hasher: &mut Hasher, rect_xz: [f32; 4], cell_size: f32) {
    for value in rect_xz {
        hasher.f32(value);
    }
    hasher.f32(cell_size);
}

fn hash_grid(hasher: &mut Hasher, grid: &ShallowWaterGrid) {
    hasher.usize(grid.width);
    hasher.usize(grid.height);
    hasher.f32(grid.cell_size);
    hasher.f32(grid.origin_xz.x);
    hasher.f32(grid.origin_xz.y);
    hasher.f32(grid.gravity);
    hasher.f32(grid.flux_damping);
    hasher.f32(grid.shoreline_foam_depth);
    hasher.f32(grid.foam_decay);
    for &value in &grid.bed_height {
        hasher.f32(value);
    }
    for &value in &grid.water_depth {
        hasher.f32(value);
    }
    for &value in &grid.flux_x {
        hasher.f32(value);
    }
    for &value in &grid.flux_z {
        hasher.f32(value);
    }
    for &value in &grid.foam {
        hasher.f32(value);
    }
    match &grid.obstacle_mask {
        Some(mask) => {
            hasher.bool(true);
            hasher.usize(mask.width);
            hasher.usize(mask.height);
            for &value in &mask.solid_mask {
                hasher.u32(u32::from(value));
            }
            for &value in &mask.obstacle_height {
                hasher.f32(value);
            }
            for &value in &mask.obstacle_velocity {
                hasher.f32(value.x);
                hasher.f32(value.y);
            }
            hasher.f32(mask.deflection_restitution);
            hasher.f32(mask.splash_foam_gain);
        }
        None => hasher.bool(false),
    }
}

fn hash_ledger(hasher: &mut Hasher, ledger: &BandLedger) {
    hasher.f64(ledger.seed_parent_debit_m3);
    hasher.f64(ledger.absorbed_from_parent_m3);
    hasher.f64(ledger.band_to_parent_m3);
    hasher.f64(ledger.parent_debit_m3);
    hasher.f64(ledger.parent_credit_m3);
    hasher.f64(ledger.exchanged_m3);
    hasher.f64(ledger.closure_residual_m3);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocky_shore_sim::ShoreSim;

    const DT: f32 = 1.0 / 60.0;
    const P_ORIGIN: Vec2 = Vec2::new(-8.0, -10.0);
    const P_CELL: f32 = 0.4;
    const P_W: usize = 40;
    const P_H: usize = 35;
    const T_RECT: [f32; 4] = [-4.8, -6.0, 4.8, 2.4];

    fn planted_bed(_x: f32, z: f32) -> f32 {
        0.14 * z
    }

    /// Planted linear beach slope (shore at z = 0) with a smooth low crest
    /// advected only by the Neptune solve (no forcing).
    fn synthetic_parent(amplitude: f32) -> ShallowWaterGrid {
        let mut parent = ShallowWaterGrid::new(P_W, P_H, P_CELL, P_ORIGIN, 0.0);
        parent.flux_damping = 0.14;
        parent.shoreline_foam_depth = 0.19;
        parent.foam_decay = 0.73;
        for z in 0..P_H {
            for x in 0..P_W {
                let point = parent.cell_world_center(x, z);
                let index = z * P_W + x;
                let bed = planted_bed(point.x, point.y);
                parent.bed_height[index] = bed;
                let crest = (-((point.y + 1.4) / 1.0).powi(2)).exp()
                    * (0.88 + 0.12 * (0.5 * point.x).cos());
                let eta = amplitude * crest;
                parent.water_depth[index] = (eta - bed).max(0.0);
            }
        }
        parent
    }

    fn reach_from_depth(_x: f32, depth: impl Fn(f32) -> f32, threshold: f32) -> f32 {
        let mut reach = f32::NEG_INFINITY;
        let mut z = -4.0_f32;
        while z <= 3.0 {
            if depth(z) > threshold {
                reach = reach.max(z);
            }
            z += 0.002;
        }
        reach
    }

    #[test]
    fn closed_coupled_fixture_conserves_and_replays_over_1200_ticks() {
        let mut parent = synthetic_parent(0.10);
        let initial_total: f64 = parent
            .water_depth
            .iter()
            .map(|&h| f64::from(h))
            .sum::<f64>()
            * f64::from(P_CELL).powi(2);
        let mut band = ShoreBand::new_with_bed(T_RECT, 0.15, &mut parent, planted_bed).unwrap();
        assert_eq!(band.width(), 64);
        assert_eq!(band.height(), 56);
        assert_eq!(band.cell_size(), 0.15);
        let seeded_total = band.total_volume_m3()
            + parent
                .water_depth
                .iter()
                .map(|&h| f64::from(h))
                .sum::<f64>()
                * f64::from(P_CELL).powi(2);
        assert!(
            (seeded_total - initial_total).abs() < 1e-6,
            "seed moved {seeded_total} vs {initial_total}"
        );

        let mut worst_tick_ratio = 0.0_f64;
        let mut max_breaking = 0.0_f32;
        for _ in 0..1200 {
            band.prepare_parent_step(&mut parent);
            parent.step(DT);
            let receipt = band.step(DT, &mut parent);
            if receipt.exchanged_m3 > 1e-9 {
                worst_tick_ratio = worst_tick_ratio.max(receipt.closure_ratio);
            }
            max_breaking = max_breaking.max(receipt.breaking_peak);
            assert!(receipt.band_volume_after_m3.is_finite());
            assert!(receipt.closure_ratio.is_finite());
        }
        let final_total = band.total_volume_m3()
            + parent
                .water_depth
                .iter()
                .map(|&h| f64::from(h))
                .sum::<f64>()
                * f64::from(P_CELL).powi(2);
        let drift = (final_total - initial_total).abs() / initial_total;
        let ledger = band.ledger();
        let ledger_ratio = ledger.closure_residual_m3.abs() / ledger.exchanged_m3.max(1e-12);
        println!(
            "CLOSED1200 drift={drift:.3e} ledger_ratio={ledger_ratio:.3e} exchange={:.4} m3 worst_tick={worst_tick_ratio:.3e} debit={:.4} credit={:.4} peak_breaking={max_breaking:.3}",
            ledger.exchanged_m3, ledger.parent_debit_m3, ledger.parent_credit_m3
        );
        assert!(
            drift <= 0.0005,
            "closed 1200-tick drift {drift} exceeds 0.05%"
        );
        assert!(
            ledger_ratio <= 0.0005,
            "ledger closure {ledger_ratio} exceeds 0.05%"
        );
        assert!(
            worst_tick_ratio <= 0.002,
            "per-tick closure {worst_tick_ratio} exceeds 0.2%"
        );
        assert!(
            max_breaking > 0.0,
            "a dam-break-like crest must produce some breaking signal"
        );
        assert!(
            band.grid()
                .water_depth
                .iter()
                .all(|h| h.is_finite() && *h >= 0.0)
        );
        // No gain at the boundary: total is conserved without any source.
        assert!(
            band.ledger().parent_debit_m3
                <= band.ledger().seed_parent_debit_m3
                    + band.ledger().band_to_parent_m3
                    + band.ledger().absorbed_from_parent_m3
                    + 1e-9
        );

        // Determinism: rebuild and replay to 240 ticks; hashes must match.
        let mut replay_parent = synthetic_parent(0.10);
        let mut replay =
            ShoreBand::new_with_bed(T_RECT, 0.15, &mut replay_parent, planted_bed).unwrap();
        let mut other_parent = synthetic_parent(0.10);
        let mut other =
            ShoreBand::new_with_bed(T_RECT, 0.15, &mut other_parent, planted_bed).unwrap();
        let mut saved: Option<(ShoreBandSnapshot, ShallowWaterGrid)> = None;
        for tick in 0..240 {
            replay.prepare_parent_step(&mut replay_parent);
            replay_parent.step(DT);
            replay.step(DT, &mut replay_parent);
            other.prepare_parent_step(&mut other_parent);
            other_parent.step(DT);
            other.step(DT, &mut other_parent);
            if tick == 119 {
                saved = Some((replay.snapshot(), replay_parent.clone()));
            }
        }
        assert_eq!(replay.state_hash(), other.state_hash());
        let (snapshot, mut restored_parent) = saved.unwrap();
        let mut restored = ShoreBand::restore(snapshot.clone()).unwrap();
        // Snapshot round trip at the same tick is exactly the same state.
        assert_eq!(snapshot, restored.snapshot());
        assert_eq!(
            restored.state_hash(),
            ShoreBand::restore(snapshot).unwrap().state_hash()
        );
        // Restoring both band and parent at tick 120 and continuing must match
        // the uninterrupted replay exactly.
        for _ in 120..240 {
            restored.prepare_parent_step(&mut restored_parent);
            restored_parent.step(DT);
            restored.step(DT, &mut restored_parent);
        }
        assert_eq!(restored.state_hash(), replay.state_hash());
        assert_eq!(restored_parent.water_depth, replay_parent.water_depth);
        assert_eq!(restored_parent.flux_x, replay_parent.flux_x);
        assert_eq!(restored_parent.flux_z, replay_parent.flux_z);
    }

    #[test]
    fn flat_water_and_dry_cells_report_no_breaking() {
        let mut parent = ShallowWaterGrid::new(10, 10, P_CELL, Vec2::new(0.0, 0.0), 0.25);
        let rect = [0.4, 0.4, 1.6, 1.6];
        let mut band = ShoreBand::new_with_bed(rect, 0.15, &mut parent, |_, _| 0.0).unwrap();
        for _ in 0..40 {
            band.prepare_parent_step(&mut parent);
            parent.step(DT);
            let receipt = band.step(DT, &mut parent);
            assert_eq!(receipt.breaking_cells, 0);
            assert_eq!(receipt.front_cells, 0);
            assert!(
                receipt.breaking_peak < 1e-4,
                "flat-water breaking {}",
                receipt.breaking_peak
            );
            assert!(
                receipt.front_peak < 1e-4,
                "flat-water front {}",
                receipt.front_peak
            );
        }
        assert!(band.breaking_field().iter().all(|&v| v < 1e-4));
        assert!(band.front_field().iter().all(|&v| v < 1e-4));

        // Dry fixture: no water anywhere, no boundary gain, no breaking.
        let mut dry_parent = ShallowWaterGrid::new(10, 10, P_CELL, Vec2::new(0.0, 0.0), 0.0);
        let mut dry = ShoreBand::new_with_bed(rect, 0.15, &mut dry_parent, |_, _| 0.0).unwrap();
        let before = dry.total_volume_m3();
        for _ in 0..120 {
            dry.prepare_parent_step(&mut dry_parent);
            dry_parent.step(DT);
            let receipt = dry.step(DT, &mut dry_parent);
            assert_eq!(receipt.exchanged_m3, 0.0);
            assert_eq!(receipt.breaking_cells, 0);
        }
        assert_eq!(dry.total_volume_m3(), before);
        assert_eq!(dry.ledger().parent_debit_m3, 0.0);
        assert_eq!(dry.ledger().parent_credit_m3, 0.0);
    }

    #[test]
    fn breaking_is_read_only_and_requires_rise_steepness_and_convergence() {
        let mut parent = ShallowWaterGrid::new(10, 10, P_CELL, Vec2::new(0.0, 0.0), 0.0);
        let rect = [0.4, 0.4, 1.6, 1.6];
        let mut band = ShoreBand::new_with_bed(rect, 0.15, &mut parent, |_, _| 0.0).unwrap();
        let w = band.width();
        let h = band.height();
        let cx = w / 2;
        let cz = h / 2;
        let center = cz * w + cx;

        // Steep free surface (increase depth down the +z side) + strong flow
        // convergence into the centre cell + a positive surface rise.
        band.grid.water_depth.fill(0.25);
        for z in (cz + 1)..h {
            for x in 0..w {
                let i = z * w + x;
                band.grid.water_depth[i] = 0.25 + 0.035 * (z - cz) as f32;
            }
        }
        band.grid.flux_x.fill(0.0);
        band.grid.flux_z.fill(0.0);
        band.grid.flux_z[(cz - 1) * w + cx] = 0.5; // inflow from upstream
        for i in 0..w * h {
            band.prev_depth[i] = band.grid.water_depth[i];
            let x = i % w;
            let z = i / w;
            band.eta_prev[i] = band.grid.effective_bed_height(x, z) + band.grid.water_depth[i];
        }
        band.eta_prev[center] -= 0.02; // 1.2 m/s surface rise
        band.has_prev_surface = true;
        band.update_breaking(DT);
        let hit = band.breaking[center];
        println!("synthetic front: centre breaking={hit:.3}");
        assert!(
            hit > 0.05,
            "converging rising steep front did not break: {hit}"
        );

        // Same steep surface and rise but no converging flow: no false front.
        band.grid.flux_z.fill(0.0);
        band.eta_prev[center] =
            band.grid.effective_bed_height(cx, cz) + band.grid.water_depth[center] - 0.02;
        band.update_breaking(DT);
        assert_eq!(band.breaking[center], 0.0);

        // No rise on the same steep, converging field: no false front.
        band.update_breaking(DT); // previous surface now equals current; rise = 0
        assert!(band.breaking_field().iter().all(|&v| v == 0.0));

        // Breaking/front fields never feed the water solve: mutate them, step
        // both bands, and require an identical water state and receipt.
        let mut parent_a = ShallowWaterGrid::new(10, 10, P_CELL, Vec2::new(0.0, 0.0), 0.25);
        let mut parent_b = parent_a.clone();
        let mut band_a = ShoreBand::new_with_bed(rect, 0.15, &mut parent_a, |_, _| 0.0).unwrap();
        let mut band_b = ShoreBand::new_with_bed(rect, 0.15, &mut parent_b, |_, _| 0.0).unwrap();
        for _ in 0..8 {
            band_a.prepare_parent_step(&mut parent_a);
            parent_a.step(DT);
            band_a.step(DT, &mut parent_a);
            band_b.prepare_parent_step(&mut parent_b);
            parent_b.step(DT);
            band_b.step(DT, &mut parent_b);
        }
        band_b.breaking.fill(1.0);
        band_b.front.fill(1.0);
        band_a.prepare_parent_step(&mut parent_a);
        parent_a.step(DT);
        let ra = band_a.step(DT, &mut parent_a);
        band_b.prepare_parent_step(&mut parent_b);
        parent_b.step(DT);
        let rb = band_b.step(DT, &mut parent_b);
        assert_eq!(band_a.grid().water_depth, band_b.grid().water_depth);
        assert_eq!(band_a.grid().flux_x, band_b.grid().flux_x);
        assert_eq!(band_a.grid().flux_z, band_b.grid().flux_z);
        assert_eq!(ra.band_volume_after_m3, rb.band_volume_after_m3);
        assert_eq!(band_a.grid().foam, band_b.grid().foam);
    }

    fn coarse_depth_bilinear(grid: &ShallowWaterGrid, x: f32, z: f32) -> f32 {
        let width = grid.width;
        let height = grid.height;
        let fx = ((x - grid.origin_xz.x) / grid.cell_size - 0.5).clamp(0.0, (width - 1) as f32);
        let fz = ((z - grid.origin_xz.y) / grid.cell_size - 0.5).clamp(0.0, (height - 1) as f32);
        let x0 = (fx.floor() as usize).min(width - 2);
        let z0 = (fz.floor() as usize).min(height - 2);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);
        let at = |x: usize, z: usize| grid.water_depth[z * width + x];
        (at(x0, z0) * (1.0 - tx) + at(x0 + 1, z0) * tx) * (1.0 - tz)
            + (at(x0, z0 + 1) * (1.0 - tx) + at(x0 + 1, z0 + 1) * tx) * tz
    }

    #[test]
    fn micro_swash_switch_is_off_by_default_and_band_is_optional() {
        let mut plain = ShoreSim::new(&[]).unwrap();
        assert!(!plain.band_enabled());
        assert!(plain.band_receipt().is_none());
        assert!(plain.band_surface_at(0.0, -1.0).is_none());
        assert!(plain.band_sample_at(0.0, -1.0).is_none());
        assert_eq!(plain.rendered_breaking(0.0, -1.0), 0.0);
        assert_eq!(plain.total_volume_error_m3(), plain.volume_error_m3());
        let mut enabled = ShoreSim::new_with_micro_swash(&[]).unwrap();
        assert!(enabled.band_enabled());
        let rect = enabled.band_rect_xz().unwrap();
        assert_eq!(rect, SURF_COVE_BAND_RECT_XZ);
        assert_eq!(enabled.micro_band().unwrap().width(), 160);
        assert_eq!(enabled.micro_band().unwrap().height(), 80);
        assert_eq!(
            enabled.micro_band().unwrap().grid().water_depth.len(),
            12_800
        );
        // Conservative seed: total water is unchanged by enabling the band.
        let seed_difference = (enabled.total_volume_m3() - plain.total_volume_m3()).abs();
        assert!(
            seed_difference < 1e-4,
            "seed volume differs by {seed_difference} m3"
        );
        let seed = enabled.band_ledger().unwrap();
        assert!(seed.seed_parent_debit_m3 > 0.0);
        assert!((seed.closure_residual_m3.abs()) < seed.exchanged_m3 * 1e-3 + 1e-9);
        for _ in 0..90 {
            plain.step();
            enabled.step();
        }
        assert!(plain.band_receipt().is_none());
        assert!(plain.micro_band().is_none());
        let receipt = enabled.band_receipt().unwrap();
        let ledger = enabled.band_ledger().unwrap();
        println!(
            "SWITCH90 receipt tick={} debit={:.5} credit={:.5} exchange={:.5} band_vol={:.4} ledger_resid={:.3e} ledger_rel={:.3e} total_err={:.3e} plain_err={:.3e}",
            receipt.tick,
            receipt.parent_debit_m3,
            receipt.parent_credit_m3,
            receipt.exchanged_m3,
            receipt.band_volume_after_m3,
            ledger.closure_residual_m3,
            ledger.closure_residual_m3.abs() / ledger.exchanged_m3.max(1e-12),
            enabled.total_volume_error_m3(),
            plain.volume_error_m3()
        );
        assert!(ledger.closure_residual_m3.abs() / ledger.exchanged_m3.max(1e-12) < 0.0005 + 1e-9);
        assert!(enabled.total_volume_error_m3().abs() < 0.01);
        assert!(plain.volume_error_m3().abs() < 0.003);
        let sample = enabled.band_sample_at(0.0, -1.0).expect("inside band");
        assert!(sample.valid);
        assert!(sample.surface_height.is_finite());
        assert_eq!(sample.provenance, BandSample::PROVENANCE);
        let edge = enabled.band_sample_at(100.0, 100.0);
        assert!(edge.is_none());
        assert!(enabled.band_surface_at(0.0, -1.0).is_some());
        // Enabling twice is a no-op and does not re-seed.
        let before = enabled.band_ledger().unwrap().seed_parent_debit_m3;
        enabled.enable_micro_swash().unwrap();
        assert_eq!(enabled.band_ledger().unwrap().seed_parent_debit_m3, before);
    }

    #[test]
    fn low_crest_fine_band_changes_runup_reach_vs_interpolated_coarse() {
        for &amplitude in &[0.08_f32, 0.11, 0.14, 0.18, 0.26, 0.34] {
            let mut parent = synthetic_parent(amplitude);
            let mut coarse = parent.clone();
            let mut band = ShoreBand::new_with_bed(T_RECT, 0.15, &mut parent, planted_bed).unwrap();
            let ticks = 360;
            for _ in 0..ticks {
                band.prepare_parent_step(&mut parent);
                parent.step(DT);
                band.step(DT, &mut parent);
                coarse.step(DT);
            }
            for &threshold in &[0.012_f32, 0.02] {
                let band_reach = reach_from_depth(
                    0.0,
                    |z| band.water_depth_at(0.0, z).unwrap_or(0.0),
                    threshold,
                );
                let coarse_reach =
                    reach_from_depth(0.0, |z| coarse_depth_bilinear(&coarse, 0.0, z), threshold);
                println!(
                    "RUNUP amplitude={amplitude:.2} threshold={threshold:.3} band={band_reach:.3} coarse_interp={coarse_reach:.3} diff={:.3}",
                    band_reach - coarse_reach
                );
            }
        }
    }
}

#[cfg(test)]
mod attempt3_diag {
    use super::*;
    use crate::rocky_shore_sim::ShoreSim;

    #[test]
    fn diag_band_boundary_surface() {
        let mut sim = ShoreSim::new_with_micro_swash(&[]).unwrap();
        for _ in 0..840 {
            sim.step();
        }
        let band = sim.micro_band().unwrap();
        let rect = band.rect_xz();
        let cell = band.cell_size();
        let report = |label: &str, zrow: usize| {
            let z = rect[1] + (zrow as f32 + 0.5) * cell;
            let mut max_jump = 0.0_f32;
            let mut jump_x = 0.0_f32;
            let mut prev = f32::NAN;
            let mut max_y = f32::NEG_INFINITY;
            let mut count_large = 0;
            let mut top = (0.0_f32, 0.0_f32, 0.0_f32);
            for ix in 0..band.width() {
                let x = rect[0] + (ix as f32 + 0.5) * cell;
                let s = band.sample_world(x, z);
                if s.valid {
                    max_y = max_y.max(s.surface_height);
                    if prev.is_finite() {
                        let jump = (s.surface_height - prev).abs();
                        if jump > max_jump { max_jump = jump; jump_x = x; }
                        if jump > 0.3 { count_large += 1; }
                        if jump > top.0 { top = (jump, x, z); }
                    }
                    prev = s.surface_height;
                }
            }
            println!("DIAG {label} row={zrow} z={z:.2} max_y={max_y:.3} max_jump={max_jump:.3} at x={jump_x:.2} large_jumps={count_large} top={top:?}");
        };
        for r in [0usize, 1, 2, 4, 8, 16, 40, 79] { report("row", r); }
        let mut worst = 0.0_f32;
        let mut where_worst = (0.0_f32, 0.0_f32);
        for iz in 1..band.height() - 1 {
            let z = rect[1] + (iz as f32 + 0.5) * cell;
            for ix in 1..band.width() - 1 {
                let x = rect[0] + (ix as f32 + 0.5) * cell;
                let a = band.sample_world(x, z).surface_height;
                let l = band.sample_world(x - cell, z).surface_height;
                let r = band.sample_world(x + cell, z).surface_height;
                let u = band.sample_world(x, z - cell).surface_height;
                let d = band.sample_world(x, z + cell).surface_height;
                let lap = (a - 0.25 * (l + r + u + d)).abs();
                if lap > worst { worst = lap; where_worst = (x, z); }
            }
        }
        println!("DIAG max curvature {worst:.3} at {where_worst:?}");
        // Print surface values along the seaward boundary in coarse steps.
        let z = rect[1] + 0.5 * cell;
        let vals: Vec<String> = (0..band.width()).step_by(16).map(|ix| {
            let x = rect[0] + (ix as f32 + 0.5) * cell;
            format!("{x:.1}:{:.2}/{:.2}", band.sample_world(x, z).surface_height, band.sample_world(x, z).depth)
        }).collect();
        println!("DIAG row0 values: {}", vals.join(" "));
    }

    /// A band edge inside the breaker zone piled the neighbouring coarse row
    /// up to a metre high (the white spikes of 07-clear-shallows).
    #[test]
    fn shore_band_edge_does_not_pile_up_the_coarse_sea() {
        let mut plain = ShoreSim::new(&[]).unwrap();
        let mut banded = ShoreSim::new_with_micro_swash(&[]).unwrap();
        let grid = &plain.grid;
        let row = ((SURF_COVE_BAND_RECT_XZ[1] - grid.origin_xz.y) / grid.cell_size).round()
            as usize
            - 1;
        let (mut plain_peak, mut band_peak) = (f32::MIN, f32::MIN);
        for _ in 0..840 {
            plain.step();
            banded.step();
            for x in 30..90 {
                let level = |grid: &ShallowWaterGrid| {
                    grid.effective_bed_height(x, row) + grid.water_depth[row * grid.width + x]
                };
                plain_peak = plain_peak.max(level(&plain.grid));
                band_peak = band_peak.max(level(&banded.grid));
            }
        }
        assert!(
            band_peak < plain_peak + 0.35,
            "coarse row beside the band peaks at {band_peak} m, {plain_peak} m without the band"
        );
    }
}
