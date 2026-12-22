// SPDX-License-Identifier: MPL-2.0

use std::f32::consts::TAU;

use bevy_math::{Vec2, Vec3};
use foreplay_player::rock_water::{RockWaterMesh, RockWaterObstacles};
use foreplay_terrain::shore_contact::{
    ShoreContactConfig, ShoreContactField, ShoreContactSample, ShoreFoamConfig, ShoreFoamField,
    ShoreMemorySnapshot, WetForcing,
};
use neptune::ShallowWaterGrid;

use super::shore_band::{
    BandLedger, BandReceipt, BandSample, SURF_COVE_BAND_CELL_M, SURF_COVE_BAND_RECT_XZ, ShoreBand,
};

const CELL: f32 = 0.4;
const WIDTH: usize = 120;
const HEIGHT: usize = 80;
const ORIGIN: Vec2 = Vec2::new(-24.0, -24.0);
const WAVE_SPEED: f32 = 5.02;
const WAVE_PERIOD: f32 = 5.6;
const SPONGE_ROWS: usize = 11;
const OVERTOP_STAGE: f32 = 0.55;
const MIN_WET: f32 = 0.018;
pub(super) const DT: f32 = 1.0 / 60.0;

// Suspended-sediment optical scalar. Same Manning boundary-shear relation and
// grain threshold as ShoreBed's bedload (mpm sand, 0.3 mm) so the turbidity is
// sourced by the same energetic flow that moves the bed, never a constant.
// It is a bounded diagnostic/optical state only: it never feeds the solver.
const SEDIMENT_GRAVITY: f32 = 9.81;
const SEDIMENT_WATER_DENSITY: f32 = 1000.0;
const SEDIMENT_GRAIN_DENSITY: f32 = 2650.0;
const SEDIMENT_MANNING_N: f32 = 0.025;
const SEDIMENT_GRAIN_M: f32 = 0.0003;
const SEDIMENT_SHIELDS_CRITICAL: f32 = 0.047;
const SEDIMENT_TAU_CRITICAL_PA: f32 = SEDIMENT_SHIELDS_CRITICAL
    * (SEDIMENT_GRAIN_DENSITY - SEDIMENT_WATER_DENSITY)
    * SEDIMENT_GRAVITY
    * SEDIMENT_GRAIN_M;
const SEDIMENT_SOURCE_PER_S: f32 = 0.35;
const SEDIMENT_DECAY_PER_S: f32 = 0.22;
const SEDIMENT_MAX: f32 = 0.65;
const SEDIMENT_MIN_DEPTH_M: f32 = 0.02;
const SEDIMENT_MAX_EXCESS: f32 = 4.0;

/// Metre-space beach bathymetry, shared by render and the Neptune reach.
pub(super) fn bed_height(x: f32, z: f32) -> f32 {
    let shore_shift = 0.38 * (x * 0.21).sin() + 0.18 * (x * 0.63).sin();
    let swash_bars = 0.073 * ((z + 1.1) * 1.9 + x * 0.14).cos() * (-0.12 * (z + 3.0).abs()).exp();
    (0.15 * (z + shore_shift) + swash_bars).max(-2.57)
}

/// The incoming long wave, in metres above still water. Its phase matches the
/// Neptune relaxation strip. The x term breaks up the crest along the beach.
pub(super) fn offshore_wave(x: f32, z: f32, time_s: f32) -> f32 {
    let phase = (time_s - (z - ORIGIN.y) / WAVE_SPEED) * (TAU / WAVE_PERIOD)
        + 0.17 * (x * 0.27).sin()
        + 0.062 * x;
    let envelope = 0.94 + 0.09 * (x * 0.19).cos();
    envelope * (0.61 * phase.cos() + 0.17 * (2.0 * phase - 0.35).cos())
        + 0.10 * (0.55 * phase + x * 0.27 + 0.4).cos()
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Impact {
    pub position: Vec3,
    pub strength: f32,
    pub normal: Vec3,
    pub velocity: Vec3,
    pub rock_id: u64,
}

struct RockContact {
    id: u64,
    /// Grid faces on the offshore side of the committed triangles, ordered
    /// along the shoreline.
    faces: Vec<ContactFace>,
    wet_height: f32,
    cooldown: f32,
    energy: f32,
}

struct ContactFace {
    column: usize,
    row: usize,
    point: Vec2,
    normal: Vec3,
    current_stage: f32,
    film: WetLayer,
    pores: WetLayer,
}

struct WetLayer {
    top: f32,
    amount: f32,
}

impl WetLayer {
    fn dry() -> Self {
        Self {
            top: -0.25,
            amount: 0.0,
        }
    }

    fn recede(&mut self, keep: f32, vertical_rate: f32) {
        self.amount *= keep;
        self.top = (self.top - vertical_rate * DT).max(-0.25);
    }

    fn deposit(&mut self, top: f32, amount: f32) {
        self.top = self.top.max(top);
        self.amount = self.amount.max(amount);
    }

    fn sample(&self, y: f32, width: f32) -> f32 {
        self.amount * ((self.top - y + 0.02) / width).clamp(0.0, 1.0)
    }
}

pub(super) struct ShoreSim {
    pub grid: ShallowWaterGrid,
    pub tick: u32,
    pub impacts: Vec<Impact>,
    pub boundary_volume_m3: f64,
    pub initial_volume_m3: f64,
    pub impact_count: u32,
    pub submerged_rock_cells: usize,
    pub solid_rock_cells: usize,
    rock_contacts: Vec<RockContact>,
    foam_before: Vec<f32>,
    foam_advected: Vec<f32>,
    /// Persistent two-layer sand contact memory. Sole source of sand wetness.
    contact: ShoreContactField,
    /// Stranded dry-sand foam residue (the wet foam stays in `grid.foam`).
    foam_residue: ShoreFoamField,
    /// Diagnostics refreshed every tick.
    pub stranded_foam_cells: usize,
    pub peak_stranded_foam: f32,
    /// Bounded suspended-sediment optical density (`0..=SEDIMENT_MAX`) from
    /// Manning boundary shear, decaying over a few seconds when flow stops.
    sediment: Vec<f32>,
    pub peak_sediment: f32,
    /// Verification switch: false freezes the contact field to prove that the
    /// sand field never feeds back into water depth, flux or volume.
    pub contact_feedback: bool,
    /// Optional nested fine swash band. Off by default: the coarse-only path,
    /// existing ledger and gates are unchanged unless `enable_micro_swash` is
    /// called. While enabled, coarse cells inside the band rectangle are owned
    /// by the band (the band seed/absorb removes their water).
    micro_band: Option<ShoreBand>,
    /// Receipt from the most recent band tick.
    micro_receipt: Option<BandReceipt>,
}

impl ShoreSim {
    pub(super) fn new(rocks: &[RockWaterMesh<'_>]) -> Result<Self, String> {
        let mut grid = ShallowWaterGrid::new(WIDTH, HEIGHT, CELL, ORIGIN, 0.0);
        grid.flux_damping = 0.14;
        grid.shoreline_foam_depth = 0.19;
        grid.foam_decay = 0.73;
        for row in 0..HEIGHT {
            for column in 0..WIDTH {
                let point = grid.cell_world_center(column, row);
                grid.bed_height[row * WIDTH + column] = bed_height(point.x, point.y);
            }
        }

        let mut obstacle_layer = RockWaterObstacles::new(&grid)?;
        let mut rock_contacts = Vec::with_capacity(rocks.len());
        for &rock in rocks {
            // Collect this rock's exact raster cells before composing obstacles
            // in the live reach. This only runs while constructing the scene.
            let mut stamp_grid = grid.clone();
            stamp_grid.set_obstacle_mask(None);
            let mut stamp = RockWaterObstacles::new(&stamp_grid)?;
            stamp.upsert(&mut stamp_grid, rock, |_| OVERTOP_STAGE)?;
            let mut outline = Vec::new();
            if let Some(mask) = &stamp_grid.obstacle_mask {
                for column in 0..WIDTH {
                    if let Some(row) = (2..HEIGHT)
                        .find(|row| mask.obstacle_height[row * WIDTH + column].is_finite())
                    {
                        outline.push((column, row - 1));
                    }
                }
            }
            if !outline.is_empty() {
                let mut faces = Vec::with_capacity(outline.len());
                for (i, &(column, row)) in outline.iter().enumerate() {
                    let (ax, az) = outline[i.saturating_sub(2)];
                    let (bx, bz) = outline[(i + 2).min(outline.len() - 1)];
                    let slope = (bz as f32 - az as f32) / (bx - ax).max(1) as f32;
                    let normal = Vec3::new(slope.clamp(-1.65, 1.65), 0.0, -1.0).normalize();
                    let point = grid.cell_world_center(column, row) + Vec2::Y * (0.50 * CELL);
                    faces.push(ContactFace {
                        column,
                        row,
                        point,
                        normal,
                        current_stage: -0.25,
                        film: WetLayer::dry(),
                        pores: WetLayer::dry(),
                    });
                }
                rock_contacts.push(RockContact {
                    id: rock.id,
                    faces,
                    wet_height: -0.15,
                    cooldown: 0.0,
                    energy: 0.0,
                });
            }
            obstacle_layer.upsert(&mut grid, rock, |_| OVERTOP_STAGE)?;
        }

        let mut solid_rock_cells = 0;
        let mut submerged_rock_cells = 0;
        for row in 0..HEIGHT {
            for column in 0..WIDTH {
                let index = row * WIDTH + column;
                if grid.is_cell_solid(column, row) {
                    solid_rock_cells += 1;
                    continue;
                }
                let bed = grid.effective_bed_height(column, row);
                submerged_rock_cells += usize::from(bed > grid.bed_height[index]);
                grid.water_depth[index] = (-bed).max(0.0);
            }
        }
        let initial_volume_m3 = volume_m3(&grid);

        let mut contact_config = ShoreContactConfig::default();
        contact_config.width = WIDTH;
        contact_config.height = HEIGHT;
        contact_config.cell_size_m = CELL;
        contact_config.origin_m = [ORIGIN.x, ORIGIN.y];
        contact_config.sea_level_m = 0.0;
        let contact = ShoreContactField::new(contact_config, &grid.bed_height)
            .map_err(|err| format!("shore contact field: {err}"))?;
        let foam_residue = ShoreFoamField::new(WIDTH, HEIGHT, ShoreFoamConfig::default())
            .map_err(|err| format!("shore foam residue field: {err}"))?;

        Ok(Self {
            grid,
            tick: 0,
            impacts: Vec::with_capacity(rocks.len()),
            boundary_volume_m3: 0.0,
            initial_volume_m3,
            impact_count: 0,
            submerged_rock_cells,
            solid_rock_cells,
            rock_contacts,
            foam_before: vec![0.0; WIDTH * HEIGHT],
            foam_advected: vec![0.0; WIDTH * HEIGHT],
            contact,
            foam_residue,
            stranded_foam_cells: 0,
            peak_stranded_foam: 0.0,
            sediment: vec![0.0; WIDTH * HEIGHT],
            peak_sediment: 0.0,
            contact_feedback: true,
            micro_band: None,
            micro_receipt: None,
        })
    }

    /// Same as [`Self::new`] but turns the nested fine swash band on. This is
    /// a sim-side switch: renderer and contact consumers must sample the band
    /// through the `band_*` accessors before this is used in `Study::sync`.
    pub(super) fn new_with_micro_swash(rocks: &[RockWaterMesh<'_>]) -> Result<Self, String> {
        let mut sim = Self::new(rocks)?;
        sim.enable_micro_swash()?;
        Ok(sim)
    }

    /// Turn the nested 0.15 m swash band on, seeding it conservatively from
    /// the band rectangle's current coarse water. Calling this twice is a
    /// no-op. The coarse volume ledger (`initial_volume_m3`,
    /// `boundary_volume_m3`, `volume_error_m3`) keeps its meaning; the seed is
    /// simply moved from `grid` to the band and appears in the band ledger.
    pub(super) fn enable_micro_swash(&mut self) -> Result<(), String> {
        if self.micro_band.is_some() {
            return Ok(());
        }
        let band = ShoreBand::new(
            SURF_COVE_BAND_RECT_XZ,
            SURF_COVE_BAND_CELL_M,
            &mut self.grid,
        )?;
        self.micro_band = Some(band);
        self.micro_receipt = None;
        Ok(())
    }

    /// True only when the nested fine band is solving the nearshore strip.
    pub(super) fn band_enabled(&self) -> bool {
        self.micro_band.is_some()
    }

    /// Last band tick receipt (all exchanges measured in cubic metres).
    pub(super) fn band_receipt(&self) -> Option<BandReceipt> {
        self.micro_receipt
    }

    /// Cumulative band conservation ledger.
    pub(super) fn band_ledger(&self) -> Option<BandLedger> {
        self.micro_band.as_ref().map(ShoreBand::ledger)
    }

    /// World bounds of the band rectangle `[xmin, zmin, xmax, zmax]`.
    pub(super) fn band_rect_xz(&self) -> Option<[f32; 4]> {
        self.micro_band.as_ref().map(ShoreBand::rect_xz)
    }

    /// Read-only nested band for root wiring (`ShoreBreakers`, contact,
    /// renderer). `None` when the switch is off.
    pub(super) fn micro_band(&self) -> Option<&ShoreBand> {
        self.micro_band.as_ref()
    }

    /// Read-only band sample at a world XZ position. `None` when the band is
    /// off or the point is outside the band rectangle.
    pub(super) fn band_sample_at(&self, x: f32, z: f32) -> Option<BandSample> {
        let band = self.micro_band.as_ref()?;
        let sample = band.sample_world(x, z);
        sample.valid.then_some(sample)
    }

    /// Fine band surface elevation (metres) at a world position, if owned.
    pub(super) fn band_surface_at(&self, x: f32, z: f32) -> Option<f32> {
        self.band_sample_at(x, z)
            .map(|sample| sample.surface_height)
    }

    /// Fine band water depth (metres) at a world position, if owned.
    pub(super) fn band_water_depth_at(&self, x: f32, z: f32) -> Option<f32> {
        self.band_sample_at(x, z).map(|sample| sample.depth)
    }

    /// Fine band breaking signal `0..=1`, if owned. Render/contact hint only.
    pub(super) fn band_breaking_at(&self, x: f32, z: f32) -> Option<f32> {
        self.band_sample_at(x, z).map(|sample| sample.breaking)
    }

    /// Fine band remembered front signal `0..=1`, if owned.
    pub(super) fn band_front_at(&self, x: f32, z: f32) -> Option<f32> {
        self.band_sample_at(x, z).map(|sample| sample.front)
    }

    /// Fine band depth-averaged flow in m/s, if owned.
    pub(super) fn band_flow_at(&self, x: f32, z: f32) -> Option<[f32; 2]> {
        self.band_sample_at(x, z).map(|sample| sample.flow)
    }

    /// Read-only breaking hint for render/contact consumers: the fine band
    /// value inside the band rectangle when enabled, otherwise 0. Never feeds
    /// back into the solver.
    pub(super) fn rendered_breaking(&self, x: f32, z: f32) -> f32 {
        self.band_breaking_at(x, z).unwrap_or(0.0)
    }

    /// Combined coarse + band water volume (m^3). Equals the coarse volume
    /// exactly when the band is disabled.
    pub(super) fn total_volume_m3(&self) -> f64 {
        let band_volume = self
            .micro_band
            .as_ref()
            .map_or(0.0, ShoreBand::total_volume_m3);
        volume_m3(&self.grid) + band_volume
    }

    /// Combined volume closure against the original coarse initial volume and
    /// coarse boundary inflow. Equals `volume_error_m3()` when the band is off.
    pub(super) fn total_volume_error_m3(&self) -> f64 {
        self.total_volume_m3() - self.initial_volume_m3 - self.boundary_volume_m3
    }

    pub(super) fn step(&mut self) {
        self.tick += 1;
        self.impacts.clear();
        self.drive_boundary();
        self.foam_before.copy_from_slice(&self.grid.foam);
        if let Some(band) = self.micro_band.as_mut() {
            // Mirror the fine free surface into the owned coarse cells so the
            // parent solve sees a physical boundary state instead of a dry hole.
            band.prepare_parent_step(&mut self.grid);
        }
        self.grid.step(DT);
        if let Some(band) = self.micro_band.as_mut() {
            // Transfer the measured owned-cell volume delta into the fine
            // solve, advance the band, then publish read-only breaking state.
            self.micro_receipt = Some(band.step(DT, &mut self.grid));
        }
        if self.contact_feedback {
            self.update_contact_memory();
        }
        self.update_sediment();
        self.update_surface_memory();
        self.update_contacts();
    }

    /// Legacy-compatible scalar: the wetter of the film and pore layers.
    /// Camps and the track decal keep using this accessor.
    pub(super) fn wetness_at(&self, x: f32, z: f32) -> f32 {
        self.contact.sample_world(x, z).total
    }

    /// Sampled persistent contact state at a world position in the sim frame.
    pub(super) fn contact_at(&self, x: f32, z: f32) -> ShoreContactSample {
        self.contact.sample_world(x, z)
    }

    /// Fast surface-film layer (`0..=1`).
    pub(super) fn film_at(&self, x: f32, z: f32) -> f32 {
        self.contact.sample_world(x, z).film
    }

    /// Slow pore-water layer (`0..=1`).
    pub(super) fn pore_at(&self, x: f32, z: f32) -> f32 {
        self.contact.sample_world(x, z).pore
    }

    pub(super) fn contact_field(&self) -> &ShoreContactField {
        &self.contact
    }

    pub(super) fn foam_residue(&self) -> &ShoreFoamField {
        &self.foam_residue
    }

    pub(super) fn stranded_foam_total(&self) -> f32 {
        self.foam_residue.total_density()
    }

    pub(super) fn strand_foam_at(&self, column: usize, row: usize) -> f32 {
        self.foam_residue.density()[row * WIDTH + column]
    }

    /// Bilinear stranded foam residue for the renderer: `(density, normalised
    /// age)`. The renderer uses the age to make older residue thinner and more
    /// broken; it is sampled from the same `ShoreFoamField` that ages in sim.
    pub(super) fn stranded_foam_visual_at(&self, x: f32, z: f32) -> (f32, f32) {
        let column = (x - ORIGIN.x) / CELL - 0.5;
        let row = (z - ORIGIN.y) / CELL - 0.5;
        let density = self.foam_residue.sample_cell(column, row);
        let age = sample_grid(self.foam_residue.age_s(), column, row)
            / self.foam_residue.config().max_age_s.max(1.0);
        (density, age.clamp(0.0, 1.0))
    }

    /// Bilinear suspended-sediment optical density at a world xz.
    pub(super) fn sediment_at(&self, x: f32, z: f32) -> f32 {
        let column = (x - ORIGIN.x) / CELL - 0.5;
        let row = (z - ORIGIN.y) / CELL - 0.5;
        sample_grid(&self.sediment, column, row)
    }

    pub(super) fn sediment(&self) -> &[f32] {
        &self.sediment
    }

    /// Bounded optical sediment response for one cell and one fixed tick.
    pub(super) fn update_sediment(&mut self) {
        let grid = &self.grid;
        let sediment = &mut self.sediment;
        let mut peak = self.peak_sediment;
        for index in 0..WIDTH * HEIGHT {
            let column = index % WIDTH;
            let row = index / WIDTH;
            let raw_depth = grid.water_depth[index];
            let depth = if raw_depth.is_finite() {
                raw_depth.max(0.0)
            } else {
                0.0
            };
            let speed = if depth > SEDIMENT_MIN_DEPTH_M && !grid.is_cell_solid(column, row) {
                let qx_before = if column > 0 {
                    grid.flux_x[index - 1]
                } else {
                    0.0
                };
                let qz_before = if row > 0 {
                    grid.flux_z[index - WIDTH]
                } else {
                    0.0
                };
                let velocity_x = 0.5 * (grid.flux_x[index] + qx_before) / depth.max(0.07);
                let velocity_z = 0.5 * (grid.flux_z[index] + qz_before) / depth.max(0.07);
                if velocity_x.is_finite() && velocity_z.is_finite() {
                    (velocity_x * velocity_x + velocity_z * velocity_z).sqrt()
                } else {
                    0.0
                }
            } else {
                0.0
            };
            sediment[index] = sediment_next(sediment[index], depth, speed, DT);
            peak = peak.max(sediment[index]);
        }
        self.peak_sediment = peak;
    }

    /// Whole contact + foam-residue state for save slots and restore tests.
    pub(super) fn memory_snapshot(&self) -> ShoreMemorySnapshot {
        ShoreMemorySnapshot {
            contact: self.contact.snapshot(),
            foam: self.foam_residue.snapshot(),
        }
    }

    /// Restore the persistent contact + foam-residue state. Validated by the
    /// fields themselves; no water state is replaced here.
    pub(super) fn restore_memory(&mut self, snapshot: ShoreMemorySnapshot) -> Result<(), String> {
        let contact =
            ShoreContactField::restore(snapshot.contact).map_err(|err| err.to_string())?;
        let foam = ShoreFoamField::restore(snapshot.foam).map_err(|err| err.to_string())?;
        if contact.width() != WIDTH
            || contact.height() != HEIGHT
            || foam.width() != WIDTH
            || foam.height() != HEIGHT
        {
            return Err("shore contact snapshot dimensions do not match the Surf Cove grid".into());
        }
        self.contact = contact;
        self.foam_residue = foam;
        Ok(())
    }

    /// Highest still-damp point on the windward portion of a rock, in metres.
    /// Falls slowly after the contact stage recedes.
    pub(super) fn rock_wet_height(&self, id: u64) -> f32 {
        self.rock_contacts
            .iter()
            .find(|contact| contact.id == id)
            .map_or(-0.15, |contact| contact.wet_height)
    }

    /// Sample the free film and porous stain on the rendered rock. Positions
    /// use the simulation's metre frame, and the normal comes from the mesh.
    pub(super) fn rock_wetness(&self, id: u64, position: Vec3, normal: Vec3, porosity: f32) -> f32 {
        let Some(contact) = self.rock_contacts.iter().find(|contact| contact.id == id) else {
            return 0.0;
        };
        let front = contact
            .faces
            .partition_point(|face| face.point.x < position.x);
        let lo = front.saturating_sub(3);
        let hi = (front + 3).min(contact.faces.len());
        let porosity = porosity.clamp(0.0, 1.0);
        let mut accumulated = 0.0;
        let mut weights = 0.0;
        for face in &contact.faces[lo..hi] {
            let weight = (1.0 - (position.x - face.point.x).abs() / 1.05)
                .max(0.0)
                .powi(2);
            let behind = (Vec3::new(face.point.x, position.y, face.point.y) - position)
                .dot(face.normal)
                .max(0.0);
            let exposure =
                (0.20 + 0.73 * normal.dot(face.normal).max(0.0) + 0.31 * normal.y.max(0.0))
                    .min(1.0);
            let falloff = (1.0 / (1.0 + 0.90 * behind * behind)) * (0.32 + 0.68 * exposure);
            let y = position.y;
            let direct = ((face.current_stage - y) / 0.13 + 0.55).clamp(0.0, 1.0);
            let free_film = face.film.sample(y, 0.22) * (0.95 - 0.25 * porosity);
            let stain = face.pores.sample(y, 0.37) * (0.38 + 0.57 * porosity);
            let visible = (direct.max(free_film) + stain * (1.0 - free_film)).min(1.0);
            accumulated += weight * falloff * visible;
            weights += weight;
        }
        // Below sea level oblique water can wet the lee as well. The
        // measured face memory dominates the exposed impact and splash band.
        let immersion = ((-position.y - 0.035) / 0.32).clamp(0.0, 1.0) * 0.57;
        immersion.max(accumulated / weights.max(0.45))
    }

    pub(super) fn volume_error_m3(&self) -> f64 {
        volume_m3(&self.grid) - self.initial_volume_m3 - self.boundary_volume_m3
    }

    fn drive_boundary(&mut self) {
        let time_s = self.tick as f32 * DT;
        let ramp = (time_s / 1.35).min(1.0);
        let mut net_depth = 0.0_f64;
        for row in 0..SPONGE_ROWS {
            let fraction = 1.0 - row as f32 / SPONGE_ROWS as f32;
            let response = 1.0 - (-14.0 * DT * fraction * fraction).exp();
            for column in 0..WIDTH {
                let index = row * WIDTH + column;
                let point = self.grid.cell_world_center(column, row);
                let eta = ramp * offshore_wave(point.x, point.y, time_s);
                let depth = &mut self.grid.water_depth[index];
                let old = *depth;
                let target = (eta - self.grid.bed_height[index]).max(0.0);
                *depth += (target - *depth) * response;
                net_depth += f64::from(*depth) - f64::from(old);
                let target_flux =
                    WAVE_SPEED * ramp * offshore_wave(point.x, point.y + 0.5 * CELL, time_s);
                self.grid.flux_z[index] += (target_flux - self.grid.flux_z[index]) * response;
            }
        }
        self.boundary_volume_m3 += net_depth * f64::from(CELL).powi(2);
    }

    /// Advance the persistent sand contact field from the solved water sample.
    /// Neptune's depth and depth-averaged speed are the only forcing; the field
    /// never writes back into the water solver.
    fn update_contact_memory(&mut self) {
        let grid = &self.grid;
        let contact = &mut self.contact;
        contact
            .step(DT, |index| {
                let column = index % WIDTH;
                let row = index / WIDTH;
                let raw_depth = grid.water_depth[index];
                let depth = if raw_depth.is_finite() {
                    raw_depth.max(0.0)
                } else {
                    0.0
                };
                let qx_before = if column > 0 {
                    grid.flux_x[index - 1]
                } else {
                    0.0
                };
                let qz_before = if row > 0 {
                    grid.flux_z[index - WIDTH]
                } else {
                    0.0
                };
                let velocity_x = 0.5 * (grid.flux_x[index] + qx_before) / depth.max(0.07);
                let velocity_z = 0.5 * (grid.flux_z[index] + qz_before) / depth.max(0.07);
                let speed = if velocity_x.is_finite() && velocity_z.is_finite() {
                    (velocity_x * velocity_x + velocity_z * velocity_z).sqrt()
                } else {
                    0.0
                };
                WetForcing {
                    depth_m: depth,
                    speed_mps: speed,
                    blocked: grid.is_cell_solid(column, row),
                }
            })
            .expect("shore contact forcing is finite and dt is fixed");
    }

    fn update_surface_memory(&mut self) {
        let foam_keep = (-self.grid.foam_decay * DT).exp();
        let strand_fraction = self.foam_residue.config().strand_fraction;
        self.stranded_foam_cells = 0;
        for row in 0..HEIGHT {
            for column in 0..WIDTH {
                let index = row * WIDTH + column;
                let depth = self.grid.water_depth[index];
                let is_wet = depth > MIN_WET && !self.grid.is_cell_solid(column, row);
                if !is_wet {
                    // Dry sand keeps a bounded share of the foam that was here
                    // before the cell drained. Older residue keeps aging; it is
                    // no longer wiped to zero on the first dry tick.
                    let deposit = self.foam_before[index].max(0.0) * foam_keep * strand_fraction;
                    self.foam_advected[index] = 0.0;
                    self.foam_residue
                        .apply(index, DT, false, deposit)
                        .expect("valid foam residue step");
                    let residue = self.foam_residue.density()[index];
                    if residue > 0.05 && self.foam_residue.is_stranded()[index] != 0 {
                        self.stranded_foam_cells += 1;
                    }
                    self.peak_stranded_foam = self.peak_stranded_foam.max(residue);
                    continue;
                }
                let qx_before = if column > 0 {
                    self.grid.flux_x[index - 1]
                } else {
                    0.0
                };
                let qz_before = if row > 0 {
                    self.grid.flux_z[index - WIDTH]
                } else {
                    0.0
                };
                let velocity_x = 0.5 * (self.grid.flux_x[index] + qx_before) / depth.max(0.07);
                let velocity_z = 0.5 * (self.grid.flux_z[index] + qz_before) / depth.max(0.07);
                let travel = DT / CELL;
                let transported = sample_grid(
                    &self.foam_before,
                    column as f32 - travel * velocity_x.clamp(-7.0, 7.0),
                    row as f32 - travel * velocity_z.clamp(-7.0, 7.0),
                );
                let source = (self.grid.foam[index] - self.foam_before[index] * foam_keep).max(0.0);
                // The moving boundary is opaque where a shallow, fast wash
                // first spreads onto dry sand. It weakens with the backwash.
                let edge =
                    (1.0 - depth / 0.14).clamp(0.0, 1.0) * velocity_z.max(0.0).min(2.0) * DT * 1.4;
                // Residue that is covered again is resuspended into the same
                // advected surface foam, so there is only one live foam field.
                let lifted = self
                    .foam_residue
                    .apply(index, DT, true, 0.0)
                    .expect("valid foam residue step");
                self.foam_advected[index] =
                    (transported * foam_keep + source + edge + lifted).clamp(0.0, 1.0);
            }
        }
        self.foam_residue.mark_stepped();
        std::mem::swap(&mut self.foam_advected, &mut self.grid.foam);
    }

    fn update_contacts(&mut self) {
        let grid = &mut self.grid;
        let film_keep = (-DT / 1.55).exp();
        let pore_keep = (-DT / 7.5).exp();
        for contact in &mut self.rock_contacts {
            contact.cooldown = (contact.cooldown - DT).max(0.0);
            let mut found = None;
            let mut wet_stage = -0.15_f32;
            let mut max_energy = 0.0_f32;
            for face in &mut contact.faces {
                face.film.recede(film_keep, 0.24);
                face.pores.recede(pore_keep, 0.065);
                face.current_stage = -0.25;
                let ContactFace { column, row, .. } = *face;
                let index = row * WIDTH + column;
                let depth = grid.water_depth[index];
                if depth < MIN_WET || grid.is_cell_solid(column, row) {
                    continue;
                }
                let stage = grid.surface_elevation(column, row);
                face.current_stage = stage;
                wet_stage = wet_stage.max(stage);
                if stage >= face.film.top - 0.045 {
                    face.film.deposit(stage, 0.87);
                }
                if stage >= face.pores.top - 0.05 {
                    face.pores.deposit(stage, 0.62);
                }
                // Fetch the approaching face. The face against a solid wall
                // has already been zeroed by Neptune's obstacle boundary.
                let left = if column > 0 {
                    grid.flux_x[index - 1]
                } else {
                    0.0
                };
                let velocity = Vec3::new(
                    0.5 * (grid.flux_x[index] + left),
                    0.0,
                    grid.flux_z[index - WIDTH],
                ) / depth.max(0.08);
                let entering = -velocity.dot(face.normal);
                let entering = entering.max(0.0);
                let energy = (0.14 + stage).clamp(0.0, 0.75) * depth.sqrt() * entering;
                if energy > max_energy {
                    max_energy = energy;
                    found = Some((
                        index,
                        Vec3::new(face.point.x, stage + 0.04, face.point.y - 0.02),
                        face.normal,
                        velocity,
                    ));
                }
            }
            contact.wet_height = wet_stage.max(contact.wet_height - DT * 0.18);
            let previously_below_threshold = contact.energy < 0.17;
            contact.energy = contact.energy * 0.77 + max_energy * 0.23;
            if contact.cooldown == 0.0
                && previously_below_threshold
                && contact.energy >= 0.17
                && let Some((index, position, normal, velocity)) = found
            {
                let strength = (max_energy * 1.8).clamp(0.24, 1.3);
                self.impacts.push(Impact {
                    position,
                    strength,
                    normal,
                    velocity,
                    rock_id: contact.id,
                });
                contact.cooldown = 1.25;
                contact.wet_height = contact.wet_height.max(position.y + strength * 0.36);
                let hit = Vec2::new(position.x, position.z);
                let radius = 0.52 + strength * 0.85;
                for face in &mut contact.faces {
                    let falloff =
                        (1.0 - hit.distance_squared(face.point) / radius.powi(2)).max(0.0);
                    if falloff > 0.0 {
                        let top = position.y + strength * falloff * 0.62;
                        face.film.deposit(top, falloff * 0.99);
                        face.pores.deposit(top - 0.075, falloff * 0.74);
                    }
                }
                grid.foam[index] = (grid.foam[index] + strength * 0.85).min(1.0);
                self.impact_count += 1;
            }
        }
    }
}

fn volume_m3(grid: &ShallowWaterGrid) -> f64 {
    grid.water_depth
        .iter()
        .map(|&depth| f64::from(depth))
        .sum::<f64>()
        * f64::from(grid.cell_size).powi(2)
}

/// One fixed tick of the bounded suspended-sediment scalar. Source is the
/// Manning boundary shear above the same critical shear ShoreBed uses for
/// sand; still/shallow water contributes nothing and the state decays in a
/// few seconds after the flow stops. Never feeds back into the water solver.
pub(super) fn sediment_next(current: f32, depth: f32, speed: f32, dt: f32) -> f32 {
    let keep = (-dt * SEDIMENT_DECAY_PER_S).exp();
    if !current.is_finite() || !depth.is_finite() || !speed.is_finite() {
        return 0.0;
    }
    let mut value = current.max(0.0) * keep;
    if depth >= SEDIMENT_MIN_DEPTH_M && speed > 0.0 {
        let u_star_sq =
            SEDIMENT_GRAVITY * SEDIMENT_MANNING_N * SEDIMENT_MANNING_N * speed * speed / depth.cbrt();
        let tau = SEDIMENT_WATER_DENSITY * u_star_sq;
        let excess = ((tau - SEDIMENT_TAU_CRITICAL_PA) / SEDIMENT_TAU_CRITICAL_PA)
            .clamp(0.0, SEDIMENT_MAX_EXCESS)
            / SEDIMENT_MAX_EXCESS;
        if excess > 0.0 {
            value += SEDIMENT_SOURCE_PER_S * excess.powf(1.5) * dt;
        }
    }
    value.clamp(0.0, SEDIMENT_MAX)
}

fn sample_grid(field: &[f32], column: f32, row: f32) -> f32 {
    let x = column.clamp(0.0, (WIDTH - 1) as f32);
    let z = row.clamp(0.0, (HEIGHT - 1) as f32);
    let left = x.floor() as usize;
    let upper = z.floor() as usize;
    let right = (left + 1).min(WIDTH - 1);
    let lower = (upper + 1).min(HEIGHT - 1);
    let t = x.fract();
    let s = z.fract();
    (field[upper * WIDTH + left] * (1.0 - t) + field[upper * WIDTH + right] * t) * (1.0 - s)
        + (field[lower * WIDTH + left] * (1.0 - t) + field[lower * WIDTH + right] * t) * s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocks_deflect_the_breaker_and_swash_leaves_a_wet_band() {
        let box_top = |x: f32, z: f32, half_x: f32, half_z: f32, y: f32| {
            [
                Vec3::new(x - half_x, y, z - half_z),
                Vec3::new(x + half_x, y, z - half_z),
                Vec3::new(x - half_x, y, z + half_z),
                Vec3::new(x + half_x, y, z + half_z),
            ]
        };
        let indices = [0, 1, 2, 1, 3, 2];
        let tall = box_top(-6.5, -5.7, 2.0, 1.2, 2.0);
        let low = box_top(1.8, -4.8, 1.05, 0.7, 0.3);
        let third = box_top(5.8, -7.8, 1.35, 1.0, 0.9);
        let rocks = [
            RockWaterMesh {
                id: 1,
                positions: &tall,
                indices: &indices,
            },
            RockWaterMesh {
                id: 2,
                positions: &low,
                indices: &indices,
            },
            RockWaterMesh {
                id: 3,
                positions: &third,
                indices: &indices,
            },
        ];
        let mut sim = ShoreSim::new(&rocks).unwrap();
        assert!(sim.solid_rock_cells > 20);
        assert!(sim.submerged_rock_cells > 6);

        let probe = |sim: &ShoreSim| {
            let column = WIDTH / 2;
            let row = ((1.2 - ORIGIN.y) / CELL) as usize;
            let index = row * WIDTH + column;
            (
                sim.grid.water_depth[index],
                sim.grid.flux_z[index],
                sim.grid.foam[index],
            )
        };
        let mut peak_depth = 0.0_f32;
        let mut peak_foam = 0.0_f32;
        let mut saw_backwash = false;
        let mut strong_impact = false;
        let mut measured_tall_impact = false;
        for _ in 0..660 {
            sim.step();
            let (depth, flux, foam) = probe(&sim);
            peak_depth = peak_depth.max(depth);
            peak_foam = peak_foam.max(foam);
            saw_backwash |= depth > MIN_WET && flux < -0.015;
            strong_impact |= sim
                .impacts
                .iter()
                .any(|impact| impact.strength > 0.4 && impact.position.z < -4.0);
            measured_tall_impact |= sim.impacts.iter().any(|impact| {
                impact.rock_id == 1
                    && impact.normal.z < -0.5
                    && impact.velocity.dot(impact.normal) < -0.25
            });
        }
        assert!(peak_depth > 0.10);
        assert!(peak_foam > 0.15);
        assert!(saw_backwash);
        assert!(strong_impact);
        assert!(measured_tall_impact);
        assert!(probe(&sim).0 < MIN_WET);
        assert!(sim.wetness_at(0.0, 1.2) > 0.6);
        assert!(sim.rock_wet_height(1) > 0.5);
        let windward = Vec3::new(-6.6, 0.31, -6.8);
        let leeward = Vec3::new(-6.6, 0.31, -4.6);
        let exposed = sim.rock_wetness(1, windward, -Vec3::Z, 0.74);
        let sheltered = sim.rock_wetness(1, leeward, Vec3::Z, 0.74);
        assert!(
            exposed > 0.12 && exposed > 2.0 * sheltered,
            "{exposed} versus {sheltered}"
        );
        assert!(sim.volume_error_m3().abs() < 0.003);
    }

    #[test]
    fn free_film_recedes_before_pore_stain() {
        let mut film = WetLayer::dry();
        let mut pores = WetLayer::dry();
        film.deposit(0.62, 1.0);
        pores.deposit(0.55, 0.74);
        for _ in 0..120 {
            film.recede((-DT / 1.55).exp(), 0.24);
            pores.recede((-DT / 7.5).exp(), 0.065);
        }
        assert!(film.sample(0.29, 0.22) < 0.02);
        assert!(pores.sample(0.29, 0.37) > 0.20);
    }

    #[test]
    fn suspended_sediment_is_flow_sourced_bounded_and_decays() {
        // Still water stays exactly at zero: no constant/background turbidity.
        let mut still = 0.0_f32;
        for _ in 0..600 {
            still = sediment_next(still, 0.25, 0.0, DT);
        }
        assert_eq!(still, 0.0);
        // Sub-critical flow also does not inject sediment.
        let mut quiet = 0.0_f32;
        for _ in 0..600 {
            quiet = sediment_next(quiet, 0.25, 0.2, DT);
        }
        assert_eq!(quiet, 0.0);

        // Higher shear (speed) produces a higher suspended-sediment scalar.
        let mut slow = 0.0_f32;
        let mut fast = 0.0_f32;
        for _ in 0..300 {
            slow = sediment_next(slow, 0.12, 0.65, DT);
            fast = sediment_next(fast, 0.12, 1.1, DT);
        }
        assert!(slow > 0.0, "slow flow never suspended sediment");
        assert!(fast > slow, "{fast} versus {slow}");

        // Persistent forcing stays bounded; the same shear in shallower water
        // (higher bed stress) is not weaker.
        let mut storm = 0.0_f32;
        let mut deep = 0.0_f32;
        for _ in 0..20_000 {
            storm = sediment_next(storm, 0.03, 4.0, DT);
            deep = sediment_next(deep, 0.8, 0.8, DT);
        }
        assert!(storm > 0.0 && storm <= SEDIMENT_MAX + 1e-6);
        assert!(deep <= SEDIMENT_MAX + 1e-6);
        let mut shallow = 0.0_f32;
        let mut deep_flow = 0.0_f32;
        for _ in 0..600 {
            shallow = sediment_next(shallow, 0.05, 0.8, DT);
            deep_flow = sediment_next(deep_flow, 0.8, 0.8, DT);
        }
        assert!(shallow > deep_flow, "{shallow} versus {deep_flow}");

        // After the flow stops the optical state decays over a few seconds.
        let mut settling = fast;
        for _ in 0..(30 * 60) {
            settling = sediment_next(settling, 0.12, 0.0, DT);
        }
        assert!(settling < fast * 0.01, "{settling} versus {fast}");
        // Invalid inputs cannot poison the scalar.
        assert_eq!(sediment_next(f32::NAN, 0.1, 1.0, DT), 0.0);
        assert_eq!(sediment_next(0.3, f32::INFINITY, 1.0, DT), 0.0);
    }
}
