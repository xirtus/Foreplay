// SPDX-License-Identifier: MPL-2.0

//! Surf Cove rock and swash study using the native island render passes.

use std::{fs, path::Path, sync::Arc, time::Instant};

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_core::rock_forge::cook_rock_recipe;
use foreplay_ir::rock_recipe::{RockRecipe, RockSilhouette};
use foreplay_render::water::OceanWaveField;
use foreplay_terrain::shore_contact::ShoreMemorySnapshot;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use super::shore_drift::ShoreDrift;
use super::{
    pcg_flora::GrassInstance,
    renderer::{IslandRenderer, TIMED_PASSES, shore_lens::LensFilm},
    rocky_shore_sim::{DT, ShoreSim, bed_height, calm_sea, offshore_wave, sea_height},
    shore_bed::{self, ShoreBed},
    shore_breakers::ShoreBreakers,
    shore_camps::{
        CAMP_ANCHORS, CampAnchor, CampConditions, CampId, RestOutcome, assess_rest, select_rest,
    },
    shore_checkpoint,
    shore_dragon::ShoreDragon,
    shore_hearth::ShoreHearth,
    shore_landscape::{self, terrain_height},
    shore_residue::{self, ResidueMesh},
    shore_rockforge::{Rock, cook_rocks},
    shore_tracks::{FootPlacement, TrackTrail},
    shore_weather::{self, WeatherSample},
    types::{CameraFrame, IslandVertex, SURF_COVE_POS, TranslucentVertex, WeatherPreset},
};

const ROCK_MATERIAL: u32 = 20;
const BEACH_MATERIAL: u32 = 21;
const CAMP_TIMBER: u32 = 24;
const CHARCOAL: u32 = 25;
const WATER: u32 = 5;
const SPRAY: u32 = 6;
const MAX_SPRAY: usize = 1650;

#[derive(Clone, Copy)]
struct Droplet {
    pos: Vec3,
    velocity: Vec3,
    life: f32,
    age: f32,
    radius: f32,
    opacity: f32,
}

/// Opt-in T1 nested swash band. Off unless the environment asks for it:
/// `FOREPLAY_SHORE_MICRO=1` (also accepts `true` / `on`).
/// Width of the band overlay's blend skirt outside the band rect, metres.
const BAND_SKIRT_M: f32 = 1.2;
/// The overlay reaches this far past the skirt with the pure coarse surface,
/// at least one coarse water triangle, so trimmed coarse triangles leave no gap.
const BAND_SKIRT_OVERLAP_M: f32 = 0.45;

/// The fine swash band is on by default; `FOREPLAY_SHORE_MICRO=0` keeps the
/// coarse-only sheet for comparison.
fn micro_swash_requested() -> bool {
    !matches!(
        std::env::var("FOREPLAY_SHORE_MICRO").ok().as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

struct Study {
    sim: ShoreSim,
    solid: Vec<IslandVertex>,
    solid_indices: Vec<u32>,
    beach_end: usize,
    wet_mesh_end: usize,
    grass: Vec<GrassInstance>,
    tracks: TrackTrail,
    /// Authoritative T5 granular bed (0.10 m height delta) over the Neptune reach.
    bed: ShoreBed,
    /// Base height and normal of the refined beach vertices (restored every sync).
    bed_mesh_base_y: Vec<f32>,
    bed_mesh_base_normal: Vec<Vec3>,
    /// T5 water feedback switch. True for verify/live play; the capture harness
    /// disables it so the ocean look stays identical to pre-T5 while the bed
    /// field, its ledger and the footprint geometry still evolve/render.
    bed_water_feedback: bool,
    rock_ranges: Vec<(u64, std::ops::Range<usize>)>,
    water: Vec<TranslucentVertex>,
    water_count: usize,
    water_indices: Vec<u32>,
    water_index_count: usize,
    /// Pre-T5 0.40 m water lattice: its own base ground height per vertex.
    /// (The solid beach mesh is refined to 0.10 m; the translucent water
    /// sheet keeps the original coarse topology so its look is unchanged.)
    water_base_y: Vec<f32>,
    ocean: OceanWaveField,
    /// Foam pattern coordinates carried by the fine band (visual only).
    drift: Option<ShoreDrift>,
    spray: Vec<Droplet>,
    breakers: ShoreBreakers,
    /// Dedicated stranded-foam residue patch mesh, rebuilt from
    /// `ShoreSim::foam_residue()` every sync. Never sourced from the water sheet.
    residue_mesh: ResidueMesh,
    visible_crest: Option<f32>,
    dragon: ShoreDragon,
    hearths: [ShoreHearth; 3],
    weather: WeatherSample,
    fuel: bool,
    fuel_changes: Vec<u32>,
    film: bool,
    strikes: Vec<u32>,
    furthest_wash: f32,
    smallest_wash: f32,
    fastest_inflow: f32,
    fastest_return: f32,
    peak_foam: f32,
    peak_damp_above_water: f32,
    /// Water on the camera glass after a near-field wave splash (~2 s drain).
    lens_film: LensFilm,
}

impl Study {
    fn new(include_rocks: bool) -> Result<Self, String> {
        let rocks = if include_rocks {
            cook_rocks()?
        } else {
            Vec::new()
        };
        let stamps: Vec<_> = rocks.iter().map(Rock::stamp).collect();
        let sim = if micro_swash_requested() {
            ShoreSim::new_with_micro_swash(&stamps)?
        } else {
            ShoreSim::new(&stamps)?
        };
        let mut bed =
            ShoreBed::new_for_shore(bed_height).map_err(|err| format!("shore bed: {err}"))?;
        bed.bind_grid(&sim.grid)
            .map_err(|err| format!("shore bed grid: {err}"))?;

        let mut xs: Vec<_> = (0..sim.grid.width)
            .map(|x| sim.grid.cell_world_center(x, 0).x)
            .collect();
        let mut zs: Vec<_> = (0..sim.grid.height)
            .map(|z| sim.grid.cell_world_center(0, z).y)
            .collect();
        let xmin = xs[0];
        let zmin = zs[0];
        let xmax = xs[xs.len() - 1];
        xs.splice(
            ..0,
            [
                xmin - 1500.0,
                xmin - 370.0,
                xmin - 120.0,
                xmin - 46.0,
                xmin - 14.0,
                xmin - 4.0,
            ],
        );
        xs.extend([
            xmax + 4.0,
            xmax + 14.0,
            xmax + 46.0,
            xmax + 120.0,
            xmax + 370.0,
            xmax + 1500.0,
        ]);
        let offshore_steps = (1..=32).rev().map(|i| zmin - 0.49 * (i as f32).powf(1.34));
        zs.splice(
            ..0,
            [-1900.0, -650.0, -290.0, -170.0, -105.0]
                .into_iter()
                .chain(offshore_steps),
        );
        let mut landward = zs.last().copied().expect("shore grid has rows");
        while landward < 32.0 {
            landward += 0.76;
            zs.push(landward);
        }
        zs.extend([40.0, 64.0, 120.0]);

        // The pre-T5 0.40 m water lattice. Keep it exactly as it was (no dense
        // insertions): a 0.10 m water sheet sampling the 0.40 m breaker
        // reconstruction crenellated the shoreline in 03.
        let water_xs = xs.clone();
        let water_zs = zs.clone();

        // T5 granular refinement: inside the active swash strip replace the
        // 0.40 m rows/columns with the 0.10 m ShoreBed support. The resulting
        // tessellation samples the same field the water solver reads; a 0.30 m
        // boot is now a resolved ~3-cell cut with a raised rim.
        let strip_x0 = shore_bed::ORIGIN_M.x;
        let strip_x1 = strip_x0 + shore_bed::WIDTH as f32 * shore_bed::CELL_M;
        let strip_z0 = -14.0_f32;
        let strip_z1 = 8.0_f32;
        xs.retain(|x| *x <= strip_x0 + 1e-4 || *x >= strip_x1 - 1e-4);
        zs.retain(|z| *z <= strip_z0 + 1e-4 || *z >= strip_z1 - 1e-4);
        for i in 0..shore_bed::WIDTH {
            xs.push(strip_x0 + (i as f32 + 0.5) * shore_bed::CELL_M);
        }
        let first_dense_row =
            ((strip_z0 - shore_bed::ORIGIN_M.y) / shore_bed::CELL_M).round() as usize;
        let dense_rows = ((strip_z1 - strip_z0) / shore_bed::CELL_M).round() as usize;
        for row in first_dense_row..first_dense_row + dense_rows {
            zs.push(shore_bed::ORIGIN_M.y + (row as f32 + 0.5) * shore_bed::CELL_M);
        }
        xs.sort_by(f32::total_cmp);
        zs.sort_by(f32::total_cmp);
        xs.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
        zs.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
        let cols = xs.len();
        let rows = zs.len();
        let mut heights = Vec::with_capacity(cols * rows);
        for &z in &zs {
            for &x in &xs {
                heights.push(terrain_height(x, z));
            }
        }
        let mut solid = Vec::with_capacity(cols * rows);
        for row in 0..rows {
            let z = zs[row];
            for column in 0..cols {
                let x = xs[column];
                let index = row * cols + column;
                let y = heights[index];
                let dhdx = if column > 0 && column + 1 < cols {
                    (heights[index + 1] - heights[index - 1]) / (xs[column + 1] - xs[column - 1])
                } else if column + 1 < cols {
                    (heights[index + 1] - heights[index]) / (xs[column + 1] - xs[column])
                } else if column > 0 {
                    (heights[index] - heights[index - 1]) / (xs[column] - xs[column - 1])
                } else {
                    0.0
                };
                let dhdz = if row > 0 && row + 1 < rows {
                    (heights[index + cols] - heights[index - cols]) / (zs[row + 1] - zs[row - 1])
                } else if row + 1 < rows {
                    (heights[index + cols] - heights[index]) / (zs[row + 1] - zs[row])
                } else if row > 0 {
                    (heights[index] - heights[index - cols]) / (zs[row] - zs[row - 1])
                } else {
                    0.0
                };
                let n = Vec3::new(-dhdx, 1.0, -dhdz).normalize();
                let p = Vec3::new(x, y, z) + SURF_COVE_POS;
                let ash = CAMP_ANCHORS
                    .iter()
                    .map(|site| (1.0 - site.local.distance(Vec2::new(x, z)) / 1.12).max(0.0))
                    .fold(0.0_f32, f32::max);
                solid.push(IslandVertex::new(
                    p,
                    n,
                    BEACH_MATERIAL,
                    Vec2::new(((z - 6.9) * 0.38).clamp(0.0, 1.0), ash.sqrt()),
                    0.0,
                    1.0,
                    [255; 4],
                ));
            }
        }
        // Refined 0.10 m solid indices.
        let mut solid_indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);
        for z in 0..rows - 1 {
            for x in 0..cols - 1 {
                let a = (z * cols + x) as u32;
                let b = a + cols as u32;
                solid_indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }

        // Separate, pre-T5 0.40 m water mesh: its own vertices, base ground
        // heights and indices. No refinement here.
        let water_cols = water_xs.len();
        let water_rows = water_zs.len();
        let mut water = Vec::with_capacity(water_cols * water_rows + MAX_SPRAY * 4);
        let mut water_base_y = Vec::with_capacity(water_cols * water_rows);
        for &z in &water_zs {
            for &x in &water_xs {
                let y = terrain_height(x, z);
                water_base_y.push(y);
                let p = Vec3::new(x, y, z) + SURF_COVE_POS;
                water.push(TranslucentVertex {
                    position: p.to_array(),
                    kind: WATER,
                    normal: [0.0, 1.0, 0.0],
                    foam: 0.0,
                    uv: [0.0; 2],
                });
            }
        }
        let water_count = water.len();
        let mut water_indices = Vec::with_capacity((water_cols - 1) * (water_rows - 1) * 6);
        for z in 0..water_rows - 1 {
            for x in 0..water_cols - 1 {
                let a = (z * water_cols + x) as u32;
                let b = a + water_cols as u32;
                water_indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        let mut water_index_count = water_indices.len();
        if let Some(rect) = sim.band_rect_xz() {
            // T1 band-native render: the separate 0.15 m overlay water mesh
            // covers the band rect. Drop coarse water triangles whose centroid
            // is inside the rect; triangles straddling the edge stay, giving a
            // small overlap seam instead of a hole.
            // A coarse triangle is dropped as soon as any corner lies under
            // the overlay (rect + 1.2 m skirt). The overlay's outer ring
            // reproduces the coarse surface exactly (skirt weight 0), and it
            // reaches one coarse cell further out, so the dropped triangles
            // leave no hole and no half-covered triangle straddles the seam.
            let mut kept = Vec::with_capacity(water_indices.len());
            let margin = BAND_SKIRT_M;
            for triangle in water_indices.chunks_exact(3) {
                let covered = triangle.iter().any(|&vertex| {
                    let x = water[vertex as usize].position[0] - SURF_COVE_POS.x;
                    let z = water[vertex as usize].position[2] - SURF_COVE_POS.z;
                    x > rect[0] - margin
                        && x < rect[2] + margin
                        && z > rect[1] - margin
                        && z < rect[3] + margin
                });
                if !covered {
                    kept.extend_from_slice(triangle);
                }
            }
            water_indices = kept;
            water_index_count = water_indices.len();
        }
        let beach_end = solid.len();
        let mut rock_ranges = Vec::new();
        for rock in rocks {
            let start = solid.len();
            solid.extend(rock.vertices);
            rock_ranges.push((rock.id, start..solid.len()));
            solid_indices.extend(rock.indices.into_iter().map(|i| i + start as u32));
        }
        let wet_mesh_end = solid.len();
        let bed_mesh_base_y: Vec<f32> = solid[..beach_end]
            .iter()
            .map(|v| v.position[1] - SURF_COVE_POS.y)
            .collect();
        let bed_mesh_base_normal: Vec<Vec3> = solid[..beach_end]
            .iter()
            .map(|v| Vec3::from_array(v.normal))
            .collect();
        let hearths = CAMP_ANCHORS.map(|site| ShoreHearth::new(camp_position(site)));
        for (site, hearth) in CAMP_ANCHORS.into_iter().zip(&hearths) {
            build_camp(site, &mut solid, &mut solid_indices)?;
            hearth.append_wood(&mut solid, &mut solid_indices);
        }
        shore_landscape::append_dressing(&mut solid, &mut solid_indices);
        Ok(Self {
            sim,
            solid,
            solid_indices,
            beach_end,
            wet_mesh_end,
            grass: shore_landscape::grass(),
            tracks: TrackTrail::default(),
            bed,
            bed_mesh_base_y,
            bed_mesh_base_normal,
            bed_water_feedback: true,
            rock_ranges,
            water,
            water_count,
            water_indices,
            water_index_count,
            water_base_y,
            ocean: OceanWaveField::default(),
            drift: None,
            spray: Vec::with_capacity(MAX_SPRAY),
            breakers: ShoreBreakers::default(),
            residue_mesh: ResidueMesh::default(),
            visible_crest: None,
            dragon: ShoreDragon::new(),
            hearths,
            weather: shore_weather::sample(0),
            fuel: true,
            fuel_changes: Vec::new(),
            film: true,
            strikes: Vec::new(),
            furthest_wash: 0.0,
            smallest_wash: f32::INFINITY,
            fastest_inflow: 0.0,
            fastest_return: 0.0,
            peak_foam: 0.0,
            peak_damp_above_water: 0.0,
            lens_film: LensFilm::dry(),
        })
    }

    fn step(&mut self) {
        self.sim.step();
        if let Some(band) = self.sim.micro_band() {
            self.drift
                .get_or_insert_with(|| ShoreDrift::new(band))
                .step(band, DT);
        } else {
            self.drift = None;
        }
        // Lens film: a close wave impact throws water onto the camera glass;
        // the film tears and drains in about two deterministic seconds. This
        // is the same splash stream that feeds the spray/scene contacts.
        self.lens_film.advance(DT);
        // Only a spray burst near the default first-person eye wets the glass.
        // Distant rock strikes stay a shoreline event, not a full-screen blue.
        let eye = camera(0).eye;
        let splash = self
            .sim
            .impacts
            .iter()
            .filter(|impact| {
                (impact.position - eye).length_squared() < 36.0 && impact.strength > 0.75
            })
            .map(|impact| impact.strength)
            .fold(0.0_f32, f32::max);
        if splash > 0.75 {
            self.lens_film
                .splash((0.20 + 0.45 * (splash - 0.75)).clamp(0.0, 0.9));
        }
        // T5 feedback: after Neptune solves one tick, shear-driven bedload,
        // angle-of-repose relaxation and the refreshed bed reach the water on
        // the next solve. The water depth ledger itself is untouched.
        self.bed
            .step_water(&mut self.sim.grid, DT, self.sim.tick)
            .expect("shore bed is bound to the aligned Neptune reach");
        if !self.bed_water_feedback {
            // Read-only water sampling for capture: the bed keeps its ledger
            // and geometry but Neptune's bed stays untouched (pre-T5 ocean).
            self.bed.restore_grid_bed_to_base(&mut self.sim.grid);
        }
        self.weather = shore_weather::sample(self.sim.tick);
        self.dragon.step(self.weather.wind);
        let wet = CAMP_ANCHORS.map(|site| self.camp_conditions(site).water_depth_m);
        for ((hearth, wet), site) in self.hearths.iter_mut().zip(wet).zip(CAMP_ANCHORS) {
            let shelter = if site.id == CampId::Windbreak {
                0.24
            } else {
                1.0
            };
            let splash = (wet * 9.0 + self.weather.rain * 0.80 * shelter).clamp(0.0, 1.0);
            hearth.step_with_wetting(
                self.sim.tick,
                self.fuel,
                self.weather.wind.x * shelter,
                splash,
            );
        }
        for p in &mut self.spray {
            p.age += DT;
            p.velocity += (self.weather.wind * 0.39 + Vec3::new(0.04, -9.81, 0.09)) * DT;
            p.pos += p.velocity * DT;
        }
        self.spray.retain(|p| p.age < p.life && p.pos.y >= -0.22);
        if !self.sim.impacts.is_empty() && self.strikes.len() < 2048 {
            self.strikes.push(self.sim.tick);
        }
        for (emit, impact) in self.sim.impacts.iter().enumerate() {
            let strength = impact.strength.clamp(0.25, 1.5);
            let normal = impact.normal.normalize_or(Vec3::NEG_Z);
            let tangent = Vec3::Y.cross(normal);
            let rebound = impact.velocity - 1.12 * impact.velocity.dot(normal).min(0.0) * normal;
            for i in 0..(245.0 * strength) as u32 {
                if self.spray.len() == MAX_SPRAY {
                    break;
                }
                let key = self.sim.tick.wrapping_mul(191).wrapping_add(
                    (impact.rock_id as u32).wrapping_mul(4181) + emit as u32 * 47 + i * 17,
                );
                let u = unit(key);
                let v = unit(key + 1);
                let w = unit(key + 2);
                let mist = i % 7 == 0;
                let push = 0.62 + strength.sqrt() * 0.54;
                let pos = impact.position
                    + tangent * ((u - 0.5) * 0.70)
                    + normal * (0.06 + 0.21 * w)
                    + Vec3::Y * (0.06 + v * 0.10);
                self.spray.push(Droplet {
                    pos,
                    velocity: rebound * 0.34
                        + (tangent * ((2.0 * u - 1.0) * 2.72)
                            + normal * (0.68 + w * 2.15)
                            + Vec3::Y * (1.85 + 4.92 * v.powf(0.70)))
                            * push,
                    life: 0.40 + 0.67 * w,
                    age: 0.0,
                    radius: if mist {
                        0.19 + 0.40 * u
                    } else {
                        0.018 + w * 0.057
                    },
                    opacity: if mist { 0.29 } else { 0.71 },
                });
            }
        }
        self.observe();
    }

    /// Enable/disable T5 bed -> Neptune feedback. Verify keeps it enabled;
    /// the capture harness opts into the pre-T5 read-only ocean look.
    fn set_bed_feedback(&mut self, enabled: bool) {
        self.bed_water_feedback = enabled;
    }

    fn observe(&mut self) {
        let g = &self.sim.grid;
        let x = g.width / 2;
        let center_x = g.cell_world_center(x, 0).x;
        let mut edge = -8.0_f32;
        for z in 0..g.height {
            let i = z * g.width + x;
            if g.water_depth[i] > 0.025 && !g.is_cell_solid(x, z) {
                edge = edge.max(g.cell_world_center(x, z).y);
            }
            if g.cell_world_center(x, z).y > -1.3 {
                self.fastest_inflow = self.fastest_inflow.max(g.flux_z[i]);
                self.fastest_return = self.fastest_return.min(g.flux_z[i]);
            }
            self.peak_foam = self.peak_foam.max(g.foam[i]);
        }
        if let Some(band) = self.sim.micro_band() {
            let rect = band.rect_xz();
            if center_x >= rect[0] && center_x <= rect[2] {
                for row in 0..band.height() {
                    let z = rect[1] + (row as f32 + 0.5) * band.cell_size();
                    let sample = band.sample_world(center_x, z);
                    if !sample.valid {
                        continue;
                    }
                    if sample.depth > 0.025 {
                        edge = edge.max(z);
                    }
                    if z > -1.3 {
                        let qz = sample.flow[1] * sample.depth;
                        self.fastest_inflow = self.fastest_inflow.max(qz);
                        self.fastest_return = self.fastest_return.min(qz);
                    }
                    self.peak_foam = self.peak_foam.max(sample.foam);
                }
            }
        }
        self.furthest_wash = self.furthest_wash.max(edge);
        self.smallest_wash = self.smallest_wash.min(edge);
        let stage = self
            .sim
            .band_surface_at(-6.5, -7.4)
            .or_else(|| g.sample_world(-6.5, -7.4).map(|v| v.0))
            .unwrap_or(0.0);
        self.peak_damp_above_water = self
            .peak_damp_above_water
            .max(self.sim.rock_wet_height(1) - stage);
    }

    fn upload(&self, renderer: &mut IslandRenderer) {
        renderer.use_shore_light();
        renderer.upload_static_world(&self.solid, &self.solid_indices, &[], &[]);
        renderer.upload_grass_instances(&self.grass);
        self.dragon.upload(renderer);
    }

    fn toggle_fuel(&mut self) {
        let activation = self.sim.tick + 1;
        if self.fuel_changes.last() == Some(&activation) {
            self.fuel_changes.pop();
        } else if self.fuel_changes.len() < shore_checkpoint::MAX_FUEL_CHANGES {
            self.fuel_changes.push(activation);
        } else {
            return;
        }
        self.fuel = !self.fuel;
    }

    fn camp_conditions(&self, camp: CampAnchor) -> CampConditions {
        let p = camp.local;
        let bed = bed_height(p.x, p.y);
        let stage = self
            .sim
            .band_surface_at(p.x, p.y)
            .or_else(|| self.sim.grid.sample_world(p.x, p.y).map(|(y, _, _)| y))
            .unwrap_or(bed);
        let normal = Vec3::new(
            terrain_height(p.x - 0.2, p.y) - terrain_height(p.x + 0.2, p.y),
            0.4,
            terrain_height(p.x, p.y - 0.2) - terrain_height(p.x, p.y + 0.2),
        )
        .normalize();
        CampConditions {
            wind_mps: self.weather.wind.length(),
            rain: self.weather.rain,
            wetness: self.sim.wetness_at(p.x, p.y).max(self.weather.rain * 0.92),
            water_depth_m: (stage - bed).max(0.0),
            clearance_m: 2.45,
            ground_normal_y: normal.y,
        }
    }

    fn save(&self, camp: CampAnchor) -> Result<String, String> {
        let site = match assess_rest(camp, self.camp_conditions(camp)) {
            RestOutcome::Ready(site) => site,
            RestOutcome::Unsafe(reason) => return Err(reason.label().to_owned()),
        };
        let tick = self.sim.tick;
        let end = self
            .fuel_changes
            .partition_point(|changed| *changed <= tick);
        shore_checkpoint::save(
            tick,
            end % 2 == 0,
            site.anchor.id,
            &self.fuel_changes[..end],
            &self.sim.memory_snapshot(),
        )?;
        Ok(format!(
            "{} · checkpoint saved · rest comfort {:.0}%",
            site.anchor.name,
            site.comfort * 100.0
        ))
    }

    fn replay_step(&mut self, changes: &[u32], cursor: &mut usize) {
        while changes
            .get(*cursor)
            .is_some_and(|at| *at <= self.sim.tick + 1)
        {
            self.fuel = !self.fuel;
            *cursor += 1;
        }
        self.step();
    }

    fn sync(&mut self, renderer: &mut IslandRenderer, camera: &CameraFrame) {
        // With the fine band on, its owned coarse cells are empty in the
        // simulated parent. Render consumers read a copy with the band's water
        // mirrored back in, so the coarse surface stays continuous at the
        // band edge (no sawtooth seam, no breaker reconstruction over a hole).
        let band_view = self.sim.micro_band().map(|band| {
            let mut view = self.sim.grid.clone();
            band.mirror_into_view(&mut view);
            view
        });
        let grid = band_view.as_ref().unwrap_or(&self.sim.grid);
        let pitch = grid.cell_size;
        let time = self.sim.tick as f32 * DT;
        renderer.set_shore_drift(self.drift.as_ref(), [SURF_COVE_POS.x, SURF_COVE_POS.z], DT);
        let hearth = self
            .hearths
            .iter()
            .min_by(|a, b| {
                a.light(time)
                    .0
                    .distance_squared(camera.eye)
                    .total_cmp(&b.light(time).0.distance_squared(camera.eye))
            })
            .expect("three camp sites");
        let (light_position, intensity) = hearth.light(time);
        renderer.set_shore_hearth(light_position, intensity);
        renderer.set_shore_weather(self.weather.rain, self.weather.flash);
        renderer.set_lens_wetness(self.lens_film.wetness());
        let first = grid.cell_world_center(0, 0);
        let last = grid.cell_world_center(grid.width - 1, grid.height - 1);
        self.water.truncate(self.water_count);
        self.water_indices.truncate(self.water_index_count);
        let band_on = self.sim.band_enabled();
        if band_on {
            // T1: the 0.40 m ShoreBreakers curl/front reconstruction is NOT fed
            // band data (that produced the triangular sheet artefacts). Keep
            // its coarse-only surface buffer so outside-band seam vertices can
            // still sample it, but drop /all/ curl geometry while the band is
            // on: the band is rendered by its own 0.15 m overlay mesh.
            self.breakers.update(grid, time);
            self.breakers.vertices.clear();
            self.breakers.indices.clear();
            self.visible_crest = None;
        } else {
            self.breakers.update(grid, time);
            self.visible_crest = self.breakers.crest_z();
        }

        let downwash = self.dragon.downwash();
        for (i, water) in self.water.iter_mut().enumerate() {
            // Water has its own coarse (pre-T5) topology; never index solid by
            // the water vertex index. Ground = base + current bed delta.
            let local_x = water.position[0] - SURF_COVE_POS.x;
            let local_z = water.position[2] - SURF_COVE_POS.z;
            let ground = self.water_base_y[i] + self.bed.sample_delta(local_x, local_z);
            let p = Vec3::new(local_x, ground, local_z);
            let outside_x = (p.x - p.x.clamp(first.x, last.x)).abs();
            let offshore = (first.y - p.z).max(0.0);
            let open_sea = || {
                let blend = ((offshore - 0.35) * 0.048).clamp(0.0, 1.0);
                let wave = self.ocean.sample_surface(p.x, p.z, time);
                let incident = offshore_wave(p.x, p.z, time);
                let height = incident * (1.0 - blend) + wave.height * blend * 0.85 * sea_height();
                let side_shore = ((p.z + 10.0) / 10.0).clamp(0.0, 1.0);
                // Sparse outer triangles converge to the horizon plane.
                let far = (1.0 - (offshore - 30.0) / 95.0).clamp(0.0, 1.0);
                let displacement = far * far * (3.0 - 2.0 * far);
                (
                    height * (1.0 - side_shore) * displacement,
                    Vec3::Y.lerp(wave.normal, blend * displacement).normalize(),
                    wave.foam * blend * displacement * 0.50 * sea_height(),
                    0.5,
                )
            };
            let transition = (outside_x / 18.0).max(offshore / 4.0).clamp(0.0, 1.0);
            let weight = transition * transition * (3.0 - 2.0 * transition);
            let band_sample = self.sim.band_sample_at(p.x, p.z);
            let (y, normal, mut foam, flow) = if let Some(sample) = band_sample {
                // T1 seam vertices (coarse water triangles straddling the band
                // edge) take the fine surface so the seam is continuous. Foam
                // is conservatively capped: no 1.15x blow-out.
                let velocity = sample.flow[1];
                let edge = (1.0 - sample.depth / 0.19).clamp(0.0, 1.0);
                let rim = edge * (0.12 + 0.32 * (velocity * 0.66).clamp(0.0, 1.0));
                let foam = (sample.foam * 0.72 + rim).min(0.62);
                let flow = velocity.mul_add(0.22, 0.5).clamp(0.0, 1.0);
                (
                    sample.surface_height,
                    Vec3::from_array(sample.normal),
                    foam,
                    flow,
                )
            } else if p.z <= last.y + 0.001 && weight < 1.0 {
                // The T5 shoreline mesh is refined to 0.10 m, so sample the
                // 0.40 m breaker reconstruction bilinearly at the actual vertex
                // position. A nearest-cell lookup would turn the water sheet
                // into 0.4 m blocks (visible terraces in 07-clear-shallows).
                let fx = ((p.x - first.x) / pitch).clamp(0.0, (grid.width - 1) as f32);
                let fz = ((p.z - first.y) / pitch).clamp(0.0, (grid.height - 1) as f32);
                let sample = |field: &[f32], x: f32, y: f32| {
                    let x = x.clamp(0.0, (grid.width - 1) as f32);
                    let y = y.clamp(0.0, (grid.height - 1) as f32);
                    let x0 = x.floor() as usize;
                    let y0 = y.floor() as usize;
                    let x1 = (x0 + 1).min(grid.width - 1);
                    let y1 = (y0 + 1).min(grid.height - 1);
                    let tx = x - x0 as f32;
                    let ty = y - y0 as f32;
                    let a = field[y0 * grid.width + x0];
                    let b = field[y0 * grid.width + x1];
                    let c = field[y1 * grid.width + x0];
                    let d = field[y1 * grid.width + x1];
                    (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty
                };
                let surface = &self.breakers.surface;
                let y = sample(surface, fx, fz);
                let water_depth = sample(&grid.water_depth, fx, fz);
                let dhdx =
                    (sample(surface, fx + 1.0, fz) - sample(surface, fx - 1.0, fz)) / (2.0 * pitch);
                let dhdz =
                    (sample(surface, fx, fz + 1.0) - sample(surface, fx, fz - 1.0)) / (2.0 * pitch);
                let normal = Vec3::new(-dhdx, 1.0, -dhdz).normalize();
                let velocity = sample(&grid.flux_z, fx, fz) / water_depth.max(0.08);
                let edge = (1.0 - water_depth / 0.19).clamp(0.0, 1.0);
                let rim = edge * (0.16 + 0.44 * (velocity * 0.66).clamp(0.0, 1.0));
                let foam = (sample(&grid.foam, fx, fz) * 1.15 + rim).min(0.97);
                let flow = velocity.mul_add(0.22, 0.5).clamp(0.0, 1.0);
                if weight > 0.0 {
                    let (open_y, open_normal, open_foam, open_flow) = open_sea();
                    (
                        y + (open_y - y) * weight,
                        normal.lerp(open_normal, weight).normalize(),
                        foam + (open_foam - foam) * weight,
                        flow + (open_flow - flow) * weight,
                    )
                } else {
                    (y, normal, foam, flow)
                }
            } else {
                open_sea()
            };
            let depth = band_sample.map_or(y - p.y, |sample| sample.depth);
            if let Some((center, strength)) = downwash {
                let spot = p + SURF_COVE_POS - center;
                let range = Vec2::new(spot.x, spot.z).length();
                let edge = (1.0 - (range - 1.6).abs() * 0.5).clamp(0.0, 1.0);
                foam = (foam + 0.49 * strength * edge * edge).min(0.98);
            }
            water.position[1] = y + 0.002;
            water.normal = normal.to_array();
            water.foam = foam;
            water.uv = [depth, flow];
        }

        // T1 band-native water render with a 1.2 m crossfade skirt. Inside
        // the band rect the 0.15 m overlay is sampled directly from the band
        // solve (surface, normal, depth, flow, foam) - never through the
        // coarse ShoreBreakers filter. Outside the rect the overlay blends the
        // clamped band boundary into the coarse breaker-filtered surface over
        // 1.2 m and coarse water triangles are trimmed over that same area, so
        // the two tessellations meet without a height cliff (the source of the
        // earlier seam spikes).
        if let Some(band) = self.sim.micro_band() {
            let rect = band.rect_xz();
            let cell = band.cell_size();
            let margin = BAND_SKIRT_M;
            // The blend finishes at `margin`; the extra ring past it carries
            // the pure coarse surface and covers the dropped coarse triangles.
            let margin_cells = ((margin + BAND_SKIRT_OVERLAP_M) / cell).ceil() as usize;
            let reach = margin_cells as f32 * cell;
            let ex0 = rect[0] - reach;
            let ez0 = rect[1] - reach;
            let nx = band.width() + 2 * margin_cells + 1;
            let nz = band.height() + 2 * margin_cells + 1;
            let grid = &self.sim.grid;
            let surface = &self.breakers.surface;
            let first = grid.cell_world_center(0, 0);
            let pitch = grid.cell_size;
            let coarse_eta = |x: f32, z: f32| -> f32 {
                if surface.len() != grid.width * grid.height {
                    return 0.0;
                }
                let fx = ((x - first.x) / pitch).clamp(0.0, (grid.width - 1) as f32);
                let fz = ((z - first.y) / pitch).clamp(0.0, (grid.height - 1) as f32);
                let x0 = fx.floor() as usize;
                let z0 = fz.floor() as usize;
                let x1 = (x0 + 1).min(grid.width - 1);
                let z1 = (z0 + 1).min(grid.height - 1);
                let tx = fx - x0 as f32;
                let tz = fz - z0 as f32;
                let a = surface[z0 * grid.width + x0];
                let b = surface[z0 * grid.width + x1];
                let c = surface[z1 * grid.width + x0];
                let d = surface[z1 * grid.width + x1];
                (a + (b - a) * tx) * (1.0 - tz) + (c + (d - c) * tx) * tz
            };
            let weight_at = |x: f32, z: f32| -> f32 {
                let dx = (x - rect[2]).max(0.0) + (rect[0] - x).max(0.0);
                let dz = (z - rect[3]).max(0.0) + (rect[1] - z).max(0.0);
                let t = (1.0 - (dx + dz) / margin).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let band_sample_at = |x: f32, z: f32| {
                band.sample_world(x.clamp(rect[0], rect[2]), z.clamp(rect[1], rect[3]))
            };
            let height_at = |x: f32, z: f32| -> f32 {
                let sample = band_sample_at(x, z);
                let band_y = if sample.valid { sample.surface_height } else { 0.0 };
                let w = weight_at(x, z);
                if w >= 1.0 {
                    band_y
                } else {
                    band_y * w + coarse_eta(x, z) * (1.0 - w)
                }
            };
            // Draw a lightly smoothed surface: two binomial passes remove the
            // cell-to-cell zigzag a shallow-water jump leaves at its front.
            // The solver state is untouched, and the outer ring (weight 0)
            // keeps the coarse heights exactly so the seam stays closed.
            let mut heights = Vec::with_capacity(nx * nz);
            for iz in 0..nz {
                for ix in 0..nx {
                    heights.push(height_at(ex0 + ix as f32 * cell, ez0 + iz as f32 * cell));
                }
            }
            for _ in 0..2 {
                let source = heights.clone();
                for iz in 1..nz - 1 {
                    for ix in 1..nx - 1 {
                        let at = iz * nx + ix;
                        let mut sum = 0.0;
                        for (dz, wz) in [(-1_isize, 1.0_f32), (0, 2.0), (1, 1.0)] {
                            for (dx, wx) in [(-1_isize, 1.0_f32), (0, 2.0), (1, 1.0)] {
                                let j = (at as isize + dz * nx as isize + dx) as usize;
                                sum += source[j] * wz * wx;
                            }
                        }
                        let w = weight_at(ex0 + ix as f32 * cell, ez0 + iz as f32 * cell);
                        heights[at] += (sum / 16.0 - source[at]) * w;
                    }
                }
            }
            let base = self.water.len() as u32;
            for iz in 0..nz {
                let z = ez0 + iz as f32 * cell;
                for ix in 0..nx {
                    let x = ex0 + ix as f32 * cell;
                    let sample = band_sample_at(x, z);
                    let w = weight_at(x, z);
                    let y = heights[iz * nx + ix];
                    let (left, right) = (ix.saturating_sub(1), (ix + 1).min(nx - 1));
                    let (back, front) = (iz.saturating_sub(1), (iz + 1).min(nz - 1));
                    let dhdx = (heights[iz * nx + right] - heights[iz * nx + left])
                        / ((right - left) as f32 * cell);
                    let dhdz = (heights[front * nx + ix] - heights[back * nx + ix])
                        / ((front - back) as f32 * cell);
                    let normal = Vec3::new(-dhdx, 1.0, -dhdz).normalize_or_zero();
                    let band_foam = if sample.valid {
                        (sample.foam * 0.80).min(0.62)
                    } else {
                        0.0
                    };
                    let coarse_foam = grid.sample_world(x, z).map_or(0.0, |(_, _, foam)| foam);
                    let foam = (band_foam * w + coarse_foam * (1.0 - w)).clamp(0.0, 0.62);
                    let band_flow = if sample.valid {
                        (sample.flow[1] * 0.22 + 0.5).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let flow = band_flow * w + 0.5 * (1.0 - w);
                    // Outside the rect the overlay hands over to the coarse
                    // sheet, so its optical depth must hand over too. Fading
                    // the depth to zero made the overlay edge transparent
                    // (the shader's wet-edge alpha) and left a sawtooth of
                    // coarse triangles showing through along the seam.
                    let ground = terrain_height(x, z) + self.bed.sample_delta(x, z);
                    let coarse_depth = (y - ground).max(0.0);
                    let band_depth = if sample.valid { sample.depth.max(0.0) } else { 0.0 };
                    let depth = band_depth * w + coarse_depth * (1.0 - w);
                    self.water.push(TranslucentVertex {
                        position: [
                            x + SURF_COVE_POS.x,
                            y + 0.003 + SURF_COVE_POS.y,
                            z + SURF_COVE_POS.z,
                        ],
                        kind: WATER,
                        normal: normal.to_array(),
                        foam,
                        uv: [depth, flow],
                    });
                }
            }
            self.water_indices.reserve((nx - 1) * (nz - 1) * 6);
            for iz in 0..nz - 1 {
                for ix in 0..nx - 1 {
                    let a = base + (iz * nx + ix) as u32;
                    let b = a + nx as u32;
                    self.water_indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
                }
            }
        }

        // Stranded dry-sand foam: rebuild the dedicated residue patch mesh from
        // the real ShoreFoamField (never from the coarse water sheet). Each
        // stranded cell contributes a soft feather-edged patch at the sand
        // surface + 6–12 mm. Zero residue clears the mesh, so a no-residue
        // frame is unchanged apart from an empty append. Appended after the
        // water sheet so it composites over thin swash/dry sand, depth-tested
        // against the opaque beach.
        let residue_cell = grid.cell_size;
        let residue_first = grid.cell_world_center(0, 0);
        shore_residue::build_residue_mesh(
            self.sim.foam_residue(),
            residue_cell,
            [
                residue_first.x - 0.5 * residue_cell,
                residue_first.y - 0.5 * residue_cell,
            ],
            SURF_COVE_POS,
            &mut |x, z| terrain_height(x, z) + self.bed.sample_delta(x, z),
            &mut self.residue_mesh,
        );
        self.residue_mesh
            .append_to(&mut self.water, &mut self.water_indices);

        // T5: every beach vertex samples the same ShoreBed delta the water
        // solver reads. Normals are recomputed from the base normal plus the
        // delta gradient, so cuts and rims shade consistently.
        let beach = self.beach_end;
        for i in 0..beach {
            let vertex = &mut self.solid[i];
            let local_x = vertex.position[0] - SURF_COVE_POS.x;
            let local_z = vertex.position[2] - SURF_COVE_POS.z;
            let delta = self.bed.sample_delta(local_x, local_z);
            let (gradient_x, gradient_z) = self.bed.sample_gradient(local_x, local_z);
            let base = self.bed_mesh_base_normal[i];
            vertex.position[1] = SURF_COVE_POS.y + self.bed_mesh_base_y[i] + delta;
            vertex.normal = Vec3::new(
                base.x - base.y * gradient_x,
                base.y,
                base.z - base.y * gradient_z,
            )
            .normalize()
            .to_array();
            let contact = self.sim.contact_at(local_x, local_z);
            // Persistent pore rides in `wetness` (matte darkening); the fast
            // film goes through its own vertex attribute (gloss + sheen).
            vertex.wetness = contact.pore;
            vertex.film = contact.film;
        }
        for (id, range) in &self.rock_ranges {
            for v in &mut self.solid[range.clone()] {
                v.wetness = if self.film {
                    self.sim.rock_wetness(
                        *id,
                        Vec3::from_array(v.position) - SURF_COVE_POS,
                        Vec3::from_array(v.normal),
                        v.uv[1],
                    )
                } else {
                    0.0
                };
            }
        }
        renderer.update_solid_vertices(0, &self.solid[..self.wet_mesh_end]);
        if !band_on {
            let first = self.water.len() as u32;
            self.water
                .extend(self.breakers.vertices.iter().map(|v| TranslucentVertex {
                    position: (v.position + SURF_COVE_POS).to_array(),
                    normal: v.normal.to_array(),
                    foam: v.foam,
                    kind: 11,
                    uv: v.uv,
                }));
            self.water_indices
                .extend(self.breakers.indices.iter().map(|i| first + i));
        }
        for p in &self.spray {
            let fade = (1.0 - p.age / p.life).max(0.0);
            let pos = p.pos + SURF_COVE_POS;
            let expands = 1.0 + p.age * if p.radius > 0.11 { 1.9 } else { 0.37 };
            billboard(
                &mut self.water,
                &mut self.water_indices,
                camera,
                pos,
                p.radius * expands,
                p.velocity,
                p.opacity * fade.sqrt(),
            );
        }
        if light_position.distance_squared(camera.eye) < 24.0 * 24.0 {
            hearth.append(camera, &mut self.water, &mut self.water_indices);
        }
        shore_weather::append(
            self.weather,
            camera,
            &mut self.water,
            &mut self.water_indices,
        );
        renderer.update_dynamic_barrel(&self.water, &self.water_indices);
    }

    fn contact_receipt(&self) -> serde_json::Value {
        let contact = self.sim.contact_field();
        let max_film = contact.film().iter().copied().fold(0.0_f32, f32::max);
        let max_pore = contact.pore().iter().copied().fold(0.0_f32, f32::max);
        let mean_pore = contact
            .pore()
            .iter()
            .map(|&value| f64::from(value))
            .sum::<f64>()
            / contact.cell_count().max(1) as f64;
        let head = contact.head_m();
        let head_min = head.iter().copied().fold(f32::INFINITY, f32::min);
        let head_max = head.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        serde_json::json!({
            "tick": contact.tick(),
            "revision": contact.revision(),
            "state_hash": contact.state_hash_hex(),
            "film_max": max_film,
            "pore_max": max_pore,
            "pore_mean": mean_pore,
            "film_cells_above_0_10": contact.film_cells_above(0.10),
            "pore_cells_above_0_15": contact.pore_cells_above(0.15),
            "head_min_m": head_min,
            "head_max_m": head_max,
            "head_is_bounded_derived_table": true,
            "foam_residue_revision": self.sim.foam_residue().revision(),
            "foam_residue_state_hash": format!("{:016x}", self.sim.foam_residue().state_hash()),
            "stranded_foam_cells": self.sim.stranded_foam_cells,
            "peak_stranded_foam": self.sim.peak_stranded_foam,
            "stranded_foam_total": self.sim.stranded_foam_total(),
        })
    }

    fn bed_receipt(&self) -> serde_json::Value {
        let bed = &self.bed;
        let ledger = bed.ledger();
        let (lo, hi) = bed.delta_min_max();
        let last = bed.last_foot();
        let last_tool = bed.last_tool();
        let last_tool_json = serde_json::json!({
            "applied": last_tool.applied,
            "kind": last_tool.kind.map(|kind| kind.label()),
            "volume_m3": last_tool.volume_m3,
            "source_budget_m3": last_tool.source_budget_m3,
            "returned_m3": last_tool.returned_m3,
            "cells": last_tool.cells,
            "peak_change_m": last_tool.peak_change_m,
        });
        serde_json::json!({
            "resolution_m": bed.cell_size(),
            "width": bed.width(),
            "height": bed.height(),
            "cells": bed.width() * bed.height(),
            "tick": bed.tick(),
            "revision": bed.revision(),
            "state_hash": bed.state_hash_hex(),
            "footprints": bed.footprint_count(),
            "stamp_count": ledger.stamp_count,
            "last_foot": {
                "applied": last.applied,
                "cut_depth_m": last.cut_depth_m,
                "rim_height_m": last.rim_height_m,
                "cut_volume_m3": last.cut_volume_m3,
                "rim_volume_m3": last.rim_volume_m3,
                "cut_cells": last.cut_cells,
                "rim_cells": last.rim_cells,
            },
            "stamp_cut_m3": ledger.stamp_cut_m3,
            "stamp_fill_m3": ledger.stamp_fill_m3,
            "flow_eroded_m3": ledger.flow_eroded_m3,
            "flow_deposited_m3": ledger.flow_deposited_m3,
            "avalanche_moved_m3": ledger.avalanche_moved_m3,
            "rock_scour_eroded_m3": ledger.rock_scour_eroded_m3,
            "flow_ticks": ledger.flow_ticks,
            "integrated_volume_m3": bed.integrated_volume_m3(),
            "ledger_net_volume_m3": ledger.net_volume_m3(),
            "closure_error_m3": bed.closure_error_m3(),
            "delta_min_m": lo,
            "delta_max_m": hi,
            "packing_max": bed.packing_max(),
            "max_cut_depth_m": bed.max_cut_depth_m(),
            "max_rim_height_m": bed.max_rim_height_m(),
            "transport_active_cells": bed.transport_active_cells(),
            "max_shear_pa": bed.max_shear_pa(),
            "max_shear_excess": bed.max_shear_excess(),
            "rock_moat_cells": bed.rock_moat_cells(),
            "background_erosion_scale": shore_bed::BACKGROUND_EROSION_SCALE,
            "tool_dig_m3": ledger.tool_dig_m3,
            "tool_place_m3": ledger.tool_place_m3,
            "tool_rill_m3": ledger.tool_rill_m3,
            "tool_smooth_moved_m3": ledger.tool_smooth_moved_m3,
            "tool_source_spent_m3": ledger.tool_source_spent_m3,
            "tool_operations": ledger.tool_operations,
            "last_tool": last_tool_json,
            "water_volume_residual_m3": self.sim.total_volume_error_m3(),
            "coarse_volume_residual_m3": self.sim.volume_error_m3(),
        })
    }

    fn receipt(&self) -> serde_json::Value {
        let residue = self.residue_receipt();
        serde_json::json!({
            "ticks": self.sim.tick,
            "rock_solid_cells": self.sim.solid_rock_cells,
            "rock_overtoppable_cells": self.sim.submerged_rock_cells,
            "rock_impacts": self.sim.impact_count,
            "impact_ticks": self.strikes,
            "wash_range_m": [self.smallest_wash, self.furthest_wash],
            "shore_flux_range_m2s": [self.fastest_return, self.fastest_inflow],
            "centerline_peak_foam": self.peak_foam,
            "windward_damp_band_above_water_m": self.peak_damp_above_water,
            "volume_residual_m3": self.sim.total_volume_error_m3(),
            "coarse_volume_residual_m3": self.sim.volume_error_m3(),
            "micro_swash_enabled": self.sim.band_enabled(),
            "rendered_crest_z_m": self.visible_crest,
            "dragon_state": self.dragon.phase().label(),
            "shore_contact": self.contact_receipt(),
            "shore_residue_rendered": residue,
            "shore_residue_rendered_patches": residue["patches"],
            "shore_residue_rendered_peak_density": residue["peak_density"],
        })
    }

    /// Deterministic residue-mesh receipt for the current field. Rebuilds the
    /// same patch mesh `sync` would emit (no GPU upload) so a verify run that
    /// never calls `sync` still reports the size of the visible projection.
    fn residue_receipt(&self) -> serde_json::Value {
        let grid = &self.sim.grid;
        let cell = grid.cell_size;
        let first = grid.cell_world_center(0, 0);
        let mut mesh = ResidueMesh::default();
        shore_residue::build_residue_mesh(
            self.sim.foam_residue(),
            cell,
            [first.x - 0.5 * cell, first.y - 0.5 * cell],
            SURF_COVE_POS,
            &mut |x, z| terrain_height(x, z) + self.bed.sample_delta(x, z),
            &mut mesh,
        );
        mesh.receipt()
    }
}

fn camp_position(site: CampAnchor) -> Vec3 {
    SURF_COVE_POS
        + Vec3::new(
            site.local.x,
            terrain_height(site.local.x, site.local.y),
            site.local.y,
        )
}

fn build_camp(
    site: CampAnchor,
    vertices: &mut Vec<IslandVertex>,
    indices: &mut Vec<u32>,
) -> Result<(), String> {
    let center = camp_position(site);
    for id in 0..49 {
        let heading = unit(1371 + id * 73) * std::f32::consts::TAU;
        let distance = 0.67 * unit(1372 + id * 73).sqrt();
        let mut base = center + Vec3::new(heading.cos(), 0.0, heading.sin()) * distance;
        let local = base - SURF_COVE_POS;
        base.y = terrain_height(local.x, local.z) + 0.005;
        let radius = 0.014 + 0.045 * unit(1373 + id * 73).powi(2);
        let point = base + Vec3::new(0.21 * radius, radius * 0.89, -0.17 * radius);
        let corners = [
            base + Vec3::new(-radius, 0.0, -radius * 0.61),
            base + Vec3::new(radius * 0.77, 0.0, -radius * 0.48),
            base + Vec3::new(radius * 0.62, 0.0, radius),
            base + Vec3::new(-radius * 0.75, 0.0, radius * 0.76),
        ];
        for edge in 0..4 {
            let a = corners[edge];
            let b = corners[(edge + 1) % 4];
            let normal = (point - a).cross(b - a).normalize();
            let start = vertices.len() as u32;
            vertices.extend([a, point, b].map(|p| {
                IslandVertex::new(
                    p,
                    normal,
                    CHARCOAL,
                    Vec2::new(distance, unit(1374 + id * 73)),
                    0.0,
                    0.74,
                    [255; 4],
                )
            }));
            indices.extend([start, start + 1, start + 2]);
        }
    }
    let ring_size = if site.id == CampId::TideWatch { 7 } else { 10 };
    for i in 0..ring_size {
        let a = i as f32 / ring_size as f32 * std::f32::consts::TAU + (unit(i + 517) - 0.5) * 0.21;
        let radius = 0.76 + unit(i + 513) * 0.10;
        let mut position = center + Vec3::new(a.cos(), 0.0, a.sin()) * radius;
        let p = position - SURF_COVE_POS;
        position.y = terrain_height(p.x, p.z) + 0.07;
        let mut recipe = RockRecipe::silhouette_preset(
            RockSilhouette::JointBlock,
            2607 + u64::from(i) + site.id as u64 * 417,
        );
        recipe.diameter_m = 0.29 + unit(i + 271) * 0.16;
        recipe.height_m = 0.16 + unit(i + 273) * 0.11;
        recipe.subdivisions = 18;
        recipe.formation = foreplay_ir::rock_recipe::RockFormation::Gneiss;
        recipe.strata_spacing_m = Some(0.075);
        recipe.roundness = Some(0.13 + 0.1 * unit(i + 503));
        recipe.bedding_strike_deg = 26.0;
        recipe.bedding_dip_deg = 19.0;
        let turn = Quat::from_rotation_y(a + 0.7);
        for piece in
            cook_rock_recipe(&recipe).map_err(|e| format!("RockForge hearth ring: {e:?}"))?
        {
            let start = vertices.len() as u32;
            for v in piece.mesh.vertices {
                vertices.push(IslandVertex::new(
                    position + turn * (v.position + piece.world_offset),
                    turn * v.normal,
                    ROCK_MATERIAL,
                    Vec2::new(v.mineral, v.moisture),
                    0.0,
                    0.93,
                    [209, 194, 175, 255],
                ));
            }
            indices.extend(piece.mesh.indices.into_iter().map(|j| j + start));
        }
    }
    match site.id {
        CampId::HarborHearth => {
            let angle = Quat::from_rotation_y(-0.23);
            let mut bench = center + Vec3::new(1.65, 0.0, 0.92);
            let local = bench - SURF_COVE_POS;
            bench.y = terrain_height(local.x, local.z);
            for z in [-0.13, 0.0, 0.13] {
                camp_box(
                    bench + angle * Vec3::new(0.0, 0.40, z),
                    Vec3::new(0.73, 0.040, 0.060),
                    angle,
                    vertices,
                    indices,
                );
            }
            for x in [-0.53, 0.53] {
                for z in [-0.14, 0.14] {
                    camp_box(
                        bench + angle * Vec3::new(x, 0.18, z),
                        Vec3::new(0.06, 0.23, 0.058),
                        angle * Quat::from_rotation_x(z * 1.5),
                        vertices,
                        indices,
                    );
                }
            }
        }
        CampId::Windbreak => {
            for z in [-1.2, 1.04] {
                for x in [-1.35, 1.35] {
                    let at = center + Vec3::new(x, 1.0, z + 1.9);
                    camp_box(
                        at,
                        Vec3::new(0.075, 1.2, 0.075),
                        Quat::IDENTITY,
                        vertices,
                        indices,
                    );
                }
            }
            for x in [-0.73_f32, 0.73] {
                let slope = Quat::from_rotation_z(-x.signum() * 0.31);
                camp_box(
                    center + Vec3::new(x, 2.35, 1.85),
                    Vec3::new(0.80, 0.08, 1.44),
                    slope,
                    vertices,
                    indices,
                );
            }
            for z in [0.82, 1.10, 1.39, 1.68, 1.97, 2.26, 2.55, 2.84] {
                camp_box(
                    center + Vec3::new(-1.33, 0.83, z),
                    Vec3::new(0.052, 0.83, 0.135),
                    Quat::IDENTITY,
                    vertices,
                    indices,
                );
            }
        }
        CampId::TideWatch => {
            for x in [-0.17, 1.40] {
                camp_box(
                    center + Vec3::new(x, 0.67, 1.24),
                    Vec3::new(0.065, 0.73, 0.065),
                    Quat::IDENTITY,
                    vertices,
                    indices,
                );
            }
            camp_box(
                center + Vec3::new(0.61, 1.27, 1.24),
                Vec3::new(0.83, 0.09, 0.065),
                Quat::IDENTITY,
                vertices,
                indices,
            );
        }
    }
    Ok(())
}

fn camp_box(
    center: Vec3,
    half: Vec3,
    turn: Quat,
    vertices: &mut Vec<IslandVertex>,
    indices: &mut Vec<u32>,
) {
    for (normal, u, v) in [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, Vec3::Y, Vec3::X),
    ] {
        let start = vertices.len() as u32;
        for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            vertices.push(IslandVertex::new(
                center + turn * ((normal + u * x + v * y) * half),
                turn * normal,
                CAMP_TIMBER,
                Vec2::new((x + 1.0) * 0.5, (y + 1.0) * 0.5),
                0.0,
                0.88,
                [189, 165, 127, 255],
            ));
        }
        indices.extend_from_slice(&[start, start + 1, start + 2, start, start + 2, start + 3]);
    }
}

fn unit(mut seed: u32) -> f32 {
    seed ^= seed >> 16;
    seed = seed.wrapping_mul(0x7feb352d);
    seed ^= seed >> 15;
    seed = seed.wrapping_mul(0x846ca68b);
    (seed >> 8) as f32 / 16_777_216.0
}

fn billboard(
    vertices: &mut Vec<TranslucentVertex>,
    indices: &mut Vec<u32>,
    camera: &CameraFrame,
    pos: Vec3,
    radius: f32,
    velocity: Vec3,
    opacity: f32,
) {
    let to_eye = (camera.eye - pos).normalize_or_zero();
    let vertical = (Vec3::Y + velocity * 0.045).normalize();
    let side = vertical.cross(to_eye).normalize_or_zero() * radius;
    let up = to_eye.cross(side).normalize_or_zero() * radius * (1.0 + velocity.length() * 0.09);
    let start = vertices.len() as u32;
    for (corner, uv) in [
        (pos - side - up, [0.0, 0.0]),
        (pos + side - up, [1.0, 0.0]),
        (pos + side + up, [1.0, 1.0]),
        (pos - side + up, [0.0, 1.0]),
    ] {
        vertices.push(TranslucentVertex {
            position: corner.to_array(),
            kind: SPRAY,
            normal: to_eye.to_array(),
            foam: opacity,
            uv,
        });
    }
    indices.extend_from_slice(&[start, start + 1, start + 2, start, start + 2, start + 3]);
}

fn camera(view: usize) -> CameraFrame {
    let (eye, target, fov_deg) = match view {
        1 => (
            Vec3::new(10.7, 3.1, -1.8),
            Vec3::new(-3.4, 0.25, -5.4),
            57.0,
        ),
        2 => return camp_camera(CAMP_ANCHORS[0]),
        // Along the shore with the sun behind the left shoulder, framed like
        // the Swash overview picture.
        5 => (
            Vec3::new(-1.0, 1.70, -0.4),
            Vec3::new(6.2, -0.45, -4.0),
            58.0,
        ),
        4 => (
            Vec3::new(-1.9, 1.68, -1.0),
            Vec3::new(1.1, -0.32, -6.4),
            58.0,
        ),
        _ => (
            Vec3::new(0.80, 1.78, 4.03),
            Vec3::new(0.5, -0.78, -7.4),
            54.0,
        ),
    };
    CameraFrame {
        eye: eye + SURF_COVE_POS,
        target: target + SURF_COVE_POS,
        up: Vec3::Y,
        fov_deg,
        near: 0.08,
        far: 1180.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    }
}

/// Fixed dry upper-foreshore line for the T5 footprint evidence. The run-up
/// reach at tick 840 is about z = 4.6; z = 5.35..5.55 sits above the moving
/// swash sheet, so the dry cut and rim read clearly with the wet swash still
/// in the background of the grazing camera.
fn choose_footprint_line(_study: &Study) -> (Vec2, Vec2) {
    (Vec2::new(2.0, 5.25), Vec2::new(5.0, 5.5))
}

/// Close, grazing camera aimed at the midpoint of the staged footprint line.
fn footprint_camera(from: Vec2, to: Vec2) -> CameraFrame {
    let site = from.lerp(to, 0.5);
    let target = SURF_COVE_POS + Vec3::new(site.x, terrain_height(site.x, site.y) + 0.02, site.y);
    // Seaward, low and close: the line fills the foreground while the dune
    // rises behind it (no grass or dune surface in front of the lens).
    let mut eye = target + Vec3::new(0.42, 0.55, -1.9);
    let local_eye = eye - SURF_COVE_POS;
    let floor = terrain_height(local_eye.x, local_eye.z) + 0.35;
    if eye.y < floor {
        eye.y = floor;
    }
    CameraFrame {
        eye,
        target,
        up: Vec3::Y,
        fov_deg: 48.0,
        near: 0.05,
        far: 1180.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    }
}

/// Deterministically walk one line across the wet foreshore at `tick`. Uses
/// the same `TrackTrail` stride/gait cadence and `ShoreBed::stamp_foot` as the
/// live walker, with the live contact wetness at each foot. `TrackTrail`
/// requires strictly increasing ticks, so the staged walk advances one tick
/// per sample (the bed tick is restored to the simulation tick afterwards).
fn stage_footprint_trail(study: &mut Study, tick: u32, from: Vec2, to: Vec2) -> serde_json::Value {
    let mut trail = TrackTrail::default();
    let mut applied = 0_u32;
    let mut wet_sum = 0.0_f32;
    let mut wet_min = f32::INFINITY;
    let mut wet_max = 0.0_f32;
    let mut max_cut = 0.0_f32;
    let mut max_rim = 0.0_f32;
    let mut cut_volume = 0.0_f64;
    let mut rim_volume = 0.0_f64;
    {
        let Study { sim, bed, .. } = study;
        let samples = 128_i32;
        for step in 0..=samples {
            let t = step as f32 / samples as f32;
            let p = from.lerp(to, t);
            let wetness = sim.wetness_at(p.x, p.y);
            trail.step(p, tick + step as u32, wetness, |foot| {
                let stats = bed.stamp_foot(&foot);
                if stats.applied {
                    applied += 1;
                    wet_sum += foot.wetness;
                    wet_min = wet_min.min(foot.wetness);
                    wet_max = wet_max.max(foot.wetness);
                    max_cut = max_cut.max(stats.cut_depth_m);
                    max_rim = max_rim.max(stats.rim_height_m);
                    cut_volume += stats.cut_volume_m3;
                    rim_volume += stats.rim_volume_m3;
                }
            });
        }
        bed.set_tick(tick);
    }
    serde_json::json!({
        "tick": tick,
        "trail_tick_start": tick,
        "trail_tick_end": tick + 128,
        "from": [from.x, from.y],
        "to": [to.x, to.y],
        "footprints": applied,
        "wetness_min": if applied > 0 { wet_min } else { 0.0 },
        "wetness_max": wet_max,
        "wetness_mean": if applied > 0 { wet_sum / applied as f32 } else { 0.0 },
        "max_cut_depth_m": max_cut,
        "max_rim_height_m": max_rim,
        "cut_volume_m3": cut_volume,
        "rim_volume_m3": rim_volume,
        "state_hash": study.bed.state_hash_hex(),
    })
}

fn camp_camera(site: CampAnchor) -> CameraFrame {
    let center = camp_position(site);
    let offset = match site.id {
        CampId::HarborHearth => Vec3::new(-1.68, 1.07, 2.52),
        CampId::Windbreak => Vec3::new(2.3, 1.47, -2.55),
        CampId::TideWatch => Vec3::new(2.9, 1.21, 2.70),
    };
    CameraFrame {
        eye: center + offset,
        target: center + Vec3::Y * 0.59,
        up: Vec3::Y,
        fov_deg: 48.0,
        near: 0.08,
        far: 1180.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    }
}

fn inspection(sim: &Study) -> Result<(), String> {
    if sim.sim.impact_count == 0
        || sim.sim.solid_rock_cells == 0
        || sim.sim.submerged_rock_cells == 0
        || sim.fastest_inflow < 0.02
        || sim.fastest_return > -0.02
        || sim.furthest_wash - sim.smallest_wash < 0.65
        || sim.peak_damp_above_water < 0.2
        || sim.peak_foam < 0.2
        || sim.sim.total_volume_error_m3().abs() > 0.2
    {
        return Err(format!("rocky shore acceptance failed: {}", sim.receipt()));
    }
    Ok(())
}

/// T5 gate shared by the live sweep and the deterministic footprint fixture.
fn bed_gate(study: &Study, label: &str) -> Result<(), String> {
    let bed = &study.bed;
    bed.validate()
        .map_err(|reason| format!("{label}: {reason}"))?;
    let ledger = bed.ledger();
    let moved = ledger.stamp_cut_m3
        + ledger.flow_eroded_m3
        + ledger.avalanche_moved_m3
        + ledger.tool_dig_m3
        + ledger.tool_place_m3
        + ledger.tool_rill_m3
        + ledger.tool_smooth_moved_m3;
    let closure = bed.closure_error_m3().abs();
    if !closure.is_finite() || closure > 1e-6 + 0.005 * moved {
        return Err(format!(
            "{label}: shore bed ledger closure {closure:.6e} m³ (moved {moved:.6e})"
        ));
    }
    let (lo, hi) = bed.delta_min_max();
    if lo < -shore_bed::MAX_CUT_M - 1e-5 || hi > shore_bed::MAX_FILL_M + 1e-5 {
        return Err(format!(
            "{label}: shore bed delta out of bounds ({lo}, {hi})"
        ));
    }
    if !(bed.max_shear_pa().is_finite()
        && bed.max_shear_excess().is_finite()
        && ledger.avalanche_moved_m3.is_finite())
    {
        return Err(format!("{label}: shore bed diagnostics are not finite"));
    }
    if study.sim.total_volume_error_m3().abs() > 0.01 {
        return Err(format!(
            "{label}: water volume residual {} left the accounting envelope",
            study.sim.total_volume_error_m3()
        ));
    }
    // Calibrated after the root review found 22 m³ of gross erosion left
    // visible sand terraces in the 01/07 ocean views. Background transport is
    // now 5% of the reference budget (anomaly wash and rock moat unchanged),
    // so the 1200-tick live sweep must stay near ~1.5 m³ total.
    if ledger.flow_eroded_m3 > 4.0 {
        return Err(format!(
            "{label}: gross flow erosion {} exceeds the calibrated background budget",
            ledger.flow_eroded_m3
        ));
    }
    Ok(())
}

/// Deterministically stamp one wet 0.30 m boot into the live bed at tick 1200
/// and record the measured cut, rim and volume closure. This runs after the
/// swept receipt is captured, so it cannot alter the sweep numbers above.
fn footprint_fixture(study: &mut Study) -> Result<serde_json::Value, String> {
    let tick = study.sim.tick;
    let foot = FootPlacement {
        center: Vec2::new(-2.05, 2.05),
        heading: Vec2::new(1.0, 0.0),
        wetness: 0.9,
        left: false,
        tick,
    };
    let stats = study.bed.stamp_foot(&foot);
    if !stats.applied {
        return Err("deterministic footprint fixture did not apply".into());
    }
    if !(0.010..=0.030).contains(&stats.cut_depth_m) {
        return Err(format!(
            "footprint cut {} mm is outside the accepted 10-30 mm band",
            stats.cut_depth_m * 1000.0
        ));
    }
    if !(0.002..=0.008).contains(&stats.rim_height_m) {
        return Err(format!(
            "footprint rim {} mm is outside the accepted 2-8 mm band",
            stats.rim_height_m * 1000.0
        ));
    }
    let balance =
        (stats.cut_volume_m3 - stats.rim_volume_m3).abs() / stats.cut_volume_m3.max(f64::EPSILON);
    if balance > 0.005 {
        return Err(format!("footprint cut/rim volume imbalance {balance:.4}"));
    }
    let closure = study.bed.closure_error_m3().abs();
    let moved = study.bed.ledger().stamp_cut_m3 + study.bed.ledger().flow_eroded_m3;
    if closure > 1e-6 + 0.005 * moved {
        return Err(format!("footprint fixture ledger closure {closure:.6e} m³"));
    }
    let snapshot = study.bed.snapshot();
    let mut restored = ShoreBed::new_for_shore(bed_height)
        .map_err(|reason| format!("footprint fixture bed: {reason}"))?;
    restored
        .restore(snapshot)
        .map_err(|reason| format!("footprint fixture restore: {reason}"))?;
    if restored.state_hash() != study.bed.state_hash() {
        return Err("footprint fixture snapshot hash did not round-trip".into());
    }
    Ok(serde_json::json!({
        "tick": tick,
        "footprint_count": study.bed.footprint_count(),
        "cut_depth_m": stats.cut_depth_m,
        "rim_height_m": stats.rim_height_m,
        "cut_volume_m3": stats.cut_volume_m3,
        "rim_volume_m3": stats.rim_volume_m3,
        "cut_rim_relative_imbalance": balance,
        "cut_cells": stats.cut_cells,
        "rim_cells": stats.rim_cells,
        "closure_error_m3": study.bed.closure_error_m3(),
        "state_hash": study.bed.state_hash_hex(),
    }))
}

/// Deterministic sand hand-tool fixture at tick 1200: dig + pour from the
/// counted bucket, wall, rill, smooth. Reports every receipt and the closure.
fn sand_tools_fixture(study: &mut Study) -> Result<serde_json::Value, String> {
    let tick = study.sim.tick;
    let center = Vec2::new(0.95, 2.2);
    let mut bucket = 0.0012_f64;
    let mut receipts: Vec<serde_json::Value> = Vec::new();
    let dig = study.bed.dig(center, 0.30, 0.026);
    if !dig.applied {
        return Err("sand tools fixture: dig did not apply".into());
    }
    bucket += dig.volume_m3;
    receipts.push(serde_json::json!({
        "kind": "dig", "applied": dig.applied, "volume_m3": dig.volume_m3,
        "cells": dig.cells, "peak_change_m": dig.peak_change_m,
    }));
    let pour = study.bed.pour_heap(center + Vec2::new(0.72, 0.12), 0.30, 0.04, bucket);
    if !pour.applied {
        return Err("sand tools fixture: pour_heap did not apply".into());
    }
    if pour.volume_m3 > bucket + 1e-12
        || (pour.source_budget_m3 - pour.volume_m3 - pour.returned_m3).abs() > 1e-12
    {
        return Err("sand tools fixture: pour source budget did not close".into());
    }
    bucket -= pour.volume_m3;
    receipts.push(serde_json::json!({
        "kind": "pour_heap", "applied": pour.applied, "volume_m3": pour.volume_m3,
        "source_budget_m3": pour.source_budget_m3, "returned_m3": pour.returned_m3,
        "cells": pour.cells, "peak_change_m": pour.peak_change_m,
    }));
    let wall = study.bed.wall_line(
        center + Vec2::new(-0.35, 0.5),
        center + Vec2::new(0.6, 0.72),
        0.15,
        0.04,
        0.6,
        0.0007,
    );
    if !wall.applied {
        return Err("sand tools fixture: wall_line did not apply".into());
    }
    receipts.push(serde_json::json!({
        "kind": "wall_line", "applied": wall.applied, "volume_m3": wall.volume_m3,
        "source_budget_m3": wall.source_budget_m3, "returned_m3": wall.returned_m3,
        "cells": wall.cells, "peak_change_m": wall.peak_change_m,
    }));
    let rill = study.bed.rill(
        center + Vec2::new(-0.55, 0.95),
        None,
        0.55,
        0.12,
        0.018,
    );
    if !rill.applied {
        return Err("sand tools fixture: rill did not apply".into());
    }
    receipts.push(serde_json::json!({
        "kind": "rill", "applied": rill.applied, "volume_m3": rill.volume_m3,
        "cells": rill.cells, "peak_change_m": rill.peak_change_m,
    }));
    let smooth = study.bed.smooth(center, 0.26, 0.5);
    if !smooth.applied {
        return Err("sand tools fixture: smooth did not apply".into());
    }
    receipts.push(serde_json::json!({
        "kind": "smooth", "applied": smooth.applied, "volume_m3": smooth.volume_m3,
        "cells": smooth.cells, "peak_change_m": smooth.peak_change_m,
    }));
    study.bed.validate().map_err(|reason| format!("sand tools: {reason}"))?;
    let ledger = study.bed.ledger();
    let closure = study.bed.closure_error_m3().abs();
    let moved = ledger.tool_dig_m3
        + ledger.tool_place_m3
        + ledger.tool_rill_m3
        + ledger.tool_smooth_moved_m3;
    if closure > 1e-6 + 0.005 * moved {
        return Err(format!("sand tools fixture ledger closure {closure:.6e} m³"));
    }
    let (lo, hi) = study.bed.delta_min_max();
    Ok(serde_json::json!({
        "tick": tick,
        "operations": ledger.tool_operations,
        "bucket_start_m3": 0.0012,
        "bucket_end_m3": bucket,
        "closed_source_budget": true,
        "receipts": receipts,
        "tool_dig_m3": ledger.tool_dig_m3,
        "tool_place_m3": ledger.tool_place_m3,
        "tool_rill_m3": ledger.tool_rill_m3,
        "tool_smooth_moved_m3": ledger.tool_smooth_moved_m3,
        "tool_source_spent_m3": ledger.tool_source_spent_m3,
        "closure_error_m3": study.bed.closure_error_m3(),
        "delta_min_m": lo,
        "delta_max_m": hi,
        "state_hash": study.bed.state_hash_hex(),
    }))
}

pub(super) fn verify() -> Result<(), String> {
    let mut study = Study::new(true)?;
    let mut clean = Study::new(false)?;
    let mut last_crest = None::<f32>;
    let mut crest_frames = 0;
    let mut max_crest_travel = 0.0_f32;
    for _ in 0..840 {
        study.step();
        clean.step();
        if study.sim.tick % 2 == 0 {
            study
                .breakers
                .update(&study.sim.grid, study.sim.tick as f32 * DT);
            let crest = (!study.breakers.indices.is_empty())
                .then(|| study.breakers.crest_z())
                .flatten();
            if let Some(current) = crest {
                crest_frames += 1;
                if let Some(previous) = last_crest {
                    max_crest_travel = max_crest_travel.max((current - previous).abs());
                }
            }
            last_crest = crest;
        }
    }
    inspection(&study)?;
    bed_gate(&study, "sweep at tick 840")?;
    if crest_frames < 30 || max_crest_travel > 0.32 {
        return Err(format!(
            "breaker continuity failed: {crest_frames} visible 30 Hz frames, {max_crest_travel:.3} m maximum travel"
        ));
    }
    let g = &study.sim.grid;
    let deflection = g
        .water_depth
        .iter()
        .zip(&clean.sim.grid.water_depth)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        * g.cell_size
        * g.cell_size;
    if clean.sim.impact_count != 0 || deflection < 1.0 {
        return Err(format!(
            "obstacle control did not isolate interactions ({deflection:.3} m³)"
        ));
    }
    // S0 wetness field gates: finite/bounded two-layer state, the deterministic
    // persistence fixture and a feedback-off control that leaves water alone.
    let contact = study.sim.contact_field();
    let layers_finite = contact
        .film()
        .iter()
        .chain(contact.pore())
        .chain(contact.head_m())
        .all(|value| value.is_finite());
    let layers_bounded = contact
        .film()
        .iter()
        .chain(contact.pore())
        .all(|value| (0.0..=1.0).contains(value))
        && study
            .sim
            .foam_residue()
            .density()
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value));
    if !layers_finite || !layers_bounded {
        return Err("shore contact state is not finite and bounded".into());
    }
    if contact.revision() != study.sim.tick {
        return Err(format!(
            "shore contact revision {} disagrees with tick {}",
            contact.revision(),
            study.sim.tick
        ));
    }
    let s0 = foreplay_terrain::shore_contact::s0_fixture().map_err(|err| err.to_string())?;
    if !s0.seed_gate_passed {
        return Err(format!("S0 wetness seed gate failed: {s0:?}"));
    }
    let mut feedback = Study::new(true)?;
    let mut frozen = Study::new(true)?;
    frozen.sim.contact_feedback = false;
    for _ in 0..240 {
        feedback.step();
        frozen.step();
    }
    let water_identical = feedback.sim.grid.water_depth == frozen.sim.grid.water_depth
        && feedback.sim.grid.flux_x == frozen.sim.grid.flux_x
        && feedback.sim.grid.flux_z == frozen.sim.grid.flux_z
        && feedback.sim.grid.foam == frozen.sim.grid.foam
        && feedback.sim.total_volume_error_m3() == frozen.sim.total_volume_error_m3();
    if !water_identical
        || feedback.sim.contact_field().state_hash() == frozen.sim.contact_field().state_hash()
    {
        return Err(
            "shore contact feedback-off control did not isolate field state from water/volume"
                .into(),
        );
    }
    let mut live = Study::new(true)?;
    for tick in 0..144 {
        if matches!(tick, 49 | 88) {
            live.toggle_fuel();
        }
        live.step();
    }
    let mut restored = Study::new(true)?;
    let mut progress = 0;
    while restored.sim.tick < live.sim.tick {
        restored.replay_step(&live.fuel_changes, &mut progress);
    }
    let saved_memory = live.sim.memory_snapshot();
    let saved_memory_json = serde_json::to_vec(&saved_memory).map_err(|err| err.to_string())?;
    let saved_memory_bytes = saved_memory_json.len();
    let decoded_memory: ShoreMemorySnapshot =
        serde_json::from_slice(&saved_memory_json).map_err(|err| err.to_string())?;
    if decoded_memory != saved_memory {
        return Err("shore contact memory snapshot did not survive a serde round-trip".into());
    }
    if restored.fuel != live.fuel
        || restored.hearths[0].light(restored.sim.tick as f32 * DT)
            != live.hearths[0].light(live.sim.tick as f32 * DT)
        || restored.sim.grid.foam != live.sim.grid.foam
        || restored.sim.grid.water_depth != live.sim.grid.water_depth
        || restored.sim.memory_snapshot() != saved_memory
    {
        return Err(
            "checkpoint replay diverged from continuous fuel, foam, water or contact state".into(),
        );
    }
    // Restore the saved contact/foam memory exactly as the checkpoint path does,
    // then prove 10 s of continued simulation stays bit-identical.
    restored
        .sim
        .restore_memory(decoded_memory)
        .map_err(|err| format!("shore memory restore failed: {err}"))?;
    if restored.sim.memory_snapshot() != saved_memory {
        return Err("shore contact snapshot restore changed the replayed state".into());
    }
    for _ in 0..600 {
        live.step();
        restored.step();
    }
    if live.sim.grid.foam != restored.sim.grid.foam
        || live.sim.grid.water_depth != restored.sim.grid.water_depth
        || live.sim.contact_field().state_hash() != restored.sim.contact_field().state_hash()
        || live.sim.memory_snapshot() != restored.sim.memory_snapshot()
    {
        return Err("shore contact state diverged in the 10 s after checkpoint reload".into());
    }
    let mut receipt = study.receipt();
    receipt["s0_wetness_fixture"] = serde_json::to_value(&s0).map_err(|err| err.to_string())?;
    receipt["shore_memory_snapshot_bytes"] = saved_memory_bytes.into();
    while study.sim.tick < 1200 {
        study.step();
    }
    receipt["shore_contact_at_tick_1200"] = study.contact_receipt();
    receipt["shore_bed"] = study.bed_receipt();
    receipt["shore_bed_at_tick_1200"] = study.bed_receipt();
    bed_gate(&study, "live 1200-tick sweep")?;
    receipt["footprint_fixture"] = footprint_fixture(&mut study)?;
    bed_gate(&study, "after deterministic footprint fixture")?;
    receipt["sand_tools_fixture"] = sand_tools_fixture(&mut study)?;
    bed_gate(&study, "after deterministic sand-tools fixture")?;
    let windbreak = CAMP_ANCHORS[1];
    let tidewatch = CAMP_ANCHORS[2];
    if study.weather.rain < 0.7
        || !matches!(
            assess_rest(windbreak, study.camp_conditions(windbreak)),
            RestOutcome::Ready(_)
        )
        || !matches!(
            assess_rest(tidewatch, study.camp_conditions(tidewatch)),
            RestOutcome::Unsafe(_)
        )
    {
        return Err("peak squall did not separate usable shelter from the exposed camp".into());
    }
    receipt["crest_visible_frames_30hz"] = crest_frames.into();
    receipt["crest_max_adjacent_travel_m"] = max_crest_travel.into();
    receipt["squall_rain_at_tick_1200"] = study.weather.rain.into();
    println!(
        "ROCKY SHORE PASS (obstacle depth difference {deflection:.3} m³, exact checkpoint replay, squall shelter gate)\n{receipt}"
    );
    Ok(())
}

fn capture_frame(
    out: &Path,
    name: &str,
    study: &mut Study,
    renderer: &mut IslandRenderer,
    camera: CameraFrame,
    weather: WeatherPreset,
) -> Result<(), String> {
    study.sync(renderer, &camera);
    renderer.render_to_png(
        &out.join(name),
        &camera,
        weather,
        study.sim.tick as f32 * DT,
        &study.dragon.live_instances(),
    )
}

/// Capture-only: clear meadow grass within `radius_m` of the staged footprint
/// line and re-upload the instance buffer so blades cannot hide the geometry.
fn clear_grass_near_line(
    study: &mut Study,
    renderer: &mut IslandRenderer,
    from: Vec2,
    to: Vec2,
    radius_m: f32,
) {
    let segment = to - from;
    let length_sq = segment.length_squared().max(1e-6);
    let radius_sq = radius_m * radius_m;
    study.grass.retain(|instance| {
        let p = Vec3::from_array(instance.root_pos) - SURF_COVE_POS;
        let q = Vec2::new(p.x, p.z);
        let t = ((q - from).dot(segment) / length_sq).clamp(0.0, 1.0);
        let closest = from + segment * t;
        q.distance_squared(closest) > radius_sq
    });
    renderer.upload_grass_instances(&study.grass);
}

/// JSON view of one sand-tool receipt.
fn sand_tool_json(receipt: &shore_bed::SandToolReceipt) -> serde_json::Value {
    serde_json::json!({
        "kind": receipt.kind.map(|kind| kind.label()),
        "applied": receipt.applied,
        "volume_m3": receipt.volume_m3,
        "source_budget_m3": receipt.source_budget_m3,
        "returned_m3": receipt.returned_m3,
        "cells": receipt.cells,
        "peak_change_m": receipt.peak_change_m,
        "closure_error_m3": receipt.closure_error_m3,
    })
}

/// Deterministic T6 sand-tools proof at tick 1220: 8 counted hand-tool
/// operations (2 dig, 3 pour_heap, wall_line, rill, smooth) staged just
/// landward of the footprint line, in the same fixed camera. Volume comes from
/// one counted bucket: digs add loose volume, pour/wall decrement it by their
/// `volume_m3` and the unused budget is the receipt `returned_m3`.
fn stage_sand_tools_proof(
    study: &mut Study,
    line_from: Vec2,
    line_to: Vec2,
) -> Result<serde_json::Value, String> {
    let tick = study.sim.tick;
    let center = line_from.lerp(line_to, 0.5);
    let heading = (line_to - line_from).normalize_or_zero();
    let right = Vec2::new(heading.y, -heading.x);
    let land = Vec2::new(-right.x, -right.y);
    let bucket_start = 0.0072_f64;
    let mut bucket = bucket_start;
    let mut receipts: Vec<serde_json::Value> = Vec::new();
    let mut fail = |what: &str, receipt: &shore_bed::SandToolReceipt| -> String {
        format!(
            "sand-tools capture: {what} refused (kind {:?}, budget {})",
            receipt.kind, receipt.source_budget_m3
        )
    };

    let dig_a_at = center + land * 0.30 + heading * 0.95;
    let dig_a = study.bed.dig(dig_a_at, 0.26, 0.034);
    if !dig_a.applied {
        return Err(fail("dig A", &dig_a));
    }
    bucket += dig_a.volume_m3;
    receipts.push(sand_tool_json(&dig_a));

    for (index, offset) in [0.42_f32, 0.0, -0.58].into_iter().enumerate() {
        let at = center + land * (0.30 + 0.02 * index as f32) + heading * offset;
        let budget = bucket.min(0.0016);
        let receipt = study.bed.pour_heap(at, 0.25, 0.05, budget);
        if !receipt.applied {
            return Err(fail("pour_heap", &receipt));
        }
        if receipt.volume_m3 > budget + 1e-12
            || (receipt.source_budget_m3 - receipt.volume_m3 - receipt.returned_m3).abs() > 1e-12
        {
            return Err("sand-tools capture: pour source budget did not close".into());
        }
        bucket -= receipt.volume_m3;
        receipts.push(sand_tool_json(&receipt));
    }

    let wall_from = center + land * 0.62 - heading * 0.66;
    let wall_to = center + land * 0.62 + heading * 0.66;
    let wall_budget = bucket.min(0.0030);
    let wall = study.bed.wall_line(wall_from, wall_to, 0.16, 0.06, 0.8, wall_budget);
    if !wall.applied {
        return Err(fail("wall_line", &wall));
    }
    if wall.volume_m3 > wall_budget + 1e-12 {
        return Err("sand-tools capture: wall exceeded its source budget".into());
    }
    bucket -= wall.volume_m3;
    receipts.push(sand_tool_json(&wall));

    let rill_start = center + land * 0.72 - heading * 0.45;
    let rill = study.bed.rill(rill_start, None, 0.65, 0.13, 0.022);
    if !rill.applied {
        return Err(fail("rill", &rill));
    }
    receipts.push(sand_tool_json(&rill));

    let dig_b_at = center + land * 0.26 - heading * 0.98;
    let dig_b = study.bed.dig(dig_b_at, 0.24, 0.032);
    if !dig_b.applied {
        return Err(fail("dig B", &dig_b));
    }
    bucket += dig_b.volume_m3;
    receipts.push(sand_tool_json(&dig_b));

    let smooth = study.bed.smooth(center + land * 0.32, 0.26, 0.5);
    if !smooth.applied {
        return Err(fail("smooth", &smooth));
    }
    receipts.push(sand_tool_json(&smooth));

    study
        .bed
        .validate()
        .map_err(|reason| format!("sand-tools capture: {reason}"))?;
    let ledger = study.bed.ledger();
    let closure = study.bed.closure_error_m3().abs();
    let moved = ledger.tool_dig_m3
        + ledger.tool_place_m3
        + ledger.tool_rill_m3
        + ledger.tool_smooth_moved_m3;
    if closure > 1e-6 + 0.005 * moved {
        return Err(format!("sand-tools capture ledger closure {closure:.6e} m³"));
    }
    let (lo, hi) = study.bed.delta_min_max();
    Ok(serde_json::json!({
        "tick": tick,
        "operations": ledger.tool_operations,
        "bucket_start_m3": bucket_start,
        "bucket_end_m3": bucket,
        "bucket_balance_error_m3": (bucket_start + ledger.tool_dig_m3
            - ledger.tool_place_m3 - bucket).abs(),
        "receipts": receipts,
        "tool_dig_m3": ledger.tool_dig_m3,
        "tool_place_m3": ledger.tool_place_m3,
        "tool_rill_m3": ledger.tool_rill_m3,
        "tool_smooth_moved_m3": ledger.tool_smooth_moved_m3,
        "tool_source_spent_m3": ledger.tool_source_spent_m3,
        "tool_operations": ledger.tool_operations,
        "closure_error_m3": study.bed.closure_error_m3(),
        "delta_min_m": lo,
        "delta_max_m": hi,
        "state_hash": study.bed.state_hash_hex(),
    }))
}

/// Same fixed study camera without dynamic actors. The dragon's live flight
/// instances otherwise fill the close footprint evidence shot.
fn capture_bed_frame(
    out: &Path,
    name: &str,
    study: &mut Study,
    renderer: &mut IslandRenderer,
    camera: CameraFrame,
    weather: WeatherPreset,
) -> Result<(), String> {
    study.sync(renderer, &camera);
    renderer.render_to_png(
        &out.join(name),
        &camera,
        weather,
        study.sim.tick as f32 * DT,
        &[],
    )
}

pub(super) fn capture(out: &Path, movie: bool) -> Result<(), String> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let (width, height) = if movie { (960, 540) } else { (1600, 900) };
    let mut renderer = IslandRenderer::new_headless(width, height)?;
    println!(
        "Rocky shore capture: {} ({:?})",
        renderer.adapter_info().name,
        renderer.adapter_info().backend
    );
    let mut study = Study::new(true)?;
    study.set_bed_feedback(false);
    study.upload(&mut renderer);
    let weather = WeatherPreset::CoastalSun;
    let mut best = None::<(u32, usize)>;
    let mut beach_tick = None;
    for tick in 1..=840 {
        study.step();
        if study.spray.len() > best.map_or(0, |(_, count)| count) {
            best = Some((tick, study.spray.len()));
        }
        if movie && (161..=760).contains(&tick) && tick % 2 == 0 {
            let view = if tick < 610 { 0 } else { 1 };
            let frame = (tick - 162) / 2;
            capture_frame(
                out,
                &format!("frame-{frame:04}.png"),
                &mut study,
                &mut renderer,
                camera(view),
                weather,
            )?;
        }
        if !movie && tick >= 504 && (tick - 504) % 56 == 0 {
            // One wave period at the clear-shallows camera: run-up, thin
            // sheet, retreat and the wet band it leaves.
            capture_frame(
                out,
                &format!("13-runup-{}.png", (tick - 504) / 56),
                &mut study,
                &mut renderer,
                camera(4),
                weather,
            )?;
        }
        if beach_tick.is_none()
            && tick > 190
            && study.spray.len() > 215
            && study.strikes.last().is_some_and(|last| tick - last > 10)
        {
            let cam = camera(0);
            study.sync(&mut renderer, &cam);
            renderer.render_to_png(
                &out.join("01-breaker.png"),
                &cam,
                weather,
                tick as f32 * DT,
                &[],
            )?;
            beach_tick = Some(tick);
        }
    }
    inspection(&study)?;
    let peak = best.map_or(430, |(tick, _)| tick);
    let mut study = Study::new(true)?;
    study.set_bed_feedback(false);
    study.upload(&mut renderer);
    let mut recession_tick = None;
    for tick in 1..=840 {
        study.step();
        if tick == peak {
            let cam = camera(1);
            study.sync(&mut renderer, &cam);
            renderer.render_to_png(
                &out.join("02-rock-impact.png"),
                &cam,
                weather,
                tick as f32 * DT,
                &[],
            )?;
            if !movie {
                // Deterministic lens-wet proof at the same impact tick: inject
                // one close splash into the same LensFilm state used by live
                // impacts, render, then clear before the dry control shots.
                study.lens_film.splash(0.85);
                study.sync(&mut renderer, &cam);
                renderer.render_to_png(
                    &out.join("02c-lens-wet.png"),
                    &cam,
                    weather,
                    tick as f32 * DT,
                    &[],
                )?;
                study.lens_film.clear();
                study.sync(&mut renderer, &cam);
            }
            if !movie {
                // Separate the receiver, primary sheet and spray at the
                // same simulation tick so lighting seams can be isolated.
                renderer.update_dynamic_barrel(
                    &study.water[..study.water_count],
                    &study.water_indices[..study.water_index_count],
                );
                renderer.render_to_png(
                    &out.join("02a-water-surface.png"),
                    &cam,
                    weather,
                    tick as f32 * DT,
                    &[],
                )?;
                renderer.update_dynamic_barrel(&[], &[]);
                renderer.render_to_png(
                    &out.join("02b-opaque-receiver.png"),
                    &cam,
                    weather,
                    tick as f32 * DT,
                    &[],
                )?;
            }
            if beach_tick.is_none() {
                let cam = camera(0);
                study.sync(&mut renderer, &cam);
                renderer.render_to_png(
                    &out.join("01-breaker.png"),
                    &cam,
                    weather,
                    tick as f32 * DT,
                    &[],
                )?;
                beach_tick = Some(tick);
            }
        }
        let stage = study.sim.grid.sample_world(-6.5, -7.4).map_or(0.0, |v| v.0);
        if recession_tick.is_none()
            && tick > peak + 36
            && study.sim.rock_wet_height(1) > stage + 0.36
            && study.spray.len() < 80
        {
            let cam = camera(1);
            study.sync(&mut renderer, &cam);
            renderer.render_to_png(
                &out.join("03-wet-rock-after-backwash.png"),
                &cam,
                weather,
                tick as f32 * DT,
                &[],
            )?;
            study.film = false;
            study.sync(&mut renderer, &cam);
            renderer.render_to_png(
                &out.join("04-same-tick-dry-rock-control.png"),
                &cam,
                weather,
                tick as f32 * DT,
                &[],
            )?;
            study.film = true;
            recession_tick = Some(tick);
        }
    }
    capture_frame(
        out,
        "05-shore-hearth.png",
        &mut study,
        &mut renderer,
        camera(2),
        WeatherPreset::GoldenHour,
    )?;
    let mut receipt = study.receipt();
    capture_frame(
        out,
        "07-clear-shallows.png",
        &mut study,
        &mut renderer,
        camera(4),
        weather,
    )?;

    // ---- T5 granular bed evidence: fixed camera, fixed tick (840) ----------
    let (line_from, line_to) = choose_footprint_line(&study);
    clear_grass_near_line(&mut study, &mut renderer, line_from, line_to, 1.8);
    let footprint_view = footprint_camera(line_from, line_to);
    capture_bed_frame(
        out,
        "10a-shore-bed-before.png",
        &mut study,
        &mut renderer,
        footprint_view,
        weather,
    )?;
    let footprint_tick = study.sim.tick;
    let footprint_staging = stage_footprint_trail(&mut study, footprint_tick, line_from, line_to);
    capture_bed_frame(
        out,
        "10-footprint-bed.png",
        &mut study,
        &mut renderer,
        footprint_view,
        weather,
    )?;
    receipt["shore_bed_at_footprint_tick"] = study.bed_receipt();
    receipt["footprint_staging"] = footprint_staging;

    // ---- T6 sand hand-tools proof (tick 840): 8 counted ops ----------------
    let sand_tools = stage_sand_tools_proof(&mut study, line_from, line_to)?;
    // Dedicated close camera centred on the tool cluster (0.5 m landward of
    // the footprint line) with low golden-hour light to sculpt the relief.
    let tools_view = footprint_camera(line_from + Vec2::new(0.0, 0.5), line_to + Vec2::new(0.0, 0.5));
    capture_bed_frame(
        out,
        "12-sand-tools.png",
        &mut study,
        &mut renderer,
        tools_view,
        weather,
    )?;
    receipt["sand_tools"] = sand_tools;
    receipt["shore_bed_after_tools"] = study.bed_receipt();

    let mut flight = Study::new(true)?;
    flight.set_bed_feedback(false);
    for tick in 1..=568 {
        flight.step();
        if tick == 434 || (movie && tick >= 426 && tick % 2 == 0) {
            let camera = flight.dragon.live_camera();
            let name = if tick == 434 && !movie {
                "06-cove-dragon.png".to_owned()
            } else if movie {
                format!("frame-{:04}.png", 300 + (tick - 426) / 2)
            } else {
                continue;
            };
            capture_frame(out, &name, &mut flight, &mut renderer, camera, weather)?;
        }
    }
    for tick in 841..=1220 {
        if tick == 960 {
            study.toggle_fuel();
        }
        if tick == 1024 {
            study.toggle_fuel();
        }
        study.step();
        if movie && tick <= 1024 && tick % 2 == 0 {
            let mut cam = camera(2);
            let angle = -0.14 + (tick - 842) as f32 * 0.0018;
            cam.eye = cam.target + Quat::from_rotation_y(angle) * (cam.eye - cam.target);
            capture_frame(
                out,
                &format!("frame-{:04}.png", 372 + (tick - 842) / 2),
                &mut study,
                &mut renderer,
                cam,
                WeatherPreset::GoldenHour,
            )?;
        }
        if tick == 1004 {
            capture_frame(
                out,
                "09-hearth-fuel-cut.png",
                &mut study,
                &mut renderer,
                camera(2),
                WeatherPreset::GoldenHour,
            )?;
        }
        if tick == 1200 || (movie && (1126..=1220).contains(&tick) && tick % 2 == 0) {
            let cam = camp_camera(CAMP_ANCHORS[1]);
            let name = if movie {
                format!("frame-{:04}.png", 464 + (tick - 1126) / 2)
            } else {
                "08-windbreak-squall.png".to_owned()
            };
            capture_frame(
                out,
                &name,
                &mut study,
                &mut renderer,
                cam,
                WeatherPreset::CoastalSun,
            )?;
        }
    }
    // Same camera after 380 more ticks (one-plus wave period, into the squall):
    // the footprints have been subject to run-up/backwash and shear bedload.
    capture_bed_frame(
        out,
        "11-shore-bed-erosion.png",
        &mut study,
        &mut renderer,
        footprint_view,
        weather,
    )?;
    receipt["shore_bed_at_1220"] = study.bed_receipt();
    receipt["footprint_staging"]["erosion_tick"] = study.sim.tick.into();
    receipt["footprint_staging"]["footprints_after_wash"] = study.bed.footprint_count().into();
    receipt["footprint_staging"]["eroded_volume_after_wash"] =
        study.bed.ledger().flow_eroded_m3.into();

    receipt["capture"] = serde_json::json!({
        "backend": format!("{:?}", renderer.adapter_info().backend),
        "adapter": renderer.adapter_info().name,
        "size": [width, height],
        "beach_tick": beach_tick,
        "rock_impact_tick": peak,
        "wet_dry_comparison_tick": recession_tick,
        "frame_sequence_30hz": movie,
        "frames": if movie { 512 } else { 0 },
        "dragon_tick": 434,
        "hearth_tick": 840,
        "footprint_tick": 840,
        "footprint_erosion_tick": 1220,
        "sand_tools_tick": 840,
        "fuel_cut_tick": 960,
        "smolder_tick": 1004,
        "squall_tick": 1200,
    });
    let receipt = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
    fs::write(out.join("receipt.json"), receipt).map_err(|e| e.to_string())?;
    if recession_tick.is_none() {
        return Err("capture found no sufficiently receded frame for the wet/dry pair".into());
    }
    Ok(())
}

/// A few fixed views over one wave, for a side-by-side with the Swash
/// pictures. Add `--calm` for the comparable sea.
pub(super) fn capture_compare(out: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|err| err.to_string())?;
    let mut renderer = IslandRenderer::new_headless(1600, 900)?;
    let mut study = Study::new(true)?;
    study.set_bed_feedback(false);
    study.upload(&mut renderer);
    for tick in 1..=672_u32 {
        study.step();
        if tick >= 504 && (tick - 504) % 56 == 0 {
            for (name, view) in [("along", 5), ("shallows", 4)] {
                capture_frame(
                    out,
                    &format!("{name}-{}.png", (tick - 504) / 56),
                    &mut study,
                    &mut renderer,
                    camera(view),
                    WeatherPreset::CoastalSun,
                )?;
            }
        }
    }
    Ok(())
}

/// Median, 95th percentile and worst of one column, in milliseconds.
fn spread(mut values: Vec<f64>) -> [f64; 3] {
    if values.is_empty() {
        return [0.0; 3];
    }
    values.sort_by(f64::total_cmp);
    let at = |share: f64| values[((values.len() - 1) as f64 * share).round() as usize];
    [at(0.5), at(0.95), at(1.0)]
}

/// `--rocky-shore-bench [FRAMES] [WIDTHxHEIGHT]`: times the live shore without
/// a window, prints a table and exits. Each frame advances the simulation by
/// one 60 Hz display frame and waits for the GPU, so the CPU and GPU columns
/// do not overlap. Reaching a wave comes first and is not timed.
pub(super) fn bench(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "Usage: fernbank_island --rocky-shore-bench [FRAMES] [WIDTHxHEIGHT] [--calm]";
    let (mut frames, mut size) = (240_usize, (1920_u32, 1080_u32));
    for arg in args.iter().filter(|arg| *arg != "--calm") {
        let parsed = if let Some((w, h)) = arg.split_once('x') {
            w.parse()
                .ok()
                .zip(h.parse().ok())
                .filter(|&(w, h)| w > 0 && h > 0)
                .map(|value| size = value)
        } else {
            arg.parse()
                .ok()
                .filter(|&n| n > 0)
                .map(|value| frames = value)
        };
        parsed.ok_or_else(|| format!("unknown argument {arg}\n{USAGE}"))?;
    }
    let mut renderer = IslandRenderer::new_headless(size.0, size.1)?;
    let timestamps = renderer.enable_pass_timing();
    let target = renderer.benchmark_target();
    let mut study = Study::new(true)?;
    study.upload(&mut renderer);
    while study.sim.tick < 504 {
        study.step();
    }
    let info = renderer.adapter_info();
    println!(
        "ROCKY SHORE BENCH {} ({:?}) {}x{} sea={} fine_band={} frames={frames} gpu_timestamps={timestamps}",
        info.name,
        info.backend,
        size.0,
        size.1,
        if calm_sea() { "calm" } else { "surf" },
        study.sim.band_enabled(),
    );
    println!("milliseconds: median / 95th percentile / worst");

    let warm_up = 10;
    for (name, view) in [("beach", 0), ("shallows", 4), ("along", 5)] {
        let camera = camera(view);
        let mut columns: [Vec<f64>; 5] = Default::default();
        let mut passes: [Vec<f64>; 4] = Default::default();
        for frame in 0..warm_up + frames {
            let start = Instant::now();
            study.step();
            let stepped = Instant::now();
            study.sync(&mut renderer, &camera);
            let flight = study.dragon.live_instances();
            let synced = Instant::now();
            let cost = renderer.render_timed(
                &target,
                &camera,
                WeatherPreset::CoastalSun,
                study.sim.tick as f32 * DT,
                &flight,
            )?;
            if frame < warm_up {
                continue;
            }
            let sim = (stepped - start).as_secs_f64() * 1000.0;
            let mesh = (synced - stepped).as_secs_f64() * 1000.0;
            let gpu = cost.gpu.unwrap_or(cost.wait);
            for (column, value) in columns.iter_mut().zip([
                sim,
                mesh,
                cost.encode,
                gpu,
                sim + mesh + cost.encode + cost.wait,
            ]) {
                column.push(value);
            }
            for (column, value) in passes.iter_mut().zip(cost.passes) {
                column.extend(value);
            }
        }
        let labels = ["cpu simulation", "cpu water mesh", "cpu encode", "gpu", "whole frame"];
        for (label, values) in labels.iter().zip(columns) {
            let [mid, high, worst] = spread(values);
            println!("{name:<9} {label:<15} {mid:8.2} / {high:8.2} / {worst:8.2}");
        }
        for (label, values) in TIMED_PASSES.iter().zip(passes) {
            if !values.is_empty() {
                let count = values.len();
                let [mid, high, worst] = spread(values);
                println!(
                    "{name:<9}   gpu {label:<9} {mid:8.2} / {high:8.2} / {worst:8.2}  ({count} frames)"
                );
            }
        }
    }
    println!("ROCKY SHORE BENCH DONE");
    Ok(())
}

pub(super) fn windowed(smoke: bool) -> Result<(), String> {
    let loop_ = EventLoop::new().map_err(|e| e.to_string())?;
    let mut app = ShoreApp {
        study: Study::new(true)?,
        window: None,
        renderer: None,
        view: 0,
        paused: false,
        last: Instant::now(),
        accumulator: 0.0,
        restore: None,
        camp_index: 0,
        walk: Vec2::ZERO,
        walking: [false; 4],
        sand_bucket_m3: 0.0015,
        smoke_left: smoke.then_some(5),
        result: Ok(()),
    };
    loop_.run_app(&mut app).map_err(|e| e.to_string())?;
    app.result
}

struct ShoreApp {
    study: Study,
    window: Option<Arc<Window>>,
    renderer: Option<IslandRenderer>,
    view: usize,
    paused: bool,
    last: Instant,
    accumulator: f32,
    restore: Option<Restore>,
    camp_index: usize,
    walk: Vec2,
    walking: [bool; 4],
    /// Counted loose-sand bucket for the Z/X/B/V/N hand-tool lane (m³).
    sand_bucket_m3: f32,
    smoke_left: Option<u32>,
    result: Result<(), String>,
}

struct Restore {
    study: Study,
    target: u32,
    changes: Vec<u32>,
    cursor: usize,
    camp: CampId,
    memory: Option<ShoreMemorySnapshot>,
}

impl ShoreApp {
    fn move_on_beach(&mut self, dt: f32) {
        let [left, right, seaward, landward] = self.walking;
        let input = Vec2::new(
            u8::from(right) as f32 - u8::from(left) as f32,
            u8::from(landward) as f32 - u8::from(seaward) as f32,
        );
        self.walk = (self.walk + input.normalize_or_zero() * (dt * 2.6))
            .clamp(Vec2::new(-16.0, -6.5), Vec2::new(16.0, 6.5));
        let start = camera(0).eye - SURF_COVE_POS;
        let p = Vec2::new(start.x, start.z) + self.walk;
        let wetness = self.study.sim.wetness_at(p.x, p.y);
        let tick = self.study.sim.tick;
        let Study { tracks, bed, .. } = &mut self.study;
        tracks.step(p, tick, wetness, |foot| {
            bed.stamp_foot(&foot);
        });
    }

    /// Centre-screen ray to the bed: march from the camera eye through its
    /// target and bisect the first ground crossing, then clamp into the local
    /// Surf Cove bed so a tool cannot target outside the study.
    fn aim_on_bed(&self) -> Vec2 {
        let camera = self.view_camera();
        let direction = (camera.target - camera.eye).normalize_or_zero();
        let origin = camera.eye - SURF_COVE_POS;
        if direction.length_squared() < 1e-8 {
            return Vec2::ZERO;
        }
        let mut previous = 0.0_f32;
        let mut t = 0.0_f32;
        let mut hit = None;
        while t <= 160.0 {
            let p = origin + direction * t;
            let ground = terrain_height(p.x, p.z) + self.study.bed.sample_delta(p.x, p.z);
            if p.y <= ground {
                let mut lo = previous;
                let mut hi = t;
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    let q = origin + direction * mid;
                    let g = terrain_height(q.x, q.z) + self.study.bed.sample_delta(q.x, q.z);
                    if q.y > g {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                hit = Some(0.5 * (lo + hi));
                break;
            }
            previous = t;
            t += 0.25;
        }
        let point = origin + direction * hit.unwrap_or(8.0);
        Vec2::new(point.x.clamp(-23.6, 23.6), point.z.clamp(-23.6, 7.6))
    }

    fn tool_title(&self, message: &str) {
        if let Some(window) = &self.window {
            window.set_title(&format!(
                "{} · bucket {:.2} L — {SHORE_TITLE}",
                message,
                self.sand_bucket_m3 * 1000.0
            ));
        }
    }

    fn view_camera(&self) -> CameraFrame {
        if self.view == 3 {
            return self.study.dragon.live_camera();
        }
        if self.view == 2 {
            return camp_camera(CAMP_ANCHORS[self.camp_index]);
        }
        let mut camera = camera(self.view);
        if self.view == 0 {
            let eye = camera.eye - SURF_COVE_POS;
            let ground_shift = terrain_height(eye.x + self.walk.x, eye.z + self.walk.y)
                - terrain_height(eye.x, eye.z);
            let offset = Vec3::new(self.walk.x, ground_shift, self.walk.y);
            camera.eye += offset;
            camera.target += offset;
        }
        camera
    }

    fn restore_checkpoint(&mut self) -> Result<bool, String> {
        let Some(checkpoint) = shore_checkpoint::load()? else {
            return Ok(false);
        };
        let target = checkpoint.tick;
        let mut study = Study::new(true)?;
        if target == 0 {
            study.fuel = checkpoint.fuel;
        }
        self.restore = Some(Restore {
            study,
            target,
            changes: checkpoint.changes,
            cursor: 0,
            camp: checkpoint.camp,
            memory: checkpoint.memory,
        });
        Ok(true)
    }

    fn restore_slice(&mut self, budget_start: Instant) {
        if let Some(load) = &mut self.restore {
            while load.study.sim.tick < load.target && budget_start.elapsed().as_secs_f32() < 0.010
            {
                load.study.replay_step(&load.changes, &mut load.cursor);
            }
            if load.study.sim.tick == load.target {
                let mut load = self.restore.take().expect("finished restore");
                // The deterministic replay rebuilds water and foam; the saved
                // contact/stranded snapshot replaces the rebuilt memory exactly.
                if let Some(memory) = load.memory.take() {
                    if let Err(reason) = load.study.sim.restore_memory(memory) {
                        self.result = Err(format!(
                            "checkpoint contact snapshot restore failed: {reason}"
                        ));
                        return;
                    }
                }
                load.study.fuel_changes = load.changes;
                self.study = load.study;
                let wanted = CAMP_ANCHORS
                    .iter()
                    .position(|anchor| anchor.id == load.camp)
                    .unwrap_or(0);
                self.camp_index = wanted;
                if let RestOutcome::Unsafe(_) = assess_rest(
                    CAMP_ANCHORS[wanted],
                    self.study.camp_conditions(CAMP_ANCHORS[wanted]),
                ) {
                    if let RestOutcome::Ready(new) =
                        select_rest(CAMP_ANCHORS[wanted].local, |anchor| {
                            self.study.camp_conditions(anchor)
                        })
                    {
                        self.camp_index = CAMP_ANCHORS
                            .iter()
                            .position(|anchor| anchor.id == new.anchor.id)
                            .unwrap_or(wanted);
                    }
                }
                self.view = 2;
                self.accumulator = 0.0;
                if let Some(r) = &mut self.renderer {
                    self.study.upload(r);
                }
                if let Some(w) = &self.window {
                    w.set_title(SHORE_TITLE);
                }
            }
        }
    }
}

const SHORE_TITLE: &str = "Fernbank · 1 Beach (WASD) · 2 Breakers · 3 Camp (Tab to cycle) · 4 Dragons · 5 Shallows · C Safe camp · E Save · L Restore · F Fuel · R Replay · Z Dig · X Pour · V Smooth · B Wall · N Rill";

impl ApplicationHandler for ShoreApp {
    fn resumed(&mut self, active: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(SHORE_TITLE)
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 760.0));
        let setup = active
            .create_window(attrs)
            .map(Arc::new)
            .map_err(|e| e.to_string())
            .and_then(|w| IslandRenderer::new_windowed(w.clone()).map(|r| (w, r)));
        match setup {
            Ok((window, mut renderer)) => {
                for _ in 0..170 {
                    self.study.step();
                }
                self.study.upload(&mut renderer);
                self.renderer = Some(renderer);
                window.request_redraw();
                self.window = Some(window);
                self.last = Instant::now();
            }
            Err(e) => {
                self.result = Err(e);
                active.exit();
            }
        }
    }

    fn window_event(&mut self, active: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => active.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::Focused(false) => self.walking.fill(false),
            WindowEvent::KeyboardInput { ref event, .. }
                if matches!(
                    event.physical_key,
                    PhysicalKey::Code(
                        KeyCode::KeyA | KeyCode::KeyD | KeyCode::KeyW | KeyCode::KeyS
                    )
                ) =>
            {
                let slot = match event.physical_key {
                    PhysicalKey::Code(KeyCode::KeyA) => 0,
                    PhysicalKey::Code(KeyCode::KeyD) => 1,
                    PhysicalKey::Code(KeyCode::KeyW) => 2,
                    _ => 3,
                };
                self.walking[slot] = event.state == ElementState::Pressed;
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Digit1) => self.view = 0,
                    PhysicalKey::Code(KeyCode::Digit2) => self.view = 1,
                    PhysicalKey::Code(KeyCode::Digit3) => self.view = 2,
                    PhysicalKey::Code(KeyCode::Digit4) => self.view = 3,
                    PhysicalKey::Code(KeyCode::Digit5) => self.view = 4,
                    PhysicalKey::Code(KeyCode::Tab) if self.view == 2 => {
                        self.camp_index = (self.camp_index + 1) % CAMP_ANCHORS.len();
                        let site = CAMP_ANCHORS[self.camp_index];
                        if let Some(w) = &self.window {
                            w.set_title(&format!("{} — {SHORE_TITLE}", site.name));
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyC) if self.restore.is_none() => {
                        let point = self.view_camera().eye - SURF_COVE_POS;
                        let message = match select_rest(Vec2::new(point.x, point.z), |site| {
                            self.study.camp_conditions(site)
                        }) {
                            RestOutcome::Ready(site) => {
                                self.camp_index = CAMP_ANCHORS
                                    .iter()
                                    .position(|anchor| anchor.id == site.anchor.id)
                                    .unwrap_or(0);
                                self.view = 2;
                                format!(
                                    "{} · shelter comfort {:.0}%",
                                    site.anchor.name,
                                    site.comfort * 100.0
                                )
                            }
                            RestOutcome::Unsafe(reason) => reason.label().to_owned(),
                        };
                        if let Some(w) = &self.window {
                            w.set_title(&format!("{message} — {SHORE_TITLE}"));
                        }
                    }
                    PhysicalKey::Code(KeyCode::Space) => self.paused = !self.paused,
                    PhysicalKey::Code(KeyCode::KeyF) if self.restore.is_none() => {
                        self.study.toggle_fuel()
                    }
                    PhysicalKey::Code(KeyCode::KeyZ) if self.restore.is_none() => {
                        let point = self.aim_on_bed();
                        let receipt = self.study.bed.dig(point, 0.30, 0.026);
                        if receipt.applied {
                            self.sand_bucket_m3 =
                                (self.sand_bucket_m3 + receipt.volume_m3 as f32).min(0.06);
                        }
                        self.tool_title(&format!(
                            "Dig {:.1} L loose",
                            receipt.volume_m3 * 1000.0
                        ));
                    }
                    PhysicalKey::Code(KeyCode::KeyX) if self.restore.is_none() => {
                        let point = self.aim_on_bed();
                        let budget = f64::from(self.sand_bucket_m3);
                        let receipt = self.study.bed.pour_heap(point, 0.30, 0.035, budget);
                        if receipt.applied {
                            self.sand_bucket_m3 = (self.sand_bucket_m3
                                - receipt.volume_m3 as f32)
                                .max(0.0);
                        }
                        self.tool_title(&format!(
                            "Pour {:.1} L from {:.1} L (returned {:.1} L)",
                            receipt.volume_m3 * 1000.0,
                            receipt.source_budget_m3 * 1000.0,
                            receipt.returned_m3 * 1000.0
                        ));
                    }
                    PhysicalKey::Code(KeyCode::KeyV) if self.restore.is_none() => {
                        let point = self.aim_on_bed();
                        let receipt = self.study.bed.smooth(point, 0.36, 0.55);
                        self.tool_title(&format!(
                            "Smooth {:.1} L moved",
                            receipt.volume_m3 * 1000.0
                        ));
                    }
                    PhysicalKey::Code(KeyCode::KeyB) if self.restore.is_none() => {
                        let point = self.aim_on_bed();
                        let camera = self.view_camera();
                        let forward = camera.target - camera.eye;
                        let dir = Vec2::new(forward.x, forward.z).normalize_or_zero();
                        let side = Vec2::new(-dir.y, dir.x);
                        let from = point - side * 0.45;
                        let to = point + side * 0.45;
                        let wetness = self.study.sim.wetness_at(point.x, point.y);
                        let budget = f64::from(self.sand_bucket_m3);
                        let receipt =
                            self.study
                                .bed
                                .wall_line(from, to, 0.14, 0.04, wetness, budget);
                        if receipt.applied {
                            self.sand_bucket_m3 = (self.sand_bucket_m3
                                - receipt.volume_m3 as f32)
                                .max(0.0);
                        }
                        self.tool_title(&format!(
                            "Wall {:.1} L (wetness {:.2})",
                            receipt.volume_m3 * 1000.0,
                            wetness
                        ));
                    }
                    PhysicalKey::Code(KeyCode::KeyN) if self.restore.is_none() => {
                        let point = self.aim_on_bed();
                        let receipt = self.study.bed.rill(point, None, 0.8, 0.14, 0.022);
                        self.tool_title(&format!(
                            "Rill {:.1} L cut downhill",
                            receipt.volume_m3 * 1000.0
                        ));
                    }
                    PhysicalKey::Code(KeyCode::KeyE)
                        if self.view == 2 && self.restore.is_none() =>
                    {
                        let message = match self.study.save(CAMP_ANCHORS[self.camp_index]) {
                            Ok(status) => status,
                            Err(reason) => format!("Checkpoint unavailable · {reason}"),
                        };
                        if let Some(w) = &self.window {
                            w.set_title(&format!("{message} — {SHORE_TITLE}"));
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyL) => {
                        let message = match self.restore_checkpoint() {
                            Ok(true) => "Replaying saved hearth checkpoint".to_owned(),
                            Ok(false) => "No hearth checkpoint saved".to_owned(),
                            Err(reason) => format!("Checkpoint error · {reason}"),
                        };
                        if let Some(w) = &self.window {
                            w.set_title(&format!("{message} — {SHORE_TITLE}"));
                        }
                    }
                    PhysicalKey::Code(KeyCode::KeyR) => match Study::new(true) {
                        Ok(study) => {
                            self.restore = None;
                            self.accumulator = 0.0;
                            self.walk = Vec2::ZERO;
                            self.sand_bucket_m3 = 0.0015;
                            self.study = study;
                            if let Some(r) = &mut self.renderer {
                                self.study.upload(r);
                            }
                        }
                        Err(e) => {
                            self.result = Err(e);
                            active.exit();
                        }
                    },
                    PhysicalKey::Code(KeyCode::Escape) => active.exit(),
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let display_dt = (now - self.last).as_secs_f32().min(0.1);
                if self.restore.is_some() {
                    self.restore_slice(now);
                } else if !self.paused {
                    self.accumulator += display_dt;
                    while self.accumulator >= DT {
                        self.study.step();
                        if self.view == 0 {
                            self.move_on_beach(DT);
                        }
                        self.accumulator -= DT;
                    }
                }
                self.last = now;
                let time = self.study.sim.tick as f32 * DT;
                let camera = self.view_camera();
                if let Some(r) = &mut self.renderer {
                    let flight = self.study.dragon.live_instances();
                    let weather = if self.view == 2 {
                        WeatherPreset::GoldenHour
                    } else {
                        WeatherPreset::CoastalSun
                    };
                    self.study.sync(r, &camera);
                    if let Err(e) = r.render_frame(&camera, weather, time, &flight, None) {
                        self.result = Err(e);
                        active.exit();
                    }
                }
                if let Some(left) = &mut self.smoke_left {
                    *left -= 1;
                    if *left == 0 {
                        active.exit();
                        return;
                    }
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}
