// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot #3: Deterministic 100-Year Genesis Epoch Time-Lapse (`foreplay-terrain::genesis_ecology`).
//!
//! Couples fluvial hydrology ([`crate::hydrology`]), hydraulic/thermal erosion ([`crate::erosion`]),
//! and stand-level botanical competition ([`foreplay_core::arbor`]):
//! - **Root-Armored Riverbanks:** Live riparian trees project root tensile strength onto
//!   riverbanks (`root_armor_mask`), armoring undercut banks against hydraulic & thermal erosion.
//! - **Storm-Felled Log Dams & Wetland Ponds:** Severe storms topple exposed riverbank trees
//!   across the channel into [`FelledLogDam`]s, raising upstream `water_surface_y` to create
//!   wetland ponds (`wetland_pond_mask`) and spawning riparian moss ([`GrayScottMossEvaluator`])
//!   and reeds ([`BiomeFloraTable`]).
//! - **Crown Shyness & Epoch Snapshots:** Evolves `StandCrownEnvelope` + `SeedToStandRecord`
//!   across a 100-year time-lapse with decade snapshots.

use bevy_math::{Vec2, Vec3};
use foreplay_core::arbor::{
    BiomeFloraTable, GrayScottMossEvaluator, PlanetEnvelope, RoadsideZone, SeedToStandRecord,
    StandCompetitionConfig, StandCrownEnvelope, StandTreeInput, solve_stand_crown_shyness,
};
use foreplay_core::pcg_biome_assemblies::{
    BiomeBlendResult, BiomeBlendWeight, BiomePreset, WaterZoneKind,
};
use foreplay_core::pcg_botanical_tree::TreeSpeciesPreset;
use serde::{Deserialize, Serialize};

use crate::Result;
use crate::erosion::{
    HydraulicErosionConfig, ThermalErosionConfig, erode_hydraulic, erode_thermal,
};
use crate::field::{HeightField, MaskField};
use crate::hydrology::{SRiverConfig, SRiverOutput, carve_s_river};
use crate::noise::{fold_seed_u64, hash2_u32, hash2_unit};

/// Configuration for the deterministic 100-year Genesis Epoch simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenesisEpochConfig {
    /// Total simulated years (default `100`).
    pub total_years: u32,
    /// Decade / step interval in years (default `10`).
    pub step_years: u32,
    /// Deterministic world ecology seed.
    pub seed: u64,
    /// Planetary climate & wind envelope driving tree growth and storm direction.
    pub planet_envelope: PlanetEnvelope,
    /// Hydraulic erosion settings applied per epoch step.
    pub hydraulic_erosion: HydraulicErosionConfig,
    /// Thermal talus relaxation settings applied per epoch step.
    pub thermal_erosion: ThermalErosionConfig,
    /// Stand competition / crown-shyness solver config.
    pub stand_competition: StandCompetitionConfig,
    /// Fraction `[0.0, 0.95]` of bank erosion suppressed under full root armoring (`0.85` default).
    pub root_armor_strength: f32,
    /// Peak storm gust speed (`m/s`) governing windthrow along undercut riverbanks.
    pub storm_gust_wind_mps: f32,
    /// Maximum tree population tracked across the watershed.
    pub max_trees: usize,
}

impl Default for GenesisEpochConfig {
    fn default() -> Self {
        Self {
            total_years: 100,
            step_years: 10,
            seed: 2026_0303,
            planet_envelope: PlanetEnvelope::earth_temperate(),
            hydraulic_erosion: HydraulicErosionConfig {
                iterations: 8,
                rain_rate: 0.04,
                sediment_capacity: 2.5,
                erode_rate: 0.35,
                deposit_rate: 0.25,
                ..Default::default()
            },
            thermal_erosion: ThermalErosionConfig {
                iterations: 2,
                talus_angle_deg: 36.0,
                transfer_rate: 0.30,
            },
            stand_competition: StandCompetitionConfig::default(),
            root_armor_strength: 0.85,
            storm_gust_wind_mps: 24.0,
            max_trees: 96,
        }
    }
}

/// Live or storm-felled tree tracked across the Genesis Epoch time-lapse.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenesisTree {
    pub id: u32,
    pub position: Vec3,
    pub species: TreeSpeciesPreset,
    pub age_years: u32,
    pub height_m: f32,
    pub crown_radius_m: f32,
    pub root_radius_m: f32,
    pub root_strength: f32,
    pub is_riparian: bool,
    pub alive: bool,
    pub stand_envelope: StandCrownEnvelope,
    pub record: SeedToStandRecord,
}

/// Storm-felled trunk blocking a river reach and backing up an upstream wetland pond.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FelledLogDam {
    pub tree_id: u32,
    pub year_felled: u32,
    pub trunk_base_xz: Vec2,
    pub trunk_tip_xz: Vec2,
    pub log_radius_m: f32,
    pub station_index: usize,
    pub dam_crest_y: f32,
    pub upstream_rise_m: f32,
    pub pond_radius_m: f32,
}

/// Botanical classification for riparian moss, wetland reeds, and fallen-log colonizers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiparianFloraKind {
    RiparianMoss,
    WetlandReed,
    FallenLogLichen,
}

/// Ecological flora anchor spawned along ponded river reaches and felled log dams.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiparianFloraAnchor {
    pub position: Vec3,
    pub kind: RiparianFloraKind,
    pub coverage: f32,
    pub scale: f32,
    pub seed: u64,
}

/// Per-epoch diagnostic telemetry snapshot across the 100-year Genesis time-lapse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenesisEpochSnapshot {
    pub year: u32,
    pub live_tree_count: usize,
    pub mean_maturity: f32,
    pub felled_dam_count: usize,
    pub wetland_pond_area_m2: f32,
    pub mean_water_rise_m: f32,
    pub root_armored_bank_cells: usize,
    pub mean_bank_erosion_m: f32,
}

/// Complete output of [`simulate_genesis_epoch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenesisEpochOutput {
    pub height: HeightField,
    pub water_surface_y: HeightField,
    pub root_armor_mask: MaskField,
    pub wetland_pond_mask: MaskField,
    pub river_output: SRiverOutput,
    pub trees: Vec<GenesisTree>,
    pub felled_dams: Vec<FelledLogDam>,
    pub riparian_flora: Vec<RiparianFloraAnchor>,
    pub snapshots: Vec<GenesisEpochSnapshot>,
}

/// Runs the deterministic 100-year Genesis Epoch time-lapse coupling `hydrology`, `erosion`,
/// and `arbor::StandCrownEnvelope`.
pub fn simulate_genesis_epoch(
    initial_height: &HeightField,
    river_cfg: &SRiverConfig,
    config: &GenesisEpochConfig,
) -> Result<GenesisEpochOutput> {
    let river_output = carve_s_river(initial_height, river_cfg);
    let mut cur_height = river_output.height.clone();
    let w = cur_height.width;
    let h = cur_height.height;
    let len = (w as usize) * (h as usize);
    let cell_area = cur_height.cell_size * cur_height.cell_size;

    // Initialize baseline water surface elevation per cell from S-River stations/carve samples.
    let mut base_water_y = vec![0.0_f32; len];
    let mut water_surface_y = HeightField::new(w, h, cur_height.bounds_min, cur_height.cell_size)?;
    for (idx, base_y) in base_water_y.iter_mut().enumerate() {
        let wy = river_output
            .carve_samples
            .get(idx)
            .map_or(cur_height.data[idx], |s| s.water_surface_y);
        *base_y = wy;
        water_surface_y.data[idx] = wy;
    }

    // Seed initial forest stand favoring riparian riverbanks + upland terraces.
    let mut trees = seed_initial_stand(&cur_height, &river_output, config);
    let mut root_armor = vec![0.0_f32; len];
    let mut pond_mask = vec![0.0_f32; len];
    let mut station_rise = vec![0.0_f32; river_output.stations.len()];
    let mut felled_dams: Vec<FelledLogDam> = Vec::new();
    let mut snapshots: Vec<GenesisEpochSnapshot> = Vec::new();

    // Year 0 initial snapshot.
    snapshots.push(GenesisEpochSnapshot {
        year: 0,
        live_tree_count: trees.len(),
        mean_maturity: mean_maturity_of(&trees),
        felled_dam_count: 0,
        wetland_pond_area_m2: 0.0,
        mean_water_rise_m: 0.0,
        root_armored_bank_cells: 0,
        mean_bank_erosion_m: 0.0,
    });

    let step = config.step_years.max(1);
    let total = config.total_years.max(step);
    let armor_strength = config.root_armor_strength.clamp(0.0, 0.95);
    let seed32 = fold_seed_u64(config.seed);
    let mut cumulative_bank_scour_m = vec![0.0_f32; len];

    let mut year = step;
    while year <= total {
        // 1. Advance tree growth & solve stand-level crown shyness (`StandCrownEnvelope`).
        for tree in &mut trees {
            if !tree.alive {
                continue;
            }
            tree.age_years = tree.age_years.saturating_add(step);
            let mat = (tree.age_years as f32 / 75.0).clamp(0.10, 1.0);
            let starvation_penalty = 1.0 - 0.25 * tree.stand_envelope.light_starvation;
            let (base_h, base_r) = species_mature_dims(tree.species);
            tree.height_m = base_h * (0.28 + 0.72 * mat) * starvation_penalty;
            tree.crown_radius_m = base_r * (0.35 + 0.65 * mat) * starvation_penalty;
            tree.root_radius_m = (tree.crown_radius_m * 1.45).max(2.5);
            tree.root_strength = (mat * if tree.is_riparian { 1.0 } else { 0.80 }).clamp(0.1, 1.0);
        }

        let live_indices: Vec<usize> = trees
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.alive.then_some(i))
            .collect();
        let stand_inputs: Vec<StandTreeInput> = live_indices
            .iter()
            .map(|&i| StandTreeInput {
                position: trees[i].position,
                crown_radius_m: trees[i].crown_radius_m,
                height_m: trees[i].height_m,
                species: trees[i].species,
            })
            .collect();
        let envelopes = solve_stand_crown_shyness(&stand_inputs, &config.stand_competition);
        for (&tree_idx, env_st) in live_indices.iter().zip(envelopes.iter()) {
            let tree = &mut trees[tree_idx];
            tree.stand_envelope = *env_st;
            let mat = (tree.age_years as f32 / 75.0).clamp(0.0, 1.0);
            let health = (1.0 - 0.35 * env_st.light_starvation).clamp(0.2, 1.0);
            tree.record = SeedToStandRecord::encode(
                tree.id,
                tree.position,
                cur_height.bounds_min,
                mat,
                health,
                env_st.compact_hash(),
                (tree.species as u32) | if tree.is_riparian { 1 << 8 } else { 0 },
            );
        }

        // 2. Project root tensile strength (`root_armor`) from live trees onto terrain grid.
        stamp_root_armor(&cur_height, &trees, &mut root_armor);

        // 3. Couple hydraulic + thermal erosion modulated by root-armored riverbanks.
        let hydro_res = erode_hydraulic(
            &cur_height,
            &config.hydraulic_erosion,
            config.seed ^ u64::from(year),
        )?;
        let thermal_res = erode_thermal(&hydro_res.eroded_height, &config.thermal_erosion)?;
        for z in 0..h {
            for x in 0..w {
                let idx = z as usize * w as usize + x as usize;
                let prev = cur_height.data[idx];
                let post = thermal_res.height.data[idx];
                let delta = post - prev;
                let armor_factor = 1.0 - armor_strength * root_armor[idx];
                let mut armored_delta = if delta < 0.0 {
                    // Root-armored riverbanks resist hydraulic & thermal scour!
                    delta * armor_factor
                } else {
                    delta
                };
                // Fluvial riverbank undercut shear proportional to bank wetness & local slope.
                let wet = river_output.wet_bank_mask.get_f32(x, z);
                if wet > 0.15 {
                    let slope_rad = cur_height.slope_degrees_at_cell(x, z).to_radians();
                    let flow_mag = river_output.flow_velocity[idx].length().max(0.5);
                    let bank_undercut =
                        (0.035 * wet * slope_rad.sin() * (flow_mag * 0.5).clamp(0.4, 2.0))
                            * armor_factor;
                    armored_delta -= bank_undercut;
                }
                if armored_delta < 0.0 {
                    cumulative_bank_scour_m[idx] += -armored_delta;
                }
                cur_height.data[idx] = prev + armored_delta;
            }
        }

        // 4. Deterministic storm-felling of exposed mature riparian trees -> natural log dams.
        let storm_hash = hash2_unit(year as i32, 0x570A, seed32);
        let storm_speed = config.storm_gust_wind_mps * (0.65 + 0.55 * storm_hash);
        if storm_speed >= 18.0 && !river_output.stations.is_empty() {
            let wind_dir = Vec2::new(
                config.planet_envelope.prevailing_wind.x,
                config.planet_envelope.prevailing_wind.z,
            )
            .normalize_or(Vec2::X);

            let mut felled_this_decade = 0_usize;
            for tree in &mut trees {
                if felled_this_decade >= 2 {
                    break;
                }
                if !tree.alive || !tree.is_riparian || tree.age_years < 30 || tree.height_m < 5.0 {
                    continue;
                }
                let roll = hash2_unit(tree.id as i32, year as i32, seed32 ^ 0xFA11);
                let exposure = (1.0 - 0.5 * tree.stand_envelope.light_starvation)
                    * (tree.height_m / 12.0).clamp(0.4, 1.3);
                if roll < 0.14 * exposure {
                    // Find nearest S-River station and topple trunk across the channel.
                    let tree_xz = Vec2::new(tree.position.x, tree.position.z);
                    if let Some((st_idx, st)) =
                        river_output
                            .stations
                            .iter()
                            .enumerate()
                            .min_by(|(_, a), (_, b)| {
                                a.pos
                                    .distance_squared(tree_xz)
                                    .total_cmp(&b.pos.distance_squared(tree_xz))
                            })
                    {
                        let dist_to_channel = st.pos.distance(tree_xz);
                        if dist_to_channel <= tree.height_m * 1.15 + st.hydraulic.width_m {
                            tree.alive = false;
                            let to_channel = (st.pos - tree_xz).normalize_or(wind_dir);
                            let fall_dir =
                                (to_channel * 0.75 + wind_dir * 0.25).normalize_or(to_channel);
                            let tip_xz = tree_xz + fall_dir * tree.height_m;
                            let log_radius = (tree.height_m * 0.038).clamp(0.18, 0.55);
                            let rise = (log_radius * 2.4).clamp(0.40, 1.45);
                            let pond_radius = (st.hydraulic.width_m * 1.65 + 6.0).max(8.0);
                            let dam_crest_y = st.water_surface_y + rise;

                            felled_dams.push(FelledLogDam {
                                tree_id: tree.id,
                                year_felled: year,
                                trunk_base_xz: tree_xz,
                                trunk_tip_xz: tip_xz,
                                log_radius_m: log_radius,
                                station_index: st_idx,
                                dam_crest_y,
                                upstream_rise_m: rise,
                                pond_radius_m: pond_radius,
                            });
                            felled_this_decade += 1;
                        }
                    }
                }
            }
        }

        // 5. Recompute upstream backwater water_surface_y & wetland pond mask from all log dams.
        station_rise.fill(0.0);
        for dam in &felled_dams {
            let dam_s = river_output.stations[dam.station_index].arc_length_s;
            let backwater_len = (dam.pond_radius_m * 3.5).max(24.0);
            for (s_i, st) in river_output.stations.iter().enumerate() {
                if s_i <= dam.station_index {
                    let ds = (dam_s - st.arc_length_s).max(0.0);
                    if ds <= backwater_len {
                        let falloff = libm::expf(-ds / (backwater_len * 0.45));
                        let r = dam.upstream_rise_m * falloff;
                        station_rise[s_i] = station_rise[s_i].max(r);
                    }
                }
            }
        }

        pond_mask.fill(0.0);
        let mut pond_area_m2 = 0.0_f32;
        let mut water_rise_sum = 0.0_f32;
        let mut water_rise_count = 0_usize;

        for z in 0..h {
            for x in 0..w {
                let idx = z as usize * w as usize + x as usize;
                let p = cur_height.cell_world_pos(x, z);
                let mut local_rise = 0.0_f32;
                for dam in &felled_dams {
                    let st = &river_output.stations[dam.station_index];
                    let d = p.distance(st.pos);
                    if d < dam.pond_radius_m {
                        let t = 1.0 - (d / dam.pond_radius_m);
                        let smooth = t * t * (3.0 - 2.0 * t);
                        local_rise = local_rise.max(dam.upstream_rise_m * smooth);
                    }
                }
                for (s_i, st) in river_output.stations.iter().enumerate() {
                    let st_rise = station_rise[s_i];
                    if st_rise <= 1e-4 {
                        continue;
                    }
                    let reach_r = (st.hydraulic.width_m * 1.4).max(4.0);
                    let d = p.distance(st.pos);
                    if d < reach_r {
                        let t = 1.0 - (d / reach_r);
                        local_rise = local_rise.max(st_rise * t * t * (3.0 - 2.0 * t));
                    }
                }
                if local_rise > 0.0 {
                    water_surface_y.data[idx] = base_water_y[idx] + local_rise;
                    let depth = (water_surface_y.data[idx] - cur_height.data[idx]).max(0.0);
                    let pond_val = (depth / 0.65 + local_rise * 0.45).clamp(0.0, 1.0);
                    pond_mask[idx] = pond_val;
                    if pond_val > 0.12 {
                        pond_area_m2 += cell_area;
                    }
                    water_rise_sum += local_rise;
                    water_rise_count += 1;
                } else {
                    water_surface_y.data[idx] = base_water_y[idx];
                }
            }
        }

        // Collect epoch bank telemetry.
        let mut armored_bank_cells = 0_usize;
        let mut bank_erosion_sum = 0.0_f32;
        let mut bank_cells = 0_usize;
        for z in 0..h {
            for x in 0..w {
                let idx = z as usize * w as usize + x as usize;
                if river_output.wet_bank_mask.get_f32(x, z) > 0.15 {
                    bank_cells += 1;
                    if root_armor[idx] > 0.2 {
                        armored_bank_cells += 1;
                    }
                    bank_erosion_sum += cumulative_bank_scour_m[idx];
                }
            }
        }

        snapshots.push(GenesisEpochSnapshot {
            year,
            live_tree_count: trees.iter().filter(|t| t.alive).count(),
            mean_maturity: mean_maturity_of(&trees),
            felled_dam_count: felled_dams.len(),
            wetland_pond_area_m2: pond_area_m2,
            mean_water_rise_m: if water_rise_count > 0 {
                water_rise_sum / water_rise_count as f32
            } else {
                0.0
            },
            root_armored_bank_cells: armored_bank_cells,
            mean_bank_erosion_m: if bank_cells > 0 {
                bank_erosion_sum / bank_cells as f32
            } else {
                0.0
            },
        });

        year = year.saturating_add(step);
    }

    // 6. Spawn riparian moss (Gray-Scott) & wetland reeds along ponded zones and felled logs.
    let moss_eval = GrayScottMossEvaluator::default();
    let moss_field = moss_eval.evaluate_microclimate(16, 16, 0.88, 0.72, 0.48, 20, config.seed);
    let mut riparian_flora = Vec::new();

    for (d_idx, dam) in felled_dams.iter().enumerate() {
        let log_mid = (dam.trunk_base_xz + dam.trunk_tip_xz) * 0.5;
        let log_y = cur_height.sample_bilinear(log_mid) + dam.log_radius_m;
        let moss_cov = moss_field[(d_idx * 7) % moss_field.len()].max(0.35);
        riparian_flora.push(RiparianFloraAnchor {
            position: Vec3::new(log_mid.x, log_y, log_mid.y),
            kind: RiparianFloraKind::FallenLogLichen,
            coverage: moss_cov,
            scale: 0.8 + 0.4 * moss_cov,
            seed: config.seed ^ (u64::from(dam.tree_id) * 0x9E37_79B9),
        });
    }

    let stride = ((4.0 / cur_height.cell_size).round() as u32).max(1);
    let pond_biome = BiomeBlendResult {
        weights: vec![BiomeBlendWeight {
            biome_id: BiomePreset::AlpineForest.id().into(),
            weight: 1.0,
            priority: 25,
        }],
        dominant_biome_id: BiomePreset::AlpineForest.id().into(),
    };
    for z in (0..h).step_by(stride as usize) {
        for x in (0..w).step_by(stride as usize) {
            let idx = z as usize * w as usize + x as usize;
            let pond_w = pond_mask[idx];
            let wet_w = river_output.wet_bank_mask.get_f32(x, z);
            if pond_w > 0.15 || (wet_w > 0.45 && !felled_dams.is_empty()) {
                let p = cur_height.cell_world_pos(x, z);
                let y = cur_height.data[idx];
                let h_val = hash2_u32(x as i32, z as i32, seed32 ^ 0x12EE);
                let moss_cov = moss_field[((x + z) as usize) % moss_field.len()];
                let water_zone = if pond_w > 0.25 {
                    WaterZoneKind::RiparianReeds
                } else {
                    WaterZoneKind::WetShoreBoulders
                };
                let flora_sel = BiomeFloraTable::resolve(
                    &pond_biome,
                    water_zone,
                    RoadsideZone::Wilderness,
                    &config.planet_envelope,
                    u64::from(h_val),
                );
                let kind = if (h_val & 1) == 0 && pond_w > 0.2 {
                    RiparianFloraKind::WetlandReed
                } else {
                    RiparianFloraKind::RiparianMoss
                };
                riparian_flora.push(RiparianFloraAnchor {
                    position: Vec3::new(p.x, y, p.y),
                    kind,
                    coverage: moss_cov.max(pond_w).clamp(0.2, 1.0),
                    scale: 0.65 + 0.55 * flora_sel.maturity,
                    seed: u64::from(h_val),
                });
            }
        }
    }

    Ok(GenesisEpochOutput {
        height: cur_height,
        water_surface_y,
        root_armor_mask: MaskField::from_f32("root_armor_mask", w, h, root_armor)?,
        wetland_pond_mask: MaskField::from_f32("wetland_pond_mask", w, h, pond_mask)?,
        river_output,
        trees,
        felled_dams,
        riparian_flora,
        snapshots,
    })
}

fn seed_initial_stand(
    height: &HeightField,
    river: &SRiverOutput,
    config: &GenesisEpochConfig,
) -> Vec<GenesisTree> {
    let mut trees = Vec::new();
    let seed32 = fold_seed_u64(config.seed);
    let stride = ((8.0 / height.cell_size).round() as u32).max(2);
    let mut next_id = 1_u32;

    // Pass 1: Prioritize riparian riverbank trees so riverbanks have root armor & storm log-dam candidates.
    // Pass 2: Populate upland valley terraces up to `config.max_trees`.
    let riparian_cap = (config.max_trees / 2).max(1);
    for pass in 0..2 {
        let cap = if pass == 0 {
            riparian_cap
        } else {
            config.max_trees
        };
        for z in (2..height.height.saturating_sub(2)).step_by(stride as usize) {
            for x in (2..height.width.saturating_sub(2)).step_by(stride as usize) {
                if trees.len() >= cap {
                    break;
                }
                if river.river_mask.get_f32(x, z) > 0.05 {
                    continue;
                }
                if height.slope_degrees_at_cell(x, z) > 38.0 {
                    continue;
                }
                let wet = river.wet_bank_mask.get_f32(x, z);
                let is_riparian = wet > 0.15;
                if (pass == 0 && !is_riparian) || (pass == 1 && is_riparian) {
                    continue;
                }
                let roll = hash2_unit(x as i32, z as i32, seed32 ^ 0x712E);
                let prob = if is_riparian { 0.88 } else { 0.40 };
                if roll >= prob {
                    continue;
                }

                let wp = height.cell_world_pos(x, z);
                let y = height.get_clamped(x as i32, z as i32);
                let species = if is_riparian {
                    TreeSpeciesPreset::WeepingWillow
                } else if roll < 0.18 {
                    TreeSpeciesPreset::UrbanStreetOak
                } else {
                    TreeSpeciesPreset::AlpinePine
                };
                let age_years = 15 + (hash2_u32(x as i32, z as i32, seed32) % 25);
                let mat = (age_years as f32 / 75.0).clamp(0.1, 1.0);
                let (base_h, base_r) = species_mature_dims(species);
                let height_m = base_h * (0.28 + 0.72 * mat);
                let crown_radius_m = base_r * (0.35 + 0.65 * mat);
                let root_radius_m = (crown_radius_m * 1.45).max(2.5);
                let env_st = StandCrownEnvelope::open(crown_radius_m);

                trees.push(GenesisTree {
                    id: next_id,
                    position: Vec3::new(wp.x, y, wp.y),
                    species,
                    age_years,
                    height_m,
                    crown_radius_m,
                    root_radius_m,
                    root_strength: mat * if is_riparian { 1.0 } else { 0.8 },
                    is_riparian,
                    alive: true,
                    stand_envelope: env_st,
                    record: SeedToStandRecord::encode(
                        next_id,
                        Vec3::new(wp.x, y, wp.y),
                        height.bounds_min,
                        mat,
                        1.0,
                        env_st.compact_hash(),
                        species as u32,
                    ),
                });
                next_id += 1;
            }
            if trees.len() >= cap {
                break;
            }
        }
    }
    trees
}

fn stamp_root_armor(height: &HeightField, trees: &[GenesisTree], root_armor: &mut [f32]) {
    root_armor.fill(0.0);
    let w = height.width as i32;
    let h = height.height as i32;
    let inv_cell = 1.0 / height.cell_size;

    for tree in trees {
        if !tree.alive {
            continue;
        }
        let r = tree.root_radius_m.max(1.0);
        let r2 = r * r;
        let gx0 = (((tree.position.x - r - height.bounds_min.x) * inv_cell).floor() as i32)
            .clamp(0, w - 1);
        let gx1 = (((tree.position.x + r - height.bounds_min.x) * inv_cell).ceil() as i32)
            .clamp(0, w - 1);
        let gz0 = (((tree.position.z - r - height.bounds_min.y) * inv_cell).floor() as i32)
            .clamp(0, h - 1);
        let gz1 = (((tree.position.z + r - height.bounds_min.y) * inv_cell).ceil() as i32)
            .clamp(0, h - 1);

        for gz in gz0..=gz1 {
            let wz = height.bounds_min.y + gz as f32 * height.cell_size;
            for gx in gx0..=gx1 {
                let wx = height.bounds_min.x + gx as f32 * height.cell_size;
                let dx = wx - tree.position.x;
                let dz = wz - tree.position.z;
                let d2 = dx * dx + dz * dz;
                if d2 < r2 {
                    let t = 1.0 - libm::sqrtf(d2) / r;
                    let strength = tree.root_strength * t * t;
                    let idx = gz as usize * height.width as usize + gx as usize;
                    root_armor[idx] = (root_armor[idx] + strength).clamp(0.0, 1.0);
                }
            }
        }
    }
}

fn species_mature_dims(species: TreeSpeciesPreset) -> (f32, f32) {
    match species {
        TreeSpeciesPreset::UrbanStreetOak => (8.6, 4.9),
        TreeSpeciesPreset::CoastalPalm => (9.8, 3.6),
        TreeSpeciesPreset::AlpinePine => (13.5, 3.5),
        TreeSpeciesPreset::WeepingWillow => (7.4, 5.4),
        TreeSpeciesPreset::JapaneseMaple => (4.6, 3.4),
    }
}

fn mean_maturity_of(trees: &[GenesisTree]) -> f32 {
    let mut sum = 0.0_f32;
    let mut count = 0_usize;
    for t in trees {
        if t.alive {
            sum += (t.age_years as f32 / 75.0).clamp(0.0, 1.0);
            count += 1;
        }
    }
    if count > 0 { sum / count as f32 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_watershed_heightfield() -> HeightField {
        let res = 64_u32;
        let cell = HeightField::cell_size_for_world_extent(res, 256.0).unwrap();
        let mut hf = HeightField::new(res, res, Vec2::ZERO, cell).unwrap();
        for z in 0..res {
            for x in 0..res {
                let p = hf.cell_world_pos(x, z);
                // Gently sloping watershed with valley walls toward north/south.
                let valley = 28.0 - 0.04 * p.x + 0.0025 * (p.y - 128.0) * (p.y - 128.0);
                hf.set(x, z, valley);
            }
        }
        hf
    }

    fn test_river_config() -> SRiverConfig {
        SRiverConfig {
            guide_spline: vec![
                Vec2::new(16.0, 128.0),
                Vec2::new(96.0, 138.0),
                Vec2::new(176.0, 118.0),
                Vec2::new(240.0, 128.0),
            ],
            base_discharge: 22.0,
            meander_steps: 12,
            migration_rate: 1.0,
            curvature_decay_alpha: 0.025,
            cutoff_distance_mult: 1.5,
            channel_depth_scale: 1.4,
            bank_slope: 0.45,
        }
    }

    #[test]
    fn genesis_epoch_100_year_timelapse_is_deterministic_and_couples_dams_and_ponds() {
        let hf = test_watershed_heightfield();
        let river_cfg = test_river_config();
        let cfg = GenesisEpochConfig::default();

        let a = simulate_genesis_epoch(&hf, &river_cfg, &cfg).unwrap();
        let b = simulate_genesis_epoch(&hf, &river_cfg, &cfg).unwrap();

        assert_eq!(a.height.data, b.height.data);
        assert_eq!(a.water_surface_y.data, b.water_surface_y.data);
        assert_eq!(a.felled_dams, b.felled_dams);
        assert_eq!(a.snapshots, b.snapshots);
        assert_eq!(a.snapshots.len(), 11); // Year 0, 10, ..., 100
        assert_eq!(a.snapshots.last().unwrap().year, 100);

        assert!(!a.trees.is_empty());
        assert!(
            !a.felled_dams.is_empty(),
            "expected storm-felled riparian trunks to create natural log dams over 100 years"
        );
        assert!(
            a.snapshots.last().unwrap().wetland_pond_area_m2 > 0.0,
            "expected upstream wetland pond area > 0 behind felled log dams"
        );
        assert!(
            a.snapshots.last().unwrap().mean_water_rise_m > 0.0,
            "expected log dams to raise upstream water_surface_y"
        );
        assert!(
            !a.riparian_flora.is_empty(),
            "expected riparian moss and reeds along ponded margins"
        );
        assert!(
            a.riparian_flora
                .iter()
                .any(|f| f.kind == RiparianFloraKind::FallenLogLichen)
        );
    }

    #[test]
    fn root_armored_riverbanks_resist_erosion_vs_unarmored_banks() {
        let hf = test_watershed_heightfield();
        let river_cfg = test_river_config();

        let armored = simulate_genesis_epoch(
            &hf,
            &river_cfg,
            &GenesisEpochConfig {
                total_years: 40,
                step_years: 10,
                root_armor_strength: 0.90,
                storm_gust_wind_mps: 0.0, // Keep trees standing to isolate root armor
                ..Default::default()
            },
        )
        .unwrap();

        let unarmored = simulate_genesis_epoch(
            &hf,
            &river_cfg,
            &GenesisEpochConfig {
                total_years: 40,
                step_years: 10,
                root_armor_strength: 0.0,
                storm_gust_wind_mps: 0.0,
                ..Default::default()
            },
        )
        .unwrap();

        let e_armored = armored.snapshots.last().unwrap().mean_bank_erosion_m;
        let e_unarmored = unarmored.snapshots.last().unwrap().mean_bank_erosion_m;
        assert!(
            e_armored < e_unarmored,
            "expected root-armored banks to erode less ({e_armored} < {e_unarmored})"
        );
    }
}
