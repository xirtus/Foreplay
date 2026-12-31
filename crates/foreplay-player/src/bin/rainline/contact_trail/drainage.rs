// SPDX-License-Identifier: MPL-2.0
//! Contact-trail runoff on Rainline's Causeway terrace and local Neptune pools.

use bevy_math::Vec2;
use crate::road_neptune::deliver_neptune_cell_volume;
use foreplay_terrain::contact_trail::{
    ContactTrail, TrailMaterial, TrailRain, TrailRunoff, TrailWaterReceipt,
};
use serde::{Deserialize, Serialize};

use super::drive::{SUPPORT_ID, base_height};
use crate::rainline::{
    Mesh,
    mud_trail::{self, MudWaterSurface, puddles::Puddle},
    seasonal_water::{self, SeasonalWaterReceipt, WinterIceContact},
};

const CATCHMENT_RADIUS_M: f32 = 2.8;
const PEAK_RECEIVER_DEPTH_M: f32 = 0.22;
// DriveSession applies one weather update per second. Neptune subdivides each
// quarter-second solve again to honor its CFL limit.
const NEPTUNE_STEPS: usize = 4;
const NEPTUNE_STEP_S: f32 = 1.0 / NEPTUNE_STEPS as f32;
const MAX_QUEUED_M3: f64 = 100.0;
const SNOW_WATER_EQUIVALENT_M: f64 = 0.015;
const MIN_DONOR_DEPTH_M: f32 = 0.0005;

pub(crate) type FootWaterSupport = (u64, TrailMaterial);

#[derive(Clone, Debug, Serialize)]
pub(crate) struct FootWaterReceipt {
    pub support_id: u64,
    pub material: TrailMaterial,
    pub trail: TrailWaterReceipt,
    pub snowmelt_m3: f64,
    pub from_neptune_m3: f64,
    pub final_storage_m3: f64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Queue {
    volume_m3: f64,
    inlet_head_y_m: f32,
}

impl Queue {
    fn add(&mut self, discharge: TrailRunoff) -> f64 {
        let accepted = discharge.volume_m3.min(MAX_QUEUED_M3 - self.volume_m3);
        self.inlet_head_y_m = if self.volume_m3 > 0.0 {
            self.inlet_head_y_m.min(discharge.head_y_m)
        } else {
            discharge.head_y_m
        };
        self.volume_m3 += accepted;
        discharge.volume_m3 - accepted
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct PoolCheckpoint {
    queue: Queue,
    depth: Vec<f32>,
    flux_x: Vec<f32>,
    flux_z: Vec<f32>,
    foam: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ice_water_equivalent_m: Vec<f32>,
}

/// The painted and geometric ruts are saved separately with their terrain
/// owner. These volumes are in the four receiver pools or their inlet queues.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DrainageCheckpoint {
    pools: Vec<PoolCheckpoint>,
    diffuse_runoff_m3: f64,
    displaced_since_step_m3: f64,
    accepted_to_date_m3: f64,
    #[serde(default, skip_serializing_if = "is_full_snowpack")]
    snow_melted_m: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    ice_front_m: f32,
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

fn is_full_snowpack(melted_m: &f64) -> bool {
    *melted_m == 0.0
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DrainageReceipt {
    pub trail: TrailWaterReceipt,
    pub pool_accepted_m3: f64,
    pub accepted_to_date_m3: f64,
    pub queued_m3: f64,
    pub diffuse_runoff_m3: f64,
    pub displaced_water_m3: f64,
    pub pool_volume_before_m3: f64,
    pub pool_volume_after_handoff_m3: f64,
    pub pool_volume_after_solver_m3: f64,
    pub pool_solver_flux_delta_m2_s: f32,
    pub sent_to_pools: usize,
    pub source_balance_error_m3: f64,
    pub receiver_balance_error_m3: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub foot_surfaces: Vec<FootWaterReceipt>,
    pub foot_exchange_roundoff_m3: f64,
    pub foot_exchange_balance_error_m3: f64,
}

struct Receiver {
    pool: Puddle,
    base_bed: Vec<f32>,
    cell: [u32; 2],
    position: Vec2,
    queue: Queue,
    ice_water_equivalent_m: Vec<f32>,
}

impl Receiver {
    fn new(mut pool: Puddle) -> Self {
        let grid = &mut pool.grid;
        let center = grid.cell_world_center(grid.width / 2, grid.height / 2);
        let [x, z] = (0..grid.height)
            .flat_map(|z| (0..grid.width).map(move |x| [x, z]))
            .filter(|&[x, z]| {
                grid.cell_world_center(x, z).distance_squared(center) < 0.48_f32.powi(2)
            })
            .min_by(|&[ax, az], &[bx, bz]| {
                grid.bed_height[az * grid.width + ax]
                    .total_cmp(&grid.bed_height[bz * grid.width + bx])
            })
            .expect("Rainline puddle contains its center cell");
        let position = grid.cell_world_center(x, z);
        let cells = grid.width * grid.height;
        let base_bed = (0..grid.height)
            .flat_map(|z| (0..grid.width).map(move |x| [x, z]))
            .map(|[x, z]| base_height(grid.cell_world_center(x, z)))
            .collect();
        Self {
            pool,
            base_bed,
            cell: [x as u32, z as u32],
            position,
            queue: Queue::default(),
            ice_water_equivalent_m: vec![0.0; cells],
        }
    }

    fn restore(&mut self, saved: PoolCheckpoint) -> Result<(), String> {
        let grid = &mut self.pool.grid;
        let valid = |values: &[f32], range: std::ops::RangeInclusive<f32>| {
            values.len() == grid.water_depth.len() && values.iter().all(|v| range.contains(v))
        };
        if !valid(&saved.depth, 0.0..=2.0)
            || !valid(&saved.flux_x, -10.0..=10.0)
            || !valid(&saved.flux_z, -10.0..=10.0)
            || !valid(&saved.foam, 0.0..=1.0)
            || (!saved.ice_water_equivalent_m.is_empty()
                && !valid(&saved.ice_water_equivalent_m, 0.0..=0.34))
            || !(0.0..=MAX_QUEUED_M3).contains(&saved.queue.volume_m3)
            || !(-1_000.0..=1_000.0).contains(&saved.queue.inlet_head_y_m)
        {
            return Err("invalid Rainline trail Neptune pool checkpoint".into());
        }
        self.queue = saved.queue;
        grid.water_depth = saved.depth;
        grid.flux_x = saved.flux_x;
        grid.flux_z = saved.flux_z;
        grid.foam = saved.foam;
        if !saved.ice_water_equivalent_m.is_empty() {
            self.ice_water_equivalent_m = saved.ice_water_equivalent_m;
        }
        Ok(())
    }

    fn checkpoint(&self) -> PoolCheckpoint {
        let grid = &self.pool.grid;
        PoolCheckpoint {
            queue: self.queue,
            depth: grid.water_depth.clone(),
            flux_x: grid.flux_x.clone(),
            flux_z: grid.flux_z.clone(),
            foam: grid.foam.clone(),
            ice_water_equivalent_m: self
                .ice_water_equivalent_m
                .iter()
                .any(|&value| value > 0.0)
                .then(|| self.ice_water_equivalent_m.clone())
                .unwrap_or_default(),
        }
    }

    fn volume_m3(&self) -> f64 {
        let grid = &self.pool.grid;
        grid.water_depth
            .iter()
            .map(|&depth| f64::from(depth))
            .sum::<f64>()
            * f64::from(grid.cell_size).powi(2)
    }
}

pub(crate) struct TrailDrainage {
    receivers: Vec<Receiver>,
    diffuse_runoff_m3: f64,
    displaced_since_step_m3: f64,
    accepted_to_date_m3: f64,
    snow_melted_m: f64,
    ice_front_m: f32,
}

impl TrailDrainage {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            receivers: mud_trail::contact_trail_pools()?
                .into_iter()
                .map(Receiver::new)
                .collect(),
            diffuse_runoff_m3: 0.0,
            displaced_since_step_m3: 0.0,
            accepted_to_date_m3: 0.0,
            snow_melted_m: 0.0,
            ice_front_m: 0.0,
        })
    }

    pub fn checkpoint(&self) -> DrainageCheckpoint {
        DrainageCheckpoint {
            pools: self.receivers.iter().map(Receiver::checkpoint).collect(),
            diffuse_runoff_m3: self.diffuse_runoff_m3,
            displaced_since_step_m3: self.displaced_since_step_m3,
            accepted_to_date_m3: self.accepted_to_date_m3,
            snow_melted_m: self.snow_melted_m,
            ice_front_m: self.ice_front_m,
        }
    }

    pub fn restore(saved: DrainageCheckpoint) -> Result<Self, String> {
        let mut drainage = Self::new()?;
        if saved.pools.len() != drainage.receivers.len()
            || !(0.0..=SNOW_WATER_EQUIVALENT_M).contains(&saved.snow_melted_m)
            || !seasonal_water::valid_front(saved.ice_front_m)
            || [
                saved.diffuse_runoff_m3,
                saved.displaced_since_step_m3,
                saved.accepted_to_date_m3,
            ]
            .iter()
            .any(|value| !(0.0..=1.0e9).contains(value))
        {
            return Err("invalid Rainline trail drainage checkpoint".into());
        }
        for (receiver, saved) in drainage.receivers.iter_mut().zip(saved.pools) {
            receiver.restore(saved)?;
        }
        drainage.diffuse_runoff_m3 = saved.diffuse_runoff_m3;
        drainage.displaced_since_step_m3 = saved.displaced_since_step_m3;
        drainage.accepted_to_date_m3 = saved.accepted_to_date_m3;
        drainage.snow_melted_m = saved.snow_melted_m;
        drainage.ice_front_m = saved.ice_front_m;
        Ok(drainage)
    }

    pub fn rebuild_bed(&mut self, trail: &ContactTrail) {
        for receiver in &mut self.receivers {
            let grid = &mut receiver.pool.grid;
            for z in 0..grid.height {
                for x in 0..grid.width {
                    let i = z * grid.width + x;
                    let xz = grid.cell_world_center(x, z);
                    let change = trail.sample(SUPPORT_ID, xz.to_array()).height_delta_m();
                    grid.bed_height[i] = receiver.base_bed[i] + change;
                }
            }
        }
    }

    pub fn water_mesh(&self) -> Result<Mesh, String> {
        let bog_liquid = if self.ice_front_m > 0.0 {
            let mut pool = mud_trail::contact_trail_bog()?.clone();
            let mut ice = vec![0.0; pool.grid.water_depth.len()];
            seasonal_water::apply_front(&mut pool.grid, &mut ice, self.ice_front_m);
            Some(pool)
        } else {
            None
        };
        mud_trail::contact_trail_water(
            self.receivers.iter().map(|receiver| &receiver.pool),
            bog_liquid.as_ref(),
        )
    }

    pub fn water_at(&self, xz: Vec2) -> Option<MudWaterSurface> {
        if !xz.is_finite() {
            return None;
        }
        self.receivers
            .iter()
            .filter_map(|receiver| receiver.pool.water_surface(xz, false))
            .max_by(|a, b| a.height_m.total_cmp(&b.height_m))
    }

    pub fn bog_water_at(&self, xz: Vec2) -> Option<MudWaterSurface> {
        let mut bog = mud_trail::bog_water_surface(xz)?;
        let removed = seasonal_water::ice_inventory(self.ice_front_m, bog.depth_m, xz);
        bog.depth_m -= removed;
        bog.height_m -= removed;
        (bog.depth_m > 0.004).then_some(bog)
    }

    /// Water rejected by a nearby receiver remains owned by the snowpack.
    pub fn receive_seasonal_melt(&mut self, point: Vec2, amount_m3: f64) -> f64 {
        if !point.is_finite() || !amount_m3.is_finite() || amount_m3 <= 0.0 {
            return 0.0;
        }
        if !self
            .receivers
            .iter()
            .any(|receiver| point.distance_squared(receiver.position) <= CATCHMENT_RADIUS_M.powi(2))
        {
            return 0.0;
        }
        let head_y_m = base_height(point);
        let receiver = self
            .receivers
            .iter_mut()
            .filter(|receiver| {
                point.distance_squared(receiver.position) <= CATCHMENT_RADIUS_M.powi(2)
                    && head_y_m > base_height(receiver.position)
            })
            .min_by(|a, b| {
                point
                    .distance_squared(a.position)
                    .total_cmp(&point.distance_squared(b.position))
            });
        receiver.map_or(0.0, |receiver| {
            amount_m3
                - receiver.queue.add(TrailRunoff {
                    position_xz_m: point.to_array(),
                    head_y_m,
                    volume_m3: amount_m3,
                })
        })
    }

    pub fn step_seasonal_ice(&mut self, temp_c: f32, dt_s: f32) -> SeasonalWaterReceipt {
        let before = self.seasonal_water_inventory();
        if !temp_c.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
            return before;
        }
        self.ice_front_m = seasonal_water::thermal_front(self.ice_front_m, temp_c, dt_s);
        for receiver in &mut self.receivers {
            seasonal_water::apply_front(
                &mut receiver.pool.grid,
                &mut receiver.ice_water_equivalent_m,
                self.ice_front_m,
            );
        }
        let mut after = self.seasonal_water_inventory();
        after.phase_balance_error_m3 = after.liquid_m3 + after.ice_water_equivalent_m3
            - before.liquid_m3
            - before.ice_water_equivalent_m3;
        after
    }

    pub(crate) fn seasonal_water_inventory(&self) -> SeasonalWaterReceipt {
        let mut receipt = SeasonalWaterReceipt::default();
        for receiver in &self.receivers {
            receipt.liquid_m3 += receiver.volume_m3();
            let area = f64::from(receiver.pool.grid.cell_size).powi(2);
            for &value in &receiver.ice_water_equivalent_m {
                receipt.ice_water_equivalent_m3 += f64::from(value) * area;
                receipt.standing_ice_cells += usize::from(value > 0.005);
            }
        }
        if let Ok(pool) = mud_trail::contact_trail_bog() {
            let grid = &pool.grid;
            let area = f64::from(grid.cell_size).powi(2);
            for (i, &depth) in grid.water_depth.iter().enumerate() {
                let p = grid.cell_world_center(i % grid.width, i / grid.width);
                let ice = seasonal_water::ice_inventory(self.ice_front_m, depth, p);
                receipt.ice_water_equivalent_m3 += f64::from(ice) * area;
                receipt.liquid_m3 += (f64::from(depth) - f64::from(ice)) * area;
                receipt.standing_ice_cells += usize::from(ice > 0.005);
            }
        }
        receipt
    }

    pub fn ice_mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        if self.ice_front_m <= 0.0 {
            return mesh;
        }
        for receiver in &self.receivers {
            seasonal_water::standing_mesh(
                &receiver.pool.grid,
                |i, _| receiver.ice_water_equivalent_m[i],
                true,
                &mut mesh,
            );
        }
        if let Ok(pool) = mud_trail::contact_trail_bog() {
            seasonal_water::standing_mesh(
                &pool.grid,
                |i, p| seasonal_water::ice_inventory(self.ice_front_m, pool.grid.water_depth[i], p),
                false,
                &mut mesh,
            );
        }
        mesh
    }

    pub fn ice_support_at(
        &self,
        point: Vec2,
        load_n: f32,
        contact_area_m2: f32,
    ) -> Option<WinterIceContact> {
        if self.ice_front_m <= 0.0 {
            return None;
        }
        let bog = mud_trail::contact_trail_bog().ok().and_then(|pool| {
            seasonal_water::standing_support(
                &pool.grid,
                point,
                load_n,
                contact_area_m2,
                |i, p| seasonal_water::ice_inventory(self.ice_front_m, pool.grid.water_depth[i], p),
                false,
            )
        });
        self.receivers
            .iter()
            .filter_map(|receiver| {
                seasonal_water::standing_support(
                    &receiver.pool.grid,
                    point,
                    load_n,
                    contact_area_m2,
                    |i, _| receiver.ice_water_equivalent_m[i],
                    true,
                )
            })
            .chain(bog)
            .max_by(|a, b| a.height_m.total_cmp(&b.height_m))
    }

    /// Representative center of the largest authored standing basin.
    pub fn bog_ice_probe(&self) -> Option<Vec2> {
        let grid = &mud_trail::contact_trail_bog().ok()?.grid;
        let index = grid
            .water_depth
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?
            .0;
        let point = grid.cell_world_center(index % grid.width, index / grid.width);
        self.ice_support_at(point, 850.0, 0.035)
            .filter(|sample| sample.carries_load)?;
        Some(point)
    }

    pub(super) fn queued_m3(&self) -> f64 {
        self.receivers
            .iter()
            .map(|receiver| receiver.queue.volume_m3)
            .sum()
    }

    /// Retain water pushed out of the trail by a new stamp. Its swept footprint
    /// reports one total volume, routed from the stamp's representative XZ.
    pub fn record_displacement(&mut self, trail: &ContactTrail, xz: Vec2, volume_m3: f64) {
        self.record_surface_displacement(trail, SUPPORT_ID, xz, volume_m3, |p| base_height(p));
    }

    pub fn record_surface_displacement(
        &mut self,
        trail: &ContactTrail,
        support_id: u64,
        xz: Vec2,
        volume_m3: f64,
        bed: impl Fn(Vec2) -> f32,
    ) {
        if volume_m3 <= 0.0 {
            return;
        }
        self.displaced_since_step_m3 += volume_m3;
        let sample = trail.sample(support_id, xz.to_array());
        self.route(
            TrailRunoff {
                position_xz_m: xz.to_array(),
                head_y_m: bed(xz) + sample.height_delta_m() + sample.water_depth_m,
                volume_m3,
            },
            |p| bed(p) + trail.sample(support_id, p.to_array()).height_delta_m(),
        );
    }

    fn route(&mut self, discharge: TrailRunoff, surface: impl Fn(Vec2) -> f32) {
        let start = Vec2::from_array(discharge.position_xz_m);
        let route = self
            .receivers
            .iter()
            .enumerate()
            .filter_map(|(i, receiver)| {
                let distance = start.distance(receiver.position);
                if distance > CATCHMENT_RADIUS_M || discharge.head_y_m <= surface(receiver.position)
                {
                    return None;
                }
                // A candidate requires a traversable gradient along the sampled
                // apron. Sub-cell obstacles are already accounted for by the rut
                // spill; the apron is sampled at its local Neptune grid pitch.
                let segments = (distance / receiver.pool.grid.cell_size).ceil() as u32;
                let blocked = (1..segments).any(|k| {
                    surface(start.lerp(receiver.position, k as f32 / segments as f32))
                        > discharge.head_y_m + 0.008
                });
                (!blocked).then_some((i, distance))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        self.diffuse_runoff_m3 += match route {
            Some((index, _)) => self.receivers[index].queue.add(discharge),
            None => discharge.volume_m3,
        };
    }

    pub fn step(
        &mut self,
        trail: &mut ContactTrail,
        rain: TrailRain,
    ) -> Result<DrainageReceipt, String> {
        self.step_internal(trail, rain, None, |_, p| Some(base_height(p)))
    }

    pub fn step_with_feet(
        &mut self,
        trail: &mut ContactTrail,
        foot_trail: &mut ContactTrail,
        rain: TrailRain,
        foot_sites: &[FootWaterSupport],
        foot_bed: impl Fn(u64, Vec2) -> Option<f32>,
    ) -> Result<DrainageReceipt, String> {
        self.step_internal(trail, rain, Some((foot_trail, foot_sites)), foot_bed)
    }

    fn step_internal(
        &mut self,
        trail: &mut ContactTrail,
        rain: TrailRain,
        foot: Option<(&mut ContactTrail, &[FootWaterSupport])>,
        foot_bed: impl Fn(u64, Vec2) -> Option<f32>,
    ) -> Result<DrainageReceipt, String> {
        let queued_before_m3 = self.queued_m3();
        let diffuse_before_m3 = self.diffuse_runoff_m3;
        let mut runoff = Vec::new();
        let receipt = trail
            .step_water_on_bed(
                SUPPORT_ID,
                rain,
                |xz| base_height(Vec2::from_array(xz)),
                |discharge| runoff.push(discharge),
            )
            .map_err(|error| error.to_string())?;
        for discharge in runoff {
            self.route(discharge, |p| {
                base_height(p) + trail.sample(SUPPORT_ID, p.to_array()).height_delta_m()
            });
        }
        let mut foot = foot;
        let mut foot_surfaces = if let Some((foot_trail, foot_sites)) = foot.as_mut() {
            self.step_foot_rain(foot_trail, foot_sites, rain, &foot_bed)?
        } else {
            Vec::new()
        };
        let foot_runoff_m3 = foot_surfaces.iter().map(|s| s.trail.runoff_m3).sum::<f64>();
        self.rebuild_bed(trail);

        let pool_volume_before_m3 = self.receivers.iter().map(Receiver::volume_m3).sum::<f64>();
        let mut pool_accepted_m3 = 0.0;
        let mut sent_to_pools = 0;
        for receiver in &mut self.receivers {
            let amount = deliver_neptune_cell_volume(
                &mut receiver.pool.grid,
                receiver.cell,
                receiver.queue.inlet_head_y_m,
                PEAK_RECEIVER_DEPTH_M,
                receiver.queue.volume_m3,
            )?;
            receiver.queue.volume_m3 -= amount;
            pool_accepted_m3 += amount;
            sent_to_pools += usize::from(amount > 0.0);
        }
        self.accepted_to_date_m3 += pool_accepted_m3;
        let queued_m3 = self.queued_m3();
        let pool_volume_after_handoff_m3 =
            self.receivers.iter().map(Receiver::volume_m3).sum::<f64>();
        let mut foot_exchange_roundoff_m3 = 0.0;
        if let Some((foot_trail, _)) = foot {
            for surface in &mut foot_surfaces {
                let bed = |p| foot_bed(surface.support_id, p);
                let (stored, roundoff) = self.feed_foot_trail(foot_trail, surface.support_id, bed);
                surface.from_neptune_m3 = stored;
                surface.final_storage_m3 += stored;
                foot_exchange_roundoff_m3 += roundoff;
            }
        }
        let exchange_debit = pool_volume_after_handoff_m3
            - self.receivers.iter().map(Receiver::volume_m3).sum::<f64>();
        let exchange_credit = foot_surfaces.iter().map(|s| s.from_neptune_m3).sum::<f64>();

        let mut pool_solver_flux_delta_m2_s = 0.0_f32;
        for receiver in &mut self.receivers {
            let grid = &mut receiver.pool.grid;
            let old_flux_x = grid.flux_x.clone();
            let old_flux_z = grid.flux_z.clone();
            for _ in 0..NEPTUNE_STEPS {
                grid.step(NEPTUNE_STEP_S);
            }
            let delta = |previous: &[f32], next: &[f32]| {
                previous
                    .iter()
                    .zip(next)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0, f32::max)
            };
            pool_solver_flux_delta_m2_s = pool_solver_flux_delta_m2_s
                .max(delta(&old_flux_x, &grid.flux_x))
                .max(delta(&old_flux_z, &grid.flux_z));
        }

        Ok(DrainageReceipt {
            trail: receipt,
            pool_accepted_m3,
            accepted_to_date_m3: self.accepted_to_date_m3,
            queued_m3,
            diffuse_runoff_m3: self.diffuse_runoff_m3,
            displaced_water_m3: std::mem::take(&mut self.displaced_since_step_m3),
            pool_volume_before_m3,
            pool_volume_after_handoff_m3,
            pool_volume_after_solver_m3: self.receivers.iter().map(Receiver::volume_m3).sum(),
            pool_solver_flux_delta_m2_s,
            sent_to_pools,
            source_balance_error_m3: queued_before_m3 + receipt.runoff_m3 + foot_runoff_m3
                - queued_m3
                - (self.diffuse_runoff_m3 - diffuse_before_m3)
                - pool_accepted_m3,
            receiver_balance_error_m3: pool_volume_after_handoff_m3
                - pool_volume_before_m3
                - pool_accepted_m3,
            foot_surfaces,
            foot_exchange_roundoff_m3,
            foot_exchange_balance_error_m3: exchange_debit
                - exchange_credit
                - foot_exchange_roundoff_m3,
        })
    }

    fn step_foot_rain(
        &mut self,
        foot_trail: &mut ContactTrail,
        foot_sites: &[FootWaterSupport],
        rain: TrailRain,
        foot_bed: impl Fn(u64, Vec2) -> Option<f32>,
    ) -> Result<Vec<FootWaterReceipt>, String> {
        let mut surfaces = Vec::new();
        for &(support_id, material) in foot_sites {
            if foot_trail.cells(support_id).next().is_none() {
                continue;
            }
            let (inputs, melt_depth_m) = self.foot_rain(rain, material);
            let bed = |p| foot_bed(support_id, p).unwrap_or_else(|| base_height(p));
            let mut discharge = Vec::new();
            let receipt = foot_trail
                .step_water_on_bed(
                    support_id,
                    inputs,
                    |xz| bed(Vec2::from_array(xz)),
                    |flow| discharge.push(flow),
                )
                .map_err(|error| error.to_string())?;
            self.snow_melted_m += melt_depth_m;
            for flow in discharge {
                self.route(flow, |p| {
                    bed(p) + foot_trail.sample(support_id, p.to_array()).height_delta_m()
                });
            }
            let snowmelt_m3 = (receipt.active_cells as f64)
                * f64::from(foot_trail.config().cell_size_m).powi(2)
                * melt_depth_m;
            surfaces.push(FootWaterReceipt {
                support_id,
                material,
                final_storage_m3: receipt.stored_m3,
                trail: receipt,
                snowmelt_m3,
                from_neptune_m3: 0.0,
            });
        }
        Ok(surfaces)
    }

    fn foot_rain(&self, rain: TrailRain, material: TrailMaterial) -> (TrailRain, f64) {
        let (infiltration_scale, open_porosity, melt) = match material {
            // The prepared Rainline snow strip is a shallow thawing layer. Its
            // water equivalent is finite and the amount spent survives reload.
            TrailMaterial::Snow => (0.55, 0.0, 0.00004 + 0.25 * rain.rainfall_m),
            TrailMaterial::Sand => (5.0, 0.46, 0.0),
            TrailMaterial::Mud => (0.45, 0.0, 0.0),
        };
        let melt = melt.min(SNOW_WATER_EQUIVALENT_M - self.snow_melted_m);
        (
            TrailRain {
                rainfall_m: (rain.rainfall_m + melt).min(1.0),
                infiltration_m: (rain.infiltration_m * infiltration_scale
                    + rain.rainfall_m * open_porosity)
                    .min(1.0),
                evaporation_m: rain.evaporation_m,
            },
            melt,
        )
    }

    fn feed_foot_trail(
        &mut self,
        trail: &mut ContactTrail,
        support_id: u64,
        bed: impl Fn(Vec2) -> Option<f32>,
    ) -> (f64, f64) {
        let cells: Vec<_> = trail
            .cells(support_id)
            .filter_map(|(xz, sample)| {
                (sample.depth_m > sample.rim_m + sample.water_depth_m)
                    .then_some(Vec2::from_array(xz))
            })
            .collect();
        let mut stored = 0.0;
        let mut roundoff = 0.0;
        for p in cells {
            let Some(base) = bed(p) else {
                continue;
            };
            for receiver in &mut self.receivers {
                let grid = &mut receiver.pool.grid;
                let address = ((p - grid.origin_xz) / grid.cell_size).floor();
                if address.min_element() < 0.0 {
                    continue;
                }
                let [x, z] = address.as_uvec2().to_array().map(|value| value as usize);
                if x >= grid.width || z >= grid.height || grid.is_cell_solid(x, z) {
                    continue;
                }
                let depth = grid.water_depth[z * grid.width + x];
                if depth <= MIN_DONOR_DEPTH_M {
                    continue;
                }
                let area = f64::from(grid.cell_size).powi(2);
                let head = grid.effective_bed_height(x, z) + depth;
                let amount = trail.receive_water_at(
                    support_id,
                    p.to_array(),
                    base,
                    head,
                    f64::from(depth - MIN_DONOR_DEPTH_M) * area,
                );
                if amount <= 0.0 {
                    continue;
                }
                let target = f64::from(depth) - amount / area;
                let rounded = target as f32;
                // Debit outward to the next representable level and track the
                // tiny grid rounding loss. The exchange never creates water.
                let remaining = if f64::from(rounded) > target {
                    rounded.next_down()
                } else {
                    rounded
                };
                grid.set_water_depth(x, z, remaining);
                stored += amount;
                roundoff += ((f64::from(depth) - f64::from(remaining)) * area - amount).max(0.0);
            }
        }
        (stored, roundoff)
    }
}

#[cfg(test)]
mod tests {
    use foreplay_terrain::contact_trail::{
        ContactKind, ContactStamp, ContactTrailConfig, TrailMaterial,
    };

    use super::*;

    #[test]
    fn winter_freezes_the_real_bog_and_pools_then_restores_their_water() {
        let mut drainage = TrailDrainage::new().unwrap();
        let summer = drainage.seasonal_water_inventory();
        assert!(drainage.ice_mesh().indices.is_empty());
        let winter = drainage.step_seasonal_ice(-10.0, 7200.0);
        assert!(winter.standing_ice_cells > 200 && winter.ice_water_equivalent_m3 > 0.9);
        assert!(winter.phase_balance_error_m3.abs() < 1.0e-5);
        let ice = drainage.ice_mesh();
        assert!(ice.validate().is_ok());
        let center = drainage
            .bog_ice_probe()
            .expect("winter bog supports a skater");
        let support = drainage.ice_support_at(center, 850.0, 0.035).unwrap();
        println!(
            "Rainline winter water: {:.6} m³ liquid, {:.6} m³ ice equivalent, {} ice cells, {:.6} m bearing sheet at {center:?}, phase error {:.3e} m³",
            winter.liquid_m3,
            winter.ice_water_equivalent_m3,
            winter.standing_ice_cells,
            support.thickness_m,
            winter.phase_balance_error_m3,
        );
        let original = drainage.checkpoint();
        let save = serde_json::to_string(&original).unwrap();
        let mut reopened = TrailDrainage::restore(serde_json::from_str(&save).unwrap()).unwrap();
        assert_eq!(reopened.checkpoint(), original);
        assert_eq!(
            reopened.ice_support_at(center, 850.0, 0.035),
            drainage.ice_support_at(center, 850.0, 0.035)
        );
        let thaw = reopened.step_seasonal_ice(17.0, 12_000.0);
        assert_eq!(thaw.standing_ice_cells, 0);
        assert!(reopened.ice_support_at(center, 850.0, 0.035).is_none());
        assert!((summer.liquid_m3 - thaw.liquid_m3).abs() < 1.0e-5);
    }

    #[test]
    fn foot_surfaces_exchange_owned_water_and_restore_the_thaw_budget() {
        let mut drainage = TrailDrainage::new().unwrap();
        let mut car = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        let mut foot = ContactTrail::new(ContactTrailConfig {
            cell_size_m: crate::rainline::foot_surface::FOOT_CELL_M,
            max_cells: 56_000,
        })
        .unwrap();
        let zones = crate::rainline::foot_surface::zones().unwrap();
        let sites = zones
            .each_ref()
            .map(|zone| (zone.support_id, zone.material));
        let bed = |id, p| {
            zones
                .iter()
                .find(|zone| zone.support_id == id && zone.owns(p))
                .map(|zone| zone.height(p))
        };
        for zone in zones {
            let contacts =
                std::iter::once((ContactKind::Boot, 2.95, 2.95)).chain((0..14).map(|i| {
                    let start = 4.30 + i as f32 * 0.19;
                    (
                        ContactKind::Slide,
                        start,
                        (start + 0.19).min(zone.length_m - 0.10),
                    )
                }));
            for (kind, start, end) in contacts {
                foot.apply_stamp(ContactStamp {
                    support_id: zone.support_id,
                    start_xz_m: zone.point(start, 0.0).to_array(),
                    end_xz_m: zone.point(end, 0.0).to_array(),
                    direction_xz: zone.forward.to_array(),
                    half_length_m: 0.14,
                    half_width_m: if kind == ContactKind::Slide {
                        0.21
                    } else {
                        0.062
                    },
                    load_n: 850.0,
                    slip_work_j: if kind == ContactKind::Slide { 9.2 } else { 0.0 },
                    kind,
                    material: zone.material,
                    wetness: 0.32,
                })
                .unwrap();
            }
        }
        let wet = TrailRain {
            rainfall_m: 0.004,
            infiltration_m: 0.000012,
            evaporation_m: 0.0,
        };
        let dry = TrailRain {
            rainfall_m: 0.0,
            ..wet
        };
        let results: Vec<_> = [dry, dry, wet, wet, wet, wet, wet]
            .into_iter()
            .map(|weather| {
                drainage
                    .step_with_feet(&mut car, &mut foot, weather, &sites, bed)
                    .unwrap()
            })
            .collect();
        let final_state = results.last().unwrap();
        assert_eq!(final_state.foot_surfaces.len(), 3);
        for result in &results {
            assert!(result.source_balance_error_m3.abs() < 1.0e-10, "{result:?}");
            assert!(
                result.receiver_balance_error_m3.abs() < 1.0e-10,
                "{result:?}"
            );
            assert!(
                result.foot_exchange_balance_error_m3.abs() < 1.0e-10,
                "{result:?}"
            );
        }
        let [_, sand, snow] = final_state.foot_surfaces.as_slice() else {
            unreachable!()
        };
        assert!(snow.snowmelt_m3 > 0.0 && snow.final_storage_m3 > 0.0);
        assert!(sand.trail.infiltrated_m3 > sand.trail.rainfall_m3 * 0.4);
        assert!(
            results
                .iter()
                .any(|r| r.foot_surfaces[0].from_neptune_m3 > 0.0)
        );
        assert!(final_state.accepted_to_date_m3 > 0.0);
        let expected = drainage.checkpoint();
        let mut restored = TrailDrainage::restore(
            serde_json::from_slice(&serde_json::to_vec(&expected).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(expected, restored.checkpoint());
        let mut restored_foot = ContactTrail::restore(foot.checkpoint()).unwrap();
        restored
            .step_with_feet(&mut car, &mut restored_foot, wet, &sites, bed)
            .unwrap();
        drainage
            .step_with_feet(&mut car, &mut foot, wet, &sites, bed)
            .unwrap();
        assert_eq!(restored.checkpoint(), drainage.checkpoint());
        assert_eq!(restored_foot.checkpoint(), foot.checkpoint());
    }

    #[test]
    fn rainline_ruts_transfer_to_the_owned_neptune_pool_and_restore_its_flux() {
        let mut drainage = TrailDrainage::new().unwrap();
        let mut trail = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        let receiver = &drainage.receivers[1];
        let [x, z] = receiver.cell.map(|index| index as usize);
        let existing_stage = receiver.pool.grid.surface_elevation(x, z);
        let center = receiver.position;
        // Exercise real terrain immediately above the second authored pool.
        let source = (0..32)
            .map(|index| Vec2::from_angle(index as f32 * std::f32::consts::TAU / 32.0))
            .flat_map(|direction| [0.55, 0.8, 1.05, 1.3, 1.55].map(|r| center + r * direction))
            .filter(|&point| {
                let elevation = base_height(point);
                elevation > existing_stage + 0.01
                    && (1..8).all(|i| {
                        base_height(point.lerp(center, i as f32 / 8.0)) < elevation + 0.002
                    })
            })
            .max_by(|a, b| base_height(*a).total_cmp(&base_height(*b)))
            .expect("the Rainline pool has a downhill connection");
        let tangent = (source - center).normalize().perp();
        let start = source - tangent * 0.42;
        let end = source + tangent * 0.42;
        trail
            .apply_stamp(ContactStamp {
                support_id: SUPPORT_ID,
                start_xz_m: start.to_array(),
                end_xz_m: end.to_array(),
                direction_xz: tangent.to_array(),
                half_length_m: 0.22,
                half_width_m: 0.15,
                load_n: 2_450.0,
                slip_work_j: 140.0,
                kind: ContactKind::Tire,
                material: TrailMaterial::Mud,
                wetness: 0.62,
            })
            .unwrap();
        let result = drainage
            .step(
                &mut trail,
                TrailRain {
                    rainfall_m: 0.024,
                    infiltration_m: 0.001,
                    evaporation_m: 0.0005,
                },
            )
            .unwrap();
        assert!(
            result.trail.stored_m3 > 0.0 && result.pool_accepted_m3 > 1.0e-5,
            "{result:?}"
        );
        assert!(
            result.sent_to_pools > 0 && result.pool_solver_flux_delta_m2_s > 0.0,
            "{result:?}"
        );
        assert!(result.source_balance_error_m3.abs() < 1.0e-10, "{result:?}");
        assert!(
            result.receiver_balance_error_m3.abs() < 1.0e-10,
            "{result:?}"
        );
        let checkpoint = drainage.checkpoint();
        let bytes = serde_json::to_vec(&checkpoint).unwrap();
        let mut restored = TrailDrainage::restore(serde_json::from_slice(&bytes).unwrap()).unwrap();
        restored.rebuild_bed(&trail);
        assert_eq!(checkpoint, restored.checkpoint());
        assert!(!restored.water_mesh().unwrap().indices.is_empty());
    }
}
