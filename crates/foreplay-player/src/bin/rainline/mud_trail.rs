// SPDX-License-Identifier: MPL-2.0
//! Rain-cut timber terrace with shared Causeway support and bounded Neptune puddles.

use std::{collections::BTreeSet, sync::LazyLock};

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use foreplay_ir::road::{RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain};
use foreplay_terrain::roads::GradedRoadPolyline;
use foreplay_terrain::roads::authored::{AuthoredRoadNetwork, cook_bound_network};
use foreplay_terrain::roads::surface_state::{RoadRainStep, RoadSurfaceState, RoadWearEvent};
use serde::Serialize;

use super::{Mesh, Vertex, View, ground};

mod deep_bog;
mod dressing;
pub(super) mod puddles;

pub use deep_bog::BogReceipt;

const SOIL: u32 = 60;
const WATER: u32 = 61;
const SPLAT: u32 = 62;
const ROCK: u32 = 63;
const MIN: Vec2 = Vec2::new(21.5, 20.0);
const MAX: Vec2 = Vec2::new(43.0, 64.0);
const SEED: u64 = 0xf30e_2a7c_28a4_661d;
const HALF_WIDTH: f32 = 1.76;
const WHEEL_OFFSET: f32 = HALF_WIDTH * 0.45;
const POINTS: [Vec2; 7] = [
    Vec2::new(25.5, 25.5),
    Vec2::new(26.65, 30.0),
    Vec2::new(29.6, 36.0),
    Vec2::new(32.05, 42.0),
    Vec2::new(32.60, 47.5),
    Vec2::new(32.1, 52.7),
    Vec2::new(33.55, 58.5),
];

static SITE: LazyLock<Result<Site, String>> = LazyLock::new(Site::cook);
static PALETTE: LazyLock<ResponsePalette> = LazyLock::new(ResponsePalette::curated_default);

pub struct MudTrail {
    pub solid: Mesh,
    pub water: Mesh,
    pub receipt: MudReceipt,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct MudReceipt {
    pub solid_triangles: usize,
    pub transparent_triangles: usize,
    pub route_length_m: f32,
    pub rainfall_m3: f64,
    pub infiltrated_m3: f64,
    pub evaporated_m3: f64,
    pub stored_road_m3: f64,
    pub queued_outfall_m3: f64,
    pub delivered_neptune_m3: f64,
    pub puddle_volume_m3: f64,
    pub max_puddle_depth_m: f32,
    pub wet_puddle_cells: usize,
    pub puddle_count: usize,
    pub wheel_contacts: usize,
    pub displaced_sediment_m3: f64,
    pub max_rut_m: f32,
    pub max_wetness: f32,
    pub max_compaction: f32,
    pub causal_cells: usize,
    pub deposited_splats: usize,
    pub bog: BogReceipt,
}

#[derive(Clone, Copy, Debug)]
pub struct MudWheelSurface {
    pub height_m: f32,
    pub normal: Vec3,
    pub wetness: f32,
    pub water_depth_m: f32,
    pub bog_water_depth_m: f32,
    pub saturated_substrate_m: f32,
    pub rut_m: f32,
    pub compaction: f32,
    pub friction: f32,
    pub bearing_fraction: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MudWaterSurface {
    pub height_m: f32,
    pub depth_m: f32,
    pub velocity: Vec2,
    pub bog: bool,
}

struct Site {
    road: AuthoredRoadNetwork,
    state: RoadSurfaceState,
    field: WorldField,
    pools: Vec<puddles::Puddle>,
    bog: deep_bog::Bog,
    splats: Vec<dressing::Deposit>,
    receipt: MudReceipt,
}

pub fn bounds() -> [Vec2; 2] {
    [MIN, MAX]
}

pub fn clears_flora(xz: Vec2) -> bool {
    if !xz.cmpge(MIN).all() || !xz.cmple(MAX).all() {
        return false;
    }
    SITE.as_ref()
        .ok()
        .and_then(|site| site.road.centerlines[0].closest_sample(xz))
        .is_some_and(|sample| sample.signed_dist.abs() < 2.88)
}

pub fn build() -> Result<MudTrail, String> {
    let site = SITE.as_ref().map_err(String::clone)?;
    let mut solid = site.ground_mesh();
    dressing::rocks(site, &mut solid);
    let mut water = Mesh::default();
    dressing::deposit_mesh(site, &mut water, &site.splats);
    for pool in &site.pools {
        pool.mesh(&mut water);
    }
    site.bog.mesh(&mut water);
    solid.validate()?;
    water.validate()?;
    let receipt = MudReceipt {
        solid_triangles: solid.indices.len() / 3,
        transparent_triangles: water.indices.len() / 3,
        ..site.receipt
    };
    Ok(MudTrail {
        solid,
        water,
        receipt,
    })
}

pub fn support_height(xz: Vec2) -> Option<f32> {
    if !xz.is_finite() || !xz.cmpge(MIN).all() || !xz.cmple(MAX).all() {
        return None;
    }
    SITE.as_ref().ok()?.road.sample_height(xz)
}

pub(super) fn contact_trail_vertex(xz: Vec2) -> Option<Vertex> {
    let site = SITE.as_ref().ok()?;
    Some(site.ground_vertex(xz, support_height(xz)?))
}

pub fn route_length() -> Option<f32> {
    Some(SITE.as_ref().ok()?.road.centerlines[0].total_length)
}

pub fn position_at(station_m: f32, offset_m: f32) -> Option<Vec3> {
    SITE.as_ref().ok()?.position(station_m, offset_m)
}

pub fn water_surface(xz: Vec2) -> Option<MudWaterSurface> {
    if !xz.is_finite() {
        return None;
    }
    let site = SITE.as_ref().ok()?;
    site.pools
        .iter()
        .filter_map(|pool| pool.water_surface(xz, false))
        .chain(site.bog.water_surface(xz))
        .max_by(|a, b| a.height_m.total_cmp(&b.height_m))
}

pub(super) fn bog_water_surface(xz: Vec2) -> Option<MudWaterSurface> {
    SITE.as_ref().ok()?.bog.water_surface(xz)
}

pub(super) fn contact_trail_pools() -> Result<Vec<puddles::Puddle>, String> {
    Ok(SITE.as_ref().map_err(String::clone)?.pools.clone())
}

pub(super) fn contact_trail_bog() -> Result<&'static puddles::Puddle, String> {
    Ok(SITE.as_ref().map_err(String::clone)?.bog.pool())
}

pub(super) fn contact_trail_water<'a>(
    pools: impl IntoIterator<Item = &'a puddles::Puddle>,
    bog_liquid: Option<&puddles::Puddle>,
) -> Result<Mesh, String> {
    let site = SITE.as_ref().map_err(String::clone)?;
    let mut water = Mesh::default();
    dressing::deposit_mesh(site, &mut water, &site.splats);
    for pool in pools {
        pool.mesh(&mut water);
    }
    if let Some(bog) = bog_liquid {
        bog.mesh(&mut water);
    } else {
        site.bog.mesh(&mut water);
    }
    water.validate()?;
    Ok(water)
}

pub fn wheel_surface(xz: Vec2) -> Option<MudWheelSurface> {
    let height_m = support_height(xz)?;
    let site = SITE.as_ref().ok()?;
    let cell = site
        .causal_cell(xz, height_m)
        .unwrap_or_else(|| WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 15.5));
    let causal = PALETTE
        .get(cell.response_palette_id())
        .evaluate(&cell, &ResponseEnv::default());
    let pond_depth = site
        .pools
        .iter()
        .filter_map(|pool| pool.depth_at(xz))
        .fold(0.0, f32::max);
    let bog_water_depth_m = site.bog.depth_at(xz).unwrap_or(0.0);
    let saturated_substrate_m =
        site.bog
            .substrate_at(&site.road.centerlines[0], xz, bog_water_depth_m);
    Some(MudWheelSurface {
        height_m,
        normal: site.normal(xz),
        wetness: site.state.wetness_at(xz).max(causal.wetness),
        water_depth_m: bog_water_depth_m.max(pond_depth).max(cell.water_depth_m()),
        bog_water_depth_m,
        saturated_substrate_m,
        rut_m: cell.rut_depth_m(),
        compaction: cell.compaction(),
        friction: causal.friction_mu,
        bearing_fraction: site.bog.bearing_fraction(&site.road.centerlines[0], xz),
    })
}

/// Optical deposits from actual wheel contact work on the shared wet support.
/// The renderer can merge these with its translucent splat pass.
pub fn contact_splats(xz: Vec2, tangent: Vec2, side: f32, slip_work_j: f32, seed: u64) -> Mesh {
    let mut mesh = Mesh::default();
    if !tangent.is_finite()
        || tangent.length_squared() <= 1e-8
        || !side.is_finite()
        || !slip_work_j.is_finite()
        || slip_work_j <= 0.0
    {
        return mesh;
    }
    let Some(contact) = wheel_surface(xz) else {
        return mesh;
    };
    let Ok(site) = SITE.as_ref() else {
        return mesh;
    };
    let Some(cell) = site.causal_cell(xz, contact.height_m) else {
        return mesh;
    };
    let wetness = contact
        .wetness
        .max(smooth(0.0, 0.023, contact.water_depth_m));
    let energy = 1.0 - (-slip_work_j / 36.0).exp();
    if wetness < 0.45 || energy < 0.06 || !clears_flora(xz) {
        return mesh;
    }
    let mut rng = SeedTreeRng::from_seed(seed);
    let sediment = (0.10 + 0.55 * cell.looseness() + 2.6 * contact.rut_m).min(1.0);
    let deposits = dressing::spray(
        xz,
        tangent.normalize(),
        side.signum(),
        wetness,
        sediment,
        energy,
        &mut rng,
    );
    dressing::deposit_mesh(site, &mut mesh, &deposits);
    mesh
}

pub(super) fn airborne_splats(hits: impl Iterator<Item = super::mud_spray::GroundSplat>) -> Mesh {
    let mut mesh = Mesh::default();
    if let Ok(site) = SITE.as_ref() {
        let deposits: Vec<_> = hits
            .filter(|hit| {
                hit.point.cmpge(MIN).all()
                    && hit.point.cmple(MAX).all()
                    && water_surface(hit.point).is_none_or(|water| water.depth_m < 0.025)
            })
            .map(dressing::Deposit::airborne)
            .collect();
        dressing::deposit_mesh(site, &mut mesh, &deposits);
    }
    mesh
}

pub fn views() -> [View; 2] {
    let default_eye = Vec3::new(27.0, 6.0, 27.0);
    let default_target = Vec3::new(31.1, 5.1, 40.0);
    let ground_view = |station: f32, offset: f32, eye_height: f32, look_at: f32, fov: f32| {
        let eye = position_at(station, offset).map_or(default_eye, |p| p + Vec3::Y * eye_height);
        let target = position_at(look_at, -0.10).map_or(default_target, |p| p + Vec3::Y * 0.44);
        View { eye, target, fov }
    };
    [
        ground_view(2.7, -1.64, 1.49, 14.3, 54.0),
        ground_view(6.0, 0.35, 0.58, 10.5, 49.0),
    ]
}

pub fn bog_views() -> [View; 2] {
    let camera = |station, offset, height, look_at, target_offset, focal_height, fov| {
        let [fallback, _] = views();
        let Some(eye) = position_at(station, offset) else {
            return fallback;
        };
        let Some(target) = position_at(look_at, target_offset) else {
            return fallback;
        };
        let support_or_stage = |p: Vec3| {
            water_surface(Vec2::new(p.x, p.z)).map_or(p.y, |water| water.height_m.max(p.y))
        };
        View {
            eye: eye.with_y(support_or_stage(eye) + height),
            target: target.with_y(support_or_stage(target) + focal_height),
            fov,
        }
    };
    [
        camera(13.95, 2.04, 1.18, 21.10, -0.17, 0.31, 54.0),
        camera(24.88, 1.97, 0.62, 19.65, -0.57, 0.14, 51.0),
    ]
}

pub fn hillside_view() -> View {
    let eye = Vec2::new(25.4, 36.2);
    let target = Vec2::new(43.3, 45.8);
    View {
        eye: at_height(eye, ground::terrain_height(eye.x, eye.y) + 5.1),
        target: at_height(target, ground::terrain_height(target.x, target.y) - 1.5),
        fov: 56.0,
    }
}

fn at_height(xz: Vec2, y: f32) -> Vec3 {
    Vec3::new(xz.x, y, xz.y)
}

fn smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn normal(tangent: Vec2) -> Vec2 {
    Vec2::new(-tangent.y, tangent.x)
}

fn xz_at(line: &GradedRoadPolyline, station_m: f32, offset_m: f32) -> Option<(Vec2, Vec2)> {
    if !station_m.is_finite()
        || !offset_m.is_finite()
        || !(0.0..=line.total_length).contains(&station_m)
    {
        return None;
    }
    let end = line
        .stations
        .partition_point(|s| s.arc_length < station_m)
        .clamp(1, line.stations.len() - 1);
    let a = &line.stations[end - 1];
    let b = &line.stations[end];
    let t = (station_m - a.arc_length) / (b.arc_length - a.arc_length);
    let tangent = (b.position - a.position).normalize();
    Some((
        a.position.lerp(b.position, t) + normal(tangent) * offset_m,
        tangent,
    ))
}

fn local_terrain(point: Vec2) -> f32 {
    let raw = ground::terrain_height(point.x, point.y);
    let edge_distance = (point - MIN).min(MAX - point).min_element();
    let mut closest = (f32::INFINITY, point, Vec2::ZERO);
    for pair in POINTS.windows(2) {
        let delta = pair[1] - pair[0];
        let t = ((point - pair[0]).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
        let route = pair[0] + delta * t;
        let distance_sq = point.distance_squared(route);
        if distance_sq < closest.0 {
            closest = (distance_sq, route, delta.normalize());
        }
    }
    let station_z = closest.1.y - POINTS[0].y;
    let ingress = ground::terrain_height(POINTS[0].x, POINTS[0].y);
    let egress = ground::terrain_height(POINTS[6].x, POINTS[6].y);
    let grade = ((egress - ingress) / 33.0).clamp(-0.08, 0.08);
    let constructed = ingress + station_z * grade + 0.21 * (station_z * 0.193).sin();
    let fade = (1.0 - smooth(1.45, 5.5, closest.0.sqrt())) * smooth(0.0, 2.3, edge_distance);
    let upslope = smooth(2.75, 4.18, point.x - closest.1.x);
    let cut = upslope * smooth(0.0, 1.9, edge_distance);
    let uphill = -(point - closest.1).dot(normal(closest.2));
    let (ditched, _) = ground::timber_cut_weathering(point, uphill);
    raw + (constructed - raw) * fade
        + cut * ground::timber_bank_relief(point.x, point.y)
        + ditched * smooth(0.5, 2.05, edge_distance)
}

impl Site {
    fn cook() -> Result<Self, String> {
        let terrain = RoadTerrain {
            width: 44,
            height: 89,
            origin_xz_m: MIN.to_array(),
            cell_size_m: 0.5,
            heights_m: (0..89)
                .flat_map(|z| {
                    (0..44).map(move |x| local_terrain(MIN + Vec2::new(x as f32, z as f32) * 0.5))
                })
                .collect(),
        };
        let spec = RoadSpec {
            points_m: POINTS
                .map(|p| at_height(p, local_terrain(p)).to_array())
                .to_vec(),
            material: RoadMaterial::Dirt,
            edges: [RoadEdgeStyle::RaisedBank, RoadEdgeStyle::AngledDitch],
            half_width_m: HALF_WIDTH,
            shoulder_m: 0.62,
            apron_m: 0.82,
            seed: SEED,
            bmx: None,
        };
        let mut base = cook_bound_network(&terrain, &[spec])
            .map_err(|e| format!("mud terrace Causeway fit: {e}"))?;
        let depressions = puddles::basins(&base.centerlines[0]);
        let deep_bog = deep_bog::Layout::carve(&mut base);
        puddles::cut_basins(&mut base, &depressions);
        let basin_grid = puddles::receivers(&base, &depressions)?;
        let catchment = RoadSurfaceState::from_network(&base, &[]).map_err(|e| e.to_string())?;
        let outlets = puddles::bind_outlets(&catchment, &basin_grid);
        let drains: Vec<_> = outlets.iter().map(|(_, _, drain)| *drain).collect();
        let mut state =
            RoadSurfaceState::from_network(&base, &drains).map_err(|e| e.to_string())?;
        let mut receipt = MudReceipt {
            route_length_m: base.centerlines[0].total_length,
            ..Default::default()
        };
        let mut rng = SeedTreeRng::from_seed(SEED);
        let mut splats = Vec::new();
        rain_step(&mut state, &mut receipt, 30, 0.00029)?;
        // Integrate the swept tire patches on the canonical road cells. A
        // smooth cross-track footprint avoids repeatedly striking isolated cells
        // as a point tire cuts diagonally across the terrain grid.
        let line = &base.centerlines[0];
        let traversed: Vec<_> = state
            .samples()
            .iter()
            .filter_map(|sample| {
                let p = Vec2::from_array(sample.position_xz_m);
                let station = line.closest_sample(p)?;
                let s = station.arc_length;
                let sign = station.signed_dist.signum();
                let wheel = WHEEL_OFFSET + 0.041 * (s * 0.52 + sign).sin();
                let diff = (station.signed_dist.abs() - wheel).abs();
                let tread = 1.0 - smooth(0.08, 0.55, diff);
                let ends = smooth(0.45, 2.35, s.min(line.total_length - s));
                let load = tread * ends * (0.89 + 0.11 * (s * 0.62 + sign).sin());
                (load > 0.025).then_some((p, station.tangent, sign, load))
            })
            .collect();
        for _ in 0..4 {
            for &(p, tangent, side, load) in &traversed {
                let wetness = state.wetness_at(p);
                let wear = state
                    .apply_wear(RoadWearEvent {
                        position_xz_m: p.to_array(),
                        slip_work_j: 5_900.0 * load * (0.77 + wetness * 0.57),
                    })
                    .map_err(|e| e.to_string())?;
                receipt.wheel_contacts += 1;
                receipt.displaced_sediment_m3 += wear.moved_sediment_m3;
                splats.extend(dressing::deposits(
                    p, tangent, side, wetness, wear, &mut rng,
                ));
            }
            rain_step(&mut state, &mut receipt, 16, 0.00029)?;
        }
        rain_step(&mut state, &mut receipt, 50, 0.000024)?;
        let road = state.deformed_network(&base).map_err(|e| e.to_string())?;
        let pools = puddles::solve(
            &road,
            &depressions,
            basin_grid,
            &outlets,
            &mut state,
            &mut receipt,
        )?;
        let (bog, bog_receipt) = deep_bog.solve(&road)?;
        receipt.bog = bog_receipt;
        let mut field = WorldField::new(0.5);
        let mut owned = BTreeSet::new();
        let mut puddle_field_cells = Vec::new();
        let area = state.cell_area_m2();
        for sample in state.samples() {
            let p = Vec2::from_array(sample.position_xz_m);
            let y = road
                .sample_height(p)
                .ok_or("mud field support disappeared")?;
            let coord = field.world_to_cell(at_height(p, y));
            let depth = (sample.water_m3 / area) as f32;
            let wetness = state.wetness_at(p);
            let bog_depth = bog.depth_at(p).unwrap_or(0.0);
            let pond_depth = pools
                .iter()
                .filter_map(|pool| pool.depth_at(p))
                .fold(bog_depth, f32::max);
            let mut cell = WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 15.5);
            cell.set_moisture(0.34 + wetness * 0.47 + smooth(0.0, 0.025, pond_depth) * 0.15);
            cell.set_liquid_fraction((0.06 + (depth + pond_depth) * 14.0).min(1.0));
            cell.set_looseness((0.25 + (sample.sediment_m3 / area) as f32 * 5.2).min(1.0));
            if pond_depth > 0.0 {
                let bench = bog.firmness_at(&road.centerlines[0], p, bog_depth);
                puddle_field_cells.push((coord, pond_depth, bench));
            }
            owned.insert(coord);
            field.set_cell(coord, cell);
            receipt.max_rut_m = receipt.max_rut_m.max(sample.rut_m);
            receipt.max_wetness = receipt.max_wetness.max(wetness);
            receipt.max_compaction = receipt.max_compaction.max(sample.compaction);
        }
        receipt.causal_cells = state.project_into_owned_field(&mut field, &owned);
        // Project Neptune's bounded solution to the same Causal Field read
        // view sampled by tire friction, without changing either water owner.
        for (coord, depth, bench) in puddle_field_cells {
            if let Some(mut cell) = field.get_cell(coord).copied() {
                cell.set_water_depth_m(depth.max(cell.water_depth_m()));
                cell.set_compaction(cell.compaction() + (1.0 - cell.compaction()) * 0.57 * bench);
                cell.set_looseness((cell.looseness() - 0.12 * bench).max(0.0));
                field.set_cell(coord, cell);
            }
        }
        receipt.deposited_splats = splats.len();
        receipt.queued_outfall_m3 = state.queued_outflow_m3();
        receipt.stored_road_m3 = state.stored_water_m3();
        Ok(Self {
            road,
            state,
            field,
            pools,
            bog,
            splats,
            receipt,
        })
    }

    fn position(&self, station_m: f32, offset_m: f32) -> Option<Vec3> {
        let (xz, _) = xz_at(&self.road.centerlines[0], station_m, offset_m)?;
        Some(at_height(xz, self.road.sample_height(xz)?))
    }

    fn causal_cell(&self, xz: Vec2, height_m: f32) -> Option<WorldFieldCell32> {
        [0.0, -0.19, 0.19].iter().find_map(|offset| {
            self.field
                .get_cell(self.field.world_to_cell(at_height(xz, height_m + offset)))
                .copied()
        })
    }

    fn normal(&self, p: Vec2) -> Vec3 {
        let neighbor = |q: Vec2| {
            self.road
                .sample_height(q)
                .unwrap_or_else(|| ground::terrain_height(q.x, q.y))
        };
        let radius = 0.082;
        let dx = Vec2::X * radius;
        let dz = Vec2::Y * radius;
        Vec3::new(
            neighbor(p - dx) - neighbor(p + dx),
            radius * 2.0,
            neighbor(p - dz) - neighbor(p + dz),
        )
        .normalize_or(Vec3::Y)
    }

    fn ground_vertex(&self, p: Vec2, y: f32) -> Vertex {
        let [x, z] = p.to_array();
        let line = &self.road.centerlines[0];
        let station = line.closest_sample(p).expect("mud road has stations");
        let d = station.signed_dist;
        let s = station.arc_length;
        let track = 1.0 - smooth(0.13, 0.43, (d.abs() - WHEEL_OFFSET).abs());
        let endpoint_fade = smooth(0.0, 1.45, s.min(line.total_length - s));
        let shoulder = (smooth(1.25, 3.15, d.abs()) + (1.0 - endpoint_fade) * 0.43).min(1.0);
        let soil_water = self.state.wetness_at(p) * 0.83;
        let wetted_bed = self
            .pools
            .iter()
            .filter_map(|pool| pool.wetted_bed_at(p))
            .fold(self.bog.wetted_bed_at(p).unwrap_or(0.0), f32::max);
        let wetness = soil_water + (1.0 - soil_water) * wetted_bed;
        let compaction = self
            .causal_cell(p, y)
            .map_or(0.0, |c| ((c.compaction() - 0.42) / 0.58).clamp(0.0, 1.0));
        let compact_tire = endpoint_fade * track * (0.22 + 0.78 * compaction);
        let undulation = 0.21 * (s * 1.38 - d * 3.55).sin() + 0.12 * (s * 3.4 + d).cos();
        let fringe = smooth(2.03, 3.76, d.abs() + undulation);
        let edge = (p - MIN).min(MAX - p).min_element();
        let fade = fringe.max(1.0 - smooth(0.49, 1.03, edge));
        let mut normal = self.normal(p);
        let mut native_color = 0;
        if fade > 0.0 {
            let exterior = ground::surface_vertex(x, z);
            let perimeter = 1.0 - smooth(0.49, 1.34, edge);
            normal = normal
                .lerp(Vec3::from_array(exterior.normal), perimeter)
                .normalize_or(Vec3::Y);
            let [r, g, b] = exterior
                .color
                .map(|c| (c.clamp(0.0, 1.0) * 1023.0).round() as u32);
            native_color = r | (g << 10) | (b << 20);
        }
        let mut vertex = Vertex::new(
            Vec3::new(x, y, z),
            normal,
            [wetness, compact_tire, shoulder],
            SOIL,
        )
        .with_uv(d, s);
        vertex.hinge[0] = fade;
        let (_, cut_exposure) = ground::timber_cut_weathering(p, -d);
        vertex.hinge[2] =
            ground::timber_hill_masks(p)[0].max(cut_exposure * smooth(0.5, 2.05, edge));
        vertex.hinge_axis = native_color;
        vertex
    }

    fn ground_mesh(&self) -> Mesh {
        let native = self.road.surface_mesh();
        Mesh {
            vertices: native
                .positions_m
                .iter()
                .map(|&[x, y, z]| self.ground_vertex(Vec2::new(x, z), y))
                .collect(),
            indices: native.triangle_indices,
        }
    }
}

fn rain_step(
    state: &mut RoadSurfaceState,
    total: &mut MudReceipt,
    ticks: usize,
    rate: f64,
) -> Result<(), String> {
    for _ in 0..ticks {
        let rain = state
            .step_water(RoadRainStep {
                dt_s: 1.0,
                rain_m_per_s: rate,
                infiltration_m_per_s: 0.00011,
                evaporation_m_per_s: 0.0,
            })
            .map_err(|e| e.to_string())?;
        total.rainfall_m3 += rain.rainfall_m3;
        total.infiltrated_m3 += rain.infiltrated_m3;
        total.evaporated_m3 += rain.evaporated_m3;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mud_trail_cut_bank_has_meter_scale_relief_on_the_cooked_surface() {
        let mut strongest_bend = 0.0_f32;
        for station in 17..31 {
            for offset in [-4.0, -4.75, -5.5, -6.25] {
                let p = position_at(station as f32, offset).expect("cut bank support");
                let p = Vec2::new(p.x, p.z);
                let ahead = support_height(p + Vec2::Y * 0.5).expect("cut ahead");
                let center = support_height(p).expect("cut center");
                let behind = support_height(p - Vec2::Y * 0.5).expect("cut behind");
                strongest_bend = strongest_bend.max((center - (ahead + behind) * 0.5).abs());
            }
        }
        assert!(strongest_bend > 0.13, "{strongest_bend}");
    }

    #[test]
    fn mud_trail_accounts_for_rain_and_owned_neptune_water() {
        let trail = build().expect("cooked mud trail");
        let r = trail.receipt;
        eprintln!("{r:#?}");
        assert!(
            (r.rainfall_m3
                - r.infiltrated_m3
                - r.evaporated_m3
                - r.stored_road_m3
                - r.queued_outfall_m3
                - r.delivered_neptune_m3)
                .abs()
                < 1e-7
        );
        assert!(r.delivered_neptune_m3 > 0.035, "{r:?}");
        assert!((r.delivered_neptune_m3 - r.puddle_volume_m3).abs() < 1e-5);
        assert!(r.wet_puddle_cells > 45 && r.puddle_count >= 3, "{r:?}");
        assert!(
            r.max_puddle_depth_m > 0.024 && r.max_puddle_depth_m < 0.26,
            "{r:?}"
        );
        assert!(r.wheel_contacts > 150 && r.max_rut_m > 0.035 && r.max_rut_m <= 0.12);
        assert!(r.displaced_sediment_m3 > 0.025 && r.deposited_splats > 30 && r.causal_cells > 250);
        assert!(trail.water.vertices.iter().any(|v| v.surface == SPLAT));
        assert!(trail.water.vertices.iter().any(|v| v.surface == WATER));
    }

    #[test]
    fn mud_trail_has_a_continuous_meter_class_bog_and_four_shallow_puddles() {
        let site = SITE
            .as_ref()
            .expect("deep bog and shelves stay on the cooked terrace");
        let receipt = site.receipt;
        let bog = receipt.bog;
        eprintln!("Deep bog receipt: {bog:#?}");
        assert_eq!(receipt.puddle_count, 4);
        assert!(receipt.max_puddle_depth_m < 0.23);
        assert!(bog.standing_water_m3 > 7.5);
        assert!((bog.standing_water_m3 - bog.standing_water_seed_m3).abs() < 0.0001);
        assert!((0.60..0.82).contains(&bog.water_max_m));
        assert!((0.30..0.42).contains(&bog.saturated_substrate_max_m));
        assert!((0.95..1.15).contains(&bog.total_depth_max_m));
        assert!(bog.continuous_deep_wheel_length_m >= 7.50);
        assert!(bog.continuous_meter_total_length_m >= 3.50);
        assert!((0.28..0.50).contains(&bog.shelf_wheel_free_water_peak_m));
        for i in 0..=(receipt.route_length_m / 0.125) as usize {
            let station = i as f32 * 0.125;
            for side in -16..=16 {
                let p =
                    position_at(station, side as f32 * 0.125).expect("sample along the terrace");
                let p = Vec2::new(p.x, p.z);
                if site.bog.depth_at(p).unwrap_or(0.0) > 0.012 {
                    assert!(
                        site.pools
                            .iter()
                            .all(|pool| pool.depth_at(p).unwrap_or(0.0) <= 0.012),
                        "bog and separate pond overlap at station {station:.2}"
                    );
                }
            }
        }
        let mut submerged_shelf_samples = 0;
        for i in 0..=(bog.continuous_deep_wheel_length_m / 0.125) as usize {
            let station = bog.continuous_deep_wheel_start_station_m + i as f32 * 0.125;
            let p = position_at(station, -0.871).expect("deep bog wheel support");
            let xz = Vec2::new(p.x, p.z);
            let water = water_surface(xz).expect("standing water on deep tire support");
            let wheel = wheel_surface(xz).expect("same support serves tire response");
            assert!(water.bog && water.velocity.is_finite());
            assert_eq!(wheel.bog_water_depth_m, water.depth_m);
            assert!(wheel.bog_water_depth_m >= bog.continuous_depth_threshold_m);
            assert!(
                wheel.bog_water_depth_m + wheel.saturated_substrate_m
                    >= bog.continuous_total_threshold_m - 0.0002
            );
            assert!((water.height_m - water.depth_m - wheel.height_m).abs() < 0.04);
            let shelf = position_at(station, 0.871).expect("continuous supportive shelf");
            let shelf_depth = site
                .bog
                .depth_at(Vec2::new(shelf.x, shelf.z))
                .unwrap_or(0.0);
            submerged_shelf_samples += usize::from(shelf_depth > 0.20);
        }
        assert!(submerged_shelf_samples as f32 * 0.125 >= 5.5);
    }

    #[test]
    fn mud_trail_support_is_the_rendered_surface_and_meets_native_terrain() {
        let site = SITE.as_ref().expect("cooked mud trail");
        let mut checked = 0;
        let native = site.road.surface_mesh();
        for triangle in native.triangle_indices.chunks_exact(3).step_by(97) {
            let point = [triangle[0], triangle[1], triangle[2]]
                .map(|i| Vec3::from_array(native.positions_m[i as usize]))
                .into_iter()
                .sum::<Vec3>()
                / 3.0;
            let height =
                support_height(Vec2::new(point.x, point.z)).expect("triangle lies on support");
            assert!(
                (height - point.y).abs() < 0.001,
                "{point} query height {height}"
            );
            checked += 1;
        }
        assert!(checked > 500);
        for i in 0..=88 {
            for x in [MIN.x, MAX.x] {
                let p = Vec2::new(x, MIN.y + i as f32 * 0.5);
                assert!(
                    (support_height(p).unwrap() - ground::terrain_height(p.x, p.y)).abs() < 1e-5
                );
            }
        }
        for i in 0..=43 {
            for z in [MIN.y, MAX.y] {
                let p = Vec2::new(MIN.x + i as f32 * 0.5, z);
                assert!(
                    (support_height(p).unwrap() - ground::terrain_height(p.x, p.y)).abs() < 1e-5
                );
            }
        }
    }

    #[test]
    fn timber_cut_keeps_the_travel_lane_and_breaks_up_the_lower_bank() {
        let site = SITE.as_ref().expect("cooked mud trail");
        let line = &site.road.centerlines[0];
        let mut exposed = 0;
        let mut gullies = 0;
        for station in 12..=28 {
            let (track, _) = xz_at(line, station as f32, -1.8).unwrap();
            assert_eq!(ground::timber_cut_weathering(track, 1.8), (0.0, 0.0));
            let (bank, _) = xz_at(line, station as f32, -3.9).unwrap();
            let (relief, bedrock) = ground::timber_cut_weathering(bank, 3.9);
            exposed += usize::from(bedrock > 0.40);
            gullies += usize::from(relief < -0.18);
        }
        assert!(
            exposed >= 9 && gullies >= 4,
            "{exposed} exposures, {gullies} cuts"
        );
    }

    #[test]
    fn mud_trail_material_continuously_rejoins_native_forest_floor() {
        let site = SITE.as_ref().expect("cooked mud trail");
        let mesh = site.ground_mesh();
        let mut partial_weights = 0;
        let mut perimeter = 0;
        for vertex in &mesh.vertices {
            let [x, _, z] = vertex.position;
            let p = Vec2::new(x, z);
            let fade = vertex.hinge[0];
            assert_eq!(vertex.surface, SOIL);
            assert!((0.0..=1.0).contains(&fade));
            if (p - MIN).min(MAX - p).min_element() <= 0.49 {
                assert_eq!(fade, 1.0, "native soil at {p}");
                let native = ground::surface_vertex(p.x, p.y);
                assert_eq!(
                    vertex.hinge[2], native.hinge[0],
                    "bedrock exposure seam at {p}"
                );
                for (channel, expected) in native.color.into_iter().enumerate() {
                    let encoded = ((vertex.hinge_axis >> (channel * 10)) & 1023) as f32 / 1023.0;
                    assert!((encoded - expected).abs() < 0.0005);
                }
                perimeter += 1;
            }
            partial_weights += usize::from((0.18..=0.82).contains(&fade));
        }
        let max_change = mesh
            .indices
            .chunks_exact(3)
            .map(|tri| {
                let weights = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[i as usize].hinge[0]);
                weights.into_iter().fold(0.0_f32, f32::max)
                    - weights.into_iter().fold(1.0_f32, f32::min)
            })
            .fold(0.0_f32, f32::max);
        assert!(
            max_change < 0.78,
            "abrupt native ground transition: {max_change}"
        );
        assert!(perimeter > 200 && partial_weights > 600);
    }

    #[test]
    fn mud_trail_wheel_response_uses_the_worn_causal_field() {
        let mut wettest = 0.0_f32;
        let mut deepest_rut = 0.0_f32;
        let mut tire_mu = [f32::INFINITY, 0.0_f32];
        let length = route_length().unwrap();
        for i in 1..((length - 1.0) * 6.0) as usize {
            for side in [-1.0, 1.0] {
                let p = position_at(i as f32 / 6.0, side * WHEEL_OFFSET).unwrap();
                let contact = wheel_surface(Vec2::new(p.x, p.z)).unwrap();
                assert_eq!(contact.height_m, p.y);
                assert!(contact.normal.is_normalized());
                assert!((0.0..=1.0).contains(&contact.wetness));
                assert!((0.0..=1.0).contains(&contact.compaction));
                wettest = wettest.max(contact.water_depth_m);
                deepest_rut = deepest_rut.max(contact.rut_m);
                tire_mu[0] = tire_mu[0].min(contact.friction);
                tire_mu[1] = tire_mu[1].max(contact.friction);
            }
        }
        assert!(deepest_rut > 0.03 && wettest > 0.025);
        assert!(
            tire_mu[0] > 0.08 && tire_mu[1] - tire_mu[0] > 0.025,
            "{tire_mu:?}"
        );
    }

    #[test]
    fn mud_trail_live_contact_splats_drape_over_worn_support() {
        let site = SITE.as_ref().expect("cooked mud trail");
        let line = &site.road.centerlines[0];
        let (xz, contact_tangent, side) = (1..(line.total_length * 8.0) as usize)
            .flat_map(|i| [-1.0, 1.0].map(move |side| (i as f32 / 8.0, side)))
            .filter_map(|(station, side)| {
                let (p, tangent) = xz_at(line, station, side * WHEEL_OFFSET)?;
                Some((p, tangent, side, wheel_surface(p)?.water_depth_m))
            })
            .max_by(|a, b| a.3.total_cmp(&b.3))
            .map(|(p, tangent, side, _)| (p, tangent, side))
            .expect("wet road contact");
        let splash = contact_splats(xz, contact_tangent, side, 92.0, 27);
        splash.validate().expect("wheel splat geometry");
        assert!(splash.vertices.len() <= 45);
        assert!(
            contact_splats(xz, contact_tangent, side, 0.0, 27)
                .vertices
                .is_empty()
        );
        for vertex in &splash.vertices {
            let [x, y, z] = vertex.position;
            let height = support_height(Vec2::new(x, z)).unwrap();
            assert!((y - height - 0.005).abs() < 1e-5);
            assert_eq!(vertex.surface, SPLAT);
            assert!(
                vertex
                    .color
                    .iter()
                    .all(|&channel| (0.0..=1.0).contains(&channel))
            );
        }
    }
}
