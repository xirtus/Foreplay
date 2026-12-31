// SPDX-License-Identifier: MPL-2.0
//! Pure-math procedural world generator for Fernbank Island.
//!
//! Provides deterministic analytical + FBM terrain heightfields, finite-difference
//! normals, spline networks (coastal perimeter road, east cliff switchbacks,
//! NW cobbled ramp, south river gorge, full-ring underwater glass tunnel & spur),
//! dry-zone SDF masks, unified fluid sampling, and diegetic zone queries.

#![allow(dead_code)]

use std::f32::consts::{PI, TAU};

use bevy_math::{Vec2, Vec3};
use foreplay_terrain::{
    HeightField,
    roads::{
        crossing::{CrossingSupport, RoadCrossingSpan},
        support::triangle_height,
    },
};
use neptune::ShallowWaterGrid;
use std::sync::{Arc, OnceLock};

use super::ford::{ALPINE_WATER_RADIUS_M, AlpineFord, alpine_sample, bake_alpine_water};
use super::habitat_trail::HabitatTrail;
use super::paved_causeway::PavedCauseway;

pub const ROAD_RIBBON_LIFT_M: f32 = 0.14;
pub const COASTAL_ROAD_HALF_WIDTH_M: f32 = 4.5;
pub(super) const TERRAIN_NORMAL_RADIUS_M: f32 = 0.65;

use super::types::{
    ALPINE_LAKE_POS, BUNKER_DOOR_POS, FluidSample, HARBOR_VILLAGE_POS, ISLAND_RADIUS_M,
    LOOKOUT_SPIRE_POS, MAT_ASPHALT_ROAD, MAT_BASALT_CLIFF, MAT_COBBLESTONE, MAT_GRASS_MOSS,
    MAT_SAND, OBS_DOME_SE_POS, OBS_DOME_SW_POS, OLD_TOWN_POS, PLATEAU_HEIGHT_M, PLUNGE_POOL_POS,
    SDF_CAVE_POS, SEA_LEVEL_M, SURF_COVE_POS, TUNNEL_RADIUS_M, TUNNEL_RING_RADIUS_M,
    TUNNEL_RING_Y_M,
};

/// Procedural mathematical representation of Fernbank Island.
#[derive(Clone, Debug)]
pub struct IslandWorld {
    pub seed: u64,
    noise_offset: Vec2,
    road_spline: Vec<Vec3>,
    river_mouth_deck: Vec<RoadCrossingSpan>,
    alpine_water: OnceLock<ShallowWaterGrid>,
    alpine_ford: OnceLock<Option<AlpineFord>>,
    switchback_spline: Vec<Vec3>,
    nw_ramp_spline: Vec<Vec3>,
    tunnel_ring_spline: Vec<Vec3>,
    tunnel_spur_spline: Vec<Vec3>,
    river_spline: Vec<Vec3>,
    terrain_delta: Option<Arc<HeightField>>,
    pub(super) habitat_trail: Option<Arc<HabitatTrail>>,
    pub(super) paved: Option<Arc<PavedCauseway>>,
}

impl IslandWorld {
    /// Construct the deterministic Fernbank Island world from `seed`.
    /// Alias for [`Self::new`] for reusable library callers.
    #[must_use]
    pub fn generate(seed: u64) -> Self {
        Self::new(seed)
    }

    pub fn new(seed: u64) -> Self {
        let h1 = hash_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
        let h2 = hash_u64(seed ^ 0xBF58_476D_1CE4_E5B9);
        let noise_offset = Vec2::new(
            ((h1 & 0xFFFF) as f32 / 65535.0) * 80.0 - 40.0,
            ((h2 & 0xFFFF) as f32 / 65535.0) * 80.0 - 40.0,
        );

        let river_spline = build_river_spline();
        let road_spline = build_coastal_road_spline();
        let river_mouth_deck = road_spline
            .iter()
            .copied()
            .zip(road_spline.iter().copied().cycle().skip(1))
            .filter(|(a, b)| {
                let middle = (*a + *b) * 0.5;
                middle.z < -172.0 && (middle.x + 18.0).abs() <= 27.0
            })
            .filter_map(|(a, b)| {
                let lift = Vec3::Y * ROAD_RIBBON_LIFT_M;
                RoadCrossingSpan::new(a + lift, b + lift, COASTAL_ROAD_HALF_WIDTH_M).ok()
            })
            .collect();
        let switchback_spline = build_switchback_spline();
        let nw_ramp_spline = build_nw_ramp_spline();
        let tunnel_ring_spline = build_tunnel_ring_spline();
        let tunnel_spur_spline = build_tunnel_spur_spline();

        Self {
            seed,
            noise_offset,
            road_spline,
            river_mouth_deck,
            alpine_water: OnceLock::new(),
            alpine_ford: OnceLock::new(),
            switchback_spline,
            nw_ramp_spline,
            tunnel_ring_spline,
            tunnel_spur_spline,
            river_spline,
            terrain_delta: None,
            habitat_trail: None,
            paved: None,
        }
    }

    pub(super) fn with_paved_causeway(mut self) -> Result<Self, String> {
        self.paved = Some(Arc::new(PavedCauseway::cook(&self)?));
        Ok(self)
    }

    pub(super) fn with_habitat_trail(mut self) -> Result<Self, String> {
        if self.habitat_trail.is_none() {
            self.habitat_trail = Some(Arc::new(HabitatTrail::cook(&self)?));
        }
        Ok(self)
    }

    pub(super) fn on_habitat_trail(&self, point: Vec2, clearance: f32) -> bool {
        self.habitat_trail
            .as_ref()
            .is_some_and(|trail| trail.contains(point, clearance))
    }

    pub(super) fn with_terrain_delta(mut self, delta: HeightField) -> Self {
        self.terrain_delta = Some(Arc::new(delta));
        self
    }

    pub(super) fn terrain_delta_bounds(&self) -> Option<(Vec2, Vec2)> {
        self.terrain_delta
            .as_ref()
            .map(|delta| (delta.bounds_min, delta.bounds_max()))
    }

    /// Closed coastal perimeter highway spline (`R ≈ 185..205 m`, `y ≈ 4.5..6.0 m`).
    pub fn road_spline(&self) -> &[Vec3] {
        &self.road_spline
    }

    /// The same grade as the coastal ribbon at the south river mouth. Ground
    /// and water ownership below the bridge remain with their original queries.
    pub fn river_bridge_support_below(&self, point: Vec3) -> Option<CrossingSupport> {
        self.river_mouth_deck
            .iter()
            .filter_map(|span| span.deck_support_below(point))
            .max_by(|a, b| a.height_m.total_cmp(&b.height_m))
    }

    pub fn raycast_river_bridge(&self, from: Vec3, to: Vec3) -> Option<(f32, CrossingSupport)> {
        self.river_mouth_deck
            .iter()
            .filter_map(|span| span.raycast_deck(from, to))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    pub(super) fn alpine_ford(&self) -> Option<&AlpineFord> {
        self.alpine_ford
            .get_or_init(|| AlpineFord::prepare(self))
            .as_ref()
    }

    pub(super) fn alpine_neptune(&self) -> &ShallowWaterGrid {
        self.alpine_water.get_or_init(|| bake_alpine_water(self))
    }

    pub(super) fn alpine_water_sample(&self, p: Vec2) -> Option<FluidSample> {
        alpine_sample(self.alpine_neptune(), p, self.terrain_height(p.x, p.y))
    }

    /// East cliffside S-curve switchbacks climbing from `(165, 5, -45)` to `(110, 40.5, 52)`.
    pub fn switchback_spline(&self) -> &[Vec3] {
        &self.switchback_spline
    }

    /// NW cobbled ramp descending from Old Town gate `(-64, 38, 24)` to SW coastal highway `(-78, 5, -68)`.
    pub fn nw_ramp_spline(&self) -> &[Vec3] {
        &self.nw_ramp_spline
    }

    /// Closed circular ring spline for the submerged underwater glass tunnel (`R = 272 m`, `y = -7.5 m`).
    pub fn tunnel_ring_spline(&self) -> &[Vec3] {
        &self.tunnel_ring_spline
    }

    /// South tunnel spur connecting the underwater ring into the subterranean cliff base.
    pub fn tunnel_spur_spline(&self) -> &[Vec3] {
        &self.tunnel_spur_spline
    }

    /// Winding river gorge spline from Plunge Pool `(0, -32)` to South River Mouth `(-18, -195)`.
    pub fn river_spline(&self) -> &[Vec3] {
        &self.river_spline
    }

    /// Organic coastline radius at polar angle `angle` (`atan2(z, x)`).
    pub fn coast_radius_at(&self, angle: f32) -> f32 {
        let mut r = ISLAND_RADIUS_M - 6.0
            + 9.5 * (angle * 2.0 + 0.4).sin()
            + 6.0 * (angle * 3.0 - 0.8).cos()
            + 4.5 * (angle * 5.0 + 1.2).sin()
            + 2.5 * (angle * 7.0 - 0.3).cos();

        // SW Surf Cove sandy bay indentation around (-118, -148) -> angle ≈ -2.245 rad, r ≈ 189 m
        let surf_angle = SURF_COVE_POS.z.atan2(SURF_COVE_POS.x);
        let d_surf = wrap_angle_diff(angle, surf_angle);
        r -= 44.0 * (-((d_surf / 0.34).powi(2))).exp();

        // SE Harbor Bay indentation around (96, -112) -> angle ≈ -0.862 rad
        let harbor_angle = HARBOR_VILLAGE_POS.z.atan2(HARBOR_VILLAGE_POS.x);
        let d_harbor = wrap_angle_diff(angle, harbor_angle);
        r -= 48.0 * (-((d_harbor / 0.32).powi(2))).exp();

        // Gentle North Beach cove around angle = +PI/2
        let d_north = wrap_angle_diff(angle, PI * 0.5);
        r -= 14.0 * (-((d_north / 0.38).powi(2))).exp();

        r.clamp(172.0, 246.0)
    }

    /// Mid-island Great Basalt Cliff bisector z-coordinate as a function of x.
    pub fn cliff_line_z(&self, x: f32) -> f32 {
        4.0 + 4.5 * (x * 0.024).sin() + 2.5 * (x * 0.055 + 0.4).cos()
    }

    /// Analytical + FBM terrain height (meters, Y-up, sea level = 0.0).
    pub fn terrain_height(&self, x: f32, z: f32) -> f32 {
        let base = self.terrain_height_impl(x, z, true);
        let offset = self.terrain_weathering_offset(x, z);
        let ground = if offset == 0.0 { base } else { base + offset };
        self.habitat_trail
            .as_ref()
            .map_or(ground, |trail| trail.support(Vec2::new(x, z), ground))
    }

    pub(super) fn terrain_weathering_offset(&self, x: f32, z: f32) -> f32 {
        let Some(delta) = &self.terrain_delta else {
            return 0.0;
        };
        let p = Vec2::new(x, z);
        if !p.cmpge(delta.bounds_min).all() || !p.cmple(delta.bounds_max()).all() {
            return 0.0;
        }
        let grid = (p - delta.bounds_min) / delta.cell_size;
        let col = (grid.x as usize).min(delta.width as usize - 2);
        let row = (grid.y as usize).min(delta.height as usize - 2);
        let stride = delta.width as usize;
        let a = row * stride + col;
        triangle_height(
            [
                delta.data[a],
                delta.data[a + 1],
                delta.data[a + stride],
                delta.data[a + stride + 1],
            ],
            (grid.x - col as f32).clamp(0.0, 1.0),
            (grid.y - row as f32).clamp(0.0, 1.0),
        )
    }

    fn terrain_height_impl(&self, x: f32, z: f32, escarpment: bool) -> f32 {
        let p = Vec2::new(x, z);
        let r = p.length();
        let angle = z.atan2(x);
        let coast_r = self.coast_radius_at(angle);

        // Domain-warped 5-octave FBM + ridged volcanic crag noise
        let warp_p = p * 0.013 + self.noise_offset * 0.05;
        let warp = Vec2::new(
            fbm2(warp_p + Vec2::new(11.3, 4.7), 3),
            fbm2(warp_p + Vec2::new(-7.1, 19.4), 3),
        ) * 14.0;
        let p_warped = p + warp;

        let n_macro = fbm2(p_warped * 0.011 + self.noise_offset * 0.05, 5);
        let n_hills = fbm2(p_warped * 0.025 - self.noise_offset * 0.04, 5);
        let n_detail = fbm2(p * 0.052 - self.noise_offset * 0.07, 3);
        let n_ridge = ridged_fbm2(p_warped * 0.032 + self.noise_offset * 0.06, 4);
        let n_fissure = ridged_fbm2(p * 0.085 - self.noise_offset * 0.09, 3);

        // 1. Base island mask & seabed shelf
        // Smoothly shelves from island coast (0 m) down to -13.8 m seabed outside coast_r + 24 m.
        // Ensures R = 272 m underwater tunnel ring (bottom at -11.7 m) sits cleanly above seabed (-13.5 m).
        let dist_from_coast = coast_r - r; // positive inland, negative offshore
        let seabed_y = -13.6 + 0.45 * n_macro + 0.20 * n_detail;

        if dist_from_coast < -36.0 {
            return seabed_y;
        }

        // Gentle rolling coastal hills & grassy hummocks (±2.2 m natural undulation) across south plains
        let inland_t = smoothstep(-4.0, 38.0, dist_from_coast);
        let hummocks = (2.2 * n_hills + 1.35 * n_macro + 0.55 * n_detail) * inland_t;

        // Craggy volcanic ledges along outer coastal headlands (attenuated in sandy bays)
        let headland_band =
            smoothstep(-2.0, 12.0, dist_from_coast) * smoothstep(38.0, 14.0, dist_from_coast);
        let headland_prominence = smoothstep(208.0, 232.0, coast_r);
        let headland_crags =
            headland_band * headland_prominence * (n_ridge * 3.4 + n_fissure * 1.0);

        let coastal_hills = 2.5 + 3.6 * inland_t + hummocks + headland_crags;

        // Beach transition from seabed (-13.6 m) through surf zone (0 m) to inland
        let sea_to_land = smoothstep(-28.0, 4.0, dist_from_coast);
        let mut h = lerp(seabed_y, coastal_hills, sea_to_land);

        // Flatten SW Surf Cove & SE Harbor shoreline gently into sandy beaches
        let surf_dist = p.distance(Vec2::new(SURF_COVE_POS.x, SURF_COVE_POS.z));
        if surf_dist < 42.0 {
            let w = smoothstep(42.0, 10.0, surf_dist);
            let beach_target = lerp(-2.5, 2.2, smoothstep(-14.0, 14.0, dist_from_coast));
            h = lerp(h, beach_target, w * 0.65);
        }

        // Flatten SE Harbor Village terrace around (96, -112) at y ≈ 2.65 m
        let harbor_dist = p.distance(Vec2::new(HARBOR_VILLAGE_POS.x, HARBOR_VILLAGE_POS.z));
        if harbor_dist < 38.0 {
            let w = smoothstep(38.0, 14.0, harbor_dist);
            let harbor_target = if dist_from_coast > 4.0 { 2.65 } else { h };
            h = lerp(h, harbor_target, w * 0.88);
        }

        // 2. Mid-Island Great Basalt Cliff & +40 m North Highland Plateau
        // Rises steeply north of cliff_line_z(x) (~z = 4.0) and stays inside the coastal highway bench (r < 176 m).
        let cliff_z = self.cliff_line_z(x);
        // Subtle organic crag modulation on the cliff bisector (attenuated around waterfall lip)
        let wf_zone_clear = 1.0
            - smoothstep(26.0, 14.0, x.abs())
                * smoothstep(-26.0, -8.0, z)
                * smoothstep(20.0, 6.0, z);
        let cliff_z_craggy =
            cliff_z + ((n_ridge - 0.5) * 3.2 + (n_fissure - 0.5) * 1.1) * wf_zone_clear;
        let north_rise = smoothstep(cliff_z_craggy - 10.0, cliff_z_craggy + 10.0, z);
        // Drop back down toward the northern coastal perimeter road bench (r ~ 172..184 m)
        let plateau_rim_r = (coast_r - 48.0).clamp(152.0, 178.0);
        let plateau_radial = smoothstep(plateau_rim_r + 12.0, plateau_rim_r - 12.0, r);
        let plateau_mask = north_rise * plateau_radial;

        let spire_dist = p.distance(Vec2::new(LOOKOUT_SPIRE_POS.x, LOOKOUT_SPIRE_POS.z));
        let town_dist = p.distance(Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z));
        let lake_dist = p.distance(Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z));

        if plateau_mask > 0.0001 {
            // Natural rolling highland knolls around the Alpine Lake & NE Lookout
            let lake_rim_knoll =
                smoothstep(24.0, 42.0, lake_dist) * smoothstep(78.0, 48.0, lake_dist);
            let spire_rim_knoll =
                smoothstep(14.0, 32.0, spire_dist) * smoothstep(68.0, 38.0, spire_dist);
            let knoll_boost =
                (lake_rim_knoll * 2.2 + spire_rim_knoll * 2.6) * (0.35 + 0.65 * n_ridge);

            let plateau_undulation = 1.75 * n_macro
                + 1.35 * n_hills
                + 0.50 * n_detail
                + (n_ridge - 0.45) * 1.2
                + knoll_boost;
            let plateau_y = PLATEAU_HEIGHT_M + plateau_undulation;
            h = lerp(h, plateau_y, plateau_mask);

            // Rugged, craggy volcanic basalt ledges & fissures along the Great Basalt Cliff & rim
            let cliff_face_band = (4.0 * north_rise * (1.0 - north_rise)) * plateau_radial;
            let rim_face_band = (4.0 * plateau_radial * (1.0 - plateau_radial)) * north_rise;
            let any_cliff_band = cliff_face_band.max(rim_face_band * 0.72);
            if any_cliff_band > 0.001 {
                let bunker_clear = smoothstep(
                    10.0,
                    22.0,
                    p.distance(Vec2::new(BUNKER_DOOR_POS.x, BUNKER_DOOR_POS.z)),
                );
                let strata = (north_rise * PI * 5.0).sin() * 0.85;
                let crags = (n_ridge - 0.35) * 4.8 + (n_fissure - 0.5) * 1.9 + strata;
                h += any_cliff_band * crags * wf_zone_clear * bunker_clear;
            }

            // NE Lookout & Weather Spire scenic knoll around (108, 74) peaking at 44.0 m
            if spire_dist < 36.0 {
                let knoll = smoothstep(36.0, 6.0, spire_dist);
                h = lerp(h, LOOKOUT_SPIRE_POS.y, knoll * 0.92);
            }

            // NW Plateau Terrace flattened around OLD_TOWN_POS (-96, 62) at y ≈ 40.5 m
            if town_dist < 54.0 {
                let terrace = smoothstep(54.0, 34.0, town_dist);
                h = lerp(h, 40.5, terrace * plateau_mask);
            }

            // Alpine Source Lake basin around (0, 58) dropping to y = 35.0 m (water at 39.2 m)
            if lake_dist < 38.0 {
                let basin = smoothstep(38.0, 14.0, lake_dist);
                let lake_bed = 35.0 + 0.5 * n_detail;
                h = lerp(h, lake_bed, basin);
            }

            // Outlet stream channel from Alpine Lake (0, 34) to Waterfall Lip (0, 8)
            if z > 4.0 && z < 46.0 && x.abs() < 24.0 {
                let along = smoothstep(4.0, 12.0, z) * smoothstep(46.0, 34.0, z);
                // Three waterfall spill notches at x = -12, 0, +12 near the lip
                let main_ch = smoothstep(14.0, 2.5, x.abs());
                let left_ch = smoothstep(7.0, 1.5, (x + 12.0).abs());
                let right_ch = smoothstep(7.0, 1.5, (x - 12.0).abs());
                let ch = main_ch.max(left_ch * 0.85).max(right_ch * 0.85);
                h = lerp(h, 38.2, along * ch * 0.85);
            }
        }

        // 3. Recessed flat apron right in front of Cliff Blast Door at BUNKER_DOOR_POS (38, 3.5, -14)
        let bunker_front = p.distance(Vec2::new(BUNKER_DOOR_POS.x, BUNKER_DOOR_POS.z - 5.0));
        if bunker_front < 16.0 {
            let w = smoothstep(16.0, 6.0, bunker_front);
            h = lerp(h, BUNKER_DOOR_POS.y, w * 0.88);
        }

        // 4. Plunge Pool at (0, -32) & Carved River Gorge winding to (-18, -195)
        let pool_dist = p.distance(Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z));
        if pool_dist < 28.0 {
            let basin = smoothstep(28.0, 10.0, pool_dist);
            let pool_bed = -2.2 + 0.35 * n_detail;
            h = lerp(h, pool_bed, basin);
        }

        let (river_dist, river_t, _) = closest_point_on_polyline_xz(&self.river_spline, p);
        // Subtle natural rocky riverbank ledges flanking the carved river gorge
        if river_dist > 11.5 && river_dist < 25.0 && z < -36.0 && z > -172.0 {
            let bank_band = smoothstep(11.5, 16.5, river_dist) * smoothstep(25.0, 18.0, river_dist);
            let bank_ledge =
                bank_band * (0.65 + 1.15 * n_ridge) * smoothstep(26.0, 38.0, pool_dist);
            h += bank_ledge;
        }
        if river_dist < 17.5 {
            let gorge = smoothstep(17.5, 6.0, river_dist);
            let bed_y = lerp(-1.8, -2.4, river_t) + 0.25 * n_detail;
            h = h.min(lerp(h, bed_y, gorge));
        }

        // 5. Road Carving: Coastal Perimeter Highway, East Cliff Switchbacks, NW Cobbled Ramp
        // Smoothly attenuates surrounding micro-relief so all roads stay crisp and driveable.
        // Coastal highway (skip bed-raising directly inside the south river mouth bridge span)
        let (road_dist, _, road_pt) = closest_point_on_closed_polyline_xz(&self.road_spline, p);
        let in_river_bridge_span = z < -165.0 && (x + 18.0).abs() < 20.0 && river_dist < 13.0;
        if road_dist < 15.5 && !in_river_bridge_span {
            let w = smoothstep(15.5, 5.2, road_dist);
            h = lerp(h, road_pt.y - 0.12, w);
        }

        // East Cliffside S-Curve Switchbacks
        let (sw_dist, _, sw_pt) = closest_point_on_polyline_xz(&self.switchback_spline, p);
        if sw_dist < 14.5 {
            let w = smoothstep(14.5, 4.8, sw_dist);
            h = lerp(h, sw_pt.y - 0.12, w);
        }

        // NW Cobbled Ramp
        let (ramp_dist, _, ramp_pt) = closest_point_on_polyline_xz(&self.nw_ramp_spline, p);
        if ramp_dist < 12.5 {
            let w = smoothstep(12.5, 4.2, ramp_dist);
            h = lerp(h, ramp_pt.y - 0.10, w);
        }

        // Dry basalt joints form overlapping faces and interrupted benches. The protected
        // footprints keep the authored drainage, shoreline, roads and their approaches intact.
        let cliff_offset = z - cliff_z_craggy;
        if escarpment && x.abs() > 30.0 && cliff_offset.abs() < 23.0 && dist_from_coast > 38.0 {
            let dry = smoothstep(30.0, 43.0, x.abs())
                * smoothstep(25.0, 38.0, river_dist)
                * smoothstep(29.0, 42.0, pool_dist)
                * smoothstep(40.0, 54.0, lake_dist)
                * smoothstep(22.0, 32.0, bunker_front)
                * smoothstep(52.0, 63.0, town_dist)
                * smoothstep(36.0, 49.0, spire_dist);
            let access_clearance = smoothstep(15.5, 26.0, road_dist)
                * smoothstep(14.5, 24.0, sw_dist)
                * smoothstep(12.5, 22.0, ramp_dist);
            if dry * access_clearance > 0.0 {
                let columns = p_warped * Vec2::new(0.137, 0.029);
                let joints = ridged_fbm2(columns + self.noise_offset * 0.03, 3);
                let stagger = (n_hills - 0.5) * 7.0 + (joints - 0.45) * 3.2;
                let lower_face = smoothstep(-11.0 + stagger, -3.7 + stagger, cliff_offset);
                let upper_riser = stagger * 0.45 + (n_fissure - 0.4) * 4.8;
                let upper_face = smoothstep(0.7 + upper_riser, 11.8 + upper_riser, cliff_offset);
                let lower_height = 0.33 + 0.30 * n_ridge;
                let stepped_rise = lerp(upper_face, lower_face, lower_height);
                let face = (4.0 * north_rise * (1.0 - north_rise)).clamp(0.0, 1.0);
                let crest =
                    smoothstep(4.0, 11.0, cliff_offset) * smoothstep(23.0, 14.0, cliff_offset);
                let relief = (stepped_rise - north_rise) * 25.0
                    + (joints - 0.48) * face * 3.6
                    + (n_ridge - 0.42) * crest * 3.9;
                // Cross-bedded shelves are broken by joint gullies, with talus spreading below.
                // The detail is part of the habitat view; it stays off the immutable survey.
                let bedding = if self.habitat_trail.is_some() {
                    let phase =
                        (cliff_offset * 0.22 + 1.4 * n_hills + 0.48 * joints).rem_euclid(1.0);
                    let shelf = (smoothstep(0.12, 0.35, phase) - smoothstep(0.58, 0.92, phase))
                        * smoothstep(0.30, 0.68, n_hills)
                        * face
                        * 2.7;
                    let chute =
                        smoothstep(0.53, 0.81, joints) * smoothstep(0.35, 0.78, n_fissure) * face;
                    let talus = smoothstep(-21.0, -13.0, cliff_offset)
                        * smoothstep(-2.0, -10.0, cliff_offset)
                        * smoothstep(0.29, 0.78, n_ridge);
                    shelf - 2.55 * chute + 2.2 * talus
                } else {
                    0.0
                };
                h += (relief + bedding)
                    * dry
                    * access_clearance
                    * plateau_radial
                    * smoothstep(38.0, 58.0, dist_from_coast);
            }
        }

        // Guarantee seabed clearance beneath the full-ring underwater tunnel (R = 272 m)
        let tunnel_ring_radial_err = (r - TUNNEL_RING_RADIUS_M).abs();
        if tunnel_ring_radial_err < 20.0 {
            let clear = smoothstep(20.0, 8.0, tunnel_ring_radial_err);
            let max_seabed = TUNNEL_RING_Y_M - TUNNEL_RADIUS_M - 1.2; // -12.9 m
            h = lerp(h, h.min(max_seabed), clear);
        }

        h
    }

    /// Finite-difference analytical terrain surface normal.
    pub fn terrain_normal(&self, x: f32, z: f32) -> Vec3 {
        self.terrain_normal_impl(x, z, true)
    }

    /// The original terrain support keeps the established vegetation scatter sequence stable.
    pub(super) fn flora_placement_support(&self, x: f32, z: f32) -> (f32, Vec3) {
        (
            self.terrain_height_impl(x, z, false),
            self.terrain_normal_impl(x, z, false),
        )
    }

    fn terrain_normal_impl(&self, x: f32, z: f32, escarpment: bool) -> Vec3 {
        let eps = TERRAIN_NORMAL_RADIUS_M;
        let height = |x, z| {
            if escarpment {
                self.terrain_height(x, z)
            } else {
                self.terrain_height_impl(x, z, false)
            }
        };
        let h_l = height(x - eps, z);
        let h_r = height(x + eps, z);
        let h_d = height(x, z - eps);
        let h_u = height(x, z + eps);
        Vec3::new(h_l - h_r, 2.0 * eps, h_d - h_u).normalize_or_zero()
    }

    /// Returns `true` if `(x, z)` lies on the coastal highway, east switchbacks, or NW cobbled ramp.
    pub fn is_on_road(&self, x: f32, z: f32) -> bool {
        let p = Vec2::new(x, z);
        if self.alpine_ford().is_some_and(|ford| ford.contains(p)) {
            return true;
        }
        let (d_road, _, _) = closest_point_on_closed_polyline_xz(&self.road_spline, p);
        if d_road <= 4.8 {
            return true;
        }
        let (d_sw, _, _) = closest_point_on_polyline_xz(&self.switchback_spline, p);
        if d_sw <= 4.5 {
            return true;
        }
        let (d_ramp, _, _) = closest_point_on_polyline_xz(&self.nw_ramp_spline, p);
        d_ramp <= 3.8
    }

    /// Returns the terrain surface material ID at `(x, z)`.
    pub fn surface_material(&self, x: f32, z: f32) -> u32 {
        self.surface_material_at(x, z, || {
            (self.terrain_height(x, z), self.terrain_normal(x, z))
        })
    }

    pub(super) fn surface_material_at(
        &self,
        x: f32,
        z: f32,
        sample: impl FnOnce() -> (f32, Vec3),
    ) -> u32 {
        let p = Vec2::new(x, z);
        if self.alpine_ford().is_some_and(|ford| ford.contains(p)) {
            return MAT_SAND;
        }

        // NW cobbled ramp or Old Town cobblestone plaza
        let (d_ramp, _, _) = closest_point_on_polyline_xz(&self.nw_ramp_spline, p);
        if d_ramp <= 3.8 {
            return MAT_COBBLESTONE;
        }
        let town_dist = p.distance(Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z));
        if town_dist <= 36.0 {
            return MAT_COBBLESTONE;
        }

        // Asphalt roads (coastal highway + east cliff switchbacks)
        let (d_road, _, _) = closest_point_on_closed_polyline_xz(&self.road_spline, p);
        if d_road <= 4.8 {
            return MAT_ASPHALT_ROAD;
        }
        let (d_sw, _, _) = closest_point_on_polyline_xz(&self.switchback_spline, p);
        if d_sw <= 4.5 {
            return MAT_ASPHALT_ROAD;
        }

        let (h, n) = sample();

        // Steep cliff faces -> basalt
        if n.y < 0.74 {
            return MAT_BASALT_CLIFF;
        }

        // Beaches, seabed, and river/plunge-pool shore -> sand
        if h < 2.2 {
            return MAT_SAND;
        }

        MAT_GRASS_MOSS
    }

    /// Procedural SDF dry-zone mask for the full-ring underwater glass tunnel,
    /// SW/SE observation domes, and the south tunnel spur.
    pub fn is_inside_dry_tunnel(&self, pos: Vec3) -> bool {
        // 1. Full circular underwater glass tunnel ring (R = 272 m, y = -7.5 m)
        let radial = Vec2::new(pos.x, pos.z).length();
        let ring_tube_dist =
            Vec2::new(radial - TUNNEL_RING_RADIUS_M, pos.y - TUNNEL_RING_Y_M).length();
        if ring_tube_dist <= TUNNEL_RADIUS_M - 0.12 {
            return true;
        }

        // 2. SW & SE Glass Observation Domes (radius 11.2 m, flat floor at y = TUNNEL_RING_Y_M - 3.5)
        let dome_floor_y = TUNNEL_RING_Y_M - 3.5;
        for dome_center in [OBS_DOME_SW_POS, OBS_DOME_SE_POS] {
            let d = pos - dome_center;
            if pos.y >= dome_floor_y && d.length() <= 11.2 {
                return true;
            }
        }

        // 3. South Tunnel Spur connecting the south ring into the cliff base
        let spur_dist = distance_to_polyline_3d(&self.tunnel_spur_spline, pos);
        if spur_dist <= TUNNEL_RADIUS_M - 0.45 {
            return true;
        }

        false
    }

    /// Procedural SDF dry-zone mask for the subterranean Voyager Dark-Ops Facility
    /// and Tartarus 3D SDF Cavern chambers inside the Great Basalt Cliff.
    pub fn is_inside_bunker(&self, pos: Vec3) -> bool {
        // 1. Entry corridor from BUNKER_DOOR_POS (38, 3.5, -14) north & west into DARK_OPS_CORE_POS (18, 4.0, 26)
        let in_entry_corridor = pos.x >= 32.0
            && pos.x <= 44.0
            && pos.z >= -14.0
            && pos.z <= 28.0
            && pos.y >= 1.0
            && pos.y <= 9.5;
        let in_core_chamber = pos.x >= 6.0
            && pos.x <= 36.0
            && pos.z >= 14.0
            && pos.z <= 38.0
            && pos.y >= 1.0
            && pos.y <= 11.0;

        // 2. Connecting tunnel between Dark-Ops Core and Tartarus SDF Cave
        let in_cave_passage = pos.x >= -20.0
            && pos.x <= 10.0
            && pos.z >= 22.0
            && pos.z <= 32.0
            && pos.y >= 1.0
            && pos.y <= 8.5;

        // 3. Tartarus 3D SDF Cavern chamber around SDF_CAVE_POS (-32, 3.0, 28)
        let cave_rel = pos - Vec3::new(SDF_CAVE_POS.x, SDF_CAVE_POS.y + 3.5, SDF_CAVE_POS.z);
        let cave_ellipsoid =
            (cave_rel.x / 20.0).powi(2) + (cave_rel.y / 8.5).powi(2) + (cave_rel.z / 18.0).powi(2);
        let in_sdf_cave = cave_ellipsoid <= 1.0;

        in_entry_corridor || in_core_chamber || in_cave_passage || in_sdf_cave
    }

    /// Unified fluid query covering ocean swells, SW surf cove, turquoise lagoon,
    /// south river gorge, plunge pool, and alpine source lake.
    pub fn sample_fluid(&self, pos: Vec3, time_s: f32) -> FluidSample {
        let in_dry_tunnel = self.is_inside_dry_tunnel(pos) || self.is_inside_bunker(pos);
        let p = Vec2::new(pos.x, pos.z);
        let ground_y = self.terrain_height(pos.x, pos.z);

        // 1. The renderer and ford query the same Neptune lake stage.
        if pos.y > 22.0
            && p.distance_squared(Vec2::new(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z))
                < ALPINE_WATER_RADIUS_M.powi(2)
            && let Some(mut sample) = alpine_sample(self.alpine_neptune(), p, ground_y)
        {
            sample.in_dry_tunnel = in_dry_tunnel;
            if in_dry_tunnel {
                sample.depth = 0.0;
                sample.flow_velocity = Vec3::ZERO;
            }
            return sample;
        }

        // 2. Waterfall Plunge Pool around (0, -32)
        let pool_dist = p.distance(Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z));
        if pool_dist < 22.0 && pos.y < 14.0 {
            let chop = 0.14 * (pool_dist * 0.7 - time_s * 4.2).sin()
                + 0.06 * (pos.x * 0.8 + time_s * 3.1).cos();
            let height = PLUNGE_POOL_POS.y + chop;
            let radial_dir =
                (p - Vec2::new(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z)).normalize_or_zero();
            let flow = Vec3::new(radial_dir.x * 1.4, 0.0, radial_dir.y * 1.4 - 1.2);
            let foam = (0.95 - pool_dist * 0.025).clamp(0.25, 1.0);
            let depth = if in_dry_tunnel {
                0.0
            } else {
                (height - ground_y).max(0.0)
            };
            return FluidSample {
                height,
                normal: Vec3::new(radial_dir.x * 0.12, 1.0, radial_dir.y * 0.12)
                    .normalize_or_zero(),
                flow_velocity: flow,
                foam_density: foam,
                depth,
                in_dry_tunnel,
            };
        }

        // 3. Carved South River Gorge from Plunge Pool to River Mouth (-18, -195)
        let (river_dist, river_t, _) = closest_point_on_polyline_xz(&self.river_spline, p);
        if river_dist < 11.0 && pos.z < -26.0 && pos.z > -202.0 && pos.y < 10.0 {
            let base_y = lerp(PLUNGE_POOL_POS.y, SEA_LEVEL_M, river_t);
            let ripple = 0.05 * (river_t * 48.0 - time_s * 5.0).sin();
            let receiver_delta = self
                .paved
                .as_ref()
                .map_or(0.0, |road| road.outfall_height_delta(p));
            let height = base_y + ripple + receiver_delta;
            let tangent = polyline_tangent_xz(&self.river_spline, river_t);
            let foam = (0.35 + 0.35 * (1.0 - river_t) + 0.2 * (river_dist / 11.0)).clamp(0.0, 1.0);
            let depth = if in_dry_tunnel {
                0.0
            } else {
                (height - ground_y).max(0.0)
            };
            return FluidSample {
                height,
                normal: Vec3::new(-tangent.y * 0.05, 1.0, tangent.x * 0.05).normalize_or_zero(),
                flow_velocity: Vec3::new(tangent.x * 2.4, 0.0, tangent.y * 2.4),
                foam_density: foam,
                depth,
                in_dry_tunnel,
            };
        }

        // 4. Ocean Swells, Turquoise Lagoon, and SW Surf Cove Barrel Break
        let w1_phase = pos.x * 0.055 + pos.z * 0.075 - time_s * 1.45;
        let w2_phase = -pos.x * 0.092 + pos.z * 0.048 - time_s * 1.95;
        let w3_phase = pos.x * 0.16 - pos.z * 0.13 + time_s * 2.4;

        let mut h =
            SEA_LEVEL_M + 0.32 * w1_phase.sin() + 0.18 * w2_phase.sin() + 0.07 * w3_phase.cos();

        let mut dh_dx = 0.32 * 0.055 * w1_phase.cos()
            - 0.18 * 0.092 * w2_phase.cos()
            - 0.07 * 0.16 * w3_phase.sin();
        let mut dh_dz = 0.32 * 0.075 * w1_phase.cos()
            + 0.18 * 0.048 * w2_phase.cos()
            + 0.07 * 0.13 * w3_phase.sin();

        let mut flow_velocity = Vec3::new(-0.55, 0.0, 0.65);
        let mut foam_density = 0.0;

        // SW Surf Cove amplified barrel wave field around SURF_COVE_POS (-118, -148)
        let surf_center = Vec2::new(SURF_COVE_POS.x, SURF_COVE_POS.z);
        let surf_dist = p.distance(surf_center);
        if surf_dist < 64.0 {
            let surf_w = smoothstep(64.0, 16.0, surf_dist);
            let shore_dir = Vec2::new(0.62, 0.78).normalize();
            let s_phase = p.dot(shore_dir) * 0.24 - time_s * 2.8;
            let wave_crest = (s_phase.sin() * 0.5 + 0.5).powf(2.2);
            let swell = 1.65 * surf_w * wave_crest;
            h += swell;

            let d_crest = 1.65 * surf_w * 0.24 * s_phase.cos();
            dh_dx += d_crest * shore_dir.x;
            dh_dz += d_crest * shore_dir.y;

            flow_velocity = Vec3::new(shore_dir.x * 3.8, 0.0, shore_dir.y * 3.8);
            foam_density = (foam_density + surf_w * (0.25 + 0.7 * wave_crest)).clamp(0.0, 1.0);
        }

        let depth = if in_dry_tunnel {
            0.0
        } else {
            (h - ground_y).max(0.0)
        };

        // Shoreline whitewater foam in shallow water (< 1.8 m)
        if !in_dry_tunnel && depth > 0.0 && depth < 1.8 {
            let shore_foam =
                smoothstep(1.8, 0.15, depth) * (0.55 + 0.45 * (time_s * 2.2 + pos.x * 0.15).sin());
            foam_density = foam_density.max(shore_foam.clamp(0.0, 1.0));
        }

        FluidSample {
            height: h,
            normal: Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero(),
            flow_velocity,
            foam_density,
            depth,
            in_dry_tunnel,
        }
    }

    /// Diegetic zone name at world position `pos`.
    pub fn zone_name_at(&self, pos: Vec3) -> &'static str {
        // 1. Subterranean & underwater interior zones take priority
        if self.is_inside_dry_tunnel(pos) {
            return "Underwater Glass Ring Tunnel";
        }
        if self.is_inside_bunker(pos) {
            if pos.x < -8.0 {
                return "Deep-Sea SDF Caverns";
            }
            return "Subterranean Dark-Ops Core";
        }

        let p = Vec2::new(pos.x, pos.z);
        let r = p.length();
        let angle = pos.z.atan2(pos.x);
        let coast_r = self.coast_radius_at(angle);

        // 2. Open Ocean outside coastline
        if r > coast_r + 18.0 {
            return "Open Ocean";
        }

        // 3. Highland Plateau zones (North half, elevated)
        if pos.y > 20.0 && pos.z > -4.0 {
            if p.distance(Vec2::new(OLD_TOWN_POS.x, OLD_TOWN_POS.z)) < 68.0 {
                return "Old Town Citadel";
            }
            if pos.x > 35.0
                || p.distance(Vec2::new(LOOKOUT_SPIRE_POS.x, LOOKOUT_SPIRE_POS.z)) < 85.0
            {
                return "Highland Lookout & Weather Spire";
            }
            return "Great Waterfall Cliff";
        }

        // 4. East Cliff Switchbacks
        let (sw_dist, _, _) = closest_point_on_polyline_xz(&self.switchback_spline, p);
        if sw_dist < 26.0 {
            return "East Cliff Switchbacks";
        }

        // 5. Great Waterfall Cliff & Plunge Pool
        if pos.x.abs() < 56.0 && pos.z > -58.0 && pos.z < 28.0 {
            return "Great Waterfall Cliff";
        }

        // 6. SW Surf Cove & SE Timber Harbor Village
        if p.distance(Vec2::new(SURF_COVE_POS.x, SURF_COVE_POS.z)) < 92.0
            || (pos.x < -30.0 && pos.z < -40.0)
        {
            return "Fernbank Surf Cove";
        }
        if p.distance(Vec2::new(HARBOR_VILLAGE_POS.x, HARBOR_VILLAGE_POS.z)) < 92.0
            || (pos.x >= -30.0 && pos.z < -40.0)
        {
            return "Timber Harbor Village";
        }

        if pos.z >= 0.0 && pos.x < 0.0 {
            "Old Town Citadel"
        } else if pos.z >= 0.0 {
            "Highland Lookout & Weather Spire"
        } else {
            "Great Waterfall Cliff"
        }
    }
}

// -----------------------------------------------------------------------------
// Spline Builders
// -----------------------------------------------------------------------------

/// Closed coastal perimeter highway (`R ≈ 185..205 m`, `y ≈ 4.6..5.8 m`),
/// curving gently inland behind the SW surf cove & SE harbor bay and bridging
/// cleanly over the south river mouth at `(-18, 4.8, -195)`.
fn build_coastal_road_spline() -> Vec<Vec3> {
    let n = 144;
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let theta = (i as f32 / n as f32) * TAU;
        // Base coastal road radius ~195 m, hugging the coast between 174 m (coves) and 204 m (headlands)
        let mut r = 196.0 + 7.0 * (theta * 2.0 + 0.4).sin() + 4.0 * (theta * 3.0 - 0.8).cos();

        let surf_angle = SURF_COVE_POS.z.atan2(SURF_COVE_POS.x);
        let d_surf = wrap_angle_diff(theta, surf_angle);
        r -= 26.0 * (-((d_surf / 0.36).powi(2))).exp();

        let harbor_angle = HARBOR_VILLAGE_POS.z.atan2(HARBOR_VILLAGE_POS.x);
        let d_harbor = wrap_angle_diff(theta, harbor_angle);
        r -= 30.0 * (-((d_harbor / 0.34).powi(2))).exp();

        let north_d = wrap_angle_diff(theta, PI * 0.5);
        r -= 10.0 * (-((north_d / 0.40).powi(2))).exp();

        // Ensure the south river mouth bridge passes cleanly through (-18, -195)
        let mouth_angle = (-195.0_f32).atan2(-18.0);
        let d_mouth = wrap_angle_diff(theta, mouth_angle);
        let mouth_w = (-((d_mouth / 0.14).powi(2))).exp();
        r = lerp(r, 195.8, mouth_w);

        let x = r * theta.cos();
        let z = r * theta.sin();
        let y = 5.0 + 0.65 * (theta * 2.0 - 0.5).sin() + 0.35 * mouth_w;
        pts.push(Vec3::new(x, y, z));
    }
    pts
}

/// East Cliffside S-Curve Switchbacks climbing smoothly from `(165, 5.0, -45)`
/// up 3 dramatic hairpins on the eastern cliff to the NE Plateau `(110, 40.5, 52)`.
fn build_switchback_spline() -> Vec<Vec3> {
    let control = [
        Vec3::new(168.0, 5.0, -52.0),
        Vec3::new(165.0, 5.2, -45.0),
        Vec3::new(152.0, 9.5, -24.0),
        Vec3::new(172.0, 14.0, -4.0), // Hairpin 1 (east outer turn)
        Vec3::new(146.0, 19.5, 10.0),
        Vec3::new(124.0, 24.5, 2.0), // Hairpin 2 (west inner turn)
        Vec3::new(144.0, 30.0, 24.0),
        Vec3::new(158.0, 35.0, 42.0), // Hairpin 3 (east upper turn)
        Vec3::new(132.0, 39.2, 54.0),
        Vec3::new(110.0, 40.5, 52.0),
        Vec3::new(102.0, 40.6, 56.0),
    ];
    sample_catmull_rom(&control, 12)
}

/// NW Cobbled Ramp descending from the NW Old Town gate `(-64, 38.0, 24)`
/// down to the SW coastal highway `(-78, 5.0, -68)`.
fn build_nw_ramp_spline() -> Vec<Vec3> {
    let control = [
        Vec3::new(-72.0, 40.2, 34.0),
        Vec3::new(-64.0, 38.0, 24.0),
        Vec3::new(-58.0, 29.5, 4.0),
        Vec3::new(-66.0, 19.0, -22.0),
        Vec3::new(-74.0, 10.5, -48.0),
        Vec3::new(-78.0, 5.0, -68.0),
        Vec3::new(-84.0, 4.8, -82.0),
    ];
    sample_catmull_rom(&control, 10)
}

/// Full-ring submerged underwater glass tunnel (`R = 272 m`, `y = -7.5 m`).
fn build_tunnel_ring_spline() -> Vec<Vec3> {
    let n = 160;
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let theta = (i as f32 / n as f32) * TAU;
        pts.push(Vec3::new(
            TUNNEL_RING_RADIUS_M * theta.cos(),
            TUNNEL_RING_Y_M,
            TUNNEL_RING_RADIUS_M * theta.sin(),
        ));
    }
    pts
}

/// South Tunnel Spur connecting the underwater glass ring (`x = 24, z = -270.9, y = -7.5`)
/// beneath the south seabed and beach up into the subterranean Dark-Ops cliff base.
fn build_tunnel_spur_spline() -> Vec<Vec3> {
    let control = [
        Vec3::new(24.0, TUNNEL_RING_Y_M, -271.0),
        Vec3::new(24.0, TUNNEL_RING_Y_M, -230.0),
        Vec3::new(26.0, -7.2, -170.0),
        Vec3::new(30.0, -5.5, -100.0),
        Vec3::new(34.0, -1.5, -48.0),
        Vec3::new(37.0, 2.5, -18.0),
        Vec3::new(38.0, 3.5, -10.0),
    ];
    sample_catmull_rom(&control, 10)
}

/// Winding river gorge from Plunge Pool `(0, -32)` to South River Mouth `(-18, -195)` and out to sea.
fn build_river_spline() -> Vec<Vec3> {
    let control = [
        Vec3::new(0.0, 1.0, -30.0),
        Vec3::new(0.0, 1.0, -32.0),
        Vec3::new(-10.0, 0.85, -62.0),
        Vec3::new(8.0, 0.65, -96.0),
        Vec3::new(-14.0, 0.42, -134.0),
        Vec3::new(-22.0, 0.20, -168.0),
        Vec3::new(-18.0, 0.0, -195.0),
        Vec3::new(-18.0, 0.0, -218.0),
    ];
    sample_catmull_rom(&control, 10)
}

fn sample_catmull_rom(ctrl: &[Vec3], subdivs_per_seg: usize) -> Vec<Vec3> {
    if ctrl.len() < 4 {
        return ctrl.to_vec();
    }
    let mut out = Vec::with_capacity((ctrl.len() - 3) * subdivs_per_seg + 1);
    for seg in 0..(ctrl.len() - 3) {
        let p0 = ctrl[seg];
        let p1 = ctrl[seg + 1];
        let p2 = ctrl[seg + 2];
        let p3 = ctrl[seg + 3];
        let steps = if seg == ctrl.len() - 4 {
            subdivs_per_seg + 1
        } else {
            subdivs_per_seg
        };
        for s in 0..steps {
            let t = s as f32 / subdivs_per_seg as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let pt = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            out.push(pt);
        }
    }
    out
}

// -----------------------------------------------------------------------------
// Math & Spatial Query Helpers
// -----------------------------------------------------------------------------

fn closest_point_on_polyline_xz(pts: &[Vec3], p: Vec2) -> (f32, f32, Vec3) {
    if pts.len() < 2 {
        let q = pts.first().copied().unwrap_or(Vec3::ZERO);
        return (p.distance(Vec2::new(q.x, q.z)), 0.0, q);
    }
    let mut best_d2 = f32::MAX;
    let mut best_t = 0.0;
    let mut best_pt = pts[0];
    let segs = pts.len() - 1;
    for i in 0..segs {
        let a = pts[i];
        let b = pts[i + 1];
        let a2 = Vec2::new(a.x, a.z);
        let b2 = Vec2::new(b.x, b.z);
        let ab = b2 - a2;
        let len2 = ab.length_squared().max(1e-6);
        let local_t = ((p - a2).dot(ab) / len2).clamp(0.0, 1.0);
        let proj = a2 + ab * local_t;
        let d2 = p.distance_squared(proj);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = (i as f32 + local_t) / segs as f32;
            best_pt = a.lerp(b, local_t);
        }
    }
    (best_d2.sqrt(), best_t, best_pt)
}

fn closest_point_on_closed_polyline_xz(pts: &[Vec3], p: Vec2) -> (f32, f32, Vec3) {
    let n = pts.len();
    if n < 2 {
        let q = pts.first().copied().unwrap_or(Vec3::ZERO);
        return (p.distance(Vec2::new(q.x, q.z)), 0.0, q);
    }
    let mut best_d2 = f32::MAX;
    let mut best_t = 0.0;
    let mut best_pt = pts[0];
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let a2 = Vec2::new(a.x, a.z);
        let b2 = Vec2::new(b.x, b.z);
        let ab = b2 - a2;
        let len2 = ab.length_squared().max(1e-6);
        let local_t = ((p - a2).dot(ab) / len2).clamp(0.0, 1.0);
        let proj = a2 + ab * local_t;
        let d2 = p.distance_squared(proj);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = (i as f32 + local_t) / n as f32;
            best_pt = a.lerp(b, local_t);
        }
    }
    (best_d2.sqrt(), best_t, best_pt)
}

fn distance_to_polyline_3d(pts: &[Vec3], p: Vec3) -> f32 {
    if pts.len() < 2 {
        return pts.first().map_or(f32::MAX, |q| p.distance(*q));
    }
    let mut best_d2 = f32::MAX;
    for i in 0..(pts.len() - 1) {
        let a = pts[i];
        let b = pts[i + 1];
        let ab = b - a;
        let len2 = ab.length_squared().max(1e-6);
        let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
        let proj = a + ab * t;
        let d2 = p.distance_squared(proj);
        if d2 < best_d2 {
            best_d2 = d2;
        }
    }
    best_d2.sqrt()
}

fn polyline_tangent_xz(pts: &[Vec3], t: f32) -> Vec2 {
    if pts.len() < 2 {
        return Vec2::new(0.0, -1.0);
    }
    let segs = pts.len() - 1;
    let idx = ((t.clamp(0.0, 0.9999)) * segs as f32) as usize;
    let a = pts[idx];
    let b = pts[(idx + 1).min(segs)];
    Vec2::new(b.x - a.x, b.z - a.z).normalize_or_zero()
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wrap_angle_diff(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % TAU;
    if d > PI {
        d -= TAU;
    } else if d < -PI {
        d += TAU;
    }
    d
}

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn value_noise2(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);

    let ix = i.x as i32;
    let iz = i.y as i32;
    let a = hash2(ix, iz);
    let b = hash2(ix + 1, iz);
    let c = hash2(ix, iz + 1);
    let d = hash2(ix + 1, iz + 1);

    lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 2.0 - 1.0
}

#[inline]
fn hash2(x: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393) ^ (z as u32).wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn fbm2(mut p: Vec2, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * value_noise2(p);
        norm += amp;
        p = Vec2::new(p.x * 1.98 - p.y * 0.32, p.x * 0.32 + p.y * 1.98);
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Multi-octave ridged multifractal noise (`[0.0, 1.0]`) for craggy volcanic ledges,
/// coastal headlands, cliff fissures, and highland knoll ridgelines.
fn ridged_fbm2(mut p: Vec2, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    let mut weight = 1.0_f32;
    for _ in 0..octaves {
        let mut signal = 1.0 - value_noise2(p).abs();
        signal = signal * signal * weight;
        weight = (signal * 1.8).clamp(0.15, 1.0);
        sum += amp * signal;
        norm += amp;
        p = Vec2::new(p.x * 2.02 - p.y * 0.34, p.x * 0.34 + p.y * 2.02);
        amp *= 0.5;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

// -----------------------------------------------------------------------------
// Unit Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::types::DARK_OPS_CORE_POS;
    use super::super::types::ISLAND_SEED;
    use super::*;

    #[test]
    fn dry_escarpment_has_signed_relief_and_keeps_authored_water_and_access_heights() {
        let world = IslandWorld::new(ISLAND_SEED);
        let check_unchanged = |x: f32, z: f32| {
            assert_eq!(
                world.terrain_height(x, z).to_bits(),
                world.terrain_height_impl(x, z, false).to_bits(),
                "protected terrain changed at {x}, {z}",
            );
        };
        for x in -30..=30 {
            for z in (-64..=96).step_by(2) {
                check_unchanged(x as f32, z as f32);
            }
        }
        for spline in [
            world.river_spline(),
            world.road_spline(),
            world.switchback_spline(),
            world.nw_ramp_spline(),
        ] {
            for point in spline {
                for offset in [-5.0, 0.0, 5.0] {
                    check_unchanged(point.x + offset, point.z);
                    check_unchanged(point.x, point.z + offset);
                }
            }
        }
        for dx in -12..=12 {
            for dz in -10..=12 {
                check_unchanged(BUNKER_DOOR_POS.x + dx as f32, BUNKER_DOOR_POS.z + dz as f32);
            }
        }

        let mut min_delta = 0.0_f32;
        let mut max_delta = 0.0_f32;
        for x in (-138..=138).step_by(2) {
            for z in -20..=24 {
                let (x, z) = (x as f32, z as f32);
                let delta = world.terrain_height(x, z) - world.terrain_height_impl(x, z, false);
                min_delta = min_delta.min(delta);
                max_delta = max_delta.max(delta);
            }
        }
        assert!(
            (-15.0..-1.0).contains(&min_delta),
            "min relief {min_delta:.3} m"
        );
        assert!(
            (1.0..15.0).contains(&max_delta),
            "max relief {max_delta:.3} m"
        );
        println!("Escarpment relief spans {min_delta:.3} m to {max_delta:.3} m");
    }

    #[test]
    fn cliff_drop_exceeds_30m_and_landmarks_match() {
        let world = IslandWorld::new(ISLAND_SEED);

        // North highland plateau vs south coastal valley across Great Basalt Cliff (z = 4.0)
        let north_y = world.terrain_height(-30.0, 45.0);
        let south_y = world.terrain_height(-30.0, -45.0);
        assert!(
            north_y - south_y > 30.0,
            "Expected Great Basalt Cliff drop > 30 m, got north={north_y:.2}, south={south_y:.2}"
        );

        // Alpine lake basin below water level (39.2 m)
        let lake_bed = world.terrain_height(ALPINE_LAKE_POS.x, ALPINE_LAKE_POS.z);
        assert!(
            lake_bed < ALPINE_LAKE_POS.y - 2.0,
            "Alpine lake bed should be carved below 39.2 m, got {lake_bed:.2}"
        );

        // Old Town terrace around 40.5 m
        let town_y = world.terrain_height(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
        assert!(
            (town_y - 40.5).abs() < 1.5,
            "Old Town terrace should be ~40.5 m, got {town_y:.2}"
        );

        // Plunge pool carved below water level (1.0 m)
        let pool_bed = world.terrain_height(PLUNGE_POOL_POS.x, PLUNGE_POOL_POS.z);
        assert!(
            pool_bed < PLUNGE_POOL_POS.y - 1.5,
            "Plunge pool bed should be carved below 1.0 m, got {pool_bed:.2}"
        );
    }

    #[test]
    fn underwater_tunnel_ring_is_submerged_and_above_seabed() {
        let world = IslandWorld::new(ISLAND_SEED);
        assert!(world.tunnel_ring_spline().len() >= 100);

        for pt in world.tunnel_ring_spline() {
            let seabed = world.terrain_height(pt.x, pt.z);
            let tunnel_bottom = pt.y - TUNNEL_RADIUS_M;
            let tunnel_top = pt.y + TUNNEL_RADIUS_M;

            assert!(
                tunnel_top < SEA_LEVEL_M - 1.0,
                "Tunnel top ({tunnel_top:.2}) must be submerged below sea level"
            );
            assert!(
                seabed <= tunnel_bottom + 0.1,
                "Seabed ({seabed:.2}) must be below tunnel bottom ({tunnel_bottom:.2}) at ({:.1}, {:.1})",
                pt.x,
                pt.z
            );

            // Center of tunnel must be marked dry
            assert!(world.is_inside_dry_tunnel(*pt));
            let fluid = world.sample_fluid(*pt, 1.0);
            assert!(fluid.in_dry_tunnel);
            assert_eq!(fluid.depth, 0.0);
        }

        // Observation domes must be dry inside
        assert!(world.is_inside_dry_tunnel(OBS_DOME_SW_POS));
        assert!(world.is_inside_dry_tunnel(OBS_DOME_SE_POS));
    }

    #[test]
    fn road_and_switchback_continuity() {
        let world = IslandWorld::new(ISLAND_SEED);

        // Perimeter road is continuous and stays around 4..6.5 m
        let road = world.road_spline();
        assert!(road.len() >= 64);
        for i in 0..road.len() {
            let a = road[i];
            let b = road[(i + 1) % road.len()];
            let seg_len = a.distance(b);
            assert!(seg_len < 15.0, "Road segment jump too large: {seg_len:.2}");
            assert!(
                a.y >= 3.5 && a.y <= 7.0,
                "Road elevation out of range: {:.2}",
                a.y
            );
            assert!(world.is_on_road(a.x, a.z));
            assert_eq!(world.surface_material(a.x, a.z), MAT_ASPHALT_ROAD);
        }

        // East cliff switchbacks climb monotonically from ~5 m to ~40.5 m
        let sw = world.switchback_spline();
        assert!(sw.len() >= 30);
        assert!((sw.first().unwrap().y - 5.2).abs() < 1.0);
        assert!((sw.last().unwrap().y - 40.5).abs() < 1.0);
        for w in sw.windows(2) {
            assert!(w[1].y >= w[0].y - 0.15, "Switchbacks should climb smoothly");
            assert!(w[0].distance(w[1]) < 10.0, "Switchback segment too coarse");
        }
    }

    #[test]
    fn zone_names_and_bunker_masks() {
        let world = IslandWorld::new(ISLAND_SEED);

        assert_eq!(
            world.zone_name_at(Vec3::new(TUNNEL_RING_RADIUS_M, TUNNEL_RING_Y_M, 0.0)),
            "Underwater Glass Ring Tunnel"
        );
        assert!(world.is_inside_bunker(DARK_OPS_CORE_POS));
        assert_eq!(
            world.zone_name_at(DARK_OPS_CORE_POS),
            "Subterranean Dark-Ops Core"
        );
        assert!(world.is_inside_bunker(SDF_CAVE_POS));
        assert_eq!(world.zone_name_at(SDF_CAVE_POS), "Deep-Sea SDF Caverns");
        assert_eq!(world.zone_name_at(OLD_TOWN_POS), "Old Town Citadel");
        assert_eq!(
            world.zone_name_at(LOOKOUT_SPIRE_POS),
            "Highland Lookout & Weather Spire"
        );
        assert_eq!(world.zone_name_at(SURF_COVE_POS), "Fernbank Surf Cove");
        assert_eq!(
            world.zone_name_at(HARBOR_VILLAGE_POS),
            "Timber Harbor Village"
        );
        assert_eq!(world.zone_name_at(Vec3::new(350.0, 2.0, 0.0)), "Open Ocean");
    }

    #[test]
    fn terrain_normals_are_unit_and_finite() {
        let world = IslandWorld::new(ISLAND_SEED);
        for x in (-240..=240).step_by(40) {
            for z in (-240..=240).step_by(40) {
                let n = world.terrain_normal(x as f32, z as f32);
                assert!(n.is_finite());
                assert!((n.length() - 1.0).abs() < 1e-3);
                assert!(n.y > 0.0);
            }
        }
    }
}
