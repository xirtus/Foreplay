// SPDX-License-Identifier: MPL-2.0
//! Roads and trails that take part while the land forms.
//!
//! 1. A route follows the carved valleys between its pins, at a grade its
//!    traffic can climb, and keeps off steep side slopes and stream beds.
//! 2. It is cut into the hill and built out on loose fill. The wall above a cut
//!    lies back to what each bed can hold, and scree stops at the road.
//! 3. The hillside above the road drains into its ditch. The ditch deepens with
//!    the water it carries, and passes that water under the road at streams, low
//!    points and spaced culverts.
//! 4. Each culvert washes a gully into the slope below, down to the next stream.
//!
//! The road surface itself (gravel, ruts, puddles) belongs to Causeway. This
//! module hands it [`RouteStation`]s with the water that reaches each side.

use std::collections::{BTreeMap, BinaryHeap};

use bevy_math::{Vec2, Vec3};
use causeway::bmx::{BmxSection, BmxTrailProfile};
use foreplay_ir::road::RoadSpec;
use serde::{Deserialize, Serialize};

use super::{
    Bedrock, CarveConfig, CarveOutput, JumpLine, LandPath, PathNetwork, PlacedJump,
    carve::{
        Front, Reach, beds_at_surface, carve_bedrock_while, drainage, lay_back_walls_while,
        shed_scree, soften, spread_down,
    },
    fractal,
    jump::place_jumps,
    paths::wear_paths,
    smoothstep,
    wear::{WearAt, from_wheel, wear},
};
use crate::{
    HeightField, MaskField, Result, TerrainError,
    noise::{fold_seed_u64, hash2_unit},
    roads::{
        RoadRouteConfig, RoadSpline, RoadStructureTag, RoadWidthProfile,
        refit_road_elevation_with_thresholds, route_road_anisotropic,
    },
};

/// One road or trail to form with the land.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LandRoute {
    /// Its points are pins. The route starts and ends on them and passes the
    /// others within a turning circle. A `bmx` profile makes it a trail.
    pub spec: RoadSpec,
    /// Find a way between the pins. Off keeps the drawn line.
    pub follow_land: bool,
    /// Steepest climb, rise over run.
    pub max_grade: f32,
    /// `0` is a kept road. `1` has deep ruts, potholes, rain channels and a
    /// changing lean, and is hard to drive. Trails ignore it.
    pub rough: f32,
    /// Dirt jumps for a trail; ignored without a `bmx` profile.
    pub jumps: Option<JumpLine>,
}

impl Default for LandRoute {
    fn default() -> Self {
        Self {
            spec: RoadSpec::default(),
            follow_land: true,
            max_grade: 0.12,
            rough: 0.0,
            jumps: None,
        }
    }
}

/// How routes and water shape each other.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteShaping {
    /// Ditch depth on an ordinary stretch. Water deepens it further.
    pub ditch_depth_m: f32,
    /// Longest run of a ditch before a culvert takes its water.
    pub culvert_spacing_m: f32,
    /// Slope of loose fill, degrees.
    pub fill_deg: f32,
    /// Fill higher than this becomes a bridge and leaves the valley open.
    pub bridge_height_m: f32,
    /// How much steeper a fresh cut stands than a weathered wall.
    pub cut_steepness: f32,
    /// Size of the gullies below culverts and of the bites in the road edge.
    pub washout: f32,
}

impl Default for RouteShaping {
    fn default() -> Self {
        Self {
            ditch_depth_m: 0.45,
            culvert_spacing_m: 110.0,
            fill_deg: 34.0,
            bridge_height_m: 7.0,
            cut_steepness: 2.0,
            washout: 1.0,
        }
    }
}

/// Settings of [`carve_with_routes`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteCarveConfig {
    pub carve: CarveConfig,
    pub shaping: RouteShaping,
    pub routes: Vec<LandRoute>,
    /// Tracks, bike trails, animal trails and climbs that the land finds itself.
    pub paths: Option<PathNetwork>,
}

/// One metre of a formed route. Side arrays hold the negative lateral side
/// first, in the order of `RoadSpec::edges`; positive lateral is `(-tangent.y, tangent.x)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteStation {
    /// Finished surface at the centre line, without rollers.
    pub center: Vec3,
    pub tangent: Vec2,
    pub along_m: f32,
    pub grade: f32,
    /// Fall of the surface toward the positive side, metres per metre.
    pub bank: f32,
    pub curvature: f32,
    pub half_width_m: f32,
    /// Ground removed at the centre line; negative where it was filled.
    pub cut_m: f32,
    /// Hillside that drains onto this metre from each side.
    pub upslope_m2: [f32; 2],
    /// Ground whose water runs in the ditch of each side.
    pub ditch_m2: [f32; 2],
    pub bridge: bool,
    /// Use of the ground, from `0`, a line of bent grass, to `1`, bare and packed.
    pub wear: f32,
}

/// Water that passes under a route.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaterCrossing {
    /// Index into [`FormedRoute::stations`].
    pub station: usize,
    pub area_m2: f32,
    /// A stream, rather than ditch water led through a culvert.
    pub stream: bool,
    /// Side the water leaves on, `-1` or `1`.
    pub outlet_side: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FormedRoute {
    /// The request with its points on the finished surface.
    pub spec: RoadSpec,
    pub length_m: f32,
    pub stations: Vec<RouteStation>,
    pub crossings: Vec<WaterCrossing>,
    pub jumps: Vec<PlacedJump>,
    pub rough: f32,
}

impl FormedRoute {
    /// Distance from the middle of the nearer wheel rut, outward positive (m), so that tyre
    /// prints can lie in the rut that was carved. `None` for a kept road and for a trail.
    #[must_use]
    pub fn from_wheel(&self, along_m: f32, lateral_m: f32) -> Option<f32> {
        (self.rough > 0.0 && self.spec.bmx.is_none()).then(|| {
            from_wheel(&WearAt {
                along_m,
                lateral_m,
                half_width_m: self.spec.half_width_m,
                grade: 0.0,
                rough: self.rough,
                seed: fold_seed_u64(self.spec.seed),
                cell_m: 0.0,
            })
        })
    }
}

/// Land formed together with its routes.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteCarveOutput {
    pub land: CarveOutput,
    /// Road surface and shoulders, `0..=1` coverage of each cell.
    pub footprint: MaskField,
    /// Ground pressed hard by traffic, `0..=1`.
    pub compaction: MaskField,
    /// Loose fill in metres; also part of `land.scree_m`.
    pub fill_m: MaskField,
    /// Ditches and gullies, `0..=1`.
    pub washed: MaskField,
    /// Wear of the smaller paths, `0..=1`. A value below 0.06 is their fringe.
    pub trodden: MaskField,
    pub routes: Vec<FormedRoute>,
    pub paths: Vec<LandPath>,
}

impl RouteCarveOutput {
    /// `change` mask for [`crate::layered_erosion::erode_layered`]: later
    /// erosion wears the edges and leaves the travelled surface alone.
    pub fn erosion_change(&self) -> Result<MaskField> {
        let data = values(&self.footprint)
            .into_iter()
            .zip(values(&self.trodden))
            .map(|(road, path)| (1.0 - road) * (1.0 - 0.8 * path))
            .collect();
        MaskField::from_f32("change", self.footprint.width, self.footprint.height, data)
    }
}

/// Where a cell lies relative to its nearest route.
#[derive(Clone, Copy)]
struct Near {
    route: u32,
    along: f32,
    lateral: f32,
}

fn values(mask: &MaskField) -> Vec<f32> {
    (0..mask.height)
        .flat_map(|z| (0..mask.width).map(move |x| mask.get_f32(x, z)))
        .collect()
}

const FAR: Near = Near {
    route: u32::MAX,
    along: 0.0,
    lateral: f32::INFINITY,
};
const DITCH_WIDTH_M: f32 = 1.6;
/// A jump is this much wider than its trail.
const JUMP_WIDTH: f32 = 1.45;
/// Rise per metre of a cut face next to the works; the bed decides further up.
const CUT_FACE: f32 = 1.4;

/// Carve the land and form its routes with it.
pub fn carve_with_routes(
    ground: &HeightField,
    config: &RouteCarveConfig,
) -> Result<RouteCarveOutput> {
    Ok(carve_with_routes_while(ground, config, &|| true)?.expect("unconditional route carving"))
}

pub(super) fn carve_with_routes_while<F: Fn() -> bool + Sync + ?Sized>(
    ground: &HeightField,
    config: &RouteCarveConfig,
    wanted: &F,
) -> Result<Option<RouteCarveOutput>> {
    let shaping = &config.shaping;
    let numbers = [
        shaping.ditch_depth_m,
        shaping.culvert_spacing_m,
        shaping.fill_deg,
        shaping.bridge_height_m,
        shaping.cut_steepness,
        shaping.washout,
    ];
    if numbers.iter().any(|v| !v.is_finite() || *v < 0.0)
        || config.paths.as_ref().is_some_and(|p| {
            let amounts = [p.tracks, p.bikes, p.animals, p.climbs];
            !p.spacing_m.is_finite()
                || p.spacing_m < 10.0
                || !(0.3..=4.0).contains(&p.width)
                || amounts.iter().any(|v| !(0.0..=10.0).contains(v))
                || p.obstacles.iter().flatten().any(|v| !v.is_finite())
                || p.places.iter().flatten().any(|v| !v.is_finite())
        })
        || config.routes.iter().any(|r| {
            !r.max_grade.is_finite() || r.max_grade <= 0.0 || !(0.0..=1.0).contains(&r.rough)
        })
    {
        return Err(TerrainError::InvalidParameter(
            "route settings must be finite, grades above zero, roughness within 0..=1 and path spacing at least 10 m".into(),
        ));
    }
    let Some(mut land) = carve_bedrock_while(ground, &config.carve, wanted)? else {
        return Ok(None);
    };
    if !wanted() {
        return Ok(None);
    }
    let (w, h) = (ground.width, ground.height);
    let cells = land.height.data.len();
    let mask = |name: &str, data: Vec<f32>| MaskField::from_f32(name, w, h, data);
    if config.routes.is_empty() && config.paths.is_none() {
        return Ok(Some(RouteCarveOutput {
            land,
            footprint: mask("road_footprint", vec![0.0; cells])?,
            compaction: mask("road_compaction", vec![0.0; cells])?,
            fill_m: mask("road_fill_m", vec![0.0; cells])?,
            washed: mask("road_washed", vec![0.0; cells])?,
            trodden: mask("path_trodden", vec![0.0; cells])?,
            routes: Vec::new(),
            paths: Vec::new(),
        }));
    }

    let mut routes = Vec::with_capacity(config.routes.len());
    for route in &config.routes {
        if !wanted() {
            return Ok(None);
        }
        let Some(road) = fit_route(&land, route, shaping, wanted)? else {
            return Ok(None);
        };
        routes.push(road);
    }
    let mut formed = if routes.is_empty() {
        Formed::new(cells)
    } else {
        if !wanted() {
            return Ok(None);
        }
        let near = nearest_routes(&land.height, &routes);
        if !wanted() {
            return Ok(None);
        }
        let seed = fold_seed_u64(config.carve.bedrock.seed) ^ 0x4F0A_D5E1;
        let (receiver, order) = drainage(
            &land.height.data,
            w as usize,
            h as usize,
            f64::from(land.height.cell_size),
            seed,
        );
        if !wanted() {
            return Ok(None);
        }
        collect_water(&land, &near, &receiver, &order, &mut routes, &config.carve);
        for route in &mut routes {
            run_ditches(route, shaping);
        }

        if !wanted() {
            return Ok(None);
        }
        let Some(mut formed) = grade_routes(&mut land, &near, &routes, config, wanted) else {
            return Ok(None);
        };
        if !wanted() {
            return Ok(None);
        }
        wash_gullies(&mut land, &mut formed, &receiver, &routes, shaping, seed);
        formed
    };
    let paths = match &config.paths {
        Some(network) => {
            let Some(paths) = wear_paths(&mut land, &mut formed, &routes, network, wanted) else {
                return Ok(None);
            };
            paths
        }
        None => Vec::new(),
    };

    if !wanted() {
        return Ok(None);
    }
    let bedrock = Bedrock::new(config.carve.bedrock);
    let beds = beds_at_surface(&land.rock, &bedrock);
    if !wanted() {
        return Ok(None);
    }
    let soil = values(&land.soil_m);
    let hardness = beds
        .iter()
        .zip(&soil)
        .map(|(b, &s)| soften(b.0, s))
        .collect();
    let loose: Vec<f32> = land
        .height
        .data
        .iter()
        .zip(&land.rock.data)
        .map(|(h, r)| (h - r).max(0.0))
        .collect();
    let cut = ground
        .data
        .iter()
        .zip(&land.rock.data)
        .map(|(a, b)| (a - b).max(0.0))
        .collect();
    land.scree_m = mask("scree_m", loose)?;
    land.hardness = mask("hardness", hardness)?;
    land.bed_tone = mask("bed_tone", beds.iter().map(|b| b.1).collect())?;
    land.cut_m = mask("cut_m", cut)?;
    Ok(Some(RouteCarveOutput {
        land,
        footprint: mask("road_footprint", formed.footprint)?,
        compaction: mask("road_compaction", formed.compaction)?,
        fill_m: mask("road_fill_m", formed.fill)?,
        washed: mask("road_washed", formed.washed)?,
        trodden: mask("path_trodden", formed.trodden)?,
        routes,
        paths,
    }))
}

/// Find the line, fit its grade and cut it into one metre stations.
fn fit_route<F: Fn() -> bool + ?Sized>(
    land: &CarveOutput,
    route: &LandRoute,
    shaping: &RouteShaping,
    wanted: &F,
) -> Result<Option<FormedRoute>> {
    route
        .spec
        .validate()
        .map_err(TerrainError::InvalidParameter)?;
    let height = &land.height;
    let spec = &route.spec;
    let trail = spec.bmx.is_some();
    let pins: Vec<Vec2> = spec
        .points_m
        .iter()
        .map(|p| Vec2::new(p[0], p[2]).clamp(height.bounds_min, height.bounds_max()))
        .collect();
    let points = if route.follow_land {
        let mut points: Vec<Vec2> = Vec::new();
        for pair in pins.windows(2) {
            if !wanted() {
                return Ok(None);
            }
            let leg = follow_land(land, pair[0], pair[1], route.max_grade, trail);
            let skip = usize::from(!points.is_empty());
            points.extend(leg.into_iter().skip(skip));
        }
        // Round the turns to what the traffic can steer; the ends stay pinned.
        let spacing = (spec.half_width_m * if trail { 3.0 } else { 3.5 }).max(2.5);
        let mut points = resample(&points, spacing);
        cut_spurs(&mut points, spec.half_width_m);
        let mut points = resample(&points, spacing);
        for _ in 0..if trail { 3 } else { 8 } {
            let before = points.clone();
            for i in 1..before.len().saturating_sub(1) {
                points[i] = before[i] * 0.5 + (before[i - 1] + before[i + 1]) * 0.25;
            }
        }
        points
    } else {
        pins
    };
    let graded = refit_road_elevation_with_thresholds(
        &RoadSpline::new(points, RoadWidthProfile::default()),
        height,
        route.max_grade,
        if trail { 0.09 } else { 0.018 },
        shaping.bridge_height_m,
        f32::MAX,
    );
    let length = graded.total_length;
    if graded.stations.len() < 2 || length < 2.0 {
        return Err(TerrainError::InvalidParameter(
            "a route needs at least two metres inside the map".into(),
        ));
    }
    let count = length.round() as usize;
    let mut stations = Vec::with_capacity(count + 1);
    let mut k = 0;
    for i in 0..=count {
        let along = length * i as f32 / count as f32;
        while k + 2 < graded.stations.len() && graded.stations[k + 1].arc_length < along {
            k += 1;
        }
        let (a, b) = (&graded.stations[k], &graded.stations[k + 1]);
        let t = ((along - a.arc_length) / (b.arc_length - a.arc_length).max(1e-4)).clamp(0.0, 1.0);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let at = a.position.lerp(b.position, t);
        let level = mix(a.elevation, b.elevation);
        stations.push(RouteStation {
            center: Vec3::new(at.x, level, at.y),
            tangent: a.tangent.lerp(b.tangent, t).normalize_or(a.tangent),
            along_m: along,
            grade: mix(a.grade, b.grade),
            bank: libm::tanf(mix(a.superelevation_rad, b.superelevation_rad)),
            curvature: mix(a.curvature, b.curvature),
            half_width_m: spec.half_width_m,
            cut_m: mix(a.ground_elevation, b.ground_elevation) - level,
            upslope_m2: [0.0; 2],
            ditch_m2: [0.0; 2],
            bridge: !trail && a.structure == RoadStructureTag::BridgeSpan,
            wear: 1.0,
        });
    }
    let jumps = match route.jumps {
        Some(line) if trail => place_jumps(&mut stations, &line),
        _ => Vec::new(),
    };
    let mut spec = spec.clone();
    let stride = stations
        .len()
        .div_ceil(foreplay_ir::road::MAX_ROAD_POINTS / 2);
    let stride = stride.max(8.min(stations.len() - 1));
    spec.points_m = stations
        .iter()
        .step_by(stride)
        .map(|s| s.center.to_array())
        .collect();
    let end = stations[stations.len() - 1].center.to_array();
    if spec.points_m.last() != Some(&end) {
        // The last stride may stop short; end on the pin, not beside it.
        if (stations.len() - 1) % stride < 2 && spec.points_m.len() > 1 {
            spec.points_m.pop();
        }
        spec.points_m.push(end);
    }
    Ok(Some(FormedRoute {
        spec,
        length_m: length,
        stations,
        crossings: Vec::new(),
        jumps,
        rough: route.rough,
    }))
}

/// Coarse route from the shared planner, then moved sideways onto the contour.
fn follow_land(land: &CarveOutput, from: Vec2, to: Vec2, max_grade: f32, trail: bool) -> Vec<Vec2> {
    let height = &land.height;
    let extent = height.world_extent();
    let step = extent.max_element() / 71.0;
    // Side slope is what makes a road expensive, so it takes the place of
    // hardness in the planner.
    let steep = |p: Vec2, reach: f32| {
        let at = |x: f32, z: f32| height.sample_bilinear(p + Vec2::new(x, z) * reach);
        Vec2::new(at(1.0, 0.0) - at(-1.0, 0.0), at(0.0, 1.0) - at(0.0, -1.0)).length()
            / (2.0 * reach)
    };
    let mut side = match HeightField::new(72, 72, height.bounds_min, extent.max_element() / 71.0) {
        Ok(field) => field,
        Err(_) => return vec![from, to],
    };
    for z in 0..72 {
        for x in 0..72 {
            let p = side.cell_world_pos(x, z);
            let worst = steep(p, step * 0.5).max(0.8 * steep(p, step * 0.2));
            side.set(x, z, smoothstep(0.15, 1.0, worst));
        }
    }
    let config = RoadRouteConfig {
        ideal_slope: max_grade * 0.45,
        max_slope: max_grade,
        rock_weight: if trail { 6.0 } else { 14.0 },
        water_weight: 3.0,
        ..Default::default()
    };
    let coarse =
        route_road_anisotropic(height, Some(&land.channel), Some(&side), from, to, &config);

    // Choose a sideways offset per point so the ground under the line climbs
    // evenly. Dynamic programming gives the best line in this strip.
    let line = resample(&coarse, step * 0.4);
    const LANES: usize = 25;
    let lane = |k: usize| (k as f32 / (LANES - 1) as f32 * 2.0 - 1.0) * step * 1.1;
    let last = line.len() - 1;
    let normal: Vec<Vec2> = (0..=last)
        .map(|i| {
            (line[(i + 1).min(last)] - line[i.saturating_sub(1)])
                .normalize_or(Vec2::X)
                .perp()
        })
        .collect();
    let at = |i: usize, k: usize| {
        let offset = if i == 0 || i == last { 0.0 } else { lane(k) };
        (line[i] + normal[i] * offset).clamp(height.bounds_min, height.bounds_max())
    };
    let mut cost = vec![[0.0_f32; LANES]; line.len()];
    let mut from_lane = vec![[0_u8; LANES]; line.len()];
    for i in 1..=last {
        for k in 0..LANES {
            let p = at(i, k);
            let level = height.sample_bilinear(p);
            let uv = (p - height.bounds_min) / extent;
            let own = 1.5 * smoothstep(0.2, 1.1, steep(p, 4.0))
                + 0.8 * land.channel.sample_bilinear_uv(uv.x, uv.y);
            let mut best = (f32::INFINITY, 0);
            for (j, reached) in cost[i - 1].iter().enumerate() {
                let q = at(i - 1, j);
                let run = p.distance(q).max(1e-3);
                let grade = (level - height.sample_bilinear(q)).abs() / run / max_grade;
                let swing = (lane(k) - lane(j)) / (step * 0.4);
                let total = reached
                    + (grade - 0.6).max(0.0).powi(2)
                    + 0.6 * swing * swing
                    + 0.3 * (run / (step * 0.4) - 1.0).max(0.0);
                if total < best.0 {
                    best = (total, j as u8);
                }
            }
            cost[i][k] = best.0 + own;
            from_lane[i][k] = best.1;
        }
    }
    let mut k = (0..LANES)
        .min_by(|&a, &b| cost[last][a].total_cmp(&cost[last][b]))
        .unwrap_or(LANES / 2);
    let mut path = vec![to; line.len()];
    for i in (0..=last).rev() {
        path[i] = at(i, k);
        k = usize::from(from_lane[i][k]);
    }
    path
}

/// Two legs can run into a pin and straight back out. Traffic cannot turn that
/// tightly, so the route passes beside the pin instead.
fn cut_spurs(points: &mut Vec<Vec2>, half_width_m: f32) {
    let (gap, longest) = (half_width_m * 9.0, half_width_m * 40.0);
    let mut i = 0;
    while i + 2 < points.len() {
        let mut along = 0.0;
        let mut back = None;
        for j in i + 1..points.len() {
            along += points[j].distance(points[j - 1]);
            if along > longest {
                break;
            }
            let apart = points[i].distance(points[j]);
            if apart < gap && along > 2.2 * apart.max(half_width_m * 4.0) {
                back = Some(j);
            }
        }
        if let Some(j) = back {
            points.drain(i + 1..j);
        }
        i += 1;
    }
}

/// Points at an even spacing, ends kept.
pub(super) fn resample(points: &[Vec2], spacing: f32) -> Vec<Vec2> {
    let total: f32 = points.windows(2).map(|p| p[0].distance(p[1])).sum();
    let count = ((total / spacing.max(0.1)).round() as usize).max(1);
    let mut out = Vec::with_capacity(count + 1);
    let (mut k, mut passed) = (0, 0.0_f32);
    for i in 0..=count {
        let want = total * i as f32 / count as f32;
        while k + 2 < points.len() && passed + points[k].distance(points[k + 1]) < want {
            passed += points[k].distance(points[k + 1]);
            k += 1;
        }
        let run = points[k].distance(points[(k + 1).min(points.len() - 1)]);
        let t = ((want - passed) / run.max(1e-6)).clamp(0.0, 1.0);
        out.push(points[k].lerp(points[(k + 1).min(points.len() - 1)], t));
    }
    out
}

fn shoulder(spec: &RoadSpec) -> f32 {
    spec.half_width_m
        + if spec.bmx.is_some() {
            0.25
        } else {
            spec.shoulder_m
        }
}

fn nearest_routes(height: &HeightField, routes: &[FormedRoute]) -> Vec<Near> {
    let (w, h) = (height.width as i32, height.height as i32);
    let mut near = vec![FAR; height.data.len()];
    for (r, route) in routes.iter().enumerate() {
        // Reach past the ditch so every cell beside the road knows its side.
        let wide = if route.jumps.is_empty() {
            1.0
        } else {
            JUMP_WIDTH
        };
        let radius = shoulder(&route.spec) * wide + DITCH_WIDTH_M + 5.0 * height.cell_size;
        for pair in route.stations.windows(2) {
            let (a, b) = (pair[0].center, pair[1].center);
            let (a, b) = (Vec2::new(a.x, a.z), Vec2::new(b.x, b.z));
            let along = b - a;
            let low = height.world_to_grid(a.min(b) - Vec2::splat(radius));
            let high = height.world_to_grid(a.max(b) + Vec2::splat(radius));
            for z in (low.y.ceil() as i32).max(0)..=(high.y.floor() as i32).min(h - 1) {
                for x in (low.x.ceil() as i32).max(0)..=(high.x.floor() as i32).min(w - 1) {
                    let at = height.cell_world_pos(x as u32, z as u32);
                    let t =
                        ((at - a).dot(along) / along.length_squared().max(1e-9)).clamp(0.0, 1.0);
                    let away = at - (a + along * t);
                    let distance = away.length();
                    let i = (z * w + x) as usize;
                    if distance <= radius && distance < near[i].lateral.abs() {
                        near[i] = Near {
                            route: r as u32,
                            along: pair[0].along_m + (pair[1].along_m - pair[0].along_m) * t,
                            lateral: distance.copysign(away.dot(along.perp())),
                        };
                    }
                }
            }
        }
    }
    near
}

fn station_at(route: &FormedRoute, along: f32) -> usize {
    let last = route.stations.len() - 1;
    ((along / route.length_m * last as f32).round() as usize).min(last)
}

/// Find what drains onto each metre of each route, and which streams cross it.
fn collect_water(
    land: &CarveOutput,
    near: &[Near],
    receiver: &[usize],
    order: &[usize],
    routes: &mut [FormedRoute],
    carve: &CarveConfig,
) {
    let cell_area = f64::from(land.height.cell_size) * f64::from(land.height.cell_size);
    let on_road = |i: usize| {
        near[i].route != u32::MAX
            && near[i].lateral.abs() <= shoulder(&routes[near[i].route as usize].spec)
    };
    let road: Vec<bool> = (0..near.len()).map(on_road).collect();
    let stream = f64::from(carve.channel_area_m2) * 0.6;
    let mut area = vec![cell_area; near.len()];
    let mut arrivals = Vec::new();
    for &i in order.iter().rev() {
        let next = receiver[i];
        if next == i {
            continue;
        }
        if road[next] && !road[i] {
            let passes = area[i] >= stream;
            arrivals.push((next, near[i].lateral, area[i], passes));
            if !passes {
                // The ditch keeps this water; a culvert returns it further on.
                continue;
            }
        }
        area[next] += area[i];
    }
    for (cell, lateral, area, passes) in arrivals {
        let route = &mut routes[near[cell].route as usize];
        let station = station_at(route, near[cell].along);
        let lateral = if lateral.is_finite() {
            lateral
        } else {
            near[cell].lateral
        };
        let side = usize::from(lateral > 0.0);
        if !passes {
            route.stations[station].upslope_m2[side] += area as f32;
            continue;
        }
        let found = route
            .crossings
            .iter_mut()
            .find(|c| c.station.abs_diff(station) < 20);
        match found {
            Some(crossing) => crossing.area_m2 = crossing.area_m2.max(area as f32),
            None => route.crossings.push(WaterCrossing {
                station,
                area_m2: area as f32,
                stream: true,
                outlet_side: -lateral.signum(),
            }),
        }
    }
}

/// Lead ditch water downhill along the route and let it out where a road crew would.
fn run_ditches(route: &mut FormedRoute, shaping: &RouteShaping) {
    let stations = &mut route.stations;
    let last = stations.len() - 1;
    let streams: Vec<usize> = route.crossings.iter().map(|c| c.station).collect();
    let mut order: Vec<usize> = (0..=last).collect();
    order.sort_by(|&a, &b| {
        stations[b]
            .center
            .y
            .total_cmp(&stations[a].center.y)
            .then(a.cmp(&b))
    });
    for side in 0..2 {
        let mut run = vec![0.0_f32; last + 1];
        let mut done = vec![false; last + 1];
        for &i in &order {
            done[i] = true;
            stations[i].ditch_m2[side] += stations[i].upslope_m2[side];
            let water = stations[i].ditch_m2[side];
            let next = [i.checked_sub(1), (i < last).then_some(i + 1)]
                .into_iter()
                .flatten()
                .filter(|&n| !done[n])
                .min_by(|&a, &b| stations[a].center.y.total_cmp(&stations[b].center.y));
            let at_stream = streams.iter().any(|s| s.abs_diff(i) <= 2);
            let full = run[i] >= shaping.culvert_spacing_m;
            if let Some(next) = next
                && !at_stream
                && !full
            {
                stations[next].ditch_m2[side] += water;
                run[next] = run[next].max(run[i] + 1.0);
            } else if !at_stream && water > 150.0 && i > 3 && i + 3 < last {
                route.crossings.push(WaterCrossing {
                    station: i,
                    area_m2: water,
                    stream: false,
                    outlet_side: if side == 0 { 1.0 } else { -1.0 },
                });
            }
        }
    }
    route.crossings.sort_by_key(|c| c.station);
}

pub(super) struct Formed {
    pub footprint: Vec<f32>,
    pub compaction: Vec<f32>,
    pub fill: Vec<f32>,
    pub washed: Vec<f32>,
    /// Wear of the smaller paths.
    pub trodden: Vec<f32>,
}

impl Formed {
    fn new(cells: usize) -> Self {
        let none = || vec![0.0; cells];
        Self {
            footprint: none(),
            compaction: none(),
            fill: none(),
            washed: none(),
            trodden: none(),
        }
    }
}

/// Depth of a ditch that carries the water of `area` square metres.
fn ditch_depth(area: f32, shaping: &RouteShaping) -> f32 {
    shaping.ditch_depth_m
        * smoothstep(20.0, 250.0, area)
        * (0.7 + 0.35 * libm::powf(area / 1000.0, 0.4)).min(2.2)
}

/// Ditch depth per station and side, eased along the road so that a ditch
/// starts and ends as a hollow instead of a slot.
fn ditch_profile(route: &FormedRoute, shaping: &RouteShaping) -> Vec<[f32; 2]> {
    let small = if route.spec.bmx.is_some() { 0.35 } else { 1.0 };
    let mut depth: Vec<[f32; 2]> = route
        .stations
        .iter()
        .map(|s| s.ditch_m2.map(|area| small * ditch_depth(area, shaping)))
        .collect();
    for _ in 0..3 {
        let before = depth.clone();
        for (i, out) in depth.iter_mut().enumerate() {
            let near = &before[i.saturating_sub(3)..(i + 4).min(before.len())];
            for (side, value) in out.iter_mut().enumerate() {
                *value = near.iter().map(|d| d[side]).sum::<f32>() / near.len() as f32;
            }
        }
    }
    depth
}

/// Cut and fill, then let walls and scree answer.
fn grade_routes<F: Fn() -> bool + Sync + ?Sized>(
    land: &mut CarveOutput,
    near: &[Near],
    routes: &[FormedRoute],
    config: &RouteCarveConfig,
    wanted: &F,
) -> Option<Formed> {
    let n = near.len();
    let (w, shaping) = (land.height.width as usize, &config.shaping);
    let cell = land.height.cell_size;
    let mut formed = Formed::new(n);
    let seed = fold_seed_u64(config.carve.bedrock.seed) ^ 0x3D6E_0001;
    let fall_per_m = libm::tanf(shaping.fill_deg.clamp(10.0, 60.0).to_radians());
    // Top of the loose ground that the works add.
    let mut fill_top = vec![f32::NEG_INFINITY; n];
    let mut heap = BinaryHeap::new();
    let mut graded = vec![false; n];
    // The finished surface where the works set it; loose ground stays off it.
    let mut own = vec![f32::NAN; n];
    let ditches: Vec<_> = routes.iter().map(|r| ditch_profile(r, shaping)).collect();
    for i in 0..n {
        let Near {
            route,
            along,
            lateral,
        } = near[i];
        if route == u32::MAX {
            continue;
        }
        let ditches = &ditches[route as usize];
        let route = &routes[route as usize];
        let spec = &route.spec;
        let last = route.stations.len() - 1;
        let at = (along / route.length_m * last as f32).clamp(0.0, last as f32);
        let k = (at as usize).min(last - 1);
        let (a, b, t) = (&route.stations[k], &route.stations[k + 1], at - k as f32);
        if a.bridge || b.bridge {
            continue;
        }
        let mix = |x: f32, y: f32| x + (y - x) * t;
        let world = land.height.cell_world_pos((i % w) as u32, (i / w) as u32);
        // Worn edges wander a little and never run as a ruled line.
        let fray = fractal(world.x, world.y, 7.0, 3, seed) * spec.half_width_m * 0.22;
        let jump = route
            .jumps
            .iter()
            .map(|j| (j.weight(along), j.rise_m(along)))
            .fold((0.0_f32, 0.0_f32), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        let outer = (shoulder(spec) + fray) * (1.0 + (JUMP_WIDTH - 1.0) * jump.0);
        let away = lateral.abs();
        let side = usize::from(lateral > 0.0);
        let held = lateral.clamp(-outer, outer);
        let center = mix(a.center.y, b.center.y);
        let grade = mix(a.grade, b.grade);
        let mut level = center
            - mix(a.bank, b.bank) * held
            - 0.03 * (held.abs() / spec.half_width_m).min(1.0) * held.abs();
        let mut packed = None;
        if let Some(bmx) = spec.bmx {
            let rollers = BmxTrailProfile {
                spacing_m: bmx.spacing_m,
                roller_height_m: bmx.roller_height_m,
                dip_depth_m: bmx.dip_depth_m,
                berm_height_m: bmx.berm_height_m,
            }
            .relief_m(
                BmxSection {
                    station_m: along,
                    length_m: route.length_m,
                    lateral_m: held,
                    half_width_m: spec.half_width_m,
                    curvature: mix(a.curvature, b.curvature),
                    grade,
                },
                fold_seed_u64(spec.seed),
            );
            level += rollers * (1.0 - jump.0) + jump.1;
        } else if route.rough > 0.0 {
            let worn = wear(WearAt {
                along_m: along,
                lateral_m: held,
                half_width_m: spec.half_width_m,
                grade,
                rough: route.rough,
                seed: fold_seed_u64(spec.seed),
                cell_m: cell,
            });
            // The rough parts ease in, so two roads still meet at one level.
            let eased = smoothstep(0.0, 6.0, along.min(route.length_m - along));
            level += worn.relief_m * eased;
            packed = Some(worn.packed);
            if away < outer {
                formed.washed[i] = worn.washed * eased;
            }
        } else if cell < spec.half_width_m * 0.3 {
            // Wheel tracks sink where a steep grade lets rain run along them.
            let track = 1.0 - ((away - spec.half_width_m * 0.45).abs() / 0.35).min(1.0);
            level -= track * (0.04 + 0.10 * smoothstep(0.04, 0.12, grade.abs()));
        }
        let cover = ((outer - away) / cell + 0.5).clamp(0.0, 1.0);
        let ground = land.height.data[i];
        if cover > 0.0 {
            formed.footprint[i] = cover;
            let track =
                1.0 - ((away - spec.half_width_m * 0.45).abs() / spec.half_width_m).min(1.0);
            let ride = if let Some(packed) = packed {
                packed
            } else if spec.bmx.is_some() {
                1.0 - smoothstep(0.35, 1.05, away / (outer - fray))
            } else {
                (1.0 - smoothstep(0.8, 1.05, away / spec.half_width_m)) * (0.55 + 0.45 * track)
            };
            formed.compaction[i] = ride * cover;
            graded[i] = true;
            if cover >= 1.0 {
                own[i] = level;
            }
            if level > ground {
                fill_top[i] = level;
                heap.push(Front {
                    key: -f64::from(level),
                    index: i,
                });
            }
            land.rock.data[i] = land.rock.data[i].min(level);
        } else {
            // The cross-section goes on past the edge for a few cells, so cut
            // and fill meet the ground on a smooth line instead of cell corners.
            let past = away - outer;
            if past < cell * 2.5 && level - past * fall_per_m > ground {
                fill_top[i] = level - past * fall_per_m;
                heap.push(Front {
                    key: -f64::from(fill_top[i]),
                    index: i,
                });
                continue;
            }
            // A ditch only forms where the hill sends water to the road.
            let water = mix(a.ditch_m2[side], b.ditch_m2[side]);
            let width = if spec.bmx.is_some() {
                0.6
            } else {
                DITCH_WIDTH_M
            }
            .max(cell * 1.5);
            // Water scours some stretches and silts up others.
            let scour = fractal(world.x, world.y, 13.0, 3, seed ^ 0x51);
            let spread = fractal(world.x, world.y, 9.0, 3, seed ^ 0x52);
            let deep = mix(ditches[k][side], ditches[k + 1][side]) * (0.95 + 1.3 * scour).clamp(0.3, 1.6)
                // The side of a jump fills the ditch, so water goes around it.
                * (1.0 - jump.0);
            // A shallow ditch is also a narrow one.
            let width = width
                * smoothstep(0.0, 0.3 * shaping.ditch_depth_m, deep).max(0.05)
                * (1.1 + 1.5 * spread).clamp(0.5, 1.8);
            let ditch = deep > 0.02;
            let across = past / width;
            let face = if ditch { past - width } else { past };
            if face >= 0.0 {
                if face < cell * 2.5 {
                    // Blocks fall out of a cut unevenly, so its face is broken.
                    let ragged = fractal(world.x, world.y, 2.2, 3, seed ^ 0x53);
                    let bed = level + face * CUT_FACE * (1.0 + 1.1 * ragged).max(0.35);
                    land.rock.data[i] = land.rock.data[i].min(bed);
                }
                continue;
            }
            // Rounded at the bed and at both rims.
            let hollow = 0.5 - 0.5 * libm::cosf(std::f32::consts::TAU * across);
            let bed = level - deep * hollow;
            graded[i] = true;
            land.rock.data[i] = land.rock.data[i].min(bed);
            formed.washed[i] =
                hollow * smoothstep(100.0, 6_000.0, water).max(0.25) * smoothstep(0.0, 0.2, deep);
        }
    }

    wanted().then_some(())?;
    let bedrock = Bedrock::new(config.carve.bedrock);
    let before = land.rock.data.clone();
    lay_back_walls_while(
        &mut land.rock,
        &bedrock,
        &config.carve,
        shaping.cut_steepness.max(1.0),
        wanted,
    )
    .then_some(())?;
    // Scree treats the road as it treats a stream: crews and water clear it.
    let blocked: Vec<f32> = values(&land.channel)
        .into_iter()
        .zip(&graded)
        .map(|(c, &g)| if g { 1.0 } else { c })
        .collect();
    let mut scree = shed_scree(&land.rock, &blocked, &config.carve);
    wanted().then_some(())?;
    for i in 0..n {
        if graded[i] {
            scree[i] = 0.0;
        } else if land.rock.data[i] < before[i] {
            // A fresh face has not shed yet; it keeps only what already lay there.
            scree[i] = scree[i].min(land.scree_m.get_f32((i % w) as u32, (i / w) as u32));
        }
        land.height.data[i] = land.rock.data[i] + scree[i];
    }
    spread_down(&land.height.data, w, &mut fill_top, heap, fall_per_m * cell);
    wanted().then_some(())?;
    for i in 0..n {
        if own[i].is_finite() {
            fill_top[i] = own[i];
        }
        let added = fill_top[i] - land.height.data[i];
        // The cut side of the road stays a cut: its ditch is not filled again.
        if added > 0.0 && !(graded[i] && formed.footprint[i] == 0.0) {
            formed.fill[i] = added;
            land.height.data[i] = fill_top[i];
        }
    }
    Some(formed)
}

/// Water let out below the road cuts down the slope until it meets a stream.
fn wash_gullies(
    land: &mut CarveOutput,
    formed: &mut Formed,
    receiver: &[usize],
    routes: &[FormedRoute],
    shaping: &RouteShaping,
    seed: u32,
) {
    if shaping.washout <= 0.0 {
        return;
    }
    let w = land.height.width as usize;
    let cell = land.height.cell_size;
    let bounds = (land.height.bounds_min, land.height.bounds_max());
    let world =
        |i: usize, land: &CarveOutput| land.height.cell_world_pos((i % w) as u32, (i / w) as u32);
    let mut reaches: Vec<Reach> = Vec::new();
    for route in routes {
        for crossing in route.crossings.iter().filter(|c| !c.stream) {
            let station = &route.stations[crossing.station];
            if station.bridge {
                continue;
            }
            let depth = shaping.washout * 0.55 * libm::powf(crossing.area_m2 / 1000.0, 0.4);
            let depth = depth.min(3.0);
            let across = station.tangent.perp() * crossing.outlet_side;
            let center = Vec2::new(station.center.x, station.center.z);
            // Start at the edge of the road, so a strong outlet bites into it.
            let edge = shoulder(&route.spec);
            let mut line = vec![center + across * edge, center + across * (edge + 2.5)];
            if line
                .iter()
                .any(|p| p.cmplt(bounds.0).any() || p.cmpgt(bounds.1).any())
            {
                continue;
            }
            let start = land
                .height
                .world_to_grid(center + across * (edge + 5.0).max(edge + 2.0 * cell));
            let (x, z) = (start.x.round(), start.y.round());
            if x < 0.0 || z < 0.0 || x >= w as f32 || z >= land.height.height as f32 {
                continue;
            }
            let mut i = z as usize * w + x as usize;
            let reach = 60.0 + 9.0 * libm::sqrtf(crossing.area_m2);
            let mut passed = 0.0;
            while passed < reach {
                let at = world(i, land);
                passed += at.distance(line[line.len() - 1]);
                line.push(at);
                let (x, z) = ((i % w) as u32, (i / w) as u32);
                let next = receiver[i];
                if land.channel.get_f32(x, z) > 0.25 || next == i || formed.footprint[next] > 0.0 {
                    break;
                }
                i = next;
            }
            // The flow tree steps from cell to cell; the gully is a smooth line.
            let mut line = resample(&line, 1.5_f32.max(cell));
            for _ in 0..5 {
                let before = line.clone();
                for i in 1..before.len().saturating_sub(1) {
                    line[i] = before[i] * 0.5 + (before[i - 1] + before[i + 1]) * 0.25;
                }
            }
            let joined = passed < reach;
            let seed = seed ^ (crossing.station as u32).wrapping_mul(0x9E37_79B1);
            let main = cut_line(
                &land.height,
                &line,
                depth,
                [6.0, 0.55, reach],
                seed,
                &mut reaches,
            );
            branch_gully(&land.height, &line, &main, joined, seed, &mut reaches);
        }
    }
    dig(land, formed, &reaches, seed);
}

/// Turn a line into gully pieces and return the depth at each point. `fade` is
/// the run over which it deepens, the share of its reach where it starts to
/// silt up, and that reach.
fn cut_line(
    height: &HeightField,
    line: &[Vec2],
    depth: f32,
    fade: [f32; 3],
    seed: u32,
    reaches: &mut Vec<Reach>,
) -> Vec<f32> {
    let mut depths = Vec::with_capacity(line.len());
    let (mut along, mut bed) = (0.0, f32::INFINITY);
    let mut previous: Option<(Vec2, f32, f32, f32)> = None;
    for (k, &at) in line.iter().enumerate() {
        if k > 0 {
            along += at.distance(line[k - 1]);
        }
        let ground = height.sample_bilinear(at);
        // Steep ground is scoured; where the slope eases the water drops soil.
        let ahead = line[(k + 4).min(line.len() - 1)];
        let run = at.distance(ahead).max(1.0);
        let slope = (ground - height.sample_bilinear(ahead)) / run;
        let scour = 0.35 + 0.85 * smoothstep(0.02, 0.28, slope);
        let uneven = 1.0 + 0.9 * fractal(at.x, at.y, 17.0, 3, seed);
        let share = smoothstep(-fade[0], fade[0], along)
            * (1.0 - smoothstep(fade[1], 1.0, along / fade[2].max(1.0)));
        let deep = depth * share * scour * uneven.max(0.3);
        // Pools and steps are allowed, water never has to climb far.
        bed = (ground - deep).min(bed + 0.12);
        let wide = (0.40 + 0.75 * fractal(at.x, at.y, 11.0, 3, seed ^ 0xB2)).max(0.12);
        let half_width = wide * deep * (1.0 + 0.8 * (1.0 - scour)) + 0.08;
        if let Some((from, level, was, width)) = previous {
            reaches.push(Reach {
                from,
                to: at,
                height: [level, bed],
                half_width: 0.5 * (width + half_width),
                strength: 0.5 * (was + deep),
            });
        }
        previous = Some((at, bed, deep, half_width));
        depths.push(deep);
    }
    depths
}

/// Rills that join a gully from the sides, and the fingers it ends in.
fn branch_gully(
    height: &HeightField,
    line: &[Vec2],
    depths: &[f32],
    joined: bool,
    seed: u32,
    reaches: &mut Vec<Reach>,
) {
    let last = line.len() - 1;
    if last < 6 {
        return;
    }
    let chance = |k: usize, n: i32| hash2_unit(k as i32, n, seed);
    let curve = |from: Vec2, middle: Vec2, to: Vec2| -> Vec<Vec2> {
        (0..=10)
            .map(|i| {
                let t = i as f32 / 10.0;
                from.lerp(middle, t).lerp(middle.lerp(to, t), t)
            })
            .collect()
    };
    let mut k = 4;
    while k < last {
        let flow = (line[k + 1] - line[k - 1]).normalize_or(Vec2::X);
        let side = if chance(k, 1) > 0.5 { 1.0 } else { -1.0 };
        let out = flow.perp() * side;
        let long = 5.0 + 13.0 * chance(k, 2);
        let from = line[k] + out * long * 0.62 - flow * long * 0.78;
        let inside = from.cmpge(height.bounds_min).all() && from.cmple(height.bounds_max()).all();
        if inside
            && depths[k] > 0.12
            && height.sample_bilinear(from) > height.sample_bilinear(line[k]) + 0.02 * long
        {
            let middle = line[k] + out * long * 0.15 - flow * long * (0.3 + 0.3 * chance(k, 3));
            let rill = curve(from, middle, line[k]);
            // Starts as nothing and deepens all the way down to the gully.
            let share = 0.45 + 0.35 * chance(k, 4);
            for (i, pair) in rill.windows(2).enumerate() {
                let deep = |i: usize| depths[k] * share * i as f32 / 10.0;
                let level = |p: Vec2, i: usize| height.sample_bilinear(p) - deep(i);
                reaches.push(Reach {
                    from: pair[0],
                    to: pair[1],
                    height: [level(pair[0], i), level(pair[1], i + 1)],
                    half_width: 0.3 * deep(i + 1) + 0.05,
                    strength: deep(i + 1),
                });
            }
        }
        k += 3 + (7.0 * chance(k, 5)) as usize;
    }
    if joined {
        return;
    }
    let split = last * 6 / 10;
    let flow = (line[split] - line[split - 2]).normalize_or(Vec2::X);
    for side in [-1.0, 1.0] {
        let long = 9.0 + 9.0 * chance(split, 6 + side as i32);
        let middle = line[split] + flow * long * 0.5;
        let to = middle + (flow + flow.perp() * side * 0.75) * long * 0.5;
        let finger = curve(line[split], middle, to);
        cut_line(
            height,
            &finger,
            depths[split] * 0.8,
            [0.1, 0.0, long],
            seed ^ 0x77,
            reaches,
        );
    }
}

/// Lower the ground to the gullies, with banks of uneven steepness and soft rims.
fn dig(land: &mut CarveOutput, formed: &mut Formed, reaches: &[Reach], seed: u32) {
    let cell = land.height.cell_size;
    let (cols, rows) = (land.height.width as i32, land.height.height as i32);
    // Lowest bank over every cell first, so overlapping pieces count once.
    let mut banks: BTreeMap<usize, (f32, f32)> = BTreeMap::new();
    for reach in reaches {
        if reach.strength < 0.02 {
            continue;
        }
        let radius = (reach.half_width + 3.2 * reach.strength).max(cell * 1.1);
        let low = land
            .height
            .world_to_grid(reach.from.min(reach.to) - Vec2::splat(radius));
        let high = land
            .height
            .world_to_grid(reach.from.max(reach.to) + Vec2::splat(radius));
        let along = reach.to - reach.from;
        for z in (low.y.ceil() as i32).max(0)..=(high.y.floor() as i32).min(rows - 1) {
            for x in (low.x.ceil() as i32).max(0)..=(high.x.floor() as i32).min(cols - 1) {
                let at = land.height.cell_world_pos(x as u32, z as u32);
                let t = ((at - reach.from).dot(along) / along.length_squared().max(1e-6))
                    .clamp(0.0, 1.0);
                let distance = at.distance(reach.from + along * t);
                if distance > radius {
                    continue;
                }
                let steep = (0.85 + 0.9 * fractal(at.x, at.y, 6.0, 2, seed)).clamp(0.45, 1.5);
                let bed = reach.height[0] + (reach.height[1] - reach.height[0]) * t;
                let level = bed + (distance - reach.half_width).max(0.0) * steep;
                let entry = banks
                    .entry((z * cols + x) as usize)
                    .or_insert((f32::MAX, 0.0));
                entry.0 = entry.0.min(level);
                entry.1 = entry.1.max(reach.strength);
            }
        }
    }
    for (i, (level, strength)) in banks {
        let ground = land.height.data[i];
        let soft = 0.10 + 0.45 * strength;
        // Smooth minimum of ground and bank.
        let t = (0.5 + 0.5 * (level - ground) / soft).clamp(0.0, 1.0);
        let lower = level + (ground - level) * t - soft * t * (1.0 - t);
        if lower >= ground {
            continue;
        }
        land.height.data[i] = lower;
        land.rock.data[i] = land.rock.data[i].min(lower);
        formed.fill[i] = formed.fill[i].min((lower - land.rock.data[i]).max(0.0));
        let wet = smoothstep(0.1, 0.9, (ground - lower) / strength.max(0.1))
            * smoothstep(0.0, 0.5, strength);
        formed.washed[i] = formed.washed[i].max(wet);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landform::carve_bedrock;
    use crate::layered_erosion::{ErosionMasks, LayeredErosionConfig, erode_layered};
    use foreplay_ir::road::BmxTrailProfile as Trail;

    /// A hillside that falls toward positive z, with low waves along x.
    fn hillside(res: u32) -> HeightField {
        let mut f = HeightField::new(res, res, Vec2::ZERO, 256.0 / (res - 1) as f32).unwrap();
        for z in 0..res {
            for x in 0..res {
                let p = f.cell_world_pos(x, z);
                f.set(x, z, 140.0 - 0.22 * p.y + 2.5 * libm::sinf(p.x * 0.05));
            }
        }
        f
    }

    fn config(follow_land: bool) -> RouteCarveConfig {
        RouteCarveConfig {
            carve: CarveConfig {
                channel_area_m2: 9_000.0,
                headward_reach_m: 300.0,
                outlet_drop_m: 4.0,
                ..Default::default()
            },
            routes: vec![LandRoute {
                spec: RoadSpec {
                    points_m: vec![[12.0, 0.0, 120.0], [244.0, 0.0, 130.0]],
                    ..Default::default()
                },
                follow_land,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn no_routes_leaves_the_carved_land_as_it_was() {
        let ground = hillside(97);
        let settings = RouteCarveConfig {
            routes: Vec::new(),
            ..config(true)
        };
        let formed = carve_with_routes(&ground, &settings).unwrap();
        assert_eq!(
            formed.land,
            carve_bedrock(&ground, &settings.carve).unwrap()
        );
    }

    #[test]
    fn stations_match_the_ground_and_hold_the_grade() {
        let ground = hillside(385);
        let formed = carve_with_routes(&ground, &config(true)).unwrap();
        let route = &formed.routes[0];
        for pair in route.stations.windows(2) {
            assert!(pair[1].along_m - pair[0].along_m <= 1.05);
        }
        assert!(route.stations.iter().all(|s| s.grade.abs() <= 0.121));
        // Away from gullies and rut texture the centre line is the terrain.
        for s in route.stations.iter().step_by(7) {
            let at = Vec2::new(s.center.x, s.center.z);
            let gap = (formed.land.height.sample_bilinear(at) - s.center.y).abs();
            assert!(gap < 0.2, "{gap} m at {}", s.along_m);
        }
        route.spec.validate().unwrap();
    }

    #[test]
    fn the_uphill_side_brings_the_water_and_culverts_let_it_out_below() {
        let ground = hillside(385);
        let formed = carve_with_routes(&ground, &config(false)).unwrap();
        let route = &formed.routes[0];
        let total = |side: usize| {
            route
                .stations
                .iter()
                .map(|s| s.upslope_m2[side])
                .sum::<f32>()
        };
        // The route runs along +x, so the hill (low z) is on the negative side.
        assert!(total(0) > 10.0 * total(1), "{} {}", total(0), total(1));
        let culverts: Vec<_> = route.crossings.iter().filter(|c| !c.stream).collect();
        assert!(!culverts.is_empty());
        assert!(culverts.iter().any(|c| c.outlet_side > 0.0));
        // Every drop that reaches the uphill ditch belongs to the hill above it.
        assert!(total(0) < 256.0 * 135.0);
        assert!(formed.washed.get_f32(0, 0) < 0.01);
    }

    #[test]
    fn a_cut_wall_and_a_fill_slope_keep_their_angles() {
        // A steady plane, no streams and a straight bench across it.
        let mut ground = HeightField::new(257, 257, Vec2::ZERO, 0.5).unwrap();
        for z in 0..257 {
            for x in 0..257 {
                ground.set(x, z, 100.0 - 0.3 * z as f32 * 0.5);
            }
        }
        let mut settings = config(false);
        settings.carve.channel_area_m2 = 1.0e7;
        settings.carve.scree = 0.0;
        settings.shaping.washout = 0.0;
        settings.routes[0].spec.points_m = vec![[4.0, 0.0, 64.0], [124.0, 0.0, 64.0]];
        let formed = carve_with_routes(&ground, &settings).unwrap();
        let fill = (0..257)
            .map(|z| formed.fill_m.get_f32(128, z))
            .fold(0.0_f32, f32::max);
        let cut = (0..257)
            .map(|z| formed.land.cut_m.get_f32(128, z))
            .fold(0.0_f32, f32::max);
        assert!(fill > 0.3 && cut > 0.3, "fill {fill}, cut {cut}");
        let limit = libm::tanf(settings.shaping.fill_deg.to_radians()) * 1.02;
        for z in 0..256 {
            if formed.fill_m.get_f32(128, z) > 0.0 && formed.fill_m.get_f32(128, z + 1) > 0.0 {
                let h = |z| formed.land.height.get(128, z).unwrap();
                assert!((h(z) - h(z + 1)) / 0.5 <= limit);
            }
        }
    }

    #[test]
    fn a_trail_keeps_its_rollers_and_erosion_leaves_the_surface_alone() {
        let ground = hillside(385);
        let mut settings = config(true);
        settings.routes[0].max_grade = 0.18;
        settings.routes[0].spec = RoadSpec {
            points_m: vec![[20.0, 0.0, 60.0], [230.0, 0.0, 190.0]],
            material: foreplay_ir::road::RoadMaterial::Dirt,
            half_width_m: 0.9,
            bmx: Some(Trail::default()),
            ..Default::default()
        };
        let formed = carve_with_routes(&ground, &settings).unwrap();
        let highest = formed.routes[0]
            .stations
            .iter()
            .map(|s| {
                let at = Vec2::new(s.center.x, s.center.z);
                formed.land.height.sample_bilinear(at) - s.center.y
            })
            .fold(0.0_f32, f32::max);
        assert!(highest > 0.1, "rollers rise {highest} m");
        let change = formed.erosion_change().unwrap();
        let worn = erode_layered(
            &formed.land.height,
            &LayeredErosionConfig::default(),
            &ErosionMasks {
                change: Some(&change),
                ..Default::default()
            },
        )
        .unwrap();
        for (i, before) in formed.land.height.data.iter().enumerate() {
            if formed.footprint.get_f32(i as u32 % 385, i as u32 / 385) >= 1.0 {
                assert_eq!(*before, worn.height.data[i]);
            }
        }
    }

    #[test]
    fn a_route_does_not_run_into_a_pin_and_back_out() {
        let mut line = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(40.0, 0.0),
        ];
        for (x, z) in [(41.0, 10.0), (42.0, 20.0), (43.0, 10.0), (44.0, 0.0)] {
            line.push(Vec2::new(x, z));
        }
        line.push(Vec2::new(80.0, 0.0));
        cut_spurs(&mut line, 1.2);
        assert!(line.iter().all(|p| p.y < 1.0), "{line:?}");
        assert_eq!((line[0].x, line[line.len() - 1].x), (0.0, 80.0));
        // A wide switchback stays.
        let bend = vec![
            Vec2::ZERO,
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0, 14.0),
            Vec2::new(0.0, 14.0),
        ];
        let mut kept = bend.clone();
        cut_spurs(&mut kept, 1.2);
        assert_eq!(kept, bend);
    }

    #[test]
    fn the_same_request_gives_the_same_land() {
        let ground = hillside(129);
        let first = carve_with_routes(&ground, &config(true)).unwrap();
        assert_eq!(first, carve_with_routes(&ground, &config(true)).unwrap());
    }
}
