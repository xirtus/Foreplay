// SPDX-License-Identifier: MPL-2.0

//! Gravel approaches and an independent stone causeway deck above the Rainline creek.

use std::sync::OnceLock;

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::{
    ROAD_TERRAIN_PROPERTY, RoadCrossingKind, RoadCrossingSpec, RoadMaterial, RoadSpec, RoadTerrain,
};
use foreplay_ir::{EditorCommand, IrScene, NodeId};
use foreplay_player::road_neptune::{RoadNeptuneReceipt, transfer_road_outlet_to_neptune};
use foreplay_terrain::landform::{WearAt, Worn, wear};
use foreplay_terrain::roads::authored::{AuthoredRoad, cook_bound_network, cook_bound_road};
use foreplay_terrain::roads::crossing::{
    CookedRoadCrossing, RoadSupportLayer, cook_bound_crossing,
};
use foreplay_terrain::roads::surface_state::{RoadDrainOutlet, RoadRainStep, RoadSurfaceState};
use neptune::ShallowWaterGrid;

use super::{Mesh, Vertex, river_surface, river_x, terrain_height};

mod live_ditch;

pub use live_ditch::LiveDitch;

const CROSSING_Z: f32 = 20.0;
const HALF_SPAN: f32 = 5.9;
const HALF_WIDTH: f32 = 1.87;
const EDGE: f32 = 2.17;
const DECK_THICKNESS: f32 = 0.37;
const ABUTMENT_TRANSITION: f32 = 2.85;
const GRAVEL: u32 = 5;
const MASONRY: u32 = 6;
pub const PAVEMENT: u32 = 31;
// The pavement material's vertex parameters are half width (m), center
// marking opacity, and dampness. This narrow forest road has no center stripe.
const PAVEMENT_PARAMS: [f32; 3] = [HALF_WIDTH, 0.0, 0.72];
const BED_SUPPORT_ID: NodeId = NodeId::new(1, 1).unwrap();
const EAST_ROAD_ID: NodeId = NodeId::new(2, 1).unwrap();
const DECK_SUPPORT_ID: NodeId = NodeId::new(4, 1).unwrap();
const WEST_OUTFALL_NAME: &str = "west-abutment-outfall";
const WEST_OUTFALL_CELL: [u32; 2] = [36, 318];
const WEST_OUTFALL_XZ: Vec2 = Vec2::new(0.14, 22.18);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Support {
    pub id: NodeId,
    pub layer: RoadSupportLayer,
    pub height_m: f32,
}

struct Road {
    west: AuthoredRoad,
    east: AuthoredRoad,
    crossing: CookedRoadCrossing,
    deck_y: f32,
    terrain: RoadTerrain,
    west_spec: RoadSpec,
    east_spec: RoadSpec,
    crossing_spec: RoadCrossingSpec,
}

/// How worn the gravel approaches are: 0 is freshly graded, 1 is hard to drive.
const ROUGH: f32 = 0.92;
/// Added to the wheel distance in a vertex, so that 0 means "no wheels here" (m).
const WHEEL_KEY: f32 = 10.0;

static PAVED_REVIEW: OnceLock<()> = OnceLock::new();

pub fn select_paved_review() {
    PAVED_REVIEW.get_or_init(|| ());
}

/// The nearest place beside the road for something `radius_m` wide, with a car's mirror to spare.
pub fn beside_road(point: Vec2, radius_m: f32) -> Vec2 {
    let Ok(road) = road() else {
        return point;
    };
    let mut at = point;
    // a bend can push it from one stretch towards the other, so look again
    for _ in 0..4 {
        for approach in [&road.west, &road.east] {
            let Some(near) = approach.centerline.closest_sample(at) else {
                continue;
            };
            let short = EDGE + 0.35 + radius_m - near.signed_dist.abs();
            if short > 0.0 {
                let ahead = approach
                    .centerline
                    .closest_sample(at + Vec2::X * 0.05)
                    .map_or(0.0, |n| n.signed_dist.abs() - near.signed_dist.abs());
                let across = approach
                    .centerline
                    .closest_sample(at + Vec2::Y * 0.05)
                    .map_or(0.0, |n| n.signed_dist.abs() - near.signed_dist.abs());
                at += Vec2::new(ahead, across).normalize_or(Vec2::X) * short;
            }
        }
    }
    at
}

pub fn scan_clears_paved_road(point: Vec2, radius_m: impl FnOnce() -> f32) -> bool {
    if PAVED_REVIEW.get().is_none() {
        return true;
    }
    clears_causeway(point, radius_m())
}

/// Leave room for an entire deformable footprint outside both approaches and deck.
pub(super) fn clears_causeway(point: Vec2, radius_m: f32) -> bool {
    let Ok(road) = road() else {
        return false;
    };
    let center = river_x(CROSSING_Z);
    let bridge_point = Vec2::new(
        point.x.clamp(
            center - HALF_SPAN - ABUTMENT_TRANSITION,
            center + HALF_SPAN + ABUTMENT_TRANSITION,
        ),
        CROSSING_Z,
    );
    let clearance = HALF_WIDTH + radius_m;
    point.distance(bridge_point) > clearance
        && [&road.west, &road.east].into_iter().all(|approach| {
            approach
                .centerline
                .closest_sample(point)
                .is_none_or(|section| section.signed_dist.abs() > clearance)
        })
}

fn road() -> Result<&'static Road, String> {
    static GRAVEL_ROAD: OnceLock<Result<Road, String>> = OnceLock::new();
    static PAVED_ROAD: OnceLock<Result<Road, String>> = OnceLock::new();
    if PAVED_REVIEW.get().is_some() {
        PAVED_ROAD.get_or_init(|| cook(RoadMaterial::Asphalt))
    } else {
        GRAVEL_ROAD.get_or_init(|| cook(RoadMaterial::Gravel))
    }
    .as_ref()
    .map_err(Clone::clone)
}

fn cook(material: RoadMaterial) -> Result<Road, String> {
    let center = river_x(CROSSING_Z);
    let west_end = Vec2::new(center - HALF_SPAN, CROSSING_Z);
    let east_start = Vec2::new(center + HALF_SPAN, CROSSING_Z);
    let west = [
        Vec2::new(-23.6, 43.3),
        Vec2::new(-16.6, 33.8),
        Vec2::new(-10.2, 25.4),
        west_end - Vec2::new(4.5, -0.65),
        west_end - Vec2::X * ABUTMENT_TRANSITION,
    ];
    let east = [
        east_start + Vec2::X * ABUTMENT_TRANSITION,
        east_start + Vec2::new(5.4, -0.75),
        Vec2::new(17.6, 15.4),
        Vec2::new(21.7, 6.9),
        Vec2::new(22.5, -3.8),
        Vec2::new(25.0, -13.3),
    ];
    // Make the single span fit both bank contacts and the actual terrain
    // underneath; retain a separate space for the active creek under it.
    let water_high = river_surface(CROSSING_Z - EDGE).max(river_surface(CROSSING_Z + EDGE));
    let mut deck_y = (water_high + 1.40)
        .max(terrain_height(west_end.x, west_end.y) + 0.10)
        .max(terrain_height(east_start.x, east_start.y) + 0.10);
    for z in -7..=7 {
        for x in -15..=15 {
            let ground = terrain_height(center + 0.4 * x as f32, CROSSING_Z + 0.4 * z as f32);
            deck_y = deck_y.max(ground + DECK_THICKNESS + 0.13);
        }
    }

    // Hand-plan bank transitions, then give the engine road cooker the
    // shared pregraded terrain. RoadSpec fits the final longitudinal grade,
    // crown, camber, shoulder and rut relief against this ground.
    let west_profile = grade_profile(&west, false, deck_y);
    let east_profile = grade_profile(&east, true, deck_y);
    const ORIGIN: [f32; 2] = [-32.0, -21.0];
    const WIDTH: u32 = 67;
    const HEIGHT: u32 = 73;
    let mut heights_m = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for row in 0..HEIGHT {
        let z = ORIGIN[1] + row as f32;
        for column in 0..WIDTH {
            let x = ORIGIN[0] + column as f32;
            let mut height = terrain_height(x, z);
            let pos = Vec2::new(x, z);
            for (line, profile, bank_weight) in [
                (
                    west.as_slice(),
                    west_profile.as_slice(),
                    smooth((west_end.x - 0.30 - x) / 1.1),
                ),
                (
                    east.as_slice(),
                    east_profile.as_slice(),
                    smooth((x - east_start.x - 0.30) / 1.1),
                ),
            ] {
                let (distance, target) = project_profile(pos, line, profile);
                let weight = bank_weight * (1.0 - smooth((distance - HALF_WIDTH - 0.55) / 3.3));
                height += weight * (target - height);
            }
            heights_m.push(height);
        }
    }
    let terrain = RoadTerrain {
        width: WIDTH,
        height: HEIGHT,
        origin_xz_m: ORIGIN,
        cell_size_m: 1.0,
        heights_m,
    };
    let approach_spec = |control: &[Vec2], seed| RoadSpec {
        points_m: control.iter().map(|v| [v.x, 0.0, v.y]).collect(),
        material,
        half_width_m: HALF_WIDTH,
        shoulder_m: 0.48,
        apron_m: 1.4,
        seed,
        ..RoadSpec::default()
    };
    let west_spec = approach_spec(&west, 0x39cf);
    let east_spec = approach_spec(&east, 0x6ad5);
    let crossing_spec = RoadCrossingSpec {
        start_m: [west_end.x, deck_y, CROSSING_Z],
        end_m: [east_start.x, deck_y, CROSSING_Z],
        half_width_m: EDGE,
        kind: RoadCrossingKind::Bridge {
            thickness_m: DECK_THICKNESS,
        },
    };
    Ok(Road {
        west: cook_bound_road(&terrain, &west_spec)
            .map_err(|error| format!("Rainline west approach: {error}"))?,
        east: cook_bound_road(&terrain, &east_spec)
            .map_err(|error| format!("Rainline east approach: {error}"))?,
        crossing: cook_bound_crossing(&terrain, &crossing_spec)
            .map_err(|error| format!("Rainline crossing: {error}"))?,
        deck_y,
        terrain,
        west_spec,
        east_spec,
        crossing_spec,
    })
}

/// Save the road and deck fixture with the same stable IDs used by native support probes.
pub fn fixture_fscn() -> Result<String, String> {
    let road = road()?;
    let mut scene = IrScene::new("Rainline Causeway support fixture");
    for (id, label, spec) in [
        (
            BED_SUPPORT_ID,
            "West approach and shared bed",
            &road.west_spec,
        ),
        (EAST_ROAD_ID, "East approach", &road.east_spec),
    ] {
        let EditorCommand::InsertNode { mut node } = spec.insert_command(id, label.into(), None)?
        else {
            return Err("Rainline road fixture needs an insert command".into());
        };
        node.properties
            .insert(ROAD_TERRAIN_PROPERTY.into(), road.terrain.to_value()?);
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .map_err(|err| err.to_string())?;
    }
    road.crossing_spec
        .insert_command(DECK_SUPPORT_ID, "Causeway deck".into(), &road.terrain)?
        .apply(&mut scene)
        .map_err(|err| err.to_string())?;
    let fscn = scene.to_fscn_string();
    let reopened = IrScene::from_fscn_str(&fscn).map_err(|err| err.to_string())?;
    let read_road = |id| {
        reopened
            .nodes
            .get(&id)
            .ok_or_else(|| "Rainline road fixture lost a stable node ID".to_owned())
            .and_then(RoadSpec::from_node)
    };
    let read_crossing = reopened
        .nodes
        .get(&DECK_SUPPORT_ID)
        .ok_or_else(|| "Rainline road fixture lost its deck ID".to_owned())
        .and_then(RoadCrossingSpec::from_node)?;
    if read_road(BED_SUPPORT_ID)? != road.west_spec
        || read_road(EAST_ROAD_ID)? != road.east_spec
        || read_crossing != road.crossing_spec
    {
        return Err("Rainline support fixture changed its authored geometry after reload".into());
    }
    Ok(fscn)
}

/// Model one minute of rain on the west approach and transfer its discharge
/// into the exact cell of the creek grid owned by the water renderer.
pub fn apply_runoff(
    grid: &mut ShallowWaterGrid,
) -> Result<(RoadSurfaceState, RoadNeptuneReceipt), String> {
    let road = road()?;
    let outlet = LiveDitch::original_outlet();
    let [x, z] = WEST_OUTFALL_CELL.map(|value| value as usize);
    if x >= grid.width
        || z >= grid.height
        || !grid.cell_size.is_finite()
        || grid.cell_size <= 0.0
        || grid.cell_world_center(x, z).distance(outlet.receiver_xz) > 0.01
    {
        return Err(format!("Rainline {WEST_OUTFALL_NAME} creek cell moved"));
    }
    let current_depth = grid.water_depth[z * grid.width + x];
    let network = cook_bound_network(&road.terrain, std::slice::from_ref(&road.west_spec))
        .map_err(|error| error.to_string())?;
    let mut state = RoadSurfaceState::from_network(
        &network,
        &[RoadDrainOutlet {
            inlet_xz_m: outlet.inlet_xz.to_array(),
            receiver_xyz_m: [
                outlet.receiver_xz.x,
                grid.surface_elevation(x, z),
                outlet.receiver_xz.y,
            ],
        }],
    )
    .map_err(|error| format!("Rainline {WEST_OUTFALL_NAME}: {error}"))?;
    let mut rainfall_m3 = 0.0;
    let mut infiltrated_m3 = 0.0;
    for _ in 0..60 {
        let pulse = state
            .step_water(RoadRainStep {
                dt_s: 1.0,
                rain_m_per_s: 0.000_043,
                infiltration_m_per_s: 0.000_004,
                evaporation_m_per_s: 0.0,
            })
            .map_err(|error| error.to_string())?;
        rainfall_m3 += pulse.rainfall_m3;
        infiltrated_m3 += pulse.infiltrated_m3;
    }
    let receipt = transfer_road_outlet_to_neptune(
        &mut state,
        0,
        grid,
        WEST_OUTFALL_CELL,
        current_depth + 0.025,
    )?;
    let stored_m3 = state.stored_water_m3();
    let error =
        (rainfall_m3 - infiltrated_m3 - stored_m3 - receipt.remaining_m3 - receipt.accepted_m3)
            .abs();
    if error > 1e-10 || receipt.accepted_m3 <= 0.0 {
        return Err(format!(
            "Rainline {WEST_OUTFALL_NAME} invalid transfer: {receipt:?}, mass error {error}"
        ));
    }
    println!(
        "Rainline {WEST_OUTFALL_NAME} {:?}: rain={rainfall_m3:.6} m³, infiltration={infiltrated_m3:.6} m³, stored={stored_m3:.6} m³, queued={:.6} m³, creek={:.6} m³ [{:.4}→{:.4} m]",
        receipt.owned_cell,
        receipt.remaining_m3,
        receipt.accepted_m3,
        receipt.previous_depth_m,
        receipt.depth_m,
    );
    Ok((state, receipt))
}

pub(super) fn validate_runoff(state: &RoadSurfaceState) -> Result<(), String> {
    let road = road()?;
    let network = cook_bound_network(&road.terrain, std::slice::from_ref(&road.west_spec))
        .map_err(|error| error.to_string())?;
    state
        .validate_against(&network)
        .map_err(|error| error.to_string())
}

fn grade_profile(line: &[Vec2], starts_at_deck: bool, deck_y: f32) -> Vec<f32> {
    let mut elevations: Vec<_> = line.iter().map(|p| terrain_height(p.x, p.y)).collect();
    let last = line.len() - 1;
    let endpoint = if starts_at_deck { 0 } else { last };
    // The gravel crown on the approaches meets the causeway's paved deck.
    elevations[endpoint] = deck_y - HALF_WIDTH * 0.025;
    for offset in 1..=last {
        let (current, prev) = if starts_at_deck {
            (offset, offset - 1)
        } else {
            (last - offset, last - offset + 1)
        };
        let rise = line[current].distance(line[prev]) * if offset == 1 { 0.035 } else { 0.078 };
        elevations[current] =
            elevations[current].clamp(elevations[prev] - rise, elevations[prev] + rise);
    }
    elevations
}

fn project_profile(p: Vec2, line: &[Vec2], h: &[f32]) -> (f32, f32) {
    line.windows(2)
        .zip(h.windows(2))
        .map(|(ends, y)| {
            let delta = ends[1] - ends[0];
            let t = ((p - ends[0]).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
            (p.distance(ends[0] + delta * t), y[0] + (y[1] - y[0]) * t)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("each approach has two or more control points")
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn deck_join(point: Vec2) -> f32 {
    let landward = (point.x - river_x(CROSSING_Z)).abs() - HALF_SPAN;
    if landward < -0.05 {
        return 0.0;
    }
    let across = (point.y - CROSSING_Z).abs();
    (1.0 - smooth(landward / ABUTMENT_TRANSITION)) * (1.0 - smooth((across - 1.73) / 0.53))
}

fn approach_height(approach: &AuthoredRoad, point: Vec2, deck_y: f32) -> Option<f32> {
    let cooked = approach.sample_height(point)?;
    Some(cooked + (deck_y - cooked) * deck_join(point))
}

/// What wheels and rain have done to an approach at `point`: ruts, potholes, humps, rain
/// channels. One shape for the picture, for feet and for wheels.
fn worn(road: &Road, approach: &AuthoredRoad, point: Vec2) -> Worn {
    let west = std::ptr::eq(approach, &road.west);
    let spec = if west { &road.west_spec } else { &road.east_spec };
    if spec.material == RoadMaterial::Asphalt {
        return Worn::default();
    }
    let Some(near) = approach.centerline.closest_sample(point) else {
        return Worn::default();
    };
    let mut worn = wear(WearAt {
        along_m: near.arc_length,
        lateral_m: near.signed_dist.clamp(-HALF_WIDTH * 1.25, HALF_WIDTH * 1.25),
        half_width_m: HALF_WIDTH,
        grade: 0.07,
        rough: ROUGH,
        seed: spec.seed as u32,
        cell_m: 0.05,
    });
    let landward = (point.x - river_x(CROSSING_Z)).abs() - HALF_SPAN;
    // it runs out over the verge, and before the masonry
    worn.relief_m *= (1.0 - smooth((near.signed_dist.abs() - 1.95) / 1.1)) * smooth((landward - 1.2) / 3.0);
    worn
}

fn ground_support(road: &Road, point: Vec2) -> Support {
    let Vec2 { x, y: z } = point;
    let base = Support {
        id: BED_SUPPORT_ID,
        layer: RoadSupportLayer::Bed,
        height_m: terrain_height(x, z),
    };
    if z < -20.0 || z > 49.0 || x < -31.0 || x > 32.0 {
        return base;
    }
    let center = river_x(CROSSING_Z);
    if (z - CROSSING_Z).abs() < EDGE + 0.5 && (x - center).abs() < HALF_SPAN - 0.35 {
        return base;
    }
    let Some((distance, candidate)) = [&road.west, &road.east]
        .into_iter()
        .filter_map(|road| {
            let closest = road.centerline.closest_sample(point)?;
            Some((closest.signed_dist.abs(), road))
        })
        .min_by(|left, right| left.0.total_cmp(&right.0))
    else {
        return base;
    };
    if distance >= 5.95 {
        return base;
    }
    let envelope = 1.0 - smooth((distance - 2.5) / 3.45);
    let blend = if road.west_spec.material == RoadMaterial::Asphalt {
        envelope.max(deck_join(point))
    } else {
        envelope
    };
    let relief = worn(road, candidate, point).relief_m;
    approach_height(candidate, point, road.deck_y).map_or(base, |cooked| Support {
        height_m: base.height_m + (cooked - base.height_m) * blend + relief,
        ..base
    })
}

/// Grade only the approach earthworks, never the independent bridge deck.
pub fn ground_height(x: f32, z: f32) -> f32 {
    road().map_or_else(
        |_| terrain_height(x, z),
        |road| ground_support(road, Vec2::new(x, z)).height_m,
    )
}

/// Return the highest support below the query point, including the bed under the deck.
pub fn support_below(point: Vec3) -> Option<Support> {
    if !point.is_finite() {
        return None;
    }
    support(road().ok()?, point)
}

fn support(road: &Road, point: Vec3) -> Option<Support> {
    let xz = Vec2::new(point.x, point.z);
    support_with_ground(road, point, ground_support(road, xz))
}

fn support_with_ground(road: &Road, point: Vec3, ground: Support) -> Option<Support> {
    let xz = Vec2::new(point.x, point.z);
    if let Some(deck) = road.crossing.deck_height(xz)
        && deck <= point.y + 1e-4
        && deck >= ground.height_m
    {
        return Some(Support {
            id: DECK_SUPPORT_ID,
            layer: RoadSupportLayer::Deck,
            height_m: deck,
        });
    }
    (ground.height_m <= point.y + 1e-4).then_some(ground)
}

pub fn support_height(x: f32, z: f32) -> Option<f32> {
    support_below(Vec3::new(x, f32::MAX, z)).map(|support| support.height_m)
}

/// Foot-level points through the cooked approaches and across the deck.
pub fn route() -> Result<Vec<Vec3>, String> {
    let road = road()?;
    let mut path = Vec::new();
    for (i, approach) in [&road.west, &road.east].into_iter().enumerate() {
        if i == 1 {
            let center = river_x(CROSSING_Z);
            for step in 1..24 {
                let u = step as f32 / 24.0;
                path.push(Vec3::new(
                    center + (2.0 * u - 1.0) * HALF_SPAN,
                    road.deck_y,
                    CROSSING_Z,
                ));
            }
        }
        for (p, _, _, elevation) in approach_samples(approach, i == 0) {
            path.push(Vec3::new(
                p.x,
                support_height(p.x, p.y).unwrap_or(elevation),
                p.y,
            ));
        }
    }
    Ok(path)
}

pub fn build() -> Result<Mesh, String> {
    Ok(build_road(road()?))
}

fn build_road(road: &Road) -> Mesh {
    let mut mesh = Mesh::default();
    let paved = road.west_spec.material == RoadMaterial::Asphalt;
    let east_start_arc =
        road.west.centerline.total_length + 2.0 * (ABUTMENT_TRANSITION + HALF_SPAN);
    for (approach, west, seed, arc_start) in [
        (&road.west, true, 0x3891, 0.0),
        (&road.east, false, 0xace4, east_start_arc),
    ] {
        add_approach(&mut mesh, road, approach, west, seed, arc_start, paved);
    }
    add_causeway(&mut mesh, road);
    mesh
}

fn pavement_support_receipt(road: &Road) -> Result<String, String> {
    if road.west_spec.material != RoadMaterial::Asphalt {
        return Err("pavement support receipt requires an asphalt recipe".into());
    }
    let mesh = build_road(road);
    let mut probes = 0;
    let mut max_error = 0.0_f32;
    let mut worst = None;
    for triangle in mesh.indices.chunks_exact(3).step_by(3) {
        let [a, b, c] = std::array::from_fn(|i| mesh.vertices[triangle[i] as usize]);
        if ![a, b, c]
            .iter()
            .all(|v| v.surface == PAVEMENT && v.uv[0].abs() < 1.15)
        {
            continue;
        }
        let p = [a, b, c]
            .into_iter()
            .map(|v| Vec3::from_array(v.position))
            .sum::<Vec3>()
            / 3.0;
        let hit = support(road, p + Vec3::Y * 0.50)
            .ok_or_else(|| format!("pavement support missing beneath {p}"))?;
        let error = (p.y - hit.height_m).abs();
        if error > max_error {
            max_error = error;
            worst = Some((p, hit));
        }
        probes += 1;
    }
    let center = river_x(CROSSING_Z);
    let under = support(
        road,
        Vec3::new(center, river_surface(CROSSING_Z), CROSSING_Z),
    );
    let above = support(road, Vec3::new(center, road.deck_y + 0.5, CROSSING_Z));
    let mut max_tie_error = 0.0_f32;
    for side in [-1.0, 1.0] {
        for offset in [-1.65, -0.9, 0.0, 0.9, 1.65] {
            let probe = |distance| {
                support(
                    road,
                    Vec3::new(
                        center + side * (HALF_SPAN + distance),
                        road.deck_y + 0.5,
                        CROSSING_Z + offset,
                    ),
                )
                .ok_or_else(|| "Rainline abutment support was missing".to_owned())
            };
            let land = probe(0.02)?;
            let deck = probe(-0.02)?;
            if land.layer != RoadSupportLayer::Bed || deck.layer != RoadSupportLayer::Deck {
                return Err(format!(
                    "Rainline abutment crossed the wrong layers: {land:?}, {deck:?}"
                ));
            }
            max_tie_error = max_tie_error.max((land.height_m - deck.height_m).abs());
        }
    }
    if probes < 1000
        || max_error > 0.005
        || max_tie_error > 0.001
        || under.map(|hit| hit.layer) != Some(RoadSupportLayer::Bed)
        || above.map(|hit| hit.layer) != Some(RoadSupportLayer::Deck)
    {
        return Err(format!(
            "Rainline pavement support gate: {probes} probes, {max_error:.6} m maximum at {worst:?}, abutments={max_tie_error:.6} m, bed={under:?}, deck={above:?}"
        ));
    }
    Ok(format!(
        "Rainline Asphalt RoadSpec: {probes} interior render-triangle probes; maximum render-to-support error {max_error:.6} m; 10 abutment pairs spanning 4 cm max step {max_tie_error:.6} m; creek bed and bridge deck independently queryable\n"
    ))
}

pub fn paved_review_receipt() -> Result<String, String> {
    pavement_support_receipt(road()?)
}

/// Sample the approach through the compact transition between road-owned grade
/// and the deck edge. It shares walking heights with the visible gravel strip.
fn approach_samples(approach: &AuthoredRoad, west: bool) -> Vec<(Vec2, Vec2, f32, f32)> {
    const JOIN_SECTIONS: usize = 12;
    let stations = &approach.centerline.stations;
    let edge = if west {
        stations.last().unwrap()
    } else {
        &stations[0]
    };
    let direction = if west { 1.0 } else { -1.0 };
    let mut samples: Vec<_> = stations
        .iter()
        .map(|st| (st.position, st.tangent, st.arc_length, st.elevation))
        .collect();
    let ramp = (1..=JOIN_SECTIONS).map(|step| {
        let distance = (step as f32 / JOIN_SECTIONS as f32) * ABUTMENT_TRANSITION * direction;
        (
            edge.position + Vec2::X * distance,
            Vec2::X,
            edge.arc_length + distance,
            edge.elevation,
        )
    });
    if west {
        samples.extend(ramp);
    } else {
        samples.splice(..0, ramp.rev());
    }
    samples
}

fn windrow(arc: f32, side: f32, west: bool) -> (f32, f32) {
    let key = if side < 0.0 { 6893 } else { 1931 };
    let grain = |position: f32, seed| {
        let knot = position.floor() as u32;
        let blend = smooth(position.fract());
        noise(seed + knot) * (1.0 - blend) + noise(seed + knot + 1) * blend
    };
    let s = arc.max(0.0);
    let coarse = grain(s * 0.43, key);
    let fine = grain(s * 1.77, key + 616);
    let offset = 1.69 + 0.21 * (coarse - 0.5) + 0.085 * (fine - 0.5);
    let relief =
        (0.040 + 0.10 * coarse + 0.035 * fine) * smooth(s / 3.8) * if west { 1.0 } else { 0.68 };
    (offset, relief)
}

fn road_dressing_height(arc: f32, offset: f32, west: bool, join: f32) -> f32 {
    let side = if offset < 0.0 { -1.0 } else { 1.0 };
    let (crest, rise) = windrow(arc, side, west);
    let from_crest = offset.abs() - crest;
    let shape = 1.0 - smooth(from_crest.abs() / if from_crest < 0.0 { 0.24 } else { 0.32 });
    // Only the rubble thrown to the shoulder: ruts and trenches are in the ground itself.
    0.6 * rise * shape * (1.0 - join)
}

fn add_approach(
    mesh: &mut Mesh,
    road: &Road,
    approach: &AuthoredRoad,
    west: bool,
    seed: u32,
    arc_start: f32,
    paved: bool,
) {
    let cross_samples: u32 = if paved { 53 } else { 121 };
    let base = mesh.vertices.len() as u32;
    let mut samples = Vec::new();
    let mut source = approach_samples(approach, west);
    let height = |p, fallback| {
        if paved {
            ground_support(road, p).height_m
        } else {
            approach_height(approach, p, road.deck_y).unwrap_or(fallback)
                + worn(road, approach, p).relief_m
        }
    };
    for sample in &mut source {
        sample.2 += arc_start;
    }
    for pair in source.windows(2) {
        let [
            (start, forward, arc, elevation),
            (end, next_forward, next_arc, next_elevation),
        ] = [pair[0], pair[1]];
        let steps = (start.distance(end) / if paved { 0.09 } else { 0.055 })
            .ceil()
            .max(1.0) as usize;
        for step in 0..steps {
            let u = step as f32 / steps as f32;
            samples.push((
                start.lerp(end, u),
                forward.lerp(next_forward, u).normalize_or(Vec2::X),
                arc + (next_arc - arc) * u,
                elevation + (next_elevation - elevation) * u,
            ));
        }
    }
    samples.push(*source.last().unwrap());
    for &(position, tangent, arc, elevation) in &samples {
        let across = Vec2::new(-tangent.y, tangent.x);
        let join = deck_join(position);
        for column in 0..cross_samples {
            let u = column as f32 / (cross_samples - 1) as f32 * 2.0 - 1.0;
            let bank_variation =
                0.13 * (arc * 1.23 + u * 0.8).sin() + 0.07 * (arc * 3.77 - u * 2.8).sin();
            let offset = u * (EDGE + bank_variation * smooth((u.abs() - 0.65) / 0.35));
            let p = position + across * offset;
            let y = height(p, elevation);
            let dx = height(p + Vec2::new(0.04, 0.0), y) - y;
            let dz = height(p + Vec2::new(0.0, 0.04), y) - y;
            let (relief, relief_cross, relief_along) = if paved {
                (0.0, 0.0, 0.0)
            } else {
                let relief = road_dressing_height(arc, offset, west, join);
                let cross = (road_dressing_height(arc, offset + 0.02, west, join) - relief) / 0.02;
                let along = (road_dressing_height(arc + 0.02, offset, west, join) - relief) / 0.02;
                (relief, cross, along)
            };
            let grade = Vec2::new(dx, dz) / 0.04 + across * relief_cross + tangent * relief_along;
            let normal = Vec3::new(-grade.x, 1.0, -grade.y).normalize();
            let side = if offset < 0.0 { -1.0 } else { 1.0 };
            let wheels = worn(road, approach, p);
            let rut = 1.0 - smooth((wheels.from_wheel_m.abs() - 0.10) / 0.16);
            let (crest, _) = windrow(arc, side, west);
            let shoulder = 1.0 - smooth((offset.abs() - crest).abs() / 0.41);
            let value = (0.89 + 0.12 * (arc * 0.64 + offset * 2.30).sin())
                * (1.0 - rut * 0.32 + shoulder * 0.31);
            let compacted = Vec3::new(0.181, 0.143, 0.109) * value;
            let verge = Vec3::new(0.106, 0.121, 0.059) * (0.92 + 0.20 * (arc * 0.51).sin());
            let edge_blend = smooth((u.abs() - 0.76) / 0.24);
            let base_color = compacted.lerp(verge, edge_blend * 0.91).to_array();
            let inset = if paved {
                -0.046 * edge_blend.powi(3) * (1.0 - join)
            } else {
                0.032 - 0.026 * deck_join(p) - 0.070 * edge_blend.powi(3)
            };
            let mut vertex = Vertex::new(
                    Vec3::new(p.x, y + inset + relief, p.y),
                    normal,
                    if paved { PAVEMENT_PARAMS } else { base_color },
                    if paved { PAVEMENT } else { GRAVEL },
                )
                .with_uv(offset, arc);
            if !paved {
                vertex.hinge = [WHEEL_KEY + wheels.from_wheel_m, 1.0 - join, wheels.washed];
            }
            mesh.vertices.push(vertex);
        }
    }
    for row in 0..samples.len().saturating_sub(1) as u32 {
        for column in 0..cross_samples - 1 {
            let a = base + row * cross_samples + column;
            let b = a + 1;
            let c = a + cross_samples;
            let d = c + 1;
            mesh.indices.extend([a, b, c, b, d, c]);
        }
    }

    for (row, pair) in samples.windows(2).enumerate() {
        let (start, tangent, arc, elevation) = pair[0];
        let (end, _, next_arc, _) = pair[1];
        let join = deck_join(start);
        if join > 0.52 || start.distance(end) < 0.03 {
            continue;
        }
        let across = Vec2::new(-tangent.y, tangent.x);
        // rows are closer together on gravel, so each carries fewer stones
        let shoulder_candidates = if west { 4 } else { 2 };
        let center_candidates = if west { 5 } else { 2 };
        for lane in 0..3 {
            let side = if lane == 0 { -1.0 } else { 1.0 };
            let center = lane == 2;
            let count = if center {
                center_candidates
            } else {
                shoulder_candidates
            };
            for i in 0..count {
                let key = seed ^ (row as u32 * 1_711 + lane * 971 + i * 137).wrapping_mul(5_129);
                let position = noise(key);
                let s = arc + (next_arc - arc) * position;
                let (crest, rise) = windrow(s, side, west);
                let offset = if center {
                    (noise(key + 11) - 0.5) * 3.0
                } else {
                    side * (crest + (noise(key + 11) + noise(key + 23) - 1.0) * 0.61)
                };
                let spot = start.lerp(end, position) + across * offset;
                let wheel = if paved { 1.0 } else { (worn(road, approach, spot).from_wheel_m.abs() - 0.10).max(0.0) };
                let pocket = (s * 3.9 + offset * 12.0).sin() * (s * 1.26 - offset * 9.5).sin();
                let coverage = if center {
                    (0.33 + 0.45 * (0.5 + 0.5 * pocket)) * smooth((wheel - 0.045) / 0.16)
                } else {
                    0.56 + (rise * 2.4).min(0.36)
                };
                if (paved && offset.abs() < 1.86)
                    || noise(key + 47) > if paved { coverage * 0.35 } else { coverage }
                {
                    continue;
                }
                let p = start.lerp(end, position) + across * offset;
                let y = height(p, elevation);
                let size_random = noise(key + 52);
                let radius = if center {
                    0.007 + 0.027 * size_random.powi(2)
                } else {
                    0.016 + 0.072 * size_random.powi(2)
                };
                let edge = smooth((offset.abs() / EDGE - 0.76) / 0.24);
                let (inset, relief) = if paved {
                    (-0.046 * edge.powi(3) * (1.0 - join), 0.0)
                } else {
                    (
                        0.031 - 0.026 * join - 0.070 * edge.powi(3),
                        road_dressing_height(s, offset, west, join),
                    )
                };
                road_chip(
                    mesh,
                    Vec3::new(p.x, y + relief + inset - radius * 0.14, p.y),
                    radius,
                    key,
                    center,
                );
            }
        }
    }
}

fn road_chip(mesh: &mut Mesh, position: Vec3, radius: f32, key: u32, center: bool) {
    const SIDES: usize = 5;
    let stretch = 0.83 + noise(key + 16) * 0.59;
    let angle = noise(key + 21) * std::f32::consts::TAU;
    let height = radius
        * if center {
            0.39
        } else {
            0.42 + 0.32 * noise(key + 33)
        };
    let mut belt = [Vec3::ZERO; SIDES];
    let mut cap = [Vec3::ZERO; SIDES];
    for i in 0..SIDES {
        let salt = i as u32 * 19;
        let heading =
            angle - std::f32::consts::TAU * (i as f32 + 0.12 * noise(key + salt)) / SIDES as f32;
        let distance = radius * (0.83 + 0.27 * noise(key + salt + 72));
        let dx = distance * heading.cos() * stretch;
        let dz = distance * heading.sin();
        belt[i] = position + Vec3::new(dx, 0.0, dz);
        cap[i] = position
            + Vec3::new(
                dx * 0.54,
                height * (0.65 + 0.52 * noise(key + salt + 13)),
                dz * 0.51,
            );
    }
    let variation = noise(key + 30);
    let warm = Vec3::new(0.192, 0.151, 0.101);
    let slate = Vec3::new(0.206, 0.205, 0.185);
    let color = warm.lerp(slate, noise(key + 14)) * (0.67 + 0.79 * variation);
    for i in 0..SIDES {
        let j = (i + 1) % SIDES;
        let points = [belt[i], belt[j], cap[j], cap[i]];
        let normal = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize_or(Vec3::Y);
        let tint = color * (0.88 + 0.20 * noise(key + 17 * i as u32));
        add_face(mesh, &points, normal, tint.to_array(), MASONRY);
    }
    let top_normal = (cap[1] - cap[0])
        .cross(cap[2] - cap[0])
        .normalize_or(Vec3::Y);
    add_face(mesh, &cap, top_normal, (color * 1.08).to_array(), MASONRY);
}

fn add_causeway(mesh: &mut Mesh, road: &Road) {
    let center = river_x(CROSSING_Z);
    let paved = road.west_spec.material == RoadMaterial::Asphalt;
    if let Some(deck) = road.crossing.deck_mesh() {
        for (i, tri) in deck.triangle_indices.chunks_exact(3).enumerate() {
            let points: [Vec3; 3] =
                std::array::from_fn(|j| Vec3::from_array(deck.positions_m[tri[j] as usize]));
            let normal = (points[1] - points[0])
                .cross(points[2] - points[0])
                .normalize();
            if i < 2 {
                let base = mesh.vertices.len() as u32;
                let deck_start = road.west.centerline.total_length + ABUTMENT_TRANSITION;
                mesh.vertices.extend(points.map(|point| {
                    Vertex::new(
                        point,
                        normal,
                        if paved {
                            PAVEMENT_PARAMS
                        } else {
                            [0.186, 0.152, 0.102]
                        },
                        if paved { PAVEMENT } else { GRAVEL },
                    )
                    .with_uv(
                        point.z - CROSSING_Z,
                        deck_start + point.x - center + HALF_SPAN,
                    )
                }));
                mesh.indices.extend([base, base + 1, base + 2]);
            } else {
                add_face(mesh, &points, normal, [0.144, 0.124, 0.094], MASONRY);
            }
        }
    }
    for bank_sign in [-1.0_f32, 1.0] {
        // The abutments are outside the stream throat and keyed into each bank.
        let bank = center + bank_sign * (HALF_SPAN - 0.05);
        for course in 0..4 {
            for stone in 0..6 {
                let key = (if bank_sign > 0.0 { 8420 } else { 8230 }) + course * 97 + stone * 13;
                let z = CROSSING_Z - EDGE + (stone as f32 + 0.5) * 0.72;
                let y = road.deck_y - 0.50 - course as f32 * 0.25;
                block(
                    mesh,
                    Vec3::new(bank + bank_sign * course as f32 * 0.08, y, z),
                    Vec3::new(0.77 + 0.16 * noise(key), 0.229, 0.67),
                    key,
                    course > 1,
                );
            }
        }
    }
    for side in [-1.0_f32, 1.0] {
        let face_z = CROSSING_Z + side * (EDGE - 0.14);
        for course in 0..2 {
            let count = if course == 0 { 19 } else { 17 };
            let seed = (if side > 0.0 { 3010 } else { 4520 }) + course * 61;
            for stone in 0..count {
                let key = seed + stone * 17;
                let (along, width) = coursed_stone(stone, count, seed);
                let height = 0.205 + noise(key + 1) * 0.058;
                let y = road.deck_y + height * 0.52 + 0.218 * course as f32;
                block(
                    mesh,
                    Vec3::new(center + along, y, face_z + (noise(key + 7) - 0.5) * 0.052),
                    Vec3::new(width, height, 0.34 + 0.06 * noise(key + 2)),
                    key,
                    course == 0,
                );
            }
        }
        for cap in 0..13 {
            let seed = 2175 + if side > 0.0 { 0 } else { 900 };
            let key = seed + cap * 29;
            let (along, width) = coursed_stone(cap, 13, seed);
            let crown = 0.489 + 0.037 * (noise(key + 3) - 0.5);
            block(
                mesh,
                Vec3::new(center + along, road.deck_y + crown, face_z),
                Vec3::new(
                    width,
                    0.104 + 0.046 * noise(key),
                    0.45 + 0.05 * noise(key + 6),
                ),
                key,
                false,
            );
        }
        for fascia in 0..16 {
            let key = 3689 + fascia * 17 + if side > 0.0 { 0 } else { 500 };
            let along = -HALF_SPAN + (fascia as f32 + 0.5) * (2.0 * HALF_SPAN / 16.0);
            block(
                mesh,
                Vec3::new(
                    center + along,
                    road.deck_y - 0.19,
                    CROSSING_Z + side * (EDGE - 0.04),
                ),
                Vec3::new(0.70, 0.32, 0.19),
                key,
                true,
            );
        }
    }
    for rock in 0..if paved { 0 } else { 125 } {
        let key = 9478 + rock * 37;
        let x = center + (noise(key) * 2.0 - 1.0) * HALF_SPAN;
        let z = CROSSING_Z + (noise(key + 1) * 2.0 - 1.0) * 1.84;
        gravel(
            mesh,
            Vec3::new(x, road.deck_y + 0.004, z),
            0.018 + noise(key + 2).powi(3) * 0.054,
            key,
        );
    }
}

fn coursed_stone(index: u32, count: u32, seed: u32) -> (f32, f32) {
    let seam = |i| {
        let shift = if i == 0 || i == count {
            0.0
        } else {
            (noise(seed + i * 31) - 0.5) * 0.64
        };
        -HALF_SPAN + 2.0 * HALF_SPAN * (i as f32 + shift) / count as f32
    };
    let left = seam(index);
    let right = seam(index + 1);
    ((left + right) * 0.5, right - left - 0.018)
}

fn block(mesh: &mut Mesh, center: Vec3, size: Vec3, seed: u32, damp: bool) {
    let mut p = [Vec3::ZERO; 8];
    for (i, point) in p.iter_mut().enumerate() {
        let x = if i & 1 == 0 { -1.0 } else { 1.0 };
        let y = if i & 2 == 0 { -1.0 } else { 1.0 };
        let z = if i & 4 == 0 { -1.0 } else { 1.0 };
        let offset_x = x * (0.43 + 0.075 * noise(seed + i as u32));
        let offset_y = y * (0.45 + 0.054 * noise(seed + 23 + i as u32));
        let offset_z = z * (0.43 + 0.067 * noise(seed + 39 + i as u32));
        *point = center + Vec3::new(offset_x, offset_y, offset_z) * size;
    }
    let moss = damp && noise(seed + 13) > 0.68;
    let base_color = if moss {
        [0.108, 0.126, 0.063]
    } else {
        [0.192, 0.171, 0.128]
    };
    for (i, face) in [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ]
    .into_iter()
    .enumerate()
    {
        let q = face.map(|index| p[index]);
        let normal = (q[1] - q[0]).cross(q[2] - q[0]).normalize();
        let mottling = 0.72 + 0.53 * noise(seed + (i as u32 + 11) * 17);
        add_face(mesh, &q, normal, base_color.map(|v| v * mottling), MASONRY);
    }
}

fn gravel(mesh: &mut Mesh, p: Vec3, radius: f32, seed: u32) {
    let high = p + Vec3::new(-0.16, 0.54 + 0.30 * noise(seed), 0.08) * radius;
    let corners = [
        p + Vec3::new(-0.9, 0.0, -0.7) * radius,
        p + Vec3::new(-0.7, 0.0, 0.76) * radius,
        p + Vec3::new(0.83, 0.0, 0.36) * radius,
        p + Vec3::new(0.62, 0.0, -0.91) * radius,
    ];
    let grey = 0.12 + 0.23 * noise(seed + 11);
    for i in 0..4 {
        let q = [corners[i], corners[(i + 1) % 4], high];
        let normal = (q[1] - q[0]).cross(q[2] - q[0]).normalize();
        add_face(mesh, &q, normal, [grey, grey * 0.91, grey * 0.78], MASONRY);
    }
}

fn add_face(mesh: &mut Mesh, points: &[Vec3], normal: Vec3, color: [f32; 3], surface: u32) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.extend(
        points
            .iter()
            .map(|&p| Vertex::new(p, normal, color, surface)),
    );
    for i in 1..points.len() as u32 - 1 {
        mesh.indices.extend([base, base + i, base + i + 1]);
    }
}

fn noise(mut key: u32) -> f32 {
    key = (key ^ key >> 16).wrapping_mul(0x21f0aaad);
    key = (key ^ key >> 15).wrapping_mul(0x735a2d97);
    ((key ^ key >> 15) & 65535) as f32 / 65535.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3Swizzles;
    use foreplay_player::PlayerRuntime;

    #[test]
    fn rainline_paved_render_triangles_match_support() {
        let road = cook(RoadMaterial::Asphalt).expect("cook metric asphalt approaches");
        let report = pavement_support_receipt(&road).unwrap();
        print!("{report}");
    }

    #[test]
    fn rainline_native_causeway_support_keeps_the_creek_bed() {
        let road = road().expect("cook the approaches and crossing");
        let center = river_x(CROSSING_Z);
        let middle = Vec2::new(center, CROSSING_Z);
        let water_height = river_surface(CROSSING_Z);
        let above = Vec3::new(center, road.deck_y + 1.0, CROSSING_Z);
        let under = Vec3::new(center, water_height, CROSSING_Z);
        let deck_support = support_below(above).unwrap();
        assert_eq!(deck_support.id, DECK_SUPPORT_ID);
        assert_eq!(deck_support.layer, RoadSupportLayer::Deck);
        assert!((deck_support.height_m - road.deck_y).abs() < 1e-4);
        assert_eq!(
            support_below(under),
            Some(Support {
                id: BED_SUPPORT_ID,
                layer: RoadSupportLayer::Bed,
                height_m: terrain_height(center, CROSSING_Z),
            })
        );
        assert!(road.deck_y - DECK_THICKNESS > water_height + 0.8);

        let fscn = fixture_fscn().expect("serialize stable support IDs");
        let scene = IrScene::from_fscn_str(&fscn).expect("reload support fixture in player");
        let mut player = PlayerRuntime::new(scene);
        player.physics_space.step(1.0 / 60.0);
        let physics = player.physics_space.direct_state();
        let network = cook_bound_network(
            &road.terrain,
            &[road.west_spec.clone(), road.east_spec.clone()],
        )
        .unwrap();
        let bed_height = network.sample_height(middle).unwrap();
        let target = Vec3::new(center, bed_height - 1.0, CROSSING_Z);
        for (from, id, expected_y) in [
            (above, DECK_SUPPORT_ID, road.deck_y),
            (under, BED_SUPPORT_ID, bed_height),
        ] {
            let hit = physics.intersect_ray(from, target, 1, &[]).unwrap();
            assert_eq!(hit.body_id, Some(id));
            assert!((hit.point.y - expected_y).abs() < 0.001);
        }

        let mut max_delta_m = 0.0_f32;
        let mut wheel_witnesses = 0;
        for road in [&road.west, &road.east] {
            for station in road.centerline.stations.iter().step_by(4) {
                if station.position.distance(middle) < HALF_SPAN + 0.45 {
                    continue;
                }
                let lateral = Vec2::new(-station.tangent.y, station.tangent.x);
                for offset in [-0.90, 0.90] {
                    let point = station.position + lateral * offset;
                    let y = network.sample_height(point).unwrap();
                    let from = Vec3::new(point.x, y + 1.0, point.y);
                    let to = Vec3::new(point.x, y - 1.0, point.y);
                    let hit = physics.intersect_ray(from, to, 1, &[]).unwrap();
                    assert_eq!(hit.body_id, Some(BED_SUPPORT_ID));
                    max_delta_m = max_delta_m.max((hit.point.y - y).abs());
                    wheel_witnesses += 1;
                }
            }
        }
        assert!(wheel_witnesses >= 30 && max_delta_m <= 0.001);
        println!(
            "Rainline persisted fixture: {wheel_witnesses} wheel-track probes, maximum support error {max_delta_m:.6} m"
        );
    }

    #[test]
    fn rainline_route_crosses_bed_deck_and_bed_in_order() {
        let points = route().unwrap();
        let mut supports = Vec::new();
        let mut longest_step = 0.0_f32;
        for (i, point) in points.iter().copied().enumerate() {
            let support = support_below(point + Vec3::Y * 0.5).unwrap();
            assert!((support.height_m - point.y).abs() < 1e-4);
            if supports.last() != Some(&support.id) {
                supports.push(support.id);
            }
            if i > 0 {
                longest_step = longest_step.max((point.y - points[i - 1].y).abs());
            }
        }
        assert_eq!(supports, [BED_SUPPORT_ID, DECK_SUPPORT_ID, BED_SUPPORT_ID]);
        // The road is rough on purpose, so look at it as a wheel does, 5 cm at a time: humps and
        // holes, never a wall.
        let mut steepest = (0.0_f32, Vec3::ZERO);
        for pair in points.windows(2) {
            let steps = (pair[0].xz().distance(pair[1].xz()) / 0.05).ceil().max(1.0) as usize;
            let mut last = pair[0];
            for i in 1..=steps {
                let p = pair[0].lerp(pair[1], i as f32 / steps as f32);
                let p = p.with_y(support_height(p.x, p.z).unwrap());
                let rise = (p.y - last.y).abs() / p.xz().distance(last.xz()).max(0.01);
                if rise > steepest.0 {
                    steepest = (rise, p);
                }
                last = p;
            }
        }
        println!("longest step {longest_step}, steepest {steepest:?}");
        assert!(steepest.0 < 0.9, "road rises {steepest:?}");
    }

    #[test]
    fn rainline_gravel_is_deeply_rutted_and_its_boulders_lie_beside_it() {
        let road = road().unwrap();
        let mut depths = Vec::new();
        for approach in [&road.west, &road.east] {
            for station in approach.centerline.stations.iter().step_by(2) {
                let across = Vec2::new(-station.tangent.y, station.tangent.x);
                let heights: Vec<_> = (-18..=18)
                    .map(|i| {
                        let p = station.position + across * (i as f32 * 0.1);
                        support_height(p.x, p.y).unwrap()
                    })
                    .collect();
                let low = heights.iter().copied().fold(f32::INFINITY, f32::min);
                let high = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                depths.push(high - low);
            }
        }
        depths.sort_by(f32::total_cmp);
        let middle = depths[depths.len() / 2];
        assert!(middle > 0.18, "the road is flat: {middle} m from high to low");

        // the boulder that used to lie in the west approach
        let radius = 1.8;
        let moved = beside_road(Vec2::new(-10.5, 29.0), radius);
        assert!(clears_causeway(moved, radius), "{moved} is in the road");
    }
}
