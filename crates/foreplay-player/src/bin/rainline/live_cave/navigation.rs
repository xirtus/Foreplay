// SPDX-License-Identifier: MPL-2.0
//! Retained cave navigation through Rapier-probed RockForge passage corridors.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, Weak};

use bevy_math::{Vec3, Vec3Swizzles};
use foreplay_ai::statetree_smartobjects::{LaneId, LaneLinkKind, ZoneGraphTopology, ZoneLane};
use foreplay_ir::NodeId;
use foreplay_physics::{RapierSpace3D, ShapeConfig3D};

use super::{
    CAPSULE_HALF_HEIGHT_M, CAPSULE_RADIUS_M, CaveCollision, CaveEndpoint, LiveCave, cast,
    new_walker, step_capsule, walk_to,
};

const SAMPLE_M: f32 = 0.22;
const CONNECTION_M: f32 = 0.35;
const MAX_STEP_M: f32 = 0.28;
const SNAP_XZ_M: f32 = 0.72;
const SNAP_Y_M: f32 = 0.45;
const MAX_NODES: usize = 4096;
const CAPSULE_EXTENT_M: f32 = CAPSULE_HALF_HEIGHT_M + CAPSULE_RADIUS_M;
const CLEARANCE_M: f32 = 2.0 * CAPSULE_EXTENT_M + 0.08;
const FLOOR_SAMPLES_PER_M: f32 = 16_384.0;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CaveNavPath {
    pub points: Vec<Vec3>,
    pub owners: Vec<NodeId>,
}

#[derive(Debug)]
pub(crate) struct CaveNavReceipt {
    pub waypoints: usize,
    pub tile_owners: Vec<NodeId>,
    pub exterior_portals: [Vec3; 2],
}

#[derive(Debug)]
pub(crate) struct CaveNavigation {
    retained: Arc<RetainedTopology>,
    physics: Weak<Mutex<CaveCollision>>,
    primary: Option<CaveNavPath>,
    exterior: Option<[Vec3; 2]>,
}

type PassageKey = (NodeId, usize);

#[derive(Debug)]
struct RetainedTopology {
    topology: ZoneGraphTopology,
    samples: Vec<Support>,
    endpoints: BTreeMap<PassageKey, PassageEnds>,
}

#[derive(Debug)]
struct PassageEnds {
    lanes: [LaneId; 2],
    exterior: Option<[Vec3; 2]>,
}

struct Passage<'a> {
    key: PassageKey,
    route: &'a [Vec3],
    floor_allowance_m: f32,
}

#[derive(Clone, Copy, Debug)]
struct Support {
    point: Vec3,
    center: Vec3,
    owner: NodeId,
}

impl CaveNavigation {
    pub fn build(cave: &LiveCave) -> Result<Self, String> {
        let selected = cave.selected_endpoint();
        // LiveCave orients the active route toward the selected endpoint.
        // Store every passage in authored order so topology is selection-independent.
        let canonical_route = (selected.endpoint == CaveEndpoint::Start)
            .then(|| cave.route().iter().rev().copied().collect::<Vec<_>>());
        let passages: Vec<_> = cave
            .passages()
            .iter()
            .map(|passage| Passage {
                key: (passage.source, passage.index),
                route: if (passage.source, passage.index) == (selected.source, selected.passage) {
                    canonical_route.as_deref().unwrap_or(&passage.route)
                } else {
                    &passage.route
                },
                floor_allowance_m: passage.flat_floor_allowance_m,
            })
            .collect();
        let mut physics = cave.physics.lock().map_err(|error| error.to_string())?;
        let mut nav = Self::from_passages(&mut physics.space, &passages)?;
        drop(physics);
        nav.physics = Arc::downgrade(&cave.physics);
        nav.for_selection(cave)
    }

    pub fn for_selection(&self, cave: &LiveCave) -> Result<Self, String> {
        let physics = Arc::downgrade(&cave.physics);
        if !self.physics.ptr_eq(&physics) {
            return Err("cave navigation selection requires its accepted RockForge cook".into());
        }
        let selected = cave.selected_endpoint();
        let ends = self
            .retained
            .endpoints
            .get(&(selected.source, selected.passage));
        let mut primary = ends.and_then(|ends| self.path_between(ends.lanes[0], ends.lanes[1]));
        let mut exterior = ends.and_then(|ends| ends.exterior);
        if selected.endpoint == CaveEndpoint::Start {
            if let Some(path) = &mut primary {
                path.points.reverse();
                path.owners.reverse();
            }
            if let Some(ends) = &mut exterior {
                ends.reverse();
            }
        }
        Ok(Self {
            retained: Arc::clone(&self.retained),
            physics,
            primary,
            exterior,
        })
    }

    pub fn shares_topology(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.retained, &other.retained)
    }

    pub fn portal_path(&self) -> Option<&CaveNavPath> {
        self.primary.as_ref()
    }

    /// Query from world-space feet positions. Each endpoint snaps to a nearby
    /// supported waypoint in three dimensions, retaining the floor layer.
    pub fn find_path(&self, from_floor: Vec3, to_floor: Vec3) -> Option<CaveNavPath> {
        let snap = |floor: Vec3| {
            if !floor.is_finite() {
                return None;
            }
            self.retained
                .topology
                .lanes()
                .values()
                .filter_map(|lane| {
                    let (_, distance, point) = lane.nearest_point(floor)?;
                    ((floor.y - point.y).abs() <= SNAP_Y_M
                        && floor.xz().distance_squared(point.xz()) <= SNAP_XZ_M.powi(2))
                    .then_some((distance, lane.id))
                })
                .min_by(|(a, a_id), (b, b_id)| a.total_cmp(b).then(a_id.cmp(b_id)))
                .map(|(_, id)| id)
        };
        self.path_between(snap(from_floor)?, snap(to_floor)?)
    }

    /// Walk the retained route with the same Rapier capsule used by the player.
    pub fn verify(&self, cave: &LiveCave) -> Result<CaveNavReceipt, String> {
        let exterior_portals = self
            .exterior
            .ok_or("selected navigation path does not reach both portal exteriors")?;
        let path = self.walk_selected(cave)?;
        Ok(CaveNavReceipt {
            waypoints: path.points.len(),
            tile_owners: path
                .owners
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            exterior_portals,
        })
    }

    /// Verify a walkable passage that can end at an underground junction.
    pub fn walk_selected(&self, cave: &LiveCave) -> Result<&CaveNavPath, String> {
        let path = self
            .portal_path()
            .ok_or("no walkable navigation path connects the selected passage endpoints")?;
        let mut physics = cave.physics.lock().map_err(|error| error.to_string())?;
        for (&point, &owner) in path.points.iter().zip(&path.owners) {
            let floor = cast(
                &physics.space,
                point + Vec3::Y * 0.16,
                point - Vec3::Y * 0.16,
            )
            .ok_or("navigation waypoint has no Rapier support")?;
            if floor.owner != owner || (floor.position.y - point.y).abs() > 0.02 {
                return Err(
                    "navigation waypoint no longer matches its Rapier support layer".into(),
                );
            }
        }
        let mut walker = new_walker(path.points[0] + Vec3::Y * (CAPSULE_EXTENT_M + 0.03));
        for &point in path
            .points
            .iter()
            .skip(1)
            .chain(path.points.iter().rev().skip(1))
        {
            walk_to(&mut walker, &mut physics.space, point)?;
            if (walker.position.y - CAPSULE_EXTENT_M - point.y).abs() > 0.35 {
                return Err("navigation follower left its retained support layer".into());
            }
        }
        Ok(path)
    }

    fn path_between(&self, start: LaneId, end: LaneId) -> Option<CaveNavPath> {
        let route = self.retained.topology.route_lanes(start, end, &[], false)?;
        let samples = route
            .lanes
            .into_iter()
            .map(|id| self.retained.samples[id.0 as usize]);
        Some(CaveNavPath {
            points: samples.clone().map(|sample| sample.point).collect(),
            owners: samples.map(|sample| sample.owner).collect(),
        })
    }

    fn from_passages(space: &mut RapierSpace3D, passages: &[Passage<'_>]) -> Result<Self, String> {
        let capsule = ShapeConfig3D::CapsuleY {
            half_height: CAPSULE_HALF_HEIGHT_M,
            radius: CAPSULE_RADIUS_M,
        }
        .to_shared_shape();
        let sweep_clear = |space: &RapierSpace3D, from, to| {
            let hit = space.direct_state().cast_shape(&capsule, from, to, 1, &[]);
            hit.is_none_or(|hit| hit.time_of_impact >= 0.98 || hit.normal.y > 0.70)
        };
        let mut topology = ZoneGraphTopology::new();
        let mut samples: Vec<Support> = Vec::new();
        let mut neighbors: BTreeMap<[i32; 3], Vec<(usize, LaneId)>> = BTreeMap::new();
        let mut endpoints = BTreeMap::new();
        for (passage_id, passage) in passages.iter().enumerate() {
            let route = sampled_route(space, passage, &sweep_clear)?;
            let mut first = None;
            let mut previous: Option<LaneId> = None;
            let mut last = None;
            let count = route.len();
            for (index, candidate) in route.into_iter().enumerate() {
                let Some(support) = candidate else {
                    previous = None;
                    continue;
                };
                if samples.len() == MAX_NODES {
                    return Err("Rainline cave navigation exceeds its waypoint budget".into());
                }
                let id = LaneId(samples.len() as u32);
                let key = spatial_key(support.point);
                topology.add_lane(ZoneLane::new(
                    id,
                    passage_id as u32,
                    vec![support.point],
                    2.0 * CAPSULE_RADIUS_M,
                    1.90,
                ));
                if let Some(prev) = previous {
                    let prior = samples[prev.0 as usize];
                    if traversable_edge(space, prior, support, &sweep_clear) {
                        connect(&mut topology, prev, id);
                    }
                }
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let key = [key[0] + dx, key[1] + dy, key[2] + dz];
                            for &(other_passage, neighbor) in
                                neighbors.get(&key).into_iter().flatten()
                            {
                                let prior = samples[neighbor.0 as usize];
                                if passage_id != other_passage
                                    && prior.point.distance_squared(support.point)
                                        <= CONNECTION_M.powi(2)
                                    && traversable_edge(space, prior, support, &sweep_clear)
                                {
                                    connect(&mut topology, neighbor, id);
                                }
                            }
                        }
                    }
                }
                neighbors.entry(key).or_default().push((passage_id, id));
                samples.push(support);
                previous = Some(id);
                if index == 0 {
                    first = Some(id);
                }
                if index + 1 == count {
                    last = Some(id);
                }
            }
            if let Some((first, last)) = first.zip(last) {
                let ends = [
                    samples[first.0 as usize].point,
                    samples[last.0 as usize].point,
                ];
                let exterior = ends.iter().all(|&end| exposed(space, end)).then_some(ends);
                endpoints.insert(
                    passage.key,
                    PassageEnds {
                        lanes: [first, last],
                        exterior,
                    },
                );
            }
        }
        Ok(Self {
            retained: Arc::new(RetainedTopology {
                topology,
                samples,
                endpoints,
            }),
            physics: Weak::new(),
            primary: None,
            exterior: None,
        })
    }
}

fn spatial_key(point: Vec3) -> [i32; 3] {
    (point / CONNECTION_M)
        .to_array()
        .map(|part| part.floor() as i32)
}

fn connect(graph: &mut ZoneGraphTopology, a: LaneId, b: LaneId) {
    graph.connect_lanes(a, b, LaneLinkKind::Outgoing, false);
    graph.connect_lanes(b, a, LaneLinkKind::Outgoing, false);
}

fn exposed(space: &RapierSpace3D, foot: Vec3) -> bool {
    cast(space, foot + Vec3::Y * 0.06, foot + Vec3::Y * 20.0).is_none()
}

fn supported(space: &RapierSpace3D, expected: Vec3, floor_allowance_m: f32) -> Option<Support> {
    let floor = cast(
        space,
        expected + Vec3::Y * 0.32,
        expected - Vec3::Y * (floor_allowance_m + 0.29),
    )?;
    // Preserve waypoint identity when an unchanged plane is subdivided by a
    // neighboring cook and the ray hit differs only by floating point roundoff.
    let foot = floor
        .position
        .with_y((floor.position.y * FLOOR_SAMPLES_PER_M).round() / FLOOR_SAMPLES_PER_M);
    if floor.normal.y < 0.70
        || cast(space, foot + Vec3::Y * 0.045, foot + Vec3::Y * CLEARANCE_M).is_some()
    {
        return None;
    }
    for height in [0.42, 1.10] {
        let body = foot + Vec3::Y * height;
        if [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z]
            .into_iter()
            .any(|side| cast(space, body, body + side * (CAPSULE_RADIUS_M + 0.015)).is_some())
        {
            return None;
        }
    }
    let slope_lift = CAPSULE_RADIUS_M * (floor.normal.y.recip() - 1.0);
    Some(Support {
        point: foot,
        center: foot + Vec3::Y * (CAPSULE_EXTENT_M + slope_lift + 0.035),
        owner: floor.owner,
    })
}

fn traversable_edge(
    space: &mut RapierSpace3D,
    a: Support,
    b: Support,
    sweep_clear: &impl Fn(&RapierSpace3D, Vec3, Vec3) -> bool,
) -> bool {
    let midpoint = a.point.lerp(b.point, 0.5);
    (a.point.y - b.point.y).abs() <= MAX_STEP_M
        && supported(space, midpoint, 0.0)
            .is_some_and(|middle| (middle.point.y - midpoint.y).abs() <= 0.14)
        && (sweep_clear(space, a.center, b.center) || walk_edge(space, a, b))
        && (sweep_clear(space, b.center, a.center) || walk_edge(space, b, a))
}

fn walk_edge(space: &mut RapierSpace3D, from: Support, to: Support) -> bool {
    // A straight sweep can touch an uphill floor that the character solver
    // climbs with its normal floor-slide and snap rules.
    const DT: f32 = 1.0 / 60.0;
    let mut walker = new_walker(from.center);
    for _ in 0..30 {
        let delta = to.point.xz() - walker.position.xz();
        if delta.length_squared() < 0.055_f32.powi(2) {
            return (walker.position.y - CAPSULE_EXTENT_M - to.point.y).abs() < 0.20;
        }
        let step = delta.normalize() * (1.90 * DT);
        step_capsule(&mut walker, space, Vec3::new(step.x, 0.0, step.y), DT);
    }
    false
}

fn sampled_route(
    space: &mut RapierSpace3D,
    passage: &Passage<'_>,
    sweep_clear: &impl Fn(&RapierSpace3D, Vec3, Vec3) -> bool,
) -> Result<Vec<Option<Support>>, String> {
    let route = passage.route;
    let (Some(&first), Some(&last)) = (route.first(), route.last()) else {
        return Ok(Vec::new());
    };
    if route.len() < 2 {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    let extend = |space: &mut RapierSpace3D, point: Vec3, inner: Vec3| {
        let dir = (point - inner).with_y(0.0).normalize_or_zero();
        let mut extension = Vec::new();
        let Some(mut previous) = supported(space, point, passage.floor_allowance_m) else {
            return extension;
        };
        for i in 1..=4 {
            let nominal = (point + dir * (i as f32 * SAMPLE_M)).with_y(previous.point.y);
            let Some(probe) = supported(space, nominal, 0.0)
                .filter(|&probe| traversable_edge(space, previous, probe, sweep_clear))
            else {
                break;
            };
            extension.push(Some(probe));
            previous = probe;
        }
        extension
    };
    result.extend(extend(space, first, route[1]).into_iter().rev());
    for pair in route.windows(2) {
        let count = (pair[0].xz().distance(pair[1].xz()) / SAMPLE_M).ceil() as usize;
        if count > MAX_NODES.saturating_sub(result.len()) {
            return Err("Rainline cave passage exceeds its navigation sampling budget".into());
        }
        result.extend((0..count).map(|i| {
            let pt = pair[0].lerp(pair[1], i as f32 / count as f32);
            supported(space, pt, passage.floor_allowance_m)
        }));
    }
    result.push(supported(space, last, passage.floor_allowance_m));
    result.extend(extend(space, last, route[route.len() - 2]));
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_physics::{BodyType, RigidBodyConfig3D};

    #[test]
    fn cave_navigation_walks_native_portals_and_rebuilds_after_an_edit() {
        let original = LiveCave::build().unwrap();
        let moved = original
            .edited_to(original.portal().xz() + LiveCave::EDIT_OFFSET_XZ)
            .unwrap();
        let initial = CaveNavigation::build(&original).unwrap();
        let edited = CaveNavigation::build(&moved).unwrap();
        let before = initial.verify(&original).unwrap();
        let after = edited.verify(&moved).unwrap();
        assert_eq!(before.tile_owners.len(), 2);
        assert_eq!(after.tile_owners, before.tile_owners);
        assert_eq!(after.exterior_portals[0], before.exterior_portals[0]);
        assert!(after.exterior_portals[1].distance(before.exterior_portals[1]) > 0.50);
        assert!(after.waypoints > 8);

        let [a, b] = after.exterior_portals;
        let reverse = edited.find_path(b, a).unwrap();
        let retained = edited.portal_path().unwrap();
        assert_eq!(
            reverse.points,
            retained.points.iter().rev().copied().collect::<Vec<_>>()
        );
        assert_eq!(
            reverse.owners,
            retained.owners.iter().rev().copied().collect::<Vec<_>>()
        );
    }

    #[test]
    fn selecting_an_authored_portal_reuses_topology_without_locking_collision() {
        let (scene, source, destination) = super::super::graph_proof_scene().unwrap();
        let original = LiveCave::from_scene(&scene, source, 0, CaveEndpoint::End).unwrap();
        let moved = original.edited_to(destination).unwrap();
        let initial = CaveNavigation::build(&original).unwrap();
        let edited = CaveNavigation::build(&moved).unwrap();
        let after = edited.verify(&moved).unwrap();
        let [a, b] = after.exterior_portals;
        let retained = edited.portal_path().unwrap();
        let reverse = CaveNavPath {
            points: retained.points.iter().rev().copied().collect(),
            owners: retained.owners.iter().rev().copied().collect(),
        };

        let mut id = moved.selected_endpoint();
        id.endpoint = CaveEndpoint::Start;
        let opposite = moved.select_endpoint(id).unwrap();
        assert!(initial.for_selection(&opposite).is_err());
        let selected = {
            let collision = moved.physics.lock().unwrap();
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                let edited = &edited;
                let opposite = &opposite;
                scope.spawn(move || tx.send(edited.for_selection(opposite)).unwrap());
                let result = rx.recv_timeout(std::time::Duration::from_secs(2));
                drop(collision);
                result.unwrap().unwrap()
            })
        };
        assert!(edited.shares_topology(&selected));
        let reversed_receipt = selected.verify(&opposite).unwrap();
        assert_eq!(reversed_receipt.exterior_portals, [b, a]);
        assert_eq!(reversed_receipt.tile_owners, after.tile_owners);
        assert_eq!(selected.portal_path(), Some(&reverse));
        let direct = CaveNavigation::build(&opposite).unwrap();
        assert_eq!(direct.portal_path(), selected.portal_path());

        id.passage = 1;
        let other_passage = moved.select_endpoint(id).unwrap();
        let other_shared = edited.for_selection(&other_passage).unwrap();
        let other_cold = CaveNavigation::build(&other_passage).unwrap();
        assert!(edited.shares_topology(&other_shared));
        assert_eq!(other_shared.portal_path(), other_cold.portal_path());
    }

    #[test]
    fn overlapping_passages_keep_native_floors_disconnected_in_navigation() {
        let mut space = RapierSpace3D::new();
        let lower = NodeId::new(1, 1).unwrap();
        let upper = NodeId::new(2, 1).unwrap();
        for (id, height) in [(lower, 0.0), (upper, 3.0)] {
            space.add_rigid_body(
                id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Fixed,
                    position: Vec3::new(0.0, height - 0.10, 0.0),
                    ..Default::default()
                },
            );
            space.add_collider(
                id,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::new(3.0, 0.10, 3.0),
                },
                0.0,
                0.8,
                1,
                1,
            );
        }
        let low_ceiling = NodeId::new(3, 1).unwrap();
        space.add_rigid_body(
            low_ceiling,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, 1.27, 2.2),
                ..Default::default()
            },
        );
        space.add_collider(
            low_ceiling,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(2.8, 0.10, 0.35),
            },
            0.0,
            0.8,
            1,
            1,
        );
        space.step(1.0 / 60.0);
        let a = [Vec3::new(-1.8, 0.0, 0.0), Vec3::new(1.8, 0.0, 0.0)];
        let b = [Vec3::new(0.0, 3.0, -1.8), Vec3::new(0.0, 3.0, 1.8)];
        let hidden_under_floor = [Vec3::new(-1.8, -1.0, 0.0), Vec3::new(1.8, -1.0, 0.0)];
        let short_passage = [Vec3::new(-1.8, 0.0, 2.2), Vec3::new(1.8, 0.0, 2.2)];
        let nav = CaveNavigation::from_passages(
            &mut space,
            &[
                Passage {
                    key: (lower, 0),
                    route: &a,
                    floor_allowance_m: 0.0,
                },
                Passage {
                    key: (upper, 0),
                    route: &b,
                    floor_allowance_m: 0.0,
                },
                Passage {
                    key: (lower, 1),
                    route: &hidden_under_floor,
                    floor_allowance_m: 0.0,
                },
                Passage {
                    key: (lower, 2),
                    route: &short_passage,
                    floor_allowance_m: 0.0,
                },
            ],
        )
        .unwrap();

        let low_path = nav.find_path(a[0], a[1]).unwrap();
        let high_path = nav.find_path(b[0], b[1]).unwrap();
        assert!(low_path.owners.iter().all(|&owner| owner == lower));
        assert!(high_path.owners.iter().all(|&owner| owner == upper));
        for (key, owner) in [((lower, 0), lower), ((upper, 0), upper)] {
            let [start, end] = nav.retained.endpoints[&key].lanes;
            let retained = nav.path_between(start, end).unwrap();
            assert!(retained.owners.iter().all(|&tile| tile == owner));
        }
        assert!(nav.find_path(Vec3::ZERO, Vec3::Y * 3.0).is_none());
        assert!(
            nav.find_path(hidden_under_floor[0], hidden_under_floor[1])
                .is_none()
        );
        assert!(nav.find_path(short_passage[0], short_passage[1]).is_none());
    }
}
