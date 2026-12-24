// SPDX-License-Identifier: MPL-2.0
//! Original Harbor Corridor. Mirrors UMassTrafficSubsystem::BuildLaneData
//! (Plugins/Traffic/Source/MassTraffic/Private/MassTrafficSubsystem.cpp) for
//! lane eligibility and UMassTrafficUpdateIntersectionsProcessor::Execute
//! (MassTrafficUpdateIntersectionsProcessor.cpp in the same directory) for
//! crosswalk clearance. Independent IR, IDM following and fixed-tick rules.
use super::super::{FIXED_DT_120HZ, fnv1a_bytes, has_group, prop_bool, prop_f32, prop_vec3_array};
use bevy_math::Vec3;
use foreplay_ai::statetree_smartobjects::{LaneId, ZoneGraphTopology, ZoneLane};
use foreplay_core::mass_city::{
    DownstreamLaneState, IntersectionDenyReason, IntersectionEntryRequest, MovementKind,
    SignalAspect, TrafficIntersectionController, TrafficSignalConfig, TrafficSignalPhase,
};
use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_physics::vehicle::{LeadVehicleObservation, TrafficIdmConfig, TrafficVehicleFollower};
use serde::Serialize;
use std::collections::BTreeSet;

const BOX_M: f32 = 6.0;
const APPROACH: [u32; 2] = [0, 1];

fn integer(node: &IrNode, key: &str) -> Result<u32, String> {
    match node.properties.get(key) {
        Some(IrValue::I64(n)) if (1..=u32::MAX as i64).contains(n) => Ok(*n as u32),
        _ => Err(format!("{} requires a positive integer {key}", node.name)),
    }
}

fn lane(node: &IrNode, speed: f32, tag: &str) -> Result<ZoneLane, String> {
    let id = LaneId(integer(node, "lane_id")?);
    let points = prop_vec3_array(node, "points");
    if points.len() < 2
        || !matches!(node.properties.get("points"),Some(IrValue::Array(raw)) if raw.len()==points.len())
        || points
            .windows(2)
            .any(|p| !(0.01..=1000.).contains(&p[0].distance(p[1])))
    {
        return Err(format!("{} has invalid lane geometry", node.name));
    }
    Ok(ZoneLane::new(id, 0, points, 3.5, speed).with_tag(tag))
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct Plan {
    lanes: [ZoneLane; 3],
    foot: ZoneLane,
    capacity: u32,
    arrival: u32,
    walk_time: u32,
    starts: Vec<(u64, f32)>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct Car {
    id: u64,
    follower: TrafficVehicleFollower,
}

/// Single-file traffic traverses approach, connector and exit. Lane coordinates
/// locate the front bumper. A reservation lasts until the rear leaves the box.
/// Private fields keep the in-memory checkpoint tied to a validated scene.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HarborCorridor {
    plan: Plan,
    signals: [TrafficIntersectionController; 2],
    cars: Vec<Car>,
    tick: u64,
    walk_elapsed: u32,
    clearance_holds: u64,
    blocked_ticks: u64,
    cleared: usize,
}

impl HarborCorridor {
    pub fn matches(scene: &IrScene) -> bool {
        scene
            .nodes
            .values()
            .any(|n| has_group(n, "harbor_corridor"))
    }

    pub fn from_scene(scene: &IrScene) -> Result<Self, String> {
        let one = |group: &str| {
            let mut nodes = scene.nodes.values().filter(|node| has_group(node, group));
            match (nodes.next(), nodes.next()) {
                (Some(node), None) => Ok(node),
                _ => Err(format!("Expected exactly one {group}")),
            }
        };
        let root = one("harbor_corridor")?;
        let speed = prop_f32(root, "approach_speed_mps")
            .filter(|v| (2.0..=14.).contains(v))
            .ok_or("approach_speed_mps must be between 2 and 14")?;
        let capacity = integer(root, "connector_capacity")?;
        let entry = lane(one("harbor_approach")?, speed, "road")?;
        let exit = lane(one("harbor_exit")?, speed, "road")?;
        let foot = lane(one("harbor_crosswalk")?, 1.6, "walk")?;
        let mut graph = ZoneGraphTopology::new();
        let (start, end) = (entry.id, exit.id);
        let (from, to) = (entry.end_point(), exit.start_point());
        for l in [entry, exit, foot.clone()] {
            if graph.lane(l.id).is_some() {
                return Err("duplicate lane id".into());
            }
            graph.add_lane(l);
        }
        for node in scene.nodes.values().filter(|n| has_group(n, "harbor_link")) {
            let mut connector = lane(node, speed, "road")?;
            connector.closed = prop_bool(node, "closed").ok_or("link requires closed flag")?;
            if graph.lane(connector.id).is_some() {
                return Err("duplicate lane id".into());
            }
            if connector.start_point() != from || connector.end_point() != to {
                return Err("disconnected harbor link".into());
            }
            let id = graph.add_lane(connector);
            graph.connect_sequential(start, id);
            graph.connect_sequential(id, end);
        }
        let route = graph
            .route_lanes(start, end, &["road"], false)
            .ok_or("no open harbor route")?;
        let [a, b, c] = route.lanes.as_slice() else {
            return Err("invalid harbor route".into());
        };
        let lanes = [a, b, c].map(|id| graph.lane(*id).unwrap().clone());
        let config = TrafficIdmConfig {
            desired_speed_mps: speed,
            ..Default::default()
        };
        let spacing = config.vehicle_length_m + config.min_gap_m;
        if lanes[1].total_length() < BOX_M + spacing * capacity as f32
            || lanes[2].total_length() < BOX_M + spacing
        {
            return Err("insufficient lane storage".into());
        }
        let crossing = lanes[1].sample_at_distance(BOX_M * 0.5).unwrap().0;
        if foot
            .nearest_point(crossing)
            .is_none_or(|(_, _, point)| point.distance(crossing) > 0.01)
        {
            return Err("crosswalk misses the first junction".into());
        }
        let mut starts = Vec::new();
        let mut ids = BTreeSet::new();
        for car in scene.nodes.values().filter(|n| has_group(n, "harbor_car")) {
            let id = u64::from(integer(car, "vehicle_id")?);
            let distance = prop_f32(car, "distance_m").ok_or("missing vehicle distance")?;
            if !ids.insert(id)
                || !(config.vehicle_length_m..lanes[0].total_length()).contains(&distance)
            {
                return Err("invalid vehicle id or starting position".into());
            }
            starts.push((id, distance));
        }
        starts.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if starts.is_empty() || starts.windows(2).any(|p| p[0].1 - p[1].1 < spacing) {
            return Err("empty or overlapping vehicle queue".into());
        }
        let cars = starts
            .iter()
            .map(|&(id, d)| Car {
                id,
                follower: TrafficVehicleFollower::new(start.0, d, 0., config),
            })
            .collect();
        let mut near = TrafficIntersectionController::new_four_way(
            1,
            TrafficSignalConfig {
                north_south_green_ticks: integer(root, "near_green_ticks")?,
                east_west_green_ticks: 120,
                include_left_turn_phases: false,
                allow_yellow_dilemma_clearance: false,
                pedestrian_scramble_ticks: integer(root, "walk_ticks")?,
                yellow_ticks: 60,
                mandatory_all_red_ticks: 30,
                ..Default::default()
            },
        );
        near.set_downstream_lane_state(b.0, 0, capacity);
        // The far approach runs east-west, so its initial red lasts through
        // the opposing green, yellow and all-red intervals.
        let red = integer(root, "far_red_ticks")?;
        if red <= 90 {
            return Err("far red must exceed clearance intervals".into());
        }
        let far = TrafficIntersectionController::new_four_way(
            2,
            TrafficSignalConfig {
                north_south_green_ticks: red - 90,
                east_west_green_ticks: 7200,
                include_left_turn_phases: false,
                include_pedestrian_scramble: false,
                allow_yellow_dilemma_clearance: false,
                yellow_ticks: 60,
                mandatory_all_red_ticks: 30,
                ..Default::default()
            },
        );
        let plan = Plan {
            lanes,
            foot,
            capacity,
            arrival: integer(root, "pedestrian_arrival_tick")?,
            walk_time: integer(root, "crossing_ticks")?,
            starts,
        };
        Ok(Self {
            plan,
            signals: [near, far],
            cars,
            tick: 0,
            walk_elapsed: 0,
            clearance_holds: 0,
            blocked_ticks: 0,
            cleared: 0,
        })
    }

    fn index(&self, car: &Car) -> usize {
        self.plan
            .lanes
            .iter()
            .position(|l| l.id.0 == car.follower.lane_id)
            .expect("validated route")
    }

    /// Queue in physical front-to-back order, with stable IDs and front bumpers.
    pub fn vehicles(&self) -> impl Iterator<Item = (u64, u32, Vec3)> + '_ {
        self.cars.iter().map(|car| {
            let f = &car.follower;
            let p = self.plan.lanes[self.index(car)]
                .sample_at_distance(f.distance_along_lane_m)
                .unwrap()
                .0;
            (car.id, f.lane_id, p)
        })
    }

    pub fn pedestrian_position(&self) -> Vec3 {
        let fraction = self.walk_elapsed as f32 / self.plan.walk_time as f32;
        self.plan
            .foot
            .sample_at_distance(self.plan.foot.total_length() * fraction)
            .unwrap()
            .0
    }

    pub fn crossing_occupied(&self) -> bool {
        self.walk_elapsed > 0 && self.walk_elapsed < self.plan.walk_time
    }

    pub fn connector(&self) -> DownstreamLaneState {
        self.signals[0]
            .downstream_lane_state(self.plan.lanes[1].id.0)
            .unwrap()
    }

    pub fn cleared(&self) -> usize {
        self.cleared
    }
    pub fn blocked_ticks(&self) -> u64 {
        self.blocked_ticks
    }
    pub fn clearance_holds(&self) -> u64 {
        self.clearance_holds
    }

    fn occupants(&self) -> u32 {
        self.cars
            .iter()
            .filter(|car| {
                let f = &car.follower;
                match self.index(car) {
                    1 => f.distance_along_lane_m >= BOX_M + f.config.vehicle_length_m,
                    2 => f.distance_along_lane_m < f.config.vehicle_length_m,
                    _ => false,
                }
            })
            .count() as u32
    }

    pub fn step(&mut self) {
        self.tick += 1;
        let crossing = self.crossing_occupied();
        for (j, signal) in self.signals.iter_mut().enumerate() {
            if signal.current_phase() == TrafficSignalPhase::AllRedClearance
                && (signal.active_reservation_count() > 0 || (j == 0 && crossing))
            {
                if j == 0 && crossing {
                    self.clearance_holds += 1;
                }
            } else {
                signal.step();
            }
        }
        if crossing
            || (self.walk_elapsed == 0
                && self.tick >= u64::from(self.plan.arrival)
                && self.signals[0].current_phase() == TrafficSignalPhase::PedestrianScrambleWalk
                && self.signals[0].active_reservation_count() == 0)
        {
            self.walk_elapsed += 1;
        }

        // Read each preceding car's pre-step state. New tickets consume a
        // slot immediately. Defer releases until all requests have committed.
        let lanes = &self.plan.lanes;
        let offsets = [
            0.,
            lanes[0].total_length(),
            lanes[0].total_length() + lanes[1].total_length(),
        ];
        let mut leader: Option<(f32, f32)> = None;
        // On a single-file lane a car moves less than 12 cm in one
        // tick, so at most one rear bumper clears each box per tick.
        let mut releases = [None; 2];
        let mut blocked = false;
        for car in &mut self.cars {
            let f = &mut car.follower;
            let i = lanes.iter().position(|l| l.id.0 == f.lane_id).unwrap();
            let distance = offsets[i] + f.distance_along_lane_m;
            let mut lead = leader.map(|(rear, speed)| LeadVehicleObservation {
                gap_m: rear - distance,
                speed_mps: speed,
            });
            leader = Some((distance - f.config.vehicle_length_m, f.speed_mps));
            let stop = lanes[i].total_length();
            let request = (i < 2).then(|| {
                let request = IntersectionEntryRequest::new(
                    car.id,
                    APPROACH[i],
                    MovementKind::Through,
                    lanes[i + 1].id.0,
                    stop - f.distance_along_lane_m,
                    f.speed_mps,
                );
                let signal = &mut self.signals[i];
                let decision = signal.can_enter_intersection(&request);
                if let Some((gap_m, speed_mps)) = decision.to_virtual_lead_observation()
                    && lead.is_none_or(|l| gap_m < l.gap_m)
                {
                    lead = Some(LeadVehicleObservation { gap_m, speed_mps });
                    blocked |= i == 0
                        && decision.deny_reason == Some(IntersectionDenyReason::DownstreamLaneFull)
                        && decision.signal_aspect == SignalAspect::Green
                        && f.speed_mps < 0.2
                        && gap_m < 4.;
                }
                request
            });
            let clear = BOX_M + f.config.vehicle_length_m;
            let before = f.distance_along_lane_m;
            f.step_lane(FIXED_DT_120HZ, lead);
            if i > 0 && before < clear && f.distance_along_lane_m >= clear {
                releases[i - 1] = Some(car.id);
            }
            if let Some(request) = request
                && f.distance_along_lane_m >= stop
            {
                if self.signals[i]
                    .reserve_intersection_passage(&request)
                    .is_ok()
                {
                    f.distance_along_lane_m -= stop;
                    f.lane_id = lanes[i + 1].id.0;
                } else {
                    f.distance_along_lane_m = stop - 0.001;
                    f.speed_mps = 0.;
                }
            }
        }
        self.blocked_ticks += u64::from(blocked);
        for (signal, id) in self.signals.iter_mut().zip(releases) {
            if let Some(id) = id {
                signal.release_intersection_passage(id);
            }
        }
        let before = self.cars.len();
        self.cars.retain(|car| {
            car.follower.lane_id != lanes[2].id.0
                || car.follower.distance_along_lane_m < lanes[2].total_length()
        });
        self.cleared += before - self.cars.len();
        let occupied = self.occupants();
        self.signals[0].set_downstream_lane_state(lanes[1].id.0, occupied, self.plan.capacity);
    }

    /// Verify actual ticket owners on scratch copies, including stale or
    /// orphaned reservations which a total occupancy check alone would miss.
    pub fn validate_state(&self) -> Result<(), String> {
        let slot = self.connector();
        if slot.capacity != self.plan.capacity
            || slot.occupancy != self.occupants()
            || slot.occupancy + slot.reserved > slot.capacity
            || slot.reserved as usize != self.signals[0].active_reservation_count()
        {
            return Err("connector capacity mismatch".into());
        }
        if self.walk_elapsed > self.plan.walk_time
            || (self.crossing_occupied()
                && (self.signals[0].active_reservation_count() != 0
                    || !matches!(
                        self.signals[0].current_phase(),
                        TrafficSignalPhase::PedestrianScrambleWalk
                            | TrafficSignalPhase::AllRedClearance
                    )))
        {
            return Err("pedestrian conflict".into());
        }
        if self.cleared + self.cars.len() != self.plan.starts.len() {
            return Err("vehicle conservation failure".into());
        }
        let mut signals = self.signals.clone();
        let mut previous = f32::INFINITY;
        for (car, (id, _)) in self.cars.iter().zip(&self.plan.starts[self.cleared..]) {
            let f = &car.follower;
            let i = self.index(car);
            let d = self.plan.lanes[..i]
                .iter()
                .map(ZoneLane::total_length)
                .sum::<f32>()
                + f.distance_along_lane_m;
            if *id != car.id
                || !(0.0..self.plan.lanes[i].total_length()).contains(&f.distance_along_lane_m)
                || !f.speed_mps.is_finite()
                || f.speed_mps < 0.
                || !f.last_accel_mps2.is_finite()
                || d > previous
            {
                return Err("invalid queue order or kinematics".into());
            }
            previous = d - f.config.vehicle_length_m;
            if i > 0 && f.distance_along_lane_m < BOX_M + f.config.vehicle_length_m {
                let ticket = signals[i - 1]
                    .release_intersection_passage(car.id)
                    .ok_or("missing box reservation")?;
                if ticket.exit_lane_id != f.lane_id
                    || ticket.approach_id != APPROACH[i - 1]
                    || ticket.movement != MovementKind::Through
                    || ticket.granted_tick > signals[i - 1].tick()
                {
                    return Err("wrong reservation".into());
                }
            }
        }
        if signals
            .iter()
            .any(|s| s.active_reservation_count() != 0 || s.has_conflicting_greens())
        {
            return Err("stale ticket or signal conflict".into());
        }
        Ok(())
    }

    /// In-memory, lossless checkpoint of this corridor only.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    pub fn restore(&mut self, saved: &Self) -> Result<(), String> {
        if saved.plan != self.plan
            || self
                .signals
                .iter()
                .zip(&saved.signals)
                .any(|(a, b)| a.config() != b.config())
        {
            return Err("checkpoint belongs to a different corridor".into());
        }
        saved.validate_state()?;
        self.clone_from(saved);
        Ok(())
    }

    pub fn state_hash(&self) -> u64 {
        let mut h = 0xcbf29ce484222325;
        self.hash_into(&mut h);
        h
    }

    pub(in crate::hydration) fn hash_into(&self, h: &mut u64) {
        // Controllers keep pending phases and ticket owners private. Hash
        // their complete deterministic Serde representation, including maps.
        fnv1a_bytes(h, b"HarborCorridor/1");
        fnv1a_bytes(h, &serde_json::to_vec(self).expect("finite harbor state"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SCENE: &str =
        include_str!("../../../../../templates/lantern-crossing/harbor_corridor.fscn");

    fn load(text: &str) -> Result<HarborCorridor, String> {
        HarborCorridor::from_scene(&IrScene::from_fscn_str(text).unwrap())
    }

    #[test]
    fn harbor_corridor_backpressure_and_late_crossing() {
        let mut h = load(SCENE).unwrap();
        let mut saw_reservation = false;
        let mut saw_green_stop = false;
        let mut saw_late_walk = false;
        let mut saw_rear = false;
        let mut restored = load(SCENE).unwrap();
        for tick in 1..=6600 {
            h.step();
            h.validate_state().unwrap();
            let slot = h.connector();
            saw_reservation |= slot.occupancy == 1 && slot.reserved == 1;
            if tick < 3000 {
                assert_eq!(
                    h.signals[1].signal_aspect(1, MovementKind::Through),
                    SignalAspect::Red
                );
                assert!(h.vehicles().all(|(_, lane, _)| lane != 30));
                if slot.occupancy == 2
                    && h.signals[0].signal_aspect(0, MovementKind::Through) == SignalAspect::Green
                {
                    let queued = &h.cars[2].follower;
                    assert_eq!(queued.lane_id, 10);
                    let gap = h.plan.lanes[0].total_length() - queued.distance_along_lane_m;
                    saw_green_stop |= (0.0..4.0).contains(&gap) && queued.speed_mps < 0.2;
                }
            }
            if tick == 2060 {
                assert!(h.crossing_occupied());
                assert_eq!(
                    h.signals[0].current_phase(),
                    TrafficSignalPhase::PedestrianScrambleWalk
                );
                assert_eq!(h.signals[0].phase_elapsed_ticks(), 200);
            }
            if h.crossing_occupied()
                && h.signals[0].current_phase() == TrafficSignalPhase::AllRedClearance
            {
                assert_eq!(
                    h.signals[0].signal_aspect(0, MovementKind::Through),
                    SignalAspect::Red
                );
                saw_late_walk |= h.pedestrian_position().x > 3.;
            }
            if let Some(car) = h.cars.first()
                && car.id == 27
                && car.follower.lane_id == 30
                && car.follower.distance_along_lane_m < car.follower.config.vehicle_length_m
            {
                assert_eq!(slot.occupancy, 2);
                saw_rear = true;
            }
            if tick == 3600 {
                let checkpoint = h.snapshot();
                assert_eq!(checkpoint.connector().reserved, 1);
                restored.restore(&checkpoint).unwrap();
            } else if tick > 3600 {
                restored.step();
                assert_eq!(h, restored, "restore diverged at {tick}");
            }
        }
        assert!(saw_reservation && saw_green_stop && saw_late_walk && saw_rear);
        assert!(h.blocked_ticks() > 0 && h.clearance_holds() > 0);
        assert_eq!(h.pedestrian_position(), h.plan.foot.end_point());
        assert_eq!(h.cleared(), 5);
        assert_eq!(h.vehicles().count(), 0);
        assert_eq!(h.state_hash(), restored.state_hash());
        println!(
            "blocked={} clearance_holds={} cleared={} corridor={:016x}",
            h.blocked_ticks(),
            h.clearance_holds(),
            h.cleared(),
            h.state_hash()
        );
    }

    #[test]
    fn harbor_corridor_missed_release_fails_before_restore() {
        let mut h = load(SCENE).unwrap();
        for _ in 0..3600 {
            h.step();
        }
        let mut bad = h.snapshot();
        // Restore an old signal after the car has left the box, as if
        // the ticket release had been lost. The real queue stays untouched.
        let stale = bad.signals[0].clone();
        while bad.connector().reserved > 0 && bad.tick < 4200 {
            bad.step();
        }
        assert_eq!(bad.connector().reserved, 0);
        bad.signals[0] = stale;
        assert!(bad.validate_state().is_err());
        let before = h.state_hash();
        assert!(h.restore(&bad).is_err());
        assert_eq!(before, h.state_hash());
        let mut changed = h.clone();
        let car = changed
            .cars
            .iter()
            .find(|c| {
                c.follower.lane_id == 20
                    && c.follower.distance_along_lane_m < BOX_M + c.follower.config.vehicle_length_m
            })
            .unwrap();
        let ticket = changed.signals[0]
            .release_intersection_passage(car.id)
            .unwrap();
        let req = IntersectionEntryRequest::new(
            999,
            0,
            MovementKind::Through,
            ticket.exit_lane_id,
            0.,
            0.,
        );
        changed.signals[0]
            .reserve_intersection_passage(&req)
            .unwrap();
        assert_eq!(changed.connector(), h.connector());
        assert_ne!(changed.state_hash(), before);
        assert!(changed.validate_state().is_err());
    }

    #[test]
    fn harbor_corridor_routes_and_ir_validation() {
        let detour = SCENE
            .replace("closed = false", "closed = TEMP")
            .replace("closed = true", "closed = false")
            .replace("TEMP", "true");
        let mut via = load(&detour).unwrap();
        assert_eq!(via.plan.lanes[1].id.0, 21);
        assert!(via.restore(&load(SCENE).unwrap()).is_err());
        for _ in 0..7800 {
            via.step();
            via.validate_state().unwrap();
        }
        assert_eq!(via.cleared(), 5);
        for (key, value) in [
            ("closed = false", "closed = true"),
            ("lane_id = 20", "lane_id = 10"),
            ("connector_capacity = 2", "connector_capacity = 99"),
            ("vehicle_id = 27", "vehicle_id = 43"),
            ("distance_m = 42.0", "distance_m = 34.0"),
            (
                "Vec3(-24.0, 0.0, -22.0), Vec3(-57.0",
                "Vec3(-25.0, 0.0, -22.0), Vec3(-57.0",
            ),
        ] {
            assert!(load(&SCENE.replace(key, value)).is_err(), "{key}");
        }
    }

    #[test]
    fn harbor_corridor_queue_order_is_independent_of_ir_ids() {
        let reversed = (7..=11).fold(SCENE.to_string(), |s, id| {
            s.replace(&format!("id=\"{id}:1\""), &format!("id=\"{}:1\"", 30 - id))
        });
        let mut a = load(SCENE).unwrap();
        let mut b = load(&reversed).unwrap();
        for _ in 0..6600 {
            a.step();
            b.step();
            assert_eq!(a, b);
        }
        assert_eq!(a.state_hash(), b.state_hash());
    }
}
