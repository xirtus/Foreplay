//! Straight-through traffic and a pedestrian scramble on four procedural lanes.
mod harbor;
pub use harbor::HarborCorridor;

use super::{
    FIXED_DT_120HZ, fnv1a_bytes, fnv1a_f32, fnv1a_u64, fnv1a_vec3, has_group, prop_f32, prop_vec3,
};
use bevy_math::Vec3;
use foreplay_core::mass_city::{
    IntersectionEntryRequest, MassCrowdAgent, MovementKind, SignalAspect,
    TrafficIntersectionController, TrafficSignalConfig, VatCrowdBatcher,
};
use foreplay_ir::IrScene;
use foreplay_physics::vehicle::{LeadVehicleObservation, TrafficIdmConfig, TrafficVehicleFollower};

const DIRECTIONS: [Vec3; 4] = [Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z, Vec3::X];
const STOP: f32 = 32.0;
const CLEAR: f32 = 52.0;
const WALK_TICKS: u32 = 840;

/// Four independent 80 m approaches, each with one recirculating vehicle.
/// Pedestrians traverse the 8 m crosswalks in alternating directions.
#[derive(Debug, Clone)]
pub struct TrafficCrossing {
    center: Vec3,
    signal: TrafficIntersectionController,
    cars: [TrafficVehicleFollower; 4],
    walkers: Vec<MassCrowdAgent>,
    batch: VatCrowdBatcher,
    walk_ticks: u32,
    pub vehicles_cleared: u64,
    pub pedestrian_crossings: u64,
}

impl TrafficCrossing {
    pub(super) fn hydrate(scene: &IrScene) -> Option<Self> {
        let node = scene
            .nodes
            .values()
            .find(|n| has_group(n, "traffic_crossing"))?;
        let count = prop_f32(node, "pedestrians_per_crosswalk")
            .unwrap_or(4.0)
            .clamp(1.0, 4.0) as usize;
        let speed = prop_f32(node, "approach_speed_mps")
            .unwrap_or(9.0)
            .clamp(6.0, 12.0);
        let mut signal = TrafficIntersectionController::new_four_way(
            0,
            TrafficSignalConfig {
                include_left_turn_phases: false,
                north_south_green_ticks: 600,
                east_west_green_ticks: 600,
                yellow_ticks: 240,
                mandatory_all_red_ticks: 240,
                pedestrian_scramble_ticks: WALK_TICKS,
                allow_yellow_dilemma_clearance: false,
                ..Default::default()
            },
        );
        let cars = std::array::from_fn(|i| {
            signal.set_downstream_lane_state(i as u32, 0, 1);
            TrafficVehicleFollower::new(
                i as u32,
                0.0,
                speed,
                TrafficIdmConfig {
                    desired_speed_mps: speed,
                    ..Default::default()
                },
            )
        });
        let mut crossing = Self {
            center: prop_vec3(node, "position").unwrap_or(Vec3::ZERO),
            signal,
            cars,
            walkers: Vec::with_capacity(count * 4),
            batch: VatCrowdBatcher::default(),
            walk_ticks: 0,
            vehicles_cleared: 0,
            pedestrian_crossings: 0,
        };
        for (side, dir) in DIRECTIONS.iter().enumerate() {
            for slot in 0..count {
                let pos =
                    crossing.center + *dir * (4.5 + slot as f32 * 0.85) - dir.cross(Vec3::Y) * 4.0;
                crossing.walkers.push(MassCrowdAgent::from_kinematics(
                    (side * count + slot) as u64,
                    pos,
                    Vec3::ZERO,
                    0.0,
                ));
            }
        }
        crossing.batch.pack_agents(&crossing.walkers, &[], 0.0);
        Some(crossing)
    }

    /// World-space front bumper coordinates in north, east, south, west order.
    pub fn vehicle_positions(&self) -> [Vec3; 4] {
        std::array::from_fn(|i| {
            self.center
                + DIRECTIONS[i] * (self.cars[i].distance_along_lane_m - 40.0)
                + DIRECTIONS[i].cross(Vec3::Y) * 1.75
        })
    }

    pub fn crowd(&self) -> &VatCrowdBatcher {
        &self.batch
    }

    pub(super) fn step(&mut self) {
        // Hold all-red until the last rear bumper clears the far crosswalk.
        if self.signal.current_phase()
            != foreplay_core::mass_city::TrafficSignalPhase::AllRedClearance
            || self.signal.active_reservation_count() == 0
        {
            self.signal.step();
        }
        for car in &mut self.cars {
            let id = u64::from(car.lane_id);
            let before = car.distance_along_lane_m;
            let request = IntersectionEntryRequest::new(
                id,
                car.lane_id,
                MovementKind::Through,
                car.lane_id,
                STOP - before,
                car.speed_mps,
            );
            let lead = if before < STOP {
                self.signal
                    .can_enter_intersection(&request)
                    .to_virtual_lead_observation()
                    .map(|(gap_m, speed_mps)| LeadVehicleObservation { gap_m, speed_mps })
            } else {
                None
            };
            car.step_lane(FIXED_DT_120HZ, lead);
            if before < STOP
                && car.distance_along_lane_m >= STOP
                && self.signal.reserve_intersection_passage(&request).is_err()
            {
                car.distance_along_lane_m = STOP - 0.001;
                car.speed_mps = 0.0;
            }
            if before < CLEAR && car.distance_along_lane_m >= CLEAR {
                self.signal.release_intersection_passage(id);
                self.vehicles_cleared += 1;
            }
            if car.distance_along_lane_m >= 80.0 {
                car.distance_along_lane_m -= 80.0;
            }
        }
        let walking = self
            .signal
            .signal_aspect(0, MovementKind::PedestrianCrosswalk)
            == SignalAspect::Walk
            && self.signal.active_reservation_count() == 0;
        let direction = if self.walk_ticks < WALK_TICKS {
            1.0
        } else {
            -1.0
        };
        let progress =
            (self.walk_ticks % WALK_TICKS + u32::from(walking)) as f32 / WALK_TICKS as f32;
        let count = self.walkers.len() / 4;
        for (i, agent) in self.walkers.iter_mut().enumerate() {
            let heading = DIRECTIONS[i / count].cross(Vec3::Y) * direction;
            let velocity = if walking {
                heading * (8.0 / (WALK_TICKS as f32 * FIXED_DT_120HZ))
            } else {
                Vec3::ZERO
            };
            *agent = MassCrowdAgent::from_kinematics(
                agent.actor_id,
                self.center
                    + DIRECTIONS[i / count] * (4.5 + (i % count) as f32 * 0.85)
                    + heading * (8.0 * progress - 4.0),
                velocity,
                heading.x.atan2(heading.z),
            );
        }
        if walking {
            self.walk_ticks = (self.walk_ticks + 1) % (WALK_TICKS * 2);
            if self.walk_ticks.is_multiple_of(WALK_TICKS) {
                self.pedestrian_crossings += self.walkers.len() as u64;
            }
        }
        self.batch.pack_agents(&self.walkers, &[], FIXED_DT_120HZ);
    }

    pub(super) fn hash_into(&self, hash: &mut u64) {
        fnv1a_vec3(hash, self.center);
        fnv1a_u64(hash, self.signal.tick());
        fnv1a_u64(hash, self.vehicles_cleared);
        fnv1a_u64(hash, self.pedestrian_crossings);
        fnv1a_u64(hash, u64::from(self.walk_ticks));
        for car in &self.cars {
            fnv1a_f32(hash, car.distance_along_lane_m);
            fnv1a_f32(hash, car.speed_mps);
            fnv1a_f32(hash, car.config.desired_speed_mps);
        }
        for instance in self.batch.instances() {
            fnv1a_bytes(hash, &instance.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydration::HydratedGameSession;
    const SCENE: &str =
        include_str!("../../../../templates/lantern-crossing/lantern_crossing.fscn");

    #[test]
    fn lantern_crossing_replays_two_scrambles() {
        let mut session = HydratedGameSession::from_fscn_str(SCENE).unwrap();
        let mut replay = session.clone();
        let initial = session.crossing.as_ref().unwrap().clone();
        let mut observed_stop = false;
        let mut observed_walk = false;
        for _ in 0..6600 {
            session.step_120hz();
            let crossing = session.crossing.as_ref().unwrap();
            let signal = &crossing.signal;
            assert!(!signal.has_conflicting_greens());
            assert_eq!(crossing.crowd().instance_count(), 16);
            assert_eq!(
                crossing
                    .cars
                    .iter()
                    .filter(|car| (STOP..CLEAR).contains(&car.distance_along_lane_m))
                    .count(),
                signal.active_reservation_count()
            );
            for car in &crossing.cars {
                if car.distance_along_lane_m < STOP
                    && car.speed_mps < 0.5
                    && signal.signal_aspect(car.lane_id, MovementKind::Through) == SignalAspect::Red
                {
                    observed_stop = true;
                }
            }
            if crossing.walkers[0].velocity.length() > 0.0 {
                observed_walk = true;
                assert_eq!(signal.active_reservation_count(), 0);
                assert_eq!(
                    signal.signal_aspect(0, MovementKind::PedestrianCrosswalk),
                    SignalAspect::Walk
                );
                assert!(
                    crossing
                        .cars
                        .iter()
                        .all(|car| !(STOP..CLEAR).contains(&car.distance_along_lane_m))
                );
            }
        }
        let crossing = session.crossing.as_ref().unwrap();
        assert!(observed_walk && observed_stop);
        assert!(crossing.vehicles_cleared >= 8);
        assert_eq!(crossing.pedestrian_crossings, 32);
        assert_eq!(crossing.walkers[0].position, initial.walkers[0].position);
        assert_ne!(crossing.vehicle_positions(), initial.vehicle_positions());
        assert_eq!(session.telemetry_receipt(), replay.run_headless_ticks(6600));
        println!(
            "cleared={} pedestrian_crossings={} VAT bytes={}",
            crossing.vehicles_cleared,
            crossing.pedestrian_crossings,
            crossing.crowd().to_gpu_bytes().len()
        );
    }
}
