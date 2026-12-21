//! CampRoad held-out bend replays through the normal 120 Hz steering input.

use std::error::Error;
use std::io::Write;

use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::camp_road::CampRoad;
use foreplay_gameplay::drift::{GaussianFlowAnchor, GaussianFlowGuide, GuidanceState};
use foreplay_gameplay::vehicle::{Vehicle, VehicleArchetype, VehicleInput};

const BRANCH: u32 = 1;
const STEER_CAP: f32 = 0.35;
const TARGET_SPEED_MPS: f32 = 8.5;
const MAX_TICKS: u32 = 1800;

#[derive(Clone, Copy)]
struct Trial {
    name: &'static str,
    start_m: f32,
    end_m: f32,
    offset_m: f32,
    yaw_offset_rad: f32,
    speed_mps: f32,
    override_steer: f32,
}

const TRIALS: [Trial; 2] = [
    Trial {
        name: "climbing-bend",
        start_m: 26.5,
        end_m: 71.0,
        offset_m: -0.95,
        yaw_offset_rad: 0.13,
        speed_mps: 6.2,
        override_steer: -0.24,
    },
    Trial {
        name: "reverse-bend",
        start_m: 79.5,
        end_m: 124.0,
        offset_m: 1.10,
        yaw_offset_rad: -0.12,
        speed_mps: 7.3,
        override_steer: 0.27,
    },
];

fn xz(v: Vec3) -> Vec2 {
    Vec2::new(v.x, v.z)
}

fn road_guide(road: &CampRoad) -> GaussianFlowGuide {
    let count = (road.length_m() / 3.0).ceil() as u32;
    let anchors = (0..=count)
        .map(|index| {
            let station = road.station(index as f32 * 3.0);
            let (sin, cos) = station.heading_rad.sin_cos();
            GaussianFlowAnchor {
                branch: BRANCH,
                center: xz(station.center),
                tangent: Vec2::new(sin, cos),
                travel_mps: TARGET_SPEED_MPS,
                lateral_mps: 0.0,
                sigma: [3.6, 2.5, 5.0, 3.5],
            }
        })
        .collect();
    GaussianFlowGuide::new(anchors).expect("valid CampRoad anchors")
}

fn observation(car: &Vehicle) -> GuidanceState {
    GuidanceState {
        branch: BRANCH,
        position: xz(car.pos),
        heading: xz(car.forward()).normalize_or_zero(),
        velocity: xz(car.vel),
        grounded_wheels: car.wheels.iter().filter(|wheel| wheel.contact).count() as u8,
    }
}

fn proportional_steer(
    road: &CampRoad,
    station_m: f32,
    state: GuidanceState,
    mut input: VehicleInput,
) -> VehicleInput {
    if input.steer == 0.0 && state.grounded_wheels >= 3 && state.velocity.dot(state.heading) >= 1.0
    {
        let target = xz(road
            .station(station_m + 4.0 + state.velocity.length() * 0.45)
            .center);
        let direction = (target - state.position).normalize_or_zero();
        let angle = state
            .heading
            .perp_dot(direction)
            .atan2(state.heading.dot(direction));
        input.steer = (1.8 * angle).clamp(-STEER_CAP, STEER_CAP);
    }
    input
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Summary {
    ticks: u32,
    last_station_m: f32,
    rms_offset_m: f32,
    peak_offset_m: f32,
    max_steer: f32,
    steer_change_total: f32,
    override_ticks: u32,
    outside_lane_ticks: u32,
    digest: u64,
}

fn run(
    road: &CampRoad,
    guide: Option<&GaussianFlowGuide>,
    trial: Trial,
    relaxation_m: f32,
) -> Result<Summary, Box<dyn Error>> {
    let station = road.station(trial.start_m);
    let start = station.point_at_offset(trial.offset_m);
    let mut car = Vehicle::new(
        VehicleArchetype::VanguardMuscle,
        start,
        station.heading_rad + trial.yaw_offset_rad,
        road,
    );
    car.occupied = true;
    car.set_lateral_relaxation_length_m(relaxation_m);
    for _ in 0..120 {
        car.step_120hz(&VehicleInput::default(), road);
    }
    let forward = xz(car.forward()).normalize_or_zero();
    car.vel = Vec3::new(forward.x, 0.0, forward.y) * trial.speed_mps;
    car.ang = Vec3::ZERO;
    for wheel in &mut car.wheels {
        wheel.omega = trial.speed_mps / car.spec.wheel_radius_m;
    }

    let mut summary = Summary::default();
    let mut offset_sq = 0.0_f32;
    let mut last_steer = 0.0_f32;
    let mut sample = road.sample(car.pos.x, car.pos.z);
    for tick in 1..=MAX_TICKS {
        let manual_steer = if (85..=99).contains(&tick) {
            trial.override_steer
        } else {
            0.0
        };
        let error_mps = TARGET_SPEED_MPS - car.forward_speed();
        let request = VehicleInput {
            throttle: (0.35 * error_mps).clamp(0.0, 0.65),
            brake: (-0.25 * error_mps).clamp(0.0, 0.8),
            steer: manual_steer,
            ..VehicleInput::default()
        };
        let state = observation(&car);
        let input = guide.map_or_else(
            || proportional_steer(road, sample.station_m, state, request),
            |guide| guide.steer(state, request, STEER_CAP),
        );
        if manual_steer != 0.0 && input.steer != manual_steer {
            return Err("guidance changed deliberate steering".into());
        }
        car.step_120hz(&input, road);
        if !car.pos.is_finite() || !car.vel.is_finite() {
            return Err(format!("invalid vehicle state on {} at tick {tick}", trial.name).into());
        }
        sample = road.sample(car.pos.x, car.pos.z);
        summary.ticks = tick;
        summary.last_station_m = sample.station_m;
        summary.peak_offset_m = summary.peak_offset_m.max(sample.offset_m.abs());
        summary.max_steer = summary.max_steer.max(input.steer.abs());
        summary.steer_change_total += (input.steer - last_steer).abs();
        summary.override_ticks += u32::from(manual_steer != 0.0);
        summary.outside_lane_ticks +=
            u32::from(sample.offset_m.abs() > road.station(sample.station_m).half_lane_m);
        offset_sq += sample.offset_m * sample.offset_m;
        last_steer = input.steer;
        if sample.station_m >= trial.end_m {
            break;
        }
    }
    summary.rms_offset_m = (offset_sq / summary.ticks as f32).sqrt();
    summary.digest = car.digest();
    Ok(summary)
}

pub(super) fn compare(relaxation_m: f32, output: &mut impl Write) -> Result<(), Box<dyn Error>> {
    let road = CampRoad::default();
    let guide = road_guide(&road);
    writeln!(
        output,
        "trial,mode,ticks,finish_station_m,rms_offset_m,peak_offset_m,peak_steer,steer_change_total,manual_override_ticks,outside_lane_ticks,vehicle_digest"
    )?;
    for trial in TRIALS {
        for (mode, guide) in [("proportional", None), ("gaussian", Some(&guide))] {
            let summary = run(&road, guide, trial, relaxation_m)?;
            writeln!(
                output,
                "{},{mode},{},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{:016x}",
                trial.name,
                summary.ticks,
                summary.last_station_m,
                summary.rms_offset_m,
                summary.peak_offset_m,
                summary.max_steer,
                summary.steer_change_total,
                summary.override_ticks,
                summary.outside_lane_ticks,
                summary.digest
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_and_proportional_guidance_finish_held_out_entries_with_player_override() {
        let road = CampRoad::default();
        let guide = road_guide(&road);
        for trial in TRIALS {
            for mode in [None, Some(&guide)] {
                let result = run(&road, mode, trial, 0.0).unwrap();
                assert!(
                    result.last_station_m >= trial.end_m,
                    "{}: {result:?}",
                    trial.name
                );
                assert_eq!(result.override_ticks, 15);
                assert_eq!(result.outside_lane_ticks, 0, "{}: {result:?}", trial.name);
                assert!(result.max_steer <= STEER_CAP);
                assert_eq!(result, run(&road, mode, trial, 0.0).unwrap());
            }
        }
    }
}
