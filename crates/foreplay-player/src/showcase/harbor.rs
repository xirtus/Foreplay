// SPDX-License-Identifier: MPL-2.0
//! Harbor-side service traffic. The directed routes are original, derived
//! from the playable IR road bounds. See docs/ports/city-sample/retention.md
//! for the measured vehicle/walkway topology behind city_lanes.
use super::{Game, mobility, terrain};
use bevy_math::{Vec3, vec3};
use foreplay_core::city_lanes::{Agent, Lane, Network, Role};
use foreplay_ir::{IrScene, IrValue};
use foreplay_render::det_math::det_sin_cos;

pub const MEDIAN_X: f32 = -7.39;
pub const MEDIAN_WIDTH: f32 = 0.34;
pub const MEDIAN_HEIGHT: f32 = 0.52;
pub const ROAD_MIN: f32 = -143.;
pub const ROAD_MAX: f32 = 11.;
pub const CURB: f32 = -10.38;
pub const WALK_HEIGHT: f32 = 0.17;
pub const SERVICE_X: f32 = -9.;
pub const SIGNAL: f32 = -61.;
const DEPOT: f32 = ROAD_MIN + 2.;
const TERMINUS: f32 = ROAD_MAX - 2.;
const INBOUND: u32 = 1;
const EXIT: u32 = 2;
const WALK: u32 = 3;
const CARS: usize = 7;
const WALKERS: usize = 24;
const DT: f32 = 1. / 120.;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Traveler {
    pub id: u64,
    pub walker: bool,
    pub feet: Vec3,
    pub forward: Vec3,
    pub speed: f32,
    pub travel: f32,
}

#[derive(Debug)]
pub struct Street {
    network: Network,
    agents: Vec<Agent>,
    travel: Vec<f32>,
    green: bool,
    braking: bool,
}

pub fn ground(x: f32, z: f32) -> f32 {
    terrain::offset(Game::Driving, x, z)
}
fn road(x: f32, z: f32) -> Vec3 {
    vec3(x, ground(x, z), z)
}
fn span(x: f32, from: f32, to: f32) -> Vec<Vec3> {
    let n = (to - from).abs().ceil() as usize;
    (0..=n)
        .map(|k| road(x, from + (to - from) * k as f32 / n as f32))
        .collect()
}
fn sidewalk() -> Vec<Vec3> {
    let mut points = Vec::new();
    for sign in [1., -1.] {
        let north = -137.;
        let south = 6.;
        let center = -11.16;
        let radius = 0.39;
        let (from, to) = if sign > 0. {
            (north, south)
        } else {
            (south, north)
        };
        points.extend(span(center + radius * sign, from, to));
        for i in 1..8 {
            let theta = std::f32::consts::PI * i as f32 / 8.;
            let (s, c) = det_sin_cos(theta);
            points.push(road(center + sign * radius * c, to + sign * radius * s));
        }
    }
    points.push(points[0]);
    points
}

impl Street {
    pub(super) fn new() -> Result<Self, String> {
        let source = IrScene::from_fscn_str(mobility::ROAD).map_err(|e| e.to_string())?;
        let course = source
            .nodes
            .values()
            .find(|n| n.groups.iter().any(|s| s == "course"))
            .ok_or("missing causeway")?;
        let (Some(IrValue::Vec3(p)), Some(IrValue::Vec3(size))) = (
            course.properties.get("position"),
            course.properties.get("size"),
        ) else {
            return Err("causeway dimensions".into());
        };
        if p[0] != 0.
            || p[2] - size[2] * 0.5 != ROAD_MIN
            || p[2] + size[2] * 0.5 != ROAD_MAX
            || size[0] != 24.
        {
            return Err("Windward lanes require the authored causeway extents".into());
        }
        let network = Network::new(vec![
            Lane::new(
                INBOUND,
                Role::Vehicle,
                span(SERVICE_X, DEPOT, SIGNAL),
                8.8,
                vec![EXIT],
            ),
            Lane::new(
                EXIT,
                Role::Vehicle,
                span(SERVICE_X, SIGNAL, TERMINUS),
                8.8,
                vec![],
            ),
            Lane::new(WALK, Role::Pedestrian, sidewalk(), 1.65, vec![WALK]),
        ])?;
        let mut agents = Vec::new();
        for (i, z) in [-133., -109., -91., -68., -52., -32., -12.]
            .into_iter()
            .enumerate()
        {
            let (lane, start) = if z < SIGNAL {
                (INBOUND, DEPOT)
            } else {
                (EXIT, SIGNAL)
            };
            let mut a = Agent::new(i as u64, lane, z - start);
            a.speed_limit = 7.1 + 0.25 * ((i * 5) % 7) as f32;
            a.speed = a.speed_limit;
            agents.push(a);
        }
        // Friends in pairs and occasional solo walkers. Their walking phase
        // follows actual travel, including when a faster walker queues.
        let mut d = 2.;
        for i in 0..WALKERS {
            let mut a = Agent::new((CARS + i) as u64, WALK, d);
            a.speed_limit = 0.91 + 0.13 * ((i * 7) % 6) as f32;
            a.speed = a.speed_limit;
            agents.push(a);
            d += [2.1, 20.3, 11.7, 13.3, 2.8, 18.2][i % 6];
        }
        let travel = agents.iter().map(|a| a.distance).collect();
        Ok(Self {
            network,
            agents,
            travel,
            green: true,
            braking: false,
        })
    }

    pub fn braking(&self) -> bool {
        self.braking
    }
    pub fn green(&self) -> bool {
        self.green
    }
    pub fn travelers(&self) -> impl Iterator<Item = Traveler> + '_ {
        self.agents.iter().zip(&self.travel).map(|(a, &travel)| {
            let pose = self.network.pose(a).expect("validated harbor route");
            let walker = a.lane == WALK;
            let feet = road(pose.position.x, pose.position.z)
                + Vec3::Y * if walker { WALK_HEIGHT } else { 0. };
            Traveler {
                id: a.id,
                walker,
                feet,
                forward: pose.forward,
                speed: a.speed,
                travel,
            }
        })
    }

    pub(super) fn step(&mut self, tick: u64, braking: bool) {
        self.braking = braking;
        let green = !(80..590).contains(&(tick % 1320));
        if green != self.green {
            self.network.set_open(EXIT, green).expect("indexed exit");
            self.green = green;
        }
        let before: [(u32, f32); CARS + WALKERS] =
            std::array::from_fn(|i| (self.agents[i].lane, self.agents[i].distance));
        self.network
            .step(&mut self.agents, DT)
            .expect("fixed positive step on validated lanes");
        for ((a, total), (lane, d)) in self.agents.iter().zip(&mut self.travel).zip(before) {
            let wrap = if lane != a.lane || a.distance < d {
                self.network.length(lane).unwrap()
            } else {
                0.
            };
            *total += wrap + a.distance - d;
        }
        // A departing vehicle can return through the far covered depot only
        // when the inbound pocket has room. Never stack cars at the boundary.
        let exit = self.network.length(EXIT).unwrap();
        if !self.agents[..CARS]
            .iter()
            .any(|a| a.lane == INBOUND && a.distance < 14.)
            && let Some(a) = self.agents[..CARS]
                .iter_mut()
                .find(|a| a.lane == EXIT && a.distance >= exit - 0.001)
        {
            a.lane = INBOUND;
            a.distance = 0.;
            a.speed = 0.;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::showcase::{Session, api::LabInput};

    #[test]
    fn populations_keep_clearance_through_queues_turns_and_reentry() {
        let mut s = Street::new().unwrap();
        let mut stopped = false;
        let mut resumed = false;
        let mut returns = 0;
        for t in 0..7200 {
            s.step(t, false);
            for (i, a) in s.agents.iter().enumerate() {
                let p = s.network.pose(a).unwrap().position;
                if a.lane == WALK {
                    assert!(p.x > -11.57 && p.x < -10.74);
                } else {
                    assert!(p.x - 1. > CURB && p.x + 1. < MEDIAN_X - MEDIAN_WIDTH * 0.5);
                    stopped |= !s.green && (p.z - SIGNAL).abs() < 0.1 && a.speed < 0.1;
                    resumed |= stopped
                        && s.green
                        && a.lane == EXIT
                        && (p.z - SIGNAL).abs() < 1.
                        && a.speed > 0.3;
                    if a.lane == INBOUND && a.distance == 0. {
                        returns += 1;
                    }
                }
                for b in &s.agents[..i] {
                    let q = s.network.pose(b).unwrap().position;
                    let gap = match (a.lane == WALK, b.lane == WALK) {
                        (true, true) => 0.62,
                        (false, false) => 4.1,
                        _ => 1.38,
                    };
                    assert!(p.distance(q) > gap, "tick {t}: {p} vs {q}");
                }
            }
        }
        assert!(stopped && resumed && returns > 7);
    }

    #[test]
    fn scripted_route_keeps_recorded_trace_and_freezes_at_finish() {
        let result = crate::showcase::verify_game(Game::Driving).unwrap();
        assert_eq!(result.trace_hash, "1456b2449bdf056e");
        let mut drive = Session::new(Game::Driving, true).unwrap();
        let roster = |s: &Session| s.harbor().unwrap().travelers().collect::<Vec<_>>();
        let before = roster(&drive);
        for _ in 0..result.completion_tick {
            drive.step(LabInput::default());
        }
        let end = roster(&drive);
        assert_ne!(end, before);
        for _ in 0..30 {
            drive.step(LabInput::default());
        }
        assert_eq!(roster(&drive), end);
        for game in Game::ALL.into_iter().filter(|&g| g != Game::Driving) {
            assert!(Session::new(game, false).unwrap().harbor().is_none());
        }
    }
}
