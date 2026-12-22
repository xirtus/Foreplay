//! AI traffic on the island's road network.
//!
//! A handful of cars drive the asphalt and lane roads of the layout on the
//! same vehicle rig as the parked cars: each is an ordinary [`Garage`] car,
//! so it collides, dents, loses glass and parts, burns and explodes exactly
//! like them, and the player can take it over (F). The AI only writes the
//! car's [`VehicleInput`] (`Garage::autopilot`).
//!
//! - **Lanes:** each road is a polyline; a driver follows the right-hand lane
//!   (a quarter of the road width off the centre line) with pure-pursuit
//!   steering toward a look-ahead point.
//! - **Following:** Intelligent Driver Model longitudinal control with the
//!   parameters of foreplay-core's `gpu_traffic_tiers::TrafficTierConfig`
//!   (headway, minimum gap, comfort braking) against the nearest car or
//!   walker ahead in its lane, plus a curve speed limit.
//! - **Junctions:** where two roads meet (or a road meets itself) a driver
//!   stops at the line, waits ~1.2 s, then goes when the box is clear,
//!   possibly turning onto the other road; at a dead end it turns round.
//! - **Tiers:** drivers beyond the meso band (`meso_demote_m`) of the camera
//!   are parked (brakes on) to save the rig its work; ideas from
//!   foreplay-player `fernbank_world_population` (population around the
//!   player, budgets by distance).
//! - A driver whose car is wrecked, on its roof or taken by the player is
//!   released for good.

use super::drive::Garage;
use crate::layout::{Layout, RoadKind};
use bevy_math::{Vec2, Vec3};
use foreplay_core::gpu_traffic_tiers::TrafficTierConfig;
use foreplay_gameplay::vehicle::VehicleInput;
use foreplay_gameplay::{Vehicle, VehicleArchetype, WorldQuery};

/// Cars driving at once.
pub const TRAFFIC_CARS: usize = 6;

/// One drivable road: centre line, width, closed loop, cruise speed (m/s).
#[derive(Clone, Debug)]
pub struct Lane {
    pub pts: Vec<Vec3>,
    /// Cumulative length at each point.
    pub cum: Vec<f32>,
    pub width: f32,
    pub closed: bool,
    pub cruise: f32,
}

impl Lane {
    fn len(&self) -> f32 {
        *self.cum.last().unwrap_or(&0.0) + if self.closed { seg_len(self.pts[self.pts.len() - 1], self.pts[0]) } else { 0.0 }
    }

    fn wrap(&self, s: f32) -> f32 {
        if self.closed {
            s.rem_euclid(self.len())
        } else {
            s.clamp(0.0, self.len())
        }
    }

    /// Centre point and unit tangent (+s direction) at arc length `s`.
    pub fn at(&self, s: f32) -> (Vec3, Vec3) {
        let s = self.wrap(s);
        let n = self.pts.len();
        let k = match self.cum.binary_search_by(|c| c.total_cmp(&s)) {
            Ok(k) => k,
            Err(k) => k.saturating_sub(1),
        }
        .min(n - 1);
        let a = self.pts[k];
        let b = if k + 1 < n { self.pts[k + 1] } else if self.closed { self.pts[0] } else { a };
        let seg = seg_len(a, b).max(1e-3);
        let t = ((s - self.cum[k]) / seg).clamp(0.0, 1.0);
        let tan = Vec3::new(b.x - a.x, 0.0, b.z - a.z).normalize_or(Vec3::Z);
        (a.lerp(b, t), tan)
    }

    /// Arc length of the centre-line point nearest `p` (xz) and its distance.
    pub fn project(&self, p: Vec3) -> (f32, f32) {
        self.project_near(p, None)
    }

    /// Like [`Self::project`], but only along the lane within `window` m of
    /// arc length `s0` (so a switchback or a loop passing close by does not
    /// steal the driver's place on its own road).
    pub fn project_near(&self, p: Vec3, near: Option<(f32, f32)>) -> (f32, f32) {
        let n = self.pts.len();
        let count = if self.closed { n } else { n - 1 };
        let q = Vec2::new(p.x, p.z);
        let len = self.len();
        let mut best = (0.0, f32::MAX);
        for k in 0..count {
            if let Some((s0, window)) = near {
                let mid = self.cum[k];
                let mut ds = (mid - s0).abs();
                if self.closed {
                    ds = ds.min(len - ds);
                }
                if ds > window + seg_len(self.pts[k], self.pts[(k + 1) % n]) {
                    continue;
                }
            }
            let a = self.pts[k];
            let b = self.pts[(k + 1) % n];
            let (a2, b2) = (Vec2::new(a.x, a.z), Vec2::new(b.x, b.z));
            let ab = b2 - a2;
            let t = ((q - a2).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = (a2 + ab * t).distance(q);
            if d < best.1 {
                best = (self.cum[k] + t * ab.length(), d);
            }
        }
        best
    }
}

fn seg_len(a: Vec3, b: Vec3) -> f32 {
    Vec2::new(b.x - a.x, b.z - a.z).length()
}

/// A place where a driver on `lane` at `s` may stop and turn onto `other` at `other_s`.
#[derive(Clone, Copy, Debug)]
pub struct Junction {
    pub lane: usize,
    pub s: f32,
    pub other: usize,
    pub other_s: f32,
    pub pos: Vec3,
}

/// The road network the drivers use.
#[derive(Clone, Debug, Default)]
pub struct Network {
    pub lanes: Vec<Lane>,
    pub junctions: Vec<Junction>,
}

impl Network {
    pub fn build(lay: &Layout) -> Self {
        let mut lanes = Vec::new();
        for r in &lay.roads {
            let cruise = match r.kind {
                RoadKind::Asphalt => 12.5,
                RoadKind::Lane => 8.0,
                _ => continue,
            };
            if r.pts.len() < 3 {
                continue;
            }
            let mut cum = vec![0.0];
            for k in 1..r.pts.len() {
                cum.push(cum[k - 1] + seg_len(r.pts[k - 1], r.pts[k]));
            }
            if cum[cum.len() - 1] < 40.0 {
                continue;
            }
            lanes.push(Lane { pts: r.pts.clone(), cum, width: r.width, closed: r.closed, cruise });
        }
        // junctions: a point of one road within reach of another road (or a far part of itself)
        let mut junctions: Vec<Junction> = Vec::new();
        for (i, a) in lanes.iter().enumerate() {
            for (j, b) in lanes.iter().enumerate() {
                for (k, p) in a.pts.iter().enumerate() {
                    let (bs, d) = b.project(*p);
                    let reach = (a.width + b.width) * 0.5 + 1.0;
                    if d > reach {
                        continue;
                    }
                    let s = a.cum[k];
                    if i == j && ((bs - s).abs() < 60.0 || (a.closed && (a.len() - (bs - s).abs()) < 60.0)) {
                        continue;
                    }
                    if junctions.iter().any(|q| q.lane == i && q.other == j && (q.s - s).abs() < 25.0) {
                        continue;
                    }
                    junctions.push(Junction { lane: i, s, other: j, other_s: bs, pos: *p });
                }
            }
        }
        Self { lanes, junctions }
    }
}

/// Where a driver is going.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Cruise,
    /// Stopped at the junction (index), waiting since (s).
    Stop(usize, f32),
    /// Crossing the junction (index) until past it.
    Cross(usize),
    /// Backing out of a jam for this long (s).
    Reverse(f32),
    /// Three-point turn at a dead end: stage (0 forward on left lock,
    /// 1 back on right lock) and time in the stage. `dir` is already flipped.
    Turn(u8, f32),
}

#[derive(Clone, Debug)]
pub struct Driver {
    /// Index of the car in the garage.
    pub car: usize,
    pub lane: usize,
    /// +1 along the polyline, -1 against it.
    pub dir: f32,
    pub s: f32,
    phase: Phase,
    stuck: f32,
    last_junction: Option<usize>,
    pub input: VehicleInput,
    rng: u64,
    released: bool,
}

impl Driver {
    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / 16_777_216.0
    }
}

/// The traffic system.
#[derive(Debug, Default)]
pub struct Traffic {
    pub net: Network,
    pub drivers: Vec<Driver>,
    cfg: TrafficTierConfig,
    spawned: bool,
}

impl Traffic {
    pub fn new(lay: &Layout) -> Self {
        Self { net: Network::build(lay), drivers: Vec::new(), cfg: TrafficTierConfig::default().sanitized(), spawned: false }
    }

    /// Put [`TRAFFIC_CARS`] cars on the roads (once), spread out, clear of
    /// the player and the parked cars, reusing the garage's car models.
    pub fn spawn(&mut self, garage: &mut Garage, world: &dyn WorldQuery, player: Vec3) {
        if self.spawned || self.net.lanes.is_empty() {
            return;
        }
        self.spawned = true;
        let models: Vec<_> = (0..garage.cars.len()).filter_map(|i| garage.model(i)).collect();
        let arch = [VehicleArchetype::ApexGT, VehicleArchetype::VanguardMuscle, VehicleArchetype::Outlander4x4];
        // longest roads first
        let mut order: Vec<usize> = (0..self.net.lanes.len()).collect();
        order.sort_by(|a, b| self.net.lanes[*b].len().total_cmp(&self.net.lanes[*a].len()));
        let mut placed: Vec<Vec3> = garage.cars.iter().map(|c| c.pos).collect();
        let mut k = 0usize;
        let mut attempts = 0;
        while self.drivers.len() < TRAFFIC_CARS && attempts < 400 {
            attempts += 1;
            let li = order[(k / 2) % order.len().min(3)];
            k += 1;
            let lane = &self.net.lanes[li];
            let frac = ((attempts as f32) * 0.618_034).fract();
            let s = lane.len() * frac;
            let dir = if attempts % 2 == 0 { 1.0 } else { -1.0 };
            let (c, t) = lane.at(s);
            let fwd = t * dir;
            let right = Vec3::new(-fwd.z, 0.0, fwd.x);
            let p = c + right * lane.width * 0.25;
            let p = Vec3::new(p.x, world.height(p.x, p.z), p.z);
            if p.distance(player) < 35.0 || placed.iter().any(|q| q.distance(p) < 25.0) || world.blocked(p, 2.2) || p.y < 0.5 {
                continue;
            }
            let yaw = fwd.x.atan2(fwd.z);
            let idx = if models.is_empty() {
                let a = arch[self.drivers.len() % arch.len()];
                garage.push(Vehicle::new(a, p, yaw, world), [[0.75, 0.12, 0.1, 1.0], [0.1, 0.25, 0.6, 1.0], [0.85, 0.85, 0.8, 1.0]][self.drivers.len() % 3])
            } else {
                // vans and buses are too wide for the town lanes: prefer the small cars
                let m = models[(self.drivers.len() * 3 + 1) % models.len()].clone();
                garage.push_model(m, p, yaw, world)
            };
            placed.push(p);
            let seed = 0x1234_5678_9abc_def1u64 ^ ((idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            self.drivers.push(Driver { car: idx, lane: li, dir, s, phase: Phase::Cruise, stuck: 0.0, last_junction: None, input: VehicleInput::default(), rng: seed, released: false });
        }
    }

    /// Number of cars currently under AI control.
    pub fn active(&self) -> usize {
        self.drivers.iter().filter(|d| !d.released).count()
    }

    /// One 120 Hz tick: decide every driver's input for the next garage step.
    /// `player_car` is the car the player sits in; `walkers` people to brake for.
    pub fn step(&mut self, dt: f32, garage: &mut Garage, world: &dyn WorldQuery, player_car: Option<usize>, cam: Vec3, walkers: &[Vec3]) {
        let cfg = self.cfg;
        let net = &self.net;
        let n_cars = garage.cars.len();
        let snapshot: Vec<(Vec3, Vec3, bool)> = garage.cars.iter().map(|c| (c.pos, c.vel, c.wrecked)).collect();
        let traffic_cars: Vec<usize> = self.drivers.iter().filter(|d| !d.released).map(|d| d.car).collect();
        for d in &mut self.drivers {
            if d.released {
                continue;
            }
            if d.car >= n_cars || player_car == Some(d.car) || garage.cars[d.car].wrecked || garage.cars[d.car].burning || (garage.cars[d.car].rot * Vec3::Y).y < 0.3 {
                d.released = true;
                garage.autopilot.remove(&d.car);
                continue;
            }
            let car = &garage.cars[d.car];
            let pos = car.pos;
            // tier: far cars hold still with the brakes on (cheap and stable)
            if pos.distance(cam) > cfg.meso_demote_m {
                d.input = VehicleInput { brake: 1.0, ..VehicleInput::default() };
                garage.autopilot.insert(d.car, d.input);
                continue;
            }
            let lane = &net.lanes[d.lane];
            let fwd = car.forward();
            let speed = car.forward_speed();
            // track progress along the lane
            let (s, off) = match lane.project_near(pos, Some((d.s, 40.0))) {
                (_, off) if off == f32::MAX => lane.project(pos),
                r => r,
            };
            d.s = s;
            let mut target_v = lane.cruise;
            // curvature ahead: slow for bends
            let (_, t0) = lane.at(s);
            let (_, t1) = lane.at(s + d.dir * 22.0);
            let bend = t0.angle_between(t1);
            target_v = target_v.min(4.0 + 9.0 / (0.3 + bend * 3.0));
            // dead end: stop short of it, then a three-point turn
            let to_end = if lane.closed { f32::MAX } else if d.dir > 0.0 { lane.len() - s } else { s };
            if to_end < 12.0 && speed.abs() < 0.8 && matches!(d.phase, Phase::Cruise) {
                d.dir = -d.dir;
                d.phase = Phase::Turn(0, 0.0);
            }
            // junctions ahead on this lane
            let ahead_j = net
                .junctions
                .iter()
                .enumerate()
                .filter(|(_, j)| j.lane == d.lane)
                .map(|(k, j)| {
                    let mut ds = (j.s - s) * d.dir;
                    if lane.closed && ds < 0.0 {
                        ds += lane.len();
                    }
                    (k, ds)
                })
                .filter(|&(_, ds)| ds > 0.0 && ds < 40.0)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let mut stop_line: Option<f32> = None;
            match d.phase {
                Phase::Cruise => {
                    if let Some((k, ds)) = ahead_j {
                        if d.last_junction != Some(k) {
                            stop_line = Some(ds - 7.0);
                            if ds < 9.0 && speed.abs() < 0.8 {
                                d.phase = Phase::Stop(k, 0.0);
                            }
                        }
                    }
                }
                Phase::Stop(k, waited) => {
                    let w = waited + dt;
                    let jp = net.junctions[k].pos;
                    // go when nobody else is in the box
                    let busy = snapshot.iter().enumerate().any(|(i, (p, v, wr))| i != d.car && !wr && p.distance(jp) < 9.0 && v.length() > 0.5);
                    if w > 1.2 && !busy {
                        d.last_junction = Some(k);
                        // sometimes turn onto the crossing road
                        if d.rand() < 0.4 {
                            // turn only where the new road leads somewhere and the
                            // turn is one a car makes from a stop (< ~100 deg)
                            let j = net.junctions[k];
                            let nl = &net.lanes[j.other];
                            let mut ndir = if d.rand() < 0.5 { 1.0 } else { -1.0 };
                            let room = |dir: f32| nl.closed || if dir > 0.0 { nl.len() - j.other_s } else { j.other_s } > 40.0;
                            if !room(ndir) {
                                ndir = -ndir;
                            }
                            let (_, nt) = nl.at(j.other_s);
                            if room(ndir) && fwd.angle_between(nt * ndir) < 1.75 {
                                d.lane = j.other;
                                d.s = j.other_s;
                                d.dir = ndir;
                            }
                        }
                        d.phase = Phase::Cross(k);
                    } else {
                        d.phase = Phase::Stop(k, w);
                        stop_line = Some(0.0);
                    }
                }
                Phase::Cross(k) => {
                    if net.junctions[k].pos.distance(pos) > 14.0 {
                        d.phase = Phase::Cruise;
                    }
                }
                Phase::Reverse(left) => {
                    let l = left - dt;
                    d.phase = if l <= 0.0 { Phase::Cruise } else { Phase::Reverse(l) };
                }
                Phase::Turn(stage, t) => {
                    let t = t + dt;
                    let (_, lt) = lane.at(s);
                    let err = fwd.angle_between(lt * d.dir);
                    d.phase = match stage {
                        0 if err < 0.5 => Phase::Cruise,
                        0 if t > 4.0 => Phase::Turn(1, 0.0),
                        1 if err < 0.6 || t > 3.5 => Phase::Turn(0, 0.0),
                        _ => Phase::Turn(stage, t),
                    };
                }
            }
            if !matches!(d.phase, Phase::Turn(..)) && to_end < 60.0 {
                stop_line = Some(stop_line.map_or(to_end - 7.0, |l: f32| l.min(to_end - 7.0)));
            }
            let lane = &net.lanes[d.lane];
            // nearest obstacle ahead in our path (cars, the player's car, walkers)
            let mut gap = f32::MAX;
            let mut lead_v = 0.0;
            let mut passing = false;
            for (i, (p, v, _)) in snapshot.iter().enumerate() {
                if i == d.car {
                    continue;
                }
                let rel = *p - pos;
                let along = rel.dot(fwd);
                let side = (rel - fwd * along).length();
                // a parked or wrecked car (not one queueing in traffic): go round it
                let parked = v.length() < 0.5 && !traffic_cars.contains(&i);
                if parked && along > 0.0 && along < 28.0 && side < 3.2 {
                    passing = true;
                    if side > 1.9 {
                        continue;
                    }
                }
                if along > 0.0 && along < 45.0 && side < 2.6 {
                    let g = along - 4.6;
                    if g < gap {
                        gap = g;
                        lead_v = v.dot(fwd);
                    }
                }
            }
            for w in walkers {
                let rel = *w - pos;
                let along = rel.dot(fwd);
                let side = (rel - fwd * along).length();
                if along > 0.0 && along < 25.0 && side < 2.2 && gap > along - 3.0 {
                    gap = along - 3.0;
                    lead_v = 0.0;
                }
            }
            // static obstacles on the road ahead (props, fallen palms, boulders):
            // probe the car's path every 2 m and treat the first block as a stop
            {
                let mut k = 3.0f32;
                while k < 32.0 && k - 4.0 < gap {
                    let q = pos + fwd * k;
                    if world.blocked(Vec3::new(q.x, q.y + 0.5, q.z), 0.9) {
                        gap = gap.min((k - 4.0).max(0.05));
                        lead_v = 0.0;
                        break;
                    }
                    k += 2.0;
                }
            }
            if let Some(sl) = stop_line {
                if sl < gap {
                    gap = sl.max(0.05);
                    lead_v = 0.0;
                }
            }
            // IDM (gpu_traffic_tiers parameters)
            let v = speed.max(0.0);
            let a = cfg.idm_max_accel_mps2;
            let b = cfg.idm_comfort_decel_mps2;
            let free = (v / target_v.max(0.5)).powf(cfg.idm_delta);
            let acc = if gap < f32::MAX {
                let s_star = cfg.idm_min_gap_m + (v * cfg.idm_desired_headway_s + v * (v - lead_v) / (2.0 * (a * b).sqrt())).max(0.0);
                a * (1.0 - free - (s_star / gap.max(0.05)).powi(2))
            } else {
                a * (1.0 - free)
            }
            .clamp(-cfg.idm_max_decel_mps2, a);
            // stuck against something: back off a little
            let wants = target_v > 1.0 && gap > 6.0;
            if wants && v < 0.4 && !matches!(d.phase, Phase::Stop(..) | Phase::Reverse(_) | Phase::Turn(..)) {
                d.stuck += dt;
            } else {
                d.stuck = 0.0;
            }
            if d.stuck > 4.0 {
                d.phase = Phase::Reverse(2.0);
                d.stuck = 0.0;
            }
            // steering: pure pursuit to a point on our lane ahead
            let look = (6.0 + v * 0.9).clamp(6.0, 18.0);
            let (c, t) = lane.at(s + d.dir * look);
            let ahead = t * d.dir;
            let right = Vec3::new(-ahead.z, 0.0, ahead.x);
            let target = c + right * (lane.width * if passing { -0.2 } else { 0.25 });
            let to = target - pos;
            let local_x = to.dot(car.rot * Vec3::X);
            let local_z = to.dot(car.rot * Vec3::Z);
            let alpha = local_x.atan2(local_z.max(0.1));
            // the rig steers right for +steer, and right is local -X
            let mut steer = (-alpha * 1.9).clamp(-1.0, 1.0);
            // wandered far off the road (a crash): give up driving it
            if off > lane.width * 2.5 + 6.0 {
                d.released = true;
                garage.autopilot.remove(&d.car);
                continue;
            }
            let mut inp = VehicleInput::default();
            if let Phase::Turn(stage, t) = d.phase {
                // walking pace, full lock; the rig reverses on the brake from a stop
                if stage == 0 {
                    inp.steer = -1.0;
                    inp.throttle = if v < 2.0 { 0.35 } else { 0.0 };
                    inp.brake = if v > 3.0 { 0.4 } else { 0.0 };
                    // nose about to leave the road: back up instead
                    if t > 0.8 && off > lane.width * 0.5 + 1.0 && (target - pos).dot(fwd) < 0.0 {
                        d.phase = Phase::Turn(1, 0.0);
                    }
                } else {
                    inp.steer = 1.0;
                    inp.brake = if speed > -2.0 { 0.6 } else { 0.0 };
                }
                d.input = inp;
                garage.autopilot.insert(d.car, inp);
                continue;
            }
            if let Phase::Reverse(_) = d.phase {
                inp.brake = 0.6;
                steer = -steer;
            } else if acc > 0.05 {
                inp.throttle = (acc / a * 0.75 + 0.1).clamp(0.0, 0.85);
            } else if acc < -0.3 || (stop_line.is_some_and(|l| l < 1.0) && v < 0.5) {
                inp.brake = (-acc / cfg.idm_max_decel_mps2 * 1.4).clamp(0.15, 1.0);
                if v < 0.3 {
                    inp.brake = 0.0;
                    inp.handbrake = true;
                }
            }
            if v < -0.3 && !matches!(d.phase, Phase::Reverse(_)) {
                // rolling backwards: brake (the rig reverses only from a stop)
                inp.throttle = 0.5;
                inp.brake = 0.0;
            }
            inp.steer = steer;
            d.input = inp;
            garage.autopilot.insert(d.car, inp);
        }
    }

    /// Throttle of the AI car `i` (for engine load), if it is driven by AI.
    pub fn throttle_of(&self, car: usize) -> Option<f32> {
        self.drivers.iter().find(|d| d.car == car && !d.released).map(|d| d.input.throttle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};

    #[test]
    fn network_has_roads_and_junctions() {
        let lay = test_layout();
        let net = Network::build(lay);
        assert!(net.lanes.len() >= 2, "lanes {}", net.lanes.len());
        assert!(!net.junctions.is_empty());
        let l = &net.lanes[0];
        let (p, t) = l.at(l.len() * 0.3);
        let (s, d) = l.project(p);
        assert!(d < 0.05 && (s - l.len() * 0.3).abs() < 0.5 && (t.length() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn traffic_drives_in_lane_and_does_not_collide() {
        let lay = test_layout();
        // props are always registered in game (and by other tests, globally):
        // register them here so the run is the same in any test order
        IslandWorld::register_props(&crate::scene::Scene::build().content.instanced);
        let world = IslandWorld::new(lay);
        let mut garage = Garage::spawn_procedural(lay, &world);
        let parked = garage.cars.len();
        let mut tr = Traffic::new(lay);
        // every car near the camera's simulation band for the test
        tr.cfg.meso_demote_m = 5000.0;
        let player = lay.town.plaza;
        tr.spawn(&mut garage, &world, player);
        assert!(tr.drivers.len() >= 4, "{} cars spawned", tr.drivers.len());
        let start: Vec<Vec3> = tr.drivers.iter().map(|d| garage.cars[d.car].pos).collect();
        let mut max_off = 0.0f32;
        for tick in 0..(120 * 25) {
            let cam = garage.cars[tr.drivers[0].car].pos;
            tr.step(1.0 / 120.0, &mut garage, &world, None, cam, &[]);
            garage.step_120hz(None, &world);
            if tick > 120 * 3 {
                for d in tr.drivers.iter().filter(|d| !d.released && !matches!(d.phase, Phase::Turn(..))) {
                    let c = &garage.cars[d.car];
                    let (_, off) = tr.net.lanes[d.lane].project_near(c.pos, Some((d.s, 40.0)));
                    max_off = max_off.max(off - tr.net.lanes[d.lane].width * 0.5);
                }
            }
        }
        let moved = tr.drivers.iter().zip(&start).filter(|(d, s)| garage.cars[d.car].pos.distance(**s) > 40.0).count();
        assert!(moved >= 3, "only {moved} cars got anywhere");
        assert!(tr.active() >= 3, "{} drivers left", tr.active());
        assert!(max_off < 3.5, "left the road by {max_off} m");
        let wrecked = garage.cars[parked..].iter().filter(|c| c.damage.front_peak > 0.25 || c.wrecked).count();
        assert!(wrecked == 0, "{wrecked} traffic cars crashed");
    }
}
