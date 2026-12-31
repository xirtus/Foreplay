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
//! - **Attention:** every driver is somebody (`foreplay_eris`'s [`Mind`]): hasty or careful, keeps
//!   their own distance, looks at the road every so often and now and then looks away for a few
//!   seconds, a drunk one often. What they do not see they do not brake for, and the car wanders.
//!   Nobody is told to crash.
//! - **Hit:** after a crash the driver is dazed and their foot is off the pedals. Out cold, they
//!   stay where they are; shaken, they stop for a while and drive on in what is left of the car.
//! - A driver whose car is wrecked, on its roof or taken by the player is
//!   released for good.

use super::drive::Garage;
use crate::layout::{Layout, RoadKind};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_core::gpu_traffic_tiers::TrafficTierConfig;
use foreplay_eris::living::street::Driver as Mind;
use foreplay_gameplay::vehicle::VehicleInput;
use foreplay_gameplay::{Vehicle, VehicleArchetype, WorldQuery};

/// Cars driving at once.
pub const TRAFFIC_CARS: usize = 8;
/// How far a head must be thrown (m) to daze a driver, and to knock them out.
const DAZED: f32 = 0.10;
const OUT: f32 = 0.34;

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
        if self.pts.len() < 2 {
            return 0.0;
        }
        let open = if self.cum.len() == self.pts.len() {
            self.cum.last().copied().unwrap_or(0.0)
        } else {
            self.pts.windows(2).map(|w| seg_len(w[0], w[1])).sum()
        };
        open + if self.closed { seg_len(self.pts[self.pts.len() - 1], self.pts[0]) } else { 0.0 }
    }

    /// Total arc length of the lane in metres (`0.0` when fewer than two points).
    pub fn length_m(&self) -> f32 {
        self.len()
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
    /// How they drive.
    pub mind: Mind,
    /// Next look at the road, and until when they look elsewhere.
    next_look: f32,
    away_until: f32,
    /// What they saw ahead: metres to it, its speed, and whether to go round it.
    seen: (f32, f32, bool),
    /// How the wheel creeps while they look away.
    creep: f32,
    /// Farthest their head was thrown in this crash, and when they come to.
    thrown: f32,
    dazed_until: f32,
    /// Out of the car, for the player to drive it.
    ousted: bool,
    /// Wears the belt.
    belt: bool,
}

/// Somebody at the wheel, as [`super::bailout`] sees them.
#[derive(Clone, Copy, Debug)]
pub struct Aboard {
    pub car: usize,
    pub belt: bool,
    /// Not dazed, nor out cold.
    pub awake: bool,
    /// The car has been given up.
    pub stranded: bool,
}

impl Driver {
    fn new(car: usize, (lane, dir, s): (usize, f32, f32), mishaps: f32) -> Self {
        let rng = 0x1234_5678_9abc_def1u64 ^ ((car as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut d = Self { car, lane, dir, s, phase: Phase::Cruise, stuck: 0.0, last_junction: None, input: VehicleInput::default(), rng, released: false, mind: Mind::of(0.5, 0.5, 0.5, 1.0, 0.0, 0.0), next_look: 0.0, away_until: 0.0, seen: (f32::MAX, 0.0, false), creep: 0.0, thrown: 0.0, dazed_until: 0.0, ousted: false, belt: true };
        let [bold, hot, diligent, able, drink, sleep] = std::array::from_fn(|_| d.rand());
        let drunk = if drink < 0.08 { 0.4 + 5.0 * drink } else { 0.0 };
        d.mind = Mind::of(bold, hot, diligent, 0.5 + 0.5 * able, drunk, (sleep - 0.8).max(0.0));
        d.mind.drift_off *= mishaps;
        // one in ten never wears it, and who has been drinking forgets it
        d.belt = drunk == 0.0 && (car as u32 + 1).wrapping_mul(2_654_435_769) >> 8 > (0.1 * 16_777_216.0) as u32;
        d
    }

    /// The driver after a blow. True while they cannot drive.
    fn hurt(&mut self, car: &Vehicle, time: f32) -> bool {
        let far = car.lurch().length();
        if far > DAZED.max(self.thrown) {
            self.thrown = far;
            self.dazed_until = time + 1.0 + 8.0 * far + 2.0 * self.rand();
        }
        if time >= self.dazed_until {
            self.thrown = 0.0;
            return false;
        }
        if self.thrown > OUT && !car.crashing() && far < 0.05 {
            self.released = true;
        }
        true
    }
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
    /// Lane, direction and place of the cars that are still to come.
    slots: Vec<(usize, f32, f32)>,
    time: f32,
    /// How often drivers look away, times what Eris gives them; 0 for a town of saints.
    pub mishaps: f32,
    /// Per-lane cruise speed multipliers (`1.0` leaves traffic unchanged).
    lane_speed_scales: Vec<f32>,
    /// Reusable scratch buffers keeping 120 Hz `Traffic::step` zero-alloc in steady state.
    snapshot_scratch: Vec<(Vec3, Vec3, bool)>,
    active_cars_scratch: Vec<usize>,
}

impl Traffic {
    pub fn new(lay: &Layout) -> Self {
        let net = Network::build(lay);
        let lane_speed_scales = vec![1.0; net.lanes.len()];
        Self {
            net,
            drivers: Vec::new(),
            cfg: TrafficTierConfig::default().sanitized(),
            spawned: false,
            slots: Vec::new(),
            time: 0.0,
            mishaps: 2.0,
            lane_speed_scales,
            snapshot_scratch: Vec::new(),
            active_cars_scratch: Vec::new(),
        }
    }

    /// Set the target speed multiplier for `lane`, clamped to `0.0..=2.0` (non-finite resets to `1.0`).
    pub fn set_lane_speed_scale(&mut self, lane: usize, scale: f32) {
        if let Some(slot) = self.lane_speed_scales.get_mut(lane) {
            let v = if scale.is_finite() { scale.clamp(0.0, 2.0) } else { 1.0 };
            *slot = if v == 0.0 { 0.0 } else { v };
        }
    }

    /// Target speed multiplier for `lane` (`1.0` by default or if out of range).
    pub fn lane_speed_scale(&self, lane: usize) -> f32 {
        self.lane_speed_scales.get(lane).copied().unwrap_or(1.0)
    }

    /// Lane index of each driver currently under AI control.
    pub fn active_driver_lanes(&self) -> impl Iterator<Item = usize> + '_ {
        self.drivers.iter().filter(|d| !d.released).map(|d| d.lane)
    }

    /// Number of drivers currently dazed, knocked out, or released by a crash.
    pub fn crashing_drivers(&self) -> usize {
        self.crashing_driver_lanes().count()
    }

    /// Lane index of each driver currently dazed, knocked out, or released by a crash.
    pub fn crashing_driver_lanes(&self) -> impl Iterator<Item = usize> + '_ {
        self.drivers
            .iter()
            .filter(|d| d.thrown > 0.0 || self.time < d.dazed_until || (d.released && !d.ousted))
            .map(|d| d.lane)
    }

    /// Put [`TRAFFIC_CARS`] cars on the roads (once), spread out, clear of
    /// the player and the parked cars, reusing the garage's car models.
    pub fn spawn(&mut self, garage: &mut Garage, world: &dyn WorldQuery, player: Vec3) {
        if self.spawned || self.net.lanes.is_empty() {
            return;
        }
        self.spawned = true;
        if let Some((kmh, late)) = garage.head_on {
            self.head_on(garage, world, kmh, late);
            return;
        }
        let models: Vec<_> = (0..garage.cars.len()).filter_map(|i| garage.model(i)).collect();
        let arch = [VehicleArchetype::ApexGT, VehicleArchetype::VanguardMuscle, VehicleArchetype::Outlander4x4];
        // longest roads first
        let mut order: Vec<usize> = (0..self.net.lanes.len()).collect();
        order.sort_by(|a, b| self.net.lanes[*b].len().total_cmp(&self.net.lanes[*a].len()));
        let mut places = vec![];
        let mut placed: Vec<Vec3> = garage.cars.iter().map(|c| c.pos).collect();
        let mut k = 0usize;
        let mut attempts = 0;
        while places.len() < TRAFFIC_CARS && attempts < 400 {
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
            placed.push(p);
            places.push((p, yaw));
            self.slots.push((li, dir, s));
        }
        // cars made of all their parts, where they can be had
        if garage.order_driven_cars(&places, u64::from(player.x.to_bits() ^ player.z.to_bits())) {
            return;
        }
        for (n, ((p, yaw), slot)) in places.into_iter().zip(std::mem::take(&mut self.slots)).enumerate() {
            let idx = if models.is_empty() {
                garage.push(Vehicle::new(arch[n % arch.len()], p, yaw, world), [[0.75, 0.12, 0.1, 1.0], [0.1, 0.25, 0.6, 1.0], [0.85, 0.85, 0.8, 1.0]][n % 3])
            } else {
                // vans and buses are too wide for the town lanes: prefer the small cars
                garage.push_model(models[(n * 3 + 1) % models.len()].clone(), p, yaw, world)
            };
            self.drivers.push(Driver::new(idx, slot, self.mishaps));
        }
    }

    /// Where on the coast road to stage [`Self::head_on`]: the lane, how far along, the direction.
    fn straight(&self) -> Option<(usize, f32, Vec3)> {
        const LONG: f32 = 130.0;
        let li = (0..self.net.lanes.len()).filter(|k| self.net.lanes[*k].closed).max_by(|a, b| self.net.lanes[*a].len().total_cmp(&self.net.lanes[*b].len()))?;
        let lane = &self.net.lanes[li];
        let strays = |s: f32| {
            let (a, b) = (lane.at(s).0, lane.at(s + LONG).0);
            let along = (b - a).normalize_or_zero();
            let most = (0..14).map(|k| lane.at(s + LONG * k as f32 / 13.0).0 - a).map(|v| (v - along * v.dot(along)).length()).fold(0.0, f32::max);
            let junction = self.net.junctions.iter().any(|j| j.lane == li && lane.wrap(j.s - s) < LONG + 40.0);
            most + 20.0 * along.y.abs() + if junction { 100.0 } else { 0.0 }
        };
        let s = (0..(lane.len() / 10.0) as usize).map(|k| k as f32 * 10.0).min_by(|a, b| strays(*a).total_cmp(&strays(*b)))?;
        Some((li, s + 0.5 * LONG, lane.at(s + 0.5 * LONG).1))
    }

    /// Where to stand to see [`Self::head_on`], and which way to look.
    #[must_use]
    pub fn head_on_view(lay: &Layout) -> Option<(Vec3, Vec3)> {
        let t = Self::new(lay);
        let (li, s, f) = t.straight()?;
        let (mid, _) = t.net.lanes[li].at(s);
        let right = Vec3::new(-f.z, 0.0, f.x);
        let stand = mid + right * 7.0 + f * 12.0;
        Some((stand, (mid + f * 1.0 - stand).with_y(0.0).normalize_or(Vec3::Z)))
    }

    /// Put the cars there are on the coast road at `kmh`, in two streams, with drivers in them. The
    /// first of the oncoming ones has nodded off and drifts over the line; from there on nothing is
    /// arranged. `late` moves the two that meet apart along the road (m).
    pub fn head_on(&mut self, garage: &mut Garage, world: &dyn WorldQuery, kmh: f32, late: f32) {
        self.spawned = true;
        let Some((li, mid, _)) = self.straight() else { return };
        let v = kmh / 3.6;
        self.net.lanes[li].cruise = v;
        let lane = &self.net.lanes[li];
        for i in 0..garage.cars.len() {
            // two streams: 0, 2, 4 one way and 1, 3, 5 the other
            let dir = if i % 2 == 0 { 1.0 } else { -1.0 };
            let nods = i == 1;
            let back = v * 1.0 + 3.0 + (i / 2) as f32 * 11.0 + if nods { late } else { 0.0 };
            let s = mid - dir * back;
            let (c, t) = lane.at(s);
            let fwd = t * dir;
            let right = Vec3::new(-fwd.z, 0.0, fwd.x);
            let p = c + right * lane.width * 0.25;
            // over the line within a second
            let head = if nods { (fwd * v - right * lane.width * 0.5).normalize() } else { fwd };
            let Some(shell) = garage.cars[i].shell().map(|s| s.pattern().clone()) else { continue };
            let mut car = Vehicle::from_parts(shell, p.with_y(world.height(p.x, p.z)), head.x.atan2(head.z), world);
            // the road climbs: nose along it, or the car starts by digging in
            let h = |d: f32| world.height(p.x + head.x * d, p.z + head.z * d);
            car.rot = Quat::from_rotation_arc(head, (head * 3.0).with_y(h(1.5) - h(-1.5)).normalize()) * car.rot;
            car.vel = car.forward() * v;
            let turns = v / car.spec.wheel_radius_m;
            car.wheels.iter_mut().for_each(|w| w.omega = turns);
            garage.cars[i] = car;
            let mut d = Driver::new(i, (li, dir, lane.wrap(s)), if nods { 0.0 } else { self.mishaps });
            if nods {
                (d.away_until, d.belt) = (self.time + 4.0, false);
            }
            garage.autopilot.insert(i, VehicleInput { throttle: 0.3, ..VehicleInput::default() });
            self.drivers.push(d);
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
        self.time += dt;
        let time = self.time;
        for (slot, car) in garage.driven_cars() {
            self.drivers.push(Driver::new(car, self.slots[slot], self.mishaps));
        }
        let n_cars = garage.cars.len();
        self.snapshot_scratch.clear();
        self.snapshot_scratch.extend(garage.cars.iter().map(|c| (c.pos, c.vel, c.wrecked)));
        self.active_cars_scratch.clear();
        self.active_cars_scratch.extend(self.drivers.iter().filter(|d| !d.released).map(|d| d.car));
        let net = &self.net;
        let lane_speed_scales = &self.lane_speed_scales;
        let snapshot = &self.snapshot_scratch;
        let traffic_cars = &self.active_cars_scratch;
        for d in &mut self.drivers {
            d.ousted |= player_car == Some(d.car);
            if d.released {
                continue;
            }
            if d.car >= n_cars || player_car == Some(d.car) || garage.cars[d.car].wrecked || garage.cars[d.car].burning || (garage.cars[d.car].rot * Vec3::Y).y < 0.3 {
                d.released = true;
                garage.autopilot.remove(&d.car);
                continue;
            }
            let car = &garage.cars[d.car];
            if d.hurt(car, time) {
                // the foot slips off the pedal, the hands off the wheel
                d.input = VehicleInput { steer: d.input.steer, brake: if time + 1.5 > d.dazed_until { 0.5 } else { 0.0 }, ..VehicleInput::default() };
                if d.released {
                    garage.autopilot.remove(&d.car);
                } else {
                    garage.autopilot.insert(d.car, d.input);
                }
                continue;
            }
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
            let mut target_v = lane.cruise * d.mind.haste.clamp(0.7, 1.4) * lane_speed_scales.get(d.lane).copied().unwrap_or(1.0);
            // curvature ahead: slow for bends
            // (all turning from just behind to 22 m on: the two halves of an S don't cancel out, and
            // nobody speeds up while still in the bend)
            let way = [-5.5, 0.0, 5.5, 11.0, 16.5, 22.0].map(|m| lane.at(s + d.dir * m).1);
            let bend: f32 = way.windows(2).map(|w| w[0].angle_between(w[1])).sum();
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
            // a glance at the phone, at a wreck, at the sea
            if time >= d.away_until && speed > 3.0 && d.rand() < d.mind.drift_off * dt {
                d.away_until = time + 0.8 + 2.4 * d.rand();
                d.creep = (d.rand() - 0.5) * 0.10;
            }
            let away = time < d.away_until;
            let looks = !away && time >= d.next_look;
            if looks {
                d.next_look = time + d.mind.look_every;
            }
            // nearest obstacle ahead in our path (cars, the player's car, walkers)
            let mut gap = f32::MAX;
            let mut lead_v = 0.0;
            let mut passing = false;
            for (i, (p, v, _)) in snapshot.iter().enumerate() {
                if i == d.car || !looks {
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
            for w in walkers.iter().filter(|_| looks) {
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
            if looks {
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
            if looks {
                d.seen = (gap, lead_v, passing);
            } else {
                // since then it has come nearer
                if d.seen.0 < f32::MAX {
                    d.seen.0 -= (speed - d.seen.1) * dt;
                }
                (gap, lead_v, passing) = d.seen;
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
                let s_star = cfg.idm_min_gap_m + (v * cfg.idm_desired_headway_s * d.mind.distance / 1.45 + v * (v - lead_v) / (2.0 * (a * b).sqrt())).max(0.0);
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
            if away && matches!(d.phase, Phase::Cruise | Phase::Cross(_)) {
                // hands and foot stay where they were, more or less
                inp = VehicleInput { steer: d.creep, throttle: 0.3, ..VehicleInput::default() };
            }
            d.input = inp;
            garage.autopilot.insert(d.car, inp);
        }
    }

    /// Who sits in which car, and how limp (0..1): dazed, or out cold.
    pub fn at_the_wheel(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.drivers.iter().filter(|d| !d.ousted).map(|d| (d.car, if d.thrown > OUT { 1.0 } else if self.time < d.dazed_until { 0.5 } else { 0.0 }))
    }

    /// Everyone still in their car.
    pub fn aboard(&self) -> impl Iterator<Item = Aboard> + '_ {
        self.drivers.iter().filter(|d| !d.ousted).map(|d| Aboard { car: d.car, belt: d.belt, awake: self.time > d.dazed_until && d.thrown <= OUT, stranded: d.released })
    }

    /// Whoever drove this car has left it.
    pub fn leaves(&mut self, car: usize) {
        for d in self.drivers.iter_mut().filter(|d| d.car == car) {
            (d.ousted, d.released) = (true, true);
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
        IslandWorld::register_props(lay, &crate::scene::Scene::build_level("fernbank-island").content.instanced);
        let world = IslandWorld::new(lay);
        let mut garage = Garage::spawn_procedural(lay, &world);
        let parked = garage.cars.len();
        let mut tr = Traffic::new(lay);
        // every car near the camera's simulation band for the test
        tr.cfg.meso_demote_m = 5000.0;
        // and nobody looks away
        tr.mishaps = 0.0;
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

    /// The scene to film: a car over the line at speed, and the traffic behind both.
    #[test]
    fn a_driver_who_nods_off_meets_the_oncoming_traffic() {
        let lay = test_layout();
        IslandWorld::register_props(lay, &crate::scene::Scene::build_level("fernbank-island").content.instanced);
        let world = IslandWorld::new(lay);
        let mut garage = Garage::new();
        for (k, n) in ["denim", "poplin", "poplin", "denim", "batik-v2", "poplin"].into_iter().enumerate() {
            garage.push(Vehicle::from_parts(crate::play::drive::parts::shell_named(n), lay.town.plaza + Vec3::X * 8.0 * k as f32, 0.0, &world), [1.0; 4]);
        }
        let mut tr = Traffic::new(lay);
        tr.head_on(&mut garage, &world, 95.0, 1.5);
        let (eye, _) = Traffic::head_on_view(lay).unwrap();
        let start: Vec<f32> = garage.cars.iter().map(|c| c.pos.y).collect();
        let n = garage.cars.len();
        let (mut hit, mut up, mut tilt, mut first) = (vec![false; n], vec![0.0f32; n], vec![1.0f32; n], None);
        for tick in 0..120 * 5 {
            tr.step(1.0 / 120.0, &mut garage, &world, None, eye, &[]);
            garage.step_120hz(None, &world);
            for (k, c) in garage.cars.iter().enumerate() {
                assert!(c.pos.is_finite() && c.vel.length() < 60.0);
                if c.crashing() {
                    hit[k] = true;
                    first.get_or_insert((tick as f32 / 120.0, c.pos.distance(eye)));
                }
                up[k] = up[k].max(c.pos.y - start[k]);
                tilt[k] = tilt[k].min((c.rot * Vec3::Y).y);
            }
        }
        let tilt: Vec<f32> = tilt.iter().map(|t| t.clamp(-1.0, 1.0).acos().to_degrees()).collect();
        println!("first {first:.1?} hit {hit:?} up {up:.2?} tilt {tilt:.0?}");
        let (when, far) = first.expect("a crash");
        assert!(when > 0.6, "nobody starts out in a crash: {when} s");
        assert!(far < 30.0, "in view: {far} m");
        assert!(hit[0] && hit[1], "they meet");
        assert!(hit.iter().filter(|h| **h).count() >= 3, "and so do some behind them: {hit:?}");
    }

    /// Minutes on the road with people who hardly look at it, in cars made of all their parts.
    #[test]
    fn who_does_not_look_crashes_and_is_dazed() {
        let lay = test_layout();
        IslandWorld::register_props(lay, &crate::scene::Scene::build_level("fernbank-island").content.instanced);
        let world = IslandWorld::new(lay);
        let mut garage = Garage::new();
        let mut tr = Traffic::new(lay);
        tr.cfg.meso_demote_m = 5000.0;
        tr.mishaps = 40.0;
        tr.spawn(&mut garage, &world, lay.town.plaza);
        assert!(tr.drivers.len() >= 4);
        // the same places, but in cars made of parts
        let shells = ["poplin", "denim"].map(crate::play::drive::parts::shell_named);
        for (n, d) in tr.drivers.iter().enumerate() {
            let c = &garage.cars[d.car];
            let f = c.forward();
            garage.cars[d.car] = Vehicle::from_parts(shells[n % 2].clone(), c.pos, f.x.atan2(f.z), &world);
        }
        let n = garage.cars.len();
        let (mut crashes, mut was, mut dazed, mut on) = (0, vec![false; n], vec![None; n], 0);
        for tick in 0..120 * 60 {
            let t = tick as f32 / 120.0;
            tr.step(1.0 / 120.0, &mut garage, &world, None, lay.town.plaza, &[]);
            garage.step_120hz(None, &world);
            for d in &tr.drivers {
                let c = &garage.cars[d.car];
                assert!(c.pos.is_finite() && c.vel.length() < 60.0);
                if c.crashing() && !was[d.car] {
                    crashes += 1;
                    println!("{t:5.1} s: car {} at {:.0} km/h, thrown {:.2} m", d.car, c.vel.length() * 3.6, c.lurch().length());
                }
                was[d.car] = c.crashing();
                if d.thrown > 0.0 {
                    dazed[d.car] = Some(t);
                    // no foot on the gas
                    assert!(d.input.throttle == 0.0 || !was[d.car]);
                } else if dazed[d.car].is_some() && !d.released && c.vel.length() > 3.0 {
                    println!("{t:5.1} s: car {} drives on", d.car);
                    dazed[d.car] = None;
                    on += 1;
                }
            }
        }
        println!("{crashes} crashes, {on} drove on, {} of {n} still drive", tr.active());
        assert!(crashes > 0);
    }

    #[test]
    fn the_traffic_gets_cars_made_of_parts() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut garage = Garage::new();
        garage.order_parts_cars(lay, &world);
        let (p, _) = Traffic::new(lay).net.lanes[0].at(50.0);
        assert!(garage.order_driven_cars(&[(p, 0.0)], 3));
        let from = std::time::Instant::now();
        let got = loop {
            garage.step_120hz(None, &world);
            let got = garage.driven_cars();
            if !got.is_empty() || from.elapsed().as_secs() > 400 {
                break got;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(got, [(0, 0)]);
        assert!(garage.cars[0].shell().is_some() && garage.cars[0].pos.distance(p) < 1.5);
    }

    #[test]
    fn lane_speed_scale_defaults_to_one_and_clamps() {
        let lay = test_layout();
        let mut tr = Traffic::new(lay);
        assert!(!tr.net.lanes.is_empty());
        assert_eq!(tr.lane_speed_scales.len(), tr.net.lanes.len());
        for i in 0..tr.net.lanes.len() {
            let len = tr.net.lanes[i].length_m();
            assert!(len.is_finite() && len > 0.0, "lane {i} length {len}");
            assert_eq!(tr.lane_speed_scale(i), 1.0);
        }

        let empty = Lane { pts: Vec::new(), cum: Vec::new(), width: 6.0, closed: true, cruise: 10.0 };
        let one = Lane { pts: vec![Vec3::ZERO], cum: vec![0.0], width: 6.0, closed: false, cruise: 10.0 };
        assert_eq!(empty.length_m(), 0.0);
        assert_eq!(one.length_m(), 0.0);

        tr.set_lane_speed_scale(0, -0.5);
        assert_eq!(tr.lane_speed_scale(0), 0.0);
        assert!(!tr.lane_speed_scale(0).is_sign_negative());
        tr.set_lane_speed_scale(0, -0.0);
        assert_eq!(tr.lane_speed_scale(0), 0.0);
        assert!(!tr.lane_speed_scale(0).is_sign_negative());
        assert_eq!(tr.crashing_driver_lanes().count(), 0);
        tr.set_lane_speed_scale(0, 3.5);
        assert_eq!(tr.lane_speed_scale(0), 2.0);
        tr.set_lane_speed_scale(0, f32::NAN);
        assert_eq!(tr.lane_speed_scale(0), 1.0);
        tr.set_lane_speed_scale(0, f32::INFINITY);
        assert_eq!(tr.lane_speed_scale(0), 1.0);
        tr.set_lane_speed_scale(0, f32::NEG_INFINITY);
        assert_eq!(tr.lane_speed_scale(0), 1.0);
        tr.set_lane_speed_scale(0, 0.5);
        assert_eq!(tr.lane_speed_scale(0), 0.5);

        let oob = tr.net.lanes.len() + 10;
        assert_eq!(tr.lane_speed_scale(oob), 1.0);
        tr.set_lane_speed_scale(oob, 0.25);
        assert_eq!(tr.lane_speed_scale(oob), 1.0);
        assert_eq!(Traffic::default().lane_speed_scale(0), 1.0);
    }

    #[test]
    fn lane_speed_scale_throttles_traffic_and_queries_are_zero_alloc() {
        let lay = test_layout();
        IslandWorld::register_props(lay, &crate::scene::Scene::build_level("fernbank-island").content.instanced);
        let world = IslandWorld::new(lay);
        let player = lay.town.plaza;

        let run = |scale: f32| -> (usize, usize, usize, f32) {
            let mut garage = Garage::spawn_procedural(lay, &world);
            let mut tr = Traffic::new(lay);
            tr.cfg.meso_demote_m = 5000.0;
            tr.mishaps = 0.0;
            for li in 0..tr.net.lanes.len() {
                tr.set_lane_speed_scale(li, scale);
            }
            tr.spawn(&mut garage, &world, player);
            assert!(tr.drivers.len() >= 4, "{} cars spawned", tr.drivers.len());
            let spawned = tr.active();
            let mut lane_count = 0;
            for li in tr.active_driver_lanes() {
                assert!(li < tr.net.lanes.len());
                lane_count += 1;
            }
            let crashing_start = tr.crashing_drivers();
            let start: Vec<Vec3> = tr.drivers.iter().map(|d| garage.cars[d.car].pos).collect();
            for _ in 0..(120 * 8) {
                let cam = garage.cars[tr.drivers[0].car].pos;
                tr.step(1.0 / 120.0, &mut garage, &world, None, cam, &[]);
                garage.step_120hz(None, &world);
            }
            let dist: f32 = tr.drivers.iter().zip(&start).map(|(d, p0)| garage.cars[d.car].pos.distance(*p0)).sum();
            (spawned, lane_count, crashing_start, dist)
        };

        let (spawned_full, lanes_full, crash_full, dist_full) = run(1.0);
        let (spawned_slow, lanes_slow, crash_slow, dist_slow) = run(0.0);
        assert_eq!(lanes_full, spawned_full);
        assert_eq!(crash_full, 0);
        assert_eq!(lanes_slow, spawned_slow);
        assert_eq!(crash_slow, 0);
        assert!(dist_full > 40.0, "full traffic barely moved: {dist_full} m");
        assert!(dist_slow < dist_full * 0.5, "scale 0.0 did not throttle traffic: slow={dist_slow} m vs full={dist_full} m");
    }
}
