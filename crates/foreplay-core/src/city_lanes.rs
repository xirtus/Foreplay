// SPDX-License-Identifier: MPL-2.0
//! Typed, deterministic road and walkway routing in metres (+Y up).
//!
//! Mirrors the roles of FZoneGraphStorage (ZoneGraphTypes.h),
//! UMassTrafficSubsystem::BuildLaneData (MassTrafficSubsystem.cpp) and
//! UMassTrafficChooseNextLaneProcessor (MassTrafficChooseNextLaneProcessor.cpp).
//! See docs/ports/city-sample/retention.md. Supply directed polylines with
//! explicit continuations. Crossing segments alone never create a junction.
//!
//! The caller owns agents and can close entry to specific lanes before a tick,
//! e.g. from mass_city::TrafficIntersectionController. This is a kinematic
//! background population. Tire and contact dynamics remain in foreplay-physics.
use crate::det_math::det_hypot;
use bevy_math::Vec3;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Role {
    Vehicle,
    Pedestrian,
}
impl Role {
    fn gap(self) -> f32 {
        match self {
            Self::Vehicle => 5.6,
            Self::Pedestrian => 0.82,
        }
    }
    fn rates(self) -> (f32, f32) {
        match self {
            Self::Vehicle => (2.8, 4.4),
            Self::Pedestrian => (1.8, 2.5),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Lane {
    pub id: u32,
    pub role: Role,
    pub points: Vec<Vec3>,
    /// Metres per second.
    pub speed: f32,
    /// Relative routing preference. Separate from physical following distance.
    pub weight: f32,
    pub next: Vec<u32>,
}

impl Lane {
    pub fn new(id: u32, role: Role, points: Vec<Vec3>, speed: f32, next: Vec<u32>) -> Self {
        Self {
            id,
            role,
            points,
            speed,
            weight: 1.,
            next,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Agent {
    pub id: u64,
    pub lane: u32,
    pub distance: f32,
    pub speed: f32,
    /// Optional speed ceiling. A stopped agent still occupies road space.
    pub speed_limit: f32,
}
impl Agent {
    pub fn new(id: u64, lane: u32, distance: f32) -> Self {
        Self {
            id,
            lane,
            distance,
            speed: 0.,
            speed_limit: 100.,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
}

#[derive(Clone, Debug)]
struct Segment {
    lane: Lane,
    distances: Vec<f32>,
    length: f32,
    open: bool,
}
impl Segment {
    fn position(&self, s: f32) -> Vec3 {
        let i = self
            .distances
            .partition_point(|&x| x < s)
            .clamp(1, self.distances.len() - 1);
        let a = self.distances[i - 1];
        self.lane.points[i - 1].lerp(self.lane.points[i], (s - a) / (self.distances[i] - a))
    }
}

#[derive(Clone, Debug)]
pub struct Network {
    lanes: BTreeMap<u32, Segment>,
}

// Nonnegative finite f32 bit patterns retain numeric order, including
// canonicalizing negative zero. Equal positions use stable entity IDs.
type Index = BTreeMap<u32, BTreeSet<(u32, u64)>>;
fn key(a: &Agent) -> (u32, u64) {
    (a.distance.abs().to_bits(), a.id)
}
fn hash(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

impl Network {
    /// Connect endpoints within 20 cm, accommodating the imported lane seam
    /// tolerance. A lane without successors is a deliberate stopping point.
    pub fn new(input: Vec<Lane>) -> Result<Self, String> {
        let mut lanes = BTreeMap::new();
        for mut lane in input {
            let id = lane.id;
            if lane.points.len() < 2
                || !(0.01..=100.).contains(&lane.speed)
                || !(0.001..=1000.).contains(&lane.weight)
                || lanes.contains_key(&id)
            {
                return Err(format!("Invalid or duplicate lane {id}"));
            }
            let mut distances = Vec::with_capacity(lane.points.len());
            distances.push(0.);
            let mut length = 0.;
            for pair in lane.points.windows(2) {
                let delta = pair[1] - pair[0];
                let next = length + delta.length();
                if !next.is_finite()
                    || next <= length
                    || next > 1e7
                    || det_hypot(delta.x, delta.z) < 0.0001
                {
                    return Err(format!("Degenerate lane {id}"));
                }
                length = next;
                distances.push(length);
            }
            lane.next.sort_unstable();
            if lane.next.windows(2).any(|ids| ids[0] == ids[1]) {
                return Err(format!("Duplicate continuation on lane {id}"));
            }
            lanes.insert(
                id,
                Segment {
                    lane,
                    distances,
                    length,
                    open: true,
                },
            );
        }
        for (&id, path) in &lanes {
            let end = *path.lane.points.last().unwrap();
            for to in &path.lane.next {
                let target = lanes.get(to).ok_or_else(|| format!("Missing lane {to}"))?;
                if path.lane.role != target.lane.role || end.distance(target.lane.points[0]) > 0.2 {
                    return Err(format!("Disconnected or cross-role link {id} to {to}"));
                }
            }
        }
        Ok(Self { lanes })
    }

    /// Read a little-endian FPRTD001 neutral lane table. The format contains
    /// only geometry and typed directed routing data, with no executable logic.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, String> {
        fn take<const N: usize>(s: &mut &[u8]) -> Result<[u8; N], String> {
            let (row, rest) = s.split_first_chunk::<N>().ok_or("Truncated lane table")?;
            *s = rest;
            Ok(*row)
        }
        if take::<8>(&mut bytes)? != *b"FPRTD001" {
            return Err("Invalid lane header".into());
        }
        let n = u32::from_le_bytes(take(&mut bytes)?) as usize;
        if n > 500_000 || n > bytes.len() / 45 {
            return Err("Invalid lane count".into());
        }
        let mut rows = Vec::with_capacity(n);
        for _ in 0..n {
            let id = u32::from_le_bytes(take(&mut bytes)?);
            let role = match take::<1>(&mut bytes)?[0] {
                0 => Role::Vehicle,
                1 => Role::Pedestrian,
                _ => return Err("Invalid lane role".into()),
            };
            let speed = f32::from_le_bytes(take(&mut bytes)?);
            let weight = f32::from_le_bytes(take(&mut bytes)?);
            let count = u32::from_le_bytes(take(&mut bytes)?) as usize;
            let links = u32::from_le_bytes(take(&mut bytes)?) as usize;
            if !(2..=65536).contains(&count) || links > 4096 || count * 12 + links * 4 > bytes.len()
            {
                return Err("Invalid lane dimensions".into());
            }
            let mut points = Vec::with_capacity(count);
            for _ in 0..count {
                points.push(Vec3::new(
                    f32::from_le_bytes(take(&mut bytes)?),
                    f32::from_le_bytes(take(&mut bytes)?),
                    f32::from_le_bytes(take(&mut bytes)?),
                ));
            }
            let mut next = Vec::with_capacity(links);
            for _ in 0..links {
                next.push(u32::from_le_bytes(take(&mut bytes)?));
            }
            rows.push(Lane {
                id,
                role,
                speed,
                weight,
                points,
                next,
            });
        }
        if !bytes.is_empty() {
            return Err("Trailing lane bytes".into());
        }
        Self::new(rows)
    }

    pub fn lanes(&self) -> impl ExactSizeIterator<Item = &Lane> {
        self.lanes.values().map(|s| &s.lane)
    }
    pub fn length(&self, id: u32) -> Option<f32> {
        Some(self.lanes.get(&id)?.length)
    }
    /// A closed entry still allows agents already inside to exit.
    pub fn set_open(&mut self, id: u32, open: bool) -> Result<(), String> {
        self.lanes
            .get_mut(&id)
            .ok_or("Missing controlled lane")?
            .open = open;
        Ok(())
    }
    pub fn sample(&self, id: u32, distance: f32) -> Option<Pose> {
        let s = self.lanes.get(&id)?;
        if !distance.is_finite() {
            return None;
        }
        let d = distance.clamp(0., s.length);
        let window = match s.lane.role {
            Role::Vehicle => 1.25,
            Role::Pedestrian => 0.33,
        };
        let before = s.position((d - window).max(0.));
        let after = s.position((d + window).min(s.length));
        let idx = s
            .distances
            .partition_point(|&v| v <= d)
            .clamp(1, s.distances.len() - 1);
        let span = after - before;
        let forward = if det_hypot(span.x, span.z) > 1e-5 {
            span.normalize()
        } else {
            (s.lane.points[idx] - s.lane.points[idx - 1]).normalize()
        };
        let right = forward.cross(Vec3::Y).normalize();
        Some(Pose {
            position: s.position(d),
            forward,
            right,
        })
    }
    pub fn pose(&self, a: &Agent) -> Option<Pose> {
        self.sample(a.lane, a.distance)
    }

    /// Weighted competition by occupancy per metre. Candidate order and input
    /// slice order cannot disturb deterministic tie-breaking at merges.
    fn continuation(&self, from: u32, id: u64, occupied: &Index) -> Option<u32> {
        let mut best = None;
        let mut high = 0.;
        for &dest in &self.lanes[&from].lane.next {
            let lane = &self.lanes[&dest];
            if !lane.open {
                continue;
            }
            let load = occupied.get(&dest).map_or(0, BTreeSet::len) as f32;
            let noise =
                (hash(id ^ (u64::from(from) << 32) ^ u64::from(dest)) >> 40) as f32 / 16777216.;
            let score = lane.lane.weight * (0.8 + 0.4 * noise)
                / (1. + load * lane.lane.role.gap() / lane.length);
            if score > high {
                best = Some(dest);
                high = score;
            }
        }
        best
    }

    /// Conservative free space to a leader or a closed entry. Look through
    /// short connectors as a lane can be much shorter than a vehicle.
    fn clearance(&self, a: &Agent, occupied: &Index) -> f32 {
        let mut lane = a.lane;
        let mut offset = -a.distance;
        let gap = self.lanes[&lane].lane.role.gap();
        for hop in 0..64 {
            if let Some(entries) = occupied.get(&lane) {
                let next = if hop == 0 {
                    entries.range(key(a)..).next()
                } else {
                    entries.first()
                };
                if let Some(&(d, _)) = next {
                    return (offset + f32::from_bits(d) - gap).max(0.);
                }
            }
            offset += self.lanes[&lane].length;
            if offset > 120. {
                return offset - gap;
            }
            let Some(dest) = self.continuation(lane, a.id, occupied) else {
                return offset.max(0.);
            };
            lane = dest;
            if lane == a.lane {
                // On a circuit a lower distance may be immediately ahead
                // after crossing the seam. The current agent was removed
                // while querying, so also cap clearance at one full loop.
                let first = occupied
                    .get(&lane)
                    .and_then(BTreeSet::first)
                    .map_or(a.distance, |&(d, _)| f32::from_bits(d).min(a.distance));
                return (offset + first - gap).max(0.);
            }
        }
        offset.max(0.)
    }

    /// Advance a deterministic sub-quarter-second step. Invalid input leaves
    /// the supplied agents untouched. No per-network full scans are required.
    pub fn step(&self, agents: &mut [Agent], dt: f32) -> Result<(), String> {
        if !dt.is_finite() || dt <= 0. || dt > 0.25 {
            return Err("Expected 0 < dt <= 0.25".into());
        }
        let mut order = Vec::with_capacity(agents.len());
        let mut occupied = Index::new();
        for (i, a) in agents.iter().enumerate() {
            let s = self.lanes.get(&a.lane).ok_or("Unknown agent lane")?;
            if !(0.0..=s.length).contains(&a.distance)
                || !(0.0..=100.).contains(&a.speed)
                || !(0.0..=100.).contains(&a.speed_limit)
            {
                return Err("Invalid motion state".into());
            }
            order.push((a.id, i));
            occupied.entry(a.lane).or_default().insert(key(a));
        }
        order.sort_unstable();
        if order.windows(2).any(|p| p[0].0 == p[1].0) {
            return Err("Duplicate agent identity".into());
        }
        for (_, idx) in order {
            let a = &mut agents[idx];
            occupied.get_mut(&a.lane).unwrap().remove(&key(a));
            let room = self.clearance(a, &occupied);
            let path = &self.lanes[&a.lane];
            let (accel, brake) = path.lane.role.rates();
            let target = path
                .lane
                .speed
                .min(a.speed_limit)
                .min((2. * brake * room).sqrt());
            let speed = a.speed + (target - a.speed).clamp(-brake * dt, accel * dt);
            let mut advance = ((speed + a.speed) * 0.5 * dt).min(room);
            a.speed = speed.min(room / dt);
            for _ in 0..64 {
                let path = &self.lanes[&a.lane];
                let remaining = path.length - a.distance;
                if advance <= remaining {
                    a.distance = (a.distance + advance).min(path.length);
                    break;
                }
                advance -= remaining;
                a.distance = path.length;
                let Some(next) = self.continuation(a.lane, a.id, &occupied) else {
                    a.speed = 0.;
                    break;
                };
                a.lane = next;
                a.distance = 0.;
                a.speed = a.speed.min(self.lanes[&next].lane.speed);
            }
            occupied.entry(a.lane).or_default().insert(key(a));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::vec3;

    fn path(id: u32, start: f32, end: f32, next: Vec<u32>) -> Lane {
        Lane::new(
            id,
            Role::Vehicle,
            vec![Vec3::NEG_Z * start, Vec3::NEG_Z * end],
            10.,
            next,
        )
    }
    fn pose_at(network: &Network, id: u32, d: f32) -> Pose {
        let p = network.sample(id, d).unwrap();
        assert!(p.position.is_finite() && p.forward.is_normalized() && p.right.is_normalized());
        assert!(p.forward.dot(p.right).abs() < 1e-5);
        p
    }
    #[test]
    fn invalid_network_and_agents_fail_before_motion() {
        let a = path(1, 0., 10., vec![2]);
        let mut b = path(2, 10., 20., vec![]);
        assert!(Network::new(vec![a.clone()]).is_err());
        b.role = Role::Pedestrian;
        assert!(Network::new(vec![a.clone(), b]).is_err());
        assert!(Network::new(vec![a.clone(), path(2, 12., 16., vec![])]).is_err());
        assert!(Network::new(vec![a.clone(), path(2, 10., 10., vec![])]).is_err());
        assert!(Network::from_bytes(b"FPRTD001\x01\0\0\0").is_err());
        let net = Network::new(vec![a, path(2, 10., 20., vec![])]).unwrap();
        let mut units = [Agent::new(1, 1, 2.), Agent::new(1, 2, 6.)];
        let copy = units;
        assert!(net.step(&mut units, 0.1).is_err());
        assert_eq!(copy, units);
        assert!(net.step(&mut units, f32::NAN).is_err());
        assert_eq!(copy, units);
    }

    #[test]
    fn entry_signal_and_short_connector_reserve_room() {
        let mut net = Network::new(vec![
            path(1, 0., 20., vec![2]),
            path(2, 20., 20.12, vec![3]),
            path(3, 20.12, 60., vec![]),
        ])
        .unwrap();
        let p = pose_at(&net, 1, 7.);
        assert_eq!(p.position, vec3(0., 0., -7.));
        assert_eq!(p.right, Vec3::X);
        let mut a = [Agent::new(1, 1, 0.), Agent::new(2, 3, 10.)];
        a[1].speed_limit = 0.;
        net.set_open(2, false).unwrap();
        for _ in 0..480 {
            net.step(&mut a, 1. / 60.).unwrap();
        }
        assert_eq!(a[0].lane, 1);
        assert!((a[0].distance - 20.).abs() < 0.02);
        assert!(a[0].speed < 0.1);
        net.set_open(2, true).unwrap();
        for _ in 0..480 {
            net.step(&mut a, 1. / 60.).unwrap();
            let spacing = net
                .pose(&a[0])
                .unwrap()
                .position
                .distance(net.pose(&a[1]).unwrap().position);
            assert!(spacing >= Role::Vehicle.gap() - 0.001);
        }
        assert_eq!(a[0].lane, 3);
        assert!((a[0].distance - (10. - Role::Vehicle.gap())).abs() < 0.02);
    }

    #[test]
    fn choose_open_lower_load_path_and_stable_merge() {
        let left = path(0, 0., 10., vec![1, 2]);
        let spare = path(1, 10., 30., vec![3]);
        let mut busy = path(2, 10., 30., vec![3]);
        busy.weight = 1.1;
        let net = Network::new(vec![left, spare, busy, path(3, 30., 90., vec![])]).unwrap();
        let mut units = [
            Agent::new(1, 0, 9.95),
            Agent::new(2, 2, 0.5),
            Agent::new(3, 2, 9.),
            Agent::new(4, 2, 16.),
        ];
        units[0].speed = 4.;
        let mut reversed = units;
        reversed.reverse();
        for frame in 0..700 {
            net.step(&mut units, 1. / 60.).unwrap();
            net.step(&mut reversed, 1. / 60.).unwrap();
            if frame == 0 {
                assert_eq!(units[0].lane, 1);
            }
            assert!(units.iter().eq(reversed.iter().rev()));
            for (i, agent) in units.iter().enumerate() {
                for other in &units[..i] {
                    if agent.lane == other.lane {
                        assert!(
                            (agent.distance - other.distance).abs() >= Role::Vehicle.gap() - 1e-3
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn closed_loop_observes_a_stationary_leader_after_the_wrap() {
        let net = Network::new(vec![Lane::new(
            8,
            Role::Vehicle,
            vec![Vec3::ZERO, Vec3::NEG_Z * 40., Vec3::X * 30., Vec3::ZERO],
            12.,
            vec![8],
        )])
        .unwrap();
        let len = net.length(8).unwrap();
        let mut units = [Agent::new(4, 8, len - 9.), Agent::new(5, 8, 0.5)];
        units[0].speed = 8.;
        units[1].speed_limit = 0.;
        for _ in 0..120 {
            net.step(&mut units, 1. / 60.).unwrap();
            let spacing = (units[1].distance - units[0].distance).rem_euclid(len);
            assert!(spacing >= Role::Vehicle.gap() - 0.0001);
        }
        assert!(units[0].distance > len - 6. && units[0].speed < 0.01);
    }

    #[test]
    fn pedestrian_loop_tracks_slope() {
        let net = Network::new(vec![Lane::new(
            7,
            Role::Pedestrian,
            vec![Vec3::ZERO, vec3(0., 3., -4.), vec3(4., 3., -4.), Vec3::ZERO],
            1.5,
            vec![7],
        )])
        .unwrap();
        assert_eq!(pose_at(&net, 7, 2.5).position, vec3(0., 1.5, -2.));
        let mut units = [Agent::new(1, 7, net.length(7).unwrap() - 0.03)];
        for _ in 0..240 {
            net.step(&mut units, 1. / 120.).unwrap();
        }
        assert!(units[0].distance > 1. && units[0].distance < 3.);
    }

    #[test]
    #[ignore = "requires the optional local City lane measurements"]
    fn measured_vehicle_and_pedestrian_networks() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/city-sample-5.9/measurements");
        let mut counts = [0usize; 3];
        let mut transitioned = [0usize; 2];
        for owner in [145095u32, 82252] {
            let bytes = std::fs::read(dir.join(format!("route-{owner}.bin"))).unwrap();
            let net = Network::from_bytes(&bytes).unwrap();
            assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
            let mut agents = Vec::new();
            let mut seeded = [0; 2];
            for lane in net.lanes() {
                let k = usize::from(lane.role == Role::Pedestrian);
                counts[k] += 1;
                counts[2] += lane.next.len();
                let length = net.length(lane.id).unwrap();
                for d in [0., length * 0.5, length] {
                    pose_at(&net, lane.id, d);
                }
                if seeded[k] < 64 && length > 6. && !lane.next.is_empty() {
                    agents.push(Agent::new(lane.id.into(), lane.id, length - 0.6));
                    seeded[k] += 1;
                }
            }
            assert_eq!(seeded, [64, 64]);
            let mut replay = agents.clone();
            replay.reverse();
            for _ in 0..360 {
                net.step(&mut agents, 1. / 60.).unwrap();
                net.step(&mut replay, 1. / 60.).unwrap();
            }
            assert!(agents.iter().eq(replay.iter().rev()));
            for a in agents {
                let before = &net.lanes[&(a.id as u32)].lane;
                assert_eq!(before.role, net.lanes[&a.lane].lane.role);
                if u64::from(a.lane) != a.id {
                    transitioned[usize::from(before.role == Role::Pedestrian)] += 1;
                }
                pose_at(&net, a.lane, a.distance);
            }
        }
        eprintln!("vehicle / walker / links {counts:?}, changed lanes {transitioned:?}");
        assert_eq!(counts, [26931, 76619, 149947]);
        assert!(transitioned.iter().all(|&n| n >= 64));
    }
}
