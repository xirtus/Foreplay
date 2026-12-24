// SPDX-License-Identifier: MPL-2.0

//! Fixed-step native vehicle inputs against the exact indexed interchange pavement.
//! The independent Causeway surface query checks loaded Rapier wheel contacts.

use std::{
    fmt::{Debug, Write},
    fs,
    path::Path,
};

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::NodeId;
use foreplay_physics::{
    BodyType, PhysicsWorldState, RapierSpace3D, RayHit3D, RigidBodyConfig3D, ShapeConfig3D,
    vehicle::{RaycastVehicle, VehicleFeelSpec, VehicleInput},
};
use foreplay_terrain::roads::interchange::{CookedInterchange, RouteId, RouteKnot, SupportId};

pub const DRIVE_DT: f32 = 1.0 / 120.0;
const WHEEL_COUNT: usize = 4;
const QUERY_ABOVE_M: f32 = 0.04;
const SUPPORT_ERROR_M: f32 = 0.001;
const MAX_TICKS: u32 = 120 * 210;
const NORMAL_FINISH_RESERVE_M: f32 = 5.0;
const TUNNEL_FINISH_RESERVE_M: f32 = 1.65;
const TUNNEL_ROUTE_END_Z_M: f32 = 199.9;
const TUNNEL_APPROACH_Z_M: f32 = 155.0;
pub const TUNNEL_EXIT_Z_M: f32 = 194.0;

pub struct SupportMesh<'a, S> {
    pub id: S,
    pub vertices: &'a [Vec3],
    pub indices: &'a [u32],
}

pub struct DriveSurface<S> {
    space: RapierSpace3D,
    support_ids: Vec<S>,
}

impl<S: Copy + Eq + Debug> DriveSurface<S> {
    pub fn new<'a>(surfaces: impl IntoIterator<Item = SupportMesh<'a, S>>) -> Result<Self, String> {
        let mut space = RapierSpace3D::new();
        let mut support_ids = Vec::new();
        for surface in surfaces {
            if support_ids.contains(&surface.id) {
                return Err(format!("duplicate interchange support {:?}", surface.id));
            }
            if surface.indices.is_empty()
                || !surface.indices.len().is_multiple_of(3)
                || surface
                    .indices
                    .iter()
                    .any(|&index| index as usize >= surface.vertices.len())
                || surface
                    .vertices
                    .iter()
                    .any(|position| !position.is_finite())
            {
                return Err(format!("invalid indexed pavement for {:?}", surface.id));
            }
            let index = u32::try_from(support_ids.len() + 1).map_err(|e| e.to_string())?;
            let id = NodeId::new(index, 1).ok_or("invalid static pavement body ID")?;
            space.add_rigid_body(
                id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Fixed,
                    mass: 0.0,
                    ..RigidBodyConfig3D::default()
                },
            );
            let collider = space.add_collider(
                id,
                ShapeConfig3D::TriMesh {
                    vertices: surface.vertices.to_vec(),
                    indices: surface
                        .indices
                        .chunks_exact(3)
                        .map(|tri| [tri[0], tri[1], tri[2]])
                        .collect(),
                },
                0.7,
                0.0,
                1,
                1,
            );
            if !collider
                .and_then(|handle| space.colliders.get(handle))
                .is_some_and(|collider| collider.shape().as_trimesh().is_some())
            {
                return Err(format!(
                    "Rapier declined interchange support {:?}",
                    surface.id
                ));
            }
            support_ids.push(surface.id);
        }
        if support_ids.is_empty() {
            return Err("interchange has no support meshes".into());
        }
        space.step(DRIVE_DT);
        Ok(Self { space, support_ids })
    }

    fn hit(&self, a: Vec3, b: Vec3) -> Option<(S, RayHit3D)> {
        let hit = self.space.direct_state().intersect_ray(a, b, 1, &[])?;
        let index = hit.body_id?.index.checked_sub(1)? as usize;
        Some((*self.support_ids.get(index)?, hit))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoutePoint<S> {
    pub position_m: Vec3,
    pub speed_mps: f32,
    pub support: S,
}

#[derive(Clone, Debug)]
pub struct DriveGate<S> {
    pub name: String,
    pub center: Vec2,
    pub support: S,
    pub minimum_speed_mps: f32,
}

#[derive(Clone, Debug)]
pub struct DriveRoute<S> {
    pub name: String,
    pub points: Vec<RoutePoint<S>>,
    pub gates: Vec<DriveGate<S>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivePose {
    pub tick: u32,
    pub position: Vec3,
    pub rotation: Quat,
    pub speed_mps: f32,
    pub model_origin: Vec3,
}

impl DrivePose {
    pub fn forward(self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    /// Models are expected to use -Z forward and sit on y=0 in their local bounds.
    pub fn model_matrix(self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.model_origin)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GateReport<S> {
    pub name: String,
    pub pose: DrivePose,
    pub support: S,
    pub loaded_wheels: u8,
}

#[derive(Debug, PartialEq)]
pub struct DriveReport<S> {
    pub route_name: String,
    pub distance_m: f32,
    pub maximum_speed_mps: f32,
    pub max_lateral_m: f32,
    pub max_support_error_m: f32,
    pub minimum_loaded_wheels: u8,
    pub crossing_clearance_m: Option<f32>,
    pub loaded_by_support: Vec<(S, u32)>,
    pub gates: Vec<GateReport<S>>,
    pub captures: Vec<(String, DrivePose)>,
    pub final_hash: u64,
    pub input_trace: String,
    pub wheel_trace: String,
}

impl<S: Debug> DriveReport<S> {
    pub fn write_evidence(&self, directory: &Path) -> Result<(), String> {
        fs::create_dir_all(directory).map_err(|err| err.to_string())?;
        let mut receipt = String::new();
        writeln!(
            receipt,
            "{}: {:.1} m; peak {:.1} km/h; max tracking error {:.3} m; max contact error {:.3} mm; minimum {} loaded wheels; deterministic state {:016x}",
            self.route_name, self.distance_m, self.maximum_speed_mps * 3.6, self.max_lateral_m,
            self.max_support_error_m * 1000.0, self.minimum_loaded_wheels, self.final_hash,
        ).unwrap();
        for (support, loaded) in &self.loaded_by_support {
            writeln!(receipt, "loaded {:?}: {loaded}", support).unwrap();
        }
        if let Some(clearance) = self.crossing_clearance_m {
            writeln!(
                receipt,
                "deck-to-eastbound pavement separation at common XZ: {clearance:.3} m"
            )
            .unwrap();
        }
        for gate in &self.gates {
            writeln!(
                receipt,
                "{}: {:.1} km/h on {:?}, {} loaded wheels at tick {}",
                gate.name,
                gate.pose.speed_mps * 3.6,
                gate.support,
                gate.loaded_wheels,
                gate.pose.tick
            )
            .unwrap();
        }
        for (suffix, content) in [
            ("receipt.txt", receipt.as_bytes()),
            ("inputs.csv", self.input_trace.as_bytes()),
            ("wheels.csv", self.wheel_trace.as_bytes()),
        ] {
            let path = directory.join(format!("{}-{suffix}", self.route_name));
            fs::write(&path, content).map_err(|error| format!("{}: {error}", path.display()))?;
        }
        Ok(())
    }
}

pub struct DriveVehicle<S> {
    rig: RaycastVehicle,
    world: PhysicsWorldState,
    ids: [Option<S>; WHEEL_COUNT],
}

impl<S: Copy + Eq + Debug> DriveVehicle<S> {
    pub fn new(position_m: Vec3, tangent: Vec3, surface: &DriveSurface<S>) -> Result<Self, String> {
        let Some((_, support)) = surface.hit(
            position_m + Vec3::Y * QUERY_ABOVE_M,
            position_m - Vec3::Y * 0.25,
        ) else {
            return Err(format!(
                "no installed pavement at vehicle spawn {position_m}"
            ));
        };
        let feel = VehicleFeelSpec {
            engine_force: 16_500.0,
            brake_force: 22_000.0,
            lateral_grip: 1.48,
            max_speed: 44.0,
            ..VehicleFeelSpec::default()
        };
        let mut rig = RaycastVehicle::new(support.point, feel);
        let heading = tangent.with_y(0.0).normalize_or(Vec3::NEG_Z);
        rig.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, heading);
        let compression = rig.mass * 9.81 / (4.0 * rig.feel.spring_stiffness);
        let cfg = rig.wheel_configs[0];
        rig.position.y +=
            cfg.suspension_rest_length + cfg.wheel_radius - cfg.mount_local.y - compression;
        for wheel in &mut rig.wheel_states {
            wheel.compression = compression;
            wheel.prev_compression = compression;
        }
        Ok(Self {
            rig,
            world: PhysicsWorldState::new(),
            ids: [None; WHEEL_COUNT],
        })
    }

    pub fn step_input(&mut self, input: VehicleInput, surface: &DriveSurface<S>) {
        let mut wheel = 0;
        let ids = &mut self.ids;
        ids.fill(None);
        self.rig
            .step_with_ground_cast(DRIVE_DT, input, &self.world, |a, b, _| {
                let index = wheel;
                wheel += 1;
                let (support, hit) = surface.hit(a, b)?;
                if hit.normal.y < 0.5 {
                    return None;
                }
                ids[index] = Some(support);
                Some(hit)
            });
    }

    pub fn pose(&self) -> DrivePose {
        let floor_offset = self
            .rig
            .wheel_configs
            .iter()
            .zip(&self.rig.wheel_states)
            .map(|(cfg, wheel)| {
                cfg.mount_local.y - cfg.suspension_rest_length - cfg.wheel_radius
                    + wheel.compression
            })
            .sum::<f32>()
            / WHEEL_COUNT as f32;
        DrivePose {
            tick: self.rig.tick as u32,
            position: self.rig.position,
            rotation: self.rig.rotation,
            speed_mps: self.rig.linear_velocity.xz().length(),
            model_origin: self.rig.position + self.rig.up() * floor_offset,
        }
    }
}

struct RouteMetric<'a, S> {
    points: &'a [RoutePoint<S>],
    stations: Vec<f32>,
    length_m: f32,
}

impl<'a, S: Copy + Eq + Debug> RouteMetric<'a, S> {
    fn new(points: &'a [RoutePoint<S>]) -> Result<Self, String> {
        if points.len() < 2
            || points.iter().any(|point| {
                !point.position_m.is_finite() || !(3.0..=42.0).contains(&point.speed_mps)
            })
        {
            return Err("drive route requires finite geometry and speed tags in 3..=42 m/s".into());
        }
        let mut stations = vec![0.0];
        let mut distance = 0.0;
        for step in points.windows(2) {
            let length = step[0].position_m.xz().distance(step[1].position_m.xz());
            if length <= 0.0001 {
                return Err("drive route has coincident adjacent centerline points".into());
            }
            distance += length;
            stations.push(distance);
        }
        if !distance.is_finite() || distance < 32.0 {
            return Err("drive route is too short to establish a driven fixture".into());
        }
        Ok(Self {
            points,
            stations,
            length_m: distance,
        })
    }

    fn sample(&self, station: f32) -> RoutePoint<S> {
        let index = self
            .stations
            .partition_point(|s| *s <= station)
            .saturating_sub(1)
            .min(self.stations.len() - 2);
        let start = self.points[index];
        let end = self.points[index + 1];
        let fraction = ((station - self.stations[index])
            / (self.stations[index + 1] - self.stations[index]))
            .clamp(0.0, 1.0);
        RoutePoint {
            position_m: start.position_m.lerp(end.position_m, fraction),
            speed_mps: start.speed_mps + (end.speed_mps - start.speed_mps) * fraction,
            support: if fraction < 0.5 {
                start.support
            } else {
                end.support
            },
        }
    }

    fn nearest(&self, point: Vec2, range: std::ops::RangeInclusive<f32>) -> (f32, f32) {
        let lower = *range.start();
        let upper = *range.end();
        let start = self
            .stations
            .partition_point(|s| *s < lower)
            .saturating_sub(1);
        let end = self
            .stations
            .partition_point(|s| *s <= upper)
            .min(self.points.len() - 1);
        let mut nearest = (lower, f32::INFINITY);
        for index in start..end {
            let a = self.points[index].position_m.xz();
            let b = self.points[index + 1].position_m.xz();
            let ab = b - a;
            let segment_m = self.stations[index + 1] - self.stations[index];
            let begin = ((lower - self.stations[index]) / segment_m).max(0.0);
            let finish = ((upper - self.stations[index]) / segment_m).min(1.0);
            let t = ((point - a).dot(ab) / ab.length_squared()).clamp(begin.min(finish), finish);
            let error = point.distance_squared(a + ab * t);
            if error < nearest.1 {
                nearest = (self.stations[index] + t * segment_m, error);
            }
        }
        (nearest.0, nearest.1.sqrt())
    }

    fn target_speed(&self, station: f32) -> f32 {
        let mut target: f32 = self.sample(station + 5.0).speed_mps;
        // Anticipate tighter curves before reaching their speed tags.
        for ahead in [12.0_f32, 20.0, 30.0, 45.0, 65.0, 90.0, 120.0] {
            let available = ahead.min(self.length_m - station).max(0.0);
            let limit = self.sample(station + available).speed_mps;
            target = target.min((limit * limit + 2.0 * 2.7 * available).sqrt());
        }
        target
    }
}

pub fn run_verified<S: Copy + Eq + Debug>(
    route: &DriveRoute<S>,
    surface: &DriveSurface<S>,
    oracle: impl Fn(Vec2, f32) -> Option<(S, f32)>,
) -> Result<DriveReport<S>, String> {
    run_verified_with_finish_reserve(route, surface, oracle, NORMAL_FINISH_RESERVE_M)
}

fn run_verified_with_finish_reserve<S: Copy + Eq + Debug>(
    route: &DriveRoute<S>,
    surface: &DriveSurface<S>,
    oracle: impl Fn(Vec2, f32) -> Option<(S, f32)>,
    finish_reserve_m: f32,
) -> Result<DriveReport<S>, String> {
    if route.name.is_empty()
        || !route
            .name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-')
    {
        return Err("drive route name must be a portable artifact stem".into());
    }
    let first = run_route(route, surface, &oracle, None, finish_reserve_m)?;
    let repeat = run_route(
        route,
        surface,
        &oracle,
        Some(&first.inputs),
        finish_reserve_m,
    )?;
    if first.report != repeat.report {
        return Err(format!(
            "{} changed during its recorded-input rerun",
            route.name
        ));
    }
    Ok(first.report)
}

/// Drive each of the cooked interchange routes using the exact paved support meshes.
pub fn replay_interchange(
    cooked: &CookedInterchange,
) -> Result<Vec<DriveReport<SupportId>>, String> {
    replay_interchange_routes(cooked, None)
}

/// Also capture the collector drive approaching, inside, and exiting the Rainline tunnel.
/// The scene separately verifies clearance against its tunnel walls and roof.
pub fn replay_interchange_with_tunnel(
    cooked: &CookedInterchange,
    tunnel_local_z_m: f32,
) -> Result<Vec<DriveReport<SupportId>>, String> {
    if !tunnel_local_z_m.is_finite() {
        return Err("tunnel gate station must be finite".into());
    }
    replay_interchange_routes(cooked, Some(tunnel_local_z_m))
}

fn replay_interchange_routes(
    cooked: &CookedInterchange,
    tunnel_local_z_m: Option<f32>,
) -> Result<Vec<DriveReport<SupportId>>, String> {
    use RouteId::*;
    use SupportId::*;

    let (family, cruise) = match cooked.through_lanes_per_direction {
        2 => ("highway", 27.0),
        3 => ("freeway", 31.0),
        lanes => {
            return Err(format!(
                "no interchange drive profile for {lanes} through lanes"
            ));
        }
    };
    let endpoints = |id| {
        let route = cooked
            .routes
            .iter()
            .find(|route| route.id == id)
            .ok_or_else(|| format!("interchange missing route {id:?}"))?;
        match (route.knots.first(), route.knots.last()) {
            (Some(first), Some(last)) => Ok((first.position_m.xz(), last.position_m.xz())),
            _ => Err(format!("interchange route {id:?} has no endpoints")),
        }
    };
    let (east_start, east_end) = endpoints(EastboundThrough)?;
    let (west_start, west_end) = endpoints(WestboundThrough)?;
    let east_mid = east_start.midpoint(east_end);
    let origin = east_mid.midpoint(west_start.midpoint(west_end));
    let along = (east_end - east_start)
        .try_normalize()
        .ok_or("interchange through heading is degenerate")?;
    let across = along.perp();
    let eastbound_crossing = (east_mid - origin).dot(across);
    let pavement = DriveSurface::new(cooked.surfaces.iter().map(|mesh| SupportMesh {
        id: mesh.id,
        vertices: &mesh.vertices,
        indices: &mesh.indices,
    }))?;
    let oracle = |xz, y| {
        cooked
            .sample_below(xz, y)
            .map(|hit| (hit.id, hit.position_m.y))
    };

    let mut reports = Vec::new();
    for source in &cooked.routes {
        let tunnel_station = tunnel_local_z_m.filter(|_| source.id == RouteId::Overpass);
        let tunnel_knots = tunnel_station
            .map(|_| extend_tunnel_collector(cooked, &source.knots, origin, across))
            .transpose()?;
        let knots = tunnel_knots.as_deref().unwrap_or(&source.knots);
        let east = matches!(source.id, EastboundThrough | EastboundExit | EastboundEntry);
        let (direction, signed_along, main, exit, entry) = if east {
            ("eastbound", along, Eastbound, EastExit, EastEntry)
        } else {
            ("westbound", -along, Westbound, WestExit, WestEntry)
        };
        let gate = |name, support, axis, coordinate, speed| {
            interchange_gate(knots, origin, name, support, axis, coordinate, speed)
        };
        let (name, gates) = match source.id {
            EastboundThrough | WestboundThrough => (
                format!("{family}-{direction}-mainline"),
                vec![gate("underpass", main, signed_along, 0.0, cruise)?],
            ),
            EastboundExit | WestboundExit => (
                format!("{family}-{direction}-exit"),
                vec![
                    gate("approach", main, signed_along, -470.0, cruise)?,
                    gate("exit", exit, signed_along, -222.0, 20.0)?,
                    gate(
                        "exit-to-collector",
                        SupportId::Overpass,
                        if east { -across } else { across },
                        141.0,
                        3.0,
                    )?,
                ],
            ),
            EastboundEntry | WestboundEntry => (
                format!("{family}-{direction}-entry"),
                vec![
                    gate("entry", entry, signed_along, 221.0, 17.0)?,
                    gate("merge", main, signed_along, 320.0, 22.0)?,
                    gate("acceleration", main, signed_along, 480.0, cruise)?,
                ],
            ),
            RouteId::Overpass => {
                let mut gates = vec![gate(
                    "overpass",
                    SupportId::Overpass,
                    across,
                    eastbound_crossing,
                    15.0,
                )?];
                if let Some(station) = tunnel_station {
                    gates.push(gate("tunnel", SupportId::Overpass, across, station, 12.0)?);
                    gates.push(gate(
                        "tunnel-approach",
                        SupportId::Overpass,
                        across,
                        TUNNEL_APPROACH_Z_M,
                        12.0,
                    )?);
                    gates.push(gate(
                        "tunnel-exit",
                        SupportId::Overpass,
                        across,
                        TUNNEL_EXIT_Z_M,
                        12.0,
                    )?);
                }
                (format!("{family}-overpass"), gates)
            }
        };
        let route = DriveRoute {
            name,
            points: knots
                .iter()
                .map(|knot| RoutePoint {
                    position_m: knot.position_m,
                    speed_mps: knot.speed_mps,
                    support: knot.support,
                })
                .collect(),
            gates,
        };
        let mut report = if tunnel_station.is_some() {
            run_verified_with_finish_reserve(&route, &pavement, oracle, TUNNEL_FINISH_RESERVE_M)?
        } else {
            run_verified(&route, &pavement, oracle)?
        };
        if source.id == RouteId::Overpass {
            let position = report.gates[0].pose.model_origin;
            let xz = position.xz();
            let (Some((SupportId::Overpass, upper)), Some((Eastbound, lower))) =
                (oracle(xz, position.y + 0.40), oracle(xz, position.y - 1.0))
            else {
                return Err(format!(
                    "{family} overpass drive failed to prove independent support at {xz}"
                ));
            };
            let clearance = upper - lower;
            if clearance < 5.0 {
                return Err(format!("{family} decks only separated by {clearance:.2} m"));
            }
            report.crossing_clearance_m = Some(clearance);
        }
        reports.push(report);
    }
    Ok(reports)
}

fn extend_tunnel_collector(
    cooked: &CookedInterchange,
    knots: &[RouteKnot],
    origin: Vec2,
    north: Vec2,
) -> Result<Vec<RouteKnot>, String> {
    let last = knots.last().ok_or("tunnel collector route is empty")?;
    let station = (last.position_m.xz() - origin).dot(north);
    let distance = TUNNEL_ROUTE_END_Z_M - station;
    if !(0.1..=32.0).contains(&distance) {
        return Err(format!(
            "unsupported collector end station {station:.2} m for the tunnel"
        ));
    }
    let pieces = distance.ceil() as usize;
    let mut result = knots.to_vec();
    for i in 1..=pieces {
        let xz = last.position_m.xz() + north * (distance * i as f32 / pieces as f32);
        let hit = cooked
            .sample_below(xz, last.position_m.y + 0.3)
            .filter(|hit| hit.id == SupportId::Overpass)
            .ok_or_else(|| format!("tunnel collector extension has no pavement at {xz}"))?;
        result.push(RouteKnot {
            position_m: hit.position_m,
            support: hit.id,
            speed_mps: last.speed_mps,
        });
    }
    Ok(result)
}

fn interchange_gate(
    knots: &[RouteKnot],
    origin: Vec2,
    name: &str,
    support: SupportId,
    axis: Vec2,
    coordinate: f32,
    minimum_speed_mps: f32,
) -> Result<DriveGate<SupportId>, String> {
    let distance =
        |knot: &RouteKnot| ((knot.position_m.xz() - origin).dot(axis) - coordinate).abs();
    let knot = knots
        .iter()
        .filter(|knot| knot.support == support)
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .filter(|knot| distance(knot) <= 1.0)
        .ok_or_else(|| format!("no {support:?} knot for {name} gate at {coordinate:.1} m"))?;
    Ok(DriveGate {
        name: name.into(),
        center: knot.position_m.xz(),
        support,
        minimum_speed_mps,
    })
}

struct RecordedRun<S> {
    report: DriveReport<S>,
    inputs: Vec<VehicleInput>,
}

fn run_route<S: Copy + Eq + Debug>(
    route: &DriveRoute<S>,
    surface: &DriveSurface<S>,
    oracle: &impl Fn(Vec2, f32) -> Option<(S, f32)>,
    replay: Option<&[VehicleInput]>,
    finish_reserve_m: f32,
) -> Result<RecordedRun<S>, String> {
    let metric = RouteMetric::new(&route.points)?;
    let mut station = 6.0;
    let finish = metric.length_m - finish_reserve_m;
    let start = station;
    let spawn = metric.sample(station);
    let tangent = metric.sample(station + 2.0).position_m - spawn.position_m;
    let mut vehicle = DriveVehicle::new(spawn.position_m, tangent, surface)?;
    let mut gates = Vec::new();
    for gate in &route.gates {
        let (at, distance) = metric.nearest(gate.center, start..=finish);
        if distance > 3.2 || !gate.minimum_speed_mps.is_finite() || gate.minimum_speed_mps < 0.0 {
            return Err(format!(
                "route {:?} has an invalid gate {:?} ({distance:.2} m from its line)",
                route.name, gate.name
            ));
        }
        gates.push((at, gate, None));
    }
    let mut report = DriveReport {
        route_name: route.name.clone(),
        distance_m: 0.0,
        maximum_speed_mps: 0.0,
        max_lateral_m: 0.0,
        max_support_error_m: 0.0,
        minimum_loaded_wheels: WHEEL_COUNT as u8,
        crossing_clearance_m: None,
        loaded_by_support: Vec::new(),
        gates: Vec::new(),
        captures: Vec::new(),
        final_hash: 0,
        input_trace: String::from("tick,throttle,brake,steer,handbrake,station_m,speed_mps\n"),
        wheel_trace: String::from("tick,wheel,support,x_m,y_m,z_m,analytic_y_m,normal_load_n\n"),
    };
    let mut inputs = Vec::new();
    let mut uncovered_run = 0;
    for tick in 0..MAX_TICKS {
        let pose = vehicle.pose();
        let search = (station - 6.0).max(0.0)..=(station + 16.0).min(metric.length_m);
        let (nearest, lateral) = metric.nearest(pose.position.xz(), search);
        station = station.max(nearest);
        report.max_lateral_m = report.max_lateral_m.max(lateral);
        report.maximum_speed_mps = report.maximum_speed_mps.max(pose.speed_mps);
        if !pose.position.is_finite() || !pose.speed_mps.is_finite() || lateral > 1.75 {
            return Err(format!(
                "{} departed its route at tick {tick}, station {station:.2} m, lateral {lateral:.2} m, speed {:.2} m/s, position {:?}",
                route.name, pose.speed_mps, pose.position
            ));
        }
        let exhausted = replay.is_some_and(|record| record.len() == tick as usize);
        let finished = station >= finish;
        if replay.is_some() && exhausted != finished {
            return Err(format!(
                "{} recorded controls reached a different finish tick",
                route.name
            ));
        }
        if finished {
            break;
        }
        let input = replay.map_or_else(
            || controller(&vehicle, &metric, station),
            |record| record[tick as usize],
        );
        writeln!(
            report.input_trace,
            "{tick},{:.9},{:.9},{:.9},{},{station:.6},{:.6}",
            input.throttle, input.brake, input.steer, input.handbrake, pose.speed_mps,
        )
        .unwrap();
        inputs.push(input);
        vehicle.step_input(input, surface);

        let mut loaded = 0;
        for (wheel, (&id, state)) in vehicle
            .ids
            .iter()
            .zip(&vehicle.rig.wheel_states)
            .enumerate()
        {
            let Some(id) = id.filter(|_| state.grounded && state.suspension_force > 100.0) else {
                continue;
            };
            loaded += 1;
            let point = state.contact_point;
            let (oracle_id, height) = oracle(point.xz(), point.y + QUERY_ABOVE_M)
                .ok_or_else(|| format!("{} has no Causeway support under loaded wheel {wheel} at tick {tick}, {point:?}, Rapier {id:?}",route.name))?;
            let error = (point.y - height).abs();
            if !error.is_finite() || error > SUPPORT_ERROR_M {
                return Err(format!(
                    "{} wheel {wheel} tick {tick} contact error {error:.6} m: Rapier {id:?} at {point:?}, Causeway {oracle_id:?} at {height:.6} m",
                    route.name
                ));
            }
            // At a merge seam the two named triangles can meet at equal height.
            // Gates still require explicit independently loaded owner IDs away from ties.
            report.max_support_error_m = report.max_support_error_m.max(error);
            if let Some((_, count)) = report
                .loaded_by_support
                .iter_mut()
                .find(|(key, _)| *key == id)
            {
                *count += 1;
            } else {
                report.loaded_by_support.push((id, 1));
            }
            writeln!(
                report.wheel_trace,
                "{tick},{wheel},{id:?},{:.7},{:.7},{:.7},{height:.7},{:.3}",
                point.x, point.y, point.z, state.suspension_force
            )
            .unwrap();
        }
        if tick > 12 {
            report.minimum_loaded_wheels = report.minimum_loaded_wheels.min(loaded);
        }
        uncovered_run = if loaded < 2 { uncovered_run + 1 } else { 0 };
        if uncovered_run > 6 {
            return Err(format!(
                "{} lost pavement at tick {tick}, station {station:.2} m, position {:?}",
                route.name, pose.position
            ));
        }
        for (at, gate, result) in &mut gates {
            if result.is_some()
                || station < *at - 0.7
                || station > *at + 8.0
                || pose.speed_mps < gate.minimum_speed_mps
            {
                continue;
            }
            let loaded_wheels = vehicle
                .ids
                .iter()
                .zip(&vehicle.rig.wheel_states)
                .filter(|(id, wheel)| **id == Some(gate.support) && wheel.suspension_force > 100.0)
                .count() as u8;
            if loaded_wheels >= 2 {
                *result = Some(GateReport {
                    name: gate.name.clone(),
                    pose: vehicle.pose(),
                    support: gate.support,
                    loaded_wheels,
                });
            }
        }
    }
    if station < finish {
        return Err(format!(
            "{} never reached its finish station ({station:.1}/{finish:.1} m)",
            route.name
        ));
    }
    for point in &route.points {
        if !report
            .loaded_by_support
            .iter()
            .any(|(id, count)| *id == point.support && *count >= 8)
        {
            return Err(format!(
                "{} never loaded expected support {:?}",
                route.name, point.support
            ));
        }
    }
    for (_, gate, result) in gates {
        let gate_report = result.ok_or_else(|| {
            format!(
                "{} missed gate {}: wanted two loaded wheels on {:?} above {:.1} km/h",
                route.name,
                gate.name,
                gate.support,
                gate.minimum_speed_mps * 3.6
            )
        })?;
        report.captures.push((gate.name.clone(), gate_report.pose));
        report.gates.push(gate_report);
    }
    report.distance_m = station - start;
    report.final_hash = vehicle.rig.state_hash();
    Ok(RecordedRun { report, inputs })
}

fn controller<S: Copy + Eq + Debug>(
    vehicle: &DriveVehicle<S>,
    metric: &RouteMetric<S>,
    station: f32,
) -> VehicleInput {
    let pose = vehicle.pose();
    let lookahead = 2.0 + pose.speed_mps * 0.50;
    let goal = metric.sample(station + lookahead).position_m;
    let desired = (goal - pose.position).with_y(0.0);
    let heading = pose.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
    let yaw = heading.cross(desired).y.atan2(heading.dot(desired));
    let cfg = &vehicle.rig.wheel_configs;
    let wheelbase = (cfg[2].mount_local.z - cfg[0].mount_local.z).abs();
    let steering_angle = (2.0 * wheelbase * yaw.sin() / desired.length().max(2.0)).atan();
    let steer =
        (steering_angle / vehicle.rig.feel.max_steer_angle_deg.to_radians()).clamp(-1.0, 1.0);
    let target_speed = metric.target_speed(station);
    let nominal_drag = vehicle.rig.feel.drag_coefficient * target_speed * target_speed
        + vehicle.rig.feel.rolling_resistance * target_speed;
    let nominal_throttle = nominal_drag / vehicle.rig.feel.engine_force;
    let error = target_speed - pose.speed_mps;
    VehicleInput {
        throttle: (nominal_throttle + error * 0.14).clamp(0.0, 0.54),
        brake: ((-error - 0.6) * 0.13).clamp(0.0, 0.50),
        steer,
        handbrake: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_rays_keep_stacked_lanes_independent() {
        let lower = [
            Vec3::new(-10.0, 0.0, -4.0),
            Vec3::new(-10.0, 0.0, 4.0),
            Vec3::new(10.0, 0.0, -4.0),
            Vec3::new(10.0, 0.0, 4.0),
        ];
        let upper = [
            Vec3::new(-4.0, 6.5, -10.0),
            Vec3::new(-4.0, 6.5, 10.0),
            Vec3::new(4.0, 6.5, -10.0),
            Vec3::new(4.0, 6.5, 10.0),
        ];
        let indices = [0, 1, 2, 2, 1, 3];
        let surface = DriveSurface::new([
            SupportMesh {
                id: "lower",
                vertices: &lower,
                indices: &indices,
            },
            SupportMesh {
                id: "upper",
                vertices: &upper,
                indices: &indices,
            },
        ])
        .unwrap();

        for (height, heading, support) in [(0.0, Vec3::X, "lower"), (6.5, Vec3::Z, "upper")] {
            let mut vehicle = DriveVehicle::new(Vec3::Y * height, heading, &surface).unwrap();
            vehicle.step_input(VehicleInput::default(), &surface);
            assert_eq!(vehicle.ids, [Some(support); WHEEL_COUNT]);
            for wheel in &vehicle.rig.wheel_states {
                assert!(wheel.grounded && wheel.suspension_force > 100.0);
                assert!((wheel.contact_point.y - height).abs() < SUPPORT_ERROR_M);
            }
        }
    }
}
