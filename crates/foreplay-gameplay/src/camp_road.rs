//! Original MrsDaisy forest road survey and the cross-section shared by its
//! vehicle lab, station export, and Oxide terrain placement.

use std::io::{self, Write};

use crate::{Surface, WaterSample, WorldQuery};
use bevy_math::{Vec2, Vec3};

pub const ROAD_STATIONS_CSV_HEADER: &str =
    "distance_m,x_m,y_m,z_m,heading_rad,grade,half_lane_m,shoulder_m,turnout_m,crossfall";

// Survey stakes (X east, Y elevation, Z north, in metres). This layout is
// original: a straight approach, a climbing bend, a crest and turnout,
// a descending reverse curve, and an uphill exit.
const SURVEY: [Vec3; 10] = [
    Vec3::new(0.0, 0.0, 0.0),
    Vec3::new(0.0, 1.4, 21.0),
    Vec3::new(5.0, 3.6, 42.0),
    Vec3::new(18.0, 5.4, 56.0),
    Vec3::new(36.0, 5.8, 60.0),
    Vec3::new(54.0, 4.3, 56.0),
    Vec3::new(69.0, 2.2, 47.0),
    Vec3::new(86.0, 1.4, 48.0),
    Vec3::new(104.0, 3.4, 59.0),
    Vec3::new(121.0, 6.5, 72.0),
];
const SUBDIVISIONS: usize = 24;
const HALF_LANE_M: f32 = 2.65;
const SHOULDER_M: f32 = 0.75;

#[derive(Clone, Copy, Debug)]
pub struct RoadStation {
    pub distance_m: f32,
    pub center: Vec3,
    /// Heading about +Y, with zero towards +Z.
    pub heading_rad: f32,
    /// Signed rise per horizontal metre.
    pub grade: f32,
    pub half_lane_m: f32,
    pub shoulder_m: f32,
    /// Extra pavement on the positive-offset side.
    pub turnout_m: f32,
    /// Signed lateral rise per metre, in addition to the crown.
    pub crossfall: f32,
}

impl RoadStation {
    pub fn point_at_offset(self, offset_m: f32) -> Vec3 {
        let (sin, cos) = self.heading_rad.sin_cos();
        self.center
            + Vec3::new(
                -cos * offset_m,
                self.height_offset(offset_m),
                sin * offset_m,
            )
    }

    fn edge_width(self, offset_m: f32) -> f32 {
        self.half_lane_m + if offset_m > 0.0 { self.turnout_m } else { 0.0 }
    }

    fn height_offset(self, offset_m: f32) -> f32 {
        // Round the crown apex across 20 cm so the cross-slope changes smoothly
        // as the axle crosses the centerline. Caps keep the wider turnout tame.
        let edge_width = self.edge_width(offset_m);
        let crown_distance = offset_m.abs().min(edge_width);
        let shoulder_distance = (offset_m.abs() - edge_width).clamp(0.0, self.shoulder_m);
        let forest_distance = (offset_m.abs() - edge_width - self.shoulder_m).max(0.0);
        let rounded_crown = crown_distance.hypot(0.20) - 0.20;
        self.crossfall * offset_m.clamp(-self.half_lane_m, self.half_lane_m + self.turnout_m)
            - 0.026 * rounded_crown
            - 0.055 * shoulder_distance
            - 0.24 * (forest_distance + (-forest_distance).exp() - 1.0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoadSample {
    pub height_m: f32,
    pub station_m: f32,
    pub offset_m: f32,
    pub surface: Surface,
}

#[derive(Clone, Copy, Debug)]
struct SurveySample {
    center: Vec3,
    tangent: Vec3,
    distance_m: f32,
}

#[derive(Debug)]
pub struct CampRoad {
    survey: Vec<SurveySample>,
}

impl Default for CampRoad {
    fn default() -> Self {
        let mut survey = vec![SurveySample {
            center: SURVEY[0],
            tangent: stake_tangent(0),
            distance_m: 0.0,
        }];
        for i in 0..(SURVEY.len() - 1) {
            let a = SURVEY[i];
            let b = SURVEY[i + 1];
            let ma = stake_tangent(i);
            let mb = stake_tangent(i + 1);
            for j in 1..=SUBDIVISIONS {
                let t = j as f32 / SUBDIVISIONS as f32;
                let t2 = t * t;
                let t3 = t2 * t;
                let center = a * (2.0 * t3 - 3.0 * t2 + 1.0)
                    + ma * (t3 - 2.0 * t2 + t)
                    + b * (-2.0 * t3 + 3.0 * t2)
                    + mb * (t3 - t2);
                let tangent = a * (6.0 * t2 - 6.0 * t)
                    + ma * (3.0 * t2 - 4.0 * t + 1.0)
                    + b * (-6.0 * t2 + 6.0 * t)
                    + mb * (3.0 * t2 - 2.0 * t);
                let previous = survey[survey.len() - 1];
                let distance_m = previous.distance_m + planar(center - previous.center).length();
                survey.push(SurveySample {
                    center,
                    tangent,
                    distance_m,
                });
            }
        }
        Self { survey }
    }
}

fn stake_tangent(i: usize) -> Vec3 {
    match i {
        0 => SURVEY[1] - SURVEY[0],
        i if i == SURVEY.len() - 1 => SURVEY[i] - SURVEY[i - 1],
        i => (SURVEY[i + 1] - SURVEY[i - 1]) * 0.5,
    }
}

fn planar(v: Vec3) -> Vec2 {
    Vec2::new(v.x, v.z)
}

impl CampRoad {
    pub fn length_m(&self) -> f32 {
        self.survey[self.survey.len() - 1].distance_m
    }

    pub fn station(&self, s: f32) -> RoadStation {
        let s = if s.is_finite() {
            s.clamp(0.0, self.length_m())
        } else {
            0.0
        };
        let hi = self
            .survey
            .partition_point(|node| node.distance_m < s)
            .max(1);
        let a = self.survey[hi - 1];
        let b = self.survey[hi];
        let t = (s - a.distance_m) / (b.distance_m - a.distance_m);
        profile(s, a.center.lerp(b.center, t), a.tangent.lerp(b.tangent, t))
    }

    pub fn sample(&self, x: f32, z: f32) -> RoadSample {
        let p = Vec2::new(x, z);
        let mut closest_distance_sq = f32::INFINITY;
        let mut s = 0.0;
        for nodes in self.survey.windows(2) {
            let a = nodes[0];
            let b = nodes[1];
            let delta = planar(b.center - a.center);
            let from_start = p - planar(a.center);
            let t = (from_start.dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
            let distance_sq = (from_start - delta * t).length_squared();
            if distance_sq < closest_distance_sq {
                closest_distance_sq = distance_sq;
                s = a.distance_m + (b.distance_m - a.distance_m) * t;
            }
        }

        let station = self.station(s);
        let (sin, cos) = station.heading_rad.sin_cos();
        let from_center = p - planar(station.center);
        let offset_m = from_center.dot(Vec2::new(-cos, sin));
        let end_offset = if s == 0.0 || s == self.length_m() {
            from_center.dot(Vec2::new(sin, cos))
        } else {
            0.0
        };
        let profile_offset = offset_m.abs().hypot(end_offset).copysign(offset_m);
        let edge_width = station.edge_width(profile_offset);
        let surface = if profile_offset.abs() <= edge_width {
            Surface::Asphalt
        } else if profile_offset.abs() <= edge_width + station.shoulder_m {
            Surface::Dirt
        } else {
            Surface::Grass
        };
        RoadSample {
            height_m: station.center.y + station.height_offset(profile_offset),
            station_m: s,
            offset_m,
            surface,
        }
    }

    pub fn write_stations(&self, output: &mut impl Write) -> io::Result<()> {
        writeln!(output, "{ROAD_STATIONS_CSV_HEADER}")?;
        for node in &self.survey {
            let s = profile(node.distance_m, node.center, node.tangent);
            writeln!(
                output,
                "{:.4},{:.4},{:.4},{:.4},{:.6},{:.6},{:.4},{:.4},{:.4},{:.6}",
                s.distance_m,
                s.center.x,
                s.center.y,
                s.center.z,
                s.heading_rad,
                s.grade,
                s.half_lane_m,
                s.shoulder_m,
                s.turnout_m,
                s.crossfall,
            )?;
        }
        Ok(())
    }
    /// Export a road ribbon with the same pavement and shoulder edges as the
    /// support query. One vertex row per survey sample includes the crown apex.
    pub fn write_mesh(&self, mut output: impl Write) -> io::Result<()> {
        const ROW_WIDTH: usize = 7;
        writeln!(output, "o TimberCampRoad")?;
        for node in &self.survey {
            let station = profile(node.distance_m, node.center, node.tangent);
            let left = station.half_lane_m;
            let right = station.half_lane_m + station.turnout_m;
            for offset in [
                -left - station.shoulder_m,
                -left,
                -0.20,
                0.0,
                0.20,
                right,
                right + station.shoulder_m,
            ] {
                let p = station.point_at_offset(offset);
                writeln!(output, "v {:.5} {:.5} {:.5}", p.x, p.y, p.z)?;
            }
        }
        for (group, strips) in [("asphalt", &[1, 2, 3, 4][..]), ("shoulders", &[0, 5][..])] {
            writeln!(output, "g {group}")?;
            for row in 0..(self.survey.len() - 1) {
                for &column in strips {
                    let a = row * ROW_WIDTH + column + 1;
                    let b = a + 1;
                    let c = b + ROW_WIDTH;
                    let d = a + ROW_WIDTH;
                    writeln!(output, "f {a} {b} {c}\nf {a} {c} {d}")?;
                }
            }
        }
        Ok(())
    }
}

fn profile(distance_m: f32, center: Vec3, tangent: Vec3) -> RoadStation {
    let (east, north) = (tangent.x, tangent.z);
    let turnout_m =
        2.30 * smoothstep(73.0, 82.0, distance_m) * (1.0 - smoothstep(91.0, 102.0, distance_m));
    RoadStation {
        distance_m,
        center,
        heading_rad: east.atan2(north),
        grade: tangent.y / east.hypot(north),
        half_lane_m: HALF_LANE_M,
        shoulder_m: SHOULDER_M,
        turnout_m,
        crossfall: 0.014 * (distance_m * 0.075).sin(),
    }
}

fn smoothstep(start: f32, end: f32, value: f32) -> f32 {
    let t = ((value - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl WorldQuery for CampRoad {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.sample(x, z).height_m
    }

    fn blocked(&self, _p: Vec3, _r: f32) -> bool {
        false
    }

    fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
        Vec2::ZERO
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        self.sample(x, z).surface
    }

    fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Vehicle, VehicleArchetype, VehicleInput};

    #[test]
    fn survey_has_both_turn_directions_and_climb_and_descent() {
        let road = CampRoad::default();
        let stations: Vec<_> = (0..=150).map(|s| road.station(s as f32)).collect();
        let turns: Vec<_> = stations
            .windows(2)
            .map(|pair| pair[1].heading_rad - pair[0].heading_rad)
            .collect();
        assert!((145.0..200.0).contains(&road.length_m()));
        assert!(turns.iter().any(|turn| *turn > 0.04));
        assert!(turns.iter().any(|turn| *turn < -0.04));
        assert!(stations.iter().any(|s| s.grade > 0.09));
        assert!(stations.iter().any(|s| s.grade < -0.07));
        assert!(stations.iter().all(|s| s.grade.abs() < 0.21));
    }

    #[test]
    fn station_and_world_share_the_crown_shoulders_and_one_sided_turnout() {
        let road = CampRoad::default();
        for s in [9.0, 42.0, 87.0, 124.0] {
            let station = road.station(s);
            for (offset, expected) in [
                (0.0, Surface::Asphalt),
                (-2.5, Surface::Asphalt),
                (-3.0, Surface::Dirt),
                (-3.7, Surface::Grass),
                (
                    station.half_lane_m + station.turnout_m + 0.25,
                    Surface::Dirt,
                ),
            ] {
                let point = station.point_at_offset(offset);
                let sample = road.sample(point.x, point.z);
                assert!((sample.station_m - s).abs() < 0.2, "{s}: {sample:?}");
                assert!((sample.offset_m - offset).abs() < 0.04, "{s}: {sample:?}");
                assert!((road.height(point.x, point.z) - point.y).abs() < 0.025);
                assert_eq!(road.surface(point.x, point.z), expected);
            }
            assert!(station.point_at_offset(-2.0).y < station.center.y);
            assert!(station.point_at_offset(2.0).y < station.center.y);
        }

        let turnout = road.station(87.0).point_at_offset(4.1);
        assert_eq!(road.surface(turnout.x, turnout.z), Surface::Asphalt);
        let before = road.station(70.0).point_at_offset(4.1);
        assert_eq!(road.surface(before.x, before.z), Surface::Grass);
        assert_eq!(road.surface(0.0, -7.0), Surface::Grass);
    }

    #[test]
    fn shared_vehicle_stays_supported_on_the_climbing_approach() {
        let road = CampRoad::default();
        let start = road.station(8.0);
        let mut vehicle = Vehicle::new(
            VehicleArchetype::VanguardMuscle,
            start.center,
            start.heading_rad,
            &road,
        );
        vehicle.occupied = true;
        let mut supported = 0;
        for _ in 0..240 {
            let input = VehicleInput {
                throttle: 0.4,
                ..Default::default()
            };
            vehicle.step_120hz(&input, &road);
            if vehicle.wheels.iter().all(|wheel| wheel.contact) {
                supported += 1;
            }
        }
        let end = road.sample(vehicle.pos.x, vehicle.pos.z);
        assert!(
            supported >= 228,
            "only {supported} ticks with four wheel contacts"
        );
        assert!(end.station_m > 13.0 && end.offset_m.abs() < 1.0, "{end:?}");
        assert_eq!(end.surface, Surface::Asphalt);
    }

    #[test]
    fn exported_distance_is_monotonic_and_ends_at_the_last_stake() {
        let road = CampRoad::default();
        let mut bytes = Vec::new();
        road.write_stations(&mut bytes).unwrap();
        let csv = String::from_utf8(bytes).unwrap();
        let mut records = csv.lines();
        assert_eq!(records.next(), Some(ROAD_STATIONS_CSV_HEADER));
        let distances: Vec<f32> = records
            .map(|row| row.split(',').next().unwrap().parse().unwrap())
            .collect();
        assert_eq!(distances.len(), road.survey.len());
        assert!(distances.windows(2).all(|pair| pair[1] > pair[0]));
        assert!((distances.last().unwrap() - road.length_m()).abs() < 0.0001);
        assert_eq!(
            road.station(road.length_m()).center,
            SURVEY[SURVEY.len() - 1]
        );
    }

    #[test]
    fn mesh_has_two_surface_groups_and_upward_indexed_triangles() {
        let road = CampRoad::default();
        let mut bytes = Vec::new();
        road.write_mesh(&mut bytes).unwrap();
        let obj = String::from_utf8(bytes).unwrap();
        let vertices: Vec<_> = obj
            .lines()
            .filter_map(|line| line.strip_prefix("v "))
            .map(|line| {
                let xyz: Vec<_> = line
                    .split_whitespace()
                    .map(|word| word.parse::<f32>().unwrap())
                    .collect();
                Vec3::new(xyz[0], xyz[1], xyz[2])
            })
            .collect();
        assert_eq!(vertices.len(), road.survey.len() * 7);
        assert!(obj.contains("g asphalt\n") && obj.contains("g shoulders\n"));

        for p in &vertices {
            assert!(p.is_finite());
            assert!((road.height(p.x, p.z) - p.y).abs() < 0.035, "{p:?}");
        }

        let faces: Vec<_> = obj
            .lines()
            .filter_map(|line| line.strip_prefix("f "))
            .collect();
        assert_eq!(faces.len(), (road.survey.len() - 1) * 12);
        for face in faces {
            let indices: Vec<_> = face
                .split_whitespace()
                .map(|word| word.parse::<usize>().unwrap())
                .collect();
            assert_eq!(indices.len(), 3);
            let [a, b, c] = [indices[0], indices[1], indices[2]].map(|i| vertices[i - 1]);
            assert!((b - a).cross(c - a).y > 0.0, "{face}");
        }
    }
}
