// SPDX-License-Identifier: MPL-2.0
//! Player-carried snow and short, mass-bearing throws in the shared Rainline drift.

use super::{Mesh, Vertex, deep_snow::Field, road};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};

const CARRY_KG: f64 = 12.0;
const SCOOP_KG: f64 = 3.0;
const THROW_KG: f64 = 0.45;
const DENSITY: f32 = 300.0;
const WALL_RADIUS_M: f32 = 0.28;
const ROAD_MARGIN_M: f32 = 1.5;
const MIN_KG: f64 = 0.00001;

#[derive(Clone, Copy)]
pub(super) enum SnowAction {
    Dig,
    Pack,
    Throw,
    Wall,
}

#[derive(Clone, Copy)]
struct Flight {
    point: Vec3,
    velocity: Vec3,
    mass_kg: f64,
    age_s: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct SnowToolReceipt {
    pub scooped_kg: f64,
    pub packed_process_kg: f64,
    pub thrown_kg: f64,
    pub landed_kg: f64,
    pub wall_kg: f64,
    pub figure_feed_kg: f64,
    pub loose_kg: f64,
    pub packed_kg: f64,
    pub flight_kg: f64,
    pub throw_count: u32,
    pub wall_placements: u32,
    pub impact_xz_m: Option<[f32; 2]>,
    pub wall_xz_m: Option<[f32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct FlightCheckpoint {
    point: [f32; 3],
    velocity: [f32; 3],
    mass_kg: f64,
    age_s: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SnowToolsCheckpoint {
    inventory: SnowToolReceipt,
    flight: Option<FlightCheckpoint>,
    wall_course: Option<[[f32; 2]; 2]>,
}

#[derive(Default)]
pub(super) struct SnowTools {
    loose_kg: f64,
    packed_kg: f64,
    flight: Option<Flight>,
    wall_course: Option<(Vec2, Vec2)>,
    receipt: SnowToolReceipt,
    hint: Option<&'static str>,
}

impl SnowTools {
    pub(crate) fn checkpoint(&self) -> SnowToolsCheckpoint {
        SnowToolsCheckpoint {
            inventory: self.receipt(),
            flight: self.flight.map(|flight| FlightCheckpoint {
                point: flight.point.to_array(),
                velocity: flight.velocity.to_array(),
                mass_kg: flight.mass_kg,
                age_s: flight.age_s,
            }),
            wall_course: self
                .wall_course
                .map(|(point, axis)| [point.to_array(), axis.to_array()]),
        }
    }

    pub(crate) fn from_checkpoint(
        checkpoint: SnowToolsCheckpoint,
        field: &Field,
    ) -> Result<Self, String> {
        let inventory = checkpoint.inventory;
        let amounts = [
            inventory.scooped_kg,
            inventory.packed_process_kg,
            inventory.thrown_kg,
            inventory.landed_kg,
            inventory.wall_kg,
            inventory.figure_feed_kg,
            inventory.loose_kg,
            inventory.packed_kg,
            inventory.flight_kg,
        ];
        if amounts.iter().any(|&kg| !kg.is_finite() || kg < 0.0) {
            return Err("Rainline snow carry contains an invalid mass".into());
        }
        let carried = inventory.loose_kg + inventory.packed_kg + inventory.flight_kg;
        let accounted = carried + inventory.wall_kg + inventory.figure_feed_kg + inventory.landed_kg;
        let drift = (accounted - inventory.scooped_kg).abs();
        if carried > CARRY_KG + MIN_KG || drift > (inventory.scooped_kg * 1e-10).max(MIN_KG) {
            return Err("Rainline snow carry does not match the scooped mass".into());
        }
        for (site, radius) in [
            (inventory.impact_xz_m, 0.15),
            (inventory.wall_xz_m, WALL_RADIUS_M + 0.26),
        ] {
            if site.is_some_and(|point| !valid_site(field, Vec2::from_array(point), radius)) {
                return Err("Rainline snow edit points outside the playable snow field".into());
            }
        }
        let flight = checkpoint.flight.map(|saved| Flight {
            point: Vec3::from_array(saved.point),
            velocity: Vec3::from_array(saved.velocity),
            mass_kg: saved.mass_kg,
            age_s: saved.age_s,
        });
        if flight.map_or(0.0, |flight| flight.mass_kg) != inventory.flight_kg
            || flight.is_some_and(|flight| {
                !flight.point.is_finite()
                    || !valid_site(field, flight.point.xz(), 0.14)
                    || !flight.velocity.is_finite()
                    || flight.velocity.length_squared() > 40.0_f32.powi(2)
                    || !(0.10..=THROW_KG).contains(&flight.mass_kg)
                    || !(0.0..3.0).contains(&flight.age_s)
            })
        {
            return Err("Rainline snowball flight is outside its saved bounds".into());
        }
        let wall_course = checkpoint
            .wall_course
            .map(|[point, axis]| (Vec2::from_array(point), Vec2::from_array(axis)));
        if wall_course.map(|(point, _)| point.to_array()) != inventory.wall_xz_m
            || wall_course.is_some_and(|(_, axis)| (axis.length_squared() - 1.0).abs() > 0.002)
            || wall_course.is_some_and(|(_, axis)| !axis.is_finite())
        {
            return Err("Rainline wall course does not match its saved placement".into());
        }
        Ok(Self {
            loose_kg: inventory.loose_kg,
            packed_kg: inventory.packed_kg,
            flight,
            wall_course,
            receipt: inventory,
            hint: None,
        })
    }

    pub(super) fn apply(
        &mut self,
        action: SnowAction,
        eye: Vec3,
        look: Vec3,
        field: &mut Field,
    ) -> bool {
        if !eye.is_finite() || !look.is_finite() {
            return false;
        }
        let aim = look.normalize_or(Vec3::Z);
        match action {
            SnowAction::Dig => self.dig(target(eye, aim, field, 1.20), field),
            SnowAction::Pack => self.pack(),
            SnowAction::Throw => self.throw_ball(eye, aim, field),
            SnowAction::Wall => self.wall(target(eye, aim, field, 1.45), aim.xz(), field),
        }
    }

    fn dig(&mut self, point: Vec2, field: &mut Field) -> bool {
        let requested = SCOOP_KG.min((CARRY_KG - self.mass_kg()).max(0.0));
        if requested <= MIN_KG {
            self.hint = Some("Snow carry is full");
            return false;
        }
        if !valid_site(field, point, 0.24) {
            self.hint = Some("Aim at the snow bank");
            return false;
        }
        let accepted = field.dig_snow(point, 0.24, requested);
        self.loose_kg += accepted;
        self.receipt.scooped_kg += accepted;
        self.hint = Some(if accepted > 0.0 {
            "Scooped snow"
        } else {
            "No snow within reach"
        });
        accepted > 0.0
    }

    fn pack(&mut self) -> bool {
        if self.loose_kg <= 0.0 {
            self.hint = Some("Dig some loose snow");
            return false;
        }
        let mass = std::mem::take(&mut self.loose_kg);
        self.packed_kg += mass;
        self.receipt.packed_process_kg += mass;
        self.hint = Some("Packed snow");
        true
    }

    fn throw_ball(&mut self, eye: Vec3, aim: Vec3, field: &Field) -> bool {
        if self.flight.is_some() {
            self.hint = Some("Snowball still in flight");
            return false;
        }
        if self.packed_kg < 0.10 {
            self.hint = Some("Pack snow before throwing");
            return false;
        }
        let mut start = eye + aim * 0.45 - Vec3::Y * 0.22;
        if !valid_site(field, start.xz(), 0.14) {
            self.hint = Some("Move onto the snow lane");
            return false;
        }
        let mass_kg = self.packed_kg.min(THROW_KG);
        start.y = start
            .y
            .max(field.surface_at(start.xz()) + ball_radius(mass_kg) + 0.035);
        self.packed_kg -= mass_kg;
        self.receipt.thrown_kg += mass_kg;
        self.receipt.throw_count += 1;
        self.flight = Some(Flight {
            point: start,
            velocity: aim * 6.6 + Vec3::Y * 1.7,
            mass_kg,
            age_s: 0.0,
        });
        self.hint = Some("Threw snowball");
        true
    }

    fn wall(&mut self, center: Vec2, heading: Vec2, field: &mut Field) -> bool {
        if self.packed_kg < 0.10 {
            self.hint = Some("Pack snow before building");
            return false;
        }
        let across = heading.normalize_or(Vec2::Y).perp();
        // Repin a following course to the existing ridge as its increasing
        // height moves the aiming ray's first contact toward the player.
        let (center, across) = self
            .wall_course
            .filter(|(last, axis)| last.distance(center) < 0.31 && axis.dot(across).abs() > 0.77)
            .unwrap_or((center, across));
        if !valid_site(field, center, WALL_RADIUS_M + 0.26) {
            self.hint = Some("Aim at a clear spot in the snow lane");
            return false;
        }
        let available = self.packed_kg.min(6.0);
        let deposited: f64 = [(-0.26, 0.28), (0.0, 0.44), (0.26, 0.28)]
            .into_iter()
            .map(|(offset, weight)| {
                field.deposit_snow(
                    center + across * offset,
                    WALL_RADIUS_M,
                    available * weight,
                    DENSITY,
                )
            })
            .sum();
        self.packed_kg = (self.packed_kg - deposited).max(0.0);
        self.receipt.wall_kg += deposited;
        if deposited > 0.0 {
            self.wall_course = Some((center, across));
            self.receipt.wall_placements += 1;
            self.receipt.wall_xz_m = Some(center.to_array());
            self.hint = Some("Added a course to the wall");
        } else {
            self.hint = Some("Choose another build spot");
        }
        deposited > 0.0
    }

    pub(super) fn step(&mut self, field: &mut Field, dt: f32) -> bool {
        if !dt.is_finite() || dt <= 0.0 {
            return false;
        }
        let Some(mut flight) = self.flight.take() else {
            return false;
        };
        let dt = dt.min(1.0 / 30.0);
        let previous = flight.point;
        flight.velocity.y -= 9.81 * dt;
        flight.point += flight.velocity * dt;
        flight.age_s += dt;
        let in_bounds = valid_site(field, flight.point.xz(), 0.16);
        let height = field.surface_at(flight.point.xz()) + ball_radius(flight.mass_kg);
        if in_bounds && flight.point.y > height && flight.age_s < 3.0 {
            self.flight = Some(flight);
            return true;
        }
        let point = if in_bounds {
            // Find the crossing on the actual heightfield instead of using
            // the horizontal position at the end of the occupied tick.
            impact_point(field, previous, flight.point, ball_radius(flight.mass_kg)).xz()
        } else {
            previous.xz()
        };
        let accepted = if valid_site(field, point, 0.15) {
            field.deposit_snow(point, 0.15, flight.mass_kg, DENSITY)
        } else {
            0.0
        };
        self.receipt.landed_kg += accepted;
        self.packed_kg += (flight.mass_kg - accepted).max(0.0);
        if accepted > 0.0 {
            self.receipt.impact_xz_m = Some(point.to_array());
        }
        self.hint = Some(if in_bounds {
            "Snowball landed"
        } else {
            "Snowball settled at the bank edge"
        });
        true
    }

    pub(super) fn packed_kg(&self) -> f64 {
        self.packed_kg
    }

    pub(super) fn consume_packed(&mut self, kg: f64) {
        if kg.is_finite() {
            let accepted = kg.clamp(0.0, self.packed_kg);
            self.packed_kg -= accepted;
            self.receipt.figure_feed_kg += accepted;
            if accepted > 0.0 {
                self.hint = Some("Added packed snow to the figure");
            }
        }
    }

    pub(super) fn mass_kg(&self) -> f64 {
        self.loose_kg + self.packed_kg + self.flight.map_or(0.0, |flight| flight.mass_kg)
    }

    pub(super) fn receipt(&self) -> SnowToolReceipt {
        SnowToolReceipt {
            loose_kg: self.loose_kg,
            packed_kg: self.packed_kg,
            flight_kg: self.flight.map_or(0.0, |flight| flight.mass_kg),
            ..self.receipt
        }
    }

    pub(super) fn status(&self) -> String {
        if let Some(hint) = self.hint {
            format!(
                "Loose {:.1} kg · Packed {:.1} kg · {hint}",
                self.loose_kg, self.packed_kg,
            )
        } else {
            format!(
                "Loose {:.1} kg · Packed {:.1} kg",
                self.loose_kg, self.packed_kg
            )
        }
    }

    pub(super) fn append(&self, mesh: &mut Mesh) {
        if let Some(flight) = self.flight {
            add_ball(mesh, flight.point, ball_radius(flight.mass_kg));
        }
    }
}

fn valid_site(field: &Field, point: Vec2, radius: f32) -> bool {
    field.contains(point) && road::clears_causeway(point, ROAD_MARGIN_M + radius)
}

fn target(eye: Vec3, aim: Vec3, field: &Field, fallback_m: f32) -> Vec2 {
    let fallback = eye.xz() + aim.xz().normalize_or(Vec2::Y) * fallback_m;
    for step in 4..=21 {
        let sample = eye + aim * (step as f32 * 0.12);
        if field.contains(sample.xz()) && sample.y <= field.surface_at(sample.xz()) {
            return sample.xz();
        }
    }
    fallback
}

fn impact_point(field: &Field, mut above: Vec3, mut below: Vec3, radius: f32) -> Vec3 {
    for _ in 0..5 {
        let middle = (above + below) * 0.5;
        if middle.y <= field.surface_at(middle.xz()) + radius {
            below = middle;
        } else {
            above = middle;
        }
    }
    below
}

fn ball_radius(mass_kg: f64) -> f32 {
    (3.0 * mass_kg / (4.0 * std::f64::consts::PI * f64::from(DENSITY))).cbrt() as f32
}

fn add_ball(mesh: &mut Mesh, center: Vec3, radius: f32) {
    const LAT: usize = 6;
    const LON: usize = 10;
    const COLOR: [f32; 3] = [0.048, 0.014, 0.007];
    let base = mesh.vertices.len() as u32;
    mesh.vertices
        .push(Vertex::new(center + Vec3::Y * radius, Vec3::Y, COLOR, 73));
    for lat in 1..LAT {
        let phi = std::f32::consts::PI * lat as f32 / LAT as f32;
        for lon in 0..LON {
            let theta = std::f32::consts::TAU * lon as f32 / LON as f32;
            let n = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            mesh.vertices
                .push(Vertex::new(center + n * radius, n, COLOR, 73));
        }
    }
    let bottom = mesh.vertices.len() as u32;
    mesh.vertices
        .push(Vertex::new(center - Vec3::Y * radius, -Vec3::Y, COLOR, 73));
    for lon in 0..LON {
        let next = (lon + 1) % LON;
        mesh.indices
            .extend([base, base + 1 + next as u32, base + 1 + lon as u32]);
        for lat in 0..LAT - 2 {
            let index = |lat, lon| base + 1 + (lat * LON + lon) as u32;
            let (a, b) = (index(lat, lon), index(lat, next));
            let (c, d) = (index(lat + 1, lon), index(lat + 1, next));
            mesh.indices.extend([a, d, c, a, b, d]);
        }
        let ring = base + 1 + ((LAT - 2) * LON) as u32;
        mesh.indices
            .extend([bottom, ring + lon as u32, ring + next as u32]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{deep_snow::Lane, snowman_play::SnowmanPlay};

    #[test]
    fn scoop_pack_wall_and_ball_close_the_shared_field() {
        let lane = Lane::new().unwrap();
        let mut field = Field::new(lane);
        let before = field.mass_kg();
        let mut tools = SnowTools::default();
        let berm = lane.point(5.0, 0.55);
        let wall = lane.point(4.2, -0.95);
        let old_wall_y = field.surface_at(wall);
        let donor_added_kg = field.deposit_snow(berm, 0.28, 4.0, 225.0);
        let berm_before_scoop = field.surface_at(berm);

        for _ in 0..3 {
            assert!(tools.dig(berm, &mut field));
        }
        assert!(field.surface_at(berm) < berm_before_scoop);
        assert!(tools.pack());
        assert!(tools.wall(wall, lane.forward, &mut field));
        assert!(field.surface_at(wall) > old_wall_y + 0.015);

        let throw_from = lane.point(1.8, 0.0);
        let eye = Vec3::new(
            throw_from.x,
            field.surface_at(throw_from) + 1.65,
            throw_from.y,
        );
        let velocity_aim = Vec3::new(lane.forward.x, -0.22, lane.forward.y).normalize();
        assert!(tools.throw_ball(eye, velocity_aim, &field));
        let mut mesh = Mesh::default();
        tools.append(&mut mesh);
        mesh.validate().unwrap();
        for _ in 0..480 {
            tools.step(&mut field, 1.0 / 120.0);
        }
        let receipt = tools.receipt();
        assert_eq!(receipt.throw_count, 1);
        assert_eq!(receipt.wall_placements, 1);
        assert_eq!(receipt.flight_kg, 0.0);
        let impact = Vec2::from_array(receipt.impact_xz_m.unwrap());
        assert!(impact.distance(throw_from) > 1.0);
        assert!(receipt.landed_kg > 0.4);
        assert!((field.mass_kg() + tools.mass_kg() - before - donor_added_kg).abs() < 0.01);

        let mut snowman = SnowmanPlay::default();
        let eye = lane.point(3.0, 0.10);
        let used = snowman.feed_packed(eye, lane.forward, tools.packed_kg(), &field);
        assert!(used >= 0.85);
        tools.consume_packed(used);
        assert_eq!(snowman.mass_kg(), used);
        assert!(
            (field.mass_kg() + tools.mass_kg() + snowman.mass_kg() - before - donor_added_kg).abs()
                < 0.01
        );
    }
}
