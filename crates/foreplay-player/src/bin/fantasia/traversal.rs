// SPDX-License-Identifier: MPL-2.0
//! Fixed-tick canopy traversal. Course anchors are shared by gameplay and the scene cook.
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::avatar::Polar;
use std::f32::consts::TAU;

pub const TICK_SECONDS: f32 = 1.0 / 120.0;
pub const PLAYER_RADIUS: f32 = 0.27;
pub const PLAYER_HEIGHT: f32 = 1.48;
pub const STEP_HEIGHT: f32 = 0.20;
const GRAVITY: f32 = 14.0;
const CAPTURE_REACH: f32 = 0.67;
const CANOPY_RECOVERY_HEIGHT: f32 = 2.0;
const BOUGH_SAMPLES: usize = 26;
// Seed-0 arrival bend and length measured from the original Boughward planner.
const ARRIVAL_BEND_RATIO: f32 = 11.26 / 125.68;

#[derive(Clone, Copy, Debug)]
pub struct Solid {
    pub min: Vec3,
    pub max: Vec3,
}

impl Solid {
    fn contains_xz(self, feet: Vec3) -> bool {
        feet.x >= self.min.x && feet.x <= self.max.x && feet.z >= self.min.z && feet.z <= self.max.z
    }

    fn expanded_for_feet(self, up: Vec3) -> Self {
        let low = up * PLAYER_RADIUS;
        let high = up * (PLAYER_HEIGHT - PLAYER_RADIUS);
        let radius = Vec3::splat(PLAYER_RADIUS);
        Self {
            min: self.min - low.max(high) - radius,
            max: self.max - low.min(high) + radius,
        }
    }

    fn entry_time(self, from: Vec3, to: Vec3) -> Option<f32> {
        let delta = to - from;
        let mut near: f32 = 0.0;
        let mut far: f32 = 1.0;
        for axis in 0..3 {
            if delta[axis].abs() < 1e-6 {
                if from[axis] <= self.min[axis] || from[axis] >= self.max[axis] {
                    return None;
                }
                continue;
            }
            let a = (self.min[axis] - from[axis]) / delta[axis];
            let b = (self.max[axis] - from[axis]) / delta[axis];
            near = near.max(a.min(b));
            far = far.min(a.max(b));
            if near >= far {
                return None;
            }
        }
        Some(near)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct House {
    pub center: Vec3,
    pub half_width: f32,
    pub half_depth: f32,
    pub wall_height: f32,
    pub door_side: f32,
    pub door_half_width: f32,
}

impl House {
    pub fn contains_floor(self, feet: Vec3) -> bool {
        let local = feet - self.center;
        (local.x / self.half_width).powi(2) + (local.z / self.half_depth).powi(2) <= 1.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Windway {
    pub center: Vec3,
    pub normal: Vec3,
    pub radius: f32,
}

impl Windway {
    fn crossed(self, from: Vec3, to: Vec3) -> bool {
        let previous = (from - self.center).dot(self.normal);
        let current = (to - self.center).dot(self.normal);
        if previous >= 0.0 || current < 0.0 {
            return false;
        }
        let point = from.lerp(to, -previous / (current - previous));
        point.distance_squared(self.center) <= self.radius * self.radius
    }
}

#[derive(Clone, Debug)]
pub struct Rail {
    points: Vec<Vec3>,
    distances: Vec<f32>,
    radial: Vec<Vec3>,
    pub radius: f32,
}

#[derive(Clone, Copy)]
struct RailFrame {
    feet: Vec3,
    tangent: Vec3,
    up: Vec3,
}

impl Rail {
    fn boughward(start: Vec3, end: Vec3, radius: f32) -> Self {
        let mut points = Vec::with_capacity(129);
        let mut radial = Vec::with_capacity(129);
        let mut distances = Vec::with_capacity(129);
        for index in 0..=128 {
            let t = index as f32 / 128.0;
            let curl = ((t - 0.13) / 0.73).clamp(0.0, 1.0);
            let (sin, cos) = (curl * TAU).sin_cos();
            let envelope = (std::f32::consts::PI * curl).sin().max(0.0).sqrt();
            let point = Vec3::new(
                start.x + sin * 2.25 * envelope,
                start.y + (end.y - start.y) * t + (cos - 1.0) * 1.5 * envelope,
                start.z + (end.z - start.z) * t,
            );
            let next_distance = points.last().map_or(0.0, |previous: &Vec3| {
                distances.last().copied().unwrap_or(0.0) + previous.distance(point)
            });
            points.push(point);
            radial.push(Vec3::new(sin, cos, 0.0));
            distances.push(next_distance);
        }
        Self {
            points,
            distances,
            radial,
            radius,
        }
    }

    pub fn points(&self) -> &[Vec3] {
        &self.points
    }

    pub fn length(&self) -> f32 {
        *self.distances.last().expect("cooked vine has samples")
    }

    fn segment_frame(&self, segment: usize, t: f32) -> RailFrame {
        let before = segment.saturating_sub(1);
        let after = (segment + 2).min(self.points.len() - 1);
        // Centered tangents avoid a pose snap at each polyline sample.
        let tangent = (self.points[segment + 1] - self.points[before])
            .normalize()
            .lerp((self.points[after] - self.points[segment]).normalize(), t)
            .normalize();
        let up = self.radial[segment].lerp(self.radial[segment + 1], t);
        let up = (up - tangent * tangent.dot(up)).normalize();
        RailFrame {
            feet: self.points[segment].lerp(self.points[segment + 1], t)
                + up * (self.radius + 0.04),
            tangent,
            up,
        }
    }

    fn frame(&self, distance: f32) -> RailFrame {
        let distance = distance.clamp(0.0, self.length());
        let segment = self
            .distances
            .partition_point(|&point| point <= distance)
            .saturating_sub(1)
            .min(self.points.len() - 2);
        let t = (distance - self.distances[segment])
            / (self.distances[segment + 1] - self.distances[segment]);
        self.segment_frame(segment, t)
    }

    fn catch(&self, from: Vec3, to: Vec3, assisted: bool) -> Option<(f32, RailFrame)> {
        let reach = if assisted { 2.65 } else { CAPTURE_REACH };
        let first = self
            .points
            .partition_point(|p| p.z < from.z.min(to.z) - reach - 0.3)
            .saturating_sub(1);
        let mut best: Option<(f32, f32, RailFrame)> = None;
        for segment in first..self.points.len() - 1 {
            if self.points[segment].z > from.z.max(to.z) + reach + 0.3 {
                break;
            }
            let rail_start = self.segment_frame(segment, 0.0);
            let rail_end = self.segment_frame(segment, 1.0);
            let edge = rail_end.feet - rail_start.feet;
            let up = self.segment_frame(segment, 0.5).up;
            let offset = from - rail_start.feet;
            let start_height = offset.dot(up);
            let end_height = (to - rail_start.feet).dot(up);
            let time = if assisted {
                0.0
            } else if up.y < 0.25 || start_height < -0.05 || end_height > 0.05 {
                continue;
            } else if start_height - end_height > 1e-5 {
                (start_height / (start_height - end_height)).clamp(0.0, 1.0)
            } else {
                continue;
            };
            let swept = from.lerp(to, time);
            let along =
                ((swept - rail_start.feet).dot(edge) / edge.length_squared()).clamp(0.0, 1.0);
            let frame = self.segment_frame(segment, along);
            let error = frame.feet.distance_squared(swept);
            if error > reach * reach {
                continue;
            }
            let score = time * 0.10 + error;
            if best.is_none_or(|(previous, _, _)| score < previous) {
                let distance = self.distances[segment]
                    + (self.distances[segment + 1] - self.distances[segment]) * along;
                best = Some((score, distance, frame));
            }
        }
        best.map(|(_, distance, frame)| (distance, frame))
    }
}

/// Authored controls shared by the scene recipe and the fallback course.
#[derive(Clone, Copy, Debug)]
pub struct RouteGeometry {
    pub origin: Vec3,
    pub branch_radius: f32,
    pub windway_radius: f32,
    pub windway_runout: f32,
    pub vine_radius: f32,
    pub vine_span: f32,
}

impl Default for RouteGeometry {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            branch_radius: 1.6,
            windway_radius: 3.6,
            windway_runout: 9.0,
            vine_radius: 0.22,
            vine_span: 27.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Course {
    pub origin: Vec3,
    pub houses: [House; 2],
    pub branch_start: Vec3,
    pub branch_end: Vec3,
    pub branch_radius: f32,
    branch_centers: [Vec3; BOUGH_SAMPLES],
    pub windway: Windway,
    pub rail: Rail,
    pub solids: Vec<Solid>,
    pub platforms: Vec<Solid>,
}

impl Course {
    pub fn boughward() -> Self {
        Self::from_geometry(RouteGeometry::default())
    }

    pub fn from_geometry(geometry: RouteGeometry) -> Self {
        let house = |center, door_side| House {
            center,
            half_width: 4.0,
            half_depth: 5.0,
            wall_height: 4.0,
            door_side,
            door_half_width: 1.1,
        };
        let origin = geometry.origin;
        let windway_z = 25.0 + geometry.windway_runout;
        let vine_start_z = windway_z + 10.0;
        let vine_end_z = vine_start_z + geometry.vine_span;
        let finish_z = vine_end_z + 9.0;
        // Vary the thickness while retaining the walkable crown near the porch.
        let branch_lowering = RouteGeometry::default().branch_radius - geometry.branch_radius;
        let branch_start = origin + Vec3::new(0.0, 16.4 + branch_lowering, 7.5);
        let branch_end = origin + Vec3::new(0.0, 20.0 + branch_lowering, 25.0);
        let bend = branch_start.distance(branch_end) * ARRIVAL_BEND_RATIO;
        let branch_centers = std::array::from_fn(|index| {
            if index == 0 {
                return branch_start;
            }
            if index == BOUGH_SAMPLES - 1 {
                return branch_end;
            }
            let t = index as f32 / (BOUGH_SAMPLES - 1) as f32;
            let sag = (std::f32::consts::PI * t).sin().powi(2);
            branch_start.lerp(branch_end, t) + Vec3::X * (bend * sag)
        });
        Self {
            origin,
            houses: [
                house(origin + Vec3::new(0.0, 18.0, 0.0), 1.0),
                house(origin + Vec3::new(0.0, 16.0, finish_z), -1.0),
            ],
            branch_start,
            branch_end,
            branch_radius: geometry.branch_radius,
            branch_centers,
            windway: Windway {
                center: origin + Vec3::new(0.0, 23.7, windway_z),
                normal: Vec3::Z,
                radius: geometry.windway_radius,
            },
            rail: Rail::boughward(
                origin + Vec3::new(0.0, 18.5, vine_start_z),
                origin + Vec3::new(0.0, 16.28, vine_end_z),
                geometry.vine_radius,
            ),
            solids: Vec::new(),
            platforms: vec![
                Solid {
                    min: origin + Vec3::new(-2.0, 18.0, 5.0),
                    max: origin + Vec3::new(2.0, 18.0, 9.0),
                },
                Solid {
                    min: origin + Vec3::new(-3.0, 16.0, finish_z - 14.0),
                    max: origin + Vec3::new(3.0, 16.0, finish_z - 5.0),
                },
            ],
        }
    }

    pub fn branch_centers(&self) -> &[Vec3; BOUGH_SAMPLES] {
        &self.branch_centers
    }

    pub fn branch_center(&self, progress: f32) -> Vec3 {
        let sample = progress.clamp(0.0, 1.0) * (BOUGH_SAMPLES - 1) as f32;
        let index = (sample as usize).min(BOUGH_SAMPLES - 2);
        self.branch_centers[index].lerp(self.branch_centers[index + 1], sample - index as f32)
    }

    fn sweep(&self, from: Vec3, to: Vec3, up: Vec3) -> f32 {
        self.solids
            .iter()
            .filter_map(|solid| solid.expanded_for_feet(up).entry_time(from, to))
            .fold(1.0, f32::min)
    }

    fn floor(&self, from: Vec3, to: Vec3, step: f32) -> Option<f32> {
        self.houses
            .iter()
            .filter(|house| house.contains_floor(to))
            .map(|house| house.center.y)
            .chain(
                self.platforms
                    .iter()
                    .chain(&self.solids)
                    .filter(|slab| slab.contains_xz(to))
                    .map(|slab| slab.max.y),
            )
            .filter(|&top| top <= from.y + step && top >= to.y - step)
            .max_by(f32::total_cmp)
    }

    fn branch(&self, query: Vec3, reach: f32, minimum_up: f32) -> Option<(Vec3, Vec3)> {
        let clearance = self.branch_radius + reach;
        if !(self.branch_start.z - clearance..=self.branch_end.z + clearance).contains(&query.z) {
            return None;
        }
        let (span, t, center, distance_sq) = self
            .branch_centers
            .windows(2)
            .enumerate()
            .map(|(span, pair)| {
                let axis = pair[1] - pair[0];
                let t = (query - pair[0]).dot(axis) / axis.length_squared();
                let center = pair[0] + axis * t.clamp(0.0, 1.0);
                (span, t, center, query.distance_squared(center))
            })
            .min_by(|left, right| left.3.total_cmp(&right.3))?;
        if (span == 0 && t < 0.0) || (span == BOUGH_SAMPLES - 2 && t > 1.0) {
            return None;
        }
        let offset = query - center;
        let distance = distance_sq.sqrt();
        if (distance - self.branch_radius).abs() > reach || distance < 0.1 {
            return None;
        }
        let up = offset / distance;
        (up.y >= minimum_up).then_some((center + up * self.branch_radius, up))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    pub move_axis: Vec2,
    pub look_yaw: f32,
    pub look_pitch: f32,
    pub flight: bool,
    pub jump: bool,
    pub ascend: bool,
    pub descend: bool,
    pub glide: bool,
    pub boost: bool,
    pub brake: bool,
    pub grab: bool,
    pub reset: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Walking,
    Branch,
    Airborne,
    Flight,
    Glide,
    Grind,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Progress {
    pub branch_walked: bool,
    pub windway_crossed: bool,
    pub rail_catches: u32,
    pub route_rail_caught: bool,
    pub grind_distance: f32,
    pub rail_finished: bool,
    pub reached_house: bool,
    pub resets: u32,
}

#[derive(Clone, Debug)]
pub struct Player {
    pub feet: Vec3,
    pub velocity: Vec3,
    pub up: Vec3,
    pub heading: Vec3,
    pub mode: Mode,
    pub progress: Progress,
    pub carve_charge: f32,
    distance_on_rail: f32,
    route_rail_start: Option<f32>,
    rail_speed: f32,
    rail_direction: f32,
    rail_cooldown: f32,
    carve_boost_time: f32,
    branch_cooldown: f32,
    grab_blocked: bool,
    grind_offset: Vec3,
    grind_blend_time: f32,
}

impl Player {
    pub fn new(course: &Course) -> Self {
        Self {
            feet: course.houses[0].center - Vec3::Z * 2.0,
            velocity: Vec3::ZERO,
            up: Vec3::Y,
            heading: Vec3::Z,
            mode: Mode::Walking,
            progress: Progress::default(),
            carve_charge: 0.0,
            distance_on_rail: 0.0,
            route_rail_start: None,
            rail_speed: 0.0,
            rail_direction: 1.0,
            rail_cooldown: 0.0,
            carve_boost_time: 0.0,
            branch_cooldown: 0.0,
            grab_blocked: false,
            grind_offset: Vec3::ZERO,
            grind_blend_time: 0.0,
        }
    }

    pub fn tick(&mut self, course: &Course, input: Input) {
        // The forest floor is presentation geometry in this canopy chapter.
        // Recover above it so an unsuccessful landing cannot fly through it.
        if input.reset
            || self.feet.y < course.origin.y + CANOPY_RECOVERY_HEIGHT
            || !self.feet.is_finite()
        {
            let resets = self.progress.resets.saturating_add(1);
            *self = Self::new(course);
            self.progress.resets = resets;
            return;
        }
        let dt = TICK_SECONDS;
        self.rail_cooldown = (self.rail_cooldown - dt).max(0.0);
        self.carve_boost_time = (self.carve_boost_time - dt).max(0.0);
        self.branch_cooldown = (self.branch_cooldown - dt).max(0.0);
        if !input.grab {
            self.grab_blocked = false;
        }
        let (yaw_sin, yaw_cos) = input.look_yaw.sin_cos();
        let forward = Vec3::new(yaw_sin, 0.0, yaw_cos);
        let pitch = input.look_pitch.clamp(-1.3, 1.3);
        let motion = input.move_axis.clamp_length_max(1.0);
        let from = self.feet;
        if self.mode == Mode::Grind {
            self.tick_rail(course, input);
        } else {
            self.heading = forward;
            if input.flight {
                self.mode = match self.mode {
                    Mode::Flight | Mode::Glide => Mode::Airborne,
                    Mode::Walking | Mode::Branch => {
                        self.velocity += self.up * 2.8;
                        self.branch_cooldown = 0.35;
                        Mode::Flight
                    }
                    Mode::Airborne => Mode::Flight,
                    Mode::Grind => unreachable!(),
                };
            } else if input.jump && self.mode == Mode::Airborne {
                // A second jump press opens the wings without discarding a launch or fall.
                self.mode = Mode::Flight;
            }
            match self.mode {
                Mode::Walking | Mode::Branch => self.tick_ground(course, input, forward, motion),
                _ => self.tick_air(course, input, forward, pitch, motion),
            }
        }
        self.progress.branch_walked |= self.mode == Mode::Branch;
        if !self.progress.windway_crossed
            && matches!(self.mode, Mode::Flight | Mode::Glide)
            && course
                .windway
                .crossed(from + self.up * 0.85, self.feet + self.up * 0.85)
        {
            self.progress.windway_crossed = self.progress.branch_walked;
            self.velocity += course.windway.normal * 5.0;
        }
        let house = course.houses[1];
        if self.progress.windway_crossed
            && self.progress.rail_finished
            && self.mode == Mode::Walking
            && house.contains_floor(self.feet)
            && self.feet.z > house.center.z - house.half_depth + 0.8
            && (self.feet.y - house.center.y).abs() < 0.35
        {
            self.progress.reached_house = true;
        }
    }

    fn tick_ground(&mut self, course: &Course, input: Input, forward: Vec3, motion: Vec2) {
        let dt = TICK_SECONDS;
        let tangent = (forward - self.up * forward.dot(self.up)).normalize_or_zero();
        let right = self.up.cross(tangent).normalize_or_zero();
        let speed = if input.boost { 8.5 } else { 5.0 };
        let target = (tangent * motion.y + right * motion.x) * speed;
        self.heading = tangent;
        self.velocity = self.velocity.lerp(target, 1.0 - (-13.0 * dt).exp());
        if input.jump {
            self.velocity += self.up * 5.7;
            self.mode = Mode::Airborne;
            self.branch_cooldown = 0.35;
            return;
        }
        let from = self.feet;
        let mut to = self.move_with_collision(course);
        if self.mode == Mode::Walking
            && let Some(y) = course.floor(from, to, STEP_HEIGHT)
        {
            to.y = y;
            self.feet = to;
            self.up = Vec3::Y;
            return;
        }
        let min_up = if self.mode == Mode::Branch {
            -1.0
        } else {
            0.55
        };
        if let Some((point, up)) = course.branch(to, 0.75, min_up)
            && course.sweep(to, point, up) >= 0.999
        {
            self.mode = Mode::Branch;
            // Velocities remain tangent to the bark as its surface frame rolls around the trunk.
            self.feet = point;
            self.velocity = (point - from) / dt;
            self.up = up;
        } else if let Some(y) = course.floor(from, to, 0.28) {
            to.y = y;
            self.mode = Mode::Walking;
            self.feet = to;
            self.velocity.y = 0.0;
            self.up = Vec3::Y;
        } else {
            self.feet = to;
            self.mode = Mode::Airborne;
        }
    }

    fn tick_air(&mut self, course: &Course, input: Input, forward: Vec3, pitch: f32, motion: Vec2) {
        let dt = TICK_SECONDS;
        if matches!(self.mode, Mode::Flight | Mode::Glide) {
            self.mode = if input.glide {
                Mode::Glide
            } else {
                Mode::Flight
            };
        }
        let right = Vec3::Y.cross(forward);
        let horizontal_input = forward * motion.y + right * motion.x;
        match self.mode {
            Mode::Flight => {
                let speed = if input.boost { 23.0 } else { 14.0 };
                let speed = if input.brake { speed * 0.24 } else { speed };
                let rise = if input.ascend { 1.0 } else { 0.0 };
                let fall = if input.descend { 1.0 } else { 0.0 };
                let altitude_rate = if rise != fall {
                    rise * 6.5 - fall * 5.4
                } else {
                    pitch.sin() * motion.y * speed * 0.60
                };
                let target = horizontal_input * speed + Vec3::Y * altitude_rate;
                let responsiveness = if input.brake { 9.0 } else { 4.0 };
                self.velocity = self
                    .velocity
                    .lerp(target, 1.0 - (-responsiveness * dt).exp());
            }
            Mode::Glide => {
                self.velocity =
                    glide_velocity(self.velocity, forward, right, pitch, motion.x, input.brake);
            }
            Mode::Airborne => {
                self.velocity += (horizontal_input * 4.0 - Vec3::Y * GRAVITY) * dt;
                let drag = if input.brake { 3.0 } else { 0.55 };
                self.velocity.x *= 1.0 - drag * dt;
                self.velocity.z *= 1.0 - drag * dt;
            }
            _ => unreachable!(),
        }
        self.up = self
            .up
            .lerp(Vec3::Y, 1.0 - (-7.0 * dt).exp())
            .normalize_or_zero();
        let from = self.feet;
        let to = self.move_with_collision(course);
        let assisted = input.grab && !self.grab_blocked;
        if self.rail_cooldown == 0.0
            && (self.velocity.y < -0.12 || assisted)
            && let Some((along, frame)) = course.rail.catch(from, to, assisted)
            && course.sweep(from, frame.feet, frame.up) >= 0.999
        {
            let projection = self.velocity.dot(frame.tangent);
            self.rail_direction = if projection.abs() > 1.0 {
                projection.signum()
            } else if forward.dot(frame.tangent) < 0.0 {
                -1.0
            } else {
                1.0
            };
            self.rail_speed = projection
                .abs()
                .max(self.velocity.length() * 0.70)
                .clamp(8.0, 24.0);
            self.distance_on_rail = along;
            self.route_rail_start = self.progress.windway_crossed.then_some(along);
            self.mode = Mode::Grind;
            self.grind_offset = from - frame.feet;
            self.grind_blend_time = if assisted { 0.20 } else { 0.09 };
            self.carve_charge = 0.0;
            self.carve_boost_time = 0.0;
            self.progress.rail_catches += 1;
            self.progress.route_rail_caught |= self.route_rail_start.is_some();
            return;
        }
        if self.velocity.y <= 0.0
            && let Some(y) = course.floor(from, to, 0.075)
        {
            if to.y <= y {
                self.feet = Vec3::new(to.x, y, to.z);
                self.velocity.y = 0.0;
                self.velocity = self.velocity.clamp_length_max(7.0);
                self.mode = Mode::Walking;
                self.up = Vec3::Y;
                return;
            }
        }
        if self.branch_cooldown == 0.0
            && (self.velocity.y <= 0.0 || assisted)
            && let Some((point, up)) = course.branch(
                to,
                if assisted { 0.65 } else { 0.20 },
                if assisted { -1.0 } else { 0.50 },
            )
            && course.sweep(from, point, up) >= 0.999
        {
            self.feet = point;
            self.mode = Mode::Branch;
            self.up = up;
            self.velocity = (self.velocity - up * self.velocity.dot(up)).clamp_length_max(8.0);
            return;
        }
        self.feet = to;
    }

    fn tick_rail(&mut self, course: &Course, input: Input) {
        let dt = TICK_SECONDS;
        let current = course.rail.frame(self.distance_on_rail);
        if input.move_axis.x.abs() > 0.2 {
            self.carve_charge = (self.carve_charge + dt).min(2.4);
        } else {
            self.release_carve();
        }
        if input.jump || input.flight {
            self.leave_rail(current, if input.jump { 5.0 } else { 2.0 }, input.flight);
            return;
        }
        let slope = current.tangent.y * self.rail_direction;
        let motor = if input.boost { 9.0 } else { 3.0 };
        let braking = if input.brake { 18.0 } else { 0.40 };
        let speed_cap = if self.carve_boost_time > 0.0 {
            31.0
        } else {
            26.0
        };
        self.rail_speed = (self.rail_speed + (motor - braking - GRAVITY * slope) * dt)
            .clamp(if input.brake { 2.0 } else { 7.0 }, speed_cap);
        let length = course.rail.length();
        let next_distance =
            (self.distance_on_rail + self.rail_speed * self.rail_direction * dt).clamp(0.0, length);
        let next = course.rail.frame(next_distance);
        let next_feet = next.feet + self.grind_offset;
        if course.sweep(self.feet, next_feet, next.up) < 0.999 {
            self.leave_rail(current, 1.2, false);
            return;
        }
        let decay = if self.grind_blend_time > 0.0 {
            16.0
        } else {
            25.0
        };
        self.grind_offset *= (-decay * dt).exp();
        self.grind_blend_time = (self.grind_blend_time - dt).max(0.0);
        if self.grind_blend_time == 0.0 && self.grind_offset.length_squared() < 0.0009 {
            self.grind_offset = Vec3::ZERO;
        }
        self.feet = next_feet;
        self.up = next.up;
        self.heading = next.tangent * self.rail_direction;
        self.velocity = self.heading * self.rail_speed;
        self.progress.grind_distance += (next_distance - self.distance_on_rail).abs();
        self.distance_on_rail = next_distance;
        if next_distance <= 0.0 || next_distance >= length {
            self.progress.rail_finished |= next_distance >= length
                && self
                    .route_rail_start
                    .is_some_and(|start| next_distance - start > length * 0.65);
            self.leave_rail(next, 1.65, false);
        }
    }

    fn release_carve(&mut self) {
        let boost = if self.carve_charge >= 2.4 {
            8.0
        } else if self.carve_charge >= 1.4 {
            5.0
        } else if self.carve_charge >= 0.6 {
            2.5
        } else {
            0.0
        };
        self.rail_speed = (self.rail_speed + boost).min(31.0);
        if boost > 0.0 {
            self.carve_boost_time = 0.55;
        }
        self.carve_charge = 0.0;
    }

    fn leave_rail(&mut self, frame: RailFrame, pop: f32, flight: bool) {
        self.release_carve();
        self.velocity = frame.tangent * self.rail_direction * self.rail_speed + frame.up * pop;
        self.mode = if flight { Mode::Flight } else { Mode::Airborne };
        self.route_rail_start = None;
        self.rail_cooldown = 0.36;
        self.branch_cooldown = 0.24;
        self.grab_blocked = true;
    }

    fn move_with_collision(&mut self, course: &Course) -> Vec3 {
        let mut at = self.feet;
        let delta = self.velocity * TICK_SECONDS;
        // Fixed order keeps corner slides stable and collision response replayable.
        for axis in [1, 0, 2] {
            let mut destination = at;
            destination[axis] += delta[axis];
            let allowed = course.sweep(at, destination, self.up);
            if allowed < 1.0 {
                let padding = 0.001 / delta[axis].abs().max(0.001);
                at[axis] += delta[axis] * (allowed - padding).max(0.0);
                self.velocity[axis] = 0.0;
            } else {
                at = destination;
            }
        }
        at
    }
}

fn glide_velocity(
    velocity: Vec3,
    forward: Vec3,
    right: Vec3,
    pitch: f32,
    bank: f32,
    brake: bool,
) -> Vec3 {
    let dt = TICK_SECONDS;
    let speed = velocity.length();
    if speed < 3.0 {
        return velocity - Vec3::Y * GRAVITY * dt;
    }
    let horizontal = Vec3::new(velocity.x, 0.0, velocity.z);
    let requested = (forward + right * bank * 0.45).normalize();
    let direction = horizontal
        .normalize_or_zero()
        .lerp(requested, 1.6 * dt)
        .normalize_or_zero();
    let polar = Polar::default();
    let gamma = (velocity.y / speed).asin();
    let target_gamma = (pitch * 0.72 - 0.18).clamp(-0.80, 0.45);
    let aoa = (polar.best_aoa() + (target_gamma - gamma) * 0.55)
        .clamp(polar.zero_lift_aoa, polar.stall_aoa);
    // The polar comes from the shared Foreplay flight model. Fairy wing loading
    // is lighter than a human wingsuit, so the same curve remains useful at porch speeds.
    let lift_turn = 0.115 * speed * polar.cl(aoa);
    let gravity_turn = GRAVITY * gamma.cos() / speed;
    let slope = (gamma + (lift_turn - gravity_turn).clamp(-2.5, 1.9) * dt).clamp(-1.45, 0.72);
    let drag = 0.042 * speed * speed * polar.cd(aoa) + if brake { 5.0 } else { 0.0 };
    let speed = (speed - (GRAVITY * gamma.sin() + drag) * dt).clamp(0.0, 30.0);
    (direction * slope.cos() + Vec3::Y * slope.sin()) * speed
}

/// Play the Boughward loop through fixed-step input, using ordinary movement and grab controls.
/// The replay deliberately follows live checkpoints so a missed contact cannot skip a stage.
#[cfg(test)]
#[cfg(test)]
pub fn route_replay(course: &Course) -> Result<Player, String> {
    route_replay_with(course, |_, _| {})
}

/// Run the same live-input replay while exposing each completed tick for receipts and captures.
pub fn route_replay_with(
    course: &Course,
    mut visit: impl FnMut(&Player, Input),
) -> Result<Player, String> {
    let mut player = Player::new(course);
    let mut left_branch = false;
    let rail_start = course.rail.points()[0];
    let bough_run = course.branch_end.z - course.branch_start.z;
    let steer = |feet: Vec3, target: Vec3| {
        let delta = target - feet;
        delta.x.atan2(delta.z.max(0.5))
    };
    for _ in 0..(120 * 28) {
        let mut input = Input {
            move_axis: Vec2::Y,
            ..Input::default()
        };
        if player.mode == Mode::Branch && !left_branch && player.feet.z >= course.branch_end.z - 4.5
        {
            input.flight = true;
            left_branch = true;
        }
        if !left_branch && player.feet.z >= course.branch_start.z - 0.5 {
            let look_ahead = (player.feet.z - course.branch_start.z + 1.5) / bough_run;
            input.look_yaw = steer(player.feet, course.branch_center(look_ahead));
        } else if left_branch && !player.progress.windway_crossed {
            input.look_yaw = steer(player.feet, course.windway.center);
            let target = course.windway.center.y - 0.85;
            input.ascend = player.feet.y < target - 0.35;
            input.descend = player.feet.y > target + 0.45;
            input.glide = player.feet.z > course.windway.center.z - 4.0;
        } else if player.progress.windway_crossed && player.progress.rail_catches == 0 {
            input.look_yaw = steer(player.feet, rail_start);
            input.brake = true;
            input.descend = player.feet.y > rail_start.y + 0.38;
            input.grab = true;
        } else if player.mode == Mode::Grind {
            input.move_axis = Vec2::ZERO;
        }
        player.tick(course, input);
        visit(&player, input);
        if player.progress.reached_house {
            return Ok(player);
        }
        if player.progress.resets > 0 {
            break;
        }
    }
    Err(format!(
        "Boughward replay stopped at {:?}, {:?}, {:?}",
        player.feet, player.mode, player.progress
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boughward_replay_is_deterministic_and_completes() {
        let course = Course::boughward();
        let mut direct = Player::new(&course);
        let mut glide_seen = false;
        let mut inverted_grind_seen = false;
        let result = route_replay_with(&course, |player, input| {
            direct.tick(&course, input);
            glide_seen |= player.mode == Mode::Glide;
            inverted_grind_seen |= player.mode == Mode::Grind && player.up.y < -0.5;
        })
        .expect("the full route works through control inputs");
        let repeated = route_replay(&course).unwrap();
        assert!(glide_seen);
        assert!(inverted_grind_seen);
        assert!(result.progress.windway_crossed);
        assert_eq!(result.progress.rail_catches, 1);
        assert!(result.progress.grind_distance > course.rail.length() * 0.8);
        assert!(result.progress.rail_finished);
        assert!(result.progress.reached_house);
        assert_eq!(result.progress, repeated.progress);
        assert_eq!(result.feet, repeated.feet);
        assert_eq!(result.feet, direct.feet);
    }

    #[test]
    fn walking_wraps_around_a_branch_with_continuous_support() {
        let course = Course::boughward();
        let mut player = Player::new(&course);
        let forward = Input {
            move_axis: Vec2::Y,
            ..Input::default()
        };
        while player.feet.z < 15.0 {
            player.tick(&course, forward);
            assert!(player.feet.y > 17.5, "the branch should hold the player");
        }
        let sideways = Input {
            move_axis: Vec2::X,
            ..Input::default()
        };
        for _ in 0..142 {
            player.tick(&course, sideways);
            assert_eq!(player.mode, Mode::Branch);
            let (point, _) = course
                .branch(player.feet, 0.02, -1.0)
                .expect("contact stays on the branch");
            assert!(point.distance(player.feet) < 0.001);
        }
        assert!(
            player.up.y < -0.5,
            "sideways movement crossed onto the underside"
        );
    }

    #[test]
    fn rail_catch_sweeps_downward_and_respects_an_obstacle() {
        let mut course = Course::boughward();
        let frame = course.rail.frame(1.0);
        let high = frame.feet + Vec3::Y * 1.3;
        let low = frame.feet - Vec3::Y * 1.3;
        assert!(course.rail.catch(high, low, false).is_some());
        assert!(course.rail.catch(low, high, false).is_none());
        assert!(
            course
                .rail
                .catch(high + Vec3::X * 3.0, low + Vec3::X * 3.0, false)
                .is_none()
        );
        course.solids.push(Solid {
            min: frame.feet + Vec3::new(-0.4, 0.30, -0.4),
            max: frame.feet + Vec3::new(0.4, 0.45, 0.4),
        });
        let mut player = Player::new(&course);
        player.feet = frame.feet + Vec3::Y * 0.70;
        player.mode = Mode::Flight;
        player.tick(
            &course,
            Input {
                grab: true,
                ..Input::default()
            },
        );
        assert_eq!(player.mode, Mode::Flight);
        assert_eq!(player.progress.rail_catches, 0);
    }

    #[test]
    fn round_house_floor_does_not_support_the_empty_corners() {
        let course = Course::boughward();
        let house = course.houses[0];
        let supported = house.center + Vec3::new(2.0, 0.0, 2.0);
        let outside = house.center + Vec3::new(3.8, 0.0, 4.7);
        assert_eq!(
            course.floor(supported, supported, 0.0),
            Some(house.center.y)
        );
        assert!(course.floor(outside, outside, 0.0).is_none());
    }

    #[test]
    fn source_scaled_bough_bend_shares_the_visible_centerline_for_contact() {
        let course = Course::boughward();
        let centers = course.branch_centers();
        assert_eq!(centers[0], course.branch_start);
        assert_eq!(centers[BOUGH_SAMPLES - 1], course.branch_end);
        let deviation = course.branch_center(0.5).x - course.branch_start.x;
        let expected = course.branch_start.distance(course.branch_end) * ARRIVAL_BEND_RATIO;
        assert!((deviation - expected).abs() < 0.01);
        for (span, pair) in centers.windows(2).enumerate() {
            let tangent = (pair[1] - pair[0]).normalize();
            let up = (Vec3::Y - tangent * tangent.y).normalize();
            let center = course.branch_center((span as f32 + 0.5) / (BOUGH_SAMPLES - 1) as f32);
            let bark = center + up * course.branch_radius;
            let (point, _) = course.branch(bark + up * 0.1, 0.2, 0.55).unwrap();
            assert!(point.distance(bark) < 0.001);
        }
    }

    #[test]
    fn ring_scores_only_a_forward_crossing_inside_the_aperture() {
        let windway = Course::boughward().windway;
        let near = windway.center - Vec3::Z;
        let far = windway.center + Vec3::Z;
        assert!(windway.crossed(near, far));
        assert!(!windway.crossed(far, near));
        assert!(!windway.crossed(near + Vec3::X * 5.0, far + Vec3::X * 5.0));
    }

    fn exit_rail(course: &Course, player: &mut Player, join_at: f32) {
        let frame = course.rail.frame(join_at);
        player.feet = frame.feet + frame.up * 0.24;
        player.velocity = frame.tangent * 12.0;
        player.mode = Mode::Flight;
        player.rail_cooldown = 0.0;
        player.grab_blocked = false;
        player.tick(
            course,
            Input {
                grab: true,
                ..Input::default()
            },
        );
        assert_eq!(player.mode, Mode::Grind);
        for _ in 0..600 {
            player.tick(course, Input::default());
            if player.mode != Mode::Grind {
                assert!(player.feet.z > course.rail.points().last().unwrap().z - 0.25);
                return;
            }
        }
        panic!("rail did not release at its end");
    }

    #[test]
    fn an_early_rail_exit_cannot_be_banked_for_later_victory() {
        let course = Course::boughward();
        let mut player = Player::new(&course);
        exit_rail(&course, &mut player, 0.0);
        assert_eq!(player.progress.rail_catches, 1);
        assert!(!player.progress.route_rail_caught);
        assert!(!player.progress.rail_finished);

        let fly_through_gate = |player: &mut Player| {
            player.feet = course.windway.center - Vec3::Y * 0.85 - Vec3::Z * 0.05;
            player.up = Vec3::Y;
            player.velocity = Vec3::Z * 14.0;
            player.mode = Mode::Flight;
            player.tick(&course, Input::default());
        };
        fly_through_gate(&mut player);
        assert!(!player.progress.windway_crossed);
        player.progress.branch_walked = true;
        fly_through_gate(&mut player);
        assert!(player.progress.windway_crossed);

        player.feet = course.houses[1].center;
        player.velocity = Vec3::ZERO;
        player.mode = Mode::Walking;
        player.tick(&course, Input::default());
        assert!(!player.progress.reached_house);
    }

    #[test]
    fn multiple_short_grinds_do_not_add_up_to_the_required_ride() {
        let course = Course::boughward();
        let mut player = Player::new(&course);
        player.progress.branch_walked = true;
        player.progress.windway_crossed = true;
        for _ in 0..3 {
            exit_rail(&course, &mut player, course.rail.length() * 0.70);
        }
        assert_eq!(player.progress.rail_catches, 3);
        assert!(player.progress.route_rail_caught);
        assert!(player.progress.grind_distance > course.rail.length() * 0.80);
        assert!(!player.progress.rail_finished);
        exit_rail(&course, &mut player, 0.0);
        assert!(player.progress.rail_finished);
    }

    #[test]
    fn clearance_follows_the_body_when_turned_sideways() {
        let mut course = Course::boughward();
        course.solids.push(Solid {
            min: Vec3::new(1.0, -0.25, 4.9),
            max: Vec3::new(1.4, 0.25, 5.1),
        });
        let before = Vec3::new(0.0, 0.0, 4.0);
        let after = Vec3::new(0.0, 0.0, 6.0);
        assert_eq!(course.sweep(before, after, Vec3::Y), 1.0);
        assert!(course.sweep(before, after, Vec3::X) < 0.5);
    }

    #[test]
    fn glide_uses_height_and_loses_mechanical_energy_to_drag() {
        let mut velocity = Vec3::new(0.0, 0.0, 14.0);
        let mut height = 50.0;
        let energy = |v: Vec3, y| 0.5 * v.length_squared() + GRAVITY * y;
        let initial = energy(velocity, height);
        for _ in 0..120 {
            velocity = glide_velocity(velocity, Vec3::Z, Vec3::X, -0.35, 0.0, false);
            height += velocity.y * TICK_SECONDS;
        }
        assert!(height < 49.0);
        assert!(velocity.y < 0.0);
        assert!(energy(velocity, height) < initial);
    }

    #[test]
    fn second_jump_opens_wings_without_resetting_momentum() {
        let course = Course::boughward();
        let mut player = Player::new(&course);
        let jump = Input {
            jump: true,
            ..Input::default()
        };
        player.tick(&course, jump);
        assert_eq!(player.mode, Mode::Airborne);
        player.tick(&course, Input::default());
        let vertical = player.velocity.y;
        player.tick(&course, jump);
        assert_eq!(player.mode, Mode::Flight);
        assert!(player.velocity.y > vertical * 0.90);
    }

    #[test]
    fn a_fall_recovers_in_the_first_house_and_clears_stale_route_flags() {
        let course = Course::boughward();
        let mut player = Player::new(&course);
        player.feet = Vec3::new(0.0, CANOPY_RECOVERY_HEIGHT + 0.04, 64.0);
        player.velocity.y = -15.0;
        player.mode = Mode::Airborne;
        player.progress.windway_crossed = true;
        player.progress.rail_catches = 1;
        player.tick(&course, Input::default());
        player.tick(&course, Input::default());
        assert_eq!(player.feet, Player::new(&course).feet);
        assert_eq!(player.mode, Mode::Walking);
        assert_eq!(player.progress.resets, 1);
        assert!(!player.progress.windway_crossed);
        assert_eq!(player.progress.rail_catches, 0);
    }
}
