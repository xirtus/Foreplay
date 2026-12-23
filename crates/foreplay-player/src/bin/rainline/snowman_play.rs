// SPDX-License-Identifier: MPL-2.0
//! A bounded snowball rolling and stacking session over Rainline's playable drift.

use super::{
    Mesh, Vertex, View, World,
    deep_snow::{Field, Lane, walking_session},
    graphics::Graphics,
    mud_k10, road,
    season_visual::SeasonAtlas,
    seasonal_play::{RainlineSeason, Season, SeasonSave},
    snow_ledge_mesh,
};
use bevy_math::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{error::Error, fs, path::Path};

const PITCH_M: f32 = 0.035;
const PACKED_DENSITY: f64 = 300.0;
const TARGETS_M: [f32; 3] = [0.39, 0.31, 0.23];
const SEED_KG: f64 = 0.85;

#[derive(Clone, Copy)]
struct Ball {
    point: Vec2,
    mass_kg: f64,
    turn: Quat,
}

impl Ball {
    fn radius(self) -> f32 {
        (3.0 * self.mass_kg / (4.0 * std::f64::consts::PI * PACKED_DENSITY)).cbrt() as f32
    }
}

#[derive(Debug, Serialize)]
struct Receipt {
    rolled_m: f32,
    transferred_kg: f64,
    assembled_kg: f64,
    held_kg: f64,
    pieces: usize,
    radii_m: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
struct CompletedFigure {
    positions_bits: [[u32; 2]; 3],
    mass_bits: [u64; 3],
}

impl CompletedFigure {
    fn pack(figure: &[Ball]) -> Self {
        Self {
            positions_bits: std::array::from_fn(|i| figure[i].point.to_array().map(f32::to_bits)),
            mass_bits: std::array::from_fn(|i| figure[i].mass_kg.to_bits()),
        }
    }

    fn balls(self) -> Vec<Ball> {
        self.positions_bits
            .into_iter()
            .zip(self.mass_bits)
            .map(|(point, mass)| Ball {
                point: Vec2::from_array(point.map(f32::from_bits)),
                mass_kg: f64::from_bits(mass),
                turn: Quat::IDENTITY,
            })
            .collect()
    }
}

#[derive(Serialize, Deserialize)]
struct ReviewCheckpoint {
    figure: CompletedFigure,
    season: SeasonSave,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct BallCheckpoint {
    point: [f32; 2],
    mass_kg: f64,
    turn: [f32; 4],
}

impl From<Ball> for BallCheckpoint {
    fn from(ball: Ball) -> Self {
        Self {
            point: ball.point.to_array(),
            mass_kg: ball.mass_kg,
            turn: ball.turn.to_array(),
        }
    }
}

impl BallCheckpoint {
    fn restore(self, field: &Field, stage: usize, stacked: bool) -> Result<Ball, String> {
        let point = Vec2::from_array(self.point);
        let turn = Quat::from_array(self.turn);
        let radius = TARGETS_M[stage];
        let maximum = mass_at(radius) + 1e-6;
        let minimum = if stacked {
            mass_at(radius * 0.89) - 1e-6
        } else {
            0.0
        };
        if !field.contains(point)
            || !road::clears_causeway(point, 1.50)
            || !self.mass_kg.is_finite()
            || self.mass_kg <= 0.0
            || !(minimum..=maximum).contains(&self.mass_kg)
            || !turn.is_finite()
            || (turn.length_squared() - 1.0).abs() > 0.002
        {
            return Err("Rainline snowman ball is outside its saved bounds".into());
        }
        Ok(Ball {
            point,
            mass_kg: self.mass_kg,
            turn,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SnowmanCheckpoint {
    ball: Option<BallCheckpoint>,
    held: bool,
    pile: Vec<BallCheckpoint>,
    rolled_m: f32,
    transferred_kg: f64,
}

#[derive(Default)]
pub(super) struct SnowmanPlay {
    ball: Option<Ball>,
    held: bool,
    pile: Vec<Ball>,
    pile_mesh: Mesh,
    loose_mesh: Mesh,
    loose_step: i32,
    rolled_m: f32,
    transferred_kg: f64,
    prompt: Option<&'static str>,
}

impl SnowmanPlay {
    pub(crate) fn checkpoint(&self) -> SnowmanCheckpoint {
        SnowmanCheckpoint {
            ball: self.ball.map(BallCheckpoint::from),
            held: self.held,
            pile: self
                .pile
                .iter()
                .copied()
                .map(BallCheckpoint::from)
                .collect(),
            rolled_m: self.rolled_m,
            transferred_kg: self.transferred_kg,
        }
    }

    pub(crate) fn from_checkpoint(
        checkpoint: SnowmanCheckpoint,
        field: &Field,
    ) -> Result<Self, String> {
        let count = checkpoint.pile.len();
        if count > TARGETS_M.len()
            || (count == TARGETS_M.len() && checkpoint.ball.is_some())
            || (checkpoint.held && checkpoint.ball.is_none())
            || !checkpoint.rolled_m.is_finite()
            || checkpoint.rolled_m < 0.0
            || !checkpoint.transferred_kg.is_finite()
        {
            return Err("Rainline snowman has an invalid saved stack".into());
        }
        let ball = checkpoint
            .ball
            .map(|ball| ball.restore(field, count, false))
            .transpose()?;
        let pile = checkpoint
            .pile
            .into_iter()
            .enumerate()
            .map(|(stage, ball)| ball.restore(field, stage, true))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(base) = pile.first()
            && pile.iter().any(|ball| ball.point != base.point)
        {
            return Err("Rainline snowman stack is disconnected from its base".into());
        }
        let mut play = Self {
            ball,
            held: checkpoint.held,
            pile,
            rolled_m: checkpoint.rolled_m,
            transferred_kg: checkpoint.transferred_kg,
            ..Self::default()
        };
        if (play.mass_kg() - play.transferred_kg).abs() > 1e-6 {
            return Err("Rainline snowman mass does not match its saved transfers".into());
        }
        if !play.pile.is_empty() {
            play.pile_mesh = play.build_pile();
        }
        Ok(play)
    }

    pub(super) fn prompt(&self) -> &'static str {
        self.prompt
            .unwrap_or(match (self.held, self.pile.len(), self.ball.is_some()) {
                (_, 3, _) => "Snowman built",
                (true, 0, _) => "Push the base with WASD · F Set down · E Release",
                (true, _, _) => "Push the ball to the stack · F Stack · E Release",
                (false, _, true) => "Walk up to the ball · E Grab",
                _ => "Face the drift · E Start snowball",
            })
    }

    pub(super) fn release(&mut self) {
        self.held = false;
        self.prompt = None;
    }

    pub(super) fn action_shared(&mut self, eye: Vec2, direction: Vec2, field: &mut Field) -> bool {
        let lane = field.lane();
        self.toggle_with_source(eye, direction, lane, true, |point, kg| {
            field.dig_snow(point, 0.17, kg)
        })
    }

    fn toggle(
        &mut self,
        eye: Vec2,
        direction: Vec2,
        lane: Lane,
        collect: impl FnMut(Vec2, f64) -> f64,
    ) -> bool {
        self.toggle_with_source(eye, direction, lane, false, collect)
    }

    fn toggle_with_source(
        &mut self,
        eye: Vec2,
        direction: Vec2,
        lane: Lane,
        shared: bool,
        mut collect: impl FnMut(Vec2, f64) -> f64,
    ) -> bool {
        self.prompt = None;
        if self.held {
            self.release();
            return false;
        }
        if self.pile.len() == TARGETS_M.len() {
            return false;
        }
        if let Some(ball) = self.ball {
            if eye.distance(ball.point) <= 1.55 {
                self.held = true;
            } else {
                self.prompt = Some("Move closer to the snowball · E Grab");
            }
            return false;
        }
        let point = eye + direction.normalize_or(lane.forward) * 0.82;
        if (!shared && lane.depth(point) < 0.16) || !road::clears_causeway(point, 1.50) {
            self.prompt = Some("Face deeper snow off the road · E Start snowball");
            return false;
        }
        let mass_kg = collect(point, SEED_KG);
        if mass_kg <= 0.0 {
            self.prompt = Some("Find fresh snow · E Start snowball");
            return false;
        }
        self.transferred_kg += mass_kg;
        self.ball = Some(Ball {
            point,
            mass_kg,
            turn: Quat::IDENTITY,
        });
        self.held = true;
        self.loose_step = 0;
        true
    }

    pub(super) fn feed_packed(
        &mut self,
        eye: Vec2,
        direction: Vec2,
        kg: f64,
        field: &Field,
    ) -> f64 {
        let Some(target) = TARGETS_M.get(self.pile.len()).copied() else {
            return 0.0;
        };
        if !eye.is_finite() || !direction.is_finite() || !kg.is_finite() || kg <= 0.0 {
            return 0.0;
        }
        let target_kg = mass_at(target);
        if let Some(ball) = &mut self.ball {
            if eye.distance(ball.point) > 1.55 {
                return 0.0;
            }
            let used = kg.min((target_kg - ball.mass_kg).max(0.0));
            ball.mass_kg += used;
            self.transferred_kg += used;
            return used;
        }
        if kg < SEED_KG {
            return 0.0;
        }
        let point = eye + direction.normalize_or(field.lane().forward) * 0.82;
        if !field.contains(point) || !road::clears_causeway(point, 1.50) {
            return 0.0;
        }
        let used = kg.min(target_kg);
        self.ball = Some(Ball {
            point,
            mass_kg: used,
            turn: Quat::IDENTITY,
        });
        self.held = true;
        self.loose_step = 0;
        self.transferred_kg += used;
        self.prompt = None;
        used
    }

    pub(super) fn step_shared(
        &mut self,
        eye: Vec2,
        direction: Vec2,
        moved: f32,
        field: &mut Field,
    ) -> bool {
        let Some(delta) = self.roll_delta(eye, direction, moved) else {
            return false;
        };
        let ball = self.ball.unwrap();
        let point = ball.point + delta;
        if !field.contains(point) {
            return false;
        }
        let depth = (field.surface_at(point) - mud_k10::height(point)).max(0.0);
        self.roll_from(delta, field.lane(), Some(depth), |p, kg| {
            field.dig_snow(p, (ball.radius() * 0.55).clamp(0.10, 0.22), kg)
        })
    }

    fn roll_delta(&mut self, eye: Vec2, direction: Vec2, moved: f32) -> Option<Vec2> {
        if !self.held || moved < 0.0001 || direction.length_squared() < 0.001 {
            return None;
        }
        let ball = self.ball?;
        if eye.distance(ball.point) > 1.85 {
            self.release();
            return None;
        }
        let target = eye + direction.normalize() * (0.78 + ball.radius());
        Some((target - ball.point).clamp_length_max(moved * 1.36))
    }

    fn roll(&mut self, delta: Vec2, lane: Lane, collect: impl FnMut(Vec2, f64) -> f64) -> bool {
        self.roll_from(delta, lane, None, collect)
    }

    fn roll_from(
        &mut self,
        delta: Vec2,
        lane: Lane,
        shared_depth: Option<f32>,
        mut collect: impl FnMut(Vec2, f64) -> f64,
    ) -> bool {
        let Some(ball) = self.ball.as_mut().filter(|_| self.held) else {
            return false;
        };
        let travel = delta.length();
        let point = ball.point + delta;
        if travel < 0.0001 || !road::clears_causeway(point, 1.5) {
            return false;
        }
        let direction = delta / travel;
        let axis = Vec3::new(direction.y, 0.0, -direction.x);
        let radius = ball.radius();
        ball.turn =
            (Quat::from_axis_angle(axis, travel / radius.max(0.05)) * ball.turn).normalize();
        ball.point = point;
        self.rolled_m += travel;
        self.prompt = None;
        let capacity = mass_at(TARGETS_M[self.pile.len()]);
        let requested = (capacity - ball.mass_kg).max(0.0).min(
            f64::from(
                travel
                    * (0.62 + radius)
                    * shared_depth.unwrap_or_else(|| lane.depth(point)).min(0.8),
            ) * 74.0,
        );
        // Radius grows by the precise donor debit. Spread pickup across the
        // swept footprint so a ball can use snow spanning two weather cells.
        for (offset, weight) in [(0.0, 0.58), (-0.7, 0.21), (0.7, 0.21)] {
            let source = point + direction.perp() * radius * offset;
            if shared_depth.is_some() || lane.depth(source) >= 0.10 {
                let received = collect(source, requested * weight);
                ball.mass_kg += received;
                self.transferred_kg += received;
            }
        }
        true
    }

    pub(super) fn stack_shared(&mut self, eye: Vec2, field: &Field) -> bool {
        if self.ball.is_some_and(|ball| !field.contains(ball.point)) {
            return false;
        }
        self.stack_at(eye)
    }

    fn stack_at(&mut self, eye: Vec2) -> bool {
        let Some(mut ball) = self.ball else {
            self.prompt = Some("Roll a snowball before stacking · E Start");
            return false;
        };
        let step = self.pile.len();
        if eye.distance(ball.point) > 1.60 {
            self.prompt = Some("Move closer to the snowball · E Grab");
            return false;
        }
        if ball.radius() < TARGETS_M[step] * 0.89 {
            self.prompt = Some("Push through fresh snow to make the ball bigger");
            return false;
        }
        if let Some(base) = self.pile.first() {
            if ball.point.distance(base.point) > base.radius() + ball.radius() + 0.76 {
                self.prompt = Some("Bring the ball beside the snowman · F Stack");
                return false;
            }
            ball.point = base.point;
        }
        self.ball = None;
        self.held = false;
        self.pile.push(ball);
        self.pile_mesh = self.build_pile();
        self.prompt = None;
        true
    }

    fn build_pile(&self) -> Mesh {
        let base = self.pile[0].point;
        let mut y = 0.0;
        let mut shapes = Vec::with_capacity(self.pile.len());
        for (i, ball) in self.pile.iter().enumerate() {
            let radius = ball.radius();
            let offset = Vec3::new(-0.024 * i as f32, y + 0.94 * radius, 0.016 * i as f32);
            shapes.push((offset, radius));
            y += 1.92 * radius - 0.052;
        }
        let mut mesh = snow_ledge_mesh::surface(&packed_cells(&shapes), PITCH_M, 0.021);
        if shapes.len() == 3 {
            let (head, radius) = shapes[2];
            let charcoal = [0.022, 0.025, 0.028];
            let nose = [0.79, 0.19, 0.033];
            for side in [-1.0, 1.0] {
                ornament(
                    &mut mesh,
                    head + Vec3::new(side * radius * 0.39, radius * 0.24, radius * 0.86),
                    Vec3::Z,
                    radius * 0.13,
                    radius * 0.22,
                    charcoal,
                );
            }
            ornament(
                &mut mesh,
                head + Vec3::new(0.0, -radius * 0.07, radius * 0.87),
                Vec3::new(0.0, 0.13, 1.0).normalize(),
                radius * 0.15,
                radius * 0.76,
                nose,
            );
            let (chest, radius) = shapes[1];
            for row in [-0.36, 0.02, 0.40] {
                ornament(
                    &mut mesh,
                    chest + Vec3::new(0.0, radius * row, radius * 0.94),
                    Vec3::Z,
                    radius * 0.095,
                    radius * 0.20,
                    charcoal,
                );
            }
        }
        for v in &mut mesh.vertices {
            v.position = (Vec3::from_array(v.position) + Vec3::new(base.x, 0.0, base.y)).to_array();
        }
        mesh
    }

    pub(super) fn append(&mut self, mesh: &mut Mesh, season: &RainlineSeason) {
        self.append_at(mesh, |point| snow_bed(point, season));
    }

    pub(super) fn append_shared(&mut self, mesh: &mut Mesh, field: &Field) {
        self.append_at(mesh, |point| field.surface_at(point));
    }

    fn append_at(&mut self, mesh: &mut Mesh, surface: impl Fn(Vec2) -> f32) {
        if let Some(base) = self.pile.first() {
            let ground = surface(base.point);
            mesh.append(Mesh {
                vertices: self
                    .pile_mesh
                    .vertices
                    .iter()
                    .copied()
                    .map(|mut v| {
                        v.position[1] += ground;
                        v
                    })
                    .collect(),
                indices: self.pile_mesh.indices.clone(),
            });
        }
        let Some(ball) = self.ball else { return };
        let radius = ball.radius();
        let step = (radius / 0.0125).floor() as i32;
        let baked_radius = (step as f32 * 0.0125).max(0.05);
        if step != self.loose_step || self.loose_mesh.indices.is_empty() {
            self.loose_step = step;
            self.loose_mesh = snow_ledge_mesh::surface(
                &packed_cells(&[(Vec3::ZERO, baked_radius)]),
                PITCH_M,
                0.042,
            );
        }
        let center = Vec3::new(
            ball.point.x,
            surface(ball.point) + radius * 0.94,
            ball.point.y,
        );
        let scale = radius / baked_radius;
        mesh.append(Mesh {
            vertices: self
                .loose_mesh
                .vertices
                .iter()
                .copied()
                .map(|mut v| {
                    v.position =
                        (center + ball.turn * Vec3::from_array(v.position) * scale).to_array();
                    v.normal = (ball.turn * Vec3::from_array(v.normal)).to_array();
                    v
                })
                .collect(),
            indices: self.loose_mesh.indices.clone(),
        });
    }

    pub(super) fn mass_kg(&self) -> f64 {
        self.pile.iter().map(|p| p.mass_kg).sum::<f64>()
            + self.ball.map_or(0.0, |ball| ball.mass_kg)
    }

    fn receipt(&self) -> Receipt {
        Receipt {
            rolled_m: self.rolled_m,
            transferred_kg: self.transferred_kg,
            assembled_kg: self.pile.iter().map(|p| p.mass_kg).sum(),
            held_kg: self.ball.map_or(0.0, |b| b.mass_kg),
            pieces: self.pile.len(),
            radii_m: self.pile.iter().copied().map(Ball::radius).collect(),
        }
    }
}

fn snow_bed(point: Vec2, season: &RainlineSeason) -> f32 {
    mud_k10::height(point) + season.sample(point).map_or(0.0, |s| s.snow_depth_m)
}

fn mass_at(radius_m: f32) -> f64 {
    (4.0 / 3.0) * std::f64::consts::PI * f64::from(radius_m).powi(3) * PACKED_DENSITY
}

fn packed_cells(shapes: &[(Vec3, f32)]) -> Vec<[i32; 3]> {
    let (low, high) = shapes.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(low, high), &(p, r)| {
            (
                low.min(p - Vec3::splat(r + PITCH_M)),
                high.max(p + Vec3::splat(r + PITCH_M)),
            )
        },
    );
    let min = (low / PITCH_M).floor().as_ivec3();
    let max = (high / PITCH_M).ceil().as_ivec3();
    let mut cells = Vec::new();
    for x in min.x..=max.x {
        for y in min.y..=max.y {
            for z in min.z..=max.z {
                let point = Vec3::new(x as f32, y as f32, z as f32) * PITCH_M;
                let texture = (point.x * 18.3 + point.y * 9.5).sin()
                    * (point.y * 16.3 - point.z * 12.7).cos()
                    * 0.028;
                if shapes.iter().any(|&(center, radius)| {
                    let p = (point - center) / Vec3::new(1.0, 0.94, 0.98);
                    p.length() <= radius * (1.0 + texture)
                }) {
                    cells.push([x, y, z]);
                }
            }
        }
    }
    cells
}

fn ornament(mesh: &mut Mesh, at: Vec3, axis: Vec3, radius: f32, depth: f32, color: [f32; 3]) {
    let tangent = axis.cross(Vec3::Y).normalize();
    let vertical = axis.cross(tangent);
    let base = mesh.vertices.len() as u32;
    for i in 0..9 {
        let angle = i as f32 * std::f32::consts::TAU / 9.0;
        let radial = tangent * angle.cos() + vertical * angle.sin();
        mesh.vertices
            .push(Vertex::new(at + radial * radius, radial, color, 2));
    }
    mesh.vertices
        .push(Vertex::new(at + axis * depth, axis, color, 2));
    mesh.vertices
        .push(Vertex::new(at - axis * depth * 0.55, -axis, color, 2));
    for i in 0..9 {
        let a = base + i;
        let b = base + (i + 1) % 9;
        mesh.indices.extend([a, b, base + 9, b, a, base + 10]);
    }
}

fn follow_view(point: Vec2, depth: f32, lane: Lane) -> View {
    let left = lane.forward.perp();
    let eye = point + left * 2.65 - lane.forward * 1.45;
    View {
        eye: Vec3::new(eye.x, depth + 1.41, eye.y),
        target: Vec3::new(point.x, depth + 0.29, point.y),
        fov: 51.0,
    }
}

fn figure_view(point: Vec2, depth: f32) -> View {
    let base = Vec3::new(point.x, depth, point.y);
    View {
        eye: base + Vec3::new(1.4, 1.14, 3.15),
        target: base + Vec3::Y * 0.82,
        fov: 44.0,
    }
}

fn scripted_stage(
    play: &mut SnowmanPlay,
    lane: Lane,
    stage: usize,
    mut collect: impl FnMut(Vec2, f64) -> f64,
    mut frame: impl FnMut(&mut SnowmanPlay, Vec2, bool) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let route = match stage {
        0 => [
            lane.point(1.91, -0.80),
            lane.point(3.80, -0.78),
            lane.point(5.60, -0.77),
        ],
        1 => [
            lane.point(3.41, 0.82),
            lane.point(4.55, 0.90),
            lane.point(5.60, -0.24),
        ],
        _ => [
            lane.point(7.18, -0.46),
            lane.point(6.28, -0.56),
            lane.point(5.70, -0.38),
        ],
    };
    let direction = (route[1] - route[0]).normalize();
    if !play.toggle(route[0] - direction * 0.82, direction, lane, &mut collect) {
        return Err(format!("snowball {} start rejected: {}", stage + 1, play.prompt()).into());
    }
    frame(play, route[0], false)?;
    let mut tick = 0;
    for pair in route.windows(2) {
        let steps = (pair[0].distance(pair[1]) / 0.026).ceil() as u32;
        let delta = (pair[1] - pair[0]) / steps as f32;
        for _ in 0..steps {
            if play.roll(delta, lane, &mut collect) && tick % 9 == 0 {
                frame(play, play.ball.unwrap().point, false)?;
            }
            tick += 1;
        }
    }
    let ball = play.ball.ok_or("snowball missing at stack")?;
    if !play.stack_at(ball.point + direction * 0.16) {
        return Err(format!(
            "snowball {} stack rejected at radius {:.3}: {}",
            stage + 1,
            ball.radius(),
            play.prompt()
        )
        .into());
    }
    frame(play, play.pile[0].point, true)
}

// Both capture callbacks and the scripted roller share the same seasonal field.
// Borrow it only during a debit or draw so fresh pack levels reach each frame.
pub(super) fn capture(path: &Path) -> Result<(), Box<dyn Error>> {
    let world = World::build()?;
    let mut graphics = Graphics::offscreen(&world, 960, 540)?;
    capture_in_world(path, &world, &mut graphics)
}

pub(super) fn capture_in_world(
    path: &Path,
    world: &World,
    graphics: &mut Graphics,
) -> Result<(), Box<dyn Error>> {
    use std::cell::RefCell;

    fs::create_dir_all(path)?;
    let lane = Lane::new()?;
    let session = RefCell::new(walking_session(world, lane)?);
    let original = session
        .borrow()
        .season
        .as_ref()
        .ok_or("winter pack missing")?
        .mass_kg();
    let field = Field::new(lane);
    let mut play = SnowmanPlay::default();
    graphics.set_walk_body(&Mesh::default());
    graphics.set_mud_vehicle(None);
    graphics.set_season(
        &SeasonAtlas::sample(|_| [0.09, 0.15, 0.01, 0.8]),
        Season::Winter,
    );
    let mut frame_index = 0_usize;
    for stage in 0..3 {
        scripted_stage(
            &mut play,
            lane,
            stage,
            |point, kg| {
                session
                    .borrow_mut()
                    .season
                    .as_mut()
                    .unwrap()
                    .collect_snowball_snow(point, kg)
            },
            |play, point, stacked| {
                let session = session.borrow();
                let mut mesh = field.mesh(Some(&session));
                let season = session.season.as_ref().unwrap();
                play.append(&mut mesh, season);
                graphics.set_snow_impact(&mesh);
                let ground = snow_bed(point, season);
                let view = if stacked {
                    figure_view(point, ground)
                } else {
                    follow_view(point, ground, lane)
                };
                let image = graphics.capture(view, frame_index as f32 * 0.16)?;
                if stacked {
                    image.save(path.join(format!("stack-{}.png", play.pile.len())))?;
                }
                image.save(path.join(format!("snowman-{frame_index:04}.png")))?;
                frame_index += 1;
                Ok(())
            },
        )?;
    }
    let restored = session.borrow().season.as_ref().unwrap().mass_kg();
    let receipt = play.receipt();
    let deficit = (original - restored) - receipt.assembled_kg;
    if receipt.pieces != 3 || receipt.held_kg != 0.0 || deficit.abs() > 1.0e-5 {
        return Err(
            format!("snowman mass did not balance: {receipt:?}, discrepancy {deficit}").into(),
        );
    }
    let checkpoint_path = path.join("snowman-checkpoint.json");
    let checkpoint = ReviewCheckpoint {
        figure: CompletedFigure::pack(&play.pile),
        season: session.borrow().season.as_ref().unwrap().checkpoint(),
    };
    fs::write(&checkpoint_path, serde_json::to_vec(&checkpoint)?)?;
    let saved: ReviewCheckpoint = serde_json::from_slice(&fs::read(checkpoint_path)?)?;
    let reopened = RainlineSeason::new(world, Some(saved.season))?;
    let restored_pile = SnowmanPlay {
        pile: saved.figure.balls(),
        ..Default::default()
    };
    let base = play.pile[0].point;
    let settled = restored_pile.build_pile();
    let before_ground = snow_bed(base, session.borrow().season.as_ref().unwrap());
    if !same_mesh(&settled, &play.pile_mesh)
        || snow_bed(base, &reopened).to_bits() != before_ground.to_bits()
        || reopened.mass_kg() != restored
    {
        return Err("reopening the snowman changed its mesh or surrounding pack mass".into());
    }
    let payload = serde_json::json!({
        "snowman": receipt,
        "donor_mass_decrease_kg": original - restored,
        "mass_residual_kg": deficit,
        "native_frames": frame_index,
        "assembled_triangles": play.pile_mesh.indices.len() / 3,
        "frame_rate": 6,
        "cold_checkpoint": "exact figure geometry and pack mass",
        "controls": ["E Grab or release", "WASD Roll", "F Stack nearby"],
    });
    fs::write(
        path.join("snowman.json"),
        serde_json::to_vec_pretty(&payload)?,
    )?;
    println!("Rainline snowman: {payload}");
    Ok(())
}

fn same_mesh(a: &Mesh, b: &Mesh) -> bool {
    a.indices == b.indices
        && bytemuck::cast_slice::<_, u8>(&a.vertices) == bytemuck::cast_slice::<_, u8>(&b.vertices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3Swizzles;
    use foreplay_physics::xtricky_snow::seasonal::{SeasonalSnowpack, SnowColumn};

    #[test]
    fn placed_figure_uses_only_mass_debited_from_a_real_pack() {
        let lane = Lane::new().unwrap();
        let mut pack = SeasonalSnowpack::from_bed(
            lane.start.xz() - Vec2::splat(15.0),
            [25, 25],
            1.25,
            Season::Winter,
            |_| 0.0,
        )
        .unwrap();
        pack.author_columns(|p| {
            Some(SnowColumn {
                powder_depth_m: lane.depth(p),
                powder_density_kg_m3: 173.0,
                crust_depth_m: 0.0,
                liquid_kg_m2: 0.0,
                temperature_c: -8.0,
            })
        });
        let initial = pack.mass_kg();
        let mut play = SnowmanPlay::default();
        for stage in 0..3 {
            scripted_stage(
                &mut play,
                lane,
                stage,
                |p, kg| pack.detach_solid_snow(p, kg, false),
                |_, _, _| Ok(()),
            )
            .unwrap();
        }
        let receipt = play.receipt();
        eprintln!("{receipt:?}");
        assert_eq!(receipt.pieces, 3);
        assert!(receipt.rolled_m > 7.1 && receipt.assembled_kg > 94.0);
        assert!((initial - pack.mass_kg() - receipt.assembled_kg).abs() < 1.0e-6);
        play.pile_mesh.validate().unwrap();
        assert!(play.pile_mesh.indices.len() > 8_000);
        let saved = serde_json::to_vec(&CompletedFigure::pack(&play.pile)).unwrap();
        let loaded: CompletedFigure = serde_json::from_slice(&saved).unwrap();
        let restored = SnowmanPlay {
            pile: loaded.balls(),
            ..Default::default()
        };
        assert!(same_mesh(&restored.build_pile(), &play.pile_mesh));
        assert_eq!(restored.receipt().assembled_kg, receipt.assembled_kg);
    }

    #[test]
    fn actions_refuse_empty_pack_and_a_subscale_ball() {
        let lane = Lane::new().unwrap();
        let eye = lane.point(2.8, -0.6);
        let mut play = SnowmanPlay::default();
        assert!(!play.toggle(eye, lane.forward, lane, |_, _| 0.0));
        assert!(play.toggle(eye, lane.forward, lane, |_, kg| kg));
        assert!(!play.stack_at(eye));
        play.release();
        assert!(!play.roll(lane.forward, lane, |_, _| panic!(
            "released ball deducted snow"
        )));
        assert_eq!(play.receipt().held_kg, SEED_KG);
    }
}
