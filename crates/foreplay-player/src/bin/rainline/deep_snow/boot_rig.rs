// SPDX-License-Identifier: MPL-2.0
//! Visual lower-body IK driven by the native walker and its loaded snow contacts.

use super::oxide_player::{Andreas, LocomotionPlayer};
use super::{
    DriveSession, EXIT_M, Error, Field, Graphics, Lane, Mesh, Path, STEP_S, Vertex, View,
    WalkInput, WalkReceipt, Walking, World, fs, smooth, walker_entry, walking_session,
};
use crate::rainline::walk::SnowPlant;
use bevy_math::{FloatExt, Quat, Vec2, Vec3, Vec3Swizzles};
use serde::Serialize;
use std::f32::consts::TAU;

const STRIDE_M: f32 = 0.62;
const FOOT_OFFSET_M: f32 = 0.102;
const LEG_LENGTH_M: f32 = 0.95;
const MAX_LEG_REACH_M: f32 = LEG_LENGTH_M - 0.018;
const BOOT_SURFACE: u32 = 74;

fn flat(v: Vec2) -> Vec3 {
    Vec3::new(v.x, 0.0, v.y)
}

fn across(v: Vec2) -> Vec2 {
    Vec2::new(v.y, -v.x)
}

#[derive(Clone, Copy, Default)]
struct Foot {
    xz: Vec2,
    forward: Vec2,
    top_m: f32,
    sole_m: f32,
    measured: bool,
}

#[derive(Clone, Copy, Default)]
struct Pose {
    sole: Vec3,
    forward: Vec3,
    pitch: f32,
}

impl Pose {
    fn axes(self) -> (Vec3, Vec3, Vec3) {
        let side = Vec3::Y.cross(self.forward).normalize_or(Vec3::X);
        let rotation = Quat::from_axis_angle(side, -self.pitch);
        (side, rotation * self.forward, rotation * Vec3::Y)
    }

    fn ankle(self) -> Vec3 {
        let (_, forward, up) = self.axes();
        self.sole + up * 0.132 - forward * 0.055
    }
}

#[derive(Clone, Copy)]
struct Swing {
    foot: usize,
    start: Foot,
    distance_m: f32,
}

#[derive(Default, Serialize)]
struct MotionReceipt {
    contact_events: u32,
    cleared_deep_plants: u32,
    peak_anchored_sink_m: f32,
    peak_pull_out_travel_m: f32,
    deepest_cleared_sink_m: f32,
    peak_toe_pitch_deg: f32,
    peak_leg_span_m: f32,
}

#[derive(Default)]
pub(super) struct BootRig {
    feet: [Foot; 2],
    pose: [Pose; 2],
    pelvis: Vec3,
    direction: Vec2,
    last_eye: Option<Vec2>,
    swing: Option<Swing>,
    load_s: f32,
    loaded: usize,
    marked_clearance: bool,
    motion: MotionReceipt,
}

impl BootRig {
    pub(super) fn update(
        &mut self,
        eye: Vec3,
        initial_direction: Vec2,
        event: Option<SnowPlant>,
        field: &Field,
        session: &DriveSession,
    ) {
        self.advance(eye, initial_direction, event, |p| {
            let (bed, snow, _) = field.surface_height(field.lane.local(p), Some(session));
            (bed, snow)
        });
    }

    pub(crate) fn update_shared(
        &mut self,
        eye: Vec3,
        initial_direction: Vec2,
        event: Option<SnowPlant>,
        field: &Field,
    ) {
        self.advance(eye, initial_direction, event, |p| {
            field.boot_contact(p).map_or_else(
                || (super::mud_k10::height(p), 0.0),
                |contact| {
                    (
                        contact.bed_height_m,
                        contact.surface_height_m - contact.bed_height_m,
                    )
                },
            )
        });
    }

    fn advance(
        &mut self,
        eye: Vec3,
        initial_direction: Vec2,
        event: Option<SnowPlant>,
        ground: impl Fn(Vec2) -> (f32, f32),
    ) {
        let center = eye.xz();
        let delta = self.last_eye.map_or(Vec2::ZERO, |last| center - last);
        let far_from_unmarked_stance = self.swing.is_none()
            && self.motion.contact_events == 0
            && self.feet[0].xz.distance(center) > 0.42;
        if self.last_eye.is_none() || delta.length_squared() > 0.16 || far_from_unmarked_stance {
            *self = Self::default();
            self.direction = initial_direction.normalize_or(Vec2::Y);
            for (foot, side) in [-1.0, 1.0].into_iter().enumerate() {
                let p = center + across(self.direction) * (side * FOOT_OFFSET_M);
                let (bed, snow) = ground(p);
                self.feet[foot] = Foot {
                    xz: p,
                    forward: self.direction,
                    top_m: bed + snow,
                    sole_m: bed + snow * 0.20,
                    measured: false,
                };
            }
        } else if let Some(event) = event {
            self.direction = event.forward;
        } else if delta.length_squared() > 1e-7 {
            self.direction = self
                .direction
                .lerp(delta.normalize(), 0.11)
                .normalize_or(self.direction);
        }
        self.last_eye = Some(center);
        self.load_s += STEP_S;
        let expired_stance =
            delta.length_squared() > 1e-7 && self.feet[self.loaded].xz.distance(center) > 0.73;
        let measured = event.is_some();
        let contact = event.or_else(|| {
            if !expired_stance {
                return None;
            }
            let foot = self.loaded ^ 1;
            let sign = if foot == 0 { -1.0 } else { 1.0 };
            let p =
                center + across(self.direction) * (sign * FOOT_OFFSET_M) + self.direction * 0.075;
            let (_, depth) = ground(p);
            // Where the seasonal stamp footprint leaves the valid domain, use a
            // light support pose only. It neither cuts nor debits the pack.
            Some(SnowPlant {
                foot,
                center: p,
                forward: self.direction,
                penetration_m: (depth * 0.54).min(0.34),
            })
        });
        if let Some(event) = contact {
            let (bed, depth) = ground(event.center);
            // Include the freshly carved change in the loaded bed while preserving
            // the pre-compaction drive penetration supplied by the actual stamp.
            let top_m = bed + depth;
            let sink_m = event.penetration_m.min(depth).max(0.0);
            self.feet[event.foot] = Foot {
                xz: event.center,
                forward: event.forward,
                top_m,
                sole_m: top_m - sink_m,
                measured,
            };
            self.loaded = event.foot;
            self.load_s = 0.0;
            let released = event.foot ^ 1;
            self.swing = Some(Swing {
                foot: released,
                start: self.feet[released],
                distance_m: 0.0,
            });
            self.marked_clearance = false;
            if measured {
                self.motion.contact_events += 1;
                self.motion.peak_anchored_sink_m = self.motion.peak_anchored_sink_m.max(sink_m);
            }
        }

        let forward = flat(self.direction);
        for (index, foot) in self.feet.iter().enumerate() {
            // A small heel-first roll converges into a level sole under load.
            let landing = if index == self.loaded && self.motion.contact_events > 0 {
                1.0 - smooth(0.0, 0.17, self.load_s)
            } else {
                0.0
            };
            let plunge = landing * (foot.top_m - foot.sole_m - 0.045).max(0.0);
            self.pose[index] = Pose {
                sole: flat(foot.xz) + Vec3::Y * (foot.sole_m + plunge),
                forward: flat(foot.forward),
                pitch: 0.24 * landing,
            };
        }

        if let Some(swing) = &mut self.swing {
            swing.distance_m += delta.length().min(0.06);
            let phase = (swing.distance_m / STRIDE_M).min(1.0);
            let sign = if swing.foot == 0 { -1.0 } else { 1.0 };
            let target = center
                + self.direction * (0.075 + STRIDE_M * (1.0 - phase))
                + across(self.direction) * (sign * FOOT_OFFSET_M);
            let lateral = smooth(0.16, 0.86, phase);
            let p = swing.start.xz.lerp(target, lateral);
            let (bed, depth) = ground(p);
            let top_m = bed + depth;
            let rise = smooth(0.04, 0.61, phase);
            let landing = smooth(0.80, 1.0, phase);
            let lift_m = 0.105 + 0.068 * depth;
            let apex_m = top_m.max(swing.start.top_m) + lift_m;
            let y = swing
                .start
                .sole_m
                .lerp(apex_m, rise)
                .lerp(top_m - depth.min(0.045), landing);
            let pitch = 0.51 * smooth(0.05, 0.32, phase) * (1.0 - smooth(0.50, 0.81, phase))
                - 0.13 * smooth(0.80, 0.94, phase);
            self.pose[swing.foot] = Pose {
                sole: flat(p) + Vec3::Y * y,
                forward: flat(
                    swing
                        .start
                        .forward
                        .lerp(self.direction, lateral)
                        .normalize_or(self.direction),
                ),
                pitch,
            };
        }
        self.reach(eye, forward);
        if let Some(swing) = self.swing {
            let sole = self.pose[swing.foot].sole;
            let (bed, depth) = ground(sole.xz());
            let rise_m = sole.y - swing.start.sole_m;
            self.motion.peak_pull_out_travel_m = self.motion.peak_pull_out_travel_m.max(rise_m);
            self.motion.peak_toe_pitch_deg = self
                .motion
                .peak_toe_pitch_deg
                .max(self.pose[swing.foot].pitch.to_degrees());
            let sink_m = swing.start.top_m - swing.start.sole_m;
            if swing.start.measured
                && sole.y > bed + depth + 0.065
                && sink_m > 0.30
                && !self.marked_clearance
            {
                self.marked_clearance = true;
                self.motion.cleared_deep_plants += 1;
                self.motion.deepest_cleared_sink_m = self.motion.deepest_cleared_sink_m.max(sink_m);
            }
        }
    }

    fn reach(&mut self, eye: Vec3, forward: Vec3) {
        let side = flat(across(self.direction));
        let stance = self.pose[self.loaded].ankle();
        let toward_stance = (stance.xz() - eye.xz()).clamp_length_max(0.41) * 0.62;
        let pelvis_xz = eye.xz() + toward_stance + forward.xz() * 0.025;
        let hips = [
            flat(pelvis_xz) - side * 0.113,
            flat(pelvis_xz) + side * 0.113,
        ];
        let mut low_y = f32::NEG_INFINITY;
        let mut high_y = f32::INFINITY;
        let swinging = self.swing.map(|s| s.foot);
        for (foot, hip) in hips
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != swinging)
        {
            let ankle = self.pose[foot].ankle();
            let width = (ankle.xz() - hip.xz()).length();
            let rise = (MAX_LEG_REACH_M.powi(2) - width * width).max(0.0).sqrt();
            low_y = low_y.max(ankle.y - rise);
            high_y = high_y.min(ankle.y + rise);
        }
        self.pelvis = flat(pelvis_xz) + Vec3::Y * (eye.y - 0.70).max(low_y).min(high_y);
        if let Some(foot) = swinging {
            let hip = hips[foot] + Vec3::Y * self.pelvis.y;
            let ankle = self.pose[foot].ankle();
            let dy = (ankle.y - hip.y).clamp(-MAX_LEG_REACH_M, MAX_LEG_REACH_M);
            let radius = (MAX_LEG_REACH_M.powi(2) - dy * dy).max(0.0).sqrt();
            let xz = (ankle.xz() - hip.xz()).clamp_length_max(radius);
            self.pose[foot].sole += hip + flat(xz) + Vec3::Y * dy - ankle;
        }
        for (foot, hip) in hips.into_iter().enumerate() {
            let distance = (hip + Vec3::Y * self.pelvis.y).distance(self.pose[foot].ankle());
            self.motion.peak_leg_span_m = self.motion.peak_leg_span_m.max(distance);
        }
    }

    pub(super) fn mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        if self.last_eye.is_none() {
            return mesh;
        }
        let forward = flat(self.direction);
        let side = flat(across(self.direction));
        let cloth = [0.125, 0.141, 0.17];
        for (index, pose) in self.pose.iter().enumerate() {
            let sign = if index == 0 { -1.0 } else { 1.0 };
            let hip = self.pelvis + side * (sign * 0.113);
            boot(&mut mesh, *pose);
            let ankle = pose.ankle();
            let knee = knee_position(hip, ankle, forward);
            sleeve(&mut mesh, [hip, knee, ankle], side, cloth);
        }
        mesh
    }

    pub(super) fn character_pose(&self) -> Option<super::oxide_player::SnowPose> {
        self.last_eye?;
        Some(super::oxide_player::SnowPose {
            pelvis: self.pelvis,
            direction: self.direction,
            ankles: self.pose.map(|pose| pose.ankle()),
            foot_forward: self.pose.map(|pose| pose.axes().1),
            foot_up: self.pose.map(|pose| pose.axes().2),
        })
    }

    fn profile_mesh(&self) -> Mesh {
        let mut mesh = self.mesh();
        let forward = flat(self.direction);
        let side = flat(across(self.direction));
        let jacket = Vec3::new(0.192, 0.092, 0.057);
        let pelvis = self.pelvis;
        let first = mesh.vertices.len() as u32;
        let points = [
            (0.015, 0.15, 0.19, 0.119),
            (0.062, 0.44, 0.176, 0.112),
            (0.22, 0.72, 0.174, 0.128),
            (0.39, 1.00, 0.212, 0.122),
            (0.435, 0.96, 0.185, 0.115),
            (0.489, 0.68, 0.095, 0.082),
        ];
        for (height, shade, width, depth) in points {
            let center = pelvis + Vec3::Y * height + forward * (0.24 * height);
            ring(&mut mesh, center, side, forward, width, depth, |a, i| {
                let fold = 1.0 + 0.053 * (a * 3.0 + height * 45.0).sin();
                jacket * shade * fold * if i == 3 { 0.65 } else { 1.0 }
            });
        }
        ring_strip(&mut mesh, first, points.len() as u32);
        let stride = (self.pose[1].sole - self.pose[0].sole)
            .dot(forward)
            .clamp(-0.60, 0.60);
        for sign in [-1.0, 1.0] {
            let shoulder = pelvis + Vec3::Y * 0.392 + side * (sign * 0.192) + forward * 0.092;
            let elbow = shoulder - Vec3::Y * 0.238
                + side * (sign * 0.087)
                + forward * (sign * stride * 0.22 - 0.031);
            let hand = elbow - Vec3::Y * 0.214 + forward * (0.145 + stride * sign * 0.14);
            let base = mesh.vertices.len() as u32;
            for (point, direction, radius, shade) in [
                (hand, elbow - hand, 0.034, 0.28),
                (hand.lerp(elbow, 0.24), elbow - hand, 0.042, 0.45),
                (elbow, shoulder - hand, 0.066, 0.83),
                (shoulder.lerp(elbow, 0.28), shoulder - elbow, 0.075, 0.83),
                (shoulder, shoulder - elbow, 0.086, 0.91),
            ] {
                let axis = direction.normalize_or(Vec3::Y);
                let x = (side - axis * side.dot(axis)).normalize_or(side);
                ring(
                    &mut mesh,
                    point,
                    x,
                    x.cross(axis),
                    radius,
                    radius,
                    |_, _| jacket * shade,
                );
            }
            ring_strip(&mut mesh, base, 5);
        }
        let base = mesh.vertices.len() as u32;
        for (h, width, depth, shade) in [
            (0.467, 0.068, 0.07, 0.23),
            (0.542, 0.087, 0.092, 0.46),
            (0.631, 0.112, 0.099, 0.62),
            (0.707, 0.099, 0.091, 0.72),
            (0.75, 0.052, 0.065, 0.74),
        ] {
            ring(
                &mut mesh,
                pelvis + Vec3::Y * h + forward * 0.108,
                side,
                forward,
                width,
                depth,
                |_, i| jacket * shade * if (1..=4).contains(&i) { 0.38 } else { 1.0 },
            );
        }
        ring_strip(&mut mesh, base, 5);
        mesh
    }
}

fn knee_position(hip: Vec3, ankle: Vec3, forward: Vec3) -> Vec3 {
    let line = (ankle - hip).normalize_or(-Vec3::Y);
    let span = hip.distance(ankle).clamp(0.12, LEG_LENGTH_M - 0.009);
    let thigh: f32 = 0.485;
    let shin: f32 = LEG_LENGTH_M - thigh;
    let along = (thigh * thigh + span * span - shin * shin) / (2.0 * span);
    let bend = (thigh * thigh - along * along).max(0.0).sqrt();
    let pole = (forward - line * forward.dot(line)).normalize_or(Vec3::X);
    hip + line * along + pole * bend
}

const RING: u32 = 12;

fn sleeve(mesh: &mut Mesh, [hip, knee, ankle]: [Vec3; 3], side: Vec3, cloth: [f32; 3]) {
    let lap = (hip - knee).normalize_or(Vec3::Y);
    let calf = (knee - ankle).normalize_or(Vec3::Y);
    let bent = (lap + calf).normalize_or(lap);
    let points = [
        (ankle + calf * 0.040, calf, 0.054, 0.060),
        (ankle + calf * 0.073, calf, 0.060, 0.064),
        (ankle.lerp(knee, 0.47), calf, 0.069, 0.078),
        (knee - calf * 0.045, bent, 0.066, 0.072),
        (knee, bent, 0.078, 0.085),
        (knee.lerp(hip, 0.20), lap, 0.082, 0.088),
        (knee.lerp(hip, 0.62), lap, 0.098, 0.106),
        (hip + lap * 0.038, lap, 0.106, 0.112),
    ];
    let base = mesh.vertices.len() as u32;
    for (j, (center, axis, width, depth)) in points.into_iter().enumerate() {
        let lateral = (side - axis * side.dot(axis)).normalize_or(side);
        let front = lateral.cross(axis).normalize_or(Vec3::Z);
        ring(mesh, center, lateral, front, width, depth, |a, i| {
            let fold = (a * 2.8 + j as f32 * 1.78).sin() * 0.046;
            let seam = if (i == 0 || i == RING / 2) && j > 1 {
                0.90
            } else {
                1.0
            };
            Vec3::from(cloth) * (1.0 + fold) * seam
        });
    }
    ring_strip(mesh, base, points.len() as u32);
}

fn boot(mesh: &mut Mesh, pose: Pose) {
    let (side, forward, up) = pose.axes();
    let outsole = Vec3::new(0.049, 0.045, 0.038);
    let leather = Vec3::new(0.188, 0.123, 0.077);
    let base = mesh.vertices.len() as u32;
    let profiles = [
        (0.010, 0.048, 0.134, 0.007, outsole),
        (0.027, 0.057, 0.146, 0.011, outsole),
        (0.045, 0.056, 0.145, 0.011, outsole),
        (0.058, 0.052, 0.143, 0.014, leather),
        (0.090, 0.051, 0.131, 0.008, leather),
        (0.123, 0.047, 0.102, -0.012, leather),
        (0.156, 0.048, 0.067, -0.041, leather),
        (0.216, 0.055, 0.066, -0.048, leather),
        (0.231, 0.054, 0.062, -0.048, outsole),
    ];
    for (height, width, length, shift, tint) in profiles {
        ring(
            mesh,
            pose.sole + up * height + forward * shift,
            side,
            forward,
            width,
            length,
            |a, i| {
                let wear = (a * 1.7 + height * 20.0).cos() * 0.08;
                let tread = if height < 0.045 && i % 2 == 0 {
                    0.80
                } else {
                    1.0
                };
                tint * (1.0 + wear) * tread
            },
        );
    }
    ring_strip(mesh, base, profiles.len() as u32);
    let lace = Vec3::new(0.254, 0.222, 0.171);
    for i in 0..4 {
        let s = i as f32;
        let center = pose.sole + up * (0.098 + 0.012 * s) + forward * (0.086 - 0.029 * s);
        let l = center + side * (0.027 + s * 0.001);
        let r = center - side * (0.027 + s * 0.001) + forward * 0.012;
        ribbon(mesh, l, r, up, forward * 0.004, lace);
    }
}

fn ribbon(mesh: &mut Mesh, a: Vec3, b: Vec3, normal: Vec3, width: Vec3, color: Vec3) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.extend(
        [a - width, a + width, b - width, b + width]
            .map(|p| Vertex::new(p, normal, color.to_array(), BOOT_SURFACE)),
    );
    mesh.indices
        .extend([base, base + 1, base + 2, base + 2, base + 1, base + 3]);
}

fn ring(
    mesh: &mut Mesh,
    center: Vec3,
    x: Vec3,
    z: Vec3,
    width: f32,
    length: f32,
    color: impl Fn(f32, u32) -> Vec3,
) {
    for i in 0..RING {
        let a = TAU * i as f32 / RING as f32;
        let (sin, cos) = a.sin_cos();
        let normal = (x * cos + z * sin).normalize_or(Vec3::Y);
        let p = center + x * (cos * width) + z * (sin * length);
        mesh.vertices
            .push(Vertex::new(p, normal, color(a, i).to_array(), BOOT_SURFACE));
    }
}

fn ring_strip(mesh: &mut Mesh, base: u32, rings: u32) {
    for row in 0..rings - 1 {
        for i in 0..RING {
            let a = base + row * RING + i;
            let b = base + row * RING + (i + 1) % RING;
            mesh.indices.extend([a, a + RING, b, b, a + RING, b + RING]);
        }
    }
    let end = base + (rings - 1) * RING;
    for i in 1..RING - 1 {
        mesh.indices
            .extend([base, base + i, base + i + 1, end, end + i + 1, end + i]);
    }
}

fn side_view(lane: Lane, eye: Vec3) -> View {
    let station = lane.local(eye.xz());
    let side = lane.point(station.x + 0.57, station.y + 2.35);
    let aim = lane.point(station.x - 0.07, station.y);
    let top = super::mud_k10::height(aim) + lane.depth(aim) * 0.76 + 0.15;
    View {
        eye: flat(side) + Vec3::Y * (top + 1.27),
        target: flat(aim) + Vec3::Y * top,
        fov: 38.0,
    }
}

fn follow_view(field: &Field, eye: Vec3, direction: Vec2) -> View {
    let right = Vec2::new(direction.y, -direction.x);
    let at = eye.xz() - direction * 2.62 + right * 0.85;
    let height = (eye.y + 0.44).max(field.support_at(at) + 1.35);
    View {
        eye: Vec3::new(at.x, height, at.y),
        target: eye - Vec3::Y * 0.72 + Vec3::new(direction.x, 0.0, direction.y) * 0.56,
        fov: 51.0,
    }
}

pub(super) fn capture_walk(
    path: &Path,
    world: &World,
    lane: Lane,
    render: &mut Graphics,
) -> Result<(), Box<dyn Error>> {
    replay_walk(path, world, lane, Some(render))
}

pub(super) fn replay_walk(
    path: &Path,
    world: &World,
    lane: Lane,
    mut render: Option<&mut Graphics>,
) -> Result<(), Box<dyn Error>> {
    if let Some(render) = &mut render {
        render.set_mud_vehicle(None);
    }
    let mut session = walking_session(world, lane)?;
    let field = Field::new(lane);
    let character = if render.is_some() {
        Some(
            Andreas::load()?
                .ok_or("the snow walk capture requires the mounted Oxide Andreas GLB")?,
        )
    } else {
        None
    };
    let mut locomotion = if character.is_some() {
        Some(
            LocomotionPlayer::load()
                .ok_or("the snow walk capture requires the Oxide HyperMotion clips")?,
        )
    } else {
        None
    };
    let mut eye = walker_entry(lane);
    let mut walk = Walking::default();
    let mut rig = BootRig::default();
    let mut walking = WalkReceipt::default();
    let mut captured_depth = 0.0;
    let mut captured_pull = false;
    let mut frames = 0;
    let mut mesh_revision = None;
    for tick in 0..1550 {
        let events = walk.player_tick(
            &mut eye,
            WalkInput {
                direction: lane.forward,
                ..WalkInput::default()
            },
            &mut session,
        )?;
        walking.record(lane, eye, &session, events);
        rig.update(eye, lane.forward, events.snow_plant, &field, &session);
        if let Some(locomotion) = &mut locomotion {
            locomotion.advance(events.speed_mps, STEP_S);
        }
        let authored_depth = lane.depth(eye.xz());
        let overview = tick % 15 == 0 && authored_depth > 0.16;
        let hero = authored_depth > captured_depth + 0.03;
        let profile = tick % 5 == 0 && authored_depth > 0.58;
        let pull = profile && rig.motion.deepest_cleared_sink_m > 0.55 && !captured_pull;
        captured_pull |= pull;
        if (overview || hero || profile)
            && let Some(render) = &mut render
        {
            let revision = session.snow_contact_revision();
            if mesh_revision != Some(revision) {
                render.set_snow_impact(&field.mesh(Some(&session)));
                mesh_revision = Some(revision);
            }
            let character = character
                .as_ref()
                .ok_or("missing Andreas rig for capture")?;
            let locomotion = locomotion
                .as_mut()
                .ok_or("missing Oxide locomotion for capture")?;
            let animation = character
                .motion_rig()
                .and_then(|motion_rig| locomotion.sample(motion_rig));
            render.set_walk_body(&character.mesh(rig.character_pose(), 0.0, animation.as_ref()));
            let time = tick as f32 * STEP_S;
            if overview || hero {
                let image = render.capture(follow_view(&field, eye, lane.forward), time)?;
                if hero {
                    captured_depth = authored_depth;
                    image.save(path.join("deep-snow-walk.png"))?;
                }
                if overview {
                    image.save(path.join(format!("walk-{tick:04}.png")))?;
                }
            }
            if profile {
                let image = render.capture(side_view(lane, eye), time)?;
                image.save(path.join(format!("boot-profile-{frames:04}.png")))?;
                frames += 1;
                if pull {
                    image.save(path.join("deep-snow-boot-pull.png"))?;
                }
            }
        }
        if walking.final_station_m > EXIT_M + 0.30 {
            break;
        }
    }
    if let Some(render) = render {
        render.set_walk_body(&Mesh::default());
        render.set_snow_impact(&field.mesh(Some(&session)));
        let p = lane.point(4.75, 2.55);
        let q = lane.point(3.65, 0.25);
        render
            .capture(
                View {
                    eye: flat(p) + Vec3::Y * (super::mud_k10::height(p) + 1.72),
                    target: flat(q) + Vec3::Y * (super::mud_k10::height(q) + 0.61),
                    fov: 52.0,
                },
                1.5,
            )?
            .save(path.join("deep-snow-walk-tracks.png"))?;
    }
    fs::write(
        path.join("deep-snow-walk.json"),
        serde_json::to_vec_pretty(&walking)?,
    )?;
    fs::write(
        path.join("deep-snow-boot-motion.json"),
        serde_json::to_vec_pretty(&rig.motion)?,
    )?;
    if rig.motion.contact_events < 7
        || rig.motion.deepest_cleared_sink_m < 0.55
        || rig.motion.peak_leg_span_m > LEG_LENGTH_M
        || !captured_pull
    {
        return Err(format!(
            "deep-snow gait gate failed: {}",
            serde_json::to_string(&rig.motion)?
        )
        .into());
    }
    println!(
        "Deep snow walk: {walking:?}; {} physically anchored boot plants and {} deep releases.",
        rig.motion.contact_events, rig.motion.cleared_deep_plants
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planted_sole_holds_its_mark_then_toe_clears_an_eighty_centimeter_cut() {
        let ground = |_| (0.0, 0.90);
        let mut rig = BootRig::default();
        rig.advance(Vec3::new(0.0, 1.8, 0.0), Vec2::Y, None, ground);
        rig.advance(
            Vec3::new(0.0, 1.8, 0.01),
            Vec2::Y,
            Some(SnowPlant {
                foot: 0,
                center: Vec2::new(-0.102, 0.085),
                forward: Vec2::Y,
                penetration_m: 0.80,
            }),
            ground,
        );
        for i in 2..62 {
            rig.advance(Vec3::new(0.0, 1.8, i as f32 * 0.01), Vec2::Y, None, ground);
        }
        assert_eq!(rig.pose[0].sole.xz(), Vec2::new(-0.102, 0.085));
        assert!((rig.pose[0].sole.y - 0.1).abs() < 1e-4);
        rig.advance(
            Vec3::new(0.0, 1.8, 0.62),
            Vec2::Y,
            Some(SnowPlant {
                foot: 1,
                center: Vec2::new(0.102, 0.695),
                forward: Vec2::Y,
                penetration_m: 0.80,
            }),
            ground,
        );
        for i in 63..105 {
            rig.advance(Vec3::new(0.0, 1.8, i as f32 * 0.01), Vec2::Y, None, ground);
        }
        assert!(rig.pose[0].sole.y > 1.05);
        assert_eq!(rig.motion.contact_events, 2);
        assert!(rig.motion.deepest_cleared_sink_m > 0.79);
        assert!(rig.motion.peak_toe_pitch_deg > 23.0);
        assert!(rig.motion.peak_leg_span_m < LEG_LENGTH_M);
        rig.mesh().validate().unwrap();
        rig.profile_mesh().validate().unwrap();
    }
}
