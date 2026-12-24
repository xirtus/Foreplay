//! The shared avatar owns Oxide's movement. This adapter gives it the same
//! authored collision, committed builds, and water that the island presents.

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_gameplay::{
    Avatar, AvatarEvent, AvatarInput, AvatarMode, AvatarTuning, SIM_DT, SIM_HZ, Surface,
    WaterSample, WorldQuery,
};

use super::watershed::BankFooting;
use super::{
    GRAVITY_MPS2, MstMapId, OxideCollisionWorld, PLAYER_RADIUS_M, PlacedStructure,
    STEP_UP_HEIGHT_M, audio, ray_tri_down_xz, water,
};

const YAW_OFFSET: f32 = std::f32::consts::PI;

#[derive(Debug)]
pub(super) struct OxideAvatar {
    body: Avatar,
    accumulated_s: f64,
    tick: u64,
    pending_jump: bool,
    pending_wingsuit: bool,
    pending_jetpack: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Pose {
    pub(super) pos: Vec3,
    pub(super) vel: Vec3,
    pub(super) yaw: f32,
    pub(super) grounded: bool,
    pub(super) swimming: bool,
}

#[derive(Clone, Copy)]
pub(super) struct MovementInput {
    pub(super) avatar: AvatarInput,
    pub(super) jump_edge: bool,
    pub(super) speed_multiplier: f32,
    pub(super) action_velocity: Option<Vec2>,
}

#[derive(Default)]
pub(super) struct MovementEvents {
    pub(super) jumped: bool,
    pub(super) landing_speed: f32,
    pub(super) splash_speed: f32,
}

fn tuning() -> AvatarTuning {
    AvatarTuning {
        radius: PLAYER_RADIUS_M,
        walk: 4.6,
        sprint: 7.4,
        air_accel: 13.5,
        gravity: GRAVITY_MPS2,
        jump_speed: 7.2,
        step: STEP_UP_HEIGHT_M,
        swim: 3.6,
        swim_sprint: 4.5,
        ..AvatarTuning::default()
    }
}

impl OxideAvatar {
    pub(super) fn enter_car(&mut self) {
        if self.body.mode != foreplay_gameplay::AvatarMode::Driving {
            self.body.enter_vehicle();
        }
    }

    pub(super) fn exit_car(&mut self, position: Vec3, yaw: f32) {
        self.body
            .exit_vehicle(position, yaw + YAW_OFFSET, Vec3::ZERO);
    }

    pub(super) fn new(pos: Vec3, yaw: f32) -> Self {
        let mut body = Avatar::new(pos, yaw + YAW_OFFSET);
        body.tuning = tuning();
        Self {
            body,
            accumulated_s: 0.0,
            tick: 0,
            pending_jump: false,
            pending_wingsuit: false,
            pending_jetpack: false,
        }
    }

    pub(super) fn anim(&self) -> foreplay_gameplay::AnimState {
        self.body.anim()
    }

    pub(super) fn mode(&self) -> AvatarMode {
        self.body.mode
    }

    pub(super) fn sync_pose(&mut self, pose: Pose) {
        // A travel, saved pose restoration, or respawn can relocate the view
        // before the next movement tick. Drop transient actions at that boundary.
        if self.body.pos != pose.pos {
            self.reset_pose(pose.pos, pose.yaw);
            self.body.grounded = pose.grounded;
            self.body.set_external_mode(if pose.swimming {
                AvatarMode::Swim
            } else if pose.grounded {
                AvatarMode::Walk
            } else {
                AvatarMode::Air
            });
        }
        // Equipment, melee and fishing may author a facing or lunge after the
        // previous projection. Carry it into the next shared movement step.
        self.body.vel = pose.vel;
        self.face(pose.yaw);
    }

    pub(super) fn reset_pose(&mut self, pos: Vec3, yaw: f32) {
        let mut next = Self::new(pos, yaw);
        next.tick = self.tick;
        *self = next;
    }

    pub(super) fn face(&mut self, yaw: f32) {
        self.body.yaw = yaw + YAW_OFFSET;
    }

    pub(super) fn pose(&self) -> Pose {
        Pose {
            pos: self.body.pos,
            vel: self.body.vel,
            yaw: super::wrap_angle(self.body.yaw - YAW_OFFSET),
            grounded: self.body.grounded,
            swimming: matches!(self.body.mode, AvatarMode::Swim | AvatarMode::Dive),
        }
    }

    pub(super) fn step(
        &mut self,
        dt: f32,
        input: MovementInput,
        world: &World<'_>,
        footing: Option<BankFooting<'_>>,
    ) -> MovementEvents {
        self.pending_jump |= input.jump_edge;
        self.pending_wingsuit |= input.avatar.wingsuit;
        self.pending_jetpack |= input.avatar.jetpack;
        self.accumulated_s += f64::from(dt);
        let tick_s = 1.0 / f64::from(SIM_HZ);

        let mut events = MovementEvents::default();
        let base = tuning();
        self.body.tuning.walk = base.walk * input.speed_multiplier;
        self.body.tuning.sprint = base.sprint * input.speed_multiplier;
        self.body.tuning.crouch = base.crouch * input.speed_multiplier;
        self.body.tuning.swim = base.swim * input.speed_multiplier;
        self.body.tuning.swim_sprint = base.swim_sprint * input.speed_multiplier;
        // Existing melee and dodge warps supply their authored velocity while
        // the avatar still handles support, collision, and vertical motion.
        let ground_accel = if input.action_velocity.is_some() {
            0.0
        } else {
            base.accel
        };
        self.body.tuning.air_accel = if input.action_velocity.is_some() {
            0.0
        } else {
            base.air_accel
        };

        while self.accumulated_s >= tick_s {
            self.accumulated_s -= tick_s;
            self.tick += 1;
            let intent = AvatarInput {
                jump: std::mem::take(&mut self.pending_jump) || input.avatar.jump,
                wingsuit: std::mem::take(&mut self.pending_wingsuit),
                jetpack: std::mem::take(&mut self.pending_jetpack),
                ..input.avatar
            };
            if let Some(velocity) = input.action_velocity {
                self.body.vel.x = velocity.x;
                self.body.vel.z = velocity.y;
            }
            self.body.tuning.accel = ground_accel
                * footing.filter(|_| self.body.grounded).map_or(1.0, |bank| {
                    bank.acceleration_scale(world, self.body.pos, self.body.vel)
                });
            self.body
                .step_120hz(&intent, world, self.tick as f32 * SIM_DT);
            for event in self.body.events() {
                match *event {
                    AvatarEvent::Jumped | AvatarEvent::DoubleJumped => events.jumped = true,
                    AvatarEvent::Landed { speed }
                    | AvatarEvent::HardLanding { speed }
                    | AvatarEvent::LandingRoll { speed }
                    | AvatarEvent::Crashed { speed } => {
                        events.landing_speed = events.landing_speed.max(speed);
                    }
                    AvatarEvent::Splash { speed } => {
                        events.splash_speed = events.splash_speed.max(speed);
                    }
                    _ => {}
                }
            }
        }
        events
    }
}

pub(super) struct World<'a> {
    pub(super) collision: &'a OxideCollisionWorld,
    pub(super) pieces: &'a [PlacedStructure],
    pub(super) map: MstMapId,
    pub(super) reference_y: f32,
}

impl World<'_> {
    fn floor_at(&self, p: Vec3, min_y: f32) -> Option<f32> {
        let mut floor = self.collision.ground_height_at(p.x, p.z, p.y, min_y);
        for piece in self.pieces {
            if (p - piece.pos).with_y(0.0).length_squared() > 36.0 {
                continue;
            }
            let Some(mesh) = self.collision.build_meshes.get(&piece.category) else {
                continue;
            };
            let local = Quat::from_rotation_y(-piece.yaw) * (p - piece.pos);
            for &tri in &mesh.col_tris {
                let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
                if normal.y.abs() < 0.45 {
                    continue;
                }
                if let Some(y) = ray_tri_down_xz(local.x, local.z, tri) {
                    let height = y + piece.pos.y;
                    if height <= p.y && height >= min_y {
                        floor = Some(floor.map_or(height, |old| old.max(height)));
                    }
                }
            }
        }
        floor
    }

    fn push_body(&self, p: Vec3, radius: f32, height: f32) -> Vec2 {
        let mut adjusted = p;
        self.collision
            .push_out_walls_span(&mut adjusted, radius, height);
        for piece in self.pieces {
            if piece.pos.distance_squared(adjusted) > 36.0 {
                continue;
            }
            let Some(mesh) = self.collision.build_meshes.get(&piece.category) else {
                continue;
            };
            let rotation = Quat::from_rotation_y(piece.yaw);
            let mut local = rotation.inverse() * (adjusted - piece.pos);
            let foot = local.y + 0.05;
            let head = local.y + height;
            for &tri in &mesh.col_tris {
                let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
                OxideCollisionWorld::resolve_wall(tri, normal, foot, head, radius, &mut local);
            }
            adjusted = piece.pos + rotation * local;
        }
        Vec2::new(adjusted.x - p.x, adjusted.z - p.z)
    }
}

impl WorldQuery for World<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.collision
            .heightfield
            .sample_height(x, z)
            .unwrap_or(self.collision.water_level_y - 40.0)
    }

    fn ground_below(&self, p: Vec3) -> f32 {
        self.floor_at(p + Vec3::Y * 0.05, f32::NEG_INFINITY)
            .unwrap_or(self.collision.water_level_y - 40.0)
    }

    fn push_out(&self, p: Vec3, radius: f32) -> Vec2 {
        self.push_body(p, radius, 1.50)
    }

    fn blocked(&self, p: Vec3, radius: f32) -> bool {
        self.push_out(p, radius).length_squared() > 1e-8
    }

    fn push_out_span(&self, p: Vec3, radius: f32, height: f32) -> Vec2 {
        self.push_body(p, radius, height)
    }

    fn blocked_span(&self, p: Vec3, radius: f32, height: f32) -> bool {
        self.push_out_span(p, radius, height).length_squared() > 1e-8
    }

    fn solid(&self, p: Vec3) -> bool {
        // A high roof in the same column must not fill a cavern with solid
        // matter. Query the nearby floor and the actual collider instead.
        self.blocked_span(p, 0.05, 0.08) || self.floor_at(p + Vec3::Y * 0.30, p.y + 0.02).is_some()
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        let position = Vec3::new(x, self.reference_y, z);
        match self
            .collision
            .ground_surface_at(position, self.map, false, self.pieces)
        {
            audio::SurfaceKind::Concrete | audio::SurfaceKind::Wood => Surface::Cobble,
            audio::SurfaceKind::Grass => Surface::Grass,
            audio::SurfaceKind::Rock => Surface::Rock,
            audio::SurfaceKind::Sand | audio::SurfaceKind::Snow => Surface::Sand,
            audio::SurfaceKind::Water => Surface::Shallows,
            audio::SurfaceKind::Default => Surface::Dirt,
        }
    }

    fn water(&self, x: f32, z: f32, t: f32) -> Option<WaterSample> {
        self.water_at(Vec3::new(x, self.reference_y, z), t)
    }

    fn water_at(&self, p: Vec3, _t: f32) -> Option<WaterSample> {
        let sample = water::locomotion_water(self.collision, p)?;
        Some(WaterSample {
            height: sample.surface_height,
            normal: Vec3::from_array(sample.normal),
            flow: Vec2::new(sample.flow_velocity[0], sample.flow_velocity[2]),
            breaking: sample.breaking_intensity,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::oxide_mst_view::Heightfield;

    fn terrain(heights: [f32; 3]) -> OxideCollisionWorld {
        OxideCollisionWorld {
            heightfield: Arc::new(Heightfield {
                width: 3,
                height: 2,
                origin: Vec3::new(-12.0, 0.0, -24.0),
                step_x: 12.0,
                step_z: 48.0,
                heights: heights.repeat(2),
                road_detail: None,
            }),
            water_level_y: 0.0,
            tris: Vec::new(),
            normals: Vec::new(),
            tri_surfaces: Vec::new(),
            grid: Default::default(),
            large_tris: Vec::new(),
            bounds_min: Vec2::splat(-24.0),
            bounds_max: Vec2::splat(24.0),
            build_meshes: Default::default(),
            watershed_site: Default::default(),
        }
    }

    fn frame(
        avatar: &mut OxideAvatar,
        collision: &OxideCollisionWorld,
        dt: f32,
        input: AvatarInput,
        jump_edge: bool,
    ) -> MovementEvents {
        let world = World {
            collision,
            pieces: &[],
            map: MstMapId::MstProIsland,
            reference_y: avatar.pose().pos.y,
        };
        avatar.step(
            dt,
            MovementInput {
                avatar: input,
                jump_edge,
                speed_multiplier: 1.0,
                action_velocity: None,
            },
            &world,
            None,
        )
    }

    #[test]
    fn short_frame_jump_edge_is_retained_until_the_next_step() {
        let collision = terrain([2.0; 3]);
        let mut avatar = OxideAvatar::new(Vec3::Y * 2.0, 0.0);
        assert!(!frame(&mut avatar, &collision, 0.002, AvatarInput::default(), true).jumped);
        assert_eq!(avatar.mode(), AvatarMode::Walk);
        assert!(
            frame(
                &mut avatar,
                &collision,
                SIM_DT,
                AvatarInput::default(),
                false
            )
            .jumped
        );
        assert_eq!(avatar.mode(), AvatarMode::Air);
        let mut landing = 0.0_f32;
        for _ in 0..120 {
            let events = frame(
                &mut avatar,
                &collision,
                SIM_DT,
                AvatarInput::default(),
                false,
            );
            landing = landing.max(events.landing_speed);
        }
        assert!(landing > 2.0);
        assert!(avatar.pose().grounded);
        assert_eq!(avatar.pose().pos.y, 2.0);
    }

    #[test]
    fn the_authored_shore_transitions_between_walk_and_swim() {
        let collision = terrain([2.0, -3.0, -3.0]);
        let start = Vec3::new(-11.5, 0.0, 0.0);
        let start = start.with_y(
            collision
                .heightfield
                .sample_height(start.x, start.z)
                .unwrap(),
        );
        let mut avatar = OxideAvatar::new(start, 0.0);
        let shore = AvatarInput {
            mv: Vec2::X,
            ..Default::default()
        };
        for _ in 0..600 {
            frame(&mut avatar, &collision, SIM_DT, shore, false);
            if avatar.pose().swimming {
                break;
            }
        }
        assert_eq!(avatar.mode(), AvatarMode::Swim, "{:?}", avatar.pose().pos);
        assert!(!avatar.pose().grounded);

        let inland = AvatarInput {
            mv: -Vec2::X,
            ..Default::default()
        };
        for _ in 0..720 {
            frame(&mut avatar, &collision, SIM_DT, inland, false);
            if avatar.pose().grounded && avatar.pose().pos.y > 0.5 {
                break;
            }
        }
        assert_eq!(avatar.mode(), AvatarMode::Walk, "{:?}", avatar.pose().pos);
        assert!(avatar.pose().grounded && avatar.pose().pos.y > 0.5);
    }

    #[test]
    fn running_off_a_level_requires_a_separate_wingsuit_press() {
        let mut collision = terrain([1.0; 3]);
        let left = Vec3::new(-10.0, 8.0, -4.0);
        let right = Vec3::new(-2.0, 8.0, 4.0);
        collision.tris = vec![
            [left, left.with_z(4.0), right],
            [left, right, right.with_z(-4.0)],
        ];
        collision.normals = vec![Vec3::Y; 2];
        collision.tri_surfaces = vec![audio::SurfaceKind::Rock; 2];
        collision.large_tris = vec![0, 1];

        let mut avatar = OxideAvatar::new(Vec3::new(-6.0, 8.0, 0.0), -YAW_OFFSET * 0.5);
        let run = AvatarInput {
            mv: Vec2::X,
            sprint: true,
            ..Default::default()
        };
        for _ in 0..180 {
            frame(&mut avatar, &collision, SIM_DT, run, false);
            if avatar.mode() == AvatarMode::Air {
                break;
            }
        }
        assert_eq!(avatar.mode(), AvatarMode::Air);
        assert!(avatar.pose().pos.x > -2.0);
        for _ in 0..6 {
            frame(&mut avatar, &collision, SIM_DT, run, false);
            assert_eq!(avatar.mode(), AvatarMode::Air);
        }
        frame(
            &mut avatar,
            &collision,
            SIM_DT,
            AvatarInput {
                wingsuit: true,
                ..run
            },
            false,
        );
        assert_eq!(avatar.mode(), AvatarMode::Wingsuit);
        assert!(!avatar.pose().swimming);
    }
}
