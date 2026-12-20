// SPDX-License-Identifier: MPL-2.0
//! First-person traversal of authored RockForge terrain using the player capsule.

use bevy_math::{Vec2, Vec3};
use foreplay_ir::{IrValue, NodeId};
use foreplay_physics::ShapeConfig3D;

use crate::runtime::PlayerRuntime;

const RADIUS: f32 = 0.27;
const HALF_HEIGHT: f32 = 0.49;
const EYE_OFFSET: f32 = 0.79;

#[derive(Debug)]
pub struct RockForgeWalk {
    camera: NodeId,
    yaw: f32,
    pitch: f32,
    shape: rapier3d::prelude::SharedShape,
}

impl RockForgeWalk {
    pub fn start(player: &mut PlayerRuntime) -> Result<Option<Self>, String> {
        let Some((camera, spawn, forward)) = player
            .scene_tree
            .active_scene
            .nodes
            .values()
            .find_map(|node| {
                if node.class_name != "Camera3D" {
                    return None;
                }
                let IrValue::Vec3(spawn) = node.properties.get("walk_spawn")? else {
                    return None;
                };
                let forward = match node.properties.get("walk_forward") {
                    Some(IrValue::Vec3(direction)) => Vec3::from_array(*direction),
                    _ => Vec3::X,
                };
                Some((node.id, Vec3::from_array(*spawn), forward))
            })
        else {
            return Ok(None);
        };
        if !spawn.is_finite() || !forward.is_finite() || forward.x.abs() + forward.z.abs() < 0.001 {
            return Err("RockForge walk camera has an invalid spawn or heading".into());
        }
        if !player.authored_terrain_diagnostics().is_empty() {
            return Err(format!(
                "RockForge walk terrain failed: {:?}",
                player.authored_terrain_diagnostics()
            ));
        }
        player.physics_space.step(1.0 / 60.0);
        let floor = player
            .physics_space
            .direct_state()
            .intersect_ray(spawn + Vec3::Y * 1.15, spawn - Vec3::Y * 1.75, 1, &[])
            .ok_or("RockForge walk spawn has no terrain support")?;
        let controller = &mut player.character_controller;
        controller.position = floor.point + Vec3::Y * (HALF_HEIGHT + RADIUS + 0.018);
        controller.velocity = Vec3::ZERO;
        controller.step_height = 0.16;
        controller.floor_snap_length = 0.17;
        let walk = Self {
            camera,
            yaw: forward.z.atan2(forward.x),
            pitch: 0.0,
            shape: ShapeConfig3D::CapsuleY {
                half_height: HALF_HEIGHT,
                radius: RADIUS,
            }
            .to_shared_shape(),
        };
        walk.update_camera(player);
        Ok(Some(walk))
    }

    pub fn look(&mut self, movement: Vec2) {
        self.yaw += movement.x * 0.0026;
        self.pitch = (self.pitch - movement.y * 0.0026).clamp(-1.45, 1.45);
    }

    pub fn advance(&self, player: &mut PlayerRuntime, movement: Vec2, hurry: bool, delta: f32) {
        let (sin, cos) = self.yaw.sin_cos();
        let forward = Vec2::new(cos, sin);
        let right = Vec2::new(-sin, cos);
        let velocity = (forward * movement.y + right * movement.x).clamp_length_max(1.0)
            * if hurry { 3.7 } else { 2.45 };
        self.move_world(player, velocity, delta);
        self.update_camera(player);
    }

    /// Move the same live capsule in a scripted world direction for fixture verification.
    pub fn move_world(&self, player: &mut PlayerRuntime, velocity: Vec2, delta: f32) {
        let controller = &mut player.character_controller;
        let fall_speed = if controller.is_on_floor() {
            -0.75
        } else {
            (controller.velocity.y - 9.81 * delta).min(-0.75).max(-18.0)
        };
        controller.velocity = Vec3::new(velocity.x, fall_speed, velocity.y);
        controller.move_and_slide(delta, &player.physics_space, &self.shape);
    }

    fn update_camera(&self, player: &mut PlayerRuntime) {
        let (yaw_sin, yaw_cos) = self.yaw.sin_cos();
        let (pitch_sin, pitch_cos) = self.pitch.sin_cos();
        let forward = Vec3::new(yaw_cos * pitch_cos, pitch_sin, yaw_sin * pitch_cos);
        let eye = player.character_controller.position + Vec3::Y * EYE_OFFSET;
        if let Some(camera) = player.scene_tree.active_scene.nodes.get_mut(&self.camera) {
            camera
                .properties
                .insert("position".into(), IrValue::Vec3(eye.to_array()));
            camera
                .properties
                .insert("target".into(), IrValue::Vec3((eye + forward).to_array()));
        }
    }
}
