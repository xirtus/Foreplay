// SPDX-License-Identifier: MPL-2.0

//! World-solid contacts for wheel-raycast vehicles. Tire rays remain responsible
//! for road support. The swept chassis proxy finds side faces, ends, and tops.

use bevy_math::{Quat, Vec3};
use rapier3d::parry::{
    query::{NonlinearRigidMotion, cast_shapes_nonlinear, contact},
    shape::{ConvexPolyhedron, Cuboid},
};
use rapier3d::prelude::{Pose, Rot3, Vector};

use crate::vehicle::RaycastVehicle;

const CONTACT_SKIN_M: f32 = 0.004;

#[derive(Clone, Copy, Debug)]
pub struct ChassisProxy {
    pub center: Vec3,
    pub half: Vec3,
}

#[derive(Debug)]
pub struct VehicleObstacle {
    origin: Vec3,
    min: Vec3,
    max: Vec3,
    surface: ConvexPolyhedron,
}

#[derive(Clone, Copy, Debug)]
pub struct ObstacleImpact {
    pub obstacle_index: usize,
    pub fraction: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub normal_impulse_ns: f32,
}

impl VehicleObstacle {
    pub fn convex_hull(vertices: &[Vec3]) -> Option<Self> {
        if vertices.len() < 4 || vertices.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let min = vertices
            .iter()
            .copied()
            .fold(Vec3::splat(f32::INFINITY), Vec3::min);
        let max = vertices
            .iter()
            .copied()
            .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
        let origin = (min + max) * 0.5;
        let local: Vec<_> = vertices.iter().map(|v| vector(*v - origin)).collect();
        Some(Self {
            origin,
            min,
            max,
            surface: ConvexPolyhedron::from_convex_hull(&local)?,
        })
    }

    /// Resolve the first convex-solid encounter over the latest vehicle step.
    /// Both rotations are considered, so the front corner can hit while the
    /// chassis center advances along the barrier or stays almost stationary.
    pub fn constrain(
        obstacles: &[Self],
        vehicle: &mut RaycastVehicle,
        previous_position: Vec3,
        previous_rotation: Quat,
        chassis: ChassisProxy,
    ) -> Option<ObstacleImpact> {
        let current = vehicle.position;
        let rotation = vehicle.rotation;
        let displacement = current - previous_position;
        let rotation_delta = (rotation * previous_rotation.inverse()).to_scaled_axis();
        if obstacles.is_empty() || !displacement.is_finite() || !rotation_delta.is_finite() {
            return None;
        }
        let radius = chassis.half.length() + chassis.center.length() + CONTACT_SKIN_M;
        let bottom = previous_position.min(current) - Vec3::splat(radius);
        let top = previous_position.max(current) + Vec3::splat(radius);
        let shape = Cuboid::new(vector(chassis.half));
        let start = pose(
            previous_position + previous_rotation * chassis.center,
            previous_rotation,
        );
        let moving = NonlinearRigidMotion::new(
            start,
            vector(-chassis.center),
            vector(displacement),
            vector(rotation_delta),
        );
        let mut closest: Option<(ObstacleImpact, f32)> = None;
        for (index, obstacle) in obstacles.iter().enumerate() {
            if bottom.cmpgt(obstacle.max).any() || top.cmplt(obstacle.min).any() {
                continue;
            }
            let origin = pose(obstacle.origin, Quat::IDENTITY);
            let (fraction, normal, point, penetration) =
                match contact(&origin, &obstacle.surface, &start, &shape, 0.0)
                    .ok()
                    .flatten()
                    .filter(|hit| hit.dist < -0.001)
                {
                    Some(hit) => (0.0, vec3(hit.normal1), vec3(hit.point1), -hit.dist),
                    None => {
                        let fixed = NonlinearRigidMotion::constant_position(origin);
                        let Some(hit) = cast_shapes_nonlinear(
                            &fixed,
                            &obstacle.surface,
                            &moving,
                            &shape,
                            0.0,
                            1.0,
                            false,
                        )
                        .ok()
                        .flatten() else {
                            continue;
                        };
                        let normal = vec3(hit.normal1);
                        let point = obstacle.origin + vec3(hit.witness1);
                        let motion_at_contact =
                            displacement + rotation_delta.cross(point - previous_position);
                        if motion_at_contact.dot(normal) >= -1.0e-5 {
                            continue;
                        }
                        (hit.time_of_impact, normal, point, 0.0)
                    }
                };
            let normal = normal.normalize_or_zero();
            if normal == Vec3::ZERO || !point.is_finite() || !fraction.is_finite() {
                continue;
            }
            let hit = ObstacleImpact {
                obstacle_index: index,
                fraction,
                point,
                normal,
                normal_impulse_ns: 0.0,
            };
            if closest.as_ref().is_none_or(|(best, depth)| {
                fraction < best.fraction || (fraction == best.fraction && penetration > *depth)
            }) {
                closest = Some((hit, penetration));
            }
        }

        let (mut impact, penetration) = closest?;
        let t = impact.fraction.clamp(0.0, 1.0);
        vehicle.position =
            previous_position.lerp(current, t) + impact.normal * (CONTACT_SKIN_M + penetration);
        vehicle.rotation = previous_rotation.slerp(rotation, t);
        let arm = impact.point - vehicle.position;
        let normal = impact.normal;
        let velocity = vehicle.linear_velocity + vehicle.angular_velocity.cross(arm);
        let closing = -velocity.dot(normal);
        if closing > 0.0 {
            let inv_mass = vehicle.mass.max(1.0).recip();
            let inverse_rotation = vehicle.rotation.inverse();
            let inverse_inertia = |axis: Vec3| {
                vehicle.rotation * ((inverse_rotation * axis) / vehicle.inertia_diag.max(Vec3::ONE))
            };
            let effective_mass =
                |axis: Vec3| inv_mass + axis.dot(inverse_inertia(arm.cross(axis)).cross(arm));
            let restitution = if closing > 1.5 { 0.1 } else { 0.0 };
            impact.normal_impulse_ns = closing * (1.0 + restitution) / effective_mass(normal);
            let tangent_vel = velocity + normal * closing;
            let tangent = tangent_vel.normalize_or_zero();
            let friction = (tangent_vel.length() / effective_mass(tangent))
                .min(0.32 * impact.normal_impulse_ns);
            let impulse = normal * impact.normal_impulse_ns - tangent * friction;
            vehicle.angular_velocity += inverse_inertia(arm.cross(impulse));
            vehicle.linear_velocity += impulse * inv_mass;
        }
        Some(impact)
    }
}

fn vector(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}
fn vec3(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}
fn pose(position: Vec3, rotation: Quat) -> Pose {
    Pose::from_parts(
        vector(position),
        Rot3::from_xyzw(rotation.x, rotation.y, rotation.z, rotation.w),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obstacle_sweep_catches_a_fast_chassis_and_preserves_the_clearance_above_it() {
        let vertices = std::array::from_fn::<_, 8, _>(|i| {
            let top = i & 2 != 0;
            let half = if top { 0.19 } else { 0.42 };
            Vec3::new(
                if i & 1 == 0 { -half } else { half },
                if top { 0.74 } else { 0.0 },
                if i & 4 == 0 { -4.0 } else { 4.0 },
            )
        });
        let obstacle = VehicleObstacle::convex_hull(&vertices).unwrap();
        let chassis = ChassisProxy {
            center: Vec3::ZERO,
            half: Vec3::new(0.9, 0.5, 2.0),
        };
        let mut vehicle = RaycastVehicle {
            position: Vec3::new(3.0, 0.7, 0.0),
            linear_velocity: Vec3::X * 40.0,
            ..RaycastVehicle::default()
        };
        let hit = VehicleObstacle::constrain(
            std::slice::from_ref(&obstacle),
            &mut vehicle,
            Vec3::new(-3.0, 0.7, 0.0),
            Quat::IDENTITY,
            chassis,
        )
        .expect("a six-metre sweep cannot tunnel through the divider");
        assert!(
            hit.normal.x < -0.8 && hit.normal_impulse_ns > 10_000.0,
            "{hit:?}"
        );
        assert!(vehicle.position.x < -1.1, "{:?}", vehicle.position);
        assert!((0.25..0.4).contains(&hit.fraction), "{hit:?}");

        vehicle.position = Vec3::new(3.0, 3.0, 0.0);
        assert!(
            VehicleObstacle::constrain(
                &[obstacle],
                &mut vehicle,
                Vec3::new(-3.0, 3.0, 0.0),
                Quat::IDENTITY,
                chassis,
            )
            .is_none()
        );
    }
}
