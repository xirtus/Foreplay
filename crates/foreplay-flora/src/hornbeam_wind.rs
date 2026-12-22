// SPDX-License-Identifier: MPL-2.0
//! Forward kinematics on the same branch graph used to weld hornbeam wood.

use bevy_math::{Affine3A, Quat, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::grow::WoodKnot;

/// Adjacent growth knots and the weight of the second knot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HornbeamWindBinding {
    pub joints: [u32; 2],
    pub weight: f32,
}

impl HornbeamWindBinding {
    pub(super) fn joint(joint: usize) -> Self {
        Self {
            joints: [joint as u32; 2],
            weight: 0.0,
        }
    }

    pub(super) fn span(from: usize, to: usize, weight: f32) -> Self {
        if weight <= 0.0 {
            return Self::joint(from);
        }
        if weight >= 1.0 {
            return Self::joint(to);
        }
        Self {
            joints: [from as u32, to as u32],
            weight,
        }
    }
}

/// Rest-to-posed rigid transform, with a GPU storage-buffer array stride of 32.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct HornbeamWindPose {
    pub rotation: [f32; 4],
    pub translation: [f32; 4],
}

impl HornbeamWindPose {
    pub(crate) fn from_pivot(rotation: Quat, rest: Vec3, posed: Vec3) -> Self {
        Self {
            rotation: rotation.to_array(),
            translation: (posed - rotation * rest).extend(0.0).to_array(),
        }
    }

    pub(crate) fn transform_point(self, point: Vec3) -> Vec3 {
        Quat::from_array(self.rotation) * point
            + Vec3::from_array([
                self.translation[0],
                self.translation[1],
                self.translation[2],
            ])
    }
}

pub(crate) fn gust_load(time: f32, phase: f32, compliance: f32) -> f32 {
    let lag = 0.42 + 0.24 * compliance;
    let gust = (time * 1.24 - phase - lag).sin();
    let eddy = (time * 2.77 + phase * 0.57 - lag).sin();
    let fine = (time * 6.3 - phase * 2.1).sin();
    0.29 + 0.59 * gust + 0.25 * eddy + 0.16 * fine * compliance
}

#[derive(Clone, Copy, Debug)]
struct WindJoint {
    parent: Option<usize>,
    point: Vec3,
    offset: Vec3,
    axis: Vec3,
    bend: f32,
    compliance: f32,
    phase: f32,
    delay: f32,
    radius: f32,
    flex_length: f32,
    shoot: bool,
}

#[derive(Clone, Debug)]
pub struct HornbeamWindRig {
    joints: Vec<WindJoint>,
    strength: f32,
}

/// Largest pivot displacement from rest, in metres, within each radius class.
#[derive(Clone, Copy, Debug, Default)]
pub struct HornbeamWindSway {
    pub root: f32,
    pub thick: f32,
    pub twig: f32,
}

impl HornbeamWindRig {
    pub(super) fn new(
        knots: &[WoodKnot],
        scaffold_knots: usize,
        height: f32,
        wind: Vec3,
        placement: Affine3A,
    ) -> Self {
        let strength = (wind.length() / 0.78).clamp(0.0, 2.0);
        let airflow = placement.transform_vector3(wind).normalize_or(Vec3::X);
        let mut joints = Vec::<WindJoint>::with_capacity(knots.len());
        for (i, knot) in knots.iter().enumerate() {
            let shoot = i >= scaffold_knots;
            let point = placement.transform_point3(knot.point);
            let parent = knot.parent.map(|p| (p, joints[p]));
            let offset = parent.map_or(Vec3::ZERO, |(_, p)| point - p.point);
            let length = offset.length();
            let direction = offset.normalize_or(Vec3::Y);
            let crosswind = direction.cross(airflow);
            let axis = crosswind.normalize_or(direction.any_orthonormal_vector());
            // The section moment for round wood grows with r^4. Saturate the
            // response at small radii and integrate curvature over each span.
            let radius = parent.map_or(knot.radius, |(_, p)| {
                p.radius.min(knot.radius * 1.65).max(knot.radius)
            });
            let compliance = 1.0 / (1.0 + (radius / 0.0065).powi(4));
            let prior_flex = parent
                .filter(|(_, p)| p.shoot == shoot)
                .map_or(0.0, |(_, p)| p.flex_length);
            let flex_length = prior_flex + length * compliance;
            // Growth can leave slender scaffold limbs several metres long.
            // Diminish accumulated curvature over those spans and allow the
            // shorter, genuinely fine new shoots a larger local response.
            let curvature = if shoot {
                0.88 * compliance / (1.0 + flex_length)
            } else {
                0.049 * compliance / (1.0 + 0.48 * flex_length * flex_length)
            };
            let exposure = ((knot.point.y + 0.3) / height).clamp(0.0, 1.0).sqrt();
            joints.push(WindJoint {
                parent: knot.parent,
                point,
                offset,
                axis,
                bend: (0.00038 + curvature) * length * exposure * crosswind.length() * strength,
                compliance,
                phase: point.dot(Vec3::new(0.42, 0.09, 0.26)),
                delay: parent.map_or(0.0, |(_, p)| p.delay + length * 0.082),
                radius: knot.radius,
                flex_length,
                shoot,
            });
        }
        Self { joints, strength }
    }

    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    #[must_use]
    pub fn strength(&self) -> f32 {
        self.strength
    }

    /// One parent-first walk per frame. A child's base always inherits the
    /// parent's pose. Its half-angle advances the beam centreline and its
    /// full angle carries the end frame into the next span.
    pub fn sample(&self, time: f32, poses: &mut Vec<HornbeamWindPose>) {
        poses.clear();
        for joint in &self.joints {
            let Some(parent) = joint.parent else {
                poses.push(HornbeamWindPose::from_pivot(
                    Quat::IDENTITY,
                    joint.point,
                    joint.point,
                ));
                continue;
            };
            let parent_pose = poses[parent];
            let parent_rotation = Quat::from_array(parent_pose.rotation);
            let time = time - joint.delay;
            let load = gust_load(time, joint.phase, joint.compliance);
            let angle = (joint.bend * load).clamp(-0.23, 0.23);
            let half = Quat::from_axis_angle(joint.axis, angle * 0.5);
            let rotation = (parent_rotation * half * half).normalize();
            let anchor = parent_pose.transform_point(self.joints[parent].point);
            let end = anchor + parent_rotation * (half * joint.offset);
            poses.push(HornbeamWindPose::from_pivot(rotation, joint.point, end));
        }
    }

    #[must_use]
    pub fn sway(&self, poses: &[HornbeamWindPose]) -> HornbeamWindSway {
        let mut sway = HornbeamWindSway::default();
        for (joint, pose) in self.joints.iter().zip(poses) {
            let distance = joint.point.distance(pose.transform_point(joint.point));
            if joint.parent.is_none() {
                sway.root = sway.root.max(distance);
            }
            if joint.radius >= 0.060 {
                sway.thick = sway.thick.max(distance);
            }
            if joint.radius <= 0.004 {
                sway.twig = sway.twig.max(distance);
            }
        }
        sway
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hornbeam_wind_inherits_parent_poses_and_bends_thin_wood_more() {
        let knot = |point, radius, parent| WoodKnot {
            point,
            radius,
            parent,
        };
        let knots = [
            knot(Vec3::ZERO, 0.16, None),
            knot(Vec3::Y, 0.09, Some(0)),
            knot(Vec3::Y * 2.0, 0.07, Some(1)),
            knot(Vec3::Y + Vec3::Z * 0.35, 0.004, Some(1)),
            knot(Vec3::Y + Vec3::Z * 0.62, 0.002, Some(3)),
        ];
        let rig = HornbeamWindRig::new(&knots, 3, 2.0, Vec3::X * 0.78, Affine3A::IDENTITY);
        let mut poses = Vec::new();
        rig.sample(2.0, &mut poses);
        let sway = rig.sway(&poses);
        assert_eq!(sway.root, 0.0);
        assert!(sway.thick < 0.004 && sway.twig > sway.thick * 12.0);
        // The endpoint cannot outrun its parent or change the segment length.
        for (i, knot) in knots.iter().enumerate().skip(1) {
            let parent = knot.parent.unwrap();
            let a = poses[parent].transform_point(knots[parent].point);
            let b = poses[i].transform_point(knot.point);
            assert!((a.distance(b) - knots[parent].point.distance(knot.point)).abs() < 1.0e-5);
        }
        let original = poses.clone();
        rig.sample(3.1, &mut poses);
        assert_ne!(original, poses);
        rig.sample(2.0, &mut poses);
        assert_eq!(original, poses);
        let still = HornbeamWindRig::new(&knots, 3, 2.0, Vec3::ZERO, Affine3A::IDENTITY);
        still.sample(2.0, &mut poses);
        assert!(
            knots
                .iter()
                .zip(&poses)
                .all(|(knot, pose)| pose.transform_point(knot.point).distance(knot.point) < 1.0e-6)
        );
    }
}
