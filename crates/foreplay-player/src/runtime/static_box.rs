// SPDX-License-Identifier: MPL-2.0
//! Shared static cuboid contract for native Rapier, cube previews and
//! axis-aligned headless queries. Positions are world-space metres as in
//! the existing player scene loader. Rotation is IR Quat(x,y,z,w).

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_ir::{IrNode, IrValue, NodeId};
use foreplay_physics::{BodyType, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D};

#[derive(Debug, Clone, Copy)]
pub(crate) struct StaticBox {
    centre: Vec3,
    rotation: Quat,
    half: Vec3,
}

fn vector(node: &IrNode, key: &str, default: Vec3) -> Option<Vec3> {
    let v = match node.properties.get(key) {
        None => default,
        Some(IrValue::Vec3(v)) => Vec3::from_array(*v),
        _ => return None,
    };
    v.is_finite().then_some(v)
}

impl StaticBox {
    pub(crate) fn from_node(node: &IrNode) -> Option<Self> {
        if node.class_name != "StaticBody3D" {
            return None;
        }
        let centre = vector(node, "position", Vec3::ZERO)?;
        let scale = vector(node, "scale", Vec3::ONE)?;
        // Native legacy scenes without dimensions used a 20 × 1 × 20 m
        // platform. Do not create that platform for spline-only rails or
        // procedural spans, or silently replace a malformed authored box.
        let local = if node.properties.contains_key("size") {
            vector(node, "size", Vec3::ZERO)? * 0.5
        } else if node.properties.contains_key("half_extents") {
            vector(node, "half_extents", Vec3::ZERO)?
        } else if node.properties.contains_key("grind_spline")
            || node.properties.contains_key("span_m")
        {
            return None;
        } else {
            Vec3::new(10., 0.5, 10.)
        };
        let half = (local * scale).abs();
        if half.min_element() <= 0. || !(half * 2.).is_finite() {
            return None;
        }
        let rotation = match node.properties.get("rotation") {
            None => Quat::IDENTITY,
            Some(IrValue::Quat(v)) => {
                let q = Quat::from_array(*v);
                let n = q.length_squared();
                if !n.is_finite() {
                    return None;
                }
                if n > 1e-6 {
                    q.normalize()
                } else {
                    Quat::IDENTITY
                }
            }
            _ => return None,
        };
        let shape = Self {
            centre,
            rotation,
            half,
        };
        let (min, max) = shape.aabb();
        (min.is_finite() && max.is_finite() && min.cmplt(max).all()).then_some(shape)
    }

    pub(crate) fn aabb(self) -> (Vec3, Vec3) {
        let world = (self.rotation * Vec3::X).abs() * self.half.x
            + (self.rotation * Vec3::Y).abs() * self.half.y
            + (self.rotation * Vec3::Z).abs() * self.half.z;
        (self.centre - world, self.centre + world)
    }

    pub(super) fn model(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.half * 2., self.rotation, self.centre)
    }

    pub(super) fn install(self, space: &mut RapierSpace3D, id: NodeId) {
        space.add_rigid_body(
            id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: self.centre,
                rotation: self.rotation,
                mass: 0.,
                ..Default::default()
            },
        );
        space
            .add_collider(
                id,
                ShapeConfig3D::Cuboid {
                    half_extents: self.half,
                },
                0.5,
                0.5,
                1,
                1,
            )
            .expect("newly registered body");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrScene;

    fn node(properties: &str) -> IrNode {
        let text = format!(
            "[foreplay_scene name=\"Box\" format=1]\n[node id=\"1:1\" name=\"Step\" type=\"StaticBody3D\"]\n{properties}"
        );
        IrScene::from_fscn_str(&text)
            .unwrap()
            .nodes
            .into_values()
            .next()
            .unwrap()
    }

    #[test]
    fn rotation_scale_and_real_raycast_match_preview() {
        let n = node(
            "position = Vec3(5.0, 2.0, 0.0)\nsize = Vec3(3.0, 0.5, 1.0)\nscale = Vec3(-2.0, 2.0, 1.0)\nrotation = Quat(0.0, 1.0, 0.0, 1.0)",
        );
        let shape = StaticBox::from_node(&n).unwrap();
        let (lo, hi) = shape.aabb();
        assert!(lo.distance(Vec3::new(4.5, 1.5, -3.)) < 1e-5);
        assert!(hi.distance(Vec3::new(5.5, 2.5, 3.)) < 1e-5);
        assert!(
            shape
                .model()
                .transform_point3(Vec3::splat(0.5))
                .distance(Vec3::new(5.5, 2.5, -3.))
                < 1e-5
        );
        let mut space = RapierSpace3D::new();
        shape.install(&mut space, n.id);
        space.step(1. / 60.);
        let ray = |x, z| {
            space
                .direct_state()
                .intersect_ray(Vec3::new(x, 4., z), Vec3::new(x, 0., z), 1, &[])
        };
        let hit = ray(5., 2.8).unwrap();
        assert_eq!(hit.body_id, Some(n.id));
        assert!((hit.point.y - 2.5).abs() < 1e-5);
        assert!(ray(5.6, 0.).is_none());
    }

    #[test]
    fn fallback_is_distinct_from_invalid_geometry() {
        let default = StaticBox::from_node(&node("")).unwrap();
        assert_eq!(default.half, Vec3::new(10., 0.5, 10.));
        assert_eq!(
            StaticBox::from_node(&node("half_extents = Vec3(1.0, 2.0, 3.0)"))
                .unwrap()
                .half,
            Vec3::new(1., 2., 3.)
        );
        for field in [
            "size = Vec3(1.0, 0.0, 1.0)",
            "scale = Vec3(0.0, 1.0, 1.0)",
            "size = 4",
            "grind_spline = []",
            "span_m = 200.0",
        ] {
            assert!(StaticBox::from_node(&node(field)).is_none(), "{field}");
        }
        let mut invalid = node("");
        invalid
            .properties
            .insert("position".into(), IrValue::Vec3([0., f32::NAN, 0.]));
        assert!(StaticBox::from_node(&invalid).is_none());
    }
}
