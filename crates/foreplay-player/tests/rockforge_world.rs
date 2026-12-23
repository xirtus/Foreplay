// SPDX-License-Identifier: MPL-2.0

use bevy_math::Vec3;
use foreplay_core::sdf_caves::SdfField;
use foreplay_ir::{
    NodeId,
    rock_recipe::{RockFormation, RockOutput, RockRecipe},
};
use foreplay_physics::{
    BodyType, CharacterBody3D, Collider3D, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D,
};
use foreplay_terrain::rockforge::{RockCaveField, RockPassage};

struct Ridge;

impl SdfField for Ridge {
    fn sample(&self, point: Vec3) -> f32 {
        ((point - Vec3::Y).abs() - Vec3::new(3.8, 2.6, 3.1)).max_element()
    }
}

#[test]
fn rockforge_tunnel_portals_and_chunk_seams_pass_a_two_way_capsule_walk() {
    let mut recipe = RockRecipe::preset(RockFormation::Limestone, 8.0, 5.2, 93);
    recipe.output = RockOutput::Tunnel;
    let passage = RockPassage {
        waypoints: vec![Vec3::new(-5.0, 0.0, 0.0), Vec3::new(5.0, 0.0, 0.0)],
        half_width_m: 0.9,
        headroom_m: 2.0,
        vault_rise_m: 0.30,
        flat_floor_allowance_m: 0.15,
    };
    let field = RockCaveField::new(Ridge, vec![passage], &recipe).unwrap();
    let mut scheduler = RockCaveField::<Ridge>::scheduler(0.20, 16);
    for z in -1..=0 {
        for y in -1..=0 {
            for x in -1..=0 {
                scheduler.request_chunk([x, y, z]);
            }
        }
    }
    let mut space = RapierSpace3D::new();
    let static_body = RigidBodyConfig3D {
        body_type: BodyType::Fixed,
        ..Default::default()
    };
    let mut surfaces = 0;
    for (n, coord) in scheduler.step_frame(&field).into_iter().enumerate() {
        let mesh = scheduler.get_chunk(coord).unwrap();
        if mesh.is_empty() {
            continue;
        }
        let id = NodeId::new(n as u32 + 1, 1).unwrap();
        space.add_rigid_body(id, &static_body);
        space.add_collider(
            id,
            ShapeConfig3D::TriMesh {
                vertices: mesh.positions.clone(),
                indices: mesh
                    .indices
                    .chunks_exact(3)
                    .map(|tri| [tri[0], tri[1], tri[2]])
                    .collect(),
            },
            0.0,
            0.7,
            1,
            1,
        );
        surfaces += mesh.triangle_count();
    }
    assert!(surfaces > 1000);
    let approach = NodeId::new(50, 1).unwrap();
    space.add_rigid_body(approach, &static_body);
    space.add_collider(
        approach,
        ShapeConfig3D::WorldBoundaryPlane {
            normal: Vec3::Y,
            d: -0.15,
        },
        0.0,
        0.7,
        1,
        1,
    );
    let dt = 1.0 / 60.0;
    space.step(dt);
    let mut avatar = CharacterBody3D::new(
        NodeId::new(100, 1).unwrap(),
        Vec3::new(-4.4, 0.69, 0.0),
        Collider3D::Sphere { radius: 0.28 },
    )
    .with_shape(ShapeConfig3D::CapsuleY {
        half_height: 0.5,
        radius: 0.28,
    });
    let walk = |avatar: &mut CharacterBody3D, space: &mut RapierSpace3D, direction: f32| {
        for _ in 0..216 {
            avatar.velocity = Vec3::new(direction * 2.5, -0.4, 0.0);
            avatar.move_and_slide_rapier(dt, space);
            assert!(avatar.position.z.abs() < 0.10);
            assert!(
                (0.50..=1.05).contains(&avatar.position.y),
                "{:?}",
                avatar.position
            );
        }
    };
    walk(&mut avatar, &mut space, 1.0);
    assert!(
        avatar.position.x > 4.15,
        "forward route stopped at {:?}",
        avatar.position
    );
    walk(&mut avatar, &mut space, -1.0);
    assert!(
        avatar.position.x < -4.15,
        "reverse route stopped at {:?}",
        avatar.position
    );
}
