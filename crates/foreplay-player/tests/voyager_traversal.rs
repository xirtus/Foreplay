// SPDX-License-Identifier: MPL-2.0
//! IR → session AABBs → Rapier → character traversal → dynamic rollback.
//! The course test supplies only intent, timing and platform motion. Every
//! landing, action and body position comes from the physical planner/solver.

use bevy_math::Vec3;
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_physics::{
    rapier_backend::{
        BodyType, HotswapPhysicsBridge3D as Bridge, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D,
    },
    traversal::{Crossing, TraversalAgent, TraversalPlan},
};
use foreplay_player::{FIXED_DT_120HZ as DT, HydratedGameSession as Session};

const TEXT: &str = include_str!("../../../templates/saltworks-crossing/saltworks.fscn");

fn vector(node: &IrNode, key: &str) -> Vec3 {
    let IrValue::Vec3(v) = node.properties[key] else {
        panic!("missing {key}")
    };
    Vec3::from_array(v)
}

fn named<'a>(session: &'a Session, name: &str) -> &'a IrNode {
    session
        .scene
        .nodes
        .values()
        .find(|n| n.name == name)
        .unwrap()
}

struct Course {
    session: Session,
    world: RapierSpace3D,
    body: NodeId,
    agent: TraversalAgent,
    forward: Vec3,
}

impl Course {
    fn new(session: Session) -> Self {
        let mut world = RapierSpace3D::with_gravity(session.physics_world.gravity);
        let static_nodes = session
            .scene
            .nodes
            .values()
            .filter(|n| n.class_name == "StaticBody3D");
        let boxes = &session.physics_world.static_aabbs;
        assert_eq!(static_nodes.clone().count(), boxes.len());
        for (node, b) in static_nodes.zip(boxes) {
            let position = (b.min + b.max) * 0.5;
            assert!(position.distance(vector(node, "position")) < 1e-5);
            let movable = node.groups.iter().any(|g| g == "movable");
            let body_type = if movable {
                BodyType::KinematicVelocityBased
            } else {
                BodyType::Fixed
            };
            world.add_rigid_body(
                node.id,
                &RigidBodyConfig3D {
                    position,
                    body_type,
                    ..Default::default()
                },
            );
            world
                .add_collider(
                    node.id,
                    ShapeConfig3D::Cuboid {
                        half_extents: (b.max - b.min) * 0.5,
                    },
                    0.,
                    0.5,
                    b.collision_layer,
                    1,
                )
                .unwrap();
        }
        let courier = named(&session, "Courier");
        let body = courier.id;
        let scalar = |k: &str| match courier.properties[k] {
            IrValue::F64(v) => v as f32,
            _ => panic!("missing {k}"),
        };
        let agent = TraversalAgent {
            actor: Some(body),
            radius: scalar("capsule_radius"),
            height: scalar("capsule_height"),
            ..Default::default()
        };
        let forward = vector(courier, "forward");
        world.add_rigid_body(
            body,
            &RigidBodyConfig3D {
                position: vector(courier, "position") + Vec3::Y * (agent.height * 0.5),
                body_type: BodyType::KinematicVelocityBased,
                ..Default::default()
            },
        );
        world
            .add_collider(
                body,
                ShapeConfig3D::CapsuleY {
                    radius: agent.radius,
                    half_height: agent.height * 0.5 - agent.radius,
                },
                0.,
                0.5,
                1,
                1,
            )
            .unwrap();
        world.step(DT);
        Self {
            session,
            world,
            body,
            agent,
            forward,
        }
    }

    fn feet(&self) -> Vec3 {
        self.world.get_body_position(self.body).unwrap() - Vec3::Y * (self.agent.height * 0.5)
    }

    fn begin(&self) -> TraversalPlan {
        self.agent
            .plan(&self.world, self.feet(), self.forward)
            .expect("expected crossing")
    }

    fn step(&mut self, route: TraversalPlan, tick: u32) -> bool {
        let Some(target) = route.advance(&self.world, tick as f32 / 60., (tick + 1) as f32 / 60.)
        else {
            self.world.set_body_velocity(self.body, Vec3::ZERO);
            return false;
        };
        self.world
            .set_body_velocity(self.body, (target - self.feet()) / DT);
        self.world.step(DT);
        self.session.step_120hz();
        assert!(target.distance(self.feet()) < 1e-4);
        self.world.set_body_velocity(self.body, Vec3::ZERO);
        true
    }

    fn run(&mut self, expected: Crossing) -> Vec<Vec3> {
        let route = self.begin();
        assert_eq!(route.action, expected);
        assert!(
            self.session.scene.nodes[&route.obstacle]
                .groups
                .iter()
                .any(|g| g == "crossing")
        );
        (0..60)
            .map(|i| {
                assert!(self.step(route, i));
                self.feet()
            })
            .collect()
    }

    fn challenge(&mut self, name: &str, expected: Crossing) {
        let route = self.begin();
        assert_eq!(route.action, expected);
        let saved = Bridge::snapshot_rapier(&self.world);
        let checkpoint = self.session.clone();
        let hazard = named(&self.session, name);
        let id = hazard.id;
        let motion = vector(hazard, "hazard_velocity");
        let start = self.world.get_body_position(id).unwrap();
        self.world.set_body_velocity(id, motion);
        let blocked = (0..60)
            .find(|&i| !self.step(route, i))
            .expect("unsafe crossing accepted");
        let displacement = self.world.get_body_position(id).unwrap() - start;
        assert!(blocked > 0 && displacement.y < -0.05);
        assert!(self.feet().distance(route.landing()) > 0.3);
        assert_eq!(self.world.get_body_velocity(self.body), Some(Vec3::ZERO));
        println!(
            "{name} rejected at step {blocked}, displacement {:.4} m",
            displacement.y
        );
        // Restore intact collider topology and the session clock together.
        Bridge::restore_rapier(&saved, &mut self.world);
        self.session = checkpoint;
        assert_eq!(self.world.get_body_position(id), Some(start));
        assert_eq!(self.world.get_body_velocity(id), Some(Vec3::ZERO));
        assert_eq!(self.world.time_elapsed, saved.time_elapsed);
        // Synchronize the broad phase, matching the control replay's idle tick.
        self.world.step(DT);
    }
}

#[test]
fn saltworks_dynamic_abort_and_replay_match_independent_ir_run() {
    let mut clean = Course::new(Session::from_ir_scene(
        IrScene::from_fscn_str(TEXT).unwrap(),
    ));
    let mut retry = Course::new(Session::from_fscn_str(TEXT).unwrap());
    for (kind, hazard) in [
        (Crossing::Hurdle, Some("Pontoon")),
        (Crossing::Vault, Some("Hoist")),
        (Crossing::Mantle, None),
    ] {
        if let Some(name) = hazard {
            retry.challenge(name, kind);
            clean.world.step(DT);
        }
        assert_eq!(clean.run(kind), retry.run(kind));
        assert_eq!(
            Bridge::snapshot_rapier(&clean.world),
            Bridge::snapshot_rapier(&retry.world)
        );
        assert_eq!(
            clean.session.telemetry_receipt(),
            retry.session.telemetry_receipt()
        );
    }
    assert_eq!(retry.session.frame_count, 180);
    assert!(
        retry
            .feet()
            .distance(vector(named(&retry.session, "Finish"), "position"))
            < 1e-4
    );
}

#[test]
fn narrowing_the_authored_beam_rejects_the_crossing() {
    let mut ir = IrScene::from_fscn_str(TEXT).unwrap();
    let node = ir
        .nodes
        .values_mut()
        .find(|n| n.name == "Mooring beam")
        .unwrap();
    node.properties
        .insert("scale".into(), IrValue::Vec3([0.1, 1., 1.]));
    let path = Course::new(Session::from_ir_scene(ir));
    assert!(
        path.agent
            .plan(&path.world, path.feet(), path.forward)
            .is_none()
    );
}

#[test]
fn removal_of_landing_surface_cancels_transfer_without_committing_a_step() {
    let mut course = Course::new(Session::from_fscn_str(TEXT).unwrap());
    let route = course.begin();
    for i in 0..24 {
        assert!(course.step(route, i));
    }
    let floor = named(&course.session, "Pontoon").id;
    course.world.remove_rigid_body(floor).unwrap();
    course.world.step(DT);
    let held = course.feet();
    assert!(!course.step(route, 24));
    assert_eq!(course.feet(), held);
    assert_eq!(course.session.frame_count, 24);
    assert_ne!(course.feet(), route.landing());
}
