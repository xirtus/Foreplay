// SPDX-License-Identifier: MPL-2.0
//! Snapshot-based traversal planning for a Y-up character capsule.
//!
//! Design references: Voyager's AC_TraceTraversal and
//! AC_TraceTraversal_Calculations (ComputeLedgeData, TraceWidth), as catalogued
//! in docs/ports/voyager-fps. This implementation uses Rapier geometry and
//! produces an explicit swept path, independent of montages and animation.
//! All positions are foot centres in metres. Query after synchronizing the
//! space. A plan certifies only the current snapshot, not future motion.

use crate::rapier_backend::RapierSpace3D;
use bevy_math::Vec3;
use foreplay_ir::NodeId;
use rapier3d::{parry::query::ShapeCastOptions, prelude as r};

const SKIN: f32 = 0.025;
const MIN_UP: f32 = 0.92;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraversalAgent {
    pub radius: f32,
    pub height: f32,
    /// Maximum foot-to-obstacle gap beyond the capsule.
    pub reach: f32,
    pub max_rise: f32,
    pub max_drop: f32,
    pub collision_mask: u32,
    pub actor: Option<NodeId>,
}

impl Default for TraversalAgent {
    fn default() -> Self {
        Self {
            radius: 0.32,
            height: 1.78,
            reach: 0.92,
            max_rise: 2.35,
            max_drop: 0.55,
            collision_mask: u32::MAX,
            actor: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crossing {
    Hurdle,
    Vault,
    Mantle,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraversalPlan {
    pub obstacle: NodeId,
    pub action: Crossing,
    pub rise: f32,
    /// Depth along the face normal, capped at the search range of 1.35 m.
    pub depth: f32,
    pub face_normal: Vec3,
    wall: r::ColliderHandle,
    pose: r::Pose,
    waypoints: [Vec3; 4],
    agent: TraversalAgent,
}

impl TraversalPlan {
    pub fn landing(&self) -> Vec3 {
        self.waypoints[3]
    }

    /// Smooth lift, transfer and settle phases. Piecewise linear in space
    /// so no animation spline can bulge outside the checked corridor.
    pub fn sample(&self, progress: f32) -> Vec3 {
        let t = if progress.is_finite() {
            progress.clamp(0., 1.)
        } else {
            0.
        };
        let (i, u) = if t < 0.35 {
            (0, t / 0.35)
        } else if t < 0.8 {
            (1, (t - 0.35) / 0.45)
        } else {
            (2, (t - 0.8) / 0.2)
        };
        self.waypoints[i].lerp(self.waypoints[i + 1], (u * u * (3. - 2. * u)).clamp(0., 1.))
    }

    /// Re-sweep each crossed phase, including a large time step spanning
    /// both corners. Returns None if a blocker entered or support changed.
    pub fn advance(&self, space: &RapierSpace3D, from: f32, to: f32) -> Option<Vec3> {
        if !(0.0..=1.).contains(&from) || !(from..=1.).contains(&to) {
            return None;
        }
        // A changed obstacle invalidates the grip/animation anchor even if
        // the remaining path through empty air would be unobstructed.
        if space.collider_to_node.get(&self.wall) != Some(&self.obstacle)
            || *space.colliders.get(self.wall)?.position() != self.pose
        {
            return None;
        }
        let probe = self.agent.query(space)?;
        let mut pos = self.sample(from);
        for t in [0.35, 0.8, to] {
            if t <= from || t > to {
                continue;
            }
            let next = self.sample(t);
            if !probe.clear(pos, next) {
                return None;
            }
            pos = next;
        }
        probe
            .supported(self.landing(), self.face_normal)
            .then_some(pos)
    }
}

struct Probe<'a> {
    query: r::QueryPipeline<'a>,
    capsule: r::Capsule,
    agent: TraversalAgent,
}

fn flat(v: Vec3) -> Option<Vec3> {
    Vec3::new(v.x, 0., v.z).try_normalize()
}
fn vector(p: Vec3) -> r::Vector {
    r::Vector::new(p.x, p.y, p.z)
}
fn point(p: r::Vector) -> Vec3 {
    Vec3::new(p.x, p.y, p.z)
}

impl Probe<'_> {
    fn ray(
        &self,
        from: Vec3,
        direction: Vec3,
        range: f32,
    ) -> Option<(r::ColliderHandle, Vec3, Vec3)> {
        let ray = r::Ray::new(vector(from), vector(direction));
        let (collider, hit) = self.query.cast_ray_and_get_normal(&ray, range, true)?;
        Some((
            collider,
            from + direction * hit.time_of_impact,
            point(hit.normal),
        ))
    }

    fn sweep(&self, from: Vec3, motion: Vec3) -> Option<(r::ColliderHandle, Vec3, Vec3)> {
        let origin =
            r::Pose::from_translation(vector(from + Vec3::Y * (self.agent.height * 0.5 + SKIN)));
        let options = ShapeCastOptions {
            max_time_of_impact: 1.,
            stop_at_penetration: true,
            ..Default::default()
        };
        let (collider, hit) =
            self.query
                .cast_shape(&origin, vector(motion), &self.capsule, options)?;
        Some((collider, point(hit.witness1), point(hit.normal1)))
    }

    fn clear(&self, from: Vec3, to: Vec3) -> bool {
        let dir = to - from;
        dir.length_squared() <= 1e-12 || self.sweep(from, dir).is_none()
    }

    fn supported(&self, feet: Vec3, forward: Vec3) -> bool {
        let side = forward.cross(Vec3::Y);
        [Vec3::ZERO, forward, -forward, side, -side]
            .into_iter()
            .all(|axis| {
                let start = feet + axis * (0.77 * self.agent.radius) + Vec3::Y * 0.085;
                self.ray(start, Vec3::NEG_Y, 0.17)
                    .is_some_and(|(_, p, n)| n.y >= MIN_UP && (p.y - feet.y).abs() < 0.065)
            })
    }

    fn face(&self, feet: Vec3, facing: Vec3) -> Option<(r::ColliderHandle, Vec3, Vec3)> {
        if !feet.is_finite() || !facing.is_finite() {
            return None;
        }
        let dir = flat(facing)?;
        let (collider, hit, n) = self.sweep(feet, dir * self.agent.reach)?;
        if n.y.abs() > 0.12 || n.dot(dir) > -0.72 {
            return None;
        }
        let normal = flat(n)?;
        // Project the foot centre onto the contact plane. Follow that
        // plane's normal on oblique approaches, not the camera ray.
        let distance = (feet - hit).dot(normal);
        if distance < self.agent.radius - SKIN {
            return None;
        }
        Some((collider, feet - normal * distance, normal))
    }
}

impl TraversalAgent {
    fn query<'a>(&self, space: &'a RapierSpace3D) -> Option<Probe<'a>> {
        if !(0.12..=0.8).contains(&self.radius)
            || !(2. * self.radius..=3.).contains(&self.height)
            || !(0.01..=3.).contains(&self.reach)
            || !(0.35..=3.).contains(&self.max_rise)
            || !(0.0..=2.).contains(&self.max_drop)
        {
            return None;
        }
        let groups = r::InteractionGroups::all()
            .with_filter(r::Group::from_bits_truncate(self.collision_mask));
        let mut filter = r::QueryFilter::default().groups(groups).exclude_sensors();
        if let Some(actor) = self.actor {
            filter = filter.exclude_rigid_body(*space.node_to_body.get(&actor)?);
        }
        let query = space.broad_phase.as_query_pipeline(
            space.narrow_phase.query_dispatcher(),
            &space.bodies,
            &space.colliders,
            filter,
        );
        Some(Probe {
            query,
            capsule: r::Capsule::new_y(self.height * 0.5 - self.radius, self.radius),
            agent: *self,
        })
    }

    /// Find a supported destination and sweep the full body over the ledge.
    /// A high or deep platform is climbed onto. A narrow barrier requires
    /// a reachable landing on its far side. Reject unsupported edge grabs.
    pub fn plan(&self, space: &RapierSpace3D, feet: Vec3, facing: Vec3) -> Option<TraversalPlan> {
        let probe = self.query(space)?;
        let (wall, face, normal) = probe.face(feet, facing)?;
        let forward = -normal;
        let side = forward.cross(Vec3::Y);
        let down = Vec3::NEG_Y;
        let top_start = face + forward * 0.055 + Vec3::Y * (self.max_rise + 0.15);
        let (top_id, top, n) = probe.ray(top_start, down, self.max_rise + 0.15)?;
        let rise = top.y - feet.y;
        if wall != top_id || n.y < MIN_UP || !(0.35..=self.max_rise).contains(&rise) {
            return None;
        }
        for sign in [-1., 1.] {
            let (id, p, n) = probe.ray(
                top_start + side * (self.radius * sign),
                down,
                self.max_rise + 0.15,
            )?;
            if id != wall || (p.y - top.y).abs() > 0.06 || n.y < MIN_UP {
                return None;
            }
        }
        let reverse = face + forward * 1.35 + Vec3::Y * (rise - 0.09);
        let (back_id, back, _) = probe.ray(reverse, normal, 1.36)?;
        let depth = (back - face).dot(forward);
        if back_id != wall || depth <= 0. {
            return None;
        }
        let action = if rise > 1.45 || depth > 1.25 {
            Crossing::Mantle
        } else if rise <= 1. && depth <= 0.75 {
            Crossing::Hurdle
        } else {
            Crossing::Vault
        };
        let stop = if action == Crossing::Mantle {
            self.radius + 0.14
        } else {
            depth + self.radius + 0.15
        };
        let lifted = feet + Vec3::Y * (rise + 0.12);
        let over = face + forward * stop + Vec3::Y * (rise + 0.12);
        let (floor, landing, up) = probe.ray(over, down, rise + 0.12 + self.max_drop)?;
        if up.y < MIN_UP
            || (action == Crossing::Mantle && (floor != wall || (landing.y - top.y).abs() > 0.06))
            || !probe.supported(landing, forward)
        {
            return None;
        }
        let waypoints = [feet, lifted, over, landing];
        if !waypoints.windows(2).all(|p| probe.clear(p[0], p[1])) {
            return None;
        }
        Some(TraversalPlan {
            obstacle: *space.collider_to_node.get(&wall)?,
            action,
            rise,
            depth,
            face_normal: normal,
            wall,
            pose: *space.colliders.get(wall)?.position(),
            waypoints,
            agent: *self,
        })
    }

    /// Move sideways along a wall while maintaining the current standoff.
    /// The route is bounded to one stride and rejects gaps and unsupported ends.
    pub fn sidestep(
        &self,
        space: &RapierSpace3D,
        feet: Vec3,
        facing: Vec3,
        metres: f32,
    ) -> Option<Vec3> {
        if !(-1.0..=1.).contains(&metres) {
            return None;
        }
        let probe = self.query(space)?;
        let (wall, _, normal) = probe.face(feet, facing)?;
        let end = feet + Vec3::Y.cross(normal) * metres;
        if !probe.clear(feet, end) {
            return None;
        }
        let steps = (metres.abs() / self.radius).ceil().max(1.) as usize;
        for i in 1..=steps {
            let p = feet.lerp(end, i as f32 / steps as f32);
            let (next, _, n) = probe.face(p, -normal)?;
            if wall != next || n.dot(normal) < 0.99 || !probe.supported(p, normal) {
                return None;
            }
        }
        Some(end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rapier_backend::{BodyType, RigidBodyConfig3D, ShapeConfig3D};

    fn block(space: &mut RapierSpace3D, index: u32, pos: Vec3, half: Vec3) -> NodeId {
        let id = NodeId::new(index, 1).unwrap();
        space.add_rigid_body(
            id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: pos,
                ..Default::default()
            },
        );
        space
            .add_collider(
                id,
                ShapeConfig3D::Cuboid { half_extents: half },
                0.,
                0.,
                1,
                u32::MAX,
            )
            .unwrap();
        id
    }

    fn course(height: f32, depth: f32, width: f32) -> RapierSpace3D {
        let mut world = RapierSpace3D::with_gravity(Vec3::ZERO);
        block(
            &mut world,
            0,
            Vec3::new(0., -0.2, 0.),
            Vec3::new(5., 0.2, 5.),
        );
        block(
            &mut world,
            1,
            Vec3::new(0., height * 0.5, -0.82 - depth * 0.5),
            Vec3::new(width * 0.5, height * 0.5, depth * 0.5),
        );
        world.step(1. / 60.);
        world
    }

    #[test]
    fn obstacle_measured_from_oblique_approach_and_time_partition_independent() {
        let agent = TraversalAgent::default();
        for (height, depth, action) in [
            (0.56, 0.32, Crossing::Hurdle),
            (1.25, 0.72, Crossing::Vault),
            (1.8, 2., Crossing::Mantle),
            (0.7, 3., Crossing::Mantle),
        ] {
            let space = course(height, depth, 3.);
            let plan = agent
                .plan(&space, Vec3::ZERO, Vec3::new(0.35, 0.3, -1.))
                .expect("route");
            assert_eq!(plan.action, action);
            assert!((plan.rise - height).abs() < 0.001);
            assert!((plan.depth - depth.min(1.35)).abs() < 0.001);
            assert!(plan.face_normal.dot(Vec3::Z) > 0.999);
            assert_eq!(plan.obstacle, NodeId::new(1, 1).unwrap());
            assert!(plan.landing().x.abs() < 0.001);
            if action == Crossing::Mantle {
                assert!((plan.landing().y - height).abs() < 0.001);
            } else {
                assert!(plan.landing().y.abs() < 0.001);
                assert!(plan.landing().z < -0.82 - depth - agent.radius);
            }
            let end = plan.advance(&space, 0., 1.).unwrap();
            for n in [7, 30, 60] {
                let mut p = Vec3::ZERO;
                for i in 0..n {
                    p = plan
                        .advance(&space, i as f32 / n as f32, (i + 1) as f32 / n as f32)
                        .unwrap();
                    assert!(p.is_finite());
                }
                assert!(end.distance(p) < 1e-5 && end.distance(plan.landing()) < 1e-5);
            }
        }
    }

    #[test]
    fn blocks_missing_floor_narrow_top_and_invalid_configuration() {
        let agent = TraversalAgent::default();
        for (h, d, w) in [
            (2.5, 2., 4.),
            (0.18, 1., 3.),
            (1.6, 0.2, 3.),
            (0.6, 0.6, 0.3),
        ] {
            assert!(
                agent
                    .plan(&course(h, d, w), Vec3::ZERO, Vec3::NEG_Z)
                    .is_none()
            );
        }
        let mut space = course(0.5, 0.42, 2.);
        let plan = agent.plan(&space, Vec3::ZERO, Vec3::NEG_Z).unwrap();
        space.remove_rigid_body(NodeId::new(0, 1).unwrap());
        space.step(1. / 60.);
        assert!(agent.plan(&space, Vec3::ZERO, Vec3::NEG_Z).is_none());
        assert!(plan.advance(&space, 0., 1.).is_none());
        assert!(agent.plan(&space, Vec3::ZERO, Vec3::Y).is_none());
        assert!(
            TraversalAgent {
                radius: f32::NAN,
                ..agent
            }
            .query(&space)
            .is_none()
        );
    }

    #[test]
    fn rechecks_full_capsule_and_filters_actor_before_nearest_hit() {
        let mut space = course(0.56, 0.4, 3.);
        let actor = block(&mut space, 2, Vec3::Y * 0.8, Vec3::new(0.22, 0.8, 0.22));
        space.step(1. / 60.);
        let agent = TraversalAgent {
            actor: Some(actor),
            ..Default::default()
        };
        let plan = agent.plan(&space, Vec3::ZERO, Vec3::NEG_Z).unwrap();
        // Low overhang above the transfer, off-axis from all central rays.
        block(
            &mut space,
            3,
            Vec3::new(0.24, 2.18, -0.51),
            Vec3::splat(0.055),
        );
        space.step(1. / 60.);
        assert!(agent.plan(&space, Vec3::ZERO, Vec3::NEG_Z).is_none());
        assert!(plan.advance(&space, 0., 1.).is_none());
        assert!(plan.advance(&space, 0., 0.25).is_some());
    }

    #[test]
    fn invalidates_stale_anchors_instead_of_crossing_an_empty_gap() {
        let mut space = course(0.7, 0.33, 2.);
        let route = TraversalAgent::default()
            .plan(&space, Vec3::ZERO, Vec3::NEG_Z)
            .unwrap();
        assert!(route.advance(&space, 0.2, 0.1).is_none());
        space.remove_rigid_body(route.obstacle);
        space.step(1. / 60.);
        assert!(route.advance(&space, 0.2, 0.8).is_none());
    }

    #[test]
    fn lateral_support_stops_at_wall_end() {
        let space = course(1., 0.55, 1.4);
        let agent = TraversalAgent::default();
        let side = agent
            .sidestep(&space, Vec3::ZERO, Vec3::NEG_Z, 0.45)
            .unwrap();
        assert!(side.distance(Vec3::X * 0.45) < 1e-4);
        assert!(agent.sidestep(&space, side, Vec3::NEG_Z, 0.9).is_none());
        assert!(
            TraversalAgent {
                collision_mask: 2,
                ..agent
            }
            .plan(&space, Vec3::ZERO, Vec3::NEG_Z)
            .is_none()
        );
    }
}
