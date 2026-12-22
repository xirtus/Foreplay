//! Godot 4 / Jolt Physics Bridge over `RapierSpace3D` & `RapierSpace2D`.
//!
//! Clean-room MPL-2.0 implementation eliminating Godot/Jolt physics gaps in `foreplay-physics`:
//! 1. Production `CharacterBody3D` / `CharacterBody2D` kinematic solvers wired directly to
//!    `RapierSpace3D` / `RapierSpace2D`: iterative `recover_from_penetration` depenetration,
//!    `move_and_slide` (`cast_motion`/`cast_shape`), `floor_snap_length`, `floor_constant_speed`,
//!    `floor_stop_on_slope`, `wall_min_slide_angle`, `floor_block_on_wall`, slope projection,
//!    multi-plane corner crease sliding, dynamic rigid-body push impulses, one-way platforms,
//!    `SeparationRay` stair climbing / suspension rays, and moving/rotating platform carry.
//! 2. Ergonomic `Area3D` / `Area2D` space override zone builders (gravity replace/combine/point,
//!    linear/angular damping, buoyancy pools, and wind zones).
//! 3. Live `SoftBody3D` XPBD cloth & volumetric soft-body solver coupled two-way with
//!    `RapierSpace3D` colliders, pinned rigid-body attachments, and `Area3D` wind/gravity fields.
//! 4. Live `PhysicalBoneSimulator3D` articulated ragdoll solver wired against `RapierSpace3D`
//!    colliders and both `impulse_joints` and reduced-coordinate `multibody_joints`, with
//!    anatomical joint limits, adjacent-bone collision exceptions, and quaternion PD motors.

use bevy_math::{Quat, Vec3};
use foreplay_ir::NodeId;
use rapier2d::prelude as r2d;
use rapier3d::prelude as r3d;
use std::collections::{BTreeMap, HashMap};

use crate::rapier_backend::{
    Area2DOverrideConfig, Area3DOverrideConfig, AreaBuoyancyZone2D, AreaBuoyancyZone3D,
    AreaWindZone2D, AreaWindZone3D, BodyType, JointConfig3D, JointMotorConfig, PhysVec,
    RapierSpace2D, RapierSpace3D, RigidBodyConfig3D, SeparationRaySpec2D, SeparationRaySpec3D,
    ShapeConfig2D, ShapeConfig3D, SpaceOverrideMode,
};
pub use crate::rapier_backend::{CharacterScratch, CharacterScratch2D, SoftBodyScratch};
use crate::server_2d::CharacterBody2D;
use crate::{CharacterBody3D, Collider3D};

// ============================================================================
// 1. Unified 2D & 3D CharacterBody Production Rapier Solvers (Zero-Alloc)
// ============================================================================

/// Motion mode controlling floor/ceiling/wall classification for character controllers.
///
/// Mirrors `CharacterBody3D::MotionMode` (`scene/3d/physics/character_body_3d.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CharacterMotionMode {
    /// Grounded platformer/action mode: classifies contacts into floor, ceiling, and wall.
    #[default]
    Grounded,
    /// Top-down / space / swimming mode: all collisions are walls with no floor/ceiling distinction.
    Floating,
}

/// Platform momentum inheritance behavior when leaving a moving platform.
///
/// Mirrors `CharacterBody3D::PlatformOnLeave` (`scene/3d/physics/character_body_3d.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PlatformOnLeave {
    /// Add full platform velocity to character velocity on leaving the floor.
    #[default]
    AddVelocity,
    /// Add platform velocity with any downward component stripped out.
    AddUpwardVelocity,
    /// Do not add platform velocity when leaving the floor.
    DoNothing,
}

/// Complete telemetry for a single slide collision during 3D `move_and_slide_rapier`.
///
/// Mirrors `KinematicCollision3D` (`scene/3d/physics/kinematic_collision_3d.h`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CharacterSlideCollision3D {
    pub collider_id: Option<NodeId>,
    pub collider_handle: Option<r3d::ColliderHandle>,
    pub position: Vec3,
    pub normal: Vec3,
    pub travel: Vec3,
    pub remainder: Vec3,
    pub depth: f32,
    pub angle: f32,
    pub collider_velocity: Vec3,
    pub collider_angular_velocity: Vec3,
}

/// Complete telemetry for a single slide collision during 2D `move_and_slide_rapier`.
///
/// Mirrors `KinematicCollision2D` (`scene/2d/physics/kinematic_collision_2d.h`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CharacterSlideCollision2D {
    pub collider_id: Option<NodeId>,
    pub collider_handle: Option<r2d::ColliderHandle>,
    pub position: [f32; 2],
    pub normal: [f32; 2],
    pub travel: [f32; 2],
    pub remainder: [f32; 2],
    pub depth: f32,
    pub angle: f32,
    pub collider_velocity: [f32; 2],
    pub collider_angular_velocity: f32,
}

/// Diagnostic result of iterative 3D penetration recovery.
///
/// Mirrors `GodotSpace3D::body_test_motion` depenetration output (`servers/physics_3d/godot_space_3d.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct RecoveryResult3D {
    pub total_recovery: Vec3,
    pub collided: bool,
    pub iterations: u32,
    pub deepest_normal: Vec3,
    pub deepest_depth: f32,
    pub collider_id: Option<NodeId>,
    pub collider_handle: Option<r3d::ColliderHandle>,
}

/// Diagnostic result of iterative 2D penetration recovery.
///
/// Mirrors `GodotSpace2D::body_test_motion` depenetration output (`servers/physics_2d/godot_space_2d.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct RecoveryResult2D {
    pub total_recovery: [f32; 2],
    pub collided: bool,
    pub iterations: u32,
    pub deepest_normal: [f32; 2],
    pub deepest_depth: f32,
    pub collider_id: Option<NodeId>,
    pub collider_handle: Option<r2d::ColliderHandle>,
}

/// Detailed result returned by `CharacterBody2D::move_and_slide_rapier`.
#[derive(Clone, Debug, PartialEq)]
pub struct CharacterMotionReport2D {
    pub velocity: [f32; 2],
    pub real_velocity: [f32; 2],
    pub platform_velocity: [f32; 2],
    pub platform_angular_velocity: f32,
    pub recovery: RecoveryResult2D,
    pub collisions: Vec<CharacterSlideCollision2D>,
}

/// Shared floor/ceiling/wall classification for 2D & 3D character slide contacts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlideContactKind {
    Floor,
    Ceiling,
    Wall,
}

#[inline]
fn classify_slide_contact(
    mode: CharacterMotionMode,
    dot_up: f32,
    cos_floor: f32,
) -> SlideContactKind {
    match mode {
        CharacterMotionMode::Grounded if dot_up >= cos_floor - 1e-4 => SlideContactKind::Floor,
        CharacterMotionMode::Grounded if dot_up <= -cos_floor + 1e-4 => SlideContactKind::Ceiling,
        _ => SlideContactKind::Wall,
    }
}

#[derive(Clone, Copy)]
struct GenericRecovery<V, H> {
    total_recovery: V,
    collided: bool,
    iterations: u32,
    deepest_normal: V,
    deepest_depth: f32,
    collider_id: Option<NodeId>,
    collider_handle: Option<H>,
}

impl<V: PhysVec, H> GenericRecovery<V, H> {
    #[inline]
    fn empty() -> Self {
        Self {
            total_recovery: V::ZERO,
            collided: false,
            iterations: 0,
            deepest_normal: V::ZERO,
            deepest_depth: 0.0,
            collider_id: None,
            collider_handle: None,
        }
    }
}

macro_rules! impl_recovery_from {
    ($V:ty, $H:ty, $Dst:ident) => {
        impl From<GenericRecovery<$V, $H>> for $Dst {
            #[inline]
            fn from(r: GenericRecovery<$V, $H>) -> Self {
                Self {
                    total_recovery: r.total_recovery,
                    collided: r.collided,
                    iterations: r.iterations,
                    deepest_normal: r.deepest_normal,
                    deepest_depth: r.deepest_depth,
                    collider_id: r.collider_id,
                    collider_handle: r.collider_handle,
                }
            }
        }
    };
}

impl_recovery_from!(Vec3, r3d::ColliderHandle, RecoveryResult3D);
impl_recovery_from!([f32; 2], r2d::ColliderHandle, RecoveryResult2D);

struct SweptHit<H, V> {
    collider_handle: H,
    body_id: Option<NodeId>,
    point: V,
    normal: V,
    toi: f32,
}

struct SeparationRayHit<H, V> {
    push: V,
    effective_normal: V,
    point: V,
    body_id: Option<NodeId>,
    collider_handle: H,
    depth: f32,
}

struct SlideCollisionData<H, V, A> {
    collider_id: Option<NodeId>,
    collider_handle: Option<H>,
    position: V,
    normal: V,
    travel: V,
    remainder: V,
    depth: f32,
    angle: f32,
    collider_velocity: V,
    collider_angular_velocity: A,
}

/// Dimension-agnostic physics space adapter unifying 2D and 3D character queries, depenetration,
/// separation rays, one-way platform filtering, and dynamic body push impulses.
trait PhysicsSpaceAdapter {
    type Vec: PhysVec;
    type AngVec: Copy + Default;
    type Handle: Copy + PartialEq;
    type Shape: ?Sized;
    type RaySpec: Copy;

    fn invalid_handle() -> Self::Handle;
    fn handle_sort_key(h: Self::Handle) -> (u32, u32);
    fn ray_spec_parts(spec: &Self::RaySpec) -> (Self::Vec, Self::Vec, f32, bool);
    fn one_way_allows_normal(
        &self,
        ch: Self::Handle,
        n: Self::Vec,
        motion: Self::Vec,
        pen: f32,
    ) -> bool;
    fn collect_aabb_candidates(
        &self,
        shape: &Self::Shape,
        pos: Self::Vec,
        pad: f32,
        mask: u32,
        inline: &mut [Self::Handle; 64],
        overflow: &mut Vec<Self::Handle>,
    ) -> usize;
    fn contact_candidate(
        &self,
        ch: Self::Handle,
        shape: &Self::Shape,
        pos: Self::Vec,
        margin: f32,
        self_id: Option<NodeId>,
    ) -> Option<(f32, f32, Self::Vec, Option<NodeId>)>;
    #[allow(clippy::too_many_arguments)]
    fn cast_shape_single(
        &self,
        shape: &Self::Shape,
        from: Self::Vec,
        motion: Self::Vec,
        mask: u32,
        self_id: Option<NodeId>,
        extra_exclude: Option<NodeId>,
        ignored: &[Self::Handle],
    ) -> Option<SweptHit<Self::Handle, Self::Vec>>;
    fn cast_ray_single(
        &self,
        origin: Self::Vec,
        dir: Self::Vec,
        length: f32,
        mask: u32,
        self_id: Option<NodeId>,
        ignored: &[Self::Handle],
    ) -> Option<(Self::Handle, f32, Self::Vec)>;
    fn collider_node_id(&self, ch: Self::Handle) -> Option<NodeId>;
    fn collider_layer(&self, ch: Self::Handle) -> u32;
    fn body_point_velocity(&self, id: NodeId, point: Self::Vec) -> (Self::Vec, Self::AngVec);
    #[allow(clippy::too_many_arguments)]
    fn push_dynamic_body(
        &mut self,
        hit_body_id: Option<NodeId>,
        hit_point: Self::Vec,
        hit_normal: Self::Vec,
        char_velocity: Self::Vec,
        char_mass: f32,
        push_force_factor: f32,
    );
    fn sync_kinematic_mirror(&mut self, id: NodeId, pos: Self::Vec);
}

macro_rules! impl_physics_space_adapter {
    (
        $Space:ty, $rcrate:ident, $r:ident, $V:ty, $Ang:ty, $RaySpec:ty,
        $to_rvec:expr, $from_rvec:expr, $ray_parts:expr
    ) => {
        impl PhysicsSpaceAdapter for $Space {
            type Vec = $V;
            type AngVec = $Ang;
            type Handle = $r::ColliderHandle;
            type Shape = dyn $r::Shape;
            type RaySpec = $RaySpec;

            #[inline]
            fn invalid_handle() -> Self::Handle {
                $r::ColliderHandle::invalid()
            }
            #[inline]
            fn handle_sort_key(h: Self::Handle) -> (u32, u32) {
                h.into_raw_parts()
            }
            #[inline]
            fn ray_spec_parts(s: &Self::RaySpec) -> (Self::Vec, Self::Vec, f32, bool) {
                ($ray_parts)(s)
            }
            #[inline]
            fn collider_node_id(&self, ch: Self::Handle) -> Option<NodeId> {
                self.collider_to_node.get(&ch).copied()
            }
            #[inline]
            fn collider_layer(&self, ch: Self::Handle) -> u32 {
                self.colliders
                    .get(ch)
                    .map_or(1, |c| c.collision_groups().memberships.bits())
            }
            #[inline]
            fn body_point_velocity(&self, id: NodeId, pt: Self::Vec) -> (Self::Vec, Self::AngVec) {
                self.get_body_point_velocity(id, pt)
            }

            #[inline]
            fn one_way_allows_normal(
                &self,
                ch: Self::Handle,
                hit_n: Self::Vec,
                motion: Self::Vec,
                pen: f32,
            ) -> bool {
                let (Some(cfg), Some(co)) =
                    (self.one_way_colliders.get(&ch), self.colliders.get(ch))
                else {
                    return true;
                };
                let wn = co.position().rotation
                    * ($to_rvec)(cfg.allowed_local_normal.safe_unit_normal());
                let world_allowed = ($from_rvec)(wn).normalize_or_zero();
                hit_n.dot(world_allowed) >= cfg.allowed_angle.cos()
                    && motion.dot(world_allowed) <= 1e-4
                    && pen <= cfg.margin + 0.05
            }

            fn collect_aabb_candidates(
                &self,
                shape: &Self::Shape,
                pos: Self::Vec,
                pad: f32,
                mask: u32,
                inline: &mut [Self::Handle; 64],
                overflow: &mut Vec<Self::Handle>,
            ) -> usize {
                let mut aabb = shape.compute_aabb(&$r::Pose::from_translation(($to_rvec)(pos)));
                let pad_v = $r::Vector::splat(pad);
                aabb.mins -= pad_v;
                aabb.maxs += pad_v;
                let groups =
                    $r::InteractionGroups::all().with_filter($r::Group::from_bits_truncate(mask));
                let query = self.broad_phase.as_query_pipeline(
                    self.narrow_phase.query_dispatcher(),
                    &self.bodies,
                    &self.colliders,
                    $r::QueryFilter::default().exclude_sensors().groups(groups),
                );
                overflow.clear();
                let mut len = 0usize;
                for (ch, _) in query.intersect_aabb_conservative(aabb) {
                    if overflow.is_empty() && len < inline.len() {
                        inline[len] = ch;
                        len += 1;
                    } else {
                        if overflow.is_empty() {
                            overflow.extend_from_slice(&inline[..len]);
                        }
                        overflow.push(ch);
                    }
                }
                len
            }

            fn contact_candidate(
                &self,
                ch: Self::Handle,
                shape: &Self::Shape,
                pos: Self::Vec,
                margin: f32,
                self_id: Option<NodeId>,
            ) -> Option<(f32, f32, Self::Vec, Option<NodeId>)> {
                let co = self.colliders.get(ch)?;
                let other_id = self.collider_to_node.get(&ch).copied();
                if let (Some(sid), Some(oid)) = (self_id, other_id)
                    && (sid == oid || self.has_collision_exception(sid, oid))
                {
                    return None;
                }
                let dispatcher = self.narrow_phase.query_dispatcher();
                let char_pose = $r::Pose::from_translation(($to_rvec)(pos));
                let (co_pose, co_shape) = (co.position(), co.shape());
                // Unwrap Compound query shapes against HalfSpace (parry 0.31.1 guard).
                let contact = if co_shape.as_halfspace().is_some()
                    && let Some(comp) = shape.as_compound()
                {
                    let mut best: Option<$rcrate::parry::query::Contact> = None;
                    for (part_pose, part_shape) in comp.shapes() {
                        let pos21 = co_pose.inv_mul(&(char_pose * *part_pose));
                        if let Ok(Some(c)) =
                            dispatcher.contact(&pos21, co_shape, part_shape.as_ref(), margin)
                            && best.is_none_or(|prev| c.dist < prev.dist)
                        {
                            best = Some(c);
                        }
                    }
                    best
                } else {
                    dispatcher
                        .contact(&co_pose.inv_mul(&char_pose), co_shape, shape, margin)
                        .ok()
                        .flatten()
                }?;

                let raw_pen = margin - contact.dist;
                if raw_pen <= 1e-6 || !raw_pen.is_finite() {
                    return None;
                }
                let push_n = ($from_rvec)(co_pose.rotation * contact.normal1).normalize_or_zero();
                (push_n.len_sq() >= 0.5).then_some((
                    raw_pen,
                    (-contact.dist).max(0.0),
                    push_n,
                    other_id,
                ))
            }

            fn cast_shape_single(
                &self,
                shape: &Self::Shape,
                from: Self::Vec,
                motion: Self::Vec,
                mask: u32,
                self_id: Option<NodeId>,
                extra_exclude: Option<NodeId>,
                ignored: &[Self::Handle],
            ) -> Option<SweptHit<Self::Handle, Self::Vec>> {
                let groups =
                    $r::InteractionGroups::all().with_filter($r::Group::from_bits_truncate(mask));
                let pred = |ch: Self::Handle, _: &$r::Collider| -> bool {
                    !ignored.contains(&ch)
                        && !self.collider_to_node.get(&ch).is_some_and(|&oid| {
                            self_id == Some(oid)
                                || extra_exclude == Some(oid)
                                || self_id.is_some_and(|sid| self.has_collision_exception(sid, oid))
                        })
                };
                let query = self.broad_phase.as_query_pipeline(
                    self.narrow_phase.query_dispatcher(),
                    &self.bodies,
                    &self.colliders,
                    $r::QueryFilter::default()
                        .exclude_sensors()
                        .groups(groups)
                        .predicate(&pred),
                );
                let opt = $rcrate::parry::query::ShapeCastOptions {
                    max_time_of_impact: 1.0,
                    stop_at_penetration: false,
                    ..Default::default()
                };
                let (ch, hit) = query.cast_shape(
                    &$r::Pose::from_translation(($to_rvec)(from)),
                    ($to_rvec)(motion),
                    shape,
                    opt,
                )?;
                Some(SweptHit {
                    collider_handle: ch,
                    body_id: self.collider_to_node.get(&ch).copied(),
                    point: ($from_rvec)(hit.witness1),
                    normal: ($from_rvec)(hit.normal1).normalize_or_zero(),
                    toi: hit.time_of_impact,
                })
            }

            fn cast_ray_single(
                &self,
                origin: Self::Vec,
                dir: Self::Vec,
                length: f32,
                mask: u32,
                self_id: Option<NodeId>,
                ignored: &[Self::Handle],
            ) -> Option<(Self::Handle, f32, Self::Vec)> {
                let groups =
                    $r::InteractionGroups::all().with_filter($r::Group::from_bits_truncate(mask));
                let pred = |ch: Self::Handle, _: &$r::Collider| -> bool {
                    !ignored.contains(&ch)
                        && !self.collider_to_node.get(&ch).is_some_and(|&oid| {
                            self_id == Some(oid)
                                || self_id.is_some_and(|sid| self.has_collision_exception(sid, oid))
                        })
                };
                let query = self.broad_phase.as_query_pipeline(
                    self.narrow_phase.query_dispatcher(),
                    &self.bodies,
                    &self.colliders,
                    $r::QueryFilter::default()
                        .exclude_sensors()
                        .groups(groups)
                        .predicate(&pred),
                );
                let ray = $r::Ray::new(($to_rvec)(origin), ($to_rvec)(dir));
                let (ch, inter) = query.cast_ray_and_get_normal(&ray, length, true)?;
                Some((
                    ch,
                    inter.time_of_impact,
                    ($from_rvec)(inter.normal).normalize_or_zero(),
                ))
            }

            fn push_dynamic_body(
                &mut self,
                hit_body_id: Option<NodeId>,
                hit_point: Self::Vec,
                hit_normal: Self::Vec,
                char_vel: Self::Vec,
                char_mass: f32,
                push_factor: f32,
            ) {
                if push_factor <= 0.0 || !push_factor.is_finite() || char_mass <= 0.0 {
                    return;
                }
                let Some(rb) = hit_body_id
                    .and_then(|bid| self.node_to_body.get(&bid).copied())
                    .and_then(|h| self.bodies.get_mut(h))
                    .filter(|rb| rb.is_dynamic())
                else {
                    return;
                };
                let push_dir = hit_normal.neg().normalize_or_zero();
                if push_dir.len_sq() < 0.5 {
                    return;
                }
                let pt = ($to_rvec)(hit_point);
                let rel = char_vel
                    .sub(($from_rvec)(rb.velocity_at_point(pt)))
                    .dot(push_dir);
                if rel <= 1e-4 {
                    return;
                }
                let bm = rb.mass().max(1e-4);
                let imp = rel * ((char_mass * bm) / (char_mass + bm)) * push_factor;
                if imp.is_finite() && imp > 0.0 {
                    rb.apply_impulse_at_point(($to_rvec)(push_dir.scale(imp)), pt, true);
                }
            }

            #[inline]
            fn sync_kinematic_mirror(&mut self, id: NodeId, pos: Self::Vec) {
                if let Some(&h) = self.node_to_body.get(&id)
                    && self.bodies.get(h).is_some_and($r::RigidBody::is_kinematic)
                {
                    self.set_body_position(id, pos);
                }
            }
        }
    };
}

impl_physics_space_adapter!(
    RapierSpace3D,
    rapier3d,
    r3d,
    Vec3,
    Vec3,
    SeparationRaySpec3D,
    |v: Vec3| r3d::Vector::new(v.x, v.y, v.z),
    |v: r3d::Vector| Vec3::new(v.x, v.y, v.z),
    |s: &SeparationRaySpec3D| (s.local_origin, s.local_dir, s.length, s.slide_on_slope)
);

impl_physics_space_adapter!(
    RapierSpace2D,
    rapier2d,
    r2d,
    [f32; 2],
    f32,
    SeparationRaySpec2D,
    |v: [f32; 2]| r2d::Vector::new(v[0], v[1]),
    |v: r2d::Vector| [v.x, v.y],
    |s: &SeparationRaySpec2D| (s.local_origin, s.local_dir, s.length, s.slide_on_slope)
);

/// Shared zero-allocation iterative penetration recovery for 2D & 3D spaces.
///
/// Mirrors `GodotSpace3D::test_body_motion` / `GodotSpace2D::test_body_motion` recovery loop.
#[allow(clippy::too_many_arguments)]
fn recover_from_penetration_generic<S: PhysicsSpaceAdapter>(
    space: &S,
    shape: &S::Shape,
    start_pos: S::Vec,
    safe_margin: f32,
    max_iterations: u32,
    collision_mask: u32,
    self_id: Option<NodeId>,
    overflow: &mut Vec<S::Handle>,
) -> (S::Vec, GenericRecovery<S::Vec, S::Handle>) {
    let margin = if safe_margin.is_finite() && safe_margin > 0.0 {
        safe_margin
    } else {
        0.001
    };
    let cap = max_iterations.clamp(1, 16);
    let mut pos = start_pos;
    let mut res = GenericRecovery::empty();
    let mut inline = [S::invalid_handle(); 64];

    for iter in 0..cap {
        let inline_len = space.collect_aabb_candidates(
            shape,
            pos,
            margin + 0.02,
            collision_mask,
            &mut inline,
            overflow,
        );
        let dedup_len = if overflow.is_empty() {
            let s = &mut inline[..inline_len];
            s.sort_unstable_by_key(|&ch| S::handle_sort_key(ch));
            let mut w = 0usize;
            for r in 0..s.len() {
                if w == 0 || s[r] != s[w - 1] {
                    s[w] = s[r];
                    w += 1;
                }
            }
            w
        } else {
            overflow.sort_unstable_by_key(|&ch| S::handle_sort_key(ch));
            overflow.dedup();
            overflow.len()
        };
        let cands: &[S::Handle] = if overflow.is_empty() {
            &inline[..dedup_len]
        } else {
            overflow
        };

        let mut iter_rec = S::Vec::ZERO;
        let mut hits = 0u32;
        for &ch in cands {
            let Some((raw_pen, pen_depth, push_n, other_id)) =
                space.contact_candidate(ch, shape, pos, margin, self_id)
            else {
                continue;
            };
            if !space.one_way_allows_normal(ch, push_n, S::Vec::ZERO, pen_depth) {
                continue;
            }
            let needed = raw_pen - iter_rec.dot(push_n);
            if needed > 0.0 {
                iter_rec = iter_rec.add(push_n.scale(needed));
                hits += 1;
                res.collided = true;
                if raw_pen > res.deepest_depth {
                    res.deepest_depth = raw_pen;
                    res.deepest_normal = push_n;
                    res.collider_id = other_id;
                    res.collider_handle = Some(ch);
                }
            }
        }
        if iter_rec.len_sq() <= 1e-10 {
            break;
        }
        let step = iter_rec.scale(if hits > 1 && iter + 1 < cap { 0.5 } else { 1.0 });
        pos = pos.add(step);
        res.total_recovery = res.total_recovery.add(step);
        res.iterations = iter + 1;
    }
    (pos, res)
}

/// Shared zero-allocation swept shape cast honoring one-way colliders (stack `[Handle; 8]`).
#[allow(clippy::too_many_arguments)]
fn cast_shape_filtered_generic<S: PhysicsSpaceAdapter>(
    space: &S,
    shape: &S::Shape,
    from: S::Vec,
    motion: S::Vec,
    mask: u32,
    self_id: Option<NodeId>,
    extra_exclude: Option<NodeId>,
) -> Option<SweptHit<S::Handle, S::Vec>> {
    if motion.len_sq() <= 1e-12 || !motion.is_finite() {
        return None;
    }
    let mut ignored = [S::invalid_handle(); 8];
    let mut len = 0usize;
    for _ in 0..8 {
        let hit = space.cast_shape_single(
            shape,
            from,
            motion,
            mask,
            self_id,
            extra_exclude,
            &ignored[..len],
        )?;
        if !space.one_way_allows_normal(hit.collider_handle, hit.normal, motion, 0.0) {
            ignored[len] = hit.collider_handle;
            len += 1;
            continue;
        }
        return Some(hit);
    }
    None
}

/// Shared zero-allocation separation ray pass for stair climbing & suspension rays (stack `[Handle; 4]`).
#[allow(clippy::too_many_arguments)]
fn resolve_separation_rays_generic<S: PhysicsSpaceAdapter>(
    space: &S,
    rays: &[S::RaySpec],
    solid: Option<&S::Shape>,
    pos: S::Vec,
    mask: u32,
    self_id: Option<NodeId>,
    margin: f32,
) -> Option<SeparationRayHit<S::Handle, S::Vec>> {
    let mut best: Option<SeparationRayHit<S::Handle, S::Vec>> = None;
    for spec in rays {
        let (local_origin, local_dir, length, slide_on_slope) = S::ray_spec_parts(spec);
        let origin = pos.add(local_origin);
        let dir = local_dir.normalize_or_zero();
        if dir.len_sq() < 0.5 || length <= 1e-4 {
            continue;
        }
        let mut ignored = [S::invalid_handle(); 4];
        let mut len = 0usize;
        for _ in 0..4 {
            let Some((ch, toi, hit_n)) =
                space.cast_ray_single(origin, dir, length, mask, self_id, &ignored[..len])
            else {
                break;
            };
            if !space.one_way_allows_normal(ch, hit_n, dir.scale(length), 0.0) {
                ignored[len] = ch;
                len += 1;
                continue;
            }
            let raw_push = (length - toi).max(0.0);
            let push_dir = dir.neg();
            let mut push_dist = raw_push;
            if let Some(s) = solid
                && push_dist > 1e-5
                && let Some(ceil) = cast_shape_filtered_generic(
                    space,
                    s,
                    pos,
                    push_dir.scale(push_dist),
                    mask,
                    self_id,
                    None,
                )
            {
                push_dist = (push_dist * ceil.toi - margin).max(0.0);
            }
            let cand = SeparationRayHit {
                push: push_dir.scale(push_dist),
                effective_normal: if slide_on_slope && hit_n.len_sq() > 0.5 {
                    hit_n
                } else {
                    push_dir
                },
                point: origin.add(dir.scale(toi)),
                body_id: space.collider_node_id(ch),
                collider_handle: ch,
                depth: raw_push,
            };
            if best.as_ref().is_none_or(|b| cand.depth > b.depth) {
                best = Some(cand);
            }
            break;
        }
    }
    best
}

/// Shared copy-only configuration snapshot passed to [`move_and_slide_generic`].
#[derive(Clone, Copy)]
struct CharStepCfg<V> {
    id: NodeId,
    up_direction: V,
    floor_max_angle: f32,
    floor_snap_length: f32,
    max_slides: u32,
    wall_min_slide_angle: f32,
    floor_stop_on_slope: bool,
    floor_constant_speed: bool,
    floor_block_on_wall: bool,
    safe_margin: f32,
    recovery_as_collision: bool,
    max_recovery_iterations: u32,
    motion_mode: CharacterMotionMode,
    platform_on_leave: PlatformOnLeave,
    platform_floor_layers: u32,
    platform_wall_layers: u32,
    mass: f32,
    push_force_factor: f32,
    collision_mask: u32,
    record_ray_collision: bool,
    bottom_offset: f32,
}

/// Mutable kinematic character state updated in-place by [`move_and_slide_generic`].
struct CharStepState<V, A, H> {
    position: V,
    velocity: V,
    on_floor: bool,
    on_wall: bool,
    on_ceiling: bool,
    floor_normal: V,
    wall_normal: V,
    ceiling_normal: V,
    platform_body_id: Option<NodeId>,
    platform_collider_handle: Option<H>,
    platform_layer: u32,
    platform_velocity: V,
    platform_angular_velocity: A,
    real_velocity: V,
    last_motion: V,
}

struct PlatformCapture<V, A, H> {
    id: Option<NodeId>,
    handle: Option<H>,
    layer: u32,
    vel: V,
    ang: A,
}

impl<V: PhysVec, A: Copy + Default, H: Copy> PlatformCapture<V, A, H> {
    #[inline]
    fn empty() -> Self {
        Self {
            id: None,
            handle: None,
            layer: 0,
            vel: V::ZERO,
            ang: A::default(),
        }
    }

    #[inline]
    fn record(&mut self, id: Option<NodeId>, handle: H, layer: u32, vel: V, ang: A) {
        self.id = id;
        self.handle = Some(handle);
        self.layer = layer;
        self.vel = vel;
        self.ang = ang;
    }
}

/// Unified Godot 4 `CharacterBody3D`/`CharacterBody2D::move_and_slide` engine over Rapier.
/// Performs zero heap allocations in steady state.
#[allow(clippy::too_many_arguments)]
fn move_and_slide_generic<S: PhysicsSpaceAdapter>(
    cfg: &CharStepCfg<S::Vec>,
    st: &mut CharStepState<S::Vec, S::AngVec, S::Handle>,
    dt_seconds: f32,
    space: &mut S,
    solid_shape: Option<&S::Shape>,
    sep_rays: &[S::RaySpec],
    candidates_overflow: &mut Vec<S::Handle>,
    mut push_col: impl FnMut(SlideCollisionData<S::Handle, S::Vec, S::AngVec>),
) -> GenericRecovery<S::Vec, S::Handle> {
    if dt_seconds <= 0.0
        || !dt_seconds.is_finite()
        || !st.position.is_finite()
        || !st.velocity.is_finite()
    {
        return GenericRecovery::empty();
    }

    let up = cfg.up_direction.safe_unit_normal();
    let cos_floor = cfg
        .floor_max_angle
        .clamp(0.0, std::f32::consts::FRAC_PI_2)
        .cos();
    let margin = cfg.safe_margin.clamp(1e-5, 0.05);
    let initial_pos = st.position;
    let was_on_floor = st.on_floor;
    let prev_plat_id = st.platform_body_id;
    let prev_plat_layer = st.platform_layer;

    let (live_plat_vel, _) = if let Some(pid) = prev_plat_id {
        let pt = if cfg.bottom_offset > 0.0 {
            st.position.sub(up.scale(cfg.bottom_offset))
        } else {
            st.position
        };
        space.body_point_velocity(pid, pt)
    } else {
        (st.platform_velocity, st.platform_angular_velocity)
    };
    let on_carrying_platform =
        was_on_floor || (st.on_wall && (prev_plat_layer & cfg.platform_wall_layers) != 0);

    // 1. Iterative penetration recovery.
    let mut recovery_out = GenericRecovery::empty();
    if let Some(solid) = solid_shape {
        let (rec_pos, rec) = recover_from_penetration_generic(
            space,
            solid,
            st.position,
            margin,
            cfg.max_recovery_iterations,
            cfg.collision_mask,
            Some(cfg.id),
            candidates_overflow,
        );
        st.position = rec_pos;
        recovery_out = rec;
        if rec.collided && cfg.recovery_as_collision {
            push_col(SlideCollisionData {
                collider_id: rec.collider_id,
                collider_handle: rec.collider_handle,
                position: rec_pos,
                normal: rec.deepest_normal,
                travel: S::Vec::ZERO,
                remainder: S::Vec::ZERO,
                depth: rec.deepest_depth,
                angle: rec.deepest_normal.dot(up).clamp(-1.0, 1.0).acos(),
                collider_velocity: S::Vec::ZERO,
                collider_angular_velocity: S::AngVec::default(),
            });
        }
    }

    st.on_floor = false;
    st.on_wall = false;
    st.on_ceiling = false;
    st.floor_normal = up;
    st.wall_normal = S::Vec::ZERO;
    st.ceiling_normal = up.neg();

    // 2. Swept moving/rotating platform carryover.
    if on_carrying_platform && live_plat_vel.len_sq() > 1e-10 {
        let disp = live_plat_vel.scale(dt_seconds);
        let delta = if let Some(solid) = solid_shape
            && let Some(hit) = cast_shape_filtered_generic(
                space,
                solid,
                st.position,
                disp,
                cfg.collision_mask,
                Some(cfg.id),
                prev_plat_id,
            ) {
            let d_len = disp.len();
            disp.scale((d_len * hit.toi - margin).max(0.0) / d_len)
        } else {
            disp
        };
        st.position = st.position.add(delta);
    }

    let initial_horiz_speed = st.velocity.sub(up.scale(st.velocity.dot(up))).len();
    let requested_horiz_zero = initial_horiz_speed <= 1e-4;
    let mut remaining_motion = st.velocity.scale(dt_seconds);
    let mut prev_normals = [S::Vec::ZERO; 16];
    let mut prev_normals_len = 0usize;
    let mut plat = PlatformCapture::empty();

    // 3. Slide loop (Godot cast_motion / cast_shape + multi-plane projection).
    if let Some(solid) = solid_shape {
        for _ in 0..cfg.max_slides.max(1) {
            let motion_len = remaining_motion.len();
            if motion_len <= 1e-6 || !motion_len.is_finite() {
                break;
            }
            let Some(hit) = cast_shape_filtered_generic(
                space,
                solid,
                st.position,
                remaining_motion,
                cfg.collision_mask,
                Some(cfg.id),
                None,
            ) else {
                st.position = st.position.add(remaining_motion);
                break;
            };

            let approach = (-hit.normal.dot(remaining_motion)).max(1e-6);
            let safe_toi = (hit.toi - margin / approach).clamp(0.0, 1.0);
            let travel = remaining_motion.scale(safe_toi);
            let remainder = remaining_motion.sub(travel);
            st.position = st.position.add(travel);

            space.push_dynamic_body(
                hit.body_id,
                hit.point,
                hit.normal,
                remaining_motion.scale(1.0 / dt_seconds),
                cfg.mass,
                cfg.push_force_factor,
            );

            let (col_vel, col_ang) = hit
                .body_id
                .map_or((S::Vec::ZERO, S::AngVec::default()), |bid| {
                    space.body_point_velocity(bid, hit.point)
                });
            let col_layer = space.collider_layer(hit.collider_handle);
            let dot_up = hit.normal.dot(up);
            let kind = classify_slide_contact(cfg.motion_mode, dot_up, cos_floor);

            match kind {
                SlideContactKind::Floor => {
                    st.on_floor = true;
                    st.floor_normal = hit.normal;
                    if (col_layer & cfg.platform_floor_layers) != 0 {
                        plat.record(
                            hit.body_id,
                            hit.collider_handle,
                            col_layer,
                            col_vel,
                            col_ang,
                        );
                    }
                }
                SlideContactKind::Ceiling => {
                    st.on_ceiling = true;
                    st.ceiling_normal = hit.normal;
                }
                SlideContactKind::Wall => {
                    st.on_wall = true;
                    st.wall_normal = hit.normal;
                    if !st.on_floor && (col_layer & cfg.platform_wall_layers) != 0 {
                        plat.record(
                            hit.body_id,
                            hit.collider_handle,
                            col_layer,
                            col_vel,
                            col_ang,
                        );
                    }
                }
            }

            push_col(SlideCollisionData {
                collider_id: hit.body_id,
                collider_handle: Some(hit.collider_handle),
                position: hit.point,
                normal: hit.normal,
                travel,
                remainder,
                depth: motion_len * (1.0 - hit.toi).max(0.0),
                angle: dot_up.clamp(-1.0, 1.0).acos(),
                collider_velocity: col_vel,
                collider_angular_velocity: col_ang,
            });

            if kind == SlideContactKind::Floor
                && cfg.floor_stop_on_slope
                && requested_horiz_zero
                && st.velocity.dot(up) <= 0.0
            {
                st.velocity = S::Vec::ZERO;
                break;
            }

            let slide_n = if kind == SlideContactKind::Wall
                && cfg.motion_mode == CharacterMotionMode::Grounded
                && cfg.floor_block_on_wall
                && (was_on_floor || st.on_floor)
            {
                let h = hit.normal.sub(up.scale(dot_up)).normalize_or_zero();
                if h.len_sq() > 0.5 { h } else { hit.normal }
            } else {
                hit.normal
            };

            if kind == SlideContactKind::Wall && cfg.wall_min_slide_angle > 0.0 {
                let m_h = if cfg.motion_mode == CharacterMotionMode::Grounded {
                    remaining_motion.sub(up.scale(remaining_motion.dot(up)))
                } else {
                    remaining_motion
                };
                if m_h.len_sq() > 1e-10
                    && m_h
                        .normalize_or_zero()
                        .dot(slide_n.neg())
                        .clamp(-1.0, 1.0)
                        .acos()
                        < cfg.wall_min_slide_angle
                {
                    if cfg.motion_mode == CharacterMotionMode::Grounded {
                        remaining_motion = up.scale(remainder.dot(up));
                        st.velocity = up.scale(st.velocity.dot(up));
                        if prev_normals_len < prev_normals.len() {
                            prev_normals[prev_normals_len] = slide_n;
                            prev_normals_len += 1;
                        }
                        continue;
                    }
                    st.velocity = S::Vec::ZERO;
                    break;
                }
            }

            let mut next_rem = remainder.sub(slide_n.scale(remainder.dot(slide_n)));
            let mut next_vel = st.velocity.sub(slide_n.scale(st.velocity.dot(slide_n)));

            if S::Vec::HAS_3D_CREASE {
                if prev_normals_len > 0 && next_rem.dot(prev_normals[prev_normals_len - 1]) < -1e-6
                {
                    let crease = prev_normals[prev_normals_len - 1].crease(slide_n);
                    if crease.len_sq() > 1e-6 {
                        let c_dir = crease.normalize_or_zero();
                        next_rem = c_dir.scale(next_rem.dot(c_dir));
                        next_vel = c_dir.scale(next_vel.dot(c_dir));
                    } else {
                        next_rem = S::Vec::ZERO;
                        next_vel = S::Vec::ZERO;
                    }
                }
                if prev_normals_len >= 2
                    && prev_normals[..prev_normals_len]
                        .iter()
                        .any(|&pn| next_rem.dot(pn) < -1e-5)
                {
                    st.velocity = S::Vec::ZERO;
                    break;
                }
            }

            if kind == SlideContactKind::Floor
                && cfg.floor_constant_speed
                && initial_horiz_speed > 1e-4
            {
                let sv_len = next_vel.len();
                if sv_len > 1e-4 {
                    next_vel = next_vel.scale(initial_horiz_speed / sv_len);
                }
                let target_r = initial_horiz_speed * dt_seconds * (1.0 - safe_toi).max(0.0);
                let cur_r = next_rem.len();
                if cur_r > 1e-5 && target_r > 1e-5 {
                    next_rem = next_rem.scale(target_r / cur_r);
                }
            }

            st.velocity = next_vel;
            remaining_motion = next_rem;
            if prev_normals_len < prev_normals.len() {
                prev_normals[prev_normals_len] = slide_n;
                prev_normals_len += 1;
            }
        }
    } else {
        st.position = st.position.add(remaining_motion);
    }

    // 4. SeparationRay pass (smooth stair climbing & suspension rays).
    if let Some(ray_hit) = resolve_separation_rays_generic(
        space,
        sep_rays,
        solid_shape,
        st.position,
        cfg.collision_mask,
        Some(cfg.id),
        margin,
    ) {
        st.position = st.position.add(ray_hit.push);
        let dot_up = ray_hit.effective_normal.dot(up);
        let (col_vel, col_ang) = ray_hit
            .body_id
            .map_or((S::Vec::ZERO, S::AngVec::default()), |bid| {
                space.body_point_velocity(bid, ray_hit.point)
            });
        let col_layer = space.collider_layer(ray_hit.collider_handle);
        match classify_slide_contact(cfg.motion_mode, dot_up, cos_floor) {
            SlideContactKind::Floor => {
                st.on_floor = true;
                st.floor_normal = ray_hit.effective_normal;
                if (col_layer & cfg.platform_floor_layers) != 0 {
                    plat.record(
                        ray_hit.body_id,
                        ray_hit.collider_handle,
                        col_layer,
                        col_vel,
                        col_ang,
                    );
                }
            }
            SlideContactKind::Ceiling => {
                st.on_ceiling = true;
                st.ceiling_normal = ray_hit.effective_normal;
            }
            SlideContactKind::Wall => {
                st.on_wall = true;
                st.wall_normal = ray_hit.effective_normal;
            }
        }
        let v_into = st.velocity.dot(ray_hit.effective_normal);
        if v_into < 0.0 {
            st.velocity = st.velocity.sub(ray_hit.effective_normal.scale(v_into));
        }
        if cfg.record_ray_collision {
            push_col(SlideCollisionData {
                collider_id: ray_hit.body_id,
                collider_handle: Some(ray_hit.collider_handle),
                position: ray_hit.point,
                normal: ray_hit.effective_normal,
                travel: ray_hit.push,
                remainder: S::Vec::ZERO,
                depth: ray_hit.depth,
                angle: dot_up.clamp(-1.0, 1.0).acos(),
                collider_velocity: col_vel,
                collider_angular_velocity: col_ang,
            });
        }
    }

    // 5. Floor snapping (Mirrors CharacterBody3D::apply_floor_snap).
    if cfg.motion_mode == CharacterMotionMode::Grounded
        && was_on_floor
        && !st.on_floor
        && st.velocity.dot(up) <= 0.0
        && cfg.floor_snap_length > 0.0
        && let Some(solid) = solid_shape
        && let Some(hit) = cast_shape_filtered_generic(
            space,
            solid,
            st.position,
            up.scale(-cfg.floor_snap_length),
            cfg.collision_mask,
            Some(cfg.id),
            None,
        )
        && hit.normal.dot(up) >= cos_floor - 1e-4
    {
        let snap_dist = (cfg.floor_snap_length * hit.toi - margin).max(0.0);
        st.position = st.position.add(up.scale(-snap_dist));
        st.on_floor = true;
        st.floor_normal = hit.normal;
        let v_down = st.velocity.dot(up);
        if v_down < 0.0 {
            st.velocity = st.velocity.sub(up.scale(v_down));
        }
        let col_layer = space.collider_layer(hit.collider_handle);
        if (col_layer & cfg.platform_floor_layers) != 0 {
            let (cv, ca) = hit
                .body_id
                .map_or((S::Vec::ZERO, S::AngVec::default()), |bid| {
                    space.body_point_velocity(bid, hit.point)
                });
            plat.record(hit.body_id, hit.collider_handle, col_layer, cv, ca);
        }
    }

    // 6. Platform velocity state & platform_on_leave momentum inheritance.
    if st.on_floor || (st.on_wall && (plat.layer & cfg.platform_wall_layers) != 0) {
        st.platform_body_id = plat.id;
        st.platform_collider_handle = plat.handle;
        st.platform_layer = plat.layer;
        st.platform_velocity = plat.vel;
        st.platform_angular_velocity = plat.ang;
    } else {
        if was_on_floor && live_plat_vel.len_sq() > 1e-8 {
            match cfg.platform_on_leave {
                PlatformOnLeave::AddVelocity => st.velocity = st.velocity.add(live_plat_vel),
                PlatformOnLeave::AddUpwardVelocity => {
                    let down = live_plat_vel.dot(up).min(0.0);
                    st.velocity = st.velocity.add(live_plat_vel.sub(up.scale(down)));
                }
                PlatformOnLeave::DoNothing => {}
            }
        }
        st.platform_body_id = None;
        st.platform_collider_handle = None;
        st.platform_layer = 0;
        st.platform_velocity = S::Vec::ZERO;
        st.platform_angular_velocity = S::AngVec::default();
    }

    // 7. Sync kinematic mirror & motion telemetry.
    space.sync_kinematic_mirror(cfg.id, st.position);
    st.last_motion = st.position.sub(initial_pos);
    st.real_velocity = st.last_motion.scale(1.0 / dt_seconds);
    recovery_out
}

enum ResolvedShape3D<'a> {
    None,
    Ball(r3d::Ball),
    Cuboid(r3d::Cuboid),
    Capsule(r3d::Capsule),
    Cylinder(r3d::Cylinder),
    Shared(&'a r3d::SharedShape),
}

impl ResolvedShape3D<'_> {
    #[inline]
    fn as_dyn(&self) -> Option<&dyn r3d::Shape> {
        match self {
            Self::None => None,
            Self::Ball(s) => Some(s),
            Self::Cuboid(s) => Some(s),
            Self::Capsule(s) => Some(s),
            Self::Cylinder(s) => Some(s),
            Self::Shared(s) => Some(s.as_ref()),
        }
    }
}

enum ResolvedShape2D<'a> {
    None,
    Ball(r2d::Ball),
    Cuboid(r2d::Cuboid),
    Capsule(r2d::Capsule),
    Shared(&'a r2d::SharedShape),
}

impl ResolvedShape2D<'_> {
    #[inline]
    fn as_dyn(&self) -> Option<&dyn r2d::Shape> {
        match self {
            Self::None => None,
            Self::Ball(s) => Some(s),
            Self::Cuboid(s) => Some(s),
            Self::Capsule(s) => Some(s),
            Self::Shared(s) => Some(s.as_ref()),
        }
    }
}

const DUMMY_RAY_3D: SeparationRaySpec3D = SeparationRaySpec3D {
    local_origin: Vec3::ZERO,
    local_dir: Vec3::NEG_Y,
    length: 0.01,
    slide_on_slope: false,
};

const DUMMY_RAY_2D: SeparationRaySpec2D = SeparationRaySpec2D {
    local_origin: [0.0, 0.0],
    local_dir: [0.0, -1.0],
    length: 0.01,
    slide_on_slope: false,
};

#[inline]
fn resolve_char_shape_3d<'a>(
    shape_override: Option<&ShapeConfig3D>,
    fallback: Collider3D,
    scratch: &'a mut CharacterScratch,
    inline_ray: &'a mut [SeparationRaySpec3D; 1],
) -> (ResolvedShape3D<'a>, &'a [SeparationRaySpec3D]) {
    match shape_override {
        None => match fallback {
            Collider3D::Sphere { radius } => (ResolvedShape3D::Ball(r3d::Ball::new(radius)), &[]),
            Collider3D::Aabb { half_extents: h } => (
                ResolvedShape3D::Cuboid(r3d::Cuboid::new(r3d::Vector::new(h.x, h.y, h.z))),
                &[],
            ),
        },
        Some(ShapeConfig3D::Ball { radius }) => {
            (ResolvedShape3D::Ball(r3d::Ball::new(*radius)), &[])
        }
        Some(ShapeConfig3D::Cuboid { half_extents: h }) => (
            ResolvedShape3D::Cuboid(r3d::Cuboid::new(r3d::Vector::new(h.x, h.y, h.z))),
            &[],
        ),
        Some(ShapeConfig3D::CapsuleY {
            half_height,
            radius,
        }) => (
            ResolvedShape3D::Capsule(r3d::Capsule::new_y(*half_height, *radius)),
            &[],
        ),
        Some(ShapeConfig3D::Cylinder {
            half_height,
            radius,
        }) => (
            ResolvedShape3D::Cylinder(r3d::Cylinder::new(*half_height, *radius)),
            &[],
        ),
        Some(ShapeConfig3D::SeparationRay {
            length,
            slide_on_slope,
        }) => {
            inline_ray[0] = SeparationRaySpec3D {
                length: if length.is_finite() && *length > 1e-4 {
                    *length
                } else {
                    0.01
                },
                slide_on_slope: *slide_on_slope,
                ..DUMMY_RAY_3D
            };
            (ResolvedShape3D::None, &inline_ray[..1])
        }
        Some(complex) => {
            let (solid, rays) = scratch.resolve_complex_shape(complex);
            (
                solid.map_or(ResolvedShape3D::None, ResolvedShape3D::Shared),
                rays,
            )
        }
    }
}

#[inline]
fn resolve_char_shape_2d<'a>(
    shape: &ShapeConfig2D,
    scratch: &'a mut CharacterScratch2D,
    inline_ray: &'a mut [SeparationRaySpec2D; 1],
) -> (ResolvedShape2D<'a>, &'a [SeparationRaySpec2D]) {
    match shape {
        ShapeConfig2D::Ball { radius } => (ResolvedShape2D::Ball(r2d::Ball::new(*radius)), &[]),
        ShapeConfig2D::Cuboid { half_extents: h } => (
            ResolvedShape2D::Cuboid(r2d::Cuboid::new(r2d::Vector::new(h[0], h[1]))),
            &[],
        ),
        ShapeConfig2D::CapsuleY {
            half_height,
            radius,
        } => (
            ResolvedShape2D::Capsule(r2d::Capsule::new_y(*half_height, *radius)),
            &[],
        ),
        ShapeConfig2D::SeparationRay {
            length,
            slide_on_slope,
        } => {
            inline_ray[0] = SeparationRaySpec2D {
                length: if length.is_finite() && *length > 1e-4 {
                    *length
                } else {
                    0.01
                },
                slide_on_slope: *slide_on_slope,
                ..DUMMY_RAY_2D
            };
            (ResolvedShape2D::None, &inline_ray[..1])
        }
        complex => {
            let (solid, rays) = scratch.resolve_complex_shape(complex);
            (
                solid.map_or(ResolvedShape2D::None, ResolvedShape2D::Shared),
                rays,
            )
        }
    }
}

/// Iterative 3D penetration recovery solver against `RapierSpace3D`.
///
/// Mirrors `GodotSpace3D::test_body_motion` recovery loop (`servers/physics_3d/godot_space_3d.cpp`)
/// and Jolt's `CharacterVirtual::UpdateGroundVelocity`/depenetration phase.
#[must_use]
pub fn recover_from_penetration_3d(
    space: &RapierSpace3D,
    shape: &r3d::SharedShape,
    start_pos: Vec3,
    safe_margin: f32,
    max_iterations: u32,
    collision_mask: u32,
    self_id: Option<NodeId>,
) -> (Vec3, RecoveryResult3D) {
    let mut overflow = Vec::new();
    let (pos, res) = recover_from_penetration_generic(
        space,
        shape.as_ref(),
        start_pos,
        safe_margin,
        max_iterations,
        collision_mask,
        self_id,
        &mut overflow,
    );
    (pos, res.into())
}

/// Iterative 2D penetration recovery solver against [`RapierSpace2D`].
///
/// Mirrors `GodotSpace2D::test_body_motion` recovery loop (`servers/physics_2d/godot_space_2d.cpp`).
#[must_use]
pub fn recover_from_penetration_2d(
    space: &RapierSpace2D,
    shape: &r2d::SharedShape,
    start_pos: [f32; 2],
    safe_margin: f32,
    max_iterations: u32,
    collision_mask: u32,
    self_id: Option<NodeId>,
) -> ([f32; 2], RecoveryResult2D) {
    let mut overflow = Vec::new();
    let (pos, res) = recover_from_penetration_generic(
        space,
        shape.as_ref(),
        start_pos,
        safe_margin,
        max_iterations,
        collision_mask,
        self_id,
        &mut overflow,
    );
    (pos, res.into())
}

/// Core Godot 4 `CharacterBody3D::move_and_slide` solver over [`RapierSpace3D`].
///
/// Mirrors `CharacterBody3D::move_and_slide` / `_move_and_slide_grounded` / `_move_and_slide_floating`
/// (`scene/3d/physics/character_body_3d.cpp`).
pub(crate) fn move_and_slide_3d_rapier(
    body: &mut CharacterBody3D,
    dt_seconds: f32,
    space: &mut RapierSpace3D,
) -> Vec3 {
    let mut scratch = std::mem::take(&mut space.char_scratch);
    let vel = move_and_slide_3d_rapier_with_scratch(body, dt_seconds, space, &mut scratch);
    space.char_scratch = scratch;
    vel
}

/// Explicit-scratch entry point for 3D `move_and_slide` over [`RapierSpace3D`].
pub fn move_and_slide_3d_rapier_with_scratch(
    body: &mut CharacterBody3D,
    dt_seconds: f32,
    space: &mut RapierSpace3D,
    scratch: &mut CharacterScratch,
) -> Vec3 {
    let cfg = CharStepCfg {
        id: body.id,
        up_direction: body.up_direction,
        floor_max_angle: body.floor_max_angle,
        floor_snap_length: body.floor_snap_length,
        max_slides: body.max_slides,
        wall_min_slide_angle: body.wall_min_slide_angle,
        floor_stop_on_slope: body.floor_stop_on_slope,
        floor_constant_speed: body.floor_constant_speed,
        floor_block_on_wall: body.floor_block_on_wall,
        safe_margin: body.safe_margin,
        recovery_as_collision: body.recovery_as_collision,
        max_recovery_iterations: body.max_recovery_iterations,
        motion_mode: body.motion_mode,
        platform_on_leave: body.platform_on_leave,
        platform_floor_layers: body.platform_floor_layers,
        platform_wall_layers: body.platform_wall_layers,
        mass: body.mass,
        push_force_factor: body.push_force_factor,
        collision_mask: body.collision_mask,
        record_ray_collision: true,
        bottom_offset: body.collider.bottom_offset(),
    };
    let mut st = CharStepState {
        position: body.position,
        velocity: body.velocity,
        on_floor: body.is_on_floor(),
        on_wall: body.is_on_wall(),
        on_ceiling: body.is_on_ceiling(),
        floor_normal: body.get_floor_normal(),
        wall_normal: body.get_wall_normal(),
        ceiling_normal: body.get_ceiling_normal(),
        platform_body_id: body.platform_body_id(),
        platform_collider_handle: None,
        platform_layer: body.platform_layer(),
        platform_velocity: body.get_platform_velocity(),
        platform_angular_velocity: body.get_platform_angular_velocity(),
        real_velocity: body.get_real_velocity(),
        last_motion: body.get_last_motion(),
    };

    let mut inline_ray = [DUMMY_RAY_3D; 1];
    let mut cand_overflow = std::mem::take(&mut scratch.candidates_overflow);
    let (resolved, sep_rays) = resolve_char_shape_3d(
        body.shape_override.as_ref(),
        body.collider,
        scratch,
        &mut inline_ray,
    );
    body.reset_tick_contact_state(cfg.up_direction.safe_unit_normal());

    move_and_slide_generic(
        &cfg,
        &mut st,
        dt_seconds,
        space,
        resolved.as_dyn(),
        sep_rays,
        &mut cand_overflow,
        |c| {
            body.push_slide_collision(CharacterSlideCollision3D {
                collider_id: c.collider_id,
                collider_handle: c.collider_handle,
                position: c.position,
                normal: c.normal,
                travel: c.travel,
                remainder: c.remainder,
                depth: c.depth,
                angle: c.angle,
                collider_velocity: c.collider_velocity,
                collider_angular_velocity: c.collider_angular_velocity,
            });
        },
    );
    scratch.candidates_overflow = cand_overflow;

    body.position = st.position;
    body.velocity = st.velocity;
    if st.on_floor {
        body.set_floor_hit(st.floor_normal);
    }
    if st.on_wall {
        body.set_wall_hit(st.wall_normal);
    }
    if st.on_ceiling {
        body.set_ceiling_hit(st.ceiling_normal);
    }
    if st.platform_body_id.is_some() || st.platform_layer != 0 {
        body.set_platform_state(
            st.platform_body_id,
            st.platform_collider_handle,
            st.platform_layer,
            st.platform_velocity,
            st.platform_angular_velocity,
        );
    } else {
        body.clear_platform_state();
    }
    body.set_motion_telemetry(st.last_motion, st.real_velocity);
    body.velocity
}

/// Single-sweep `move_and_collide` for [`CharacterBody3D`] over [`RapierSpace3D`].
///
/// Mirrors `PhysicsBody3D::move_and_collide` (`scene/3d/physics/physics_body_3d.cpp`).
pub(crate) fn move_and_collide_3d_rapier(
    body: &mut CharacterBody3D,
    motion: Vec3,
    space: &mut RapierSpace3D,
    test_only: bool,
) -> Option<CharacterSlideCollision3D> {
    if motion.length_squared() <= 1e-12 || !motion.is_finite() {
        return None;
    }
    let mut scratch = std::mem::take(&mut space.char_scratch);
    let mut inline_ray = [DUMMY_RAY_3D; 1];
    let mut cand_overflow = std::mem::take(&mut scratch.candidates_overflow);
    let (resolved, _) = resolve_char_shape_3d(
        body.shape_override.as_ref(),
        body.collider,
        &mut scratch,
        &mut inline_ray,
    );
    let out = if let Some(solid) = resolved.as_dyn() {
        let margin = body.safe_margin.clamp(1e-5, 0.05);
        let up = body.up_direction.safe_unit_normal();
        let (start_pos, _) = recover_from_penetration_generic(
            space,
            solid,
            body.position,
            margin,
            body.max_recovery_iterations,
            body.collision_mask,
            Some(body.id),
            &mut cand_overflow,
        );
        if let Some(hit) = cast_shape_filtered_generic(
            space,
            solid,
            start_pos,
            motion,
            body.collision_mask,
            Some(body.id),
            None,
        ) {
            let safe_toi = (hit.toi - margin / (-hit.normal.dot(motion)).max(1e-6)).clamp(0.0, 1.0);
            let travel = motion * safe_toi;
            if !test_only {
                body.position = start_pos + travel;
                space.sync_kinematic_mirror(body.id, body.position);
            }
            let (col_vel, col_ang) = hit.body_id.map_or((Vec3::ZERO, Vec3::ZERO), |bid| {
                space.get_body_point_velocity(bid, hit.point)
            });
            Some(CharacterSlideCollision3D {
                collider_id: hit.body_id,
                collider_handle: Some(hit.collider_handle),
                position: hit.point,
                normal: hit.normal,
                travel,
                remainder: motion - travel,
                depth: motion.length() * (1.0 - hit.toi).max(0.0),
                angle: hit.normal.dot(up).clamp(-1.0, 1.0).acos(),
                collider_velocity: col_vel,
                collider_angular_velocity: col_ang,
            })
        } else {
            if !test_only {
                body.position = start_pos + motion;
                space.sync_kinematic_mirror(body.id, body.position);
            }
            None
        }
    } else {
        None
    };
    scratch.candidates_overflow = cand_overflow;
    space.char_scratch = scratch;
    out
}

/// Apply floor snap downward for [`CharacterBody3D`] over [`RapierSpace3D`].
pub(crate) fn apply_floor_snap_3d_rapier(
    body: &mut CharacterBody3D,
    space: &RapierSpace3D,
) -> bool {
    if body.floor_snap_length <= 0.0 || !body.floor_snap_length.is_finite() {
        return false;
    }
    let mut scratch = CharacterScratch::default();
    let mut inline_ray = [DUMMY_RAY_3D; 1];
    let (resolved, _) = resolve_char_shape_3d(
        body.shape_override.as_ref(),
        body.collider,
        &mut scratch,
        &mut inline_ray,
    );
    let Some(solid) = resolved.as_dyn() else {
        return false;
    };
    let up = body.up_direction.safe_unit_normal();
    let cos_floor = body
        .floor_max_angle
        .clamp(0.0, std::f32::consts::FRAC_PI_2)
        .cos();
    let margin = body.safe_margin.clamp(1e-5, 0.05);
    if let Some(hit) = cast_shape_filtered_generic(
        space,
        solid,
        body.position,
        -up * body.floor_snap_length,
        body.collision_mask,
        Some(body.id),
        None,
    ) && hit.normal.dot(up) >= cos_floor - 1e-4
    {
        body.position += -up * (body.floor_snap_length * hit.toi - margin).max(0.0);
        body.set_floor_hit(hit.normal);
        return true;
    }
    false
}

// ============================================================================
// 1b. Production 2D CharacterBody over RapierSpace2D
// ============================================================================

/// Full Godot 4 `CharacterBody2D` wired directly to [`RapierSpace2D`].
///
/// Mirrors `CharacterBody2D` (`scene/2d/physics/character_body_2d.h`, `character_body_2d.cpp`).
#[derive(Clone, Debug, PartialEq)]
pub struct GodotCharacterBody2D {
    pub id: NodeId,
    pub position: [f32; 2],
    pub velocity: [f32; 2],
    pub up_direction: [f32; 2],
    pub shape: ShapeConfig2D,
    pub floor_max_angle: f32,
    pub floor_snap_length: f32,
    pub max_slides: u32,
    pub wall_min_slide_angle: f32,
    pub floor_stop_on_slope: bool,
    pub floor_constant_speed: bool,
    pub floor_block_on_wall: bool,
    pub safe_margin: f32,
    pub max_recovery_iterations: u32,
    pub motion_mode: CharacterMotionMode,
    pub platform_on_leave: PlatformOnLeave,
    pub platform_floor_layers: u32,
    pub platform_wall_layers: u32,
    pub mass: f32,
    pub push_force_factor: f32,
    pub collision_layer: u32,
    pub collision_mask: u32,
    on_floor: bool,
    on_wall: bool,
    on_ceiling: bool,
    floor_normal: [f32; 2],
    wall_normal: [f32; 2],
    ceiling_normal: [f32; 2],
    platform_body_id: Option<NodeId>,
    platform_layer: u32,
    platform_velocity: [f32; 2],
    platform_angular_velocity: f32,
    real_velocity: [f32; 2],
    last_motion: [f32; 2],
    slide_collisions: Vec<CharacterSlideCollision2D>,
}

impl GodotCharacterBody2D {
    /// Construct a new Godot 4 2D character body over `RapierSpace2D`.
    #[must_use]
    pub fn new(id: NodeId, position: [f32; 2], shape: ShapeConfig2D) -> Self {
        Self {
            id,
            position,
            velocity: [0.0, 0.0],
            up_direction: [0.0, 1.0],
            shape,
            floor_max_angle: std::f32::consts::FRAC_PI_4,
            floor_snap_length: 0.1,
            max_slides: 4,
            wall_min_slide_angle: 15.0_f32.to_radians(),
            floor_stop_on_slope: true,
            floor_constant_speed: false,
            floor_block_on_wall: true,
            safe_margin: 0.001,
            max_recovery_iterations: 4,
            motion_mode: CharacterMotionMode::Grounded,
            platform_on_leave: PlatformOnLeave::AddVelocity,
            platform_floor_layers: u32::MAX,
            platform_wall_layers: 0,
            mass: 70.0,
            push_force_factor: 1.0,
            collision_layer: 1,
            collision_mask: 1,
            on_floor: false,
            on_wall: false,
            on_ceiling: false,
            floor_normal: [0.0, 1.0],
            wall_normal: [0.0, 0.0],
            ceiling_normal: [0.0, -1.0],
            platform_body_id: None,
            platform_layer: 0,
            platform_velocity: [0.0, 0.0],
            platform_angular_velocity: 0.0,
            real_velocity: [0.0, 0.0],
            last_motion: [0.0, 0.0],
            slide_collisions: Vec::new(),
        }
    }

    #[must_use]
    pub const fn is_on_floor(&self) -> bool {
        self.on_floor
    }
    #[must_use]
    pub const fn is_on_wall(&self) -> bool {
        self.on_wall
    }
    #[must_use]
    pub const fn is_on_ceiling(&self) -> bool {
        self.on_ceiling
    }
    #[must_use]
    pub const fn get_floor_normal(&self) -> [f32; 2] {
        self.floor_normal
    }
    #[must_use]
    pub const fn get_wall_normal(&self) -> [f32; 2] {
        self.wall_normal
    }
    #[must_use]
    pub const fn get_ceiling_normal(&self) -> [f32; 2] {
        self.ceiling_normal
    }
    #[must_use]
    pub const fn get_platform_velocity(&self) -> [f32; 2] {
        self.platform_velocity
    }
    #[must_use]
    pub const fn get_platform_angular_velocity(&self) -> f32 {
        self.platform_angular_velocity
    }
    #[must_use]
    pub const fn get_real_velocity(&self) -> [f32; 2] {
        self.real_velocity
    }
    #[must_use]
    pub const fn get_last_motion(&self) -> [f32; 2] {
        self.last_motion
    }
    #[must_use]
    pub fn get_slide_collisions(&self) -> &[CharacterSlideCollision2D] {
        &self.slide_collisions
    }

    /// Run iterative 2D depenetration recovery against `RapierSpace2D`.
    pub fn recover_from_penetration_rapier(&mut self, space: &RapierSpace2D) -> RecoveryResult2D {
        let mut scratch = CharacterScratch2D::default();
        let mut inline_ray = [DUMMY_RAY_2D; 1];
        let (resolved, _) = resolve_char_shape_2d(&self.shape, &mut scratch, &mut inline_ray);
        let Some(solid) = resolved.as_dyn() else {
            return RecoveryResult2D::default();
        };
        let mut overflow = Vec::new();
        let (pos, res) = recover_from_penetration_generic(
            space,
            solid,
            self.position,
            self.safe_margin,
            self.max_recovery_iterations,
            self.collision_mask,
            Some(self.id),
            &mut overflow,
        );
        self.position = pos;
        res.into()
    }

    fn move_and_slide_rapier_internal(
        &mut self,
        dt_seconds: f32,
        space: &mut RapierSpace2D,
        shape_override: Option<&ShapeConfig2D>,
    ) -> ([f32; 2], RecoveryResult2D) {
        let cfg = CharStepCfg {
            id: self.id,
            up_direction: self.up_direction,
            floor_max_angle: self.floor_max_angle,
            floor_snap_length: self.floor_snap_length,
            max_slides: self.max_slides,
            wall_min_slide_angle: self.wall_min_slide_angle,
            floor_stop_on_slope: self.floor_stop_on_slope,
            floor_constant_speed: self.floor_constant_speed,
            floor_block_on_wall: self.floor_block_on_wall,
            safe_margin: self.safe_margin,
            recovery_as_collision: false,
            max_recovery_iterations: self.max_recovery_iterations,
            motion_mode: self.motion_mode,
            platform_on_leave: self.platform_on_leave,
            platform_floor_layers: self.platform_floor_layers,
            platform_wall_layers: self.platform_wall_layers,
            mass: self.mass,
            push_force_factor: self.push_force_factor,
            collision_mask: self.collision_mask,
            record_ray_collision: false,
            bottom_offset: 0.0,
        };
        let mut st = CharStepState {
            position: self.position,
            velocity: self.velocity,
            on_floor: self.on_floor,
            on_wall: self.on_wall,
            on_ceiling: self.on_ceiling,
            floor_normal: self.floor_normal,
            wall_normal: self.wall_normal,
            ceiling_normal: self.ceiling_normal,
            platform_body_id: self.platform_body_id,
            platform_collider_handle: None,
            platform_layer: self.platform_layer,
            platform_velocity: self.platform_velocity,
            platform_angular_velocity: self.platform_angular_velocity,
            real_velocity: self.real_velocity,
            last_motion: self.last_motion,
        };

        let mut scratch = std::mem::take(&mut space.char_scratch);
        let mut inline_ray = [DUMMY_RAY_2D; 1];
        let mut cand_overflow = std::mem::take(&mut scratch.candidates_overflow);
        let (resolved, sep_rays) = resolve_char_shape_2d(
            shape_override.unwrap_or(&self.shape),
            &mut scratch,
            &mut inline_ray,
        );
        self.slide_collisions.clear();
        let rec = move_and_slide_generic(
            &cfg,
            &mut st,
            dt_seconds,
            space,
            resolved.as_dyn(),
            sep_rays,
            &mut cand_overflow,
            |c| {
                self.slide_collisions.push(CharacterSlideCollision2D {
                    collider_id: c.collider_id,
                    collider_handle: c.collider_handle,
                    position: c.position,
                    normal: c.normal,
                    travel: c.travel,
                    remainder: c.remainder,
                    depth: c.depth,
                    angle: c.angle,
                    collider_velocity: c.collider_velocity,
                    collider_angular_velocity: c.collider_angular_velocity,
                });
            },
        );
        scratch.candidates_overflow = cand_overflow;
        space.char_scratch = scratch;

        self.position = st.position;
        self.velocity = st.velocity;
        self.on_floor = st.on_floor;
        self.on_wall = st.on_wall;
        self.on_ceiling = st.on_ceiling;
        self.floor_normal = st.floor_normal;
        self.wall_normal = st.wall_normal;
        self.ceiling_normal = st.ceiling_normal;
        self.platform_body_id = st.platform_body_id;
        self.platform_layer = st.platform_layer;
        self.platform_velocity = st.platform_velocity;
        self.platform_angular_velocity = st.platform_angular_velocity;
        self.real_velocity = st.real_velocity;
        self.last_motion = st.last_motion;
        (self.velocity, rec.into())
    }

    /// Execute full Godot 4 2D `move_and_slide` over [`RapierSpace2D`].
    pub fn move_and_slide_rapier(
        &mut self,
        dt_seconds: f32,
        space: &mut RapierSpace2D,
    ) -> [f32; 2] {
        self.move_and_slide_rapier_internal(dt_seconds, space, None)
            .0
    }
}

impl CharacterBody2D {
    /// Wire existing [`CharacterBody2D`] directly to [`RapierSpace2D`] with depenetration,
    /// slope/wall sliding, one-way platforms, separation rays, and dynamic rigid-body pushes.
    pub fn move_and_slide_rapier(
        &mut self,
        dt_seconds: f32,
        space: &mut RapierSpace2D,
        shape: &ShapeConfig2D,
    ) -> CharacterMotionReport2D {
        let sentinel_id = NodeId::new(u32::MAX - 1, 1).expect("non-zero sentinel NodeId");
        let mut controller = GodotCharacterBody2D::new(
            sentinel_id,
            self.position,
            ShapeConfig2D::Ball { radius: 0.1 },
        );
        controller.velocity = self.velocity;
        controller.up_direction = self.up_direction;
        controller.floor_max_angle = self.floor_max_angle;
        controller.on_floor = self.is_on_floor;
        controller.on_wall = self.is_on_wall;
        controller.on_ceiling = self.is_on_ceiling;
        controller.floor_normal = self.floor_normal;
        controller.wall_normal = self.wall_normal;

        let (vel, recovery) =
            controller.move_and_slide_rapier_internal(dt_seconds, space, Some(shape));
        self.position = controller.position;
        self.velocity = vel;
        self.is_on_floor = controller.is_on_floor();
        self.is_on_wall = controller.is_on_wall();
        self.is_on_ceiling = controller.is_on_ceiling();
        self.floor_normal = controller.get_floor_normal();
        self.wall_normal = controller.get_wall_normal();

        CharacterMotionReport2D {
            velocity: vel,
            real_velocity: controller.get_real_velocity(),
            platform_velocity: controller.get_platform_velocity(),
            platform_angular_velocity: controller.get_platform_angular_velocity(),
            recovery,
            collisions: controller.slide_collisions,
        }
    }
}

// ============================================================================
// 2. Unified Area3D / Area2D Space Override Zone Builders
// ============================================================================

/// Ergonomic presets for Godot 4 `Area3D` space override volumes (`scene/3d/physics/area_3d.h`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Area3DZoneBuilder;

/// Ergonomic presets for Godot 4 `Area2D` space override volumes (`scene/2d/physics/area_2d.h`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Area2DZoneBuilder;

macro_rules! impl_area_zone_common {
    ($Builder:ident, $Cfg:ident, $V:ty, $norm:expr) => {
        impl $Builder {
            /// Zero-gravity volume replacing world gravity with zero.
            #[must_use]
            pub fn zero_gravity(priority: i32) -> $Cfg {
                $Cfg {
                    priority,
                    gravity_space_override: SpaceOverrideMode::Replace,
                    gravity: 0.0,
                    ..Default::default()
                }
            }

            /// Custom directional gravity override (`Replace` or `Combine`).
            #[must_use]
            pub fn custom_gravity(
                priority: i32,
                mode: SpaceOverrideMode,
                direction: $V,
                magnitude: f32,
            ) -> $Cfg {
                $Cfg {
                    priority,
                    gravity_space_override: mode,
                    gravity_direction: ($norm)(direction),
                    gravity: magnitude,
                    ..Default::default()
                }
            }

            /// Radial point-gravity attractor (e.g. planetoid / black hole).
            #[must_use]
            pub fn point_gravity(
                priority: i32,
                mode: SpaceOverrideMode,
                local_center: $V,
                strength: f32,
                unit_distance: f32,
            ) -> $Cfg {
                $Cfg {
                    priority,
                    gravity_space_override: mode,
                    gravity_point: true,
                    gravity_point_center: local_center,
                    gravity_point_unit_distance: unit_distance,
                    gravity: strength,
                    ..Default::default()
                }
            }

            /// High-damping viscosity zone (mud, tar, slow-motion field).
            #[must_use]
            pub fn damping_zone(
                priority: i32,
                mode: SpaceOverrideMode,
                linear_damp: f32,
                angular_damp: f32,
            ) -> $Cfg {
                $Cfg {
                    priority,
                    linear_damp_space_override: mode,
                    linear_damp,
                    angular_damp_space_override: mode,
                    angular_damp,
                    ..Default::default()
                }
            }
        }
    };
}

impl_area_zone_common!(
    Area3DZoneBuilder,
    Area3DOverrideConfig,
    Vec3,
    Vec3::normalize_or_zero
);
impl_area_zone_common!(
    Area2DZoneBuilder,
    Area2DOverrideConfig,
    [f32; 2],
    |d: [f32; 2]| d
);

impl Area3DZoneBuilder {
    /// Water / fluid buoyancy pool with surface height, density, drag, and optional current.
    #[must_use]
    pub fn buoyancy_water(
        priority: i32,
        surface_y: f32,
        fluid_density: f32,
        flow_velocity: Vec3,
    ) -> Area3DOverrideConfig {
        Area3DOverrideConfig {
            priority,
            buoyancy: Some(AreaBuoyancyZone3D {
                fluid_density,
                surface_y,
                linear_drag: 2.5,
                angular_drag: 2.0,
                flow_velocity,
            }),
            ..Default::default()
        }
    }

    /// Directional/turbulent wind zone affecting rigid bodies and `SoftBody3D` cloth.
    #[must_use]
    pub fn wind_zone(
        priority: i32,
        direction: Vec3,
        force_magnitude: f32,
        attenuation_factor: f32,
        turbulence_amplitude: f32,
    ) -> Area3DOverrideConfig {
        Area3DOverrideConfig {
            priority,
            wind: Some(AreaWindZone3D {
                direction: direction.normalize_or_zero(),
                force_magnitude,
                attenuation_factor,
                turbulence_amplitude,
                turbulence_frequency: 3.0,
            }),
            ..Default::default()
        }
    }
}

impl Area2DZoneBuilder {
    #[must_use]
    pub fn wind_zone(
        priority: i32,
        direction: [f32; 2],
        force_magnitude: f32,
    ) -> Area2DOverrideConfig {
        Area2DOverrideConfig {
            priority,
            wind: Some(AreaWindZone2D {
                direction,
                force_magnitude,
                attenuation_factor: 0.0,
                turbulence_amplitude: 0.0,
                turbulence_frequency: 2.0,
            }),
            ..Default::default()
        }
    }

    #[must_use]
    pub fn buoyancy_water(
        priority: i32,
        surface_y: f32,
        fluid_density: f32,
    ) -> Area2DOverrideConfig {
        Area2DOverrideConfig {
            priority,
            buoyancy: Some(AreaBuoyancyZone2D {
                fluid_density,
                surface_y,
                linear_drag: 2.0,
                angular_drag: 2.0,
                flow_velocity: [0.0, 0.0],
            }),
            ..Default::default()
        }
    }
}

// ============================================================================
// 3. Live SoftBody3D (XPBD Cloth & Volumetric Soft Body coupled to RapierSpace3D)
// ============================================================================

/// Single simulated vertex/node in a [`SoftBody3D`] mesh.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SoftBodyParticle3D {
    pub position: Vec3,
    pub prev_position: Vec3,
    pub velocity: Vec3,
    pub inv_mass: f32,
    pub pinned: bool,
    /// Optional live attachment to a `RapierSpace3D` rigid body `(body_id, local_offset)`.
    pub pinned_to_body: Option<(NodeId, Vec3)>,
}

/// XPBD stretch/shear distance constraint between two vertices.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SoftDistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_length: f32,
    pub compliance: f32,
    pub lambda: f32,
}

/// XPBD bending constraint across opposite vertices of adjacent triangles.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SoftBendingConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_distance: f32,
    pub compliance: f32,
    pub lambda: f32,
}

/// XPBD tetrahedral volume-preservation constraint for 3D volumetric soft bodies.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SoftTetraConstraint {
    pub indices: [usize; 4],
    pub rest_volume: f32,
    pub compliance: f32,
    pub lambda: f32,
}

/// Live XPBD cloth and volumetric soft body coupled two-way with [`RapierSpace3D`].
///
/// Mirrors Godot 4 `SoftBody3D` (`scene/3d/physics/soft_body_3d.h`, `servers/physics_3d/godot_soft_body_3d.h`)
/// with deterministic substepped XPBD constraints, live rigid-body pinning, `Area3D` wind/gravity
/// coupling, and two-way Rapier collider deflection & impulse feedback.
#[derive(Clone, Debug)]
pub struct SoftBody3D {
    pub id: NodeId,
    pub particles: Vec<SoftBodyParticle3D>,
    pub triangles: Vec<[usize; 3]>,
    pub distance_constraints: Vec<SoftDistanceConstraint>,
    pub bending_constraints: Vec<SoftBendingConstraint>,
    pub tetra_constraints: Vec<SoftTetraConstraint>,
    pub substeps: u32,
    pub particle_radius: f32,
    pub linear_damping: f32,
    pub surface_friction: f32,
    pub aerodynamic_drag: f32,
    pub two_way_coupling_strength: f32,
    pub collision_mask: u32,
    pub exclude_bodies: Vec<NodeId>,
}

impl SoftBody3D {
    fn from_parts(
        id: NodeId,
        particles: Vec<SoftBodyParticle3D>,
        triangles: Vec<[usize; 3]>,
        distance_constraints: Vec<SoftDistanceConstraint>,
        bending_constraints: Vec<SoftBendingConstraint>,
    ) -> Self {
        Self {
            id,
            particles,
            triangles,
            distance_constraints,
            bending_constraints,
            tetra_constraints: Vec::new(),
            substeps: 6,
            particle_radius: 0.03,
            linear_damping: 0.02,
            surface_friction: 0.4,
            aerodynamic_drag: 0.35,
            two_way_coupling_strength: 1.0,
            collision_mask: u32::MAX,
            exclude_bodies: Vec::new(),
        }
    }

    /// Build a structured cloth grid hanging/lying in the X-Z or X-Y plane with structural,
    /// diagonal shear, and 2-hop isometric bending constraints.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new_cloth_grid(
        id: NodeId,
        origin: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        cols: usize,
        rows: usize,
        total_mass: f32,
        stretch_compliance: f32,
        bend_compliance: f32,
    ) -> Self {
        let (cols, rows) = (cols.max(2), rows.max(2));
        let count = cols * rows;
        let inv_mass = count as f32 / total_mass.max(0.05);
        let mut particles = Vec::with_capacity(count);
        for r in 0..rows {
            let fv = r as f32 / (rows - 1) as f32;
            for c in 0..cols {
                let pos = origin + axis_u * (c as f32 / (cols - 1) as f32) + axis_v * fv;
                particles.push(SoftBodyParticle3D {
                    position: pos,
                    prev_position: pos,
                    velocity: Vec3::ZERO,
                    inv_mass,
                    pinned: false,
                    pinned_to_body: None,
                });
            }
        }

        let idx = |r: usize, c: usize| r * cols + c;
        let mut triangles = Vec::with_capacity((rows - 1) * (cols - 1) * 2);
        let mut dists = Vec::new();
        let mut bends = Vec::new();
        let stretch = stretch_compliance.max(0.0);
        let shear = (stretch_compliance * 2.0).max(0.0);
        let bend = bend_compliance.max(0.0);
        let mut add_dist = |a: usize, b: usize, compliance: f32| {
            dists.push(SoftDistanceConstraint {
                a,
                b,
                rest_length: particles[a].position.distance(particles[b].position),
                compliance,
                lambda: 0.0,
            });
        };
        let mut add_bend = |a: usize, b: usize| {
            bends.push(SoftBendingConstraint {
                a,
                b,
                rest_distance: particles[a].position.distance(particles[b].position),
                compliance: bend,
                lambda: 0.0,
            });
        };

        for r in 0..rows {
            for c in 0..cols {
                let i = idx(r, c);
                if c + 1 < cols {
                    add_dist(i, idx(r, c + 1), stretch);
                }
                if r + 1 < rows {
                    add_dist(i, idx(r + 1, c), stretch);
                }
                if r + 1 < rows && c + 1 < cols {
                    let (i00, i10, i01, i11) = (i, idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1));
                    triangles.push([i00, i10, i11]);
                    triangles.push([i00, i11, i01]);
                    add_dist(i00, i11, shear);
                    add_dist(i10, i01, shear);
                }
                if c + 2 < cols {
                    add_bend(i, idx(r, c + 2));
                }
                if r + 2 < rows {
                    add_bend(i, idx(r + 2, c));
                }
            }
        }

        Self::from_parts(id, particles, triangles, dists, bends)
    }

    /// Build a cloth/soft-body from an arbitrary triangle mesh, automatically deriving
    /// unique edge distance constraints and adjacent-triangle bending constraints.
    #[must_use]
    pub fn new_from_mesh(
        id: NodeId,
        positions: &[Vec3],
        triangles: &[[usize; 3]],
        total_mass: f32,
        stretch_compliance: f32,
        bend_compliance: f32,
    ) -> Self {
        let inv_mass = positions.len().max(1) as f32 / total_mass.max(0.05);
        let particles = positions
            .iter()
            .map(|&pos| SoftBodyParticle3D {
                position: pos,
                prev_position: pos,
                velocity: Vec3::ZERO,
                inv_mass,
                pinned: false,
                pinned_to_body: None,
            })
            .collect();

        let mut edge_to_opposite: BTreeMap<(usize, usize), ([usize; 2], u8)> = BTreeMap::new();
        for &[i0, i1, i2] in triangles {
            if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                continue;
            }
            for &(u, v, opp) in &[(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
                let key = if u < v { (u, v) } else { (v, u) };
                let entry = edge_to_opposite.entry(key).or_insert(([0, 0], 0));
                if (entry.1 as usize) < 2 {
                    entry.0[entry.1 as usize] = opp;
                }
                entry.1 = entry.1.saturating_add(1);
            }
        }

        let mut dists = Vec::with_capacity(edge_to_opposite.len());
        let mut bends = Vec::new();
        for ((a, b), (opps, count)) in edge_to_opposite {
            dists.push(SoftDistanceConstraint {
                a,
                b,
                rest_length: positions[a].distance(positions[b]),
                compliance: stretch_compliance.max(0.0),
                lambda: 0.0,
            });
            if count == 2 && opps[0] != opps[1] {
                let (o0, o1) = (opps[0], opps[1]);
                bends.push(SoftBendingConstraint {
                    a: o0,
                    b: o1,
                    rest_distance: positions[o0].distance(positions[o1]),
                    compliance: bend_compliance.max(0.0),
                    lambda: 0.0,
                });
            }
        }

        Self::from_parts(id, particles, triangles.to_vec(), dists, bends)
    }

    /// Build a 3D volumetric soft box decomposed into 5 volume-preserving tetrahedra.
    #[must_use]
    pub fn new_tetrahedral_box(
        id: NodeId,
        center: Vec3,
        half_extents: Vec3,
        total_mass: f32,
        stretch_compliance: f32,
        volume_compliance: f32,
    ) -> Self {
        let hx = half_extents.x.abs().max(0.05);
        let hy = half_extents.y.abs().max(0.05);
        let hz = half_extents.z.abs().max(0.05);
        let corners = [
            center + Vec3::new(-hx, -hy, -hz), // 0
            center + Vec3::new(hx, -hy, -hz),  // 1
            center + Vec3::new(hx, hy, -hz),   // 2
            center + Vec3::new(-hx, hy, -hz),  // 3
            center + Vec3::new(-hx, -hy, hz),  // 4
            center + Vec3::new(hx, -hy, hz),   // 5
            center + Vec3::new(hx, hy, hz),    // 6
            center + Vec3::new(-hx, hy, hz),   // 7
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2], // -Z
            [4, 5, 6],
            [4, 6, 7], // +Z
            [0, 1, 5],
            [0, 5, 4], // -Y
            [3, 7, 6],
            [3, 6, 2], // +Y
            [0, 4, 7],
            [0, 7, 3], // -X
            [1, 2, 6],
            [1, 6, 5], // +X
        ];
        // 5-tetrahedron Kuhn decomposition of a cube (strictly positive signed volume).
        let raw_tets: [[usize; 4]; 5] = [
            [0, 1, 2, 5],
            [0, 2, 3, 7],
            [0, 4, 5, 7],
            [2, 5, 6, 7],
            [0, 2, 5, 7],
        ];

        let mut sb = Self::new_from_mesh(
            id,
            &corners,
            &triangles,
            total_mass,
            stretch_compliance,
            stretch_compliance * 2.0,
        );

        let mut edge_set: BTreeMap<(usize, usize), ()> = BTreeMap::new();
        for c in &sb.distance_constraints {
            let key = if c.a < c.b { (c.a, c.b) } else { (c.b, c.a) };
            edge_set.insert(key, ());
        }

        for mut tet in raw_tets {
            let mut vol = signed_tet_volume(
                corners[tet[0]],
                corners[tet[1]],
                corners[tet[2]],
                corners[tet[3]],
            );
            if vol < 0.0 {
                tet.swap(2, 3);
                vol = -vol;
            }
            sb.tetra_constraints.push(SoftTetraConstraint {
                indices: tet,
                rest_volume: vol,
                compliance: volume_compliance.max(0.0),
                lambda: 0.0,
            });
            for &(u, v) in &[
                (tet[0], tet[1]),
                (tet[0], tet[2]),
                (tet[0], tet[3]),
                (tet[1], tet[2]),
                (tet[1], tet[3]),
                (tet[2], tet[3]),
            ] {
                let key = if u < v { (u, v) } else { (v, u) };
                if edge_set.insert(key, ()).is_none() {
                    sb.distance_constraints.push(SoftDistanceConstraint {
                        a: key.0,
                        b: key.1,
                        rest_length: corners[key.0].distance(corners[key.1]),
                        compliance: stretch_compliance.max(0.0),
                        lambda: 0.0,
                    });
                }
            }
        }

        sb
    }

    /// Pin a vertex at its current world position.
    pub fn pin_vertex(&mut self, index: usize) {
        if let Some(p) = self.particles.get_mut(index) {
            p.pinned = true;
            p.velocity = Vec3::ZERO;
        }
    }

    /// Unpin a vertex so it simulates freely again.
    pub fn unpin_vertex(&mut self, index: usize) {
        if let Some(p) = self.particles.get_mut(index) {
            p.pinned = false;
            p.pinned_to_body = None;
        }
    }

    /// Pin a vertex to a live `RapierSpace3D` rigid body at a body-local offset.
    ///
    /// Mirrors `SoftBody3D::set_point_pinned` with spatial attachment (`scene/3d/physics/soft_body_3d.cpp`).
    pub fn attach_vertex_to_body(&mut self, index: usize, body_id: NodeId, local_offset: Vec3) {
        if let Some(p) = self.particles.get_mut(index) {
            p.pinned = true;
            p.pinned_to_body = Some((body_id, local_offset));
        }
    }

    /// Detach a vertex from any rigid body while optionally keeping it world-pinned.
    pub fn detach_vertex(&mut self, index: usize, keep_pinned: bool) {
        if let Some(p) = self.particles.get_mut(index) {
            p.pinned_to_body = None;
            p.pinned = keep_pinned;
        }
    }

    /// Step the XPBD soft body forward by `dt_seconds`, colliding two-way against all solid
    /// colliders in [`RapierSpace3D`] and sampling `Area3D` gravity & wind zones (zero steady-state alloc).
    pub fn step(&mut self, dt_seconds: f32, space: &mut RapierSpace3D) {
        let mut scratch = std::mem::take(&mut space.soft_body_scratch);
        self.step_with_scratch(dt_seconds, space, &mut scratch);
        space.soft_body_scratch = scratch;
    }

    /// Explicit-scratch entry point for zero-allocation steady-state XPBD soft-body stepping.
    pub fn step_with_scratch(
        &mut self,
        dt_seconds: f32,
        space: &mut RapierSpace3D,
        scratch: &mut SoftBodyScratch,
    ) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() || self.particles.is_empty() {
            return;
        }

        let substeps = self.substeps.clamp(1, 32);
        let h = dt_seconds / substeps as f32;
        let inv_h = 1.0 / h;
        let inv_h_sq = inv_h * inv_h;
        let damp = (1.0 - self.linear_damping * h).clamp(0.0, 1.0);
        let friction_clamped = self.surface_friction.clamp(0.0, 1.0);

        // Compute mesh centroid for Area3D gravity/wind lookup.
        let centroid = self
            .particles
            .iter()
            .fold(Vec3::ZERO, |acc, p| acc + p.position)
            / self.particles.len() as f32;
        let env = space.sample_environment_at(centroid, self.collision_mask, 0.0, 0.0);

        // Precompute aerodynamic forces per triangle from Area3D wind zone using reusable scratch.
        let has_wind = env.wind_acceleration.length_squared() > 1e-8 && self.aerodynamic_drag > 0.0;
        if has_wind {
            scratch.aero_acc.resize(self.particles.len(), Vec3::ZERO);
            scratch.aero_acc.fill(Vec3::ZERO);
            for &[i0, i1, i2] in &self.triangles {
                let p0 = self.particles[i0].position;
                let p1 = self.particles[i1].position;
                let p2 = self.particles[i2].position;
                let cross = (p1 - p0).cross(p2 - p0);
                let area = 0.5 * cross.length();
                if area <= 1e-6 {
                    continue;
                }
                let n = cross / (2.0 * area);
                let tri_vel = (self.particles[i0].velocity
                    + self.particles[i1].velocity
                    + self.particles[i2].velocity)
                    * (1.0 / 3.0);
                let rel_wind = env.wind_acceleration - tri_vel;
                let f_n = n * rel_wind.dot(n);
                let f_third =
                    (f_n * 0.7 + rel_wind * 0.3) * (self.aerodynamic_drag * (0.5 + area) / 3.0);
                scratch.aero_acc[i0] += f_third;
                scratch.aero_acc[i1] += f_third;
                scratch.aero_acc[i2] += f_third;
            }
        }

        // Reuse two-way rigid-body impulse buffer across ticks.
        scratch.rigid_impulses.clear();
        let groups = r3d::InteractionGroups::all()
            .with_filter(r3d::Group::from_bits_truncate(self.collision_mask));
        let p_rad = self.particle_radius.max(0.005);
        let pad = p_rad + 0.02;
        let ball_shape = r3d::Ball::new(p_rad);

        for _sub in 0..substeps {
            // 1. Sync rigid-body-attached vertices & predict free particle positions.
            for (i, p) in self.particles.iter_mut().enumerate() {
                p.prev_position = p.position;
                if let Some((bid, local_off)) = p.pinned_to_body {
                    if let (Some(bpos), Some(brot)) =
                        (space.get_body_position(bid), space.get_body_rotation(bid))
                    {
                        let world_pt = bpos + brot * local_off;
                        let (pt_vel, _) = space.get_body_point_velocity(bid, world_pt);
                        p.position = world_pt;
                        p.velocity = pt_vel;
                    }
                    continue;
                }
                if p.pinned || p.inv_mass <= 0.0 {
                    p.velocity = Vec3::ZERO;
                    continue;
                }
                let total_acc = if has_wind {
                    env.gravity + scratch.aero_acc[i]
                } else {
                    env.gravity
                };
                p.velocity = (p.velocity + total_acc * h) * damp;
                p.position += p.velocity * h;
            }

            // 2. Solve XPBD stretch/shear distance & bending constraints (resetting lambdas inline).
            for c in &mut self.distance_constraints {
                c.lambda = 0.0;
                solve_xpbd_distance_pair(
                    &mut self.particles,
                    c.a,
                    c.b,
                    c.rest_length,
                    c.compliance,
                    &mut c.lambda,
                    inv_h_sq,
                );
            }
            for c in &mut self.bending_constraints {
                c.lambda = 0.0;
                solve_xpbd_distance_pair(
                    &mut self.particles,
                    c.a,
                    c.b,
                    c.rest_distance,
                    c.compliance,
                    &mut c.lambda,
                    inv_h_sq,
                );
            }

            // 3. Solve XPBD tetrahedral volume preservation constraints.
            for tet in &mut self.tetra_constraints {
                tet.lambda = 0.0;
                let [i0, i1, i2, i3] = tet.indices;
                let (p0, p1, p2, p3) = (
                    self.particles[i0].position,
                    self.particles[i1].position,
                    self.particles[i2].position,
                    self.particles[i3].position,
                );
                let w0 = if self.particles[i0].pinned {
                    0.0
                } else {
                    self.particles[i0].inv_mass
                };
                let w1 = if self.particles[i1].pinned {
                    0.0
                } else {
                    self.particles[i1].inv_mass
                };
                let w2 = if self.particles[i2].pinned {
                    0.0
                } else {
                    self.particles[i2].inv_mass
                };
                let w3 = if self.particles[i3].pinned {
                    0.0
                } else {
                    self.particles[i3].inv_mass
                };

                let grad0 = (p3 - p1).cross(p2 - p1) * (1.0 / 6.0);
                let grad1 = (p2 - p0).cross(p3 - p0) * (1.0 / 6.0);
                let grad2 = (p3 - p0).cross(p1 - p0) * (1.0 / 6.0);
                let grad3 = (p1 - p0).cross(p2 - p0) * (1.0 / 6.0);

                let denom = w0 * grad0.length_squared()
                    + w1 * grad1.length_squared()
                    + w2 * grad2.length_squared()
                    + w3 * grad3.length_squared();
                let alpha_tilde = tet.compliance * inv_h_sq;
                if denom + alpha_tilde <= 1e-10 {
                    continue;
                }
                let err = signed_tet_volume(p0, p1, p2, p3) - tet.rest_volume;
                let d_lambda = (-err - alpha_tilde * tet.lambda) / (denom + alpha_tilde);
                tet.lambda += d_lambda;

                if w0 > 0.0 {
                    self.particles[i0].position += grad0 * (d_lambda * w0);
                }
                if w1 > 0.0 {
                    self.particles[i1].position += grad1 * (d_lambda * w1);
                }
                if w2 > 0.0 {
                    self.particles[i2].position += grad2 * (d_lambda * w2);
                }
                if w3 > 0.0 {
                    self.particles[i3].position += grad3 * (d_lambda * w3);
                }
            }

            // 4. Batched broad-phase AABB cull once per substep, then narrow-phase per free particle.
            let mut sb_min = Vec3::splat(f32::INFINITY);
            let mut sb_max = Vec3::splat(f32::NEG_INFINITY);
            let mut any_free = false;
            for p in &self.particles {
                if !p.pinned && p.inv_mass > 0.0 {
                    sb_min = sb_min.min(p.position);
                    sb_max = sb_max.max(p.position);
                    any_free = true;
                }
            }

            if any_free {
                let dispatcher = space.narrow_phase.query_dispatcher();
                let sb_aabb = r3d::Aabb::new(
                    r3d::Vector::new(sb_min.x - pad, sb_min.y - pad, sb_min.z - pad),
                    r3d::Vector::new(sb_max.x + pad, sb_max.y + pad, sb_max.z + pad),
                );
                let query = space.broad_phase.as_query_pipeline(
                    dispatcher,
                    &space.bodies,
                    &space.colliders,
                    r3d::QueryFilter::default().exclude_sensors().groups(groups),
                );

                scratch.broad_colliders.clear();
                for (ch, co) in query.intersect_aabb_conservative(sb_aabb) {
                    if let Some(&bid) = space.collider_to_node.get(&ch)
                        && (bid == self.id || self.exclude_bodies.contains(&bid))
                    {
                        continue;
                    }
                    scratch.broad_colliders.push((ch, co.compute_aabb()));
                }
                scratch
                    .broad_colliders
                    .sort_unstable_by_key(|(ch, _)| ch.into_raw_parts());
                scratch.broad_colliders.dedup_by_key(|(ch, _)| *ch);

                if !scratch.broad_colliders.is_empty() {
                    for p in &mut self.particles {
                        if p.pinned || p.inv_mass <= 0.0 {
                            continue;
                        }
                        let px = p.position.x;
                        let py = p.position.y;
                        let pz = p.position.z;

                        for &(ch, co_aabb) in &scratch.broad_colliders {
                            if px + pad < co_aabb.mins.x
                                || px - pad > co_aabb.maxs.x
                                || py + pad < co_aabb.mins.y
                                || py - pad > co_aabb.maxs.y
                                || pz + pad < co_aabb.mins.z
                                || pz - pad > co_aabb.maxs.z
                            {
                                continue;
                            }
                            let Some(co) = space.colliders.get(ch) else {
                                continue;
                            };
                            let p_pose = r3d::Pose::from_translation(r3d::Vector::new(
                                p.position.x,
                                p.position.y,
                                p.position.z,
                            ));
                            let pos21 = co.position().inv_mul(&p_pose);
                            let Ok(Some(contact)) =
                                dispatcher.contact(&pos21, co.shape(), &ball_shape, 0.0)
                            else {
                                continue;
                            };
                            if contact.dist >= 0.0 {
                                continue;
                            }
                            let pen = -contact.dist;
                            let wn = co.position().rotation * contact.normal1;
                            let push_n = Vec3::new(wn.x, wn.y, wn.z).normalize_or_zero();
                            if push_n.length_squared() < 0.5 {
                                continue;
                            }

                            let contact_pt = p.position - push_n * (p_rad - pen);
                            p.position += push_n * pen;

                            let (surf_vel, parent_dyn_handle) = if let Some(rb_h) = co.parent()
                                && let Some(rb) = space.bodies.get(rb_h)
                            {
                                let sv = rb.velocity_at_point(r3d::Vector::new(
                                    contact_pt.x,
                                    contact_pt.y,
                                    contact_pt.z,
                                ));
                                let dyn_h = rb.is_dynamic().then_some(rb_h);
                                (Vec3::new(sv.x, sv.y, sv.z), dyn_h)
                            } else {
                                (Vec3::ZERO, None)
                            };

                            let disp = (p.position - p.prev_position) - surf_vel * h;
                            let tang = disp - push_n * disp.dot(push_n);
                            p.position -= tang * friction_clamped;

                            if let Some(rb_h) = parent_dyn_handle
                                && self.two_way_coupling_strength > 0.0
                            {
                                let particle_mass = 1.0 / p.inv_mass;
                                let impulse_vec = -push_n
                                    * (pen * inv_h)
                                    * particle_mass
                                    * self.two_way_coupling_strength;
                                if impulse_vec.is_finite() {
                                    scratch.rigid_impulses.push((rb_h, impulse_vec, contact_pt));
                                }
                            }
                        }
                    }
                }
            }

            // 5. Derive post-constraint velocities.
            for p in &mut self.particles {
                if p.pinned || p.inv_mass <= 0.0 {
                    continue;
                }
                p.velocity = (p.position - p.prev_position) * inv_h;
            }
        }

        // Apply queued two-way impulses back onto dynamic Rapier bodies.
        for &(rb_h, imp, pt) in &scratch.rigid_impulses {
            if let Some(rb) = space.bodies.get_mut(rb_h) {
                rb.apply_impulse_at_point(
                    r3d::Vector::new(imp.x, imp.y, imp.z),
                    r3d::Vector::new(pt.x, pt.y, pt.z),
                    true,
                );
            }
        }
    }

    /// Compute smooth area-weighted vertex normals for rendering or aerodynamic queries.
    #[must_use]
    pub fn compute_normals(&self) -> Vec<Vec3> {
        let mut normals = vec![Vec3::ZERO; self.particles.len()];
        for &[i0, i1, i2] in &self.triangles {
            let e1 = self.particles[i1].position - self.particles[i0].position;
            let e2 = self.particles[i2].position - self.particles[i0].position;
            let n = e1.cross(e2);
            normals[i0] += n;
            normals[i1] += n;
            normals[i2] += n;
        }
        for n in &mut normals {
            let u = n.normalize_or_zero();
            *n = if u.length_squared() > 0.5 { u } else { Vec3::Y };
        }
        normals
    }

    /// Compute total signed tetrahedral volume (for volumetric soft bodies).
    #[must_use]
    pub fn total_volume(&self) -> f32 {
        self.tetra_constraints
            .iter()
            .map(|t| {
                signed_tet_volume(
                    self.particles[t.indices[0]].position,
                    self.particles[t.indices[1]].position,
                    self.particles[t.indices[2]].position,
                    self.particles[t.indices[3]].position,
                )
            })
            .sum()
    }

    /// Compute total kinetic energy (Joules) across all free particles.
    #[must_use]
    pub fn kinetic_energy(&self) -> f32 {
        self.particles
            .iter()
            .filter(|p| !p.pinned && p.inv_mass > 0.0)
            .map(|p| 0.5 * (1.0 / p.inv_mass) * p.velocity.length_squared())
            .sum()
    }

    /// Compute world-space AABB `(min, max)` of all particles.
    #[must_use]
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in &self.particles {
            lo = lo.min(p.position);
            hi = hi.max(p.position);
        }
        (lo, hi)
    }
}

#[inline]
fn solve_xpbd_distance_pair(
    particles: &mut [SoftBodyParticle3D],
    a: usize,
    b: usize,
    rest: f32,
    compliance: f32,
    lambda: &mut f32,
    inv_h_sq: f32,
) {
    let w1 = if particles[a].pinned {
        0.0
    } else {
        particles[a].inv_mass
    };
    let w2 = if particles[b].pinned {
        0.0
    } else {
        particles[b].inv_mass
    };
    let w_sum = w1 + w2;
    if w_sum <= 1e-10 {
        return;
    }
    let delta = particles[b].position - particles[a].position;
    let dist = delta.length();
    if dist <= 1e-6 {
        return;
    }
    let err = dist - rest;
    let alpha_tilde = compliance * inv_h_sq;
    let d_lambda = (-err - alpha_tilde * *lambda) / (w_sum + alpha_tilde);
    *lambda += d_lambda;
    let corr = (delta / dist) * d_lambda;
    if w1 > 0.0 {
        particles[a].position -= corr * w1;
    }
    if w2 > 0.0 {
        particles[b].position += corr * w2;
    }
}

#[inline]
fn signed_tet_volume(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> f32 {
    (p1 - p0).cross(p2 - p0).dot(p3 - p0) / 6.0
}

// ============================================================================
// 4. Live PhysicalBoneSimulator3D (Articulated Ragdoll + PD Motors over Rapier)
// ============================================================================

/// Selects whether articulated ragdoll constraints are inserted into Rapier's
/// maximal-coordinate `impulse_joints` or reduced-coordinate Featherstone `multibody_joints`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RagdollJointBackend {
    #[default]
    ImpulseJoints,
    MultibodyJoints,
}

/// Anatomical joint constraint type for a [`PhysicalBoneConfig3D`].
///
/// Mirrors `PhysicalBone3D::JointType` (`scene/3d/physics/physical_bone_3d.h`).
#[derive(Clone, Debug, PartialEq)]
pub enum PhysicalBoneJointKind {
    Fixed,
    Pin,
    Hinge {
        axis: Vec3,
        limits: Option<[f32; 2]>,
    },
    ConeTwist {
        swing_limit_y: f32,
        swing_limit_z: f32,
        twist_limit: f32,
    },
    Generic6Dof {
        linear_limits: [Option<[f32; 2]>; 3],
        angular_limits: [Option<[f32; 2]>; 3],
    },
}

/// Joint attachment & constraint specification linking a physical bone to its parent bone.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalBoneJointConfig3D {
    pub kind: PhysicalBoneJointKind,
    pub local_anchor_parent: Vec3,
    pub local_anchor_child: Vec3,
}

/// Active-ragdoll PD muscle motor targeting a desired bone orientation.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BonePdMotorConfig {
    pub enabled: bool,
    pub stiffness: f32,
    pub damping: f32,
    pub max_torque: f32,
    /// Target rotation relative to parent bone (or world space for the root bone).
    pub target_rotation: Quat,
}

impl Default for BonePdMotorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            stiffness: 120.0,
            damping: 12.0,
            max_torque: 80.0,
            target_rotation: Quat::IDENTITY,
        }
    }
}

/// Configuration of a single bone inside [`PhysicalBoneSimulator3D`].
///
/// Mirrors `PhysicalBone3D` (`scene/3d/physics/physical_bone_3d.h`).
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalBoneConfig3D {
    pub bone_id: NodeId,
    pub name: String,
    pub parent_bone_id: Option<NodeId>,
    pub shape: ShapeConfig3D,
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
    pub initial_position: Vec3,
    pub initial_rotation: Quat,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub joint: Option<PhysicalBoneJointConfig3D>,
    pub motor: BonePdMotorConfig,
}

/// Live bone pose read back from [`RapierSpace3D`] for skeleton / animation blending.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PhysicalBonePose3D {
    pub bone_id: NodeId,
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
}

/// Live joint telemetry verifying anchor tightness and relative angle inside [`RapierSpace3D`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct JointLimitTelemetry {
    pub parent_bone_id: NodeId,
    pub child_bone_id: NodeId,
    pub anchor_separation: f32,
    pub relative_angle_rad: f32,
}

/// Articulated ragdoll simulator wired live against [`RapierSpace3D`] colliders,
/// `impulse_joints`, and `multibody_joints`, with PD torque motors and adjacent-bone
/// self-collision filtering.
///
/// Mirrors Godot 4.3+ `PhysicalBoneSimulator3D` (`scene/3d/physics/physical_bone_simulator_3d.h`).
#[derive(Clone, Debug)]
pub struct PhysicalBoneSimulator3D {
    pub backend: RagdollJointBackend,
    pub bones: Vec<PhysicalBoneConfig3D>,
    pub active: bool,
    pub linear_damping: f32,
    pub angular_damping: f32,
    impulse_joint_handles: HashMap<NodeId, r3d::ImpulseJointHandle>,
    multibody_joint_handles: HashMap<NodeId, r3d::MultibodyJointHandle>,
}

impl PhysicalBoneSimulator3D {
    /// Construct an empty `PhysicalBoneSimulator3D` with the chosen Rapier joint solver backend.
    #[must_use]
    pub fn new(backend: RagdollJointBackend) -> Self {
        Self {
            backend,
            bones: Vec::new(),
            active: false,
            linear_damping: 0.1,
            angular_damping: 0.4,
            impulse_joint_handles: HashMap::new(),
            multibody_joint_handles: HashMap::new(),
        }
    }

    /// Add a bone definition (parents should be added before children for clean multibody ordering).
    pub fn add_bone(&mut self, config: PhysicalBoneConfig3D) {
        self.bones.retain(|b| b.bone_id != config.bone_id);
        self.bones.push(config);
    }

    /// Build a 7-bone articulated humanoid ragdoll preset (pelvis, torso, head, left/right upper & lower legs)
    /// with anatomically clamped cone-twist hips/spine/neck and revolute hinge knees.
    #[must_use]
    pub fn new_humanoid_preset(
        base_id: u32,
        pelvis_pos: Vec3,
        backend: RagdollJointBackend,
    ) -> Self {
        let mut sim = Self::new(backend);
        let pelvis_id = NodeId::new(base_id, 1).expect("non-zero base_id");
        let torso_id = NodeId::new(base_id + 1, 1).expect("non-zero id");
        let head_id = NodeId::new(base_id + 2, 1).expect("non-zero id");
        let thigh_l_id = NodeId::new(base_id + 3, 1).expect("non-zero id");
        let shin_l_id = NodeId::new(base_id + 4, 1).expect("non-zero id");
        let thigh_r_id = NodeId::new(base_id + 5, 1).expect("non-zero id");
        let shin_r_id = NodeId::new(base_id + 6, 1).expect("non-zero id");

        let mut add_part = |bone_id: NodeId,
                            name: &str,
                            parent_bone_id: Option<NodeId>,
                            shape: ShapeConfig3D,
                            mass: f32,
                            friction: f32,
                            offset: Vec3,
                            joint: Option<PhysicalBoneJointConfig3D>| {
            sim.add_bone(PhysicalBoneConfig3D {
                bone_id,
                name: name.into(),
                parent_bone_id,
                shape,
                mass,
                friction,
                restitution: 0.05,
                initial_position: pelvis_pos + offset,
                initial_rotation: Quat::IDENTITY,
                collision_layer: 1,
                collision_mask: 1,
                joint,
                motor: BonePdMotorConfig::default(),
            });
        };

        add_part(
            pelvis_id,
            "pelvis",
            None,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(0.16, 0.10, 0.11),
            },
            15.0,
            0.6,
            Vec3::ZERO,
            None,
        );
        add_part(
            torso_id,
            "torso",
            Some(pelvis_id),
            ShapeConfig3D::CapsuleY {
                half_height: 0.16,
                radius: 0.13,
            },
            22.0,
            0.6,
            Vec3::new(0.0, 0.36, 0.0),
            Some(PhysicalBoneJointConfig3D {
                kind: PhysicalBoneJointKind::ConeTwist {
                    swing_limit_y: 0.55,
                    swing_limit_z: 0.55,
                    twist_limit: 0.45,
                },
                local_anchor_parent: Vec3::new(0.0, 0.11, 0.0),
                local_anchor_child: Vec3::new(0.0, -0.25, 0.0),
            }),
        );
        add_part(
            head_id,
            "head",
            Some(torso_id),
            ShapeConfig3D::Ball { radius: 0.11 },
            5.0,
            0.5,
            Vec3::new(0.0, 0.76, 0.0),
            Some(PhysicalBoneJointConfig3D {
                kind: PhysicalBoneJointKind::ConeTwist {
                    swing_limit_y: 0.6,
                    swing_limit_z: 0.6,
                    twist_limit: 0.7,
                },
                local_anchor_parent: Vec3::new(0.0, 0.28, 0.0),
                local_anchor_child: Vec3::new(0.0, -0.12, 0.0),
            }),
        );

        for &(side, thigh_id, shin_id, name_t, name_s) in &[
            (-0.11_f32, thigh_l_id, shin_l_id, "thigh_l", "shin_l"),
            (0.11_f32, thigh_r_id, shin_r_id, "thigh_r", "shin_r"),
        ] {
            add_part(
                thigh_id,
                name_t,
                Some(pelvis_id),
                ShapeConfig3D::CapsuleY {
                    half_height: 0.14,
                    radius: 0.07,
                },
                9.0,
                0.6,
                Vec3::new(side, -0.32, 0.0),
                Some(PhysicalBoneJointConfig3D {
                    kind: PhysicalBoneJointKind::ConeTwist {
                        swing_limit_y: 1.0,
                        swing_limit_z: 0.7,
                        twist_limit: 0.4,
                    },
                    local_anchor_parent: Vec3::new(side, -0.10, 0.0),
                    local_anchor_child: Vec3::new(0.0, 0.22, 0.0),
                }),
            );
            add_part(
                shin_id,
                name_s,
                Some(thigh_id),
                ShapeConfig3D::CapsuleY {
                    half_height: 0.14,
                    radius: 0.06,
                },
                6.0,
                0.7,
                Vec3::new(side, -0.74, 0.0),
                Some(PhysicalBoneJointConfig3D {
                    kind: PhysicalBoneJointKind::Hinge {
                        axis: Vec3::X,
                        limits: Some([0.0, 2.2]),
                    },
                    local_anchor_parent: Vec3::new(0.0, -0.21, 0.0),
                    local_anchor_child: Vec3::new(0.0, 0.21, 0.0),
                }),
            );
        }

        sim
    }

    fn signed_axis_angle(rot: Quat, axis: Vec3) -> f32 {
        let mut q = rot.normalize();
        if q.w < 0.0 {
            q = -q;
        }
        let u = axis.normalize_or_zero();
        if u.length_squared() < 0.5 {
            return 0.0;
        }
        let (r_axis, angle) = q.to_axis_angle();
        if r_axis.is_finite() && angle.is_finite() {
            angle * r_axis.dot(u)
        } else {
            0.0
        }
    }

    fn set_axis_motor(
        data: &mut r3d::GenericJoint,
        axis: r3d::JointAxis,
        target: f32,
        motor: &BonePdMotorConfig,
    ) {
        data.set_motor_position(axis, target, motor.stiffness, motor.damping);
        data.set_motor_max_force(axis, motor.max_torque);
    }

    fn bone_joint_to_rapier_config(
        j: &PhysicalBoneJointConfig3D,
        motor: &BonePdMotorConfig,
    ) -> JointConfig3D {
        let mk_motor = |target_pos: f32| JointMotorConfig {
            target_vel: 0.0,
            target_pos,
            stiffness: motor.stiffness,
            damping: motor.damping,
            max_force: motor.max_torque,
        };
        match &j.kind {
            PhysicalBoneJointKind::Fixed => JointConfig3D::Fixed {
                local_anchor1: j.local_anchor_parent,
                local_anchor2: j.local_anchor_child,
            },
            PhysicalBoneJointKind::Pin => JointConfig3D::Spherical {
                local_anchor1: j.local_anchor_parent,
                local_anchor2: j.local_anchor_child,
            },
            PhysicalBoneJointKind::Hinge { axis, limits } => JointConfig3D::Revolute {
                axis: axis.normalize_or_zero(),
                local_anchor1: j.local_anchor_parent,
                local_anchor2: j.local_anchor_child,
                limits: *limits,
                motor: motor
                    .enabled
                    .then(|| mk_motor(Self::signed_axis_angle(motor.target_rotation, *axis))),
            },
            PhysicalBoneJointKind::ConeTwist {
                swing_limit_y,
                swing_limit_z,
                twist_limit,
            } => {
                let motors = if motor.enabled {
                    [
                        (r3d::JointAxis::AngX, Vec3::X),
                        (r3d::JointAxis::AngY, Vec3::Y),
                        (r3d::JointAxis::AngZ, Vec3::Z),
                    ]
                    .into_iter()
                    .map(|(ja, va)| {
                        (
                            ja,
                            mk_motor(Self::signed_axis_angle(motor.target_rotation, va)),
                        )
                    })
                    .collect()
                } else {
                    Vec::new()
                };
                JointConfig3D::Generic6Dof {
                    local_anchor1: j.local_anchor_parent,
                    local_anchor2: j.local_anchor_child,
                    locked_axes: vec![
                        r3d::JointAxis::LinX,
                        r3d::JointAxis::LinY,
                        r3d::JointAxis::LinZ,
                    ],
                    limits: vec![
                        (
                            r3d::JointAxis::AngX,
                            [-twist_limit.abs(), twist_limit.abs()],
                        ),
                        (
                            r3d::JointAxis::AngY,
                            [-swing_limit_y.abs(), swing_limit_y.abs()],
                        ),
                        (
                            r3d::JointAxis::AngZ,
                            [-swing_limit_z.abs(), swing_limit_z.abs()],
                        ),
                    ],
                    motors,
                }
            }
            PhysicalBoneJointKind::Generic6Dof {
                linear_limits,
                angular_limits,
            } => {
                let mut locked = Vec::new();
                let mut limits = Vec::new();
                for (ax, lim) in [
                    r3d::JointAxis::LinX,
                    r3d::JointAxis::LinY,
                    r3d::JointAxis::LinZ,
                ]
                .into_iter()
                .zip(linear_limits.iter())
                {
                    if let Some(l) = lim {
                        limits.push((ax, *l));
                    } else {
                        locked.push(ax);
                    }
                }
                for (ax, lim) in [
                    r3d::JointAxis::AngX,
                    r3d::JointAxis::AngY,
                    r3d::JointAxis::AngZ,
                ]
                .into_iter()
                .zip(angular_limits.iter())
                {
                    if let Some(l) = lim {
                        limits.push((ax, *l));
                    }
                }
                JointConfig3D::Generic6Dof {
                    local_anchor1: j.local_anchor_parent,
                    local_anchor2: j.local_anchor_child,
                    locked_axes: locked,
                    limits,
                    motors: Vec::new(),
                }
            }
        }
    }

    /// Spawn all physical bone rigid bodies, colliders, collision exceptions, and articulated
    /// joints into [`RapierSpace3D`].
    ///
    /// Mirrors `PhysicalBoneSimulator3D::physical_bones_start_simulation`
    /// (`scene/3d/physics/physical_bone_simulator_3d.cpp`).
    pub fn start_simulation(&mut self, space: &mut RapierSpace3D) {
        if self.active {
            self.stop_simulation(space);
        }

        // 1. Insert bone rigid bodies and colliders.
        for bone in &self.bones {
            space.add_rigid_body(
                bone.bone_id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Dynamic,
                    position: bone.initial_position,
                    rotation: bone.initial_rotation,
                    linear_damping: self.linear_damping,
                    angular_damping: self.angular_damping,
                    mass: bone.mass,
                    can_sleep: false,
                    ..Default::default()
                },
            );
            space.add_collider(
                bone.bone_id,
                bone.shape.clone(),
                bone.restitution,
                bone.friction,
                bone.collision_layer,
                bone.collision_mask,
            );
        }

        // 2. Insert parent-child collision exceptions and articulated joints.
        for bone in &self.bones {
            let Some(parent_id) = bone.parent_bone_id else {
                continue;
            };
            space.add_collision_exception(parent_id, bone.bone_id);

            let Some(ref joint_cfg) = bone.joint else {
                continue;
            };
            let rapier_joint = Self::bone_joint_to_rapier_config(joint_cfg, &bone.motor);
            match self.backend {
                RagdollJointBackend::ImpulseJoints => {
                    if let Some(h) = space.add_impulse_joint(parent_id, bone.bone_id, rapier_joint)
                    {
                        self.impulse_joint_handles.insert(bone.bone_id, h);
                    }
                }
                RagdollJointBackend::MultibodyJoints => {
                    if let Some(h) =
                        space.add_multibody_joint(parent_id, bone.bone_id, rapier_joint)
                    {
                        self.multibody_joint_handles.insert(bone.bone_id, h);
                    }
                }
            }
        }

        self.active = true;
    }

    /// Tear down all physical bone joints, exceptions, and rigid bodies from [`RapierSpace3D`].
    ///
    /// Mirrors `PhysicalBoneSimulator3D::physical_bones_stop_simulation`.
    pub fn stop_simulation(&mut self, space: &mut RapierSpace3D) {
        for (_, h) in self.impulse_joint_handles.drain() {
            space.impulse_joints.remove(h, true);
        }
        for (_, h) in self.multibody_joint_handles.drain() {
            space.remove_multibody_joint(h);
        }
        for bone in &self.bones {
            if let Some(pid) = bone.parent_bone_id {
                space.remove_collision_exception(pid, bone.bone_id);
            }
            space.remove_rigid_body(bone.bone_id);
        }
        self.active = false;
    }

    /// Set a bone's active-ragdoll target rotation (relative to parent, or world for root).
    pub fn set_bone_target_pose(&mut self, bone_id: NodeId, target_rotation: Quat) {
        if let Some(bone) = self.bones.iter_mut().find(|b| b.bone_id == bone_id) {
            bone.motor.enabled = true;
            bone.motor.target_rotation = target_rotation.normalize();
        }
    }

    /// Enable and tune PD motor gains across all bones.
    pub fn set_all_motor_strength(&mut self, stiffness: f32, damping: f32, max_torque: f32) {
        for bone in &mut self.bones {
            bone.motor.enabled = true;
            bone.motor.stiffness = stiffness.max(0.0);
            bone.motor.damping = damping.max(0.0);
            bone.motor.max_torque = max_torque.max(0.0);
        }
    }

    /// Apply quaternion-error PD active-ragdoll torques and live joint motor targets
    /// to all motorized bones in [`RapierSpace3D`] (supporting both `ImpulseJoints` and `MultibodyJoints`).
    pub fn apply_pd_motors(&self, dt_seconds: f32, space: &mut RapierSpace3D) {
        if !self.active || dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return;
        }

        // 1. Update live Rapier joint motors for reduced-coordinate MultibodyJoints and ImpulseJoint hinges.
        for bone in &self.bones {
            if !bone.motor.enabled || bone.motor.max_torque <= 0.0 {
                continue;
            }
            let Some(ref jcfg) = bone.joint else { continue };
            match self.backend {
                RagdollJointBackend::MultibodyJoints => {
                    if let Some(&mb_h) = self.multibody_joint_handles.get(&bone.bone_id)
                        && let Some((mb, link_id)) = space.multibody_joints.get_mut(mb_h)
                        && let Some(link) = mb.link_mut(link_id)
                    {
                        match &jcfg.kind {
                            PhysicalBoneJointKind::Hinge { axis, .. } => {
                                let t = Self::signed_axis_angle(bone.motor.target_rotation, *axis);
                                Self::set_axis_motor(
                                    &mut link.joint.data,
                                    r3d::JointAxis::AngX,
                                    t,
                                    &bone.motor,
                                );
                            }
                            PhysicalBoneJointKind::ConeTwist { .. }
                            | PhysicalBoneJointKind::Generic6Dof { .. } => {
                                for (ja, va) in [
                                    (r3d::JointAxis::AngX, Vec3::X),
                                    (r3d::JointAxis::AngY, Vec3::Y),
                                    (r3d::JointAxis::AngZ, Vec3::Z),
                                ] {
                                    let t = Self::signed_axis_angle(bone.motor.target_rotation, va);
                                    Self::set_axis_motor(&mut link.joint.data, ja, t, &bone.motor);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                RagdollJointBackend::ImpulseJoints => {
                    if let PhysicalBoneJointKind::Hinge { axis, .. } = &jcfg.kind
                        && let Some(&ij_h) = self.impulse_joint_handles.get(&bone.bone_id)
                        && let Some(ij) = space.impulse_joints.get_mut(ij_h, true)
                    {
                        let t = Self::signed_axis_angle(bone.motor.target_rotation, *axis);
                        Self::set_axis_motor(&mut ij.data, r3d::JointAxis::AngX, t, &bone.motor);
                    }
                }
            }
        }

        if self.backend == RagdollJointBackend::MultibodyJoints {
            return;
        }

        // 2. For maximal-coordinate ImpulseJoints, apply exact quaternion shortest-arc PD torque impulses
        // using a zero-alloc inline stack buffer (overflowing to heap only for > 32 motorized bone pairs).
        let read_rot_ang = |id: NodeId| -> Option<(Quat, Vec3)> {
            let h = *space.node_to_body.get(&id)?;
            let rb = space.bodies.get(h)?;
            let r = rb.rotation();
            let av = rb.angvel();
            Some((
                Quat::from_xyzw(r.x, r.y, r.z, r.w),
                Vec3::new(av.x, av.y, av.z),
            ))
        };

        let sentinel = NodeId::new(1, 1).expect("non-zero sentinel");
        let mut inline_impulses = [(sentinel, Vec3::ZERO); 64];
        let mut inline_len = 0usize;
        let mut overflow_impulses: Vec<(NodeId, Vec3)> = Vec::new();
        let mut push_imp = |id: NodeId, imp: Vec3| {
            if overflow_impulses.is_empty() && inline_len < inline_impulses.len() {
                inline_impulses[inline_len] = (id, imp);
                inline_len += 1;
            } else {
                if overflow_impulses.is_empty() {
                    overflow_impulses.extend_from_slice(&inline_impulses[..inline_len]);
                }
                overflow_impulses.push((id, imp));
            }
        };

        for bone in &self.bones {
            if !bone.motor.enabled || bone.motor.max_torque <= 0.0 {
                continue;
            }
            let Some((curr_rot, curr_angvel)) = read_rot_ang(bone.bone_id) else {
                continue;
            };

            let (target_world_rot, parent_angvel) = if let Some(pid) = bone.parent_bone_id {
                let (p_rot, p_av) = read_rot_ang(pid).unwrap_or((Quat::IDENTITY, Vec3::ZERO));
                ((p_rot * bone.motor.target_rotation).normalize(), p_av)
            } else {
                (bone.motor.target_rotation.normalize(), Vec3::ZERO)
            };

            let mut q_err = (target_world_rot * curr_rot.conjugate()).normalize();
            if q_err.w < 0.0 {
                q_err = -q_err;
            }
            let (axis, angle) = q_err.to_axis_angle();
            let rot_error = if axis.is_finite() && angle.is_finite() && angle.abs() > 1e-6 {
                axis * angle
            } else {
                Vec3::ZERO
            };

            let rel_angvel = curr_angvel - parent_angvel;
            let raw_torque = rot_error * bone.motor.stiffness - rel_angvel * bone.motor.damping;
            let torque = if raw_torque.length() > bone.motor.max_torque {
                raw_torque.normalize() * bone.motor.max_torque
            } else {
                raw_torque
            };

            if torque.is_finite() && torque.length_squared() > 1e-10 {
                let impulse = torque * dt_seconds;
                push_imp(bone.bone_id, impulse);
                if let Some(pid) = bone.parent_bone_id {
                    push_imp(pid, -impulse);
                }
            }
        }

        let impulses_slice: &[(NodeId, Vec3)] = if overflow_impulses.is_empty() {
            &inline_impulses[..inline_len]
        } else {
            &overflow_impulses
        };
        for &(bid, torque_imp) in impulses_slice {
            space.apply_torque_impulse(bid, torque_imp);
        }
    }

    /// Apply PD motors and advance `RapierSpace3D` by `dt_seconds`.
    pub fn step(&self, dt_seconds: f32, space: &mut RapierSpace3D) {
        self.apply_pd_motors(dt_seconds, space);
        space.step(dt_seconds);
    }

    /// Read live world-space bone poses & velocities back from [`RapierSpace3D`] (single body lookup per bone).
    #[must_use]
    pub fn read_bone_poses(&self, space: &RapierSpace3D) -> Vec<PhysicalBonePose3D> {
        self.bones
            .iter()
            .filter_map(|bone| {
                let rb = space.bodies.get(*space.node_to_body.get(&bone.bone_id)?)?;
                let (t, r, lv, av) = (rb.translation(), rb.rotation(), rb.linvel(), rb.angvel());
                Some(PhysicalBonePose3D {
                    bone_id: bone.bone_id,
                    position: Vec3::new(t.x, t.y, t.z),
                    rotation: Quat::from_xyzw(r.x, r.y, r.z, r.w),
                    linear_velocity: Vec3::new(lv.x, lv.y, lv.z),
                    angular_velocity: Vec3::new(av.x, av.y, av.z),
                })
            })
            .collect()
    }

    /// Measure live world-space anchor separation and relative angles for every joint.
    #[must_use]
    pub fn verify_joint_limits(&self, space: &RapierSpace3D) -> Vec<JointLimitTelemetry> {
        let mut out = Vec::new();
        for bone in &self.bones {
            let (Some(pid), Some(jcfg)) = (bone.parent_bone_id, &bone.joint) else {
                continue;
            };
            let (Some(p_pos), Some(p_rot), Some(c_pos), Some(c_rot)) = (
                space.get_body_position(pid),
                space.get_body_rotation(pid),
                space.get_body_position(bone.bone_id),
                space.get_body_rotation(bone.bone_id),
            ) else {
                continue;
            };
            let world_anchor_p = p_pos + p_rot * jcfg.local_anchor_parent;
            let world_anchor_c = c_pos + c_rot * jcfg.local_anchor_child;
            let sep = world_anchor_p.distance(world_anchor_c);
            let mut rel = (p_rot.conjugate() * c_rot).normalize();
            if rel.w < 0.0 {
                rel = -rel;
            }
            let (_, angle) = rel.to_axis_angle();
            out.push(JointLimitTelemetry {
                parent_bone_id: pid,
                child_bone_id: bone.bone_id,
                anchor_separation: sep,
                relative_angle_rad: angle.abs(),
            });
        }
        out
    }

    /// Number of active impulse joints registered in `RapierSpace3D`.
    #[must_use]
    pub fn active_impulse_joint_count(&self) -> usize {
        self.impulse_joint_handles.len()
    }

    /// Number of active multibody joints registered in `RapierSpace3D`.
    #[must_use]
    pub fn active_multibody_joint_count(&self) -> usize {
        self.multibody_joint_handles.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rapier_backend::{
        OneWayCollisionConfig2D, OneWayCollisionConfig3D, RigidBodyConfig2D,
    };

    #[test]
    fn character_body_3d_recover_from_penetration_single_and_corner() {
        let mut space = RapierSpace3D::new();
        let wall_x = NodeId::new(3001, 1).unwrap();
        let wall_z = NodeId::new(3002, 1).unwrap();

        // Wall X at x = 2.0 (thickness 0.5 -> face at x = 1.75)
        space.add_rigid_body(
            wall_x,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(2.0, 1.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            wall_x,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(0.25, 2.0, 5.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // Wall Z at z = 2.0 (thickness 0.5 -> face at z = 1.75)
        space.add_rigid_body(
            wall_z,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, 1.0, 2.0),
                ..Default::default()
            },
        );
        space.add_collider(
            wall_z,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(5.0, 2.0, 0.25),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // 1. Single wall overlap: sphere radius 0.5 placed at x = 1.5 (0.25m embedded into x=1.75)
        let char_id = NodeId::new(3003, 1).unwrap();
        let mut body = CharacterBody3D::new(
            char_id,
            Vec3::new(1.5, 1.0, 0.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        let rec = body.recover_from_penetration_rapier(&space);
        assert!(rec.collided, "expected single-wall penetration recovery");
        assert!(
            body.position.x <= 1.251,
            "expected x <= 1.25, got {}",
            body.position.x
        );
        assert!(rec.total_recovery.x < -0.2);

        // 2. 90-degree corner wedge overlap: sphere embedded into BOTH wall_x and wall_z
        let mut corner_body = CharacterBody3D::new(
            char_id,
            Vec3::new(1.5, 1.0, 1.5),
            Collider3D::Sphere { radius: 0.5 },
        );
        let rec_corner = corner_body.recover_from_penetration_rapier(&space);
        assert!(rec_corner.collided);
        assert!(
            corner_body.position.x <= 1.26 && corner_body.position.z <= 1.26,
            "corner depenetration should clear both walls cleanly, got {:?}",
            corner_body.position
        );
        // Verify second recovery pass finds essentially zero remaining overlap
        let rec_verify = corner_body.recover_from_penetration_rapier(&space);
        assert!(rec_verify.total_recovery.length() < 0.01);
    }

    #[test]
    fn character_body_3d_slope_floor_stop_and_constant_speed() {
        let mut space = RapierSpace3D::new();
        let angle = 30.0_f32.to_radians();
        let slope_id = NodeId::new(3010, 1).unwrap();
        space.add_rigid_body(
            slope_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, 0.0, 0.0),
                rotation: Quat::from_rotation_z(angle),
                ..Default::default()
            },
        );
        space.add_collider(
            slope_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(10.0, 0.2, 5.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // 1. floor_stop_on_slope: standing with only downward gravity does NOT slide downhill
        let id_stop = NodeId::new(3011, 1).unwrap();
        let mut stopper = CharacterBody3D::new(
            id_stop,
            Vec3::new(0.0, 1.0, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        stopper.floor_stop_on_slope = true;
        for _ in 0..30 {
            stopper.velocity = Vec3::new(0.0, -5.0, 0.0);
            stopper.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        assert!(stopper.is_on_floor());
        let x_settled = stopper.position.x;
        for _ in 0..30 {
            stopper.velocity = Vec3::new(0.0, -9.81, 0.0);
            stopper.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        assert!(
            (stopper.position.x - x_settled).abs() < 0.02,
            "floor_stop_on_slope should prevent downhill drift: delta_x = {}",
            stopper.position.x - x_settled
        );

        // 2. floor_constant_speed = true vs false climbing 30 deg slope
        let mut const_walker = CharacterBody3D::new(
            NodeId::new(3012, 1).unwrap(),
            Vec3::new(-2.0, 0.2, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        const_walker.floor_constant_speed = true;
        // Drop onto slope first
        for _ in 0..20 {
            const_walker.velocity = Vec3::new(0.0, -6.0, 0.0);
            const_walker.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        let start_const = const_walker.position;
        for _ in 0..30 {
            const_walker.velocity = Vec3::new(6.0, -0.5, 0.0);
            const_walker.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        let dist_const = const_walker.position.distance(start_const);

        let mut normal_walker = CharacterBody3D::new(
            NodeId::new(3013, 1).unwrap(),
            Vec3::new(-2.0, 0.2, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        normal_walker.floor_constant_speed = false;
        for _ in 0..20 {
            normal_walker.velocity = Vec3::new(0.0, -6.0, 0.0);
            normal_walker.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        let start_norm = normal_walker.position;
        for _ in 0..30 {
            normal_walker.velocity = Vec3::new(6.0, -0.5, 0.0);
            normal_walker.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        let dist_norm = normal_walker.position.distance(start_norm);

        assert!(const_walker.is_on_floor());
        assert!(
            const_walker.position.y > start_const.y + 0.5,
            "should climb slope"
        );
        assert!(
            dist_const > dist_norm + 0.2,
            "floor_constant_speed=true ({dist_const:.3}) should climb faster along slope than false ({dist_norm:.3})"
        );
    }

    #[test]
    fn character_body_3d_floor_snap_and_wall_min_slide_angle() {
        let mut space = RapierSpace3D::new();
        let floor_a = NodeId::new(3020, 1).unwrap();
        let floor_b = NodeId::new(3021, 1).unwrap();
        let wall_id = NodeId::new(3022, 1).unwrap();

        // Floor A at Y = 0.0 for X in [-5, 1]
        space.add_rigid_body(
            floor_a,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(-2.0, -0.1, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            floor_a,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(3.0, 0.1, 5.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // Slightly lower Floor B at Y = -0.12 for X in [1, 7] (within floor_snap_length = 0.25)
        space.add_rigid_body(
            floor_b,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(4.0, -0.22, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            floor_b,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(3.0, 0.1, 5.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // Vertical wall at X = 5.0 (face at X = 4.75)
        space.add_rigid_body(
            wall_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(5.0, 2.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            wall_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(0.25, 3.0, 6.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // 1. Floor snap test across 0.12m step-down
        let mut body = CharacterBody3D::new(
            NodeId::new(3023, 1).unwrap(),
            Vec3::new(0.5, 0.5, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        body.floor_snap_length = 0.25;
        // Land on floor A
        for _ in 0..10 {
            body.velocity = Vec3::new(0.0, -4.0, 0.0);
            body.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        assert!(body.is_on_floor());
        // Walk horizontally off edge onto floor B with zero vertical velocity
        for _ in 0..25 {
            body.velocity = Vec3::new(4.0, 0.0, 0.0);
            body.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        assert!(
            body.is_on_floor(),
            "character should stay snapped to floor B across 0.12m drop"
        );
        assert!(
            body.position.y < 0.35,
            "character should have snapped down to floor B, y={}",
            body.position.y
        );

        // 2. wall_min_slide_angle test: 5 deg (< 15 deg) stops Z creep; 45 deg (> 15 deg) slides along Z
        let mut steep_hit = CharacterBody3D::new(
            NodeId::new(3024, 1).unwrap(),
            Vec3::new(4.2, 1.0, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        steep_hit.wall_min_slide_angle = 15.0_f32.to_radians();
        let angle_5 = 5.0_f32.to_radians();
        for _ in 0..15 {
            steep_hit.velocity = Vec3::new(6.0 * angle_5.cos(), 0.0, 6.0 * angle_5.sin());
            steep_hit.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        assert!(steep_hit.is_on_wall());
        assert!(
            steep_hit.position.z.abs() < 0.08,
            "5-deg incidence (< 15-deg wall_min_slide_angle) should block wall slide, z={}",
            steep_hit.position.z
        );

        let mut glance_hit = CharacterBody3D::new(
            NodeId::new(3025, 1).unwrap(),
            Vec3::new(4.2, 1.0, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        glance_hit.wall_min_slide_angle = 15.0_f32.to_radians();
        let angle_45 = 45.0_f32.to_radians();
        for _ in 0..15 {
            glance_hit.velocity = Vec3::new(6.0 * angle_45.cos(), 0.0, 6.0 * angle_45.sin());
            glance_hit.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }
        assert!(glance_hit.is_on_wall());
        assert!(
            glance_hit.position.z > 0.6,
            "45-deg incidence (> 15-deg wall_min_slide_angle) should slide cleanly along wall, z={}",
            glance_hit.position.z
        );
    }

    #[test]
    fn character_body_3d_dynamic_rigid_body_push_impulse() {
        let mut space = RapierSpace3D::new();
        let floor_id = NodeId::new(3030, 1).unwrap();
        let crate_id = NodeId::new(3031, 1).unwrap();
        let char_id = NodeId::new(3032, 1).unwrap();

        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::WorldBoundaryPlane {
                normal: Vec3::Y,
                d: 0.0,
            },
            0.0,
            0.2,
            1,
            1,
        );

        space.add_rigid_body(
            crate_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(2.0, 0.5, 0.0),
                mass: 20.0,
                ..Default::default()
            },
        );
        space.add_collider(
            crate_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            0.0,
            0.2,
            1,
            1,
        );

        let mut hero = CharacterBody3D::new(
            char_id,
            Vec3::new(0.5, 0.5, 0.0),
            Collider3D::Sphere { radius: 0.45 },
        );
        hero.mass = 80.0;
        hero.push_force_factor = 1.2;

        for _ in 0..45 {
            hero.velocity = Vec3::new(6.0, -2.0, 0.0);
            hero.move_and_slide_rapier(1.0 / 60.0, &mut space);
            space.step(1.0 / 60.0);
        }

        let crate_pos = space.get_body_position(crate_id).unwrap();
        let crate_vel = space.get_body_velocity(crate_id).unwrap();
        assert!(
            crate_pos.x > 2.8,
            "character push impulse should shove dynamic crate forward: x={}",
            crate_pos.x
        );
        assert!(
            crate_vel.x > 0.5,
            "dynamic crate should gain forward velocity: vx={}",
            crate_vel.x
        );
    }

    #[test]
    fn character_body_3d_moving_and_rotating_platform_carry_and_jump_leave() {
        let mut space = RapierSpace3D::new();
        let plat_id = NodeId::new(3040, 1).unwrap();
        let char_id = NodeId::new(3041, 1).unwrap();

        // 1. Translating kinematic platform moving +X at 6.0 m/s
        space.add_rigid_body(
            plat_id,
            &RigidBodyConfig3D {
                body_type: BodyType::KinematicVelocityBased,
                position: Vec3::new(0.0, 0.0, 0.0),
                linear_velocity: Vec3::new(6.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            plat_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(2.0, 0.2, 2.0),
            },
            0.0,
            0.5,
            1,
            1,
        );

        let mut hero = CharacterBody3D::new(
            char_id,
            Vec3::new(0.0, 0.75, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        hero.platform_on_leave = PlatformOnLeave::AddVelocity;

        let dt = 1.0 / 60.0;
        // Let hero land first, then verify zero-slip riding over 25 subsequent ticks
        for _ in 0..5 {
            hero.velocity = Vec3::new(0.0, -4.0, 0.0);
            hero.move_and_slide_rapier(dt, &mut space);
            space.step(dt);
        }
        assert!(hero.is_on_floor(), "hero should land on moving platform");
        let offset_on_landing = hero.position.x - space.get_body_position(plat_id).unwrap().x;

        for _ in 0..25 {
            hero.velocity = Vec3::new(0.0, -4.0, 0.0);
            hero.move_and_slide_rapier(dt, &mut space);
            space.step(dt);
        }

        assert!(
            hero.is_on_floor(),
            "hero should stay grounded on moving platform"
        );
        assert!(
            (hero.get_platform_velocity().x - 6.0).abs() < 0.05,
            "get_platform_velocity should report 6.0 m/s, got {:?}",
            hero.get_platform_velocity()
        );
        let plat_x = space.get_body_position(plat_id).unwrap().x;
        assert!(
            ((hero.position.x - plat_x) - offset_on_landing).abs() < 0.02,
            "hero should ride moving platform with zero slip: hero_x={}, plat_x={}, initial_offset={}",
            hero.position.x,
            plat_x,
            offset_on_landing
        );

        // Jump straight up off the moving platform -> inherits +6.0 m/s horizontal velocity!
        hero.velocity = Vec3::new(0.0, 8.0, 0.0);
        hero.move_and_slide_rapier(dt, &mut space);
        assert!(!hero.is_on_floor());
        assert!(
            (hero.velocity.x - 6.0).abs() < 0.1,
            "PlatformOnLeave::AddVelocity should add platform velocity on jump, got {:?}",
            hero.velocity
        );

        // 2. Rotating turntable platform carrying character tangentially
        let turn_id = NodeId::new(3042, 1).unwrap();
        space.add_rigid_body(
            turn_id,
            &RigidBodyConfig3D {
                body_type: BodyType::KinematicVelocityBased,
                position: Vec3::new(30.0, 0.0, 0.0),
                angular_velocity: Vec3::new(0.0, 2.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            turn_id,
            ShapeConfig3D::Cylinder {
                half_height: 0.2,
                radius: 5.0,
            },
            0.0,
            0.5,
            1,
            1,
        );

        let mut rider = CharacterBody3D::new(
            NodeId::new(3043, 1).unwrap(),
            Vec3::new(33.0, 0.7, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        for _ in 0..20 {
            rider.velocity = Vec3::new(0.0, -4.0, 0.0);
            rider.move_and_slide_rapier(dt, &mut space);
            space.step(dt);
        }
        assert!(rider.is_on_floor());
        assert!(
            (rider.get_platform_angular_velocity().y - 2.0).abs() < 0.05,
            "get_platform_angular_velocity should report 2.0 rad/s, got {:?}",
            rider.get_platform_angular_velocity()
        );
        // Cross product (0,2,0) x (3,0,0) = (0,0,-6), so rider should move in -Z
        assert!(
            rider.position.z < -0.5,
            "rotating turntable should carry rider tangentially, z={}",
            rider.position.z
        );
    }

    #[test]
    fn character_body_3d_separation_ray_stair_climbing_and_slope_slide() {
        let mut space = RapierSpace3D::new();
        // Ground at Y = 0 and 3 stair treads of height 0.22m each
        let floor_id = NodeId::new(3050, 1).unwrap();
        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::WorldBoundaryPlane {
                normal: Vec3::Y,
                d: 0.0,
            },
            0.0,
            0.0,
            1,
            1,
        );

        for i in 0..3 {
            let sid = NodeId::new(3051 + i, 1).unwrap();
            let h = 0.22 * (i + 1) as f32;
            space.add_rigid_body(
                sid,
                &RigidBodyConfig3D {
                    body_type: BodyType::Fixed,
                    position: Vec3::new(1.5 + i as f32 * 0.8 + 1.0, h * 0.5, 0.0),
                    ..Default::default()
                },
            );
            space.add_collider(
                sid,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::new(1.0, h * 0.5, 2.0),
                },
                0.0,
                0.0,
                1,
                1,
            );
        }

        // Godot stair-climber rig: CapsuleY raised 0.28m above feet + downward SeparationRay length 0.6m
        let stair_shape = ShapeConfig3D::Compound(vec![
            (
                Vec3::new(0.0, 0.98, 0.0),
                Quat::IDENTITY,
                ShapeConfig3D::CapsuleY {
                    half_height: 0.4,
                    radius: 0.3,
                },
            ),
            (
                Vec3::new(0.0, 0.6, 0.0),
                Quat::IDENTITY,
                ShapeConfig3D::SeparationRay {
                    length: 0.6,
                    slide_on_slope: false,
                },
            ),
        ]);

        let mut climber = CharacterBody3D::new(
            NodeId::new(3055, 1).unwrap(),
            Vec3::new(0.0, 0.0, 0.0),
            Collider3D::Sphere { radius: 0.3 },
        )
        .with_shape(stair_shape);

        for _ in 0..80 {
            climber.velocity = Vec3::new(3.5, -2.0, 0.0);
            climber.move_and_slide_rapier(1.0 / 60.0, &mut space);
        }

        assert!(
            climber.is_on_floor(),
            "separation ray climber should stay grounded on top stair: pos={:?}, vel={:?}, wall={}",
            climber.position,
            climber.velocity,
            climber.is_on_wall()
        );
        assert!(
            climber.position.x > 3.5 && climber.position.y >= 0.60,
            "separation ray should climb all 3 stairs smoothly (y>=0.66), got {:?}",
            climber.position
        );

        // Verify slide_on_slope=false vs slide_on_slope=true on a 55-deg ramp
        let mut ramp_space = RapierSpace3D::new();
        let ramp_id = NodeId::new(3056, 1).unwrap();
        ramp_space.add_rigid_body(
            ramp_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                rotation: Quat::from_rotation_z(55.0_f32.to_radians()),
                ..Default::default()
            },
        );
        ramp_space.add_collider(
            ramp_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(5.0, 0.2, 5.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        let mut no_slide = CharacterBody3D::new(
            NodeId::new(3057, 1).unwrap(),
            Vec3::new(0.0, 0.8, 0.0),
            Collider3D::Sphere { radius: 0.2 },
        )
        .with_shape(ShapeConfig3D::SeparationRay {
            length: 1.0,
            slide_on_slope: false,
        });
        no_slide.velocity = Vec3::new(0.0, -2.0, 0.0);
        no_slide.move_and_slide_rapier(1.0 / 60.0, &mut ramp_space);
        assert!(
            no_slide.is_on_floor(),
            "slide_on_slope=false should report vertical normal"
        );
        assert!((no_slide.get_floor_normal().y - 1.0).abs() < 1e-3);

        let mut with_slide = CharacterBody3D::new(
            NodeId::new(3058, 1).unwrap(),
            Vec3::new(0.0, 0.8, 0.0),
            Collider3D::Sphere { radius: 0.2 },
        )
        .with_shape(ShapeConfig3D::SeparationRay {
            length: 1.0,
            slide_on_slope: true,
        });
        with_slide.velocity = Vec3::new(0.0, -2.0, 0.0);
        with_slide.move_and_slide_rapier(1.0 / 60.0, &mut ramp_space);
        assert!(
            with_slide.is_on_wall(),
            "slide_on_slope=true on 55-deg ramp reports true ramp normal (wall)"
        );
    }

    #[test]
    fn character_body_3d_one_way_platform_jump_through_and_land() {
        let mut space = RapierSpace3D::new();
        let plat_id = NodeId::new(3060, 1).unwrap();
        space.add_rigid_body(
            plat_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, 2.0, 0.0),
                ..Default::default()
            },
        );
        space.add_one_way_collider(
            plat_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(4.0, 0.1, 4.0),
            },
            0.0,
            0.5,
            1,
            1,
            OneWayCollisionConfig3D::default(),
        );

        let mut hero = CharacterBody3D::new(
            NodeId::new(3061, 1).unwrap(),
            Vec3::new(0.0, 0.5, 0.0),
            Collider3D::Sphere { radius: 0.4 },
        );
        hero.velocity = Vec3::new(0.0, 10.0, 0.0);

        let dt = 1.0 / 60.0;
        let mut peak_y = 0.0_f32;
        for _ in 0..140 {
            hero.velocity.y -= 9.81 * dt;
            hero.move_and_slide_rapier(dt, &mut space);
            peak_y = peak_y.max(hero.position.y);
        }

        assert!(
            peak_y > 3.5,
            "character should jump cleanly upward through one-way platform: peak_y={peak_y}"
        );
        assert!(
            hero.is_on_floor(),
            "character should land on top of one-way platform"
        );
        assert!(
            hero.position.y >= 2.45 && hero.position.y <= 2.60,
            "character should rest on top surface y=2.1 + r=0.4 = 2.5, got {}",
            hero.position.y
        );
    }

    #[test]
    fn character_body_2d_rapier_depenetration_platform_one_way_and_push() {
        let mut space = RapierSpace2D::new();
        let plat_id = NodeId::new(3070, 1).unwrap();
        let oneway_id = NodeId::new(3071, 1).unwrap();
        let crate_id = NodeId::new(3072, 1).unwrap();

        // Moving 2D platform at Y = 0 moving +X at 4.0 m/s
        space.add_rigid_body(
            plat_id,
            &RigidBodyConfig2D {
                body_type: BodyType::KinematicVelocityBased,
                position: [0.0, 0.0],
                linear_velocity: [4.0, 0.0],
                ..Default::default()
            },
        );
        space.add_collider(
            plat_id,
            ShapeConfig2D::Cuboid {
                half_extents: [3.0, 0.2],
            },
            0.0,
            0.5,
            1,
            1,
        );

        // One-way 2D platform above at Y = 2.0
        space.add_rigid_body(
            oneway_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Fixed,
                position: [15.0, 2.0],
                ..Default::default()
            },
        );
        space.add_one_way_collider(
            oneway_id,
            ShapeConfig2D::Cuboid {
                half_extents: [4.0, 0.1],
            },
            0.0,
            0.5,
            1,
            1,
            OneWayCollisionConfig2D::default(),
        );

        // Dynamic 2D crate to push
        space.add_rigid_body(
            crate_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Dynamic,
                position: [-8.0, 0.5],
                gravity_scale: 0.0,
                mass: 10.0,
                ..Default::default()
            },
        );
        space.add_collider(
            crate_id,
            ShapeConfig2D::Cuboid {
                half_extents: [0.4, 0.4],
            },
            0.0,
            0.0,
            1,
            1,
        );

        // Test GodotCharacterBody2D moving platform carry
        let mut c2d = GodotCharacterBody2D::new(
            NodeId::new(3073, 1).unwrap(),
            [0.0, 0.65],
            ShapeConfig2D::Ball { radius: 0.4 },
        );
        let dt = 1.0 / 60.0;
        for _ in 0..25 {
            c2d.velocity = [0.0, -4.0];
            c2d.move_and_slide_rapier(dt, &mut space);
            space.step(dt);
        }
        assert!(c2d.is_on_floor());
        assert!((c2d.get_platform_velocity()[0] - 4.0).abs() < 0.05);
        assert!(
            c2d.position[0] > 1.2,
            "2D moving platform should carry character, x={}",
            c2d.position[0]
        );

        // Test legacy CharacterBody2D::move_and_slide_rapier pushing dynamic 2D crate
        let mut legacy2d = CharacterBody2D::new([-9.5, 0.5]);
        let shape2d = ShapeConfig2D::Ball { radius: 0.4 };
        for _ in 0..35 {
            legacy2d.velocity = [5.0, 0.0];
            let _report = legacy2d.move_and_slide_rapier(dt, &mut space, &shape2d);
            space.step(dt);
        }
        let crate_x = space.get_body_position(crate_id).unwrap()[0];
        assert!(
            crate_x > -7.3,
            "2D character should push dynamic crate +X, got x={crate_x}"
        );

        // Test 2D one-way jump-through + landing
        let mut jumper = GodotCharacterBody2D::new(
            NodeId::new(3074, 1).unwrap(),
            [15.0, 0.5],
            ShapeConfig2D::Ball { radius: 0.35 },
        );
        jumper.velocity = [0.0, 9.5];
        let mut max_y = 0.0_f32;
        for _ in 0..130 {
            jumper.velocity[1] -= 9.81 * dt;
            jumper.move_and_slide_rapier(dt, &mut space);
            max_y = max_y.max(jumper.position[1]);
        }
        assert!(max_y > 3.2);
        assert!(jumper.is_on_floor());
        assert!(jumper.position[1] >= 2.40 && jumper.position[1] <= 2.55);
    }

    #[test]
    fn soft_body_3d_cloth_drape_pinned_body_wind_and_two_way_coupling() {
        let mut space = RapierSpace3D::new();

        // 1. Sphere collider for cloth draping at (0, 0, 0) radius 0.6
        let sphere_id = NodeId::new(3080, 1).unwrap();
        space.add_rigid_body(
            sphere_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        space.add_collider(
            sphere_id,
            ShapeConfig3D::Ball { radius: 0.6 },
            0.0,
            0.5,
            1,
            1,
        );

        let mut drape_cloth = SoftBody3D::new_cloth_grid(
            NodeId::new(3081, 1).unwrap(),
            Vec3::new(-0.8, 0.9, -0.8),
            Vec3::new(1.6, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.6),
            6,
            6,
            1.5,
            1e-4,
            1e-3,
        );
        for _ in 0..60 {
            drape_cloth.step(1.0 / 60.0, &mut space);
        }
        for p in &drape_cloth.particles {
            assert!(p.position.is_finite());
            let dist = p.position.length();
            assert!(
                dist >= 0.6 - 0.02,
                "cloth particle penetrated Rapier sphere collider: dist={dist} < 0.6"
            );
        }

        // 2. Cloth pinned to a moving kinematic rod + blowing in an Area3D wind zone
        let rod_id = NodeId::new(3082, 1).unwrap();
        space.add_rigid_body(
            rod_id,
            &RigidBodyConfig3D {
                body_type: BodyType::KinematicVelocityBased,
                position: Vec3::new(10.0, 3.0, 0.0),
                linear_velocity: Vec3::new(0.0, 0.0, 2.0),
                ..Default::default()
            },
        );
        let wind_area = NodeId::new(3083, 1).unwrap();
        space.add_area_3d(
            wind_area,
            Vec3::new(10.0, 2.0, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(6.0),
            },
            Area3DZoneBuilder::wind_zone(1, Vec3::X, 25.0, 0.0, 0.0),
        );

        let mut banner = SoftBody3D::new_cloth_grid(
            NodeId::new(3084, 1).unwrap(),
            Vec3::new(10.0, 3.0, -0.5),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, -1.2, 0.0),
            4,
            4,
            1.0,
            1e-4,
            1e-3,
        );
        // Pin top row (indices 0..4) to the moving rod
        for c in 0..4 {
            let local_z = -0.5 + (c as f32 / 3.0);
            banner.attach_vertex_to_body(c, rod_id, Vec3::new(0.0, 0.0, local_z));
        }
        for _ in 0..40 {
            space.step(1.0 / 60.0);
            banner.step(1.0 / 60.0, &mut space);
        }
        let rod_z = space.get_body_position(rod_id).unwrap().z;
        assert!((banner.particles[0].position.z - (rod_z - 0.5)).abs() < 0.02);
        // Bottom row should billow strongly +X under the Area3D wind zone
        let bottom_avg_x: f32 = banner.particles[12..16]
            .iter()
            .map(|p| p.position.x)
            .sum::<f32>()
            / 4.0;
        assert!(
            bottom_avg_x > 10.35,
            "Area3D wind zone should billow cloth +X, got avg_x={bottom_avg_x}"
        );

        // 3. Two-way coupling: falling cloth imparts downward momentum to a light zero-G sphere
        let mut two_way_space = RapierSpace3D::new();
        let target_ball = NodeId::new(3085, 1).unwrap();
        two_way_space.add_rigid_body(
            target_ball,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 0.0, 0.0),
                gravity_scale: 0.0,
                mass: 0.5,
                ..Default::default()
            },
        );
        two_way_space.add_collider(
            target_ball,
            ShapeConfig3D::Ball { radius: 0.5 },
            0.0,
            0.2,
            1,
            1,
        );

        let mut heavy_blanket = SoftBody3D::new_cloth_grid(
            NodeId::new(3086, 1).unwrap(),
            Vec3::new(-0.5, 0.8, -0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            4,
            4,
            5.0,
            1e-4,
            1e-3,
        );
        for _ in 0..30 {
            heavy_blanket.step(1.0 / 60.0, &mut two_way_space);
            two_way_space.step(1.0 / 60.0);
        }
        let target_y = two_way_space.get_body_position(target_ball).unwrap().y;
        assert!(
            target_y < -0.05,
            "two-way cloth coupling should push light dynamic sphere down, y={target_y}"
        );
    }

    #[test]
    fn soft_body_3d_tetrahedral_box_preserves_volume_on_world_boundary() {
        let mut space = RapierSpace3D::new();
        let floor_id = NodeId::new(3090, 1).unwrap();
        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::WorldBoundaryPlane {
                normal: Vec3::Y,
                d: 0.0,
            },
            0.0,
            0.5,
            1,
            1,
        );

        let mut jello = SoftBody3D::new_tetrahedral_box(
            NodeId::new(3091, 1).unwrap(),
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::splat(0.4),
            4.0,
            1e-4,
            1e-5,
        );
        let rest_vol = jello.total_volume();
        assert!(
            (rest_vol - 0.512).abs() < 0.02,
            "0.8^3 box rest volume should be ~0.512, got {rest_vol}"
        );

        for _ in 0..90 {
            jello.step(1.0 / 60.0, &mut space);
        }

        let final_vol = jello.total_volume();
        assert!(
            final_vol > rest_vol * 0.75 && final_vol < rest_vol * 1.25,
            "XPBD tetrahedral box should preserve volume on floor landing: rest={rest_vol}, final={final_vol}"
        );
        for p in &jello.particles {
            assert!(p.position.is_finite());
            assert!(
                p.position.y >= -0.02,
                "soft box vertex fell below WorldBoundaryPlane: y={}",
                p.position.y
            );
        }
    }

    #[test]
    fn physical_bone_simulator_3d_impulse_joints_and_pd_motors() {
        let mut space = RapierSpace3D::new();
        let floor_id = NodeId::new(3100, 1).unwrap();
        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::WorldBoundaryPlane {
                normal: Vec3::Y,
                d: 0.0,
            },
            0.0,
            0.7,
            1,
            1,
        );

        let mut ragdoll = PhysicalBoneSimulator3D::new_humanoid_preset(
            3110,
            Vec3::new(0.0, 1.5, 0.0),
            RagdollJointBackend::ImpulseJoints,
        );
        ragdoll.set_all_motor_strength(60.0, 10.0, 50.0);
        // Command left shin to bend 0.8 rad around X
        let shin_l_id = NodeId::new(3114, 1).unwrap();
        ragdoll.set_bone_target_pose(shin_l_id, Quat::from_rotation_x(0.8));
        ragdoll.start_simulation(&mut space);

        assert_eq!(ragdoll.active_impulse_joint_count(), 6);
        assert_eq!(ragdoll.active_multibody_joint_count(), 0);

        for _ in 0..90 {
            ragdoll.step(1.0 / 60.0, &mut space);
        }

        let poses = ragdoll.read_bone_poses(&space);
        assert_eq!(poses.len(), 7);
        for p in &poses {
            assert!(p.position.is_finite() && p.rotation.is_finite());
            assert!(
                p.position.y > -0.1,
                "ragdoll bone fell through floor: y={}",
                p.position.y
            );
        }

        let telemetry = ragdoll.verify_joint_limits(&space);
        assert_eq!(telemetry.len(), 6);
        for t in &telemetry {
            assert!(
                t.anchor_separation < 0.08,
                "impulse ragdoll joint {:?}->{:?} drifted apart: sep={}",
                t.parent_bone_id,
                t.child_bone_id,
                t.anchor_separation
            );
        }

        // Verify left knee bent appreciably under PD motor
        let knee_l = telemetry
            .iter()
            .find(|t| t.child_bone_id == shin_l_id)
            .unwrap();
        assert!(
            knee_l.relative_angle_rad > 0.2,
            "PD motor should bend knee, angle={}",
            knee_l.relative_angle_rad
        );

        ragdoll.stop_simulation(&mut space);
        assert!(!ragdoll.active);
        assert!(ragdoll.read_bone_poses(&space).is_empty());
    }

    #[test]
    fn physical_bone_simulator_3d_multibody_joints_and_pd_motors() {
        let mut space = RapierSpace3D::with_gravity(Vec3::ZERO);
        let mut sim = PhysicalBoneSimulator3D::new(RagdollJointBackend::MultibodyJoints);

        let root_id = NodeId::new(3200, 1).unwrap();
        let arm_id = NodeId::new(3201, 1).unwrap();
        let forearm_id = NodeId::new(3202, 1).unwrap();

        sim.add_bone(PhysicalBoneConfig3D {
            bone_id: root_id,
            name: "shoulder_base".into(),
            parent_bone_id: None,
            shape: ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.15),
            },
            mass: 50.0,
            friction: 0.5,
            restitution: 0.0,
            initial_position: Vec3::new(0.0, 2.0, 0.0),
            initial_rotation: Quat::IDENTITY,
            collision_layer: 1,
            collision_mask: 1,
            joint: None,
            motor: BonePdMotorConfig {
                enabled: true,
                stiffness: 200.0,
                damping: 30.0,
                max_torque: 200.0,
                target_rotation: Quat::IDENTITY,
            },
        });
        sim.add_bone(PhysicalBoneConfig3D {
            bone_id: arm_id,
            name: "upper_arm".into(),
            parent_bone_id: Some(root_id),
            shape: ShapeConfig3D::CapsuleY {
                half_height: 0.2,
                radius: 0.06,
            },
            mass: 4.0,
            friction: 0.5,
            restitution: 0.0,
            initial_position: Vec3::new(0.0, 1.55, 0.0),
            initial_rotation: Quat::IDENTITY,
            collision_layer: 1,
            collision_mask: 1,
            joint: Some(PhysicalBoneJointConfig3D {
                kind: PhysicalBoneJointKind::Hinge {
                    axis: Vec3::Z,
                    limits: Some([-1.2, 1.2]),
                },
                local_anchor_parent: Vec3::new(0.0, -0.2, 0.0),
                local_anchor_child: Vec3::new(0.0, 0.25, 0.0),
            }),
            motor: BonePdMotorConfig {
                enabled: true,
                stiffness: 80.0,
                damping: 12.0,
                max_torque: 60.0,
                target_rotation: Quat::from_rotation_z(0.75),
            },
        });
        sim.add_bone(PhysicalBoneConfig3D {
            bone_id: forearm_id,
            name: "forearm".into(),
            parent_bone_id: Some(arm_id),
            shape: ShapeConfig3D::CapsuleY {
                half_height: 0.18,
                radius: 0.05,
            },
            mass: 2.5,
            friction: 0.5,
            restitution: 0.0,
            initial_position: Vec3::new(0.0, 1.05, 0.0),
            initial_rotation: Quat::IDENTITY,
            collision_layer: 1,
            collision_mask: 1,
            joint: Some(PhysicalBoneJointConfig3D {
                kind: PhysicalBoneJointKind::Hinge {
                    axis: Vec3::Z,
                    limits: Some([-1.5, 1.5]),
                },
                local_anchor_parent: Vec3::new(0.0, -0.25, 0.0),
                local_anchor_child: Vec3::new(0.0, 0.25, 0.0),
            }),
            motor: BonePdMotorConfig {
                enabled: true,
                stiffness: 60.0,
                damping: 10.0,
                max_torque: 40.0,
                target_rotation: Quat::from_rotation_z(0.5),
            },
        });

        sim.start_simulation(&mut space);
        assert_eq!(sim.active_multibody_joint_count(), 2);
        assert_eq!(sim.active_impulse_joint_count(), 0);

        for _ in 0..90 {
            sim.step(1.0 / 60.0, &mut space);
        }

        let telemetry = sim.verify_joint_limits(&space);
        assert_eq!(telemetry.len(), 2);
        for t in &telemetry {
            assert!(
                t.anchor_separation < 0.02,
                "multibody joint should stay virtually drift-free: sep={}",
                t.anchor_separation
            );
            assert!(
                t.relative_angle_rad > 0.25 && t.relative_angle_rad <= 1.55,
                "multibody PD motor should track target angle within limits, got {}",
                t.relative_angle_rad
            );
        }

        sim.stop_simulation(&mut space);
        assert!(!sim.active);
    }

    #[test]
    fn full_stack_multi_step_determinism_bit_exact() {
        fn run_scenario() -> (
            Vec3,
            Vec3,
            Vec3,
            usize,
            usize,
            Vec<Vec3>,
            Vec<PhysicalBonePose3D>,
        ) {
            let mut space = RapierSpace3D::new();
            let floor_id = NodeId::new(3300, 1).unwrap();
            space.add_rigid_body(
                floor_id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Fixed,
                    position: Vec3::ZERO,
                    ..Default::default()
                },
            );
            space.add_collider(
                floor_id,
                ShapeConfig3D::WorldBoundaryPlane {
                    normal: Vec3::Y,
                    d: 0.0,
                },
                0.0,
                0.5,
                1,
                1,
            );

            let plat_id = NodeId::new(3301, 1).unwrap();
            space.add_rigid_body(
                plat_id,
                &RigidBodyConfig3D {
                    body_type: BodyType::KinematicVelocityBased,
                    position: Vec3::new(0.0, 0.5, 0.0),
                    linear_velocity: Vec3::new(3.0, 0.0, 0.0),
                    ..Default::default()
                },
            );
            space.add_collider(
                plat_id,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::new(2.0, 0.15, 2.0),
                },
                0.0,
                0.5,
                1,
                1,
            );

            let crate_id = NodeId::new(3302, 1).unwrap();
            space.add_rigid_body(
                crate_id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Dynamic,
                    position: Vec3::new(1.5, 1.15, 0.0),
                    mass: 15.0,
                    ..Default::default()
                },
            );
            space.add_collider(
                crate_id,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::splat(0.35),
                },
                0.0,
                0.4,
                1,
                1,
            );

            let wind_id = NodeId::new(3303, 1).unwrap();
            space.add_area_3d(
                wind_id,
                Vec3::new(0.0, 2.0, 0.0),
                Quat::IDENTITY,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::splat(10.0),
                },
                Area3DZoneBuilder::wind_zone(1, Vec3::Z, 4.0, 0.0, 1.5),
            );

            let mut hero = CharacterBody3D::new(
                NodeId::new(3304, 1).unwrap(),
                Vec3::new(-0.5, 1.2, 0.0),
                Collider3D::Sphere { radius: 0.4 },
            );
            let mut cloth = SoftBody3D::new_cloth_grid(
                NodeId::new(3305, 1).unwrap(),
                Vec3::new(-0.4, 2.5, 3.0),
                Vec3::new(0.8, 0.0, 0.0),
                Vec3::new(0.0, -0.8, 0.0),
                4,
                4,
                1.0,
                1e-4,
                1e-3,
            );
            cloth.pin_vertex(0);
            cloth.pin_vertex(3);

            let mut ragdoll = PhysicalBoneSimulator3D::new_humanoid_preset(
                3320,
                Vec3::new(-6.0, 1.6, 0.0),
                RagdollJointBackend::ImpulseJoints,
            );
            ragdoll.set_all_motor_strength(40.0, 8.0, 40.0);
            ragdoll.start_simulation(&mut space);

            let dt = 1.0 / 60.0;
            for _ in 0..60 {
                hero.velocity = Vec3::new(2.5, -3.0, 0.0);
                hero.move_and_slide_rapier(dt, &mut space);
                ragdoll.apply_pd_motors(dt, &mut space);
                space.step(dt);
                cloth.step(dt, &mut space);
            }

            let crate_pos = space.get_body_position(crate_id).unwrap();
            let contacts_n = space.contact_events().len();
            let areas_n = space.area_events().len();
            let cloth_pts: Vec<Vec3> = cloth.particles.iter().map(|p| p.position).collect();
            let bone_poses = ragdoll.read_bone_poses(&space);
            (
                hero.position,
                hero.velocity,
                crate_pos,
                contacts_n,
                areas_n,
                cloth_pts,
                bone_poses,
            )
        }

        let run_a = run_scenario();
        let run_b = run_scenario();
        assert_eq!(
            run_a, run_b,
            "full-stack Godot/Rapier physics simulation must be bit-exact deterministic"
        );
        assert!(run_a.3 > 0, "expected contact events recorded");
        assert!(run_a.4 > 0, "expected area events recorded");
    }

    #[test]
    fn zero_alloc_steady_state_scratch_and_shape_cache_invariance() {
        let dt = 1.0 / 60.0;

        // 1. 3D primitive CapsuleY character: stack-allocated shape (0 cache misses, 0 hits),
        //    reused `slide_collisions` buffer pointer & capacity invariant across 200 steady-state ticks.
        let mut space3d = RapierSpace3D::new();
        let floor_id = NodeId::new(9001, 1).unwrap();
        space3d.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space3d.add_collider(
            floor_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(100.0, 0.5, 100.0),
            },
            0.0,
            0.5,
            1,
            u32::MAX,
        );
        space3d.add_area_3d(
            NodeId::new(9002, 1).unwrap(),
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(50.0, 5.0, 50.0),
            },
            Area3DZoneBuilder::wind_zone(5, Vec3::X, 6.0, 0.0, 1.0),
        );
        let dyn_box = NodeId::new(9003, 1).unwrap();
        space3d.add_rigid_body(
            dyn_box,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(20.0, 1.0, 0.0),
                mass: 2.0,
                ..Default::default()
            },
        );
        space3d.add_collider(
            dyn_box,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            0.0,
            0.5,
            1,
            u32::MAX,
        );

        let mut prim_char = CharacterBody3D::new(
            NodeId::new(9010, 1).unwrap(),
            Vec3::new(0.0, 1.0, 0.0),
            Collider3D::Sphere { radius: 0.35 },
        )
        .with_shape(ShapeConfig3D::CapsuleY {
            half_height: 0.5,
            radius: 0.35,
        });
        for _ in 0..10 {
            prim_char.velocity = Vec3::new(3.0, -4.0, 0.0);
            prim_char.move_and_slide_rapier(dt, &mut space3d);
        }
        assert_eq!(
            space3d.character_cache_stats(),
            (0, 0),
            "primitive CapsuleY must bypass SharedShape heap cache"
        );
        let slide_cap_before = prim_char.slide_collisions.capacity();
        let slide_ptr_before = prim_char.slide_collisions.as_ptr();
        for _ in 0..200 {
            prim_char.velocity = Vec3::new(3.0, -4.0, 0.0);
            prim_char.move_and_slide_rapier(dt, &mut space3d);
        }
        assert_eq!(space3d.character_cache_stats(), (0, 0));
        assert_eq!(prim_char.slide_collisions.capacity(), slide_cap_before);
        assert_eq!(prim_char.slide_collisions.as_ptr(), slide_ptr_before);

        // 2. 3D Compound + SeparationRay character: compiled once (1 miss), 199 zero-alloc hits.
        let mut comp_char = CharacterBody3D::new(
            NodeId::new(9011, 1).unwrap(),
            Vec3::new(0.0, 1.1, 4.0),
            Collider3D::Sphere { radius: 0.3 },
        )
        .with_shape(ShapeConfig3D::Compound(vec![
            (
                Vec3::new(0.0, 0.3, 0.0),
                Quat::IDENTITY,
                ShapeConfig3D::CapsuleY {
                    half_height: 0.35,
                    radius: 0.3,
                },
            ),
            (
                Vec3::new(0.0, -0.35, 0.0),
                Quat::IDENTITY,
                ShapeConfig3D::SeparationRay {
                    length: 0.55,
                    slide_on_slope: true,
                },
            ),
        ]));
        let mut explicit_scratch = CharacterScratch::new();
        for _ in 0..200 {
            comp_char.velocity = Vec3::new(2.0, -3.0, 0.0);
            move_and_slide_3d_rapier_with_scratch(
                &mut comp_char,
                dt,
                &mut space3d,
                &mut explicit_scratch,
            );
        }
        assert_eq!(
            (explicit_scratch.cache_hits, explicit_scratch.cache_misses),
            (199, 1),
            "compound 3D character must compile SharedShape exactly once and hit cache on all subsequent ticks"
        );

        // 3. SoftBody3D::step_with_scratch & RapierSpace3D::step steady-state capacity & pointer invariance.
        let mut cloth = SoftBody3D::new_cloth_grid(
            NodeId::new(9012, 1).unwrap(),
            Vec3::new(-1.0, 1.5, -4.0),
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(0.0, -1.5, 0.0),
            5,
            5,
            1.2,
            1e-4,
            1e-3,
        );
        cloth.pin_vertex(0);
        cloth.pin_vertex(4);
        let mut sb_scratch = SoftBodyScratch::new();
        for _ in 0..15 {
            space3d.step(dt);
            cloth.step_with_scratch(dt, &mut space3d, &mut sb_scratch);
        }
        let sb_caps = sb_scratch.capacities();
        let aero_ptr = sb_scratch.aero_acc.as_ptr();
        let broad_ptr = sb_scratch.broad_colliders.as_ptr();
        let space_caps = space3d.step_scratch_capacities();
        assert!(sb_caps.0 >= 25 && sb_caps.2 >= 1 && space_caps.0 >= 1);

        for _ in 0..300 {
            space3d.step(dt);
            cloth.step_with_scratch(dt, &mut space3d, &mut sb_scratch);
        }
        assert_eq!(
            sb_scratch.capacities(),
            sb_caps,
            "SoftBodyScratch must not reallocate in steady state"
        );
        assert_eq!(sb_scratch.aero_acc.as_ptr(), aero_ptr);
        assert_eq!(sb_scratch.broad_colliders.as_ptr(), broad_ptr);
        assert_eq!(
            space3d.step_scratch_capacities(),
            space_caps,
            "RapierSpace3D step scratch must not reallocate"
        );

        // 4. 2D Compound character + RapierSpace2D::step invariance.
        let mut space2d = RapierSpace2D::new();
        let floor2d = NodeId::new(9020, 1).unwrap();
        space2d.add_rigid_body(
            floor2d,
            &RigidBodyConfig2D {
                body_type: BodyType::Fixed,
                position: [0.0, -0.5],
                ..Default::default()
            },
        );
        space2d.add_collider(
            floor2d,
            ShapeConfig2D::Cuboid {
                half_extents: [100.0, 0.5],
            },
            0.0,
            0.5,
            1,
            u32::MAX,
        );
        let mut char2d = GodotCharacterBody2D::new(
            NodeId::new(9021, 1).unwrap(),
            [0.0, 1.0],
            ShapeConfig2D::Compound(vec![
                (
                    [0.0, 0.0],
                    0.0,
                    ShapeConfig2D::CapsuleY {
                        half_height: 0.4,
                        radius: 0.25,
                    },
                ),
                (
                    [0.0, -0.4],
                    0.0,
                    ShapeConfig2D::SeparationRay {
                        length: 0.3,
                        slide_on_slope: true,
                    },
                ),
            ]),
        );
        for _ in 0..200 {
            char2d.velocity = [2.5, -3.0];
            char2d.move_and_slide_rapier(dt, &mut space2d);
            space2d.step(dt);
        }
        assert_eq!(space2d.character_cache_stats(), (199, 1));
    }

    #[test]
    fn throughput_10k_ticks_per_sec_character_and_softbody() {
        use std::hint::black_box;
        use std::time::Instant;

        let dt = 1.0 / 60.0;

        // A. 3D CharacterBody3D headless loop
        let mut space_c3 = RapierSpace3D::new();
        let floor = NodeId::new(9101, 1).unwrap();
        space_c3.add_rigid_body(
            floor,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space_c3.add_collider(
            floor,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(500.0, 0.5, 500.0),
            },
            0.0,
            0.5,
            1,
            u32::MAX,
        );
        let mut char3 = CharacterBody3D::new(
            NodeId::new(9102, 1).unwrap(),
            Vec3::new(0.0, 0.9, 0.0),
            Collider3D::Sphere { radius: 0.35 },
        )
        .with_shape(ShapeConfig3D::CapsuleY {
            half_height: 0.45,
            radius: 0.35,
        });
        for _ in 0..30 {
            char3.velocity = Vec3::new(4.0, -5.0, 0.0);
            char3.move_and_slide_rapier(dt, &mut space_c3);
        }
        let char3_ticks: u32 = if cfg!(debug_assertions) {
            1_000
        } else {
            20_000
        };
        let t0 = Instant::now();
        for i in 0..char3_ticks {
            let dir = if (i / 120) % 2 == 0 { 4.0 } else { -4.0 };
            char3.velocity = Vec3::new(dir, -5.0, 0.0);
            black_box(char3.move_and_slide_rapier(dt, &mut space_c3));
        }
        let char3_tps = char3_ticks as f64 / t0.elapsed().as_secs_f64();

        // B. 2D GodotCharacterBody2D headless loop
        let mut space_c2 = RapierSpace2D::new();
        space_c2.add_rigid_body(
            floor,
            &RigidBodyConfig2D {
                body_type: BodyType::Fixed,
                position: [0.0, -0.5],
                ..Default::default()
            },
        );
        space_c2.add_collider(
            floor,
            ShapeConfig2D::Cuboid {
                half_extents: [500.0, 0.5],
            },
            0.0,
            0.5,
            1,
            u32::MAX,
        );
        let mut char2 = GodotCharacterBody2D::new(
            NodeId::new(9103, 1).unwrap(),
            [0.0, 0.8],
            ShapeConfig2D::CapsuleY {
                half_height: 0.4,
                radius: 0.3,
            },
        );
        for _ in 0..30 {
            char2.velocity = [4.0, -5.0];
            char2.move_and_slide_rapier(dt, &mut space_c2);
        }
        let char2_ticks: u32 = if cfg!(debug_assertions) {
            1_000
        } else {
            20_000
        };
        let t1 = Instant::now();
        for i in 0..char2_ticks {
            let dir = if (i / 120) % 2 == 0 { 4.0 } else { -4.0 };
            char2.velocity = [dir, -5.0];
            black_box(char2.move_and_slide_rapier(dt, &mut space_c2));
        }
        let char2_tps = char2_ticks as f64 / t1.elapsed().as_secs_f64();

        // C. SoftBody3D cloth (5x5 grid, 2 substeps) with wind & floor collision
        let mut space_sb = RapierSpace3D::new();
        space_sb.add_rigid_body(
            floor,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space_sb.add_collider(
            floor,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(50.0, 0.5, 50.0),
            },
            0.0,
            0.6,
            1,
            u32::MAX,
        );
        let mut cloth = SoftBody3D::new_cloth_grid(
            NodeId::new(9104, 1).unwrap(),
            Vec3::new(-0.5, 1.2, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            5,
            5,
            1.0,
            1e-4,
            1e-3,
        );
        cloth.substeps = 2;
        cloth.pin_vertex(0);
        cloth.pin_vertex(4);
        let mut sb_scratch = SoftBodyScratch::new();
        for _ in 0..20 {
            cloth.step_with_scratch(dt, &mut space_sb, &mut sb_scratch);
        }
        let sb_ticks: u32 = if cfg!(debug_assertions) { 500 } else { 10_000 };
        let t2 = Instant::now();
        for _ in 0..sb_ticks {
            cloth.step_with_scratch(dt, &mut space_sb, &mut sb_scratch);
            black_box(cloth.particles[12].position);
        }
        let sb_tps = sb_ticks as f64 / t2.elapsed().as_secs_f64();

        // D. PhysicalBoneSimulator3D 7-bone humanoid ragdoll with active PD motors
        let mut space_rag = RapierSpace3D::new();
        space_rag.add_rigid_body(
            floor,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space_rag.add_collider(
            floor,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(50.0, 0.5, 50.0),
            },
            0.0,
            0.7,
            1,
            u32::MAX,
        );
        let mut rag = PhysicalBoneSimulator3D::new_humanoid_preset(
            9200,
            Vec3::new(0.0, 1.4, 0.0),
            RagdollJointBackend::ImpulseJoints,
        );
        rag.set_all_motor_strength(60.0, 8.0, 45.0);
        rag.start_simulation(&mut space_rag);
        for _ in 0..20 {
            rag.step(dt, &mut space_rag);
        }
        let rag_ticks: u32 = if cfg!(debug_assertions) { 300 } else { 5_000 };
        let t3 = Instant::now();
        for _ in 0..rag_ticks {
            rag.step(dt, &mut space_rag);
            black_box(space_rag.time_elapsed);
        }
        let rag_tps = rag_ticks as f64 / t3.elapsed().as_secs_f64();

        eprintln!(
            "[physics-bench] Character3D: {:.0} ticks/s ({:.2} us/tick) | Character2D: {:.0} ticks/s ({:.2} us/tick) | SoftBody3D(5x5): {:.0} ticks/s ({:.2} us/tick) | Ragdoll7B: {:.0} ticks/s ({:.2} us/tick)",
            char3_tps,
            1e6 / char3_tps,
            char2_tps,
            1e6 / char2_tps,
            sb_tps,
            1e6 / sb_tps,
            rag_tps,
            1e6 / rag_tps,
        );

        assert!(
            char3.position.is_finite()
                && char2.position[0].is_finite()
                && cloth.particles[12].position.is_finite()
        );
        #[cfg(not(debug_assertions))]
        {
            assert!(
                char3_tps >= 10_000.0,
                "Character3D throughput must exceed 10,000 ticks/s in release, got {char3_tps:.0}"
            );
            assert!(
                char2_tps >= 10_000.0,
                "Character2D throughput must exceed 10,000 ticks/s in release, got {char2_tps:.0}"
            );
            assert!(
                sb_tps >= 10_000.0,
                "SoftBody3D throughput must exceed 10,000 ticks/s in release, got {sb_tps:.0}"
            );
        }
    }
}
