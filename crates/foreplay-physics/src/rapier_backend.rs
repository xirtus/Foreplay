//! Production Rapier 2D and 3D Physics Server backends, Direct Space State Queries,
//! and bidirectional live state hotswapping bridge.

use crate::{
    AreaEvent, Collider3D, PhysicsBody3D, PhysicsWorldState, RayHit3D, StatefulPhysicsBackend,
};
use bevy_math::{Quat, Vec3};
use foreplay_ir::{NodeId, PhysicsBackend};
use rapier2d::parry::bounding_volume::BoundingVolume as _;
use rapier2d::prelude as r2d;
use rapier3d::parry::bounding_volume::BoundingVolume as _;
use rapier3d::prelude as r3d;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, RwLock};

/// Shared dimension-agnostic vector operations for unified 2D (`[f32; 2]`) and 3D (`Vec3`) physics math.
pub(crate) trait PhysVec: Copy + PartialEq + fmt::Debug {
    const ZERO: Self;
    const DEFAULT_UP: Self;
    const HAS_3D_CREASE: bool;

    fn dot(self, rhs: Self) -> f32;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn scale(self, s: f32) -> Self;
    fn neg(self) -> Self;
    fn is_finite(self) -> bool;
    fn y(self) -> f32;
    fn crease(self, rhs: Self) -> Self;

    #[inline]
    fn len_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    fn len(self) -> f32 {
        self.len_sq().sqrt()
    }

    #[inline]
    fn normalize_or_zero(self) -> Self {
        let lsq = self.len_sq();
        if lsq.is_finite() && lsq > 1e-12 {
            self.scale(1.0 / lsq.sqrt())
        } else {
            Self::ZERO
        }
    }

    #[inline]
    fn safe_unit_normal(self) -> Self {
        let n = self.normalize_or_zero();
        if n.len_sq() > 0.5 && n.is_finite() {
            n
        } else {
            Self::DEFAULT_UP
        }
    }
}

impl PhysVec for Vec3 {
    const ZERO: Self = Vec3::ZERO;
    const DEFAULT_UP: Self = Vec3::Y;
    const HAS_3D_CREASE: bool = true;

    #[inline]
    fn dot(self, rhs: Self) -> f32 {
        Vec3::dot(self, rhs)
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn scale(self, s: f32) -> Self {
        self * s
    }
    #[inline]
    fn neg(self) -> Self {
        -self
    }
    #[inline]
    fn is_finite(self) -> bool {
        Vec3::is_finite(self)
    }
    #[inline]
    fn y(self) -> f32 {
        self.y
    }
    #[inline]
    fn crease(self, rhs: Self) -> Self {
        self.cross(rhs)
    }
}

impl PhysVec for [f32; 2] {
    const ZERO: Self = [0.0, 0.0];
    const DEFAULT_UP: Self = [0.0, 1.0];
    const HAS_3D_CREASE: bool = false;

    #[inline]
    fn dot(self, rhs: Self) -> f32 {
        self[0] * rhs[0] + self[1] * rhs[1]
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        [self[0] + rhs[0], self[1] + rhs[1]]
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        [self[0] - rhs[0], self[1] - rhs[1]]
    }
    #[inline]
    fn scale(self, s: f32) -> Self {
        [self[0] * s, self[1] * s]
    }
    #[inline]
    fn neg(self) -> Self {
        [-self[0], -self[1]]
    }
    #[inline]
    fn is_finite(self) -> bool {
        self[0].is_finite() && self[1].is_finite()
    }
    #[inline]
    fn y(self) -> f32 {
        self[1]
    }
    #[inline]
    fn crease(self, _rhs: Self) -> Self {
        Self::ZERO
    }
}

macro_rules! define_character_scratch {
    ($Name:ident, $doc:literal, $r:ident, $ShapeCfg:ty, $RaySpec:ty, $collect_rays:path, $zero_pos:expr, $id_rot:expr) => {
        #[doc = $doc]
        #[derive(Clone, Debug, Default)]
        pub struct $Name {
            cached_shape_cfg: Option<$ShapeCfg>,
            cached_solid: Option<$r::SharedShape>,
            cached_rays: Vec<$RaySpec>,
            pub(crate) candidates_overflow: Vec<$r::ColliderHandle>,
            pub cache_hits: u64,
            pub cache_misses: u64,
        }

        impl $Name {
            /// Construct an empty reusable character scratch buffer.
            #[must_use]
            pub fn new() -> Self {
                Self::default()
            }

            /// Clear cached shape state while retaining backing buffer capacities.
            pub fn clear(&mut self) {
                self.cached_shape_cfg = None;
                self.cached_solid = None;
                self.cached_rays.clear();
                self.candidates_overflow.clear();
            }

            /// Resolve a non-primitive shape config into cached `(solid_shape, separation_rays)`
            /// with zero heap allocations on steady-state cache hits.
            pub(crate) fn resolve_complex_shape(
                &mut self,
                cfg: &$ShapeCfg,
            ) -> (Option<&$r::SharedShape>, &[$RaySpec]) {
                if self.cached_shape_cfg.as_ref() == Some(cfg) {
                    self.cache_hits += 1;
                } else {
                    self.cache_misses += 1;
                    self.cached_solid = cfg.to_solid_shared_shape();
                    self.cached_rays.clear();
                    $collect_rays($zero_pos, $id_rot, cfg, &mut self.cached_rays);
                    self.cached_shape_cfg = Some(cfg.clone());
                }
                (self.cached_solid.as_ref(), &self.cached_rays)
            }
        }
    };
}

define_character_scratch!(
    CharacterScratch,
    "Reusable scratch & compiled-shape cache for zero-allocation steady-state 3D character sweeps.",
    r3d,
    ShapeConfig3D,
    SeparationRaySpec3D,
    collect_separation_rays_3d,
    Vec3::ZERO,
    Quat::IDENTITY
);

define_character_scratch!(
    CharacterScratch2D,
    "Reusable scratch & compiled-shape cache for zero-allocation steady-state 2D character sweeps.",
    r2d,
    ShapeConfig2D,
    SeparationRaySpec2D,
    collect_separation_rays_2d,
    [0.0, 0.0],
    0.0
);

/// Reusable scratch buffers for zero-allocation steady-state `SoftBody3D::step` simulation.
#[derive(Clone, Debug, Default)]
pub struct SoftBodyScratch {
    pub(crate) aero_acc: Vec<Vec3>,
    pub(crate) rigid_impulses: Vec<(r3d::RigidBodyHandle, Vec3, Vec3)>,
    pub(crate) broad_colliders: Vec<(r3d::ColliderHandle, r3d::Aabb)>,
}

impl SoftBodyScratch {
    /// Construct an empty reusable soft-body scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear transient entries while preserving heap capacities across steps.
    pub fn clear(&mut self) {
        self.aero_acc.clear();
        self.rigid_impulses.clear();
        self.broad_colliders.clear();
    }

    /// Inspect current backing capacities `(aero_acc, rigid_impulses, broad_colliders)`.
    #[must_use]
    pub fn capacities(&self) -> (usize, usize, usize) {
        (
            self.aero_acc.capacity(),
            self.rigid_impulses.capacity(),
            self.broad_colliders.capacity(),
        )
    }
}

/// Dynamic, Kinematic, or Fixed body type configuration.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BodyType {
    #[default]
    Dynamic,
    KinematicPositionBased,
    KinematicVelocityBased,
    Fixed,
}

macro_rules! impl_body_type_from {
    ($mod_alias:ident) => {
        impl From<BodyType> for $mod_alias::RigidBodyType {
            #[inline]
            fn from(bt: BodyType) -> Self {
                match bt {
                    BodyType::Dynamic => $mod_alias::RigidBodyType::Dynamic,
                    BodyType::KinematicPositionBased => {
                        $mod_alias::RigidBodyType::KinematicPositionBased
                    }
                    BodyType::KinematicVelocityBased => {
                        $mod_alias::RigidBodyType::KinematicVelocityBased
                    }
                    BodyType::Fixed => $mod_alias::RigidBodyType::Fixed,
                }
            }
        }
    };
}

impl_body_type_from!(r3d);
impl_body_type_from!(r2d);

/// Local-space specification of a 3D separation ray extracted from [`ShapeConfig3D`].
///
/// Mirrors `GodotSeparationRayShape3D` (`servers/physics_3d/godot_shape_3d.h`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeparationRaySpec3D {
    pub local_origin: Vec3,
    pub local_dir: Vec3,
    pub length: f32,
    pub slide_on_slope: bool,
}

/// Local-space specification of a 2D separation ray extracted from [`ShapeConfig2D`].
///
/// Mirrors `GodotSeparationRayShape2D` (`servers/physics_2d/godot_shape_2d.h`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeparationRaySpec2D {
    pub local_origin: [f32; 2],
    pub local_dir: [f32; 2],
    pub length: f32,
    pub slide_on_slope: bool,
}

/// 3D Collider shape configuration.
///
/// Mirrors Godot 4 `Shape3D` hierarchy (`scene/resources/3d/shape_3d.h`), including
/// `SeparationRayShape3D`, `WorldBoundaryShape3D`, and compound sub-shape hierarchies.
#[derive(Clone, Debug, PartialEq)]
pub enum ShapeConfig3D {
    Cuboid {
        half_extents: Vec3,
    },
    Ball {
        radius: f32,
    },
    CapsuleY {
        half_height: f32,
        radius: f32,
    },
    Cylinder {
        half_height: f32,
        radius: f32,
    },
    ConvexHull {
        points: Vec<Vec3>,
    },
    HeightField {
        nrows: usize,
        ncols: usize,
        heights: Vec<f32>,
        scale: Vec3,
    },
    TriMesh {
        vertices: Vec<Vec3>,
        indices: Vec<[u32; 3]>,
    },
    /// Directional separation ray along local `-Y` (`origin -> (0, -length, 0)`), rotatable via [`Self::Compound`].
    ///
    /// Mirrors `SeparationRayShape3D` (`scene/resources/3d/separation_ray_shape_3d.h`) with a
    /// cleaner Y-down local default for stair climbing and vehicle/hover suspension rays.
    SeparationRay {
        length: f32,
        slide_on_slope: bool,
    },
    /// Infinite boundary plane satisfying `normal.dot(p) = d` (solid on the `normal.dot(p) <= d` side).
    ///
    /// Mirrors `WorldBoundaryShape3D` (`scene/resources/3d/world_boundary_shape_3d.h`).
    WorldBoundaryPlane {
        normal: Vec3,
        d: f32,
    },
    /// Compound union of locally transformed sub-shapes `(offset, rotation, shape)`.
    ///
    /// Mirrors multi-`CollisionShape3D` compound bodies (`servers/physics_3d/godot_body_3d.cpp`).
    Compound(Vec<(Vec3, Quat, ShapeConfig3D)>),
}

#[inline]
fn wrap_angle_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[inline]
fn safe_unit_normal_3d(normal: Vec3) -> Vec3 {
    normal.safe_unit_normal()
}

#[inline]
fn to_rapier_pose_3d(pos: Vec3, rot: Quat) -> r3d::Pose {
    let q = if rot.is_finite() && rot.length_squared() > 1e-8 {
        rot.normalize()
    } else {
        Quat::IDENTITY
    };
    r3d::Pose::from_parts(
        r3d::Vector::new(pos.x, pos.y, pos.z),
        r3d::Rot3::from_xyzw(q.x, q.y, q.z, q.w),
    )
}

#[inline]
fn finalize_compound_3d(mut parts: Vec<(r3d::Pose, r3d::SharedShape)>) -> Option<r3d::SharedShape> {
    if parts.is_empty() {
        None
    } else if parts.len() == 1
        && parts[0].0.translation.length_squared() <= 1e-10
        && (parts[0].0.rotation.w.abs() - 1.0).abs() <= 1e-5
    {
        Some(parts.remove(0).1)
    } else {
        Some(r3d::SharedShape::compound(parts))
    }
}

fn flatten_compound_3d(
    offset: Vec3,
    rotation: Quat,
    shape: &ShapeConfig3D,
    include_separation_rays: bool,
    out: &mut Vec<(r3d::Pose, r3d::SharedShape)>,
) {
    match shape {
        ShapeConfig3D::Compound(children) => {
            for (c_off, c_rot, c_shape) in children {
                let next_off = offset + rotation * *c_off;
                let next_rot = (rotation * *c_rot).normalize();
                flatten_compound_3d(next_off, next_rot, c_shape, include_separation_rays, out);
            }
        }
        ShapeConfig3D::SeparationRay { length, .. } => {
            if include_separation_rays {
                let len = if length.is_finite() && *length > 1e-4 {
                    *length
                } else {
                    0.01
                };
                let seg =
                    r3d::SharedShape::segment(r3d::Vector::ZERO, r3d::Vector::new(0.0, -len, 0.0));
                out.push((to_rapier_pose_3d(offset, rotation), seg));
            }
        }
        ShapeConfig3D::WorldBoundaryPlane { normal, d } => {
            let n = safe_unit_normal_3d(*normal);
            let plane_d = if d.is_finite() { *d } else { 0.0 };
            let plane_off = offset + rotation * (n * plane_d);
            let hs = r3d::SharedShape::halfspace(r3d::Vector::new(n.x, n.y, n.z));
            out.push((to_rapier_pose_3d(plane_off, rotation), hs));
        }
        ShapeConfig3D::TriMesh { vertices, indices } => {
            // Parry's Compound forbids nested CompositeShapes; expand triangles as primitive parts.
            let pose = to_rapier_pose_3d(offset, rotation);
            for tri in indices {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if let (Some(&a), Some(&b), Some(&c)) =
                    (vertices.get(i0), vertices.get(i1), vertices.get(i2))
                {
                    out.push((
                        pose,
                        r3d::SharedShape::triangle(
                            r3d::Vector::new(a.x, a.y, a.z),
                            r3d::Vector::new(b.x, b.y, b.z),
                            r3d::Vector::new(c.x, c.y, c.z),
                        ),
                    ));
                }
            }
        }
        ShapeConfig3D::HeightField {
            nrows,
            ncols,
            heights,
            scale,
        } => {
            // Approximate HeightField inside Compound via its convex hull to avoid nested composite panic.
            let mut pts = Vec::with_capacity(heights.len());
            if *nrows > 1 && *ncols > 1 {
                for r in 0..*nrows {
                    for c in 0..*ncols {
                        if let Some(&h) = heights.get(r * *ncols + c) {
                            let x = (c as f32 / (*ncols - 1) as f32 - 0.5) * scale.x;
                            let z = (r as f32 / (*nrows - 1) as f32 - 0.5) * scale.z;
                            pts.push(r3d::Vector::new(x, h * scale.y, z));
                        }
                    }
                }
            }
            if let Some(hull) = r3d::SharedShape::convex_hull(&pts) {
                out.push((to_rapier_pose_3d(offset, rotation), hull));
            }
        }
        other => {
            out.push((to_rapier_pose_3d(offset, rotation), other.to_shared_shape()));
        }
    }
}

fn collect_separation_rays_3d(
    offset: Vec3,
    rotation: Quat,
    shape: &ShapeConfig3D,
    out: &mut Vec<SeparationRaySpec3D>,
) {
    match shape {
        ShapeConfig3D::SeparationRay {
            length,
            slide_on_slope,
        } => {
            let len = if length.is_finite() && *length > 1e-4 {
                *length
            } else {
                0.01
            };
            let dir = (rotation * Vec3::NEG_Y).normalize_or_zero();
            let local_dir = if dir.length_squared() > 0.5 {
                dir
            } else {
                Vec3::NEG_Y
            };
            out.push(SeparationRaySpec3D {
                local_origin: offset,
                local_dir,
                length: len,
                slide_on_slope: *slide_on_slope,
            });
        }
        ShapeConfig3D::Compound(children) => {
            for (c_off, c_rot, c_shape) in children {
                let next_off = offset + rotation * *c_off;
                let next_rot = (rotation * *c_rot).normalize();
                collect_separation_rays_3d(next_off, next_rot, c_shape, out);
            }
        }
        _ => {}
    }
}

impl ShapeConfig3D {
    /// Extract all [`ShapeConfig3D::SeparationRay`] specifications (including those nested inside [`ShapeConfig3D::Compound`]).
    #[must_use]
    pub fn extract_separation_rays(&self) -> Vec<SeparationRaySpec3D> {
        let mut rays = Vec::new();
        collect_separation_rays_3d(Vec3::ZERO, Quat::IDENTITY, self, &mut rays);
        rays
    }

    /// Build a Rapier `SharedShape` containing only the solid (non-`SeparationRay`) parts of this shape.
    ///
    /// Returns `None` if this shape consists solely of separation rays.
    #[must_use]
    pub fn to_solid_shared_shape(&self) -> Option<r3d::SharedShape> {
        match self {
            Self::SeparationRay { .. } => None,
            Self::Compound(_) => {
                let mut parts = Vec::new();
                flatten_compound_3d(Vec3::ZERO, Quat::IDENTITY, self, false, &mut parts);
                finalize_compound_3d(parts)
            }
            other => Some(other.to_shared_shape()),
        }
    }

    /// Convert configuration into Rapier `SharedShape`.
    #[must_use]
    pub fn to_shared_shape(&self) -> r3d::SharedShape {
        match self {
            Self::Cuboid { half_extents } => {
                r3d::SharedShape::cuboid(half_extents.x, half_extents.y, half_extents.z)
            }
            Self::Ball { radius } => r3d::SharedShape::ball(*radius),
            Self::CapsuleY {
                half_height,
                radius,
            } => r3d::SharedShape::capsule_y(*half_height, *radius),
            Self::Cylinder {
                half_height,
                radius,
            } => r3d::SharedShape::cylinder(*half_height, *radius),
            Self::ConvexHull { points } => {
                let pts: Vec<r3d::Vector> = points
                    .iter()
                    .map(|p| r3d::Vector::new(p.x, p.y, p.z))
                    .collect();
                r3d::SharedShape::convex_hull(&pts).unwrap_or_else(|| r3d::SharedShape::ball(0.5))
            }
            Self::HeightField {
                nrows,
                ncols,
                heights,
                scale,
            } => {
                let arr = r3d::Array2::new(*nrows, *ncols, heights.clone());
                r3d::SharedShape::heightfield(arr, r3d::Vector::new(scale.x, scale.y, scale.z))
            }
            Self::TriMesh { vertices, indices } => {
                let verts: Vec<r3d::Vector> = vertices
                    .iter()
                    .map(|v| r3d::Vector::new(v.x, v.y, v.z))
                    .collect();
                r3d::SharedShape::trimesh(verts, indices.clone())
                    .unwrap_or_else(|_| r3d::SharedShape::ball(0.5))
            }
            Self::SeparationRay { length, .. } => {
                let len = if length.is_finite() && *length > 1e-4 {
                    *length
                } else {
                    0.01
                };
                r3d::SharedShape::segment(r3d::Vector::ZERO, r3d::Vector::new(0.0, -len, 0.0))
            }
            Self::WorldBoundaryPlane { normal, d } => {
                let n = safe_unit_normal_3d(*normal);
                let plane_d = if d.is_finite() { *d } else { 0.0 };
                let hs = r3d::SharedShape::halfspace(r3d::Vector::new(n.x, n.y, n.z));
                if plane_d.abs() <= 1e-6 {
                    hs
                } else {
                    let offset = r3d::Vector::new(n.x * plane_d, n.y * plane_d, n.z * plane_d);
                    r3d::SharedShape::compound(vec![(r3d::Pose::from_translation(offset), hs)])
                }
            }
            Self::Compound(_) => {
                let mut parts = Vec::new();
                flatten_compound_3d(Vec3::ZERO, Quat::IDENTITY, self, true, &mut parts);
                finalize_compound_3d(parts).unwrap_or_else(|| r3d::SharedShape::ball(0.01))
            }
        }
    }
}

/// 2D Collider shape configuration.
///
/// Mirrors Godot 4 `Shape2D` hierarchy (`scene/resources/2d/shape_2d.h`), including
/// `SeparationRayShape2D`, `WorldBoundaryShape2D`, and compound sub-shapes.
#[derive(Clone, Debug, PartialEq)]
pub enum ShapeConfig2D {
    Cuboid {
        half_extents: [f32; 2],
    },
    Ball {
        radius: f32,
    },
    CapsuleY {
        half_height: f32,
        radius: f32,
    },
    ConvexHull {
        points: Vec<[f32; 2]>,
    },
    HeightField {
        heights: Vec<f32>,
        scale: [f32; 2],
    },
    Polyline {
        vertices: Vec<[f32; 2]>,
        indices: Option<Vec<[u32; 2]>>,
    },
    /// Directional 2D separation ray along local `-Y` (`[0, 0] -> [0, -length]`), rotatable via [`Self::Compound`].
    ///
    /// Mirrors `SeparationRayShape2D` (`scene/resources/2d/separation_ray_shape_2d.h`).
    SeparationRay {
        length: f32,
        slide_on_slope: bool,
    },
    /// Infinite 2D boundary line satisfying `normal · p = d` (solid on `normal · p <= d`).
    ///
    /// Mirrors `WorldBoundaryShape2D` (`scene/resources/2d/world_boundary_shape_2d.h`).
    WorldBoundary {
        normal: [f32; 2],
        d: f32,
    },
    /// Compound union of locally transformed 2D sub-shapes `(offset, angle_rad, shape)`.
    Compound(Vec<([f32; 2], f32, ShapeConfig2D)>),
}

#[inline]
fn safe_unit_normal_2d(normal: [f32; 2]) -> [f32; 2] {
    normal.safe_unit_normal()
}

#[inline]
fn rot_vec_2d(angle: f32, v: [f32; 2]) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

#[inline]
fn to_rapier_pose_2d(pos: [f32; 2], angle: f32) -> r2d::Pose {
    let a = if angle.is_finite() { angle } else { 0.0 };
    r2d::Pose::from_parts(r2d::Vector::new(pos[0], pos[1]), r2d::Rot2::from_angle(a))
}

#[inline]
fn finalize_compound_2d(mut parts: Vec<(r2d::Pose, r2d::SharedShape)>) -> Option<r2d::SharedShape> {
    if parts.is_empty() {
        None
    } else if parts.len() == 1
        && parts[0].0.translation.length_squared() <= 1e-10
        && parts[0].0.rotation.angle().abs() <= 1e-5
    {
        Some(parts.remove(0).1)
    } else {
        Some(r2d::SharedShape::compound(parts))
    }
}

fn flatten_compound_2d(
    offset: [f32; 2],
    angle: f32,
    shape: &ShapeConfig2D,
    include_separation_rays: bool,
    out: &mut Vec<(r2d::Pose, r2d::SharedShape)>,
) {
    match shape {
        ShapeConfig2D::Compound(children) => {
            for (c_off, c_ang, c_shape) in children {
                let r = rot_vec_2d(angle, *c_off);
                let next_off = [offset[0] + r[0], offset[1] + r[1]];
                let next_ang = angle + *c_ang;
                flatten_compound_2d(next_off, next_ang, c_shape, include_separation_rays, out);
            }
        }
        ShapeConfig2D::SeparationRay { length, .. } => {
            if include_separation_rays {
                let len = if length.is_finite() && *length > 1e-4 {
                    *length
                } else {
                    0.01
                };
                let seg = r2d::SharedShape::segment(r2d::Vector::ZERO, r2d::Vector::new(0.0, -len));
                out.push((to_rapier_pose_2d(offset, angle), seg));
            }
        }
        ShapeConfig2D::WorldBoundary { normal, d } => {
            let n = safe_unit_normal_2d(*normal);
            let plane_d = if d.is_finite() { *d } else { 0.0 };
            let r = rot_vec_2d(angle, [n[0] * plane_d, n[1] * plane_d]);
            let plane_off = [offset[0] + r[0], offset[1] + r[1]];
            let hs = r2d::SharedShape::halfspace(r2d::Vector::new(n[0], n[1]));
            out.push((to_rapier_pose_2d(plane_off, angle), hs));
        }
        ShapeConfig2D::Polyline { vertices, indices } => {
            let pose = to_rapier_pose_2d(offset, angle);
            if let Some(idxs) = indices {
                for seg in idxs {
                    if let (Some(&a), Some(&b)) =
                        (vertices.get(seg[0] as usize), vertices.get(seg[1] as usize))
                    {
                        out.push((
                            pose,
                            r2d::SharedShape::segment(
                                r2d::Vector::new(a[0], a[1]),
                                r2d::Vector::new(b[0], b[1]),
                            ),
                        ));
                    }
                }
            } else {
                for w in vertices.windows(2) {
                    out.push((
                        pose,
                        r2d::SharedShape::segment(
                            r2d::Vector::new(w[0][0], w[0][1]),
                            r2d::Vector::new(w[1][0], w[1][1]),
                        ),
                    ));
                }
            }
        }
        ShapeConfig2D::HeightField { heights, scale } => {
            let pose = to_rapier_pose_2d(offset, angle);
            if heights.len() >= 2 {
                let n = (heights.len() - 1) as f32;
                for i in 0..(heights.len() - 1) {
                    let x0 = (i as f32 / n - 0.5) * scale[0];
                    let x1 = ((i + 1) as f32 / n - 0.5) * scale[0];
                    out.push((
                        pose,
                        r2d::SharedShape::segment(
                            r2d::Vector::new(x0, heights[i] * scale[1]),
                            r2d::Vector::new(x1, heights[i + 1] * scale[1]),
                        ),
                    ));
                }
            }
        }
        other => {
            out.push((to_rapier_pose_2d(offset, angle), other.to_shared_shape()));
        }
    }
}

fn collect_separation_rays_2d(
    offset: [f32; 2],
    angle: f32,
    shape: &ShapeConfig2D,
    out: &mut Vec<SeparationRaySpec2D>,
) {
    match shape {
        ShapeConfig2D::SeparationRay {
            length,
            slide_on_slope,
        } => {
            let len = if length.is_finite() && *length > 1e-4 {
                *length
            } else {
                0.01
            };
            let local_dir = safe_unit_normal_2d(rot_vec_2d(angle, [0.0, -1.0]));
            out.push(SeparationRaySpec2D {
                local_origin: offset,
                local_dir,
                length: len,
                slide_on_slope: *slide_on_slope,
            });
        }
        ShapeConfig2D::Compound(children) => {
            for (c_off, c_ang, c_shape) in children {
                let r = rot_vec_2d(angle, *c_off);
                let next_off = [offset[0] + r[0], offset[1] + r[1]];
                let next_ang = angle + *c_ang;
                collect_separation_rays_2d(next_off, next_ang, c_shape, out);
            }
        }
        _ => {}
    }
}

impl ShapeConfig2D {
    /// Extract all [`ShapeConfig2D::SeparationRay`] specifications (including those nested inside [`ShapeConfig2D::Compound`]).
    #[must_use]
    pub fn extract_separation_rays(&self) -> Vec<SeparationRaySpec2D> {
        let mut rays = Vec::new();
        collect_separation_rays_2d([0.0, 0.0], 0.0, self, &mut rays);
        rays
    }

    /// Build a Rapier2D `SharedShape` containing only the solid (non-`SeparationRay`) parts of this shape.
    #[must_use]
    pub fn to_solid_shared_shape(&self) -> Option<r2d::SharedShape> {
        match self {
            Self::SeparationRay { .. } => None,
            Self::Compound(_) => {
                let mut parts = Vec::new();
                flatten_compound_2d([0.0, 0.0], 0.0, self, false, &mut parts);
                finalize_compound_2d(parts)
            }
            other => Some(other.to_shared_shape()),
        }
    }

    /// Convert configuration into Rapier2D `SharedShape`.
    #[must_use]
    pub fn to_shared_shape(&self) -> r2d::SharedShape {
        match self {
            Self::Cuboid { half_extents } => {
                r2d::SharedShape::cuboid(half_extents[0], half_extents[1])
            }
            Self::Ball { radius } => r2d::SharedShape::ball(*radius),
            Self::CapsuleY {
                half_height,
                radius,
            } => r2d::SharedShape::capsule_y(*half_height, *radius),
            Self::ConvexHull { points } => {
                let pts: Vec<r2d::Vector> = points
                    .iter()
                    .map(|p| r2d::Vector::new(p[0], p[1]))
                    .collect();
                r2d::SharedShape::convex_hull(&pts).unwrap_or_else(|| r2d::SharedShape::ball(0.5))
            }
            Self::HeightField { heights, scale } => {
                r2d::SharedShape::heightfield(heights.clone(), r2d::Vector::new(scale[0], scale[1]))
            }
            Self::Polyline { vertices, indices } => {
                let verts: Vec<r2d::Vector> = vertices
                    .iter()
                    .map(|v| r2d::Vector::new(v[0], v[1]))
                    .collect();
                r2d::SharedShape::polyline(verts, indices.clone())
            }
            Self::SeparationRay { length, .. } => {
                let len = if length.is_finite() && *length > 1e-4 {
                    *length
                } else {
                    0.01
                };
                r2d::SharedShape::segment(r2d::Vector::ZERO, r2d::Vector::new(0.0, -len))
            }
            Self::WorldBoundary { normal, d } => {
                let n = safe_unit_normal_2d(*normal);
                let plane_d = if d.is_finite() { *d } else { 0.0 };
                let hs = r2d::SharedShape::halfspace(r2d::Vector::new(n[0], n[1]));
                if plane_d.abs() <= 1e-6 {
                    hs
                } else {
                    let offset = r2d::Vector::new(n[0] * plane_d, n[1] * plane_d);
                    r2d::SharedShape::compound(vec![(r2d::Pose::from_translation(offset), hs)])
                }
            }
            Self::Compound(_) => {
                let mut parts = Vec::new();
                flatten_compound_2d([0.0, 0.0], 0.0, self, true, &mut parts);
                finalize_compound_2d(parts).unwrap_or_else(|| r2d::SharedShape::ball(0.01))
            }
        }
    }
}

/// Motor and limits configuration for joints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointMotorConfig {
    pub target_vel: f32,
    pub target_pos: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub max_force: f32,
}

impl Default for JointMotorConfig {
    fn default() -> Self {
        Self {
            target_vel: 0.0,
            target_pos: 0.0,
            stiffness: 1000.0,
            damping: 100.0,
            max_force: f32::MAX,
        }
    }
}

/// 3D Impulse joint configuration.
#[derive(Clone, Debug, PartialEq)]
pub enum JointConfig3D {
    Fixed {
        local_anchor1: Vec3,
        local_anchor2: Vec3,
    },
    Spherical {
        local_anchor1: Vec3,
        local_anchor2: Vec3,
    },
    Revolute {
        axis: Vec3,
        local_anchor1: Vec3,
        local_anchor2: Vec3,
        limits: Option<[f32; 2]>,
        motor: Option<JointMotorConfig>,
    },
    Prismatic {
        axis: Vec3,
        local_anchor1: Vec3,
        local_anchor2: Vec3,
        limits: Option<[f32; 2]>,
        motor: Option<JointMotorConfig>,
    },
    Generic6Dof {
        local_anchor1: Vec3,
        local_anchor2: Vec3,
        locked_axes: Vec<r3d::JointAxis>,
        limits: Vec<(r3d::JointAxis, [f32; 2])>,
        motors: Vec<(r3d::JointAxis, JointMotorConfig)>,
    },
}

/// 2D Impulse joint configuration.
#[derive(Clone, Debug, PartialEq)]
pub enum JointConfig2D {
    Fixed {
        local_anchor1: [f32; 2],
        local_anchor2: [f32; 2],
    },
    Revolute {
        local_anchor1: [f32; 2],
        local_anchor2: [f32; 2],
        limits: Option<[f32; 2]>,
        motor: Option<JointMotorConfig>,
    },
    Prismatic {
        axis: [f32; 2],
        local_anchor1: [f32; 2],
        local_anchor2: [f32; 2],
        limits: Option<[f32; 2]>,
        motor: Option<JointMotorConfig>,
    },
}

/// Rigid body construction configuration in 3D.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidBodyConfig3D {
    pub body_type: BodyType,
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub gravity_scale: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub ccd_enabled: bool,
    pub can_sleep: bool,
    pub sleeping: bool,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub mass: f32,
}

impl Default for RigidBodyConfig3D {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            gravity_scale: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            ccd_enabled: false,
            can_sleep: true,
            sleeping: false,
            collision_layer: 1,
            collision_mask: 1,
            mass: 1.0,
        }
    }
}

/// Rigid body construction configuration in 2D.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidBodyConfig2D {
    pub body_type: BodyType,
    pub position: [f32; 2],
    pub rotation: f32,
    pub linear_velocity: [f32; 2],
    pub angular_velocity: f32,
    pub gravity_scale: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub ccd_enabled: bool,
    pub can_sleep: bool,
    pub sleeping: bool,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub mass: f32,
}

impl Default for RigidBodyConfig2D {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            position: [0.0, 0.0],
            rotation: 0.0,
            linear_velocity: [0.0, 0.0],
            angular_velocity: 0.0,
            gravity_scale: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            ccd_enabled: false,
            can_sleep: true,
            sleeping: false,
            collision_layer: 1,
            collision_mask: 1,
            mass: 1.0,
        }
    }
}

/// Detailed result of a 3D shape sweep / motion cast.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ShapeHit3D {
    pub body_id: Option<NodeId>,
    pub collider_handle: r3d::ColliderHandle,
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub time_of_impact: f32,
}

/// Detailed result of a 3D point query.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PointHit3D {
    pub body_id: Option<NodeId>,
    pub collider_handle: r3d::ColliderHandle,
    pub point: Vec3,
}

/// Detailed result of a 2D shape sweep / motion cast.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ShapeHit2D {
    pub body_id: Option<NodeId>,
    pub collider_handle: r2d::ColliderHandle,
    pub point: [f32; 2],
    pub normal: [f32; 2],
    pub distance: f32,
    pub time_of_impact: f32,
}

/// Detailed result of a 2D point query.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PointHit2D {
    pub body_id: Option<NodeId>,
    pub collider_handle: r2d::ColliderHandle,
    pub point: [f32; 2],
}

/// Contact lifecycle event emitted by [`RapierSpace3D::step`] via Rapier's `EventHandler`.
///
/// Mirrors `PhysicsDirectBodyState3D` contact reporting (`servers/physics_3d/godot_body_3d.cpp`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PhysicsContactEvent3D {
    ContactStarted {
        body_a: Option<NodeId>,
        body_b: Option<NodeId>,
        collider_a: r3d::ColliderHandle,
        collider_b: r3d::ColliderHandle,
        point: Vec3,
        normal: Vec3,
        penetration: f32,
    },
    ContactEnded {
        body_a: Option<NodeId>,
        body_b: Option<NodeId>,
        collider_a: r3d::ColliderHandle,
        collider_b: r3d::ColliderHandle,
    },
}

/// Contact lifecycle event emitted by [`RapierSpace2D::step`] via Rapier's `EventHandler`.
///
/// Mirrors `PhysicsDirectBodyState2D` contact reporting (`servers/physics_2d/godot_body_2d.cpp`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PhysicsContactEvent2D {
    ContactStarted {
        body_a: Option<NodeId>,
        body_b: Option<NodeId>,
        collider_a: r2d::ColliderHandle,
        collider_b: r2d::ColliderHandle,
        point: [f32; 2],
        normal: [f32; 2],
        penetration: f32,
    },
    ContactEnded {
        body_a: Option<NodeId>,
        body_b: Option<NodeId>,
        collider_a: r2d::ColliderHandle,
        collider_b: r2d::ColliderHandle,
    },
}

/// One-way collision configuration for a 3D platform collider.
///
/// Mirrors `CollisionShape3D::one_way_collision` (`scene/3d/physics/collision_shape_3d.h`)
/// and `ContactModificationContext::update_as_oneway_platform`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct OneWayCollisionConfig3D {
    /// Allowed outward contact normal in the platform collider's local space (e.g. `Vec3::Y`).
    pub allowed_local_normal: Vec3,
    /// Maximum angular deviation (radians) from `allowed_local_normal` that still blocks passage.
    pub allowed_angle: f32,
    /// Godot `one_way_collision_margin` (meters) allowing slight penetration forgiveness.
    pub margin: f32,
}

impl Default for OneWayCollisionConfig3D {
    fn default() -> Self {
        Self {
            allowed_local_normal: Vec3::Y,
            allowed_angle: std::f32::consts::FRAC_PI_3,
            margin: 0.02,
        }
    }
}

/// One-way collision configuration for a 2D platform collider.
///
/// Mirrors `CollisionShape2D::one_way_collision` (`scene/2d/physics/collision_shape_2d.h`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct OneWayCollisionConfig2D {
    /// Allowed outward contact normal in the platform collider's local space (e.g. `[0.0, 1.0]`).
    pub allowed_local_normal: [f32; 2],
    /// Maximum angular deviation (radians) from `allowed_local_normal` that still blocks passage.
    pub allowed_angle: f32,
    /// Godot `one_way_collision_margin` (meters).
    pub margin: f32,
}

impl Default for OneWayCollisionConfig2D {
    fn default() -> Self {
        Self {
            allowed_local_normal: [0.0, 1.0],
            allowed_angle: std::f32::consts::FRAC_PI_3,
            margin: 0.02,
        }
    }
}

/// Space override combination rule for `Area3D` / `Area2D` physics parameters.
///
/// Mirrors `Area3D::SpaceOverride` (`scene/3d/physics/area_3d.h`) and
/// `PhysicsServer3D::AreaSpaceOverrideMode` (`servers/physics_server_3d.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SpaceOverrideMode {
    #[default]
    Disabled,
    Combine,
    CombineReplace,
    Replace,
    ReplaceCombine,
}

/// Fluid buoyancy zone hook attached to a 3D `Area3D` space override volume.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AreaBuoyancyZone3D {
    /// Fluid density in kg/m^3 (e.g. `1000.0` freshwater, `1025.0` seawater).
    pub fluid_density: f32,
    /// World-space surface height Y of the fluid plane.
    pub surface_y: f32,
    /// Linear fluid drag coefficient (1/s) while submerged.
    pub linear_drag: f32,
    /// Angular fluid drag coefficient (1/s) while submerged.
    pub angular_drag: f32,
    /// Ambient water current velocity (m/s).
    pub flow_velocity: Vec3,
}

impl Default for AreaBuoyancyZone3D {
    fn default() -> Self {
        Self {
            fluid_density: 1000.0,
            surface_y: 0.0,
            linear_drag: 2.0,
            angular_drag: 2.0,
            flow_velocity: Vec3::ZERO,
        }
    }
}

/// Directional/radial wind zone hook attached to a 3D `Area3D` volume.
///
/// Mirrors `Area3D::wind_force_magnitude` / `wind_attenuation_factor` (`scene/3d/physics/area_3d.h`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AreaWindZone3D {
    /// Normalized world-space wind direction.
    pub direction: Vec3,
    /// Base wind force/acceleration magnitude (m/s^2 for uniform flow).
    pub force_magnitude: f32,
    /// Radial falloff factor from the area origin (`0.0` = uniform everywhere inside volume).
    pub attenuation_factor: f32,
    /// Deterministic sinusoidal gust amplitude (m/s^2).
    pub turbulence_amplitude: f32,
    /// Deterministic gust frequency (rad/s).
    pub turbulence_frequency: f32,
}

impl Default for AreaWindZone3D {
    fn default() -> Self {
        Self {
            direction: Vec3::X,
            force_magnitude: 5.0,
            attenuation_factor: 0.0,
            turbulence_amplitude: 0.0,
            turbulence_frequency: 2.0,
        }
    }
}

/// Full Godot 4 `Area3D` physics volume configuration with space overrides, buoyancy, and wind hooks.
///
/// Mirrors `GodotArea3D` (`servers/physics_3d/godot_area_3d.h`) and `Area3D` (`scene/3d/physics/area_3d.h`).
#[derive(Clone, Debug, PartialEq)]
pub struct Area3DOverrideConfig {
    pub priority: i32,
    pub gravity_space_override: SpaceOverrideMode,
    pub gravity_point: bool,
    pub gravity_point_center: Vec3,
    pub gravity_point_unit_distance: f32,
    pub gravity_direction: Vec3,
    pub gravity: f32,
    pub linear_damp_space_override: SpaceOverrideMode,
    pub linear_damp: f32,
    pub angular_damp_space_override: SpaceOverrideMode,
    pub angular_damp: f32,
    pub buoyancy: Option<AreaBuoyancyZone3D>,
    pub wind: Option<AreaWindZone3D>,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub monitoring: bool,
}

impl Default for Area3DOverrideConfig {
    fn default() -> Self {
        Self {
            priority: 0,
            gravity_space_override: SpaceOverrideMode::Disabled,
            gravity_point: false,
            gravity_point_center: Vec3::ZERO,
            gravity_point_unit_distance: 0.0,
            gravity_direction: Vec3::NEG_Y,
            gravity: 9.81,
            linear_damp_space_override: SpaceOverrideMode::Disabled,
            linear_damp: 0.1,
            angular_damp_space_override: SpaceOverrideMode::Disabled,
            angular_damp: 0.1,
            buoyancy: None,
            wind: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
            monitoring: true,
        }
    }
}

/// Registered `Area3D` trigger & space-override volume stored inside [`RapierSpace3D`].
#[derive(Clone, Debug)]
pub struct RegisteredArea3D {
    pub id: NodeId,
    pub body_handle: r3d::RigidBodyHandle,
    pub collider_handle: r3d::ColliderHandle,
    pub config: Area3DOverrideConfig,
}

/// Effective environment parameters sampled at a world point across overlapping `Area3D` volumes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SpaceEnvironmentSample3D {
    pub gravity: Vec3,
    pub has_gravity_override: bool,
    pub linear_damping: f32,
    pub has_linear_damp_override: bool,
    pub angular_damping: f32,
    pub has_angular_damp_override: bool,
    pub wind_acceleration: Vec3,
    pub buoyancy: Option<AreaBuoyancyZone3D>,
}

/// Fluid buoyancy zone hook attached to a 2D `Area2D` space override volume.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AreaBuoyancyZone2D {
    pub fluid_density: f32,
    pub surface_y: f32,
    pub linear_drag: f32,
    pub angular_drag: f32,
    pub flow_velocity: [f32; 2],
}

impl Default for AreaBuoyancyZone2D {
    fn default() -> Self {
        Self {
            fluid_density: 1000.0,
            surface_y: 0.0,
            linear_drag: 2.0,
            angular_drag: 2.0,
            flow_velocity: [0.0, 0.0],
        }
    }
}

/// Directional/radial wind zone hook attached to a 2D `Area2D` volume.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AreaWindZone2D {
    pub direction: [f32; 2],
    pub force_magnitude: f32,
    pub attenuation_factor: f32,
    pub turbulence_amplitude: f32,
    pub turbulence_frequency: f32,
}

impl Default for AreaWindZone2D {
    fn default() -> Self {
        Self {
            direction: [1.0, 0.0],
            force_magnitude: 5.0,
            attenuation_factor: 0.0,
            turbulence_amplitude: 0.0,
            turbulence_frequency: 2.0,
        }
    }
}

/// Full Godot 4 `Area2D` physics volume configuration with space overrides, buoyancy, and wind hooks.
///
/// Mirrors `GodotArea2D` (`servers/physics_2d/godot_area_2d.h`) and `Area2D` (`scene/2d/physics/area_2d.h`).
#[derive(Clone, Debug, PartialEq)]
pub struct Area2DOverrideConfig {
    pub priority: i32,
    pub gravity_space_override: SpaceOverrideMode,
    pub gravity_point: bool,
    pub gravity_point_center: [f32; 2],
    pub gravity_point_unit_distance: f32,
    pub gravity_direction: [f32; 2],
    pub gravity: f32,
    pub linear_damp_space_override: SpaceOverrideMode,
    pub linear_damp: f32,
    pub angular_damp_space_override: SpaceOverrideMode,
    pub angular_damp: f32,
    pub buoyancy: Option<AreaBuoyancyZone2D>,
    pub wind: Option<AreaWindZone2D>,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub monitoring: bool,
}

impl Default for Area2DOverrideConfig {
    fn default() -> Self {
        Self {
            priority: 0,
            gravity_space_override: SpaceOverrideMode::Disabled,
            gravity_point: false,
            gravity_point_center: [0.0, 0.0],
            gravity_point_unit_distance: 0.0,
            gravity_direction: [0.0, -1.0],
            gravity: 9.81,
            linear_damp_space_override: SpaceOverrideMode::Disabled,
            linear_damp: 0.1,
            angular_damp_space_override: SpaceOverrideMode::Disabled,
            angular_damp: 0.1,
            buoyancy: None,
            wind: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
            monitoring: true,
        }
    }
}

/// Registered `Area2D` trigger & space-override volume stored inside [`RapierSpace2D`].
#[derive(Clone, Debug)]
pub struct RegisteredArea2D {
    pub id: NodeId,
    pub body_handle: r2d::RigidBodyHandle,
    pub collider_handle: r2d::ColliderHandle,
    pub config: Area2DOverrideConfig,
}

/// Effective 2D environment parameters sampled at a point across overlapping `Area2D` volumes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SpaceEnvironmentSample2D {
    pub gravity: [f32; 2],
    pub has_gravity_override: bool,
    pub linear_damping: f32,
    pub has_linear_damp_override: bool,
    pub angular_damping: f32,
    pub has_angular_damp_override: bool,
    pub wind_acceleration: [f32; 2],
    pub buoyancy: Option<AreaBuoyancyZone2D>,
}

#[inline]
fn canonical_node_pair(a: NodeId, b: NodeId) -> (NodeId, NodeId) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Shared one-way manifold state machine (`0=unknown`, `1=allowed`, `2=forbidden`).
/// Returns `true` when `solver_contacts` must be cleared.
#[inline]
fn update_oneway_state(
    user_data: &mut u32,
    contact_is_ok: bool,
    normal_len_sq: f32,
    all_dist_pos: bool,
    contacts_empty: bool,
) -> bool {
    const UNKNOWN: u32 = 0;
    const ALLOWED: u32 = 1;
    const FORBIDDEN: u32 = 2;

    match *user_data {
        UNKNOWN => {
            if contact_is_ok {
                *user_data = ALLOWED;
                false
            } else {
                if normal_len_sq > 0.1 {
                    *user_data = FORBIDDEN;
                }
                true
            }
        }
        FORBIDDEN => {
            if contact_is_ok && all_dist_pos {
                *user_data = ALLOWED;
                false
            } else {
                true
            }
        }
        ALLOWED => {
            if contacts_empty {
                *user_data = UNKNOWN;
            }
            false
        }
        _ => {
            *user_data = UNKNOWN;
            false
        }
    }
}

macro_rules! define_rapier_hooks_and_events {
    (
        hooks: $HooksName:ident,
        collector: $CollectorName:ident,
        mod_alias: $r:ident,
        one_way: $OneWay:ty,
        sep_ray: $SepRay:ty,
        contact_event: $ContactEvent:ident,
        to_rvec: $to_rvec:expr,
        from_rvec: $from_rvec:expr,
        safe_norm: $safe_norm:expr,
        zero_pt: $zero_pt:expr,
        up_nrm: $up_nrm:expr
    ) => {
        /// Live Rapier `PhysicsHooks` enforcing one-way platforms, collision exceptions, and separation ray normals.
        struct $HooksName<'a> {
            one_way_colliders: &'a HashMap<$r::ColliderHandle, $OneWay>,
            separation_ray_colliders: &'a HashMap<$r::ColliderHandle, $SepRay>,
            collider_to_node: &'a HashMap<$r::ColliderHandle, NodeId>,
            collision_exceptions: &'a BTreeSet<(NodeId, NodeId)>,
        }

        impl $HooksName<'_> {
            #[inline]
            fn apply_oneway(
                context: &mut $r::ContactModificationContext<'_>,
                local_normal: $r::Vector,
                cfg: &$OneWay,
            ) {
                let Some(rigid) = context.rigid_mut() else {
                    return;
                };
                let allowed = ($to_rvec)(($safe_norm)(cfg.allowed_local_normal));
                let contact_is_ok = local_normal.dot(allowed) >= cfg.allowed_angle.cos();
                let all_pos = rigid.solver_contacts.iter().all(|c| c.dist > 0.0);
                if update_oneway_state(
                    rigid.user_data,
                    contact_is_ok,
                    local_normal.length_squared(),
                    all_pos,
                    rigid.solver_contacts.is_empty(),
                ) {
                    rigid.solver_contacts.clear();
                }
            }
        }

        impl $r::PhysicsHooks for $HooksName<'_> {
            fn filter_contact_pair(
                &self,
                context: &$r::PairFilterContext<'_>,
            ) -> Option<$r::SolverFlags> {
                let is_dyn = |rb: Option<$r::RigidBodyHandle>| {
                    rb.and_then(|h| context.bodies.get(h))
                        .is_some_and($r::RigidBody::is_dynamic)
                };
                if !is_dyn(context.rigid_body1) && !is_dyn(context.rigid_body2) {
                    return None;
                }
                if let (Some(&n1), Some(&n2)) = (
                    self.collider_to_node.get(&context.collider1),
                    self.collider_to_node.get(&context.collider2),
                ) && self
                    .collision_exceptions
                    .contains(&canonical_node_pair(n1, n2))
                {
                    return None;
                }
                Some($r::SolverFlags::COMPUTE_RIGID_IMPULSES)
            }

            fn modify_solver_contacts(&self, context: &mut $r::ContactModificationContext<'_>) {
                if let Some(cfg) = self.one_way_colliders.get(&context.collider1)
                    && let Some(ln1) = context.rigid().map(|r| r.manifold.local_n1)
                {
                    Self::apply_oneway(context, ln1, cfg);
                }
                if let Some(cfg) = self.one_way_colliders.get(&context.collider2)
                    && let Some(ln2) = context.rigid().map(|r| r.manifold.local_n2)
                {
                    Self::apply_oneway(context, ln2, cfg);
                }

                // Enforce Godot SeparationRay `!slide_on_slope` contact normal alignment.
                let ray_hit = self
                    .separation_ray_colliders
                    .get(&context.collider1)
                    .filter(|ray| !ray.slide_on_slope)
                    .map(|ray| (context.collider1, ray, 1.0_f32))
                    .or_else(|| {
                        self.separation_ray_colliders
                            .get(&context.collider2)
                            .filter(|ray| !ray.slide_on_slope)
                            .map(|ray| (context.collider2, ray, -1.0_f32))
                    });
                if let Some((ch, ray, sign)) = ray_hit
                    && let Some(co) = context.colliders.get(ch)
                {
                    let world_ray_dir = co.position().rotation * ($to_rvec)(ray.local_dir);
                    if let Some(rigid) = context.rigid_mut()
                        && world_ray_dir.length_squared() > 1e-6
                    {
                        *rigid.normal = world_ray_dir.normalize() * sign;
                    }
                }
            }
        }

        /// Live Rapier `EventHandler` reusing pre-owned event `Vec`s directly (zero steady-state alloc).
        struct $CollectorName<'a> {
            collider_to_node: &'a HashMap<$r::ColliderHandle, NodeId>,
            area_colliders: &'a HashMap<$r::ColliderHandle, NodeId>,
            contact_events: Mutex<Vec<$ContactEvent>>,
            area_events: Mutex<Vec<AreaEvent>>,
        }

        impl<'a> $CollectorName<'a> {
            fn new(
                collider_to_node: &'a HashMap<$r::ColliderHandle, NodeId>,
                area_colliders: &'a HashMap<$r::ColliderHandle, NodeId>,
                contact_events: Vec<$ContactEvent>,
                area_events: Vec<AreaEvent>,
            ) -> Self {
                Self {
                    collider_to_node,
                    area_colliders,
                    contact_events: Mutex::new(contact_events),
                    area_events: Mutex::new(area_events),
                }
            }

            fn into_events(self) -> (Vec<$ContactEvent>, Vec<AreaEvent>) {
                (
                    self.contact_events.into_inner().unwrap_or_default(),
                    self.area_events.into_inner().unwrap_or_default(),
                )
            }

            /// Returns `true` if either collider belongs to an Area sensor (and records the event).
            fn try_handle_area(
                &self,
                h1: $r::ColliderHandle,
                h2: $r::ColliderHandle,
                entered: bool,
            ) -> bool {
                let pair = match (
                    self.area_colliders.get(&h1).copied(),
                    self.area_colliders.get(&h2).copied(),
                ) {
                    (Some(area_id), None) => Some((area_id, h2)),
                    (None, Some(area_id)) => Some((area_id, h1)),
                    (Some(_), Some(_)) => return true,
                    (None, None) => None,
                };
                if let Some((area_id, other)) = pair {
                    if let Some(&body_id) = self.collider_to_node.get(&other) {
                        let ev = if entered {
                            AreaEvent::BodyEntered { area_id, body_id }
                        } else {
                            AreaEvent::BodyExited { area_id, body_id }
                        };
                        self.area_events
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push(ev);
                    }
                    return true;
                }
                false
            }
        }

        impl $r::EventHandler for $CollectorName<'_> {
            fn handle_collision_event(
                &self,
                _bodies: &$r::RigidBodySet,
                colliders: &$r::ColliderSet,
                event: $r::CollisionEvent,
                contact_pair: Option<&$r::ContactPair>,
            ) {
                match event {
                    $r::CollisionEvent::Started(h1, h2, flags) => {
                        if self.try_handle_area(h1, h2, true)
                            || flags.contains($r::CollisionEventFlags::SENSOR)
                        {
                            return;
                        }
                        let mut point = $zero_pt;
                        let mut normal = $up_nrm;
                        let mut penetration = 0.0_f32;
                        if let Some(pair) = contact_pair
                            && let Some((manifold, contact)) = pair.find_deepest_contact()
                        {
                            if let Some(co1) = colliders.get(pair.collider1) {
                                let p_w = co1.position().transform_point(contact.local_p1);
                                let n_w = co1.position().rotation * manifold.local_n1;
                                point = ($from_rvec)(p_w);
                                normal = ($safe_norm)(($from_rvec)(n_w));
                            }
                            penetration = (-contact.dist).max(0.0);
                        }
                        self.contact_events
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push($ContactEvent::ContactStarted {
                                body_a: self.collider_to_node.get(&h1).copied(),
                                body_b: self.collider_to_node.get(&h2).copied(),
                                collider_a: h1,
                                collider_b: h2,
                                point,
                                normal,
                                penetration,
                            });
                    }
                    $r::CollisionEvent::Stopped(h1, h2, flags) => {
                        if self.try_handle_area(h1, h2, false)
                            || flags.contains($r::CollisionEventFlags::SENSOR)
                        {
                            return;
                        }
                        self.contact_events
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push($ContactEvent::ContactEnded {
                                body_a: self.collider_to_node.get(&h1).copied(),
                                body_b: self.collider_to_node.get(&h2).copied(),
                                collider_a: h1,
                                collider_b: h2,
                            });
                    }
                }
            }

            fn handle_contact_force_event(
                &self,
                _dt: $r::Real,
                _bodies: &$r::RigidBodySet,
                _colliders: &$r::ColliderSet,
                _contact_pair: &$r::ContactPair,
                _total_force_magnitude: $r::Real,
            ) {
            }

            fn handle_soft_body_tear_event(
                &self,
                _soft_bodies: &$r::SoftBodySet,
                _event: &$r::SoftBodyTearEvent,
            ) {
            }
        }
    };
}

define_rapier_hooks_and_events!(
    hooks: RapierPhysicsHooks3D,
    collector: RapierEventCollector3D,
    mod_alias: r3d,
    one_way: OneWayCollisionConfig3D,
    sep_ray: SeparationRaySpec3D,
    contact_event: PhysicsContactEvent3D,
    to_rvec: |v: Vec3| r3d::Vector::new(v.x, v.y, v.z),
    from_rvec: |v: r3d::Vector| Vec3::new(v.x, v.y, v.z),
    safe_norm: safe_unit_normal_3d,
    zero_pt: Vec3::ZERO,
    up_nrm: Vec3::Y
);

define_rapier_hooks_and_events!(
    hooks: RapierPhysicsHooks2D,
    collector: RapierEventCollector2D,
    mod_alias: r2d,
    one_way: OneWayCollisionConfig2D,
    sep_ray: SeparationRaySpec2D,
    contact_event: PhysicsContactEvent2D,
    to_rvec: |v: [f32; 2]| r2d::Vector::new(v[0], v[1]),
    from_rvec: |v: r2d::Vector| [v.x, v.y],
    safe_norm: safe_unit_normal_2d,
    zero_pt: [0.0, 0.0],
    up_nrm: [0.0, 1.0]
);

/// Shared `SpaceOverrideMode` accumulator for scalar damping parameters.
#[inline]
fn apply_space_override_f32(
    mode: SpaceOverrideMode,
    val: f32,
    acc: &mut f32,
    done: &mut bool,
    has_override: &mut bool,
) {
    if *done || mode == SpaceOverrideMode::Disabled {
        return;
    }
    *has_override = true;
    match mode {
        SpaceOverrideMode::Disabled => {}
        SpaceOverrideMode::Combine => *acc += val,
        SpaceOverrideMode::CombineReplace => {
            *acc += val;
            *done = true;
        }
        SpaceOverrideMode::Replace => {
            *acc = val;
            *done = true;
        }
        SpaceOverrideMode::ReplaceCombine => *acc = val,
    }
}

/// Shared `SpaceOverrideMode` accumulator for 2D/3D vector gravity fields.
#[inline]
fn apply_space_override_vec<V: PhysVec>(
    mode: SpaceOverrideMode,
    val: V,
    acc: &mut V,
    done: &mut bool,
    has_override: &mut bool,
) {
    if *done || mode == SpaceOverrideMode::Disabled {
        return;
    }
    *has_override = true;
    match mode {
        SpaceOverrideMode::Disabled => {}
        SpaceOverrideMode::Combine => *acc = acc.add(val),
        SpaceOverrideMode::CombineReplace => {
            *acc = acc.add(val);
            *done = true;
        }
        SpaceOverrideMode::Replace => {
            *acc = val;
            *done = true;
        }
        SpaceOverrideMode::ReplaceCombine => *acc = val,
    }
}

/// Shared radial/directional wind acceleration evaluation for 2D & 3D wind zones.
/// `params = [force_magnitude, attenuation_factor, turbulence_amplitude, turbulence_frequency]`.
#[inline]
fn eval_wind_accel<V: PhysVec>(
    direction: V,
    params: [f32; 4],
    world_pos: V,
    area_origin: V,
    time_elapsed: f32,
    phase_seed: f32,
) -> V {
    let [
        force_magnitude,
        attenuation_factor,
        turbulence_amplitude,
        turbulence_frequency,
    ] = params;
    let dir = direction.safe_unit_normal();
    let dist = world_pos.sub(area_origin).len();
    let atten = if attenuation_factor > 0.0 {
        1.0 / (1.0 + dist * attenuation_factor)
    } else {
        1.0
    };
    let gust = if turbulence_amplitude.abs() > 1e-6 {
        turbulence_amplitude * (time_elapsed * turbulence_frequency + phase_seed * 0.37).sin()
    } else {
        0.0
    };
    dir.scale((force_magnitude + gust) * atten)
}

#[inline]
fn point_gravity_vec<V: PhysVec>(center_w: V, world_pos: V, gravity: f32, unit_distance: f32) -> V {
    let to_center = center_w.sub(world_pos);
    let dist = to_center.len();
    if dist > 1e-5 {
        let mag = if unit_distance > 0.0 {
            let ratio = unit_distance / dist.max(1e-3);
            gravity * ratio * ratio
        } else {
            gravity
        };
        to_center.scale(mag / dist)
    } else {
        V::ZERO
    }
}

/// Generic reusable scratch buffers owned by [`RapierSpace3D`] and [`RapierSpace2D`] for zero-alloc `step()`.
struct StepScratch<Rbh, Ch, Aabb, RVec, V, A> {
    temp_restores: Vec<AreaTempRestore<Rbh, RVec>>,
    sorted_areas: Vec<SortedArea<Aabb>>,
    body_entries: Vec<AreaBodyEntry<Rbh, Ch, Aabb, V, A>>,
    body_updates: Vec<AreaBodyUpdate<Rbh, V, A>>,
    overlapping: Vec<NodeId>,
}

impl<Rbh, Ch, Aabb, RVec, V, A> Default for StepScratch<Rbh, Ch, Aabb, RVec, V, A> {
    fn default() -> Self {
        Self {
            temp_restores: Vec::new(),
            sorted_areas: Vec::new(),
            body_entries: Vec::new(),
            body_updates: Vec::new(),
            overlapping: Vec::new(),
        }
    }
}

struct SortedArea<Aabb> {
    area_id: NodeId,
    aabb: Aabb,
    priority: i32,
    collision_mask: u32,
}

struct AreaTempRestore<Rbh, RVec> {
    rb_handle: Rbh,
    restore_grav_scale: Option<f32>,
    restore_lin_damp: Option<f32>,
    restore_ang_damp: Option<f32>,
    undo_force: Option<RVec>,
}

struct AreaBodyEntry<Rbh, Ch, Aabb, V, A> {
    node_id: NodeId,
    rb_handle: Rbh,
    body_ch: Option<Ch>,
    pos: V,
    body_aabb: Option<Aabb>,
    vol: f32,
    mass: f32,
    grav_scale: f32,
    linvel: V,
    angvel: A,
    lin_damp: f32,
    ang_damp: f32,
    col_layer: u32,
}

struct AreaBodyUpdate<Rbh, V, A> {
    rb_handle: Rbh,
    override_grav: bool,
    added_force: V,
    orig_lv: V,
    new_lv: V,
    orig_av: A,
    new_av: A,
    orig_ld: f32,
    orig_ad: f32,
    damp_override: Option<(f32, f32)>,
}

#[inline]
fn merge_aabb_3d(dst: &mut r3d::Aabb, src: &r3d::Aabb) {
    dst.mins = dst.mins.min(src.mins);
    dst.maxs = dst.maxs.max(src.maxs);
}
#[inline]
fn merge_aabb_2d(dst: &mut r2d::Aabb, src: &r2d::Aabb) {
    dst.mins = dst.mins.min(src.mins);
    dst.maxs = dst.maxs.max(src.maxs);
}
#[inline]
fn aabb_contains_pt_3d(a: &r3d::Aabb, p: r3d::Vector) -> bool {
    p.x >= a.mins.x
        && p.x <= a.maxs.x
        && p.y >= a.mins.y
        && p.y <= a.maxs.y
        && p.z >= a.mins.z
        && p.z <= a.maxs.z
}
#[inline]
fn aabb_contains_pt_2d(a: &r2d::Aabb, p: r2d::Vector) -> bool {
    p.x >= a.mins.x && p.x <= a.maxs.x && p.y >= a.mins.y && p.y <= a.maxs.y
}

type StepScratch3D =
    StepScratch<r3d::RigidBodyHandle, r3d::ColliderHandle, r3d::Aabb, r3d::Vector, Vec3, Vec3>;
type StepScratch2D =
    StepScratch<r2d::RigidBodyHandle, r2d::ColliderHandle, r2d::Aabb, r2d::Vector, [f32; 2], f32>;

#[inline]
fn to_rvec3(v: Vec3) -> r3d::Vector {
    r3d::Vector::new(v.x, v.y, v.z)
}
#[inline]
fn from_rvec3(v: r3d::Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}
#[inline]
fn to_rvec2(v: [f32; 2]) -> r2d::Vector {
    r2d::Vector::new(v[0], v[1])
}
#[inline]
fn from_rvec2(v: r2d::Vector) -> [f32; 2] {
    [v.x, v.y]
}
#[inline]
fn aabb_vol_3d(a: &r3d::Aabb) -> f32 {
    let e = a.maxs - a.mins;
    (e.x * e.y * e.z).max(1e-4)
}
#[inline]
fn aabb_vol_2d(a: &r2d::Aabb) -> f32 {
    let e = a.maxs - a.mins;
    (e.x * e.y).max(1e-4)
}
#[inline]
fn angvel_changed_3d(a: Vec3, b: Vec3) -> bool {
    (a - b).length_squared() > 1e-12
}
#[inline]
fn angvel_changed_2d(a: f32, b: f32) -> bool {
    (a - b).abs() > 1e-10
}
#[inline]
fn rotate_area_pt_3d(pose: &r3d::Pose, pt: Vec3) -> Vec3 {
    let q = Quat::from_xyzw(
        pose.rotation.x,
        pose.rotation.y,
        pose.rotation.z,
        pose.rotation.w,
    );
    from_rvec3(pose.translation) + q * pt
}
#[inline]
fn rotate_area_pt_2d(pose: &r2d::Pose, pt: [f32; 2]) -> [f32; 2] {
    from_rvec2(pose.translation).add(rot_vec_2d(pose.rotation.angle(), pt))
}

fn build_generic_joint_3d(config: JointConfig3D) -> r3d::GenericJoint {
    match config {
        JointConfig3D::Fixed {
            local_anchor1,
            local_anchor2,
        } => r3d::FixedJointBuilder::new()
            .local_anchor1(r3d::Vector::new(
                local_anchor1.x,
                local_anchor1.y,
                local_anchor1.z,
            ))
            .local_anchor2(r3d::Vector::new(
                local_anchor2.x,
                local_anchor2.y,
                local_anchor2.z,
            ))
            .into(),
        JointConfig3D::Spherical {
            local_anchor1,
            local_anchor2,
        } => r3d::SphericalJointBuilder::new()
            .local_anchor1(r3d::Vector::new(
                local_anchor1.x,
                local_anchor1.y,
                local_anchor1.z,
            ))
            .local_anchor2(r3d::Vector::new(
                local_anchor2.x,
                local_anchor2.y,
                local_anchor2.z,
            ))
            .into(),
        JointConfig3D::Revolute {
            axis,
            local_anchor1,
            local_anchor2,
            limits,
            motor,
        } => {
            let mut b = r3d::RevoluteJointBuilder::new(r3d::Vector::new(axis.x, axis.y, axis.z))
                .local_anchor1(r3d::Vector::new(
                    local_anchor1.x,
                    local_anchor1.y,
                    local_anchor1.z,
                ))
                .local_anchor2(r3d::Vector::new(
                    local_anchor2.x,
                    local_anchor2.y,
                    local_anchor2.z,
                ));
            if let Some(lim) = limits {
                b = b.limits(lim);
            }
            if let Some(m) = motor {
                if m.stiffness > 0.0 {
                    b = b
                        .motor_position(m.target_pos, m.stiffness, m.damping)
                        .motor_max_force(m.max_force);
                } else {
                    b = b
                        .motor_velocity(m.target_vel, m.damping)
                        .motor_max_force(m.max_force);
                }
            }
            b.into()
        }
        JointConfig3D::Prismatic {
            axis,
            local_anchor1,
            local_anchor2,
            limits,
            motor,
        } => {
            let mut b = r3d::PrismaticJointBuilder::new(r3d::Vector::new(axis.x, axis.y, axis.z))
                .local_anchor1(r3d::Vector::new(
                    local_anchor1.x,
                    local_anchor1.y,
                    local_anchor1.z,
                ))
                .local_anchor2(r3d::Vector::new(
                    local_anchor2.x,
                    local_anchor2.y,
                    local_anchor2.z,
                ));
            if let Some(lim) = limits {
                b = b.limits(lim);
            }
            if let Some(m) = motor {
                if m.stiffness > 0.0 {
                    b = b
                        .motor_position(m.target_pos, m.stiffness, m.damping)
                        .motor_max_force(m.max_force);
                } else {
                    b = b
                        .motor_velocity(m.target_vel, m.damping)
                        .motor_max_force(m.max_force);
                }
            }
            b.into()
        }
        JointConfig3D::Generic6Dof {
            local_anchor1,
            local_anchor2,
            locked_axes,
            limits,
            motors,
        } => {
            let mut mask = r3d::JointAxesMask::empty();
            for ax in locked_axes {
                mask |= ax.into();
            }
            let mut b = r3d::GenericJointBuilder::new(mask)
                .local_anchor1(r3d::Vector::new(
                    local_anchor1.x,
                    local_anchor1.y,
                    local_anchor1.z,
                ))
                .local_anchor2(r3d::Vector::new(
                    local_anchor2.x,
                    local_anchor2.y,
                    local_anchor2.z,
                ));
            for (ax, lim) in limits {
                b = b.limits(ax, lim);
            }
            for (ax, m) in motors {
                b = b
                    .motor_velocity(ax, m.target_vel, m.damping)
                    .motor_position(ax, m.target_pos, m.stiffness, m.damping)
                    .motor_max_force(ax, m.max_force);
            }
            b.into()
        }
    }
}

/// Helper to copy a rigid body's attached collider handles into a stack buffer (overflowing to heap only if > 8).
#[inline]
fn collect_body_colliders<H: Copy>(handles: &[H], invalid: H) -> ([H; 8], usize, Vec<H>) {
    let mut inline = [invalid; 8];
    if handles.len() <= 8 {
        inline[..handles.len()].copy_from_slice(handles);
        (inline, handles.len(), Vec::new())
    } else {
        (inline, 0, handles.to_vec())
    }
}

macro_rules! impl_rapier_space_shared {
    (
        space: $Space:ident,
        r: $r:ident,
        V: $V:ty,
        Rot: $Rot:ty,
        ContactEvent: $ContactEvent:ty,
        OneWay: $OneWay:ty,
        Shape: $Shape:ident,
        WbVariant: $WbVariant:ident,
        AreaCfg: $AreaCfg:ty,
        RegArea: $RegArea:ident,
        Sample: $Sample:ident,
        Buoy: $Buoy:ty,
        Hooks: $Hooks:ident,
        Collector: $Collector:ident,
        add_area: $add_area:ident,
        remove_area: $remove_area:ident,
        to_rvec: $to_rvec:path,
        from_rvec: $from_rvec:path,
        to_angvel: $to_angvel:expr,
        from_angvel: $from_angvel:expr,
        angvel_changed: $angvel_changed:path,
        aabb_vol: $aabb_vol:path,
        merge_aabb: $merge_aabb:path,
        aabb_contains_pt: $aabb_contains_pt:path,
        to_pose: $to_pose:path,
        rotate_area_pt: $rotate_area_pt:path,
        safe_unit: $safe_unit:path
    ) => {
        impl fmt::Debug for $Space {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($Space))
                    .field("gravity", &self.gravity)
                    .field("bodies_count", &self.bodies.len())
                    .field("colliders_count", &self.colliders.len())
                    .field("areas_count", &self.areas.len())
                    .field("time_elapsed", &self.time_elapsed)
                    .finish()
            }
        }

        impl Default for $Space {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $Space {
            /// Inspect cached character shape `(hits, misses)` counters.
            #[must_use]
            pub const fn character_cache_stats(&self) -> (u64, u64) {
                (self.char_scratch.cache_hits, self.char_scratch.cache_misses)
            }

            /// Inspect steady-state `step()` scratch capacities `(body_entries, temp_restores)`.
            #[must_use]
            pub fn step_scratch_capacities(&self) -> (usize, usize) {
                (
                    self.step_scratch.body_entries.capacity(),
                    self.step_scratch.temp_restores.capacity(),
                )
            }

            /// Step simulation forward by `dt_seconds`, executing live `PhysicsHooks`,
            /// `EventHandler` collectors, and `Area` space overrides with zero steady-state alloc.
            pub fn step(&mut self, dt_seconds: f32) {
                if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
                    return;
                }

                self.integration_parameters.dt = dt_seconds;
                self.last_dt = dt_seconds;
                self.time_elapsed += dt_seconds;

                // 1. Apply Area space overrides using reusable scratch buffers.
                let mut scratch = std::mem::take(&mut self.step_scratch);
                scratch.temp_restores.clear();
                scratch.sorted_areas.clear();
                scratch.body_entries.clear();
                scratch.body_updates.clear();

                if !self.areas.is_empty() {
                    for (&area_id, area) in &self.areas {
                        let aabb = self
                            .colliders
                            .get(area.collider_handle)
                            .map($r::Collider::compute_aabb)
                            .unwrap_or_else($r::Aabb::new_invalid);
                        scratch.sorted_areas.push(SortedArea {
                            area_id,
                            aabb,
                            priority: area.config.priority,
                            collision_mask: area.config.collision_mask,
                        });
                    }
                    scratch.sorted_areas.sort_by(|a, b| {
                        b.priority
                            .cmp(&a.priority)
                            .then_with(|| a.area_id.cmp(&b.area_id))
                    });

                    let mut union_aabb = scratch.sorted_areas[0].aabb;
                    for sa in &scratch.sorted_areas[1..] {
                        $merge_aabb(&mut union_aabb, &sa.aabb);
                    }

                    let wake_on_area_update = self.areas_dirty;
                    for (&node_id, &rb_handle) in &self.node_to_body {
                        let Some(rb) = self.bodies.get(rb_handle) else {
                            continue;
                        };
                        // On dirty ticks (area/body mutation), include sleeping bodies so
                        // newly spawned wind/gravity areas wake them on the next step().
                        if !rb.is_dynamic() || (rb.is_sleeping() && !self.areas_dirty) {
                            continue;
                        }
                        let ch = self.node_to_collider.get(&node_id).copied();
                        let pos = $from_rvec(rb.translation());
                        let (aabb, vol, col_layer) = if let Some(ch_h) = ch
                            && let Some(co) = self.colliders.get(ch_h)
                        {
                            let a = co.compute_aabb();
                            if !union_aabb.intersects(&a) {
                                continue;
                            }
                            let v = self.collider_volumes.get(&ch_h).copied().unwrap_or_else(|| {
                                let raw_vol = co.shape().mass_properties(1.0).mass();
                                let computed = if raw_vol.is_finite() && raw_vol > 1e-6 {
                                    raw_vol
                                } else {
                                    $aabb_vol(&a)
                                };
                                self.collider_volumes.insert(ch_h, computed);
                                computed
                            });
                            (Some(a), v, co.collision_groups().memberships.bits())
                        } else {
                            if !$aabb_contains_pt(&union_aabb, $to_rvec(pos)) {
                                continue;
                            }
                            (None, 0.5, 1)
                        };
                        scratch.body_entries.push(AreaBodyEntry {
                            node_id,
                            rb_handle,
                            body_ch: ch,
                            pos,
                            body_aabb: aabb,
                            vol,
                            mass: rb.mass().max(1e-4),
                            grav_scale: rb.gravity_scale(),
                            linvel: $from_rvec(rb.linvel()),
                            angvel: ($from_angvel)(rb.angvel()),
                            lin_damp: rb.linear_damping(),
                            ang_damp: rb.angular_damping(),
                            col_layer,
                        });
                    }

                    let dispatcher = self.narrow_phase.query_dispatcher();
                    for entry in &scratch.body_entries {
                        scratch.overlapping.clear();
                        for sa in &scratch.sorted_areas {
                            if (sa.collision_mask & entry.col_layer) == 0 {
                                continue;
                            }
                            let Some(area) = self.areas.get(&sa.area_id) else {
                                continue;
                            };
                            let Some(area_co) = self.colliders.get(area.collider_handle) else {
                                continue;
                            };
                            let overlaps = if let Some(bch) = entry.body_ch {
                                if let Some(b_co) = self.colliders.get(bch) {
                                    let b_aabb =
                                        entry.body_aabb.unwrap_or_else(|| b_co.compute_aabb());
                                    if sa.aabb.intersects(&b_aabb) {
                                        if self
                                            .narrow_phase
                                            .intersection_pair(area.collider_handle, bch)
                                            == Some(true)
                                        {
                                            true
                                        } else {
                                            let pos12 =
                                                area_co.position().inv_mul(b_co.position());
                                            dispatcher
                                                .intersection_test(
                                                    &pos12,
                                                    area_co.shape(),
                                                    b_co.shape(),
                                                )
                                                .is_ok_and(|hit| hit.intersecting)
                                        }
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                let pt = $to_rvec(entry.pos);
                                $aabb_contains_pt(&sa.aabb, pt)
                                    && area_co.shape().contains_point(area_co.position(), pt)
                            };
                            if overlaps {
                                scratch.overlapping.push(sa.area_id);
                            }
                        }

                        if scratch.overlapping.is_empty() {
                            continue;
                        }

                        let (base_ld, base_ad) = self
                            .body_base_damping
                            .get(&entry.node_id)
                            .copied()
                            .unwrap_or((entry.lin_damp, entry.ang_damp));
                        let sample = self.evaluate_area_overrides(
                            &scratch.overlapping,
                            entry.pos,
                            base_ld,
                            base_ad,
                            entry.node_id.index as f32,
                        );
                        let override_grav = sample.has_gravity_override
                            && sample.gravity.sub(self.gravity).len_sq() > 1e-12;
                        let mut added_force = <$V as PhysVec>::ZERO;
                        let mut new_lv = entry.linvel;
                        let mut new_av = entry.angvel;

                        if override_grav {
                            added_force = added_force
                                .add(sample.gravity.scale(entry.grav_scale * entry.mass));
                        }
                        if sample.wind_acceleration.len_sq() > 1e-10 {
                            added_force =
                                added_force.add(sample.wind_acceleration.scale(entry.mass));
                        }
                        if let Some(buoy) = sample.buoyancy {
                            let (min_y, max_y) = entry
                                .body_aabb
                                .map_or((entry.pos.y() - 0.5, entry.pos.y() + 0.5), |a| {
                                    (a.mins.y, a.maxs.y)
                                });
                            let submerged_frac = ((buoy.surface_y - min_y)
                                / (max_y - min_y).max(0.05))
                            .clamp(0.0, 1.0);
                            if submerged_frac > 0.0 {
                                let eff_g = if sample.has_gravity_override {
                                    sample.gravity
                                } else {
                                    self.gravity
                                };
                                let g_mag = eff_g.len().max(9.81);
                                let up_dir = eff_g.neg().safe_unit_normal();
                                added_force = added_force.add(up_dir.scale(
                                    buoy.fluid_density * entry.vol * submerged_frac * g_mag,
                                ));
                                let lin_drag = (buoy.linear_drag * submerged_frac * dt_seconds)
                                    .clamp(0.0, 0.95);
                                new_lv =
                                    new_lv.add(buoy.flow_velocity.sub(new_lv).scale(lin_drag));
                                new_av *= (1.0 - buoy.angular_drag * submerged_frac * dt_seconds)
                                    .clamp(0.05, 1.0);
                            }
                        }
                        let damp_override = (sample.has_linear_damp_override
                            || sample.has_angular_damp_override)
                            .then_some((sample.linear_damping, sample.angular_damping))
                            .filter(|&(ld, ad)| ld != entry.lin_damp || ad != entry.ang_damp);

                        if override_grav
                            || added_force.len_sq() > 1e-12
                            || new_lv.sub(entry.linvel).len_sq() > 1e-12
                            || $angvel_changed(new_av, entry.angvel)
                            || damp_override.is_some()
                        {
                            scratch.body_updates.push(AreaBodyUpdate {
                                rb_handle: entry.rb_handle,
                                override_grav,
                                added_force,
                                orig_lv: entry.linvel,
                                new_lv,
                                orig_av: entry.angvel,
                                new_av,
                                orig_ld: entry.lin_damp,
                                orig_ad: entry.ang_damp,
                                damp_override,
                            });
                        }
                    }

                    for u in &scratch.body_updates {
                        if let Some(rb) = self.bodies.get_mut(u.rb_handle) {
                            let mut restore_grav_scale = None;
                            let mut restore_lin_damp = None;
                            let mut restore_ang_damp = None;
                            let mut undo_force = None;

                            if u.override_grav {
                                let gs = rb.gravity_scale();
                                if gs != 0.0 {
                                    rb.set_gravity_scale(0.0, wake_on_area_update);
                                    restore_grav_scale = Some(gs);
                                }
                            }
                            if u.added_force.len_sq() > 1e-12 {
                                let f = $to_rvec(u.added_force);
                                rb.add_force(f, wake_on_area_update);
                                undo_force = Some(-f);
                            }
                            if u.new_lv.sub(u.orig_lv).len_sq() > 1e-12 {
                                rb.set_linvel($to_rvec(u.new_lv), wake_on_area_update);
                            }
                            if $angvel_changed(u.new_av, u.orig_av) {
                                rb.set_angvel(($to_angvel)(u.new_av), wake_on_area_update);
                            }
                            if let Some((ld, ad)) = u.damp_override {
                                if ld != u.orig_ld {
                                    rb.set_linear_damping(ld);
                                    restore_lin_damp = Some(u.orig_ld);
                                }
                                if ad != u.orig_ad {
                                    rb.set_angular_damping(ad);
                                    restore_ang_damp = Some(u.orig_ad);
                                }
                            }
                            if restore_grav_scale.is_some()
                                || restore_lin_damp.is_some()
                                || restore_ang_damp.is_some()
                                || undo_force.is_some()
                            {
                                scratch.temp_restores.push(AreaTempRestore {
                                    rb_handle: u.rb_handle,
                                    restore_grav_scale,
                                    restore_lin_damp,
                                    restore_ang_damp,
                                    undo_force,
                                });
                            }
                        }
                    }
                }

                // 2. Step Rapier physics pipeline reusing event Vecs directly (zero steady-state event alloc).
                let physics_hooks = $Hooks {
                    one_way_colliders: &self.one_way_colliders,
                    separation_ray_colliders: &self.separation_ray_colliders,
                    collider_to_node: &self.collider_to_node,
                    collision_exceptions: &self.collision_exceptions,
                };
                let event_handler = $Collector::new(
                    &self.collider_to_node,
                    &self.area_colliders,
                    std::mem::take(&mut self.contact_events),
                    std::mem::take(&mut self.area_events),
                );

                self.physics_pipeline.step(
                    $to_rvec(self.gravity),
                    &self.integration_parameters,
                    &mut self.island_manager,
                    &mut self.broad_phase,
                    &mut self.narrow_phase,
                    &mut self.bodies,
                    &mut self.colliders,
                    &mut self.impulse_joints,
                    &mut self.multibody_joints,
                    &mut self.soft_bodies,
                    &mut self.ccd_solver,
                    &physics_hooks,
                    &event_handler,
                );

                // 3. Restore only modified gravity_scale, damping, and subtract temporary Area forces.
                for r in &scratch.temp_restores {
                    if let Some(rb) = self.bodies.get_mut(r.rb_handle) {
                        if let Some(gs) = r.restore_grav_scale {
                            rb.set_gravity_scale(gs, false);
                        }
                        if let Some(ld) = r.restore_lin_damp {
                            rb.set_linear_damping(ld);
                        }
                        if let Some(ad) = r.restore_ang_damp {
                            rb.set_angular_damping(ad);
                        }
                        if let Some(f) = r.undo_force {
                            rb.add_force(f, false);
                        }
                    }
                }
                self.areas_dirty = false;
                self.step_scratch = scratch;

                // 4. Restore collected contact & area lifecycle event buffers in-place.
                let (contacts, areas) = event_handler.into_events();
                self.contact_events = contacts;
                self.area_events = areas;

                // 5. Track kinematic pose deltas for moving-platform velocity queries.
                self.update_kinematic_frame_velocities(dt_seconds);
            }

            fn evaluate_area_overrides(
                &self,
                sorted_area_ids: &[NodeId],
                world_pos: $V,
                base_ld: f32,
                base_ad: f32,
                phase_seed: f32,
            ) -> $Sample {
                let mut total_gravity = <$V as PhysVec>::ZERO;
                let (mut gravity_done, mut has_gravity_override) = (false, false);
                let mut total_ld = 0.0_f32;
                let (mut ld_done, mut has_ld_override) = (false, false);
                let mut total_ad = 0.0_f32;
                let (mut ad_done, mut has_ad_override) = (false, false);
                let mut wind_acc = <$V as PhysVec>::ZERO;
                let mut buoyancy: Option<$Buoy> = None;

                for area_id in sorted_area_ids {
                    let Some(area) = self.areas.get(area_id) else {
                        continue;
                    };
                    let cfg = &area.config;
                    let area_pose = self
                        .colliders
                        .get(area.collider_handle)
                        .map(|c| *c.position())
                        .unwrap_or($r::Pose::IDENTITY);
                    let area_origin = $from_rvec(area_pose.translation);

                    if !gravity_done && cfg.gravity_space_override != SpaceOverrideMode::Disabled {
                        let area_g = if cfg.gravity_point {
                            let center_w = $rotate_area_pt(&area_pose, cfg.gravity_point_center);
                            point_gravity_vec(
                                center_w,
                                world_pos,
                                cfg.gravity,
                                cfg.gravity_point_unit_distance,
                            )
                        } else {
                            $safe_unit(cfg.gravity_direction).scale(cfg.gravity)
                        };
                        apply_space_override_vec(
                            cfg.gravity_space_override,
                            area_g,
                            &mut total_gravity,
                            &mut gravity_done,
                            &mut has_gravity_override,
                        );
                    }
                    apply_space_override_f32(
                        cfg.linear_damp_space_override,
                        cfg.linear_damp,
                        &mut total_ld,
                        &mut ld_done,
                        &mut has_ld_override,
                    );
                    apply_space_override_f32(
                        cfg.angular_damp_space_override,
                        cfg.angular_damp,
                        &mut total_ad,
                        &mut ad_done,
                        &mut has_ad_override,
                    );

                    if let Some(wind) = cfg.wind {
                        wind_acc = wind_acc.add(eval_wind_accel(
                            wind.direction,
                            [
                                wind.force_magnitude,
                                wind.attenuation_factor,
                                wind.turbulence_amplitude,
                                wind.turbulence_frequency,
                            ],
                            world_pos,
                            area_origin,
                            self.time_elapsed,
                            phase_seed,
                        ));
                    }
                    if buoyancy.is_none() && cfg.buoyancy.is_some() {
                        buoyancy = cfg.buoyancy;
                    }
                }

                if !gravity_done {
                    total_gravity = total_gravity.add(self.gravity);
                }
                if !ld_done {
                    total_ld += base_ld;
                }
                if !ad_done {
                    total_ad += base_ad;
                }

                $Sample {
                    gravity: if has_gravity_override {
                        total_gravity
                    } else {
                        self.gravity
                    },
                    has_gravity_override,
                    linear_damping: if has_ld_override {
                        total_ld.max(0.0)
                    } else {
                        base_ld
                    },
                    has_linear_damp_override: has_ld_override,
                    angular_damping: if has_ad_override {
                        total_ad.max(0.0)
                    } else {
                        base_ad
                    },
                    has_angular_damp_override: has_ad_override,
                    wind_acceleration: wind_acc,
                    buoyancy,
                }
            }

            /// Attach a collider to a body.
            pub fn add_collider(
                &mut self,
                body_id: NodeId,
                shape: $Shape,
                restitution: f32,
                friction: f32,
                collision_layer: u32,
                collision_mask: u32,
            ) -> Option<$r::ColliderHandle> {
                let body_handle = *self.node_to_body.get(&body_id)?;
                let rays = shape.extract_separation_rays();

                let (shared_shape, local_translation) = match &shape {
                    $Shape::$WbVariant { normal, d } => {
                        let n = $safe_unit(*normal);
                        let plane_d = if d.is_finite() { *d } else { 0.0 };
                        (
                            $r::SharedShape::halfspace($to_rvec(n)),
                            $to_rvec(n.scale(plane_d)),
                        )
                    }
                    _ => (shape.to_shared_shape(), $r::Vector::ZERO),
                };

                let groups = $r::InteractionGroups::none()
                    .with_memberships($r::Group::from_bits_truncate(collision_layer))
                    .with_filter($r::Group::from_bits_truncate(collision_mask));

                let mut active_hooks = $r::ActiveHooks::empty();
                if !rays.is_empty() {
                    active_hooks |= $r::ActiveHooks::MODIFY_SOLVER_CONTACTS;
                }
                if self
                    .collision_exceptions
                    .iter()
                    .any(|&(a, b)| a == body_id || b == body_id)
                {
                    active_hooks |= $r::ActiveHooks::FILTER_CONTACT_PAIRS;
                }

                let mut builder = $r::ColliderBuilder::new(shared_shape)
                    .restitution(restitution)
                    .friction(friction)
                    .collision_groups(groups)
                    .active_events($r::ActiveEvents::COLLISION_EVENTS)
                    .active_hooks(active_hooks);

                if local_translation.length_squared() > 1e-12 {
                    builder = builder.translation(local_translation);
                }

                let collider_handle = self.colliders.insert_with_parent(
                    builder.build(),
                    body_handle,
                    &mut self.bodies,
                );
                // Rapier adds the body's own mass to its colliders' only at the next step, but areas
                // turn wind and gravity into forces before that.
                self.bodies[body_handle].recompute_mass_properties_from_colliders(&self.colliders);
                let aabb = self.colliders[collider_handle].compute_aabb();
                let raw_vol = self.colliders[collider_handle]
                    .shape()
                    .mass_properties(1.0)
                    .mass();
                let vol = if raw_vol.is_finite() && raw_vol > 1e-6 {
                    raw_vol
                } else {
                    $aabb_vol(&aabb)
                };
                self.collider_volumes.insert(collider_handle, vol);
                self.broad_phase
                    .set_aabb(&self.integration_parameters, collider_handle, aabb);

                if !self.areas.is_empty() {
                    self.areas_dirty = true;
                }

                if let Some(first_ray) = rays.first().copied() {
                    self.separation_ray_colliders
                        .insert(collider_handle, first_ray);
                }
                // `node_to_collider` tracks the latest/primary collider for `body_id`. If overwritten,
                // evict the stale handle from `collider_volumes` (multi-collider bodies remain safe
                // via the cold cache-miss fallback in `step`).
                if let Some(prev_ch) = self.node_to_collider.insert(body_id, collider_handle)
                    && prev_ch != collider_handle
                {
                    self.collider_volumes.remove(&prev_ch);
                }
                self.collider_to_node.insert(collider_handle, body_id);
                Some(collider_handle)
            }

            /// Register a live sensor & space-override Area volume in this space.
            pub fn $add_area(
                &mut self,
                area_id: NodeId,
                position: $V,
                rotation: $Rot,
                shape: $Shape,
                config: $AreaCfg,
            ) -> $r::ColliderHandle {
                if self.areas.contains_key(&area_id) {
                    self.$remove_area(area_id);
                }
                let body_handle = self.bodies.insert(
                    $r::RigidBodyBuilder::kinematic_position_based()
                        .pose($to_pose(position, rotation))
                        .build(),
                );
                let groups = $r::InteractionGroups::none()
                    .with_memberships($r::Group::from_bits_truncate(config.collision_layer))
                    .with_filter($r::Group::from_bits_truncate(config.collision_mask));
                let active_events = if config.monitoring {
                    $r::ActiveEvents::COLLISION_EVENTS
                } else {
                    $r::ActiveEvents::empty()
                };
                let collider = $r::ColliderBuilder::new(shape.to_shared_shape())
                    .sensor(true)
                    .collision_groups(groups)
                    .active_events(active_events)
                    .active_collision_types(
                        $r::ActiveCollisionTypes::default()
                            | $r::ActiveCollisionTypes::KINEMATIC_FIXED
                            | $r::ActiveCollisionTypes::KINEMATIC_KINEMATIC,
                    )
                    .build();
                let collider_handle =
                    self.colliders
                        .insert_with_parent(collider, body_handle, &mut self.bodies);
                let aabb = self.colliders[collider_handle].compute_aabb();
                self.broad_phase
                    .set_aabb(&self.integration_parameters, collider_handle, aabb);
                self.areas_dirty = true;
                self.area_colliders.insert(collider_handle, area_id);
                self.areas.insert(
                    area_id,
                    $RegArea {
                        id: area_id,
                        body_handle,
                        collider_handle,
                        config,
                    },
                );
                collider_handle
            }

            /// Remove a registered Area volume from this space.
            pub fn $remove_area(&mut self, area_id: NodeId) -> bool {
                let Some(area) = self.areas.remove(&area_id) else {
                    return false;
                };
                self.areas_dirty = true;
                self.area_colliders.remove(&area.collider_handle);
                self.colliders.remove(
                    area.collider_handle,
                    &mut self.island_manager,
                    &mut self.bodies,
                    &mut self.soft_bodies,
                    true,
                );
                self.bodies.remove(
                    area.body_handle,
                    &mut self.island_manager,
                    &mut self.colliders,
                    &mut self.impulse_joints,
                    &mut self.multibody_joints,
                    &mut self.soft_bodies,
                    true,
                );
                true
            }

            /// Disable one-way collision on a body's collider.
            pub fn clear_one_way_collision(&mut self, body_id: NodeId) {
                if let Some(&ch) = self.node_to_collider.get(&body_id) {
                    self.one_way_colliders.remove(&ch);
                }
            }

            /// Remove a previously registered collision exception pair.
            pub fn remove_collision_exception(&mut self, body_a: NodeId, body_b: NodeId) {
                self.collision_exceptions
                    .remove(&canonical_node_pair(body_a, body_b));
            }

            /// Remove a rigid body and its attached colliders by ID.
            pub fn remove_rigid_body(&mut self, id: NodeId) -> Option<$r::RigidBodyHandle> {
                let handle = self.node_to_body.remove(&id)?;
                self.body_to_node.remove(&handle);
                self.body_masses.remove(&id);
                self.body_base_damping.remove(&id);
                self.prev_body_poses.remove(&id);
                self.kinematic_frame_velocities.remove(&id);
                if !self.kinematic_handles.is_empty() {
                    self.kinematic_handles.retain(|&(nid, _)| nid != id);
                }
                self.collision_exceptions
                    .retain(|&(a, b)| a != id && b != id);

                let (inline, n, overflow) = self
                    .bodies
                    .get(handle)
                    .map(|rb| collect_body_colliders(rb.colliders(), $r::ColliderHandle::invalid()))
                    .unwrap_or(([$r::ColliderHandle::invalid(); 8], 0, Vec::new()));
                let slice: &[$r::ColliderHandle] = if overflow.is_empty() {
                    &inline[..n]
                } else {
                    &overflow
                };
                for &ch in slice {
                    self.one_way_colliders.remove(&ch);
                    self.separation_ray_colliders.remove(&ch);
                    self.collider_volumes.remove(&ch);
                    if let Some(nid) = self.collider_to_node.remove(&ch) {
                        self.node_to_collider.remove(&nid);
                    }
                    self.colliders.remove(
                        ch,
                        &mut self.island_manager,
                        &mut self.bodies,
                        &mut self.soft_bodies,
                        true,
                    );
                }

                self.bodies.remove(
                    handle,
                    &mut self.island_manager,
                    &mut self.colliders,
                    &mut self.impulse_joints,
                    &mut self.multibody_joints,
                    &mut self.soft_bodies,
                    true,
                );
                Some(handle)
            }

            #[inline]
            fn sync_body_aabbs(&mut self, handle: $r::RigidBodyHandle) {
                let (inline, n, overflow) = self
                    .bodies
                    .get(handle)
                    .map(|rb| collect_body_colliders(rb.colliders(), $r::ColliderHandle::invalid()))
                    .unwrap_or(([$r::ColliderHandle::invalid(); 8], 0, Vec::new()));
                let slice: &[$r::ColliderHandle] = if overflow.is_empty() {
                    &inline[..n]
                } else {
                    &overflow
                };
                for &ch in slice {
                    if let Some(co) = self.colliders.get(ch) {
                        let aabb = co.compute_aabb();
                        self.broad_phase
                            .set_aabb(&self.integration_parameters, ch, aabb);
                    }
                }
            }

            /// Attach a one-way platform collider to a body.
            #[allow(clippy::too_many_arguments)]
            pub fn add_one_way_collider(
                &mut self,
                body_id: NodeId,
                shape: $Shape,
                restitution: f32,
                friction: f32,
                collision_layer: u32,
                collision_mask: u32,
                one_way: $OneWay,
            ) -> Option<$r::ColliderHandle> {
                let ch = self.add_collider(
                    body_id,
                    shape,
                    restitution,
                    friction,
                    collision_layer,
                    collision_mask,
                )?;
                if let Some(co) = self.colliders.get_mut(ch) {
                    co.set_active_hooks(
                        co.active_hooks() | $r::ActiveHooks::MODIFY_SOLVER_CONTACTS,
                    );
                    self.one_way_colliders.insert(ch, one_way);
                }
                Some(ch)
            }

            /// Configure one-way collision rules on an existing body's collider.
            pub fn set_one_way_collision(&mut self, body_id: NodeId, one_way: $OneWay) -> bool {
                if let Some(&ch) = self.node_to_collider.get(&body_id)
                    && let Some(co) = self.colliders.get_mut(ch)
                {
                    co.set_active_hooks(
                        co.active_hooks() | $r::ActiveHooks::MODIFY_SOLVER_CONTACTS,
                    );
                    self.one_way_colliders.insert(ch, one_way);
                    return true;
                }
                false
            }

            /// Register a collision exception pair between two bodies.
            pub fn add_collision_exception(&mut self, body_a: NodeId, body_b: NodeId) {
                if body_a == body_b {
                    return;
                }
                self.collision_exceptions
                    .insert(canonical_node_pair(body_a, body_b));
                for nid in [body_a, body_b] {
                    if let Some(&ch) = self.node_to_collider.get(&nid)
                        && let Some(co) = self.colliders.get_mut(ch)
                    {
                        co.set_active_hooks(
                            co.active_hooks() | $r::ActiveHooks::FILTER_CONTACT_PAIRS,
                        );
                    }
                }
            }

            /// Check whether two bodies have a registered collision exception.
            #[must_use]
            pub fn has_collision_exception(&self, body_a: NodeId, body_b: NodeId) -> bool {
                self.collision_exceptions
                    .contains(&canonical_node_pair(body_a, body_b))
            }

            /// Drain all accumulated contact lifecycle events since the last drain.
            pub fn drain_contact_events(&mut self) -> Vec<$ContactEvent> {
                std::mem::take(&mut self.contact_events)
            }

            /// Inspect accumulated contact lifecycle events without draining.
            #[must_use]
            pub fn contact_events(&self) -> &[$ContactEvent] {
                &self.contact_events
            }

            /// Drain all accumulated [`AreaEvent`] records since the last drain.
            pub fn drain_area_events(&mut self) -> Vec<AreaEvent> {
                std::mem::take(&mut self.area_events)
            }

            /// Inspect accumulated [`AreaEvent`] records without draining.
            #[must_use]
            pub fn area_events(&self) -> &[AreaEvent] {
                &self.area_events
            }

            /// Wake up a body from island sleep.
            pub fn wake_up(&mut self, id: NodeId) {
                if let Some(rb) = self
                    .node_to_body
                    .get(&id)
                    .and_then(|&h| self.bodies.get_mut(h))
                {
                    rb.wake_up(true);
                }
            }

            /// Check if a body is currently sleeping.
            #[must_use]
            pub fn is_sleeping(&self, id: NodeId) -> bool {
                self.node_to_body
                    .get(&id)
                    .and_then(|&h| self.bodies.get(h))
                    .is_some_and($r::RigidBody::is_sleeping)
            }
        }
    };
}

macro_rules! impl_direct_space_state {
    (
        State: $State:ident,
        r: $r:ident,
        rcrate: $rcrate:ident,
        V: $V:ty,
        PointHit: $PointHit:ident,
        ShapeHit: $ShapeHit:ident,
        to_rvec: $to_rvec:path,
        from_rvec: $from_rvec:path,
        to_vec3: $to_vec3:expr
    ) => {
        impl $State<'_> {
            /// Cast a ray from `from` to `to`, filtering by `collision_mask` and excluding bodies in `exclude`.
            #[must_use]
            pub fn intersect_ray(
                &self,
                from: $V,
                to: $V,
                collision_mask: u32,
                exclude: &[NodeId],
            ) -> Option<RayHit3D> {
                let dir = to.sub(from);
                let max_toi = dir.len();
                if max_toi <= 1e-6 || !max_toi.is_finite() {
                    return None;
                }
                let unit_dir = dir.scale(1.0 / max_toi);
                let ray = $r::Ray::new($to_rvec(from), $to_rvec(unit_dir));
                let groups = $r::InteractionGroups::all()
                    .with_filter($r::Group::from_bits_truncate(collision_mask));
                let predicate = |ch: $r::ColliderHandle, _co: &$r::Collider| -> bool {
                    !self
                        .space
                        .collider_to_node
                        .get(&ch)
                        .is_some_and(|bid| exclude.contains(bid))
                };
                let query = self.space.broad_phase.as_query_pipeline(
                    self.space.narrow_phase.query_dispatcher(),
                    &self.space.bodies,
                    &self.space.colliders,
                    $r::QueryFilter::default()
                        .exclude_sensors()
                        .groups(groups)
                        .predicate(&predicate),
                );
                let (ch, inter) = query.cast_ray_and_get_normal(&ray, max_toi, true)?;
                let hit_pt = from.add(unit_dir.scale(inter.time_of_impact));
                Some(RayHit3D {
                    body_id: self.space.collider_to_node.get(&ch).copied(),
                    point: ($to_vec3)(hit_pt),
                    normal: ($to_vec3)($from_rvec(inter.normal)),
                    distance: inter.time_of_impact,
                })
            }

            /// Check all colliders intersecting a point.
            #[must_use]
            pub fn intersect_point(
                &self,
                point: $V,
                collision_mask: u32,
                exclude: &[NodeId],
            ) -> Vec<$PointHit> {
                let groups = $r::InteractionGroups::all()
                    .with_filter($r::Group::from_bits_truncate(collision_mask));
                let query = self.space.broad_phase.as_query_pipeline(
                    self.space.narrow_phase.query_dispatcher(),
                    &self.space.bodies,
                    &self.space.colliders,
                    $r::QueryFilter::default().groups(groups),
                );
                let mut hits = Vec::new();
                for (ch, _co) in query.intersect_point($to_rvec(point)) {
                    let body_id = self.space.collider_to_node.get(&ch).copied();
                    if body_id.is_some_and(|bid| exclude.contains(&bid)) {
                        continue;
                    }
                    hits.push($PointHit {
                        body_id,
                        collider_handle: ch,
                        point,
                    });
                }
                hits
            }

            /// Sweep any borrowed `Shape` along a motion vector with zero heap allocation.
            #[must_use]
            pub fn cast_shape_ref(
                &self,
                shape: &dyn $r::Shape,
                from: $V,
                to: $V,
                collision_mask: u32,
                exclude: &[NodeId],
            ) -> Option<$ShapeHit> {
                let dir = to.sub(from);
                let max_toi = dir.len();
                if max_toi <= 1e-6 || !max_toi.is_finite() {
                    return None;
                }
                let shape_pos = $r::Pose::from_translation($to_rvec(from));
                let groups = $r::InteractionGroups::all()
                    .with_filter($r::Group::from_bits_truncate(collision_mask));
                let predicate = |ch: $r::ColliderHandle, _co: &$r::Collider| -> bool {
                    !self
                        .space
                        .collider_to_node
                        .get(&ch)
                        .is_some_and(|bid| exclude.contains(bid))
                };
                let query = self.space.broad_phase.as_query_pipeline(
                    self.space.narrow_phase.query_dispatcher(),
                    &self.space.bodies,
                    &self.space.colliders,
                    $r::QueryFilter::default()
                        .exclude_sensors()
                        .groups(groups)
                        .predicate(&predicate),
                );
                let opt = $rcrate::parry::query::ShapeCastOptions {
                    max_time_of_impact: 1.0,
                    stop_at_penetration: false,
                    ..Default::default()
                };
                let (ch, hit) = query.cast_shape(&shape_pos, $to_rvec(dir), shape, opt)?;
                Some($ShapeHit {
                    body_id: self.space.collider_to_node.get(&ch).copied(),
                    collider_handle: ch,
                    point: $from_rvec(hit.witness1),
                    normal: $from_rvec(hit.normal1),
                    distance: max_toi * hit.time_of_impact,
                    time_of_impact: hit.time_of_impact,
                })
            }

            /// Sweep / shape-cast a shape along a motion vector.
            #[must_use]
            pub fn cast_shape(
                &self,
                shape: &$r::SharedShape,
                from: $V,
                to: $V,
                collision_mask: u32,
                exclude: &[NodeId],
            ) -> Option<$ShapeHit> {
                self.cast_shape_ref(shape.as_ref(), from, to, collision_mask, exclude)
            }

            /// Godot 4 `cast_motion`: returns safe and unsafe motion fractions `[0.0..1.0]`.
            #[must_use]
            pub fn cast_motion(
                &self,
                shape: &$r::SharedShape,
                from: $V,
                motion: $V,
                collision_mask: u32,
                exclude: &[NodeId],
            ) -> (f32, f32) {
                if motion.len_sq() <= 1e-8 || !motion.is_finite() {
                    return (1.0, 1.0);
                }
                if let Some(hit) =
                    self.cast_shape(shape, from, from.add(motion), collision_mask, exclude)
                {
                    let unsafe_frac = hit.time_of_impact.clamp(0.0, 1.0);
                    ((unsafe_frac - 0.001).max(0.0), unsafe_frac)
                } else {
                    (1.0, 1.0)
                }
            }
        }
    };
}

/// Production 3D physics world space backed by `rapier3d 0.36.1`.
pub struct RapierSpace3D {
    pub gravity: Vec3,
    pub integration_parameters: r3d::IntegrationParameters,
    pub physics_pipeline: r3d::PhysicsPipeline,
    pub island_manager: r3d::IslandManager,
    pub broad_phase: r3d::BroadPhaseBvh,
    pub narrow_phase: r3d::NarrowPhase,
    pub bodies: r3d::RigidBodySet,
    pub colliders: r3d::ColliderSet,
    pub impulse_joints: r3d::ImpulseJointSet,
    pub multibody_joints: r3d::MultibodyJointSet,
    pub soft_bodies: r3d::SoftBodySet,
    pub ccd_solver: r3d::CCDSolver,
    pub node_to_body: BTreeMap<NodeId, r3d::RigidBodyHandle>,
    pub body_to_node: HashMap<r3d::RigidBodyHandle, NodeId>,
    pub node_to_collider: BTreeMap<NodeId, r3d::ColliderHandle>,
    pub collider_to_node: HashMap<r3d::ColliderHandle, NodeId>,
    pub body_masses: HashMap<NodeId, f32>,
    pub time_elapsed: f32,
    pub one_way_colliders: HashMap<r3d::ColliderHandle, OneWayCollisionConfig3D>,
    pub separation_ray_colliders: HashMap<r3d::ColliderHandle, SeparationRaySpec3D>,
    pub collision_exceptions: BTreeSet<(NodeId, NodeId)>,
    pub areas: BTreeMap<NodeId, RegisteredArea3D>,
    pub area_colliders: HashMap<r3d::ColliderHandle, NodeId>,
    pub contact_events: Vec<PhysicsContactEvent3D>,
    pub area_events: Vec<AreaEvent>,
    pub body_base_damping: HashMap<NodeId, (f32, f32)>,
    pub last_dt: f32,
    prev_body_poses: HashMap<NodeId, (Vec3, Quat)>,
    kinematic_frame_velocities: HashMap<NodeId, (Vec3, Vec3)>,
    collider_volumes: HashMap<r3d::ColliderHandle, f32>,
    kinematic_handles: Vec<(NodeId, r3d::RigidBodyHandle)>,
    areas_dirty: bool,
    step_scratch: StepScratch3D,
    pub(crate) char_scratch: CharacterScratch,
    pub(crate) soft_body_scratch: SoftBodyScratch,
}

impl_rapier_space_shared!(
    space: RapierSpace3D,
    r: r3d,
    V: Vec3,
    Rot: Quat,
    ContactEvent: PhysicsContactEvent3D,
    OneWay: OneWayCollisionConfig3D,
    Shape: ShapeConfig3D,
    WbVariant: WorldBoundaryPlane,
    AreaCfg: Area3DOverrideConfig,
    RegArea: RegisteredArea3D,
    Sample: SpaceEnvironmentSample3D,
    Buoy: AreaBuoyancyZone3D,
    Hooks: RapierPhysicsHooks3D,
    Collector: RapierEventCollector3D,
    add_area: add_area_3d,
    remove_area: remove_area_3d,
    to_rvec: to_rvec3,
    from_rvec: from_rvec3,
    to_angvel: to_rvec3,
    from_angvel: from_rvec3,
    angvel_changed: angvel_changed_3d,
    aabb_vol: aabb_vol_3d,
    merge_aabb: merge_aabb_3d,
    aabb_contains_pt: aabb_contains_pt_3d,
    to_pose: to_rapier_pose_3d,
    rotate_area_pt: rotate_area_pt_3d,
    safe_unit: safe_unit_normal_3d
);

impl RapierSpace3D {
    /// Construct a new empty 3D space with default Earth gravity (-9.81 on Y).
    #[must_use]
    pub fn new() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            integration_parameters: r3d::IntegrationParameters::default(),
            physics_pipeline: r3d::PhysicsPipeline::new(),
            island_manager: r3d::IslandManager::new(),
            broad_phase: r3d::BroadPhaseBvh::new(),
            narrow_phase: r3d::NarrowPhase::new(),
            bodies: r3d::RigidBodySet::new(),
            colliders: r3d::ColliderSet::new(),
            impulse_joints: r3d::ImpulseJointSet::new(),
            multibody_joints: r3d::MultibodyJointSet::new(),
            soft_bodies: r3d::SoftBodySet::new(),
            ccd_solver: r3d::CCDSolver::new(),
            node_to_body: BTreeMap::new(),
            body_to_node: HashMap::new(),
            node_to_collider: BTreeMap::new(),
            collider_to_node: HashMap::new(),
            body_masses: HashMap::new(),
            time_elapsed: 0.0,
            one_way_colliders: HashMap::new(),
            separation_ray_colliders: HashMap::new(),
            collision_exceptions: BTreeSet::new(),
            areas: BTreeMap::new(),
            area_colliders: HashMap::new(),
            contact_events: Vec::new(),
            area_events: Vec::new(),
            body_base_damping: HashMap::new(),
            last_dt: 1.0 / 60.0,
            prev_body_poses: HashMap::new(),
            kinematic_frame_velocities: HashMap::new(),
            collider_volumes: HashMap::new(),
            kinematic_handles: Vec::new(),
            areas_dirty: false,
            step_scratch: StepScratch3D::default(),
            char_scratch: CharacterScratch::default(),
            soft_body_scratch: SoftBodyScratch::default(),
        }
    }

    /// Inspect steady-state backing capacities `(step_entries, step_restores, soft_body_aero)` for verification.
    #[must_use]
    pub fn scratch_capacities(&self) -> (usize, usize, usize) {
        (
            self.step_scratch.body_entries.capacity(),
            self.step_scratch.temp_restores.capacity(),
            self.soft_body_scratch.aero_acc.capacity(),
        )
    }

    /// Construct a space with customized gravity.
    #[must_use]
    pub fn with_gravity(gravity: Vec3) -> Self {
        let mut s = Self::new();
        s.gravity = gravity;
        s
    }

    /// Opt-in CCD stepping for fast spheres against translating kinematic colliders.
    ///
    /// Rapier 0.36's `target_collider_pose` (dynamics/ccd/sweeps.rs) holds a
    /// kinematic target at its end pose during a sweep. A thin panel can then
    /// overtake a resting contact before the next sweep. Limit its translation
    /// to half the smallest sphere radius per solve, leaving margin for contact
    /// slop. Returns the number of physics steps, including one for fixed scenes.
    ///
    /// Supply the smallest participating radius in world units, enable CCD on
    /// each fast body and configure appropriate contact stiffness and speed
    /// limits. This bounds target travel, not solver error or dynamic pairs.
    /// Unsupported motion and budgets over 64 steps fail before advancing time.
    pub fn step_with_kinematic_ccd(
        &mut self,
        dt_seconds: f32,
        min_radius: f32,
    ) -> Result<usize, &'static str> {
        if !(dt_seconds.is_finite()
            && dt_seconds > 0.0
            && min_radius.is_finite()
            && min_radius > 0.0)
        {
            return Err("CCD timestep and radius must be positive and finite");
        }
        if self.integration_parameters.max_ccd_substeps == 0 {
            return Err("CCD is disabled for this space");
        }
        let mut max_speed = 0.0_f32;
        for (_, body) in self.bodies.iter() {
            if !body.is_kinematic() {
                continue;
            }
            if body.body_type() != r3d::RigidBodyType::KinematicVelocityBased
                || body.angvel() != r3d::Vector::ZERO
            {
                return Err("CCD target must be velocity-based and non-rotating");
            }
            let speed = body.linvel().length();
            if !speed.is_finite() {
                return Err("non-finite kinematic target speed");
            }
            max_speed = max_speed.max(speed);
        }
        let steps = (max_speed * dt_seconds / min_radius * 2.0).ceil().max(1.0);
        if steps > 64.0 || dt_seconds / steps == 0.0 {
            return Err("kinematic CCD step budget exceeded");
        }
        for _ in 0..steps as usize {
            self.step(dt_seconds / steps);
        }
        Ok(steps as usize)
    }

    fn update_kinematic_frame_velocities(&mut self, dt_seconds: f32) {
        if self.kinematic_handles.is_empty() {
            return;
        }
        for &(node_id, rb_handle) in &self.kinematic_handles {
            if let Some(rb) = self.bodies.get(rb_handle)
                && rb.is_kinematic()
            {
                let curr_pos = from_rvec3(rb.translation());
                let r = rb.rotation();
                let curr_rot = Quat::from_xyzw(r.x, r.y, r.z, r.w).normalize();
                if let Some(&(prev_pos, prev_rot)) = self.prev_body_poses.get(&node_id) {
                    let lin = (curr_pos - prev_pos) / dt_seconds;
                    let (axis, angle) = (curr_rot * prev_rot.conjugate())
                        .normalize()
                        .to_axis_angle();
                    let signed_angle = if angle > std::f32::consts::PI {
                        angle - std::f32::consts::TAU
                    } else {
                        angle
                    };
                    let ang = if axis.is_finite() && signed_angle.abs() > 1e-6 {
                        axis * (signed_angle / dt_seconds)
                    } else {
                        Vec3::ZERO
                    };
                    self.kinematic_frame_velocities.insert(node_id, (lin, ang));
                }
                self.prev_body_poses.insert(node_id, (curr_pos, curr_rot));
            }
        }
    }

    /// Sample effective `Area3D` gravity, damping, wind, and buoyancy at an arbitrary world point.
    /// Zero heap allocations when <= 16 overlapping areas match `world_pos`.
    #[must_use]
    pub fn sample_environment_at(
        &self,
        world_pos: Vec3,
        collision_mask: u32,
        base_lin_damp: f32,
        base_ang_damp: f32,
    ) -> SpaceEnvironmentSample3D {
        let default_sample = SpaceEnvironmentSample3D {
            gravity: self.gravity,
            has_gravity_override: false,
            linear_damping: base_lin_damp,
            has_linear_damp_override: false,
            angular_damping: base_ang_damp,
            has_angular_damp_override: false,
            wind_acceleration: Vec3::ZERO,
            buoyancy: None,
        };
        if self.areas.is_empty() {
            return default_sample;
        }

        let pt = r3d::Vector::new(world_pos.x, world_pos.y, world_pos.z);
        let sentinel = NodeId::new(1, 1).expect("non-zero sentinel");
        let mut stack_ids = [sentinel; 16];
        let mut stack_len = 0usize;
        let mut overflow: Vec<NodeId> = Vec::new();

        for (&area_id, area) in &self.areas {
            if (area.config.collision_mask & collision_mask) == 0 {
                continue;
            }
            if !self
                .colliders
                .get(area.collider_handle)
                .is_some_and(|co| co.shape().contains_point(co.position(), pt))
            {
                continue;
            }
            if overflow.is_empty() && stack_len < stack_ids.len() {
                stack_ids[stack_len] = area_id;
                stack_len += 1;
            } else {
                if overflow.is_empty() {
                    overflow.extend_from_slice(&stack_ids[..stack_len]);
                }
                overflow.push(area_id);
            }
        }

        let ids_slice: &mut [NodeId] = if overflow.is_empty() {
            if stack_len == 0 {
                return default_sample;
            }
            &mut stack_ids[..stack_len]
        } else {
            &mut overflow
        };

        ids_slice.sort_by(|a, b| {
            let pa = self.areas.get(a).map_or(0, |x| x.config.priority);
            let pb = self.areas.get(b).map_or(0, |x| x.config.priority);
            pb.cmp(&pa).then_with(|| a.cmp(b))
        });
        self.evaluate_area_overrides(ids_slice, world_pos, base_lin_damp, base_ang_damp, 0.0)
    }

    /// Add a rigid body to the simulation space.
    pub fn add_rigid_body(
        &mut self,
        id: NodeId,
        config: &RigidBodyConfig3D,
    ) -> r3d::RigidBodyHandle {
        if self.node_to_body.contains_key(&id) {
            self.remove_rigid_body(id);
        }

        let mut builder = match config.body_type {
            BodyType::Dynamic => r3d::RigidBodyBuilder::dynamic(),
            BodyType::KinematicPositionBased => r3d::RigidBodyBuilder::kinematic_position_based(),
            BodyType::KinematicVelocityBased => r3d::RigidBodyBuilder::kinematic_velocity_based(),
            BodyType::Fixed => r3d::RigidBodyBuilder::fixed(),
        };

        let trans = r3d::Vector::new(config.position.x, config.position.y, config.position.z);
        let rot = r3d::Rot3::from_xyzw(
            config.rotation.x,
            config.rotation.y,
            config.rotation.z,
            config.rotation.w,
        );

        builder = builder
            .pose(r3d::Pose::from_parts(trans, rot))
            .linvel(r3d::Vector::new(
                config.linear_velocity.x,
                config.linear_velocity.y,
                config.linear_velocity.z,
            ))
            .angvel(r3d::Vector::new(
                config.angular_velocity.x,
                config.angular_velocity.y,
                config.angular_velocity.z,
            ))
            .gravity_scale(config.gravity_scale)
            .linear_damping(config.linear_damping)
            .angular_damping(config.angular_damping)
            .ccd_enabled(config.ccd_enabled)
            .can_sleep(config.can_sleep);

        if config.mass > 0.0 && config.body_type == BodyType::Dynamic {
            builder = builder.additional_mass(config.mass);
        }

        if config.sleeping {
            builder = builder.sleeping(true);
        }

        let handle = self.bodies.insert(builder);
        self.bodies[handle].recompute_mass_properties_from_colliders(&self.colliders);
        self.node_to_body.insert(id, handle);
        self.body_to_node.insert(handle, id);
        self.body_masses.insert(id, config.mass);
        self.body_base_damping
            .insert(id, (config.linear_damping, config.angular_damping));
        self.prev_body_poses
            .insert(id, (config.position, config.rotation.normalize()));
        match config.body_type {
            BodyType::KinematicPositionBased | BodyType::KinematicVelocityBased => {
                self.kinematic_handles.push((id, handle));
            }
            BodyType::Dynamic | BodyType::Fixed => {}
        }
        if !self.areas.is_empty() {
            self.areas_dirty = true;
        }
        handle
    }

    /// Update an existing `Area3D` override configuration in place.
    pub fn update_area_3d_config(&mut self, area_id: NodeId, config: Area3DOverrideConfig) -> bool {
        let Some(area) = self.areas.get_mut(&area_id) else {
            return false;
        };
        if let Some(co) = self.colliders.get_mut(area.collider_handle) {
            co.set_collision_groups(
                r3d::InteractionGroups::none()
                    .with_memberships(r3d::Group::from_bits_truncate(config.collision_layer))
                    .with_filter(r3d::Group::from_bits_truncate(config.collision_mask)),
            );
            co.set_active_events(if config.monitoring {
                r3d::ActiveEvents::COLLISION_EVENTS
            } else {
                r3d::ActiveEvents::empty()
            });
        }
        area.config = config;
        self.areas_dirty = true;
        true
    }

    /// Move or rotate a registered `Area3D` volume.
    pub fn set_area_3d_pose(&mut self, area_id: NodeId, position: Vec3, rotation: Quat) {
        if let Some(area) = self.areas.get(&area_id) {
            let bh = area.body_handle;
            let ch = area.collider_handle;
            if let Some(rb) = self.bodies.get_mut(bh) {
                rb.set_position(to_rapier_pose_3d(position, rotation), true);
            }
            if let Some(co) = self.colliders.get(ch) {
                let aabb = co.compute_aabb();
                self.broad_phase
                    .set_aabb(&self.integration_parameters, ch, aabb);
            }
            self.areas_dirty = true;
        }
    }

    /// Return all registered body IDs currently overlapping an `Area3D`.
    #[must_use]
    pub fn get_area_overlapping_bodies(&self, area_id: NodeId) -> Vec<NodeId> {
        let Some(area) = self.areas.get(&area_id) else {
            return Vec::new();
        };
        let mut bodies: Vec<NodeId> = self
            .narrow_phase
            .intersection_pairs_with(area.collider_handle)
            .filter_map(|(c1, c2, intersecting)| {
                if !intersecting {
                    return None;
                }
                let other = if c1 == area.collider_handle { c2 } else { c1 };
                self.collider_to_node.get(&other).copied()
            })
            .collect();
        bodies.sort();
        bodies.dedup();
        bodies
    }

    /// Add an impulse joint between two bodies.
    pub fn add_impulse_joint(
        &mut self,
        body_a: NodeId,
        body_b: NodeId,
        config: JointConfig3D,
    ) -> Option<r3d::ImpulseJointHandle> {
        let ha = *self.node_to_body.get(&body_a)?;
        let hb = *self.node_to_body.get(&body_b)?;
        let joint_data = build_generic_joint_3d(config);
        Some(self.impulse_joints.insert(ha, hb, joint_data, true))
    }

    /// Add a reduced-coordinate Featherstone multibody joint between a parent and child body.
    pub fn add_multibody_joint(
        &mut self,
        parent: NodeId,
        child: NodeId,
        config: JointConfig3D,
    ) -> Option<r3d::MultibodyJointHandle> {
        let ha = *self.node_to_body.get(&parent)?;
        let hb = *self.node_to_body.get(&child)?;
        let joint_data = build_generic_joint_3d(config);
        self.multibody_joints.insert(ha, hb, joint_data, true)
    }

    /// Remove a multibody joint by handle.
    pub fn remove_multibody_joint(&mut self, handle: r3d::MultibodyJointHandle) {
        self.multibody_joints.remove(handle, true);
    }

    /// Retrieve orientation quaternion of a body by ID.
    #[must_use]
    pub fn get_body_rotation(&self, id: NodeId) -> Option<Quat> {
        let handle = *self.node_to_body.get(&id)?;
        let rb = self.bodies.get(handle)?;
        let r = rb.rotation();
        Some(Quat::from_xyzw(r.x, r.y, r.z, r.w))
    }

    /// Set orientation quaternion of a body by ID.
    pub fn set_body_rotation(&mut self, id: NodeId, rot: Quat) {
        if let Some(pos) = self.get_body_position(id) {
            self.set_body_pose(id, pos, rot);
        }
    }

    /// Set full world pose `(position, rotation)` of a body by ID and refresh its broad-phase AABBs.
    pub fn set_body_pose(&mut self, id: NodeId, pos: Vec3, rot: Quat) {
        if let Some(&handle) = self.node_to_body.get(&id) {
            if let Some(rb) = self.bodies.get_mut(handle) {
                rb.set_position(to_rapier_pose_3d(pos, rot), true);
            }
            self.sync_body_aabbs(handle);
            if !self.areas.is_empty() {
                self.areas_dirty = true;
            }
        }
    }

    /// Set target pose for a `KinematicPositionBased` body to reach on the next `step(dt)`.
    pub fn set_next_kinematic_pose(&mut self, id: NodeId, pos: Vec3, rot: Quat) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.set_next_kinematic_position(to_rapier_pose_3d(pos, rot));
        }
    }

    /// Compute `(point_linear_velocity, angular_velocity)` of a body at a world contact point.
    ///
    /// Supports dynamic bodies, velocity-based kinematics, position-based kinematics via
    /// `set_next_kinematic_pose`, and direct-pose kinematic platforms.
    #[must_use]
    pub fn get_body_point_velocity(&self, id: NodeId, world_point: Vec3) -> (Vec3, Vec3) {
        let Some(&handle) = self.node_to_body.get(&id) else {
            return (Vec3::ZERO, Vec3::ZERO);
        };
        let Some(rb) = self.bodies.get(handle) else {
            return (Vec3::ZERO, Vec3::ZERO);
        };
        let lv = rb.linvel();
        let av = rb.angvel();
        let mut lin = Vec3::new(lv.x, lv.y, lv.z);
        let mut ang = Vec3::new(av.x, av.y, av.z);
        if lin.length_squared() <= 1e-10
            && ang.length_squared() <= 1e-10
            && rb.is_kinematic()
            && let Some(&(k_lin, k_ang)) = self.kinematic_frame_velocities.get(&id)
        {
            lin = k_lin;
            ang = k_ang;
        }
        let com_r = rb.center_of_mass();
        let com = Vec3::new(com_r.x, com_r.y, com_r.z);
        let point_vel = lin + ang.cross(world_point - com);
        (point_vel, ang)
    }

    /// Retrieve position of body by ID.
    #[must_use]
    pub fn get_body_position(&self, id: NodeId) -> Option<Vec3> {
        let handle = *self.node_to_body.get(&id)?;
        let rb = self.bodies.get(handle)?;
        let t = rb.translation();
        Some(Vec3::new(t.x, t.y, t.z))
    }

    /// Set position of body by ID.
    pub fn set_body_position(&mut self, id: NodeId, pos: Vec3) {
        if let Some(&handle) = self.node_to_body.get(&id) {
            if let Some(rb) = self.bodies.get_mut(handle) {
                let rot = *rb.rotation();
                rb.set_position(
                    r3d::Pose::from_parts(r3d::Vector::new(pos.x, pos.y, pos.z), rot),
                    true,
                );
            }
            self.sync_body_aabbs(handle);
            if !self.areas.is_empty() {
                self.areas_dirty = true;
            }
        }
    }

    /// Retrieve linear velocity of body by ID.
    #[must_use]
    pub fn get_body_velocity(&self, id: NodeId) -> Option<Vec3> {
        let handle = *self.node_to_body.get(&id)?;
        let rb = self.bodies.get(handle)?;
        let v = rb.linvel();
        Some(Vec3::new(v.x, v.y, v.z))
    }

    /// Set linear velocity of body by ID.
    pub fn set_body_velocity(&mut self, id: NodeId, vel: Vec3) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.set_linvel(r3d::Vector::new(vel.x, vel.y, vel.z), true);
        }
    }

    /// Retrieve angular velocity of body by ID.
    #[must_use]
    pub fn get_body_angular_velocity(&self, id: NodeId) -> Option<Vec3> {
        let handle = *self.node_to_body.get(&id)?;
        let rb = self.bodies.get(handle)?;
        let v = rb.angvel();
        Some(Vec3::new(v.x, v.y, v.z))
    }

    /// Set angular velocity of body by ID.
    pub fn set_body_angular_velocity(&mut self, id: NodeId, ang_vel: Vec3) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.set_angvel(r3d::Vector::new(ang_vel.x, ang_vel.y, ang_vel.z), true);
        }
    }

    /// Apply linear impulse to body by ID.
    pub fn apply_impulse(&mut self, id: NodeId, impulse: Vec3) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.apply_impulse(r3d::Vector::new(impulse.x, impulse.y, impulse.z), true);
        }
    }

    /// Apply torque impulse to body by ID.
    pub fn apply_torque_impulse(&mut self, id: NodeId, torque: Vec3) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.apply_torque_impulse(r3d::Vector::new(torque.x, torque.y, torque.z), true);
        }
    }

    /// Force a body into island sleep.
    pub fn sleep(&mut self, id: NodeId) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.sleep();
        }
    }

    /// Access direct space state query interface.
    #[must_use]
    pub fn direct_state(&self) -> PhysicsDirectSpaceState3D<'_> {
        PhysicsDirectSpaceState3D { space: self }
    }
}

/// 3D Direct space state spatial query interface (Godot 4 `PhysicsDirectSpaceState3D`).
#[derive(Copy, Clone, Debug)]
pub struct PhysicsDirectSpaceState3D<'a> {
    space: &'a RapierSpace3D,
}

impl_direct_space_state!(
    State: PhysicsDirectSpaceState3D,
    r: r3d,
    rcrate: rapier3d,
    V: Vec3,
    PointHit: PointHit3D,
    ShapeHit: ShapeHit3D,
    to_rvec: to_rvec3,
    from_rvec: from_rvec3,
    to_vec3: |v: Vec3| v
);

/// Production 2D physics world space backed by `rapier2d 0.36.1`.
pub struct RapierSpace2D {
    pub gravity: [f32; 2],
    pub integration_parameters: r2d::IntegrationParameters,
    pub physics_pipeline: r2d::PhysicsPipeline,
    pub island_manager: r2d::IslandManager,
    pub broad_phase: r2d::BroadPhaseBvh,
    pub narrow_phase: r2d::NarrowPhase,
    pub bodies: r2d::RigidBodySet,
    pub colliders: r2d::ColliderSet,
    pub impulse_joints: r2d::ImpulseJointSet,
    pub multibody_joints: r2d::MultibodyJointSet,
    pub soft_bodies: r2d::SoftBodySet,
    pub ccd_solver: r2d::CCDSolver,
    pub node_to_body: BTreeMap<NodeId, r2d::RigidBodyHandle>,
    pub body_to_node: HashMap<r2d::RigidBodyHandle, NodeId>,
    pub node_to_collider: BTreeMap<NodeId, r2d::ColliderHandle>,
    pub collider_to_node: HashMap<r2d::ColliderHandle, NodeId>,
    pub body_masses: HashMap<NodeId, f32>,
    pub time_elapsed: f32,
    pub one_way_colliders: HashMap<r2d::ColliderHandle, OneWayCollisionConfig2D>,
    pub separation_ray_colliders: HashMap<r2d::ColliderHandle, SeparationRaySpec2D>,
    pub collision_exceptions: BTreeSet<(NodeId, NodeId)>,
    pub areas: BTreeMap<NodeId, RegisteredArea2D>,
    pub area_colliders: HashMap<r2d::ColliderHandle, NodeId>,
    pub contact_events: Vec<PhysicsContactEvent2D>,
    pub area_events: Vec<AreaEvent>,
    pub body_base_damping: HashMap<NodeId, (f32, f32)>,
    pub last_dt: f32,
    prev_body_poses: HashMap<NodeId, ([f32; 2], f32)>,
    kinematic_frame_velocities: HashMap<NodeId, ([f32; 2], f32)>,
    collider_volumes: HashMap<r2d::ColliderHandle, f32>,
    kinematic_handles: Vec<(NodeId, r2d::RigidBodyHandle)>,
    areas_dirty: bool,
    step_scratch: StepScratch2D,
    pub(crate) char_scratch: CharacterScratch2D,
}

impl_rapier_space_shared!(
    space: RapierSpace2D,
    r: r2d,
    V: [f32; 2],
    Rot: f32,
    ContactEvent: PhysicsContactEvent2D,
    OneWay: OneWayCollisionConfig2D,
    Shape: ShapeConfig2D,
    WbVariant: WorldBoundary,
    AreaCfg: Area2DOverrideConfig,
    RegArea: RegisteredArea2D,
    Sample: SpaceEnvironmentSample2D,
    Buoy: AreaBuoyancyZone2D,
    Hooks: RapierPhysicsHooks2D,
    Collector: RapierEventCollector2D,
    add_area: add_area_2d,
    remove_area: remove_area_2d,
    to_rvec: to_rvec2,
    from_rvec: from_rvec2,
    to_angvel: |a: f32| a,
    from_angvel: |a: f32| a,
    angvel_changed: angvel_changed_2d,
    aabb_vol: aabb_vol_2d,
    merge_aabb: merge_aabb_2d,
    aabb_contains_pt: aabb_contains_pt_2d,
    to_pose: to_rapier_pose_2d,
    rotate_area_pt: rotate_area_pt_2d,
    safe_unit: safe_unit_normal_2d
);

impl RapierSpace2D {
    /// Construct a new empty 2D space with default 2D gravity (-9.81 on Y).
    #[must_use]
    pub fn new() -> Self {
        Self {
            gravity: [0.0, -9.81],
            integration_parameters: r2d::IntegrationParameters::default(),
            physics_pipeline: r2d::PhysicsPipeline::new(),
            island_manager: r2d::IslandManager::new(),
            broad_phase: r2d::BroadPhaseBvh::new(),
            narrow_phase: r2d::NarrowPhase::new(),
            bodies: r2d::RigidBodySet::new(),
            colliders: r2d::ColliderSet::new(),
            impulse_joints: r2d::ImpulseJointSet::new(),
            multibody_joints: r2d::MultibodyJointSet::new(),
            soft_bodies: r2d::SoftBodySet::new(),
            ccd_solver: r2d::CCDSolver::new(),
            node_to_body: BTreeMap::new(),
            body_to_node: HashMap::new(),
            node_to_collider: BTreeMap::new(),
            collider_to_node: HashMap::new(),
            body_masses: HashMap::new(),
            time_elapsed: 0.0,
            one_way_colliders: HashMap::new(),
            separation_ray_colliders: HashMap::new(),
            collision_exceptions: BTreeSet::new(),
            areas: BTreeMap::new(),
            area_colliders: HashMap::new(),
            contact_events: Vec::new(),
            area_events: Vec::new(),
            body_base_damping: HashMap::new(),
            last_dt: 1.0 / 60.0,
            prev_body_poses: HashMap::new(),
            kinematic_frame_velocities: HashMap::new(),
            collider_volumes: HashMap::new(),
            kinematic_handles: Vec::new(),
            areas_dirty: false,
            step_scratch: StepScratch2D::default(),
            char_scratch: CharacterScratch2D::default(),
        }
    }

    /// Construct a 2D space with custom gravity.
    #[must_use]
    pub fn with_gravity(gravity: [f32; 2]) -> Self {
        let mut s = Self::new();
        s.gravity = gravity;
        s
    }

    fn update_kinematic_frame_velocities(&mut self, dt_seconds: f32) {
        if self.kinematic_handles.is_empty() {
            return;
        }
        for &(node_id, rb_handle) in &self.kinematic_handles {
            if let Some(rb) = self.bodies.get(rb_handle)
                && rb.is_kinematic()
            {
                let curr_pos = from_rvec2(rb.translation());
                let curr_rot = rb.rotation().angle();
                if let Some(&(prev_pos, prev_rot)) = self.prev_body_poses.get(&node_id) {
                    let lin = curr_pos.sub(prev_pos).scale(1.0 / dt_seconds);
                    let d_ang = wrap_angle_pi(curr_rot - prev_rot);
                    self.kinematic_frame_velocities
                        .insert(node_id, (lin, d_ang / dt_seconds));
                }
                self.prev_body_poses.insert(node_id, (curr_pos, curr_rot));
            }
        }
    }

    /// Add a 2D rigid body.
    pub fn add_rigid_body(
        &mut self,
        id: NodeId,
        config: &RigidBodyConfig2D,
    ) -> r2d::RigidBodyHandle {
        if self.node_to_body.contains_key(&id) {
            self.remove_rigid_body(id);
        }

        let mut builder = match config.body_type {
            BodyType::Dynamic => r2d::RigidBodyBuilder::dynamic(),
            BodyType::KinematicPositionBased => r2d::RigidBodyBuilder::kinematic_position_based(),
            BodyType::KinematicVelocityBased => r2d::RigidBodyBuilder::kinematic_velocity_based(),
            BodyType::Fixed => r2d::RigidBodyBuilder::fixed(),
        };

        let trans = r2d::Vector::new(config.position[0], config.position[1]);
        let rot = r2d::Rot2::from_angle(config.rotation);

        builder = builder
            .pose(r2d::Pose::from_parts(trans, rot))
            .linvel(r2d::Vector::new(
                config.linear_velocity[0],
                config.linear_velocity[1],
            ))
            .angvel(config.angular_velocity)
            .gravity_scale(config.gravity_scale)
            .linear_damping(config.linear_damping)
            .angular_damping(config.angular_damping)
            .ccd_enabled(config.ccd_enabled)
            .can_sleep(config.can_sleep);

        if config.mass > 0.0 && config.body_type == BodyType::Dynamic {
            builder = builder.additional_mass(config.mass);
        }

        if config.sleeping {
            builder = builder.sleeping(true);
        }

        let handle = self.bodies.insert(builder);
        self.bodies[handle].recompute_mass_properties_from_colliders(&self.colliders);
        self.node_to_body.insert(id, handle);
        self.body_to_node.insert(handle, id);
        self.body_masses.insert(id, config.mass);
        self.body_base_damping
            .insert(id, (config.linear_damping, config.angular_damping));
        self.prev_body_poses
            .insert(id, (config.position, config.rotation));
        match config.body_type {
            BodyType::KinematicPositionBased | BodyType::KinematicVelocityBased => {
                self.kinematic_handles.push((id, handle));
            }
            BodyType::Dynamic | BodyType::Fixed => {}
        }
        if !self.areas.is_empty() {
            self.areas_dirty = true;
        }
        handle
    }

    /// Compute `(point_linear_velocity, angular_velocity)` of a 2D body at a world contact point.
    #[must_use]
    pub fn get_body_point_velocity(&self, id: NodeId, world_point: [f32; 2]) -> ([f32; 2], f32) {
        let Some(&handle) = self.node_to_body.get(&id) else {
            return ([0.0, 0.0], 0.0);
        };
        let Some(rb) = self.bodies.get(handle) else {
            return ([0.0, 0.0], 0.0);
        };
        let lv = rb.linvel();
        let mut lin = [lv.x, lv.y];
        let mut ang = rb.angvel();
        if lin[0] * lin[0] + lin[1] * lin[1] <= 1e-10
            && ang.abs() <= 1e-10
            && rb.is_kinematic()
            && let Some(&(k_lin, k_ang)) = self.kinematic_frame_velocities.get(&id)
        {
            lin = k_lin;
            ang = k_ang;
        }
        let com = rb.center_of_mass();
        let rx = world_point[0] - com.x;
        let ry = world_point[1] - com.y;
        // 2D cross product omega x r = (-omega * ry, omega * rx)
        let point_vel = [lin[0] - ang * ry, lin[1] + ang * rx];
        (point_vel, ang)
    }

    /// Set target pose for a `KinematicPositionBased` 2D body to reach on the next `step(dt)`.
    pub fn set_next_kinematic_pose(&mut self, id: NodeId, pos: [f32; 2], angle: f32) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.set_next_kinematic_position(to_rapier_pose_2d(pos, angle));
        }
    }

    /// Add a 2D impulse joint.
    pub fn add_impulse_joint(
        &mut self,
        body_a: NodeId,
        body_b: NodeId,
        config: JointConfig2D,
    ) -> Option<r2d::ImpulseJointHandle> {
        let ha = *self.node_to_body.get(&body_a)?;
        let hb = *self.node_to_body.get(&body_b)?;

        let joint_data: r2d::GenericJoint = match config {
            JointConfig2D::Fixed {
                local_anchor1,
                local_anchor2,
            } => r2d::FixedJointBuilder::new()
                .local_anchor1(r2d::Vector::new(local_anchor1[0], local_anchor1[1]))
                .local_anchor2(r2d::Vector::new(local_anchor2[0], local_anchor2[1]))
                .into(),
            JointConfig2D::Revolute {
                local_anchor1,
                local_anchor2,
                limits,
                motor,
            } => {
                let mut b = r2d::RevoluteJointBuilder::new()
                    .local_anchor1(r2d::Vector::new(local_anchor1[0], local_anchor1[1]))
                    .local_anchor2(r2d::Vector::new(local_anchor2[0], local_anchor2[1]));
                if let Some(lim) = limits {
                    b = b.limits(lim);
                }
                if let Some(m) = motor {
                    b = b
                        .motor_velocity(m.target_vel, m.damping)
                        .motor_max_force(m.max_force);
                }
                b.into()
            }
            JointConfig2D::Prismatic {
                axis,
                local_anchor1,
                local_anchor2,
                limits,
                motor,
            } => {
                let mut b = r2d::PrismaticJointBuilder::new(r2d::Vector::new(axis[0], axis[1]))
                    .local_anchor1(r2d::Vector::new(local_anchor1[0], local_anchor1[1]))
                    .local_anchor2(r2d::Vector::new(local_anchor2[0], local_anchor2[1]));
                if let Some(lim) = limits {
                    b = b.limits(lim);
                }
                if let Some(m) = motor {
                    b = b
                        .motor_velocity(m.target_vel, m.damping)
                        .motor_max_force(m.max_force);
                }
                b.into()
            }
        };

        Some(self.impulse_joints.insert(ha, hb, joint_data, true))
    }

    /// Retrieve position of 2D body.
    #[must_use]
    pub fn get_body_position(&self, id: NodeId) -> Option<[f32; 2]> {
        let handle = *self.node_to_body.get(&id)?;
        let rb = self.bodies.get(handle)?;
        let t = rb.translation();
        Some([t.x, t.y])
    }

    /// Set position of 2D body.
    pub fn set_body_position(&mut self, id: NodeId, pos: [f32; 2]) {
        if let Some(&handle) = self.node_to_body.get(&id) {
            if let Some(rb) = self.bodies.get_mut(handle) {
                let rot = *rb.rotation();
                rb.set_position(
                    r2d::Pose::from_parts(r2d::Vector::new(pos[0], pos[1]), rot),
                    true,
                );
            }
            self.sync_body_aabbs(handle);
            if !self.areas.is_empty() {
                self.areas_dirty = true;
            }
        }
    }

    /// Retrieve velocity of 2D body.
    #[must_use]
    pub fn get_body_velocity(&self, id: NodeId) -> Option<[f32; 2]> {
        let handle = *self.node_to_body.get(&id)?;
        let rb = self.bodies.get(handle)?;
        let v = rb.linvel();
        Some([v.x, v.y])
    }

    /// Set velocity of 2D body.
    pub fn set_body_velocity(&mut self, id: NodeId, vel: [f32; 2]) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.set_linvel(r2d::Vector::new(vel[0], vel[1]), true);
        }
    }

    /// Apply impulse to 2D body.
    pub fn apply_impulse(&mut self, id: NodeId, impulse: [f32; 2]) {
        if let Some(rb) = self
            .node_to_body
            .get(&id)
            .and_then(|&h| self.bodies.get_mut(h))
        {
            rb.apply_impulse(r2d::Vector::new(impulse[0], impulse[1]), true);
        }
    }

    /// Access 2D direct space query state.
    #[must_use]
    pub fn direct_state(&self) -> PhysicsDirectSpaceState2D<'_> {
        PhysicsDirectSpaceState2D { space: self }
    }
}

/// 2D Direct space state spatial query interface (Godot 4 `PhysicsDirectSpaceState2D`).
#[derive(Copy, Clone, Debug)]
pub struct PhysicsDirectSpaceState2D<'a> {
    space: &'a RapierSpace2D,
}

impl_direct_space_state!(
    State: PhysicsDirectSpaceState2D,
    r: r2d,
    rcrate: rapier2d,
    V: [f32; 2],
    PointHit: PointHit2D,
    ShapeHit: ShapeHit2D,
    to_rvec: to_rvec2,
    from_rvec: from_rvec2,
    to_vec3: |v: [f32; 2]| Vec3::new(v[0], v[1], 0.0)
);

/// Snapshot of an individual physical body for lossless cross-backend state migration.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyStateSnapshot3D {
    pub id: NodeId,
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub restitution: f32,
    pub grounded: bool,
    pub active: bool,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub body_type: BodyType,
}

/// Lossless snapshot of entire 3D world state.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsStateSnapshot3D {
    pub bodies: Vec<BodyStateSnapshot3D>,
    pub gravity: Vec3,
    pub time_elapsed: f32,
}

/// Bidirectional lossless state snapshot bridge allowing live mid-simulation hotswapping
/// between `RapierSpace3D` and Foreplay's existing custom `PortFaithful` skate/port physics solvers.
#[derive(Clone, Copy, Debug, Default)]
pub struct HotswapPhysicsBridge3D;

impl HotswapPhysicsBridge3D {
    /// Returns `true` when `rb` has at least one active non-sensor contact whose
    /// world-space normal pushes upward onto `rb` (`cos 60° = 0.5`).
    ///
    /// A body sleeping in mid-air is not grounded; a body resting on a floor
    /// (whether awake or sleeping) is grounded.
    #[must_use]
    fn is_body_grounded(space: &RapierSpace3D, rb: &r3d::RigidBody) -> bool {
        const MIN_GROUND_NORMAL_Y: f32 = 0.5;
        for &ch in rb.colliders() {
            let Some(co) = space.colliders.get(ch) else {
                continue;
            };
            if co.is_sensor() {
                continue;
            }
            for pair in space.narrow_phase.contact_pairs_with(ch) {
                if !pair.has_any_active_contact() {
                    continue;
                }
                let other_ch = if pair.collider1 == ch {
                    pair.collider2
                } else {
                    pair.collider1
                };
                if space
                    .colliders
                    .get(other_ch)
                    .is_some_and(r3d::Collider::is_sensor)
                {
                    continue;
                }
                // `manifold.data.normal` points from collider1 toward collider2.
                let sign = if pair.collider1 == ch {
                    -1.0_f32
                } else {
                    1.0_f32
                };
                for manifold in pair.solver_manifolds() {
                    if manifold.data.solver_contacts.is_empty() {
                        continue;
                    }
                    let n = manifold.data.normal;
                    let n_vec = Vec3::new(n.x, n.y, n.z);
                    let n_len_sq = n_vec.length_squared();
                    if !n_len_sq.is_finite() || n_len_sq <= 1e-8 {
                        continue;
                    }
                    if n_vec.y * sign >= MIN_GROUND_NORMAL_Y * n_len_sq.sqrt() {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn body_state_from_rapier(
        space: &RapierSpace3D,
        node_id: NodeId,
        rb: &r3d::RigidBody,
    ) -> (Vec3, Vec3, Vec3, bool, f32, u32, u32, f32) {
        let trans = rb.translation();
        let linvel = rb.linvel();
        let angvel = rb.angvel();
        let pos = Vec3::new(trans.x, trans.y, trans.z);
        let vel = Vec3::new(linvel.x, linvel.y, linvel.z);
        let ang = Vec3::new(angvel.x, angvel.y, angvel.z);
        let grounded = Self::is_body_grounded(space, rb);
        let final_mass = if rb.mass() > 0.0 {
            rb.mass()
        } else {
            space.body_masses.get(&node_id).copied().unwrap_or(1.0)
        };
        let (col_layer, col_mask, rest) = space
            .node_to_collider
            .get(&node_id)
            .and_then(|&ch| space.colliders.get(ch))
            .map_or((1, 1, 0.0), |c| {
                (
                    c.collision_groups().memberships.bits(),
                    c.collision_groups().filter.bits(),
                    c.restitution(),
                )
            });
        (pos, vel, ang, grounded, final_mass, col_layer, col_mask, rest)
    }

    /// Extract a snapshot of physical state from `RapierSpace3D`.
    #[must_use]
    pub fn snapshot_rapier(space: &RapierSpace3D) -> PhysicsStateSnapshot3D {
        let mut bodies = Vec::with_capacity(space.node_to_body.len());

        for (&node_id, &handle) in &space.node_to_body {
            if let Some(rb) = space.bodies.get(handle) {
                let trans = rb.translation();
                let rot = rb.rotation();
                let linvel = rb.linvel();
                let angvel = rb.angvel();

                let body_type = match rb.body_type() {
                    r3d::RigidBodyType::Dynamic => BodyType::Dynamic,
                    r3d::RigidBodyType::KinematicPositionBased => BodyType::KinematicPositionBased,
                    r3d::RigidBodyType::KinematicVelocityBased => BodyType::KinematicVelocityBased,
                    r3d::RigidBodyType::Fixed => BodyType::Fixed,
                    _ => BodyType::Dynamic,
                };

                let mut col_layer = 1;
                let mut col_mask = 1;
                let mut rest = 0.0;

                if let Some(c) = space
                    .node_to_collider
                    .get(&node_id)
                    .and_then(|&ch| space.colliders.get(ch))
                {
                    col_layer = c.collision_groups().memberships.bits();
                    col_mask = c.collision_groups().filter.bits();
                    rest = c.restitution();
                }

                let final_mass = if rb.mass() > 0.0 {
                    rb.mass()
                } else {
                    space.body_masses.get(&node_id).copied().unwrap_or(1.0)
                };

                bodies.push(BodyStateSnapshot3D {
                    id: node_id,
                    position: Vec3::new(trans.x, trans.y, trans.z),
                    rotation: Quat::from_xyzw(rot.x, rot.y, rot.z, rot.w),
                    linear_velocity: Vec3::new(linvel.x, linvel.y, linvel.z),
                    angular_velocity: Vec3::new(angvel.x, angvel.y, angvel.z),
                    mass: final_mass,
                    restitution: rest,
                    grounded: Self::is_body_grounded(space, rb),
                    active: !rb.is_sleeping(),
                    collision_layer: col_layer,
                    collision_mask: col_mask,
                    body_type,
                });
            }
        }

        PhysicsStateSnapshot3D {
            bodies,
            gravity: space.gravity,
            time_elapsed: space.time_elapsed,
        }
    }

    #[inline]
    fn update_rapier_body(
        rb: &mut r3d::RigidBody,
        position: Vec3,
        rotation: Quat,
        linear_velocity: Vec3,
        angular_velocity: Vec3,
        active: bool,
    ) {
        let trans = r3d::Vector::new(position.x, position.y, position.z);
        let rot = r3d::Rot3::from_xyzw(rotation.x, rotation.y, rotation.z, rotation.w);
        rb.set_position(r3d::Pose::from_parts(trans, rot), true);
        rb.set_linvel(
            r3d::Vector::new(linear_velocity.x, linear_velocity.y, linear_velocity.z),
            true,
        );
        rb.set_angvel(
            r3d::Vector::new(angular_velocity.x, angular_velocity.y, angular_velocity.z),
            true,
        );
        if active {
            rb.wake_up(true);
        } else {
            rb.sleep();
        }
    }

    /// Restore or update `RapierSpace3D` from a state snapshot.
    pub fn restore_rapier(snapshot: &PhysicsStateSnapshot3D, space: &mut RapierSpace3D) {
        space.gravity = snapshot.gravity;
        space.time_elapsed = snapshot.time_elapsed;

        for body in &snapshot.bodies {
            if let Some(rb) = space
                .node_to_body
                .get(&body.id)
                .and_then(|&h| space.bodies.get_mut(h))
            {
                Self::update_rapier_body(
                    rb,
                    body.position,
                    body.rotation,
                    body.linear_velocity,
                    body.angular_velocity,
                    body.active,
                );
            } else {
                let config = RigidBodyConfig3D {
                    body_type: body.body_type,
                    position: body.position,
                    rotation: body.rotation,
                    linear_velocity: body.linear_velocity,
                    angular_velocity: body.angular_velocity,
                    gravity_scale: 1.0,
                    linear_damping: 0.0,
                    angular_damping: 0.0,
                    ccd_enabled: false,
                    can_sleep: true,
                    sleeping: !body.active,
                    collision_layer: body.collision_layer,
                    collision_mask: body.collision_mask,
                    mass: body.mass,
                };
                space.add_rigid_body(body.id, &config);
            }
        }
    }

    /// Synchronize a single [`PhysicsBody3D`] into `RapierSpace3D` without allocating a snapshot.
    ///
    /// Existing Rapier bodies are updated in place (preserving any attached colliders); missing
    /// bodies are registered immediately so subsequent `step()` sync passes distinguish newly added
    /// bodies from bodies removed through [`RapierSpace3D::remove_rigid_body`].
    pub fn sync_body_to_rapier(body: &PhysicsBody3D, space: &mut RapierSpace3D) {
        if let Some(rb) = space
            .node_to_body
            .get(&body.id)
            .and_then(|&h| space.bodies.get_mut(h))
        {
            Self::update_rapier_body(
                rb,
                body.position,
                Quat::IDENTITY,
                body.velocity,
                body.angular_velocity,
                true,
            );
        } else {
            let config = RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: body.position,
                rotation: Quat::IDENTITY,
                linear_velocity: body.velocity,
                angular_velocity: body.angular_velocity,
                gravity_scale: 1.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ccd_enabled: false,
                can_sleep: true,
                sleeping: false,
                collision_layer: body.collision_layer,
                collision_mask: body.collision_mask,
                mass: body.mass,
            };
            space.add_rigid_body(body.id, &config);
        }
    }

    /// Synchronize every body in `world` into `RapierSpace3D` without allocating a snapshot.
    pub fn sync_world_to_rapier(world: &PhysicsWorldState, space: &mut RapierSpace3D) {
        space.gravity = world.gravity;
        space.time_elapsed = world.time_elapsed;
        for body in &world.bodies {
            Self::sync_body_to_rapier(body, space);
        }
    }

    /// Extract a snapshot from `PhysicsWorldState` (custom/port faithful simulator).
    #[must_use]
    pub fn snapshot_world_state(world: &PhysicsWorldState) -> PhysicsStateSnapshot3D {
        let bodies = world
            .bodies
            .iter()
            .map(|b| BodyStateSnapshot3D {
                id: b.id,
                position: b.position,
                rotation: Quat::IDENTITY,
                linear_velocity: b.velocity,
                angular_velocity: b.angular_velocity,
                mass: b.mass,
                restitution: b.restitution,
                grounded: b.grounded,
                active: true,
                collision_layer: b.collision_layer,
                collision_mask: b.collision_mask,
                body_type: BodyType::Dynamic,
            })
            .collect();

        PhysicsStateSnapshot3D {
            bodies,
            gravity: world.gravity,
            time_elapsed: world.time_elapsed,
        }
    }

    /// Restore or synchronize `PhysicsWorldState` from a state snapshot in O(N + M) time.
    pub fn restore_world_state(snapshot: &PhysicsStateSnapshot3D, world: &mut PhysicsWorldState) {
        world.gravity = snapshot.gravity;
        world.time_elapsed = snapshot.time_elapsed;

        let mut cache = BodySlotCache::default();
        cache.rebuild_slots(&world.bodies);

        for body in &snapshot.bodies {
            if let Some(&idx) = cache.slots.get(&body.id)
                && let Some(b) = world.bodies.get_mut(idx)
                && b.id == body.id
            {
                b.position = body.position;
                b.velocity = body.linear_velocity;
                b.angular_velocity = body.angular_velocity;
                b.grounded = body.grounded;
                b.mass = body.mass;
                b.restitution = body.restitution;
                b.collision_layer = body.collision_layer;
                b.collision_mask = body.collision_mask;
            } else {
                let mut new_body =
                    PhysicsBody3D::new(body.id, body.position, Collider3D::Sphere { radius: 0.5 });
                new_body.velocity = body.linear_velocity;
                new_body.angular_velocity = body.angular_velocity;
                new_body.grounded = body.grounded;
                new_body.mass = body.mass;
                new_body.restitution = body.restitution;
                new_body.collision_layer = body.collision_layer;
                new_body.collision_mask = body.collision_mask;
                let new_idx = world.bodies.len();
                world.bodies.push(new_body);
                cache.slots.insert(body.id, new_idx);
            }
        }
    }

    /// Live lossless hotswap from `RapierSpace3D` to `PhysicsWorldState` (PortFaithful).
    pub fn swap_to_port_faithful(space: &RapierSpace3D, world: &mut PhysicsWorldState) {
        let snapshot = Self::snapshot_rapier(space);
        Self::restore_world_state(&snapshot, world);
    }

    /// O(N) direct sync from `RapierSpace3D` into `PhysicsWorldState` using a fresh slot cache.
    #[cfg(test)]
    fn sync_rapier_to_world_state(space: &RapierSpace3D, world: &mut PhysicsWorldState) {
        let mut cache = BodySlotCache::default();
        Self::sync_rapier_to_world_state_cached(space, world, &mut cache);
    }

    /// O(N) direct sync from `RapierSpace3D` into `PhysicsWorldState` with a persistent validated
    /// `NodeId -> Vec<PhysicsBody3D>` slot cache.
    fn sync_rapier_to_world_state_cached(
        space: &RapierSpace3D,
        world: &mut PhysicsWorldState,
        cache: &mut BodySlotCache,
    ) {
        world.gravity = space.gravity;
        world.time_elapsed = space.time_elapsed;
        let prev_len = world.bodies.len();
        world.bodies.retain(|b| {
            space
                .node_to_body
                .get(&b.id)
                .is_some_and(|&h| space.bodies.get(h).is_some())
        });
        let pruned = world.bodies.len() != prev_len;
        let mut rebuilt = false;
        if pruned || cache.slots.len() != world.bodies.len() {
            cache.rebuild_slots(&world.bodies);
            rebuilt = true;
        }

        for (&node_id, &handle) in &space.node_to_body {
            let Some(rb) = space.bodies.get(handle) else {
                continue;
            };
            let existing_idx = cache.resolve_slot(&world.bodies, node_id, &mut rebuilt);
            let (pos, vel, ang, grounded, final_mass, col_layer, col_mask, rest) =
                Self::body_state_from_rapier(space, node_id, rb);

            if let Some(idx) = existing_idx {
                let b = &mut world.bodies[idx];
                b.position = pos;
                b.velocity = vel;
                b.angular_velocity = ang;
                b.grounded = grounded;
                b.mass = final_mass;
                b.restitution = rest;
                b.collision_layer = col_layer;
                b.collision_mask = col_mask;
            } else {
                let mut new_body =
                    PhysicsBody3D::new(node_id, pos, Collider3D::Sphere { radius: 0.5 });
                new_body.velocity = vel;
                new_body.angular_velocity = ang;
                new_body.grounded = grounded;
                new_body.mass = final_mass;
                new_body.restitution = rest;
                new_body.collision_layer = col_layer;
                new_body.collision_mask = col_mask;
                let new_idx = world.bodies.len();
                world.bodies.push(new_body);
                cache.slots.insert(node_id, new_idx);
            }
        }
    }

    /// Live lossless hotswap from `PhysicsWorldState` (PortFaithful) to `RapierSpace3D`.
    pub fn swap_to_rapier(world: &PhysicsWorldState, space: &mut RapierSpace3D) {
        let snapshot = Self::snapshot_world_state(world);
        Self::restore_rapier(&snapshot, space);
    }
}

/// Validated O(1) `NodeId -> index` slot cache for `PhysicsWorldState::bodies`.
#[derive(Debug, Default)]
struct BodySlotCache {
    slots: HashMap<NodeId, usize>,
}

impl BodySlotCache {
    fn rebuild_slots(&mut self, bodies: &[PhysicsBody3D]) {
        self.slots.clear();
        if self.slots.capacity() < bodies.len() {
            self.slots.reserve(bodies.len() - self.slots.capacity());
        }
        for (idx, b) in bodies.iter().enumerate() {
            self.slots.entry(b.id).or_insert(idx);
        }
    }

    #[inline]
    fn resolve_slot(
        &mut self,
        bodies: &[PhysicsBody3D],
        id: NodeId,
        rebuilt: &mut bool,
    ) -> Option<usize> {
        if let Some(&idx) = self.slots.get(&id)
            && bodies.get(idx).is_some_and(|b| b.id == id)
        {
            return Some(idx);
        }
        if !*rebuilt {
            self.rebuild_slots(bodies);
            *rebuilt = true;
            if let Some(&idx) = self.slots.get(&id)
                && bodies.get(idx).is_some_and(|b| b.id == id)
            {
                return Some(idx);
            }
        }
        None
    }
}

/// Stateful physics backend wrapping `RapierSpace3D` for live A/B switching in `PhysicsServer3D`.
#[derive(Debug)]
pub struct RapierBackend3D {
    space: Arc<RwLock<RapierSpace3D>>,
    world_state: Arc<RwLock<PhysicsWorldState>>,
    body_slot_cache: RwLock<BodySlotCache>,
}

impl RapierBackend3D {
    #[must_use]
    pub fn new(
        space: Arc<RwLock<RapierSpace3D>>,
        world_state: Arc<RwLock<PhysicsWorldState>>,
    ) -> Self {
        Self {
            space,
            world_state,
            body_slot_cache: RwLock::new(BodySlotCache::default()),
        }
    }

    #[must_use]
    pub fn space(&self) -> Arc<RwLock<RapierSpace3D>> {
        self.space.clone()
    }
}

impl PhysicsBackend for RapierBackend3D {
    fn backend_id(&self) -> &'static str {
        "rapier3d"
    }

    fn step(&mut self, dt_seconds: f32) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return;
        }
        let mut space = self
            .space
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        space.step(dt_seconds);
        let mut world = self
            .world_state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cache = self
            .body_slot_cache
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // NOTE: Lazy dirty-flag skip is NOT safe while `PhysicsServer3D::get_body` /
        // `extract_state` / `hotswap_preserving_bodies` in `lib.rs` read `world_state` directly.
        // Use O(N) validated slot-cached direct sync without allocating `PhysicsStateSnapshot3D`.
        HotswapPhysicsBridge3D::sync_rapier_to_world_state_cached(&space, &mut world, cache);
    }
}

impl StatefulPhysicsBackend for RapierBackend3D {
    fn extract_state(&self) -> PhysicsWorldState {
        let space = self
            .space
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let world_guard = self
            .world_state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cache = self
            .body_slot_cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut rebuilt = false;
        let mut bodies = Vec::with_capacity(space.node_to_body.len());
        for (&node_id, &handle) in &space.node_to_body {
            let Some(rb) = space.bodies.get(handle) else {
                continue;
            };
            let (pos, vel, ang, grounded, final_mass, col_layer, col_mask, rest) =
                HotswapPhysicsBridge3D::body_state_from_rapier(&space, node_id, rb);
            let collider = cache
                .resolve_slot(&world_guard.bodies, node_id, &mut rebuilt)
                .map_or(Collider3D::Sphere { radius: 0.5 }, |idx| {
                    world_guard.bodies[idx].collider
                });
            let mut body = PhysicsBody3D::new(node_id, pos, collider);
            body.velocity = vel;
            body.angular_velocity = ang;
            body.grounded = grounded;
            body.mass = final_mass;
            body.restitution = rest;
            body.collision_layer = col_layer;
            body.collision_mask = col_mask;
            bodies.push(body);
        }
        PhysicsWorldState {
            bodies,
            static_aabbs: world_guard.static_aabbs.clone(),
            grind_rails: world_guard.grind_rails.clone(),
            areas: world_guard.areas.clone(),
            spring_joints: world_guard.spring_joints.clone(),
            distance_joints: world_guard.distance_joints.clone(),
            hinge_joints: world_guard.hinge_joints.clone(),
            gravity: space.gravity,
            time_elapsed: space.time_elapsed,
        }
    }

    fn inject_state(&mut self, new_state: PhysicsWorldState) {
        let mut space = self
            .space
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        HotswapPhysicsBridge3D::sync_world_to_rapier(&new_state, &mut space);
        let cache = self
            .body_slot_cache
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.rebuild_slots(&new_state.bodies);
        *self
            .world_state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = new_state;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PhysicsBackendKind, PhysicsServer3D};

    #[test]
    fn rapier3d_ccd_bullet_through_thin_wall_prevention() {
        let mut space = RapierSpace3D::new();
        let wall_id = NodeId::new(1001, 1).unwrap();
        let bullet_id = NodeId::new(1002, 1).unwrap();

        // Thin wall at X = 5.0, half_extents = (0.025, 5.0, 5.0), thickness = 0.05m
        space.add_rigid_body(
            wall_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(5.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            wall_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(0.025, 5.0, 5.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // Fast bullet: starts at X = 4.0, velocity = (200.0, 0.0, 0.0)
        space.add_rigid_body(
            bullet_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(4.0, 0.0, 0.0),
                linear_velocity: Vec3::new(200.0, 0.0, 0.0),
                gravity_scale: 0.0,
                ccd_enabled: true,
                ..Default::default()
            },
        );
        space.add_collider(
            bullet_id,
            ShapeConfig3D::Ball { radius: 0.1 },
            0.0,
            0.0,
            1,
            1,
        );

        // Step simulation 1 frame
        space.step(1.0 / 60.0);

        let pos = space.get_body_position(bullet_id).unwrap();
        // Bullet must NOT tunnel through the thin wall (pos.x <= 5.0)
        assert!(
            pos.x <= 5.0 + 1e-2,
            "bullet tunneled through thin wall: x = {}",
            pos.x
        );
    }

    #[test]
    fn rapier3d_island_sleeping_and_wake_up() {
        let mut space = RapierSpace3D::new();
        let ground_id = NodeId::new(1010, 1).unwrap();
        let box_id = NodeId::new(1011, 1).unwrap();

        space.add_rigid_body(
            ground_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        space.add_collider(
            ground_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(10.0, 0.1, 10.0),
            },
            0.0,
            0.5,
            1,
            1,
        );

        space.add_rigid_body(
            box_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 0.5, 0.0),
                can_sleep: true,
                ..Default::default()
            },
        );
        space.add_collider(
            box_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(0.2, 0.2, 0.2),
            },
            0.0,
            0.5,
            1,
            1,
        );

        for _ in 0..120 {
            space.step(1.0 / 60.0);
        }

        assert!(
            space.is_sleeping(box_id),
            "expected box to enter island sleep after settling"
        );

        space.wake_up(box_id);
        assert!(!space.is_sleeping(box_id), "expected box to wake up");
    }

    #[test]
    fn rapier3d_revolute_hinge_motor_joint() {
        let mut space = RapierSpace3D::new();
        let base_id = NodeId::new(1020, 1).unwrap();
        let rotor_id = NodeId::new(1021, 1).unwrap();

        space.add_rigid_body(
            base_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );

        space.add_rigid_body(
            rotor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 1.0, 0.0),
                gravity_scale: 0.0,
                ..Default::default()
            },
        );
        space.add_collider(
            rotor_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.2),
            },
            0.0,
            0.0,
            1,
            1,
        );

        space.add_impulse_joint(
            base_id,
            rotor_id,
            JointConfig3D::Revolute {
                axis: Vec3::Y,
                local_anchor1: Vec3::new(0.0, 1.0, 0.0),
                local_anchor2: Vec3::ZERO,
                limits: None,
                motor: Some(JointMotorConfig {
                    target_vel: 10.0,
                    target_pos: 0.0,
                    stiffness: 0.0,
                    damping: 100.0,
                    max_force: 1000.0,
                }),
            },
        );

        for _ in 0..60 {
            space.step(1.0 / 60.0);
        }

        let ang_vel = space.get_body_angular_velocity(rotor_id).unwrap();
        assert!(
            (ang_vel.y - 10.0).abs() < 1.0,
            "expected motor angvel.y ~= 10.0, got {}",
            ang_vel.y
        );
    }

    #[test]
    fn rapier3d_generic_6dof_joint_limits_and_spring() {
        let mut space = RapierSpace3D::new();
        let base_id = NodeId::new(1030, 1).unwrap();
        let payload_id = NodeId::new(1031, 1).unwrap();

        space.add_rigid_body(
            base_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );

        space.add_rigid_body(
            payload_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::ZERO,
                gravity_scale: 0.0,
                ..Default::default()
            },
        );
        space.add_collider(
            payload_id,
            ShapeConfig3D::Ball { radius: 0.2 },
            0.0,
            0.0,
            1,
            1,
        );

        space.add_impulse_joint(
            base_id,
            payload_id,
            JointConfig3D::Generic6Dof {
                local_anchor1: Vec3::ZERO,
                local_anchor2: Vec3::ZERO,
                locked_axes: vec![
                    r3d::JointAxis::LinY,
                    r3d::JointAxis::LinZ,
                    r3d::JointAxis::AngX,
                    r3d::JointAxis::AngY,
                    r3d::JointAxis::AngZ,
                ],
                limits: vec![(r3d::JointAxis::LinX, [-0.5, 0.5])],
                motors: vec![(
                    r3d::JointAxis::LinX,
                    JointMotorConfig {
                        target_vel: 0.0,
                        target_pos: 0.0,
                        stiffness: 50.0,
                        damping: 5.0,
                        max_force: 500.0,
                    },
                )],
            },
        );

        space.apply_impulse(payload_id, Vec3::new(10.0, 0.0, 0.0));

        for _ in 0..60 {
            space.step(1.0 / 60.0);
        }

        let pos = space.get_body_position(payload_id).unwrap();
        assert!(
            pos.x <= 0.51 && pos.x >= -0.51,
            "position X escaped limit corridor: x = {}",
            pos.x
        );
        assert!(pos.y.abs() < 1e-3);
        assert!(pos.z.abs() < 1e-3);
    }

    #[test]
    fn rapier3d_prismatic_slider_joint_limits() {
        let mut space = RapierSpace3D::new();
        let base_id = NodeId::new(1040, 1).unwrap();
        let slider_id = NodeId::new(1041, 1).unwrap();

        space.add_rigid_body(
            base_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );

        space.add_rigid_body(
            slider_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::ZERO,
                gravity_scale: 0.0,
                ..Default::default()
            },
        );
        space.add_collider(
            slider_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.2),
            },
            0.0,
            0.0,
            1,
            1,
        );

        space.add_impulse_joint(
            base_id,
            slider_id,
            JointConfig3D::Prismatic {
                axis: Vec3::X,
                local_anchor1: Vec3::ZERO,
                local_anchor2: Vec3::ZERO,
                limits: Some([-1.0, 1.0]),
                motor: None,
            },
        );

        space.apply_impulse(slider_id, Vec3::new(100.0, 0.0, 0.0));

        for _ in 0..30 {
            space.step(1.0 / 60.0);
        }

        let pos = space.get_body_position(slider_id).unwrap();
        assert!(
            pos.x <= 1.02,
            "slider exceeded prismatic max limit: x = {}",
            pos.x
        );
    }

    #[test]
    fn rapier3d_fixed_joint_rigid_attachment() {
        let mut space = RapierSpace3D::new();
        let parent_id = NodeId::new(1050, 1).unwrap();
        let child_id = NodeId::new(1051, 1).unwrap();

        space.add_rigid_body(
            parent_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::ZERO,
                gravity_scale: 0.0,
                ..Default::default()
            },
        );
        space.add_collider(
            parent_id,
            ShapeConfig3D::Ball { radius: 0.5 },
            0.0,
            0.0,
            1,
            1,
        );

        space.add_rigid_body(
            child_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(2.0, 0.0, 0.0),
                gravity_scale: 0.0,
                ..Default::default()
            },
        );
        space.add_collider(
            child_id,
            ShapeConfig3D::Ball { radius: 0.5 },
            0.0,
            0.0,
            1,
            1,
        );

        space.add_impulse_joint(
            parent_id,
            child_id,
            JointConfig3D::Fixed {
                local_anchor1: Vec3::new(2.0, 0.0, 0.0),
                local_anchor2: Vec3::ZERO,
            },
        );

        space.apply_impulse(parent_id, Vec3::new(0.0, 10.0, 0.0));

        for _ in 0..10 {
            space.step(1.0 / 60.0);
        }

        let p_pos = space.get_body_position(parent_id).unwrap();
        let c_pos = space.get_body_position(child_id).unwrap();
        let dist = (c_pos - p_pos).length();
        assert!(
            (dist - 2.0).abs() < 0.05,
            "fixed joint distance deviated: {}",
            dist
        );
    }

    #[test]
    fn rapier3d_live_hotswap_to_port_faithful_mid_air() {
        let mut space = RapierSpace3D::new();
        let skater_id = NodeId::new(1060, 1).unwrap();

        let initial_pos = Vec3::new(10.0, 25.0, -5.0);
        let initial_vel = Vec3::new(14.0, 8.0, -3.0);
        let initial_ang = Vec3::new(0.5, 1.2, -0.8);

        space.add_rigid_body(
            skater_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: initial_pos,
                linear_velocity: initial_vel,
                angular_velocity: initial_ang,
                mass: 75.0,
                ..Default::default()
            },
        );

        let mut world = PhysicsWorldState::new();
        HotswapPhysicsBridge3D::swap_to_port_faithful(&space, &mut world);

        let migrated = world
            .get_body(skater_id)
            .expect("body migrated into world state");
        assert_eq!(migrated.position, initial_pos);
        assert_eq!(migrated.velocity, initial_vel);
        assert_eq!(migrated.angular_velocity, initial_ang);
        assert_eq!(migrated.mass, 75.0);
    }

    #[test]
    fn port_faithful_to_rapier_live_hotswap_mid_air() {
        let mut world = PhysicsWorldState::new();
        let skater_id = NodeId::new(1070, 1).unwrap();
        let mut body = PhysicsBody3D::new(
            skater_id,
            Vec3::new(3.0, 12.0, 1.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        body.velocity = Vec3::new(-5.0, 6.0, 2.0);
        body.angular_velocity = Vec3::new(1.0, 0.0, 2.0);
        world.add_body(body);

        let mut space = RapierSpace3D::new();
        HotswapPhysicsBridge3D::swap_to_rapier(&world, &mut space);

        let pos = space.get_body_position(skater_id).unwrap();
        let vel = space.get_body_velocity(skater_id).unwrap();
        let ang = space.get_body_angular_velocity(skater_id).unwrap();

        assert_eq!(pos, Vec3::new(3.0, 12.0, 1.0));
        assert_eq!(vel, Vec3::new(-5.0, 6.0, 2.0));
        assert_eq!(ang, Vec3::new(1.0, 0.0, 2.0));
    }

    #[test]
    fn physics_server_3d_live_hotswap_with_rapier3d() {
        let mut server = PhysicsServer3D::new_standard();
        let skater_id = NodeId::new(1080, 1).unwrap();
        let mut body = PhysicsBody3D::new(
            skater_id,
            Vec3::new(0.0, 10.0, 0.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        body.velocity = Vec3::new(8.0, 0.0, 0.0);
        server.add_body(body);

        for _ in 0..10 {
            server.step(1.0 / 60.0);
        }

        let b_before = server.get_body(skater_id).unwrap();
        let pos_before = b_before.position;
        let vel_before = b_before.velocity;

        let _ = server.hotswap_preserving_bodies(PhysicsBackendKind::Rapier3D);
        assert_eq!(server.active_backend_id(), "rapier3d");

        let b_after = server.get_body(skater_id).unwrap();
        assert_eq!(b_after.position, pos_before);
        assert_eq!(b_after.velocity, vel_before);

        for _ in 0..10 {
            server.step(1.0 / 60.0);
        }

        let b_continued = server.get_body(skater_id).unwrap();
        assert!(b_continued.position.x > pos_before.x);
    }

    #[test]
    fn rapier3d_direct_space_state_raycast() {
        let mut space = RapierSpace3D::new();
        let box_id = NodeId::new(1090, 1).unwrap();

        space.add_rigid_body(
            box_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(5.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            box_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(1.0),
            },
            0.0,
            0.0,
            1,
            1,
        );

        let state = space.direct_state();

        let hit = state
            .intersect_ray(Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0), 1, &[])
            .expect("hits box");
        assert_eq!(hit.body_id, Some(box_id));
        assert!((hit.distance - 4.0).abs() < 1e-2);
        assert_eq!(hit.normal, Vec3::NEG_X);

        let hit_excluded = state.intersect_ray(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            1,
            &[box_id],
        );
        assert!(hit_excluded.is_none());
    }

    #[test]
    fn rapier3d_direct_space_state_point_and_shapecast() {
        let mut space = RapierSpace3D::new();
        let ball_id = NodeId::new(1100, 1).unwrap();

        space.add_rigid_body(
            ball_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(10.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(ball_id, ShapeConfig3D::Ball { radius: 2.0 }, 0.0, 0.0, 1, 1);

        let state = space.direct_state();

        let pt_hits = state.intersect_point(Vec3::new(10.0, 0.0, 0.0), 1, &[]);
        assert_eq!(pt_hits.len(), 1);
        assert_eq!(pt_hits[0].body_id, Some(ball_id));

        let sphere_shape = r3d::SharedShape::ball(1.0);
        let shape_hit = state
            .cast_shape(
                &sphere_shape,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(20.0, 0.0, 0.0),
                1,
                &[],
            )
            .expect("sweep hits ball");
        assert!((shape_hit.distance - 7.0).abs() < 1e-2);
        assert_eq!(shape_hit.body_id, Some(ball_id));

        let (safe, unsafe_f) = state.cast_motion(
            &sphere_shape,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(20.0, 0.0, 0.0),
            1,
            &[],
        );
        assert!(safe < unsafe_f);
        assert!((unsafe_f - 0.35).abs() < 1e-2);
    }

    #[test]
    fn rapier2d_direct_space_state_queries() {
        let mut space = RapierSpace2D::new();
        let box_id = NodeId::new(1110, 1).unwrap();

        space.add_rigid_body(
            box_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Fixed,
                position: [5.0, 0.0],
                ..Default::default()
            },
        );
        space.add_collider(
            box_id,
            ShapeConfig2D::Cuboid {
                half_extents: [1.0, 1.0],
            },
            0.0,
            0.0,
            1,
            1,
        );

        let state = space.direct_state();
        let hit = state
            .intersect_ray([0.0, 0.0], [10.0, 0.0], 1, &[])
            .expect("2d ray hits box");
        assert_eq!(hit.body_id, Some(box_id));
        assert!((hit.distance - 4.0).abs() < 1e-2);

        let pt_hits = state.intersect_point([5.0, 0.0], 1, &[]);
        assert_eq!(pt_hits.len(), 1);

        let shape = r2d::SharedShape::ball(0.5);
        let shape_hit = state
            .cast_shape(&shape, [0.0, 0.0], [10.0, 0.0], 1, &[])
            .expect("2d sweep hits");
        assert!((shape_hit.distance - 3.5).abs() < 1e-2);
    }

    #[test]
    fn rapier3d_collider_shapes_creation_and_simulation() {
        let mut space = RapierSpace3D::new();

        let cuboid_id = NodeId::new(1120, 1).unwrap();
        space.add_rigid_body(cuboid_id, &RigidBodyConfig3D::default());
        space.add_collider(
            cuboid_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(1.0),
            },
            0.1,
            0.5,
            1,
            1,
        );

        let capsule_id = NodeId::new(1121, 1).unwrap();
        space.add_rigid_body(capsule_id, &RigidBodyConfig3D::default());
        space.add_collider(
            capsule_id,
            ShapeConfig3D::CapsuleY {
                half_height: 1.0,
                radius: 0.5,
            },
            0.1,
            0.5,
            1,
            1,
        );

        let cylinder_id = NodeId::new(1122, 1).unwrap();
        space.add_rigid_body(cylinder_id, &RigidBodyConfig3D::default());
        space.add_collider(
            cylinder_id,
            ShapeConfig3D::Cylinder {
                half_height: 1.0,
                radius: 0.5,
            },
            0.1,
            0.5,
            1,
            1,
        );

        let hull_id = NodeId::new(1123, 1).unwrap();
        space.add_rigid_body(hull_id, &RigidBodyConfig3D::default());
        space.add_collider(
            hull_id,
            ShapeConfig3D::ConvexHull {
                points: vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z],
            },
            0.1,
            0.5,
            1,
            1,
        );

        let hf_id = NodeId::new(1124, 1).unwrap();
        space.add_rigid_body(hf_id, &RigidBodyConfig3D::default());
        space.add_collider(
            hf_id,
            ShapeConfig3D::HeightField {
                nrows: 2,
                ncols: 2,
                heights: vec![0.0, 1.0, 1.0, 0.0],
                scale: Vec3::ONE,
            },
            0.1,
            0.5,
            1,
            1,
        );

        let trimesh_id = NodeId::new(1125, 1).unwrap();
        space.add_rigid_body(trimesh_id, &RigidBodyConfig3D::default());
        space.add_collider(
            trimesh_id,
            ShapeConfig3D::TriMesh {
                vertices: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                indices: vec![[0, 1, 2]],
            },
            0.1,
            0.5,
            1,
            1,
        );

        space.step(1.0 / 60.0);
        assert_eq!(space.colliders.len(), 6);
    }

    #[test]
    fn rapier3d_world_boundary_plane_and_compound_shapes() {
        let mut space = RapierSpace3D::new();

        // Infinite WorldBoundaryPlane at Y = 2.5
        let plane_id = NodeId::new(1200, 1).unwrap();
        space.add_rigid_body(
            plane_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        space.add_collider(
            plane_id,
            ShapeConfig3D::WorldBoundaryPlane {
                normal: Vec3::Y,
                d: 2.5,
            },
            0.0,
            0.5,
            1,
            1,
        );

        let ball_id = NodeId::new(1201, 1).unwrap();
        space.add_rigid_body(
            ball_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 5.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(ball_id, ShapeConfig3D::Ball { radius: 0.5 }, 0.0, 0.5, 1, 1);

        // Nested Compound shape (L-bracket)
        let compound_id = NodeId::new(1202, 1).unwrap();
        space.add_rigid_body(
            compound_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(10.0, 3.0, 0.0),
                ..Default::default()
            },
        );
        let compound_shape = ShapeConfig3D::Compound(vec![
            (
                Vec3::ZERO,
                Quat::IDENTITY,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::new(1.0, 0.25, 1.0),
                },
            ),
            (
                Vec3::new(0.75, 1.0, 0.0),
                Quat::IDENTITY,
                ShapeConfig3D::Compound(vec![(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    ShapeConfig3D::Cuboid {
                        half_extents: Vec3::new(0.25, 1.0, 1.0),
                    },
                )]),
            ),
        ]);
        space.add_collider(compound_id, compound_shape, 0.0, 0.5, 1, 1);

        for _ in 0..120 {
            space.step(1.0 / 60.0);
        }

        let pos = space.get_body_position(ball_id).unwrap();
        assert!(
            (pos.y - 3.0).abs() < 0.06,
            "ball should settle on WorldBoundaryPlane y=2.5 with radius=0.5 -> y~=3.0, got {}",
            pos.y
        );

        // Raycast hits the vertical arm of the compound L-bracket
        let hit = space
            .direct_state()
            .intersect_ray(Vec3::new(8.0, 4.0, 0.0), Vec3::new(13.0, 4.0, 0.0), 1, &[])
            .expect("ray should hit vertical arm of compound L-bracket");
        assert_eq!(hit.body_id, Some(compound_id));
        assert!((hit.point.x - 10.5).abs() < 0.05);
    }

    #[test]
    fn rapier2d_world_boundary_compound_and_separation_ray_shapes() {
        let mut space = RapierSpace2D::new();
        let plane_id = NodeId::new(1210, 1).unwrap();
        space.add_rigid_body(
            plane_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Fixed,
                position: [0.0, 0.0],
                ..Default::default()
            },
        );
        space.add_collider(
            plane_id,
            ShapeConfig2D::WorldBoundary {
                normal: [0.0, 1.0],
                d: 1.5,
            },
            0.0,
            0.5,
            1,
            1,
        );

        let ball_id = NodeId::new(1211, 1).unwrap();
        space.add_rigid_body(
            ball_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Dynamic,
                position: [0.0, 4.0],
                ..Default::default()
            },
        );
        space.add_collider(ball_id, ShapeConfig2D::Ball { radius: 0.5 }, 0.0, 0.5, 1, 1);

        let comp = ShapeConfig2D::Compound(vec![
            ([0.0, 0.5], 0.0, ShapeConfig2D::Ball { radius: 0.3 }),
            (
                [0.0, 0.4],
                0.0,
                ShapeConfig2D::SeparationRay {
                    length: 0.5,
                    slide_on_slope: false,
                },
            ),
        ]);
        assert_eq!(comp.extract_separation_rays().len(), 1);
        assert!(comp.to_solid_shared_shape().is_some());

        for _ in 0..120 {
            space.step(1.0 / 60.0);
        }

        let pos = space.get_body_position(ball_id).unwrap();
        assert!(
            (pos[1] - 2.0).abs() < 0.06,
            "2D ball should settle on WorldBoundary y=1.5 with radius=0.5 -> y~=2.0, got {}",
            pos[1]
        );
    }

    #[test]
    fn rapier3d_live_contact_and_area_events() {
        let mut space = RapierSpace3D::new();
        let floor_id = NodeId::new(1220, 1).unwrap();
        let box_id = NodeId::new(1221, 1).unwrap();
        let area_id = NodeId::new(1222, 1).unwrap();

        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(10.0, 0.5, 10.0),
            },
            0.0,
            0.5,
            1,
            1,
        );

        space.add_rigid_body(
            box_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 1.5, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            box_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.4),
            },
            0.0,
            0.5,
            1,
            1,
        );

        // Sensor Area3D sitting at Y = [0.0, 1.0]
        space.add_area_3d(
            area_id,
            Vec3::new(0.0, 0.5, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(2.0, 0.5, 2.0),
            },
            Area3DOverrideConfig::default(),
        );

        for _ in 0..60 {
            space.step(1.0 / 60.0);
        }

        let contacts = space.drain_contact_events();
        assert!(
            contacts
                .iter()
                .any(|e| matches!(e, PhysicsContactEvent3D::ContactStarted { .. })),
            "expected ContactStarted event when dynamic box lands on floor"
        );
        let areas = space.drain_area_events();
        assert!(
            areas.contains(&AreaEvent::BodyEntered {
                area_id,
                body_id: box_id
            }),
            "expected AreaEvent::BodyEntered for box entering Area3D, got {areas:?}"
        );
        assert!(space.get_area_overlapping_bodies(area_id).contains(&box_id));

        // Launch box high out of contact & out of area
        space.set_body_velocity(box_id, Vec3::new(0.0, 20.0, 0.0));
        for _ in 0..30 {
            space.step(1.0 / 60.0);
        }

        let contacts_after = space.drain_contact_events();
        assert!(
            contacts_after
                .iter()
                .any(|e| matches!(e, PhysicsContactEvent3D::ContactEnded { .. })),
            "expected ContactEnded event after launching box off floor"
        );
        let areas_after = space.drain_area_events();
        assert!(
            areas_after.contains(&AreaEvent::BodyExited {
                area_id,
                body_id: box_id
            }),
            "expected AreaEvent::BodyExited after box exits Area3D, got {areas_after:?}"
        );
    }

    #[test]
    fn rapier3d_one_way_platform_and_collision_exceptions() {
        let mut space = RapierSpace3D::new();
        let plat_id = NodeId::new(1230, 1).unwrap();
        let ball_id = NodeId::new(1231, 1).unwrap();

        // Thin one-way platform at Y = 2.0 (top surface Y = 2.1)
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
                half_extents: Vec3::new(5.0, 0.1, 5.0),
            },
            0.0,
            0.5,
            1,
            1,
            OneWayCollisionConfig3D::default(),
        );

        // Dynamic ball starts below the platform and launches upward
        space.add_rigid_body(
            ball_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 0.5, 0.0),
                linear_velocity: Vec3::new(0.0, 9.5, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            ball_id,
            ShapeConfig3D::Ball { radius: 0.35 },
            0.0,
            0.5,
            1,
            1,
        );

        let mut max_y = 0.0_f32;
        for _ in 0..160 {
            space.step(1.0 / 60.0);
            let y = space.get_body_position(ball_id).unwrap().y;
            max_y = max_y.max(y);
        }

        let final_y = space.get_body_position(ball_id).unwrap().y;
        assert!(
            max_y > 3.0,
            "ball should pass upward through one-way platform: max_y = {max_y}"
        );
        assert!(
            (2.35..=2.65).contains(&final_y),
            "ball should land and rest solidly on top of one-way platform (y~=2.45), got {final_y}"
        );

        // Collision exception pair test: two bodies flying toward each other pass through untouched
        let a_id = NodeId::new(1232, 1).unwrap();
        let b_id = NodeId::new(1233, 1).unwrap();
        space.add_rigid_body(
            a_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(20.0, 5.0, 0.0),
                linear_velocity: Vec3::new(5.0, 0.0, 0.0),
                gravity_scale: 0.0,
                ..Default::default()
            },
        );
        space.add_collider(a_id, ShapeConfig3D::Ball { radius: 0.5 }, 0.0, 0.0, 1, 1);

        space.add_rigid_body(
            b_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(22.0, 5.0, 0.0),
                linear_velocity: Vec3::new(-5.0, 0.0, 0.0),
                gravity_scale: 0.0,
                ..Default::default()
            },
        );
        space.add_collider(b_id, ShapeConfig3D::Ball { radius: 0.5 }, 0.0, 0.0, 1, 1);
        space.add_collision_exception(a_id, b_id);

        for _ in 0..30 {
            space.step(1.0 / 60.0);
        }
        assert!(space.get_body_position(a_id).unwrap().x > 22.0);
        assert!(space.get_body_position(b_id).unwrap().x < 20.0);
    }

    #[test]
    fn rapier3d_area3d_space_overrides_gravity_damping_buoyancy_wind() {
        let mut space = RapierSpace3D::new();

        // 1. Zero-gravity Replace zone at X = 0
        let zero_g_area = NodeId::new(1240, 1).unwrap();
        space.add_area_3d(
            zero_g_area,
            Vec3::new(0.0, 5.0, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(3.0),
            },
            Area3DOverrideConfig {
                priority: 10,
                gravity_space_override: SpaceOverrideMode::Replace,
                gravity: 0.0,
                ..Default::default()
            },
        );
        let float_body = NodeId::new(1241, 1).unwrap();
        space.add_rigid_body(
            float_body,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 5.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            float_body,
            ShapeConfig3D::Ball { radius: 0.3 },
            0.0,
            0.0,
            1,
            1,
        );

        // 2. Wind + Combine gravity zone at X = 20 (wide tunnel along X so ball stays inside for 1.5s)
        let wind_area = NodeId::new(1242, 1).unwrap();
        space.add_area_3d(
            wind_area,
            Vec3::new(25.0, 5.0, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(12.0, 5.0, 5.0),
            },
            Area3DOverrideConfig {
                priority: 5,
                gravity_space_override: SpaceOverrideMode::Combine,
                gravity_direction: Vec3::Y,
                gravity: 9.81, // cancels -9.81 world gravity when combined!
                wind: Some(AreaWindZone3D {
                    direction: Vec3::X,
                    force_magnitude: 12.0,
                    attenuation_factor: 0.0,
                    turbulence_amplitude: 0.0,
                    turbulence_frequency: 1.0,
                }),
                ..Default::default()
            },
        );
        let wind_body = NodeId::new(1243, 1).unwrap();
        space.add_rigid_body(
            wind_body,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(20.0, 5.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            wind_body,
            ShapeConfig3D::Ball { radius: 0.3 },
            0.0,
            0.0,
            1,
            1,
        );

        // 3. Buoyancy water pool at X = 40 (surface at Y = 0.0)
        let water_area = NodeId::new(1244, 1).unwrap();
        space.add_area_3d(
            water_area,
            Vec3::new(40.0, -5.0, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(6.0, 5.0, 6.0),
            },
            Area3DOverrideConfig {
                priority: 1,
                buoyancy: Some(AreaBuoyancyZone3D {
                    fluid_density: 1000.0,
                    surface_y: 0.0,
                    linear_drag: 3.0,
                    angular_drag: 2.0,
                    flow_velocity: Vec3::ZERO,
                }),
                ..Default::default()
            },
        );
        // Light cube (vol = 1 m^3, mass ~ 400 kg < 1000 kg water) -> floats near surface Y=0
        let wood_cube = NodeId::new(1245, 1).unwrap();
        space.add_rigid_body(
            wood_cube,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(38.0, -2.0, 0.0),
                mass: 400.0,
                ..Default::default()
            },
        );
        space.add_collider(
            wood_cube,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // Heavy cube (vol = 1 m^3, mass ~ 2500 kg > 1000 kg water) -> sinks
        let steel_cube = NodeId::new(1246, 1).unwrap();
        space.add_rigid_body(
            steel_cube,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(42.0, -1.0, 0.0),
                mass: 2500.0,
                ..Default::default()
            },
        );
        space.add_collider(
            steel_cube,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            0.0,
            0.0,
            1,
            1,
        );

        // 4. High-damping mud zone at X = 60
        let mud_area = NodeId::new(1247, 1).unwrap();
        space.add_area_3d(
            mud_area,
            Vec3::new(60.0, 5.0, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(4.0),
            },
            Area3DOverrideConfig {
                priority: 1,
                gravity_space_override: SpaceOverrideMode::Replace,
                gravity: 0.0,
                linear_damp_space_override: SpaceOverrideMode::Replace,
                linear_damp: 10.0,
                ..Default::default()
            },
        );
        let mud_body = NodeId::new(1248, 1).unwrap();
        space.add_rigid_body(
            mud_body,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(60.0, 5.0, 0.0),
                linear_velocity: Vec3::new(10.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            mud_body,
            ShapeConfig3D::Ball { radius: 0.3 },
            0.0,
            0.0,
            1,
            1,
        );

        for _ in 0..90 {
            space.step(1.0 / 60.0);
        }

        // Verify zero-gravity body stayed at Y = 5.0
        let fp = space.get_body_position(float_body).unwrap();
        assert!(
            (fp.y - 5.0).abs() < 0.05,
            "zero-g body should stay at y=5.0, got {}",
            fp.y
        );

        // Verify wind + combine-gravity body stayed level in Y and accelerated +X
        let wp = space.get_body_position(wind_body).unwrap();
        assert!(
            (wp.y - 5.0).abs() < 0.1,
            "combine gravity should cancel -9.81, got y={}",
            wp.y
        );
        assert!(
            wp.x > 25.0,
            "wind zone should accelerate body +X, got x={}",
            wp.x
        );

        // Verify buoyancy: wood floated up toward surface (Y > -0.5), steel sank below -4.0
        let wood_y = space.get_body_position(wood_cube).unwrap().y;
        let steel_y = space.get_body_position(steel_cube).unwrap().y;
        assert!(
            wood_y > -0.6 && wood_y < 0.8,
            "wood cube should float near y=0, got {wood_y}"
        );
        assert!(steel_y < -3.0, "steel cube should sink, got {steel_y}");

        // Verify damping zone drastically slowed mud_body from 10 m/s
        let mud_vx = space.get_body_velocity(mud_body).unwrap().x;
        assert!(
            mud_vx < 1.0,
            "high linear_damp override should slow body below 1 m/s, got {mud_vx}"
        );
    }

    #[test]
    fn rapier2d_one_way_platform_events_and_area2d() {
        let mut space = RapierSpace2D::new();
        let plat_id = NodeId::new(1250, 1).unwrap();
        let ball_id = NodeId::new(1251, 1).unwrap();
        let area_id = NodeId::new(1252, 1).unwrap();

        space.add_rigid_body(
            plat_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Fixed,
                position: [0.0, 2.0],
                ..Default::default()
            },
        );
        space.add_one_way_collider(
            plat_id,
            ShapeConfig2D::Cuboid {
                half_extents: [15.0, 0.1],
            },
            0.0,
            0.5,
            1,
            1,
            OneWayCollisionConfig2D::default(),
        );

        space.add_area_2d(
            area_id,
            [0.0, 3.0],
            0.0,
            ShapeConfig2D::Cuboid {
                half_extents: [4.0, 1.0],
            },
            Area2DOverrideConfig {
                wind: Some(AreaWindZone2D {
                    direction: [1.0, 0.0],
                    force_magnitude: 4.0,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );

        space.add_rigid_body(
            ball_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Dynamic,
                position: [0.0, 0.5],
                linear_velocity: [0.0, 9.5],
                ..Default::default()
            },
        );
        space.add_collider(
            ball_id,
            ShapeConfig2D::Ball { radius: 0.35 },
            0.0,
            0.5,
            1,
            1,
        );

        let mut max_y = 0.0_f32;
        for _ in 0..160 {
            space.step(1.0 / 60.0);
            max_y = max_y.max(space.get_body_position(ball_id).unwrap()[1]);
        }

        let pos = space.get_body_position(ball_id).unwrap();
        assert!(
            max_y > 3.0,
            "2D ball should pass upward through one-way platform"
        );
        assert!(
            (2.35..=2.65).contains(&pos[1]),
            "2D ball should land on top, got {}",
            pos[1]
        );
        assert!(
            pos[0] > 0.3,
            "2D wind Area2D should push ball +X, got {}",
            pos[0]
        );
        assert!(space.drain_area_events().contains(&AreaEvent::BodyEntered {
            area_id,
            body_id: ball_id
        }));
        assert!(
            space
                .drain_contact_events()
                .iter()
                .any(|e| matches!(e, PhysicsContactEvent2D::ContactStarted { .. }))
        );
    }

    #[test]
    fn rapier3d_area_acts_on_every_body_its_mask_names() {
        let mut space = RapierSpace3D::new();
        // The area looks for bodies on layer 2.
        let area_a = NodeId::new(9700, 1).unwrap();
        space.add_area_3d(
            area_a,
            Vec3::ZERO,
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(4.0),
            },
            Area3DOverrideConfig {
                collision_layer: 1,
                collision_mask: 2,
                gravity_space_override: SpaceOverrideMode::Replace,
                gravity: 0.0,
                wind: Some(AreaWindZone3D {
                    direction: Vec3::X,
                    force_magnitude: 20.0,
                    attenuation_factor: 0.0,
                    turbulence_amplitude: 0.0,
                    turbulence_frequency: 1.0,
                }),
                ..Default::default()
            },
        );
        // On another layer, so the area leaves it alone, though the body looks for the area.
        let ignored_body = NodeId::new(9701, 1).unwrap();
        space.add_rigid_body(
            ignored_body,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(-1.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            ignored_body,
            ShapeConfig3D::Ball { radius: 0.3 },
            0.0,
            0.0,
            4,
            1,
        );
        // On layer 2 but looking for nothing itself: the area still acts on it, on every tick.
        let one_sided_body = NodeId::new(9703, 1).unwrap();
        space.add_rigid_body(
            one_sided_body,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 2.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            one_sided_body,
            ShapeConfig3D::Ball { radius: 0.3 },
            0.0,
            0.0,
            2,
            0,
        );
        // On layer 2 and looking for the area.
        let matched_body = NodeId::new(9702, 1).unwrap();
        space.add_rigid_body(
            matched_body,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(1.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            matched_body,
            ShapeConfig3D::Ball { radius: 0.3 },
            0.0,
            0.0,
            2,
            1,
        );

        let mut prev_matched_vx = 0.0_f32;
        for tick in 0..6 {
            space.step(1.0 / 60.0);
            let iv = space.get_body_velocity(ignored_body).unwrap();
            let mv = space.get_body_velocity(matched_body).unwrap();
            let ov = space.get_body_velocity(one_sided_body).unwrap();
            assert!(
                (ov - mv).length() < 1e-4,
                "tick {tick}: both bodies on layer 2 feel the same area, got {ov} and {mv}"
            );
            assert!(
                iv.x.abs() < 1e-5,
                "tick {tick}: body on another layer must not receive wind, got vx={}",
                iv.x
            );
            assert!(
                iv.y < -0.1 * (tick + 1) as f32,
                "tick {tick}: body on another layer must still fall under world gravity, got vy={}",
                iv.y
            );
            assert!(
                mv.x > prev_matched_vx + 0.1,
                "tick {tick}: body on layer 2 must accelerate +X under wind, got vx={} prev={}",
                mv.x,
                prev_matched_vx
            );
            assert!(
                mv.y.abs() < 1e-4,
                "tick {tick}: body on layer 2 must stay in zero-G, got vy={}",
                mv.y
            );
            prev_matched_vx = mv.x;
        }
    }

    #[test]
    fn rapier3d_fast_body_feels_a_thin_area_it_crosses() {
        let mut space = RapierSpace3D::new();
        let area = NodeId::new(9720, 1).unwrap();
        space.add_area_3d(
            area,
            Vec3::ZERO,
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(0.1, 5.0, 5.0),
            },
            Area3DOverrideConfig {
                wind: Some(AreaWindZone3D {
                    direction: Vec3::Z,
                    force_magnitude: 60.0,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        let body = NodeId::new(9721, 1).unwrap();
        space.add_rigid_body(
            body,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(-3.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(body, ShapeConfig3D::Ball { radius: 0.3 }, 0.0, 0.0, 1, 1);
        // One metre a step: inside the area at exactly one step.
        space.set_body_velocity(body, Vec3::X * 60.0);
        for _ in 0..6 {
            space.step(1.0 / 60.0);
        }
        let v = space.get_body_velocity(body).unwrap();
        assert!((v.z - 1.0).abs() < 0.05, "one step of wind, got {v}");
    }

    #[test]
    fn rapier3d_area_wakes_sleeping_body_on_dirty_tick() {
        let mut space = RapierSpace3D::new();
        let body_id = NodeId::new(9710, 1).unwrap();
        space.add_rigid_body(
            body_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 2.0, 0.0),
                sleeping: true,
                ..Default::default()
            },
        );
        space.add_collider(
            body_id,
            ShapeConfig3D::Ball { radius: 0.3 },
            0.0,
            0.0,
            1,
            1,
        );
        let rb_h = space.node_to_body[&body_id];
        assert!(space.bodies[rb_h].is_sleeping());

        let area_id = NodeId::new(9711, 1).unwrap();
        space.add_area_3d(
            area_id,
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(3.0),
            },
            Area3DOverrideConfig {
                wind: Some(AreaWindZone3D {
                    direction: Vec3::X,
                    force_magnitude: 15.0,
                    attenuation_factor: 0.0,
                    turbulence_amplitude: 0.0,
                    turbulence_frequency: 1.0,
                }),
                ..Default::default()
            },
        );

        space.step(1.0 / 60.0);
        assert!(
            !space.bodies[rb_h].is_sleeping(),
            "newly spawned wind area must wake overlapping sleeping body on dirty tick"
        );
        let v = space.get_body_velocity(body_id).unwrap();
        assert!(
            v.x > 0.1,
            "woken body should accelerate under wind on dirty tick, got vx={}",
            v.x
        );
    }

    fn build_256_box_8_area_space(overlap_boxes: bool) -> (RapierSpace3D, Vec<NodeId>) {
        let mut space = RapierSpace3D::new();
        let floor_id = NodeId::new(9000, 1).unwrap();
        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(40.0, 0.5, 40.0),
            },
            0.1,
            0.6,
            1,
            1,
        );

        let area_x_offset = if overlap_boxes { 0.0 } else { 500.0 };
        for a in 0..8usize {
            let ax = area_x_offset + ((a % 4) as f32 - 1.5) * 6.0;
            let az = area_x_offset + ((a / 4) as f32 - 0.5) * 8.0;
            let area_id = NodeId::new(9100 + a as u32, 1).unwrap();
            let cfg = match a % 4 {
                0 => Area3DOverrideConfig {
                    priority: 1,
                    gravity_space_override: SpaceOverrideMode::Combine,
                    gravity_direction: Vec3::Y,
                    gravity: 2.0,
                    ..Default::default()
                },
                1 => Area3DOverrideConfig {
                    priority: 2,
                    wind: Some(AreaWindZone3D {
                        direction: Vec3::X,
                        force_magnitude: 2.5,
                        attenuation_factor: 0.0,
                        turbulence_amplitude: 0.0,
                        turbulence_frequency: 1.0,
                    }),
                    ..Default::default()
                },
                2 => Area3DOverrideConfig {
                    priority: 1,
                    buoyancy: Some(AreaBuoyancyZone3D {
                        fluid_density: 300.0,
                        surface_y: 2.0,
                        linear_drag: 1.5,
                        angular_drag: 1.0,
                        flow_velocity: Vec3::ZERO,
                    }),
                    ..Default::default()
                },
                _ => Area3DOverrideConfig {
                    priority: 1,
                    linear_damp_space_override: SpaceOverrideMode::Replace,
                    linear_damp: 0.8,
                    angular_damp_space_override: SpaceOverrideMode::Replace,
                    angular_damp: 0.5,
                    ..Default::default()
                },
            };
            space.add_area_3d(
                area_id,
                Vec3::new(ax, 1.5, az),
                Quat::IDENTITY,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::new(2.5, 2.5, 3.0),
                },
                cfg,
            );
        }

        let mut bodies = Vec::with_capacity(256);
        for i in 0..256usize {
            let ix = i % 8;
            let iz = (i / 8) % 8;
            let iy = i / 64;
            let pos = Vec3::new(
                (ix as f32 - 3.5) * 2.4,
                0.8 + iy as f32 * 1.4,
                (iz as f32 - 3.5) * 2.4,
            );
            let id = NodeId::new(9200 + i as u32, 1).unwrap();
            space.add_rigid_body(
                id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Dynamic,
                    position: pos,
                    mass: 5.0 + (i % 5) as f32 * 2.0,
                    ..Default::default()
                },
            );
            space.add_collider(
                id,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::splat(0.4),
                },
                0.15,
                0.5,
                1,
                1,
            );
            bodies.push(id);
        }
        (space, bodies)
    }

    #[test]
    #[ignore = "explicit release timing benchmark"]
    fn bench_256_boxes_8_areas_step_us() {
        use std::hint::black_box;
        use std::time::Instant;

        for (label, overlap) in [("overlap", true), ("sparse_distant", false)] {
            let mut run_p50s = Vec::with_capacity(3);
            let mut run_mins = Vec::with_capacity(3);
            let mut run_p99s = Vec::with_capacity(3);
            let mut last_digest = 0u64;
            for _ in 0..3 {
                let (mut space, bodies) = build_256_box_8_area_space(overlap);
                let mut ticks = Vec::with_capacity(300);
                for _ in 0..300 {
                    let t0 = Instant::now();
                    space.step(black_box(1.0 / 60.0));
                    ticks.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
                }
                ticks.sort_by(|a, b| a.total_cmp(b));
                run_mins.push(ticks[0]);
                run_p50s.push(ticks[ticks.len() / 2]);
                run_p99s.push(ticks[(ticks.len() * 99) / 100]);
                let mut d = 0xcbf29ce484222325_u64;
                for id in bodies {
                    let p = space.get_body_position(id).unwrap();
                    for c in [p.x, p.y, p.z] {
                        d ^= c.to_bits() as u64;
                        d = d.wrapping_mul(0x100000001b3);
                    }
                }
                last_digest = black_box(d);
            }
            run_mins.sort_by(|a, b| a.total_cmp(b));
            run_p50s.sort_by(|a, b| a.total_cmp(b));
            run_p99s.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH_256_8[{label}] min={:.1}us p50={:.1}us p99={:.1}us digest=0x{last_digest:016x}",
                run_mins[1], run_p50s[1], run_p99s[1]
            );
        }

        // Also benchmark RapierBackend3D::step (includes world_state sync) on 64 boxes.
        let mut backend_p50s = Vec::with_capacity(3);
        let mut backend_mins = Vec::with_capacity(3);
        let mut backend_p99s = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut space = RapierSpace3D::new();
            let floor_id = NodeId::new(9500, 1).unwrap();
            space.add_rigid_body(
                floor_id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Fixed,
                    position: Vec3::new(0.0, -0.5, 0.0),
                    ..Default::default()
                },
            );
            space.add_collider(
                floor_id,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::new(20.0, 0.5, 20.0),
                },
                0.1,
                0.5,
                1,
                1,
            );
            for i in 0..64u32 {
                let id = NodeId::new(9600 + i, 1).unwrap();
                space.add_rigid_body(
                    id,
                    &RigidBodyConfig3D {
                        body_type: BodyType::Dynamic,
                        position: Vec3::new((i % 8) as f32 * 1.5 - 5.0, 1.0 + (i / 8) as f32, 0.0),
                        ..Default::default()
                    },
                );
                space.add_collider(
                    id,
                    ShapeConfig3D::Cuboid {
                        half_extents: Vec3::splat(0.4),
                    },
                    0.1,
                    0.5,
                    1,
                    1,
                );
            }
            let mut backend = RapierBackend3D::new(
                Arc::new(RwLock::new(space)),
                Arc::new(RwLock::new(PhysicsWorldState::new())),
            );
            let mut ticks = Vec::with_capacity(120);
            for _ in 0..120 {
                let t0 = Instant::now();
                backend.step(black_box(1.0 / 60.0));
                ticks.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            }
            ticks.sort_by(|a, b| a.total_cmp(b));
            backend_mins.push(ticks[0]);
            backend_p50s.push(ticks[ticks.len() / 2]);
            backend_p99s.push(ticks[(ticks.len() * 99) / 100]);
        }
        backend_mins.sort_by(|a, b| a.total_cmp(b));
        backend_p50s.sort_by(|a, b| a.total_cmp(b));
        backend_p99s.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH_BACKEND_64 min={:.1}us p50={:.1}us p99={:.1}us",
            backend_mins[1], backend_p50s[1], backend_p99s[1]
        );
    }

    #[test]
    fn wrap_angle_pi_is_o1_and_finite_guarded() {
        let pi = std::f32::consts::PI;
        assert_eq!(wrap_angle_pi(0.0), 0.0);
        for x in [pi, -pi, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle_pi(x);
            assert!(w.is_finite() && (-pi..=pi).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle_pi(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NAN), 0.0);
    }

    #[test]
    fn hotswap_sync_prunes_deleted_bodies_and_checks_ground_contact() {
        let mut space = RapierSpace3D::new();
        let floor_id = NodeId::new(9801, 1).unwrap();
        let box_id = NodeId::new(9802, 1).unwrap();
        let air_sleeper_id = NodeId::new(9803, 1).unwrap();

        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(10.0, 0.5, 10.0),
            },
            0.0,
            0.5,
            1,
            1,
        );

        space.add_rigid_body(
            box_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 0.52, 0.0),
                can_sleep: false,
                ..Default::default()
            },
        );
        space.add_collider(
            box_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            0.0,
            0.5,
            1,
            1,
        );

        space.add_rigid_body(
            air_sleeper_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(0.0, 12.0, 0.0),
                can_sleep: true,
                sleeping: true,
                ..Default::default()
            },
        );
        space.add_collider(
            air_sleeper_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            0.0,
            0.5,
            1,
            1,
        );

        for _ in 0..30 {
            space.step(1.0 / 60.0);
        }

        let mut world = PhysicsWorldState::new();
        HotswapPhysicsBridge3D::sync_rapier_to_world_state(&space, &mut world);
        assert!(
            world.get_body(box_id).unwrap().grounded,
            "awake dynamic box resting on floor must be grounded"
        );
        assert!(
            !world.get_body(air_sleeper_id).unwrap().grounded,
            "body sleeping in mid-air must not be grounded"
        );

        // Removing a body from Rapier must prune it from PhysicsWorldState on sync and extract.
        space.remove_rigid_body(air_sleeper_id);
        HotswapPhysicsBridge3D::sync_rapier_to_world_state(&space, &mut world);
        assert!(world.get_body(air_sleeper_id).is_none());

        let backend = RapierBackend3D::new(
            Arc::new(RwLock::new(space)),
            Arc::new(RwLock::new(world)),
        );
        let extracted = backend.extract_state();
        assert!(extracted.get_body(air_sleeper_id).is_none());
        assert!(extracted.get_body(box_id).unwrap().grounded);
    }

    #[test]
    fn rapier_server_add_inject_and_remove_lifecycle() {
        // (a) new_rapier() + add_body() + step() must preserve and simulate the body.
        let mut server = PhysicsServer3D::new_rapier();
        let added_id = NodeId::new(9810, 1).unwrap();
        let mut added = PhysicsBody3D::new(
            added_id,
            Vec3::new(1.0, 8.0, 2.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        added.velocity = Vec3::new(3.0, 0.0, 0.0);
        server.add_body(added);
        server.step(1.0 / 60.0);
        let after_add = server
            .get_body(added_id)
            .expect("add_body() body must survive step() on new_rapier()");
        assert!(after_add.position.x > 1.0);
        assert!(after_add.position.y < 8.0);
        assert_eq!(after_add.collider, Collider3D::Sphere { radius: 0.5 });

        // (b) inject_state() + step() must preserve newly injected bodies across snapshots and swaps.
        let injected_id = NodeId::new(9811, 1).unwrap();
        let mut injected_state = PhysicsWorldState::new();
        let mut injected = PhysicsBody3D::new(
            injected_id,
            Vec3::new(-2.0, 6.0, 0.0),
            Collider3D::Aabb {
                half_extents: Vec3::splat(0.4),
            },
        );
        injected.velocity = Vec3::new(0.0, 0.0, 4.0);
        injected_state.add_body(injected);
        server.inject_state(injected_state);
        server.step(1.0 / 60.0);
        let after_inject = server
            .get_body(injected_id)
            .expect("inject_state() body must survive step() on new_rapier()");
        assert!(after_inject.position.z > 0.0);
        assert!(server.extract_state().get_body(injected_id).is_some());
        let _ = server.hotswap_preserving_bodies(PhysicsBackendKind::StandardRigid);
        assert!(server.get_body(injected_id).is_some());

        // (c) Actual Rapier removal on a shared space must still prune stale world_state entries,
        // and re-injecting the same NodeId afterwards must restore it.
        let space = Arc::new(RwLock::new(RapierSpace3D::new()));
        let mut shared_server = PhysicsServer3D::new_rapier_with_space(space.clone());
        let removed_id = NodeId::new(9812, 1).unwrap();
        shared_server.add_body(PhysicsBody3D::new(
            removed_id,
            Vec3::new(0.0, 5.0, 0.0),
            Collider3D::Sphere { radius: 0.5 },
        ));
        shared_server.step(1.0 / 60.0);
        assert!(shared_server.get_body(removed_id).is_some());
        space.write().unwrap().remove_rigid_body(removed_id);
        shared_server.step(1.0 / 60.0);
        assert!(
            shared_server.get_body(removed_id).is_none(),
            "removed Rapier body must be pruned on step()"
        );

        let mut reinjected = PhysicsWorldState::new();
        reinjected.add_body(PhysicsBody3D::new(
            removed_id,
            Vec3::new(4.0, 7.0, 0.0),
            Collider3D::Sphere { radius: 0.5 },
        ));
        shared_server.inject_state(reinjected);
        shared_server.step(1.0 / 60.0);
        assert!(
            shared_server.get_body(removed_id).is_some(),
            "re-injected body reusing a previously removed NodeId must survive step()"
        );
    }

    /// Reference O(N^2) sync + extract mirroring the pre-optimization `world.get_body_mut` /
    /// `world.get_body` implementation for exact parity and release benchmark comparisons.
    fn baseline_sync_rapier_to_world_state(space: &RapierSpace3D, world: &mut PhysicsWorldState) {
        world.gravity = space.gravity;
        world.time_elapsed = space.time_elapsed;
        world.bodies.retain(|b| {
            space
                .node_to_body
                .get(&b.id)
                .is_some_and(|&h| space.bodies.get(h).is_some())
        });
        for (&node_id, &handle) in &space.node_to_body {
            let Some(rb) = space.bodies.get(handle) else {
                continue;
            };
            let (pos, vel, ang, grounded, final_mass, col_layer, col_mask, rest) =
                HotswapPhysicsBridge3D::body_state_from_rapier(space, node_id, rb);
            if let Some(b) = world.get_body_mut(node_id) {
                b.position = pos;
                b.velocity = vel;
                b.angular_velocity = ang;
                b.grounded = grounded;
                b.mass = final_mass;
                b.restitution = rest;
                b.collision_layer = col_layer;
                b.collision_mask = col_mask;
            } else {
                let mut new_body =
                    PhysicsBody3D::new(node_id, pos, Collider3D::Sphere { radius: 0.5 });
                new_body.velocity = vel;
                new_body.angular_velocity = ang;
                new_body.grounded = grounded;
                new_body.mass = final_mass;
                new_body.restitution = rest;
                new_body.collision_layer = col_layer;
                new_body.collision_mask = col_mask;
                world.add_body(new_body);
            }
        }
    }

    fn baseline_extract_state(
        space: &RapierSpace3D,
        world_guard: &PhysicsWorldState,
    ) -> PhysicsWorldState {
        let mut bodies = Vec::with_capacity(space.node_to_body.len());
        for (&node_id, &handle) in &space.node_to_body {
            let Some(rb) = space.bodies.get(handle) else {
                continue;
            };
            let (pos, vel, ang, grounded, final_mass, col_layer, col_mask, rest) =
                HotswapPhysicsBridge3D::body_state_from_rapier(space, node_id, rb);
            let collider = world_guard
                .get_body(node_id)
                .map_or(Collider3D::Sphere { radius: 0.5 }, |b| b.collider);
            let mut body = PhysicsBody3D::new(node_id, pos, collider);
            body.velocity = vel;
            body.angular_velocity = ang;
            body.grounded = grounded;
            body.mass = final_mass;
            body.restitution = rest;
            body.collision_layer = col_layer;
            body.collision_mask = col_mask;
            bodies.push(body);
        }
        PhysicsWorldState {
            bodies,
            static_aabbs: world_guard.static_aabbs.clone(),
            grind_rails: world_guard.grind_rails.clone(),
            areas: world_guard.areas.clone(),
            spring_joints: world_guard.spring_joints.clone(),
            distance_joints: world_guard.distance_joints.clone(),
            hinge_joints: world_guard.hinge_joints.clone(),
            gravity: space.gravity,
            time_elapsed: space.time_elapsed,
        }
    }

    fn build_2k_rapier_scene(body_count: usize) -> (RapierSpace3D, PhysicsWorldState) {
        let mut space = RapierSpace3D::new();
        let mut world = PhysicsWorldState::new();
        let floor_id = NodeId::new(1, 1).unwrap();
        space.add_rigid_body(
            floor_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        space.add_collider(
            floor_id,
            ShapeConfig3D::Cuboid {
                half_extents: Vec3::new(500.0, 0.5, 500.0),
            },
            0.0,
            0.5,
            1,
            1,
        );
        world.bodies.push(PhysicsBody3D::new(
            floor_id,
            Vec3::new(0.0, -0.5, 0.0),
            Collider3D::Aabb {
                half_extents: Vec3::new(500.0, 0.5, 500.0),
            },
        ));

        for i in 1..body_count {
            let id = NodeId::new((i + 1) as u32, 1).unwrap();
            let gx = (i % 50) as f32 * 2.5;
            let gz = (i / 50) as f32 * 2.5;
            let sleeping = i % 2 == 0;
            let pos = Vec3::new(gx, if sleeping { 0.5 } else { 3.0 + (i % 7) as f32 }, gz);
            space.add_rigid_body(
                id,
                &RigidBodyConfig3D {
                    body_type: BodyType::Dynamic,
                    position: pos,
                    can_sleep: true,
                    sleeping,
                    ..Default::default()
                },
            );
            space.add_collider(
                id,
                ShapeConfig3D::Cuboid {
                    half_extents: Vec3::splat(0.45),
                },
                0.1,
                0.5,
                1,
                1,
            );
            let collider = if i % 3 == 0 {
                Collider3D::Aabb {
                    half_extents: Vec3::splat(0.45),
                }
            } else {
                Collider3D::Sphere { radius: 0.45 }
            };
            world.bodies.push(PhysicsBody3D::new(id, pos, collider));
        }
        (space, world)
    }

    fn canonicalize_world_bodies(mut state: PhysicsWorldState) -> PhysicsWorldState {
        state.bodies.sort_by_key(|b| (b.id.index, b.id.generation));
        state
    }

    #[test]
    fn rapier_2k_body_sync_extract_and_restore_exact_parity() {
        let (space_a, world_a) = build_2k_rapier_scene(2_000);
        let (mut space_b, mut world_b) = build_2k_rapier_scene(2_000);

        let mut backend = RapierBackend3D::new(
            Arc::new(RwLock::new(space_a)),
            Arc::new(RwLock::new(world_a)),
        );

        for step_idx in 0..4 {
            backend.step(1.0 / 60.0);
            space_b.step(1.0 / 60.0);
            baseline_sync_rapier_to_world_state(&space_b, &mut world_b);

            if step_idx == 2 {
                // Remove a body and reverse world_state ordering to verify slot-cache invalidation.
                let drop_id = NodeId::new(42, 1).unwrap();
                backend.space().write().unwrap().remove_rigid_body(drop_id);
                space_b.remove_rigid_body(drop_id);
                backend.world_state.write().unwrap().bodies.reverse();
            }
        }

        let got_world = canonicalize_world_bodies(backend.world_state.read().unwrap().clone());
        let exp_world = canonicalize_world_bodies(world_b.clone());
        assert_eq!(got_world, exp_world, "synced world_state must match O(N^2) baseline exactly");

        let got_extract = canonicalize_world_bodies(backend.extract_state());
        let exp_extract = canonicalize_world_bodies(baseline_extract_state(&space_b, &world_b));
        assert_eq!(got_extract, exp_extract, "extract_state must match O(N^2) baseline exactly");

        // Verify sleeping body property mutations (e.g., restitution & collision mask) always sync.
        let sleeper_id = NodeId::new(3, 1).unwrap();
        {
            let sp_arc = backend.space();
            let mut sp = sp_arc.write().unwrap();
            if let Some(&ch) = sp.node_to_collider.get(&sleeper_id)
                && let Some(co) = sp.colliders.get_mut(ch)
            {
                co.set_restitution(0.87);
                co.set_collision_groups(r3d::InteractionGroups::new(
                    r3d::Group::from_bits_truncate(0b0101),
                    r3d::Group::from_bits_truncate(0b1010),
                    r3d::InteractionTestMode::And,
                ));
            }
        }
        backend.step(1.0 / 60.0);
        let synced_sleeper = backend
            .world_state
            .read()
            .unwrap()
            .get_body(sleeper_id)
            .cloned()
            .unwrap();
        assert!((synced_sleeper.restitution - 0.87).abs() < 1e-6);
        assert_eq!(synced_sleeper.collision_layer, 0b0101);
        assert_eq!(synced_sleeper.collision_mask, 0b1010);

        // Verify restore_world_state O(N+M) parity on 2,000 bodies.
        let snap = HotswapPhysicsBridge3D::snapshot_rapier(&space_b);
        let mut restored_new = PhysicsWorldState::new();
        HotswapPhysicsBridge3D::restore_world_state(&snap, &mut restored_new);
        assert_eq!(restored_new.bodies.len(), snap.bodies.len());
        let mut restored_existing = world_b.clone();
        HotswapPhysicsBridge3D::restore_world_state(&snap, &mut restored_existing);
        assert_eq!(
            canonicalize_world_bodies(restored_existing).bodies.len(),
            snap.bodies.len()
        );
    }

    #[test]
    #[ignore = "release timing benchmark; run with --release -- --ignored --nocapture"]
    fn bench_rapier_2k_body_sync_and_extract() {
        let (mut space, world_init) = build_2k_rapier_scene(2_000);
        // Settle bodies slightly so we have a realistic mix of awake + sleeping bodies.
        for _ in 0..5 {
            space.step(1.0 / 60.0);
        }

        // Measure BEFORE (O(N^2) baseline sync + extract)
        let mut world_bf = world_init.clone();
        baseline_sync_rapier_to_world_state(&space, &mut world_bf);
        let mut bf_us = Vec::new();
        for _ in 0..15 {
            let t0 = std::time::Instant::now();
            baseline_sync_rapier_to_world_state(
                std::hint::black_box(&space),
                std::hint::black_box(&mut world_bf),
            );
            let ex = baseline_extract_state(
                std::hint::black_box(&space),
                std::hint::black_box(&world_bf),
            );
            std::hint::black_box(ex);
            bf_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        bf_us.sort_by(f64::total_cmp);

        // Measure AFTER (O(N) slot-cached sync + extract)
        let backend = RapierBackend3D::new(
            Arc::new(RwLock::new(space)),
            Arc::new(RwLock::new(world_init)),
        );
        {
            let sp = backend.space.read().unwrap();
            let mut w = backend.world_state.write().unwrap();
            let mut cache = backend.body_slot_cache.write().unwrap();
            HotswapPhysicsBridge3D::sync_rapier_to_world_state_cached(&sp, &mut w, &mut cache);
        }
        let mut opt_us = Vec::new();
        for _ in 0..21 {
            let t0 = std::time::Instant::now();
            {
                let sp = backend.space.read().unwrap();
                let mut w = backend.world_state.write().unwrap();
                let mut cache = backend.body_slot_cache.write().unwrap();
                HotswapPhysicsBridge3D::sync_rapier_to_world_state_cached(
                    std::hint::black_box(&sp),
                    std::hint::black_box(&mut w),
                    std::hint::black_box(&mut cache),
                );
            }
            let ex = backend.extract_state();
            std::hint::black_box(ex);
            opt_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        opt_us.sort_by(f64::total_cmp);

        let bf_p50 = bf_us[bf_us.len() / 2];
        let bf_p99 = bf_us[(bf_us.len() - 1) * 99 / 100];
        let opt_p50 = opt_us[opt_us.len() / 2];
        let opt_p99 = opt_us[(opt_us.len() - 1) * 99 / 100];
        eprintln!(
            "BENCH_RAPIER_2K_SYNC_EXTRACT: bodies=2000 BEFORE_us(min={:.1}, p50={:.1}, p99={:.1}) AFTER_us(min={:.1}, p50={:.1}, p99={:.1}) speedup={:.1}x",
            bf_us[0],
            bf_p50,
            bf_p99,
            opt_us[0],
            opt_p50,
            opt_p99,
            bf_p50 / opt_p50,
        );
    }
}
