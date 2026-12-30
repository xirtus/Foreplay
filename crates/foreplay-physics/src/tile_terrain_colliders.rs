//! Live Rapier `VehicleBody3D` / `VehicleWheel3D`, Greedy-Meshed `TileMapLayer` / `GridMap`
//! Compound Colliders, and Streaming Chunked `HeightMapShape3D` Terrain Colliders.
//!
//! Clean-room **MPL-2.0** implementation (zero `unsafe`) completing Godot 4 / Jolt physics
//! parity over `RapierSpace3D` and `RapierSpace2D`:
//! 1. **Live `VehicleBody3D` & `VehicleWheel3D` coupled to `RapierSpace3D`**
//!    (`Mirrors VehicleBody3D / VehicleWheel3D (scene/3d/physics/vehicle_body_3d.cpp)`):
//!    multi-wheel raycast and sphere-cast suspension against `RapierSpace3D::direct_state()`,
//!    asymmetric compression/rebound spring-damper forces, Ackermann steering geometry,
//!    Pacejka Magic Formula longitudinal traction + lateral cornering stiffness with elliptic
//!    friction-circle clamping, left/right anti-roll stabilizer bars, brake & handbrake
//!    dynamics, and direct force/impulse application onto dynamic `RapierSpace3D` rigid bodies
//!    (with equal-and-opposite reaction impulses onto dynamic surfaces underneath).
//! 2. **Greedy-Meshed `TileMapLayer` (2D) & `GridMap` (3D) Compound Colliders**
//!    (`Mirrors TileMapLayer (scene/2d/tile_map_layer.cpp)` and `GridMap (modules/gridmap/grid_map.cpp)`):
//!    deterministic maximal-rectangle (2D) and maximal-cuboid (3D) voxel/tile coalescing into
//!    minimal `ShapeConfig2D::Compound` / `ShapeConfig3D::Compound` AABB hulls (10x–50x+ collider
//!    reduction with 100% geometric occupancy equivalence).
//! 3. **Streaming Chunked `HeightMapShape3D` Terrain Colliders**
//!    (`Mirrors HeightMapShape3D (scene/resources/3d/height_map_shape_3d.h)`):
//!    streaming chunk lifecycle over `RapierSpace3D` (`ShapeConfig3D::HeightField` matching
//!    `parry3d::utils::Array2` column-major `(row_z, col_x)` layout), 1-ring halo / neighbor-stitched
//!    continuous boundary seam normals, and `NavGeometryInput`-compatible CCW upward-facing
//!    surface triangle extraction.

use bevy_math::{Quat, Vec3};
use foreplay_ir::NodeId;
use rapier2d::prelude as r2d;
use rapier3d::prelude as r3d;
use std::collections::{BTreeMap, BTreeSet};

use crate::rapier_backend::{
    BodyType, RapierSpace2D, RapierSpace3D, RigidBodyConfig2D, RigidBodyConfig3D, ShapeConfig2D,
    ShapeConfig3D,
};

// ============================================================================
// 1. Live VehicleBody3D & VehicleWheel3D Coupled to RapierSpace3D
// ============================================================================

/// Suspension ground-detection probe geometry for a [`VehicleWheel3D`].
///
/// Mirrors `VehicleWheel3D` raycast suspension (`scene/3d/physics/vehicle_body_3d.cpp`)
/// extended with smooth sphere-cast sweeps to avoid snagging on curbs and terrain edges.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum WheelProbeKind {
    /// Zero-width raycast from the wheel hardpoint along local `-Y`.
    #[default]
    Raycast,
    /// Swept sphere cast of radius `cast_radius` (clamped to `[0.05, wheel_radius]`)
    /// starting above the hardpoint so the sphere bottom begins at the hardpoint.
    SphereCast { cast_radius: f32 },
}

/// Pacejka Magic Formula tire model parameters for longitudinal traction and lateral cornering.
///
/// Evaluates `D * sin(C * atan(B * x - E * (B * x - atan(B * x))))`, combined with
/// Kamm's friction-circle clamping between longitudinal drive/brake forces and lateral
/// cornering forces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PacejkaTireParams {
    /// Stiffness factor `B` (typical tarmac: `8.0..=14.0`).
    pub b: f32,
    /// Shape factor `C` (typical: `1.6..=2.0`).
    pub c: f32,
    /// Peak friction coefficient `D` (mu, typical tarmac: `1.0..=1.35`).
    pub d: f32,
    /// Curvature factor `E` (typical: `0.8..=1.0`).
    pub e: f32,
    /// Lateral slip-angle stiffness multiplier (higher = crisper turn-in).
    pub cornering_stiffness: f32,
    /// Longitudinal slip-ratio stiffness multiplier.
    pub longitudinal_stiffness: f32,
    /// Lateral grip multiplier retained when handbrake locks this wheel (`0.15..=0.5`).
    pub handbrake_grip_scale: f32,
    /// Rolling resistance coefficient (`F_roll = rolling_resistance * F_normal`).
    pub rolling_resistance: f32,
}

impl Default for PacejkaTireParams {
    fn default() -> Self {
        Self {
            b: 10.0,
            c: 1.9,
            d: 1.15,
            e: 0.97,
            cornering_stiffness: 1.15,
            longitudinal_stiffness: 1.0,
            handbrake_grip_scale: 0.28,
            rolling_resistance: 0.015,
        }
    }
}

impl PacejkaTireParams {
    #[inline]
    fn eval(&self, slip: f32) -> f32 {
        pacejka_magic_formula(slip, self.b, self.c, self.d, self.e)
    }
}

/// Zero-`unsafe` stack-resident small buffer that spills to a heap `Vec` only above `N` elements.
/// Keeps steady-state vehicle simulation (<= 16 wheels) 100% heap-allocation-free.
struct StackOrVec<T: Copy, const N: usize> {
    inline: [Option<T>; N],
    len: usize,
    overflow: Vec<T>,
}

impl<T: Copy, const N: usize> StackOrVec<T, N> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [None; N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn with_filled(count: usize, value: T) -> Self {
        if count <= N {
            Self {
                inline: [Some(value); N],
                len: count,
                overflow: Vec::new(),
            }
        } else {
            Self {
                inline: [Some(value); N],
                len: N,
                overflow: vec![value; count - N],
            }
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        if self.len < N {
            self.inline[self.len] = Some(value);
            self.len += 1;
        } else {
            self.overflow.push(value);
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len + self.overflow.len()
    }

    #[inline]
    fn get(&self, idx: usize) -> T {
        if idx < self.len {
            self.inline[idx].expect("in-bounds StackOrVec slot must be initialized")
        } else {
            self.overflow[idx - N]
        }
    }

    #[inline]
    fn get_mut(&mut self, idx: usize) -> &mut T {
        if idx < self.len {
            self.inline[idx]
                .as_mut()
                .expect("in-bounds StackOrVec slot must be initialized")
        } else {
            &mut self.overflow[idx - N]
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(T)) {
        for slot in &self.inline[..self.len] {
            if let Some(v) = *slot {
                f(v);
            }
        }
        for &v in &self.overflow {
            f(v);
        }
    }
}
/// Evaluate the normalized Pacejka Magic Formula `D * sin(C * atan(B*x - E*(B*x - atan(B*x))))`.
#[must_use]
pub fn pacejka_magic_formula(slip: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    if !slip.is_finite() || slip.abs() <= 1e-7 {
        return 0.0;
    }
    let bx = b * slip;
    let inner = bx - e * (bx - bx.atan());
    d * (c * inner.atan()).sin()
}

/// Compute Ackermann steering angles `(left_wheel_rad, right_wheel_rad)` for a given center
/// steering angle `center_steer_rad` (positive = left turn / `+Y` CCW yaw in right-handed
/// `-Z` forward coordinates), `wheelbase`, and `track_width`.
///
/// Ensures the inner wheel turns more sharply than the outer wheel so both wheel normals
/// intersect the rear-axle instantaneous turning center.
#[must_use]
pub fn compute_ackermann_steer_angles(
    center_steer_rad: f32,
    wheelbase: f32,
    track_width: f32,
) -> (f32, f32) {
    if !center_steer_rad.is_finite() || center_steer_rad.abs() <= 1e-5 {
        return (0.0, 0.0);
    }
    let wb = wheelbase.max(0.25);
    let half_track = (track_width * 0.5).max(0.0);
    if half_track <= 1e-4 {
        return (center_steer_rad, center_steer_rad);
    }

    let sign = center_steer_rad.signum();
    let abs_steer = center_steer_rad.abs().min(1.25);
    let tan_delta = abs_steer.tan().max(1e-5);
    let turn_radius = wb / tan_delta;

    let inner_denom = (turn_radius - half_track).max(wb * 0.22);
    let outer_denom = turn_radius + half_track;
    let inner = sign * (wb / inner_denom).atan();
    let outer = sign * (wb / outer_denom).atan();

    if sign > 0.0 {
        // Left turn (+Y yaw): left wheel (-X) is inner, right wheel (+X) is outer.
        (inner, outer)
    } else {
        // Right turn (-Y yaw): right wheel (+X) is inner, left wheel (-X) is outer.
        (outer, inner)
    }
}

/// Static configuration of a single wheel attached to a [`VehicleBody3D`].
///
/// Mirrors `VehicleWheel3D` (`scene/3d/physics/vehicle_body_3d.h`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleWheelConfig3D {
    /// Local hardpoint attachment position relative to the vehicle body origin (`-Z` forward, `+X` right, `+Y` up).
    pub local_position: Vec3,
    /// Unloaded suspension rest length in meters.
    pub suspension_rest_length: f32,
    /// Maximum suspension compression travel in meters (`<= suspension_rest_length`).
    pub suspension_max_travel: f32,
    /// Wheel tire radius in meters.
    pub wheel_radius: f32,
    /// Linear suspension spring rate (`N/m`).
    pub spring_stiffness: f32,
    /// Compression damping rate (`N*s/m`, active when wheel moves into the chassis).
    pub damping_compression: f32,
    /// Rebound / relaxation damping rate (`N*s/m`, active when wheel extends away from chassis).
    pub damping_relaxation: f32,
    /// Maximum vertical suspension force clamp (`N`).
    pub max_suspension_force: f32,
    /// Roll-torque application factor (`0.0` applies tire force at CoM height, `1.0` at ground contact patch).
    /// Mirrors `VehicleWheel3D::wheel_roll_influence`.
    pub roll_influence: f32,
    /// Whether this wheel receives steering input (`use_as_steering`).
    pub is_steerable: bool,
    /// Whether this wheel receives engine drive torque (`use_as_traction`).
    pub is_driven: bool,
    /// Whether this wheel locks under handbrake input.
    pub is_handbrake: bool,
    /// Maximum service brake force (`N`) applied at this wheel.
    pub max_brake_force: f32,
    /// Maximum handbrake force (`N`) applied when `is_handbrake` is true.
    pub max_handbrake_force: f32,
    /// Ground contact probe kind (`Raycast` or `SphereCast`).
    pub probe_kind: WheelProbeKind,
    /// Pacejka tire force parameters.
    pub pacejka: PacejkaTireParams,
}

impl Default for VehicleWheelConfig3D {
    fn default() -> Self {
        Self {
            local_position: Vec3::ZERO,
            suspension_rest_length: 0.45,
            suspension_max_travel: 0.40,
            wheel_radius: 0.35,
            spring_stiffness: 24_000.0,
            damping_compression: 3_200.0,
            damping_relaxation: 4_200.0,
            max_suspension_force: 22_000.0,
            roll_influence: 0.45,
            is_steerable: false,
            is_driven: false,
            is_handbrake: false,
            max_brake_force: 4_500.0,
            max_handbrake_force: 5_200.0,
            probe_kind: WheelProbeKind::Raycast,
            pacejka: PacejkaTireParams::default(),
        }
    }
}

/// Live runtime telemetry and state for a [`VehicleWheel3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleWheelState3D {
    /// True if the suspension probe touched a collider on the latest step.
    pub is_in_contact: bool,
    /// World-space contact point on the ground collider.
    pub contact_point: Vec3,
    /// World-space contact surface normal.
    pub contact_normal: Vec3,
    /// `NodeId` of the hit collider's parent body (if mapped in `RapierSpace3D`).
    pub contact_body: Option<NodeId>,
    /// Current suspension compression in meters (`0.0` at full extension).
    pub compression: f32,
    /// Previous tick's suspension compression (meters).
    pub prev_compression: f32,
    /// Suspension compression velocity (`m/s`, positive while compressing).
    pub compression_velocity: f32,
    /// Final vertical normal load (`N`) after spring, damper, and anti-roll bar transfer.
    pub suspension_force: f32,
    /// Anti-roll bar force contribution (`N`) applied on the latest step.
    pub anti_roll_force: f32,
    /// Current Ackermann steering angle in radians (`+` = left).
    pub steer_angle_rad: f32,
    /// Wheel angular velocity (`rad/s`, positive = rolling forward along `-Z`).
    pub spin_rad_s: f32,
    /// Cumulative wheel spin angle in `[0, TAU)` for visual mesh rotation.
    pub rotation_angle_rad: f32,
    /// Normalized longitudinal slip ratio (`kappa`).
    pub slip_ratio: f32,
    /// Tire lateral slip angle (`rad`).
    pub slip_angle_rad: f32,
    /// Longitudinal tire force applied along steered wheel forward (`N`).
    pub longitudinal_force: f32,
    /// Lateral cornering force applied along steered wheel right (`N`).
    pub lateral_force: f32,
    /// World-space wheel hub center position for rendering/debugging.
    pub world_hub_position: Vec3,
}

/// Paired configuration + live runtime state of a single wheel (`VehicleWheel3D`).
///
/// Mirrors `VehicleWheel3D` (`scene/3d/physics/vehicle_body_3d.cpp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleWheel3D {
    pub config: VehicleWheelConfig3D,
    pub state: VehicleWheelState3D,
}

impl VehicleWheel3D {
    /// Construct a new wheel from its static configuration.
    #[must_use]
    pub fn new(config: VehicleWheelConfig3D) -> Self {
        Self {
            config,
            state: VehicleWheelState3D::default(),
        }
    }
}

/// Left/right axle anti-roll stabilizer bar coupling two wheel indices on a [`VehicleBody3D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntiRollBar3D {
    pub left_wheel: usize,
    pub right_wheel: usize,
    /// Roll transfer stiffness (`N/m` of left-vs-right compression difference).
    pub stiffness: f32,
}

/// Control inputs for a [`VehicleBody3D`] tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleInput3D {
    /// Engine throttle in `[-1.0, 1.0]` (`+1.0` forward `-Z`, `-1.0` reverse `+Z`).
    pub throttle: f32,
    /// Service brake pressure in `[0.0, 1.0]`.
    pub brake: f32,
    /// Handbrake / parking-drift brake pressure in `[0.0, 1.0]`.
    pub handbrake: f32,
    /// Normalized steering wheel input in `[-1.0, 1.0]` (`+1.0` = full left, `-1.0` = full right).
    pub steer: f32,
}

/// Live dynamic vehicle rigid body coupled directly to [`RapierSpace3D`].
///
/// Mirrors `VehicleBody3D` (`scene/3d/physics/vehicle_body_3d.cpp`) with Ackermann steering,
/// Pacejka tire curves, anti-roll bars, raycast/sphere-cast probes, and two-way impulse coupling.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleBody3D {
    /// Scene/physics node identifier registered in `RapierSpace3D`.
    pub id: NodeId,
    /// Initial/chassis spawn position (kept synced with `RapierSpace3D` after each step).
    pub position: Vec3,
    /// Chassis orientation quaternion (kept synced with `RapierSpace3D` after each step).
    pub rotation: Quat,
    /// Chassis world linear velocity (`m/s`).
    pub linear_velocity: Vec3,
    /// Chassis world angular velocity (`rad/s`).
    pub angular_velocity: Vec3,
    /// Chassis dynamic body mass (`kg`).
    pub chassis_mass: f32,
    /// Chassis cuboid half-extents (`m`).
    pub chassis_half_extents: Vec3,
    /// Total peak engine force distributed across driven wheels (`N`).
    pub max_engine_force: f32,
    /// Maximum center steering angle (`rad`, e.g. `0.55` rad ≈ 31.5 deg).
    pub max_steer_angle_rad: f32,
    /// Wheelbase (`m`) used by Ackermann steering geometry.
    pub wheelbase: f32,
    /// Track width (`m`) used by Ackermann steering geometry.
    pub track_width: f32,
    /// Collision layer bitmask of the chassis collider.
    pub collision_layer: u32,
    /// Collision mask queried by wheel suspension probes and chassis contacts.
    pub collision_mask: u32,
    /// Linear damping applied on the Rapier chassis rigid body.
    pub linear_damping: f32,
    /// Angular damping applied on the Rapier chassis rigid body.
    pub angular_damping: f32,
    /// Attached wheels (`VehicleWheel3D`).
    pub wheels: Vec<VehicleWheel3D>,
    /// Anti-roll bars linking left/right wheel pairs.
    pub anti_roll_bars: Vec<AntiRollBar3D>,
}

impl VehicleBody3D {
    /// Construct a custom `VehicleBody3D` with explicit chassis properties, wheels, and anti-roll bars.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: NodeId,
        position: Vec3,
        chassis_mass: f32,
        chassis_half_extents: Vec3,
        max_engine_force: f32,
        max_steer_angle_rad: f32,
        wheels: Vec<VehicleWheel3D>,
        anti_roll_bars: Vec<AntiRollBar3D>,
    ) -> Self {
        let (wheelbase, track_width) = infer_wheelbase_and_track(&wheels);
        Self {
            id,
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            chassis_mass: chassis_mass.max(50.0),
            chassis_half_extents,
            max_engine_force: max_engine_force.max(0.0),
            max_steer_angle_rad: max_steer_angle_rad.clamp(0.05, 1.25),
            wheelbase,
            track_width,
            collision_layer: 1,
            collision_mask: u32::MAX,
            linear_damping: 0.05,
            angular_damping: 0.35,
            wheels,
            anti_roll_bars,
        }
    }

    /// Construct a balanced 4-wheel RWD sedan preset ready to spawn into [`RapierSpace3D`].
    ///
    /// Wheel indices: `0 = Front-Left`, `1 = Front-Right`, `2 = Rear-Left`, `3 = Rear-Right`.
    #[must_use]
    pub fn new_four_wheel_sedan(id: NodeId, position: Vec3, probe_kind: WheelProbeKind) -> Self {
        let base = VehicleWheelConfig3D {
            suspension_rest_length: 0.45,
            suspension_max_travel: 0.40,
            wheel_radius: 0.35,
            spring_stiffness: 24_000.0,
            damping_compression: 3_200.0,
            damping_relaxation: 4_200.0,
            max_suspension_force: 24_000.0,
            roll_influence: 0.45,
            max_brake_force: 4_500.0,
            max_handbrake_force: 5_400.0,
            probe_kind,
            pacejka: PacejkaTireParams::default(),
            ..Default::default()
        };

        let specs = [
            (Vec3::new(-0.85, -0.10, -1.40), true, false, false),
            (Vec3::new(0.85, -0.10, -1.40), true, false, false),
            (Vec3::new(-0.85, -0.10, 1.40), false, true, true),
            (Vec3::new(0.85, -0.10, 1.40), false, true, true),
        ];
        let wheels = specs
            .into_iter()
            .map(|(local_position, is_steerable, is_driven, is_handbrake)| {
                VehicleWheel3D::new(VehicleWheelConfig3D {
                    local_position,
                    is_steerable,
                    is_driven,
                    is_handbrake,
                    ..base
                })
            })
            .collect();

        let anti_roll_bars = vec![
            AntiRollBar3D {
                left_wheel: 0,
                right_wheel: 1,
                stiffness: 8_500.0,
            },
            AntiRollBar3D {
                left_wheel: 2,
                right_wheel: 3,
                stiffness: 7_500.0,
            },
        ];

        Self::new(
            id,
            position,
            1_400.0,
            Vec3::new(0.90, 0.35, 2.15),
            11_500.0,
            0.55,
            wheels,
            anti_roll_bars,
        )
    }

    /// Spawn (or respawn) this vehicle's dynamic chassis rigid body and collider in [`RapierSpace3D`].
    pub fn spawn_in_space(&mut self, space: &mut RapierSpace3D) -> r3d::RigidBodyHandle {
        let cfg = RigidBodyConfig3D {
            body_type: BodyType::Dynamic,
            position: self.position,
            rotation: self.rotation.normalize(),
            linear_velocity: self.linear_velocity,
            angular_velocity: self.angular_velocity,
            gravity_scale: 1.0,
            linear_damping: self.linear_damping,
            angular_damping: self.angular_damping,
            ccd_enabled: true,
            can_sleep: false,
            sleeping: false,
            collision_layer: self.collision_layer,
            collision_mask: self.collision_mask,
            mass: self.chassis_mass,
        };
        let handle = space.add_rigid_body(self.id, &cfg);
        space.add_collider(
            self.id,
            ShapeConfig3D::Cuboid {
                half_extents: self.chassis_half_extents,
            },
            0.05,
            0.35,
            self.collision_layer,
            self.collision_mask,
        );
        // Ensure Rapier immediately folds `additional_mass` into `effective_inv_mass` and
        // scaled angular inertia before tick 0 impulses are applied (otherwise Rapier defers
        // mass-property recomputation until the first `PhysicsPipeline::step`).
        if let Some(rb_mut) = space.bodies.get_mut(handle) {
            rb_mut.recompute_mass_properties_from_colliders(&space.colliders);
        }
        handle
    }

    /// Forward ground speed (`m/s`, positive when driving along local `-Z`).
    #[must_use]
    pub fn forward_speed(&self) -> f32 {
        let fwd = (self.rotation * Vec3::NEG_Z).normalize_or_zero();
        self.linear_velocity.dot(fwd)
    }

    /// Chassis roll angle in radians (positive = rolling right / `+X` side dipping down).
    #[must_use]
    pub fn roll_angle_rad(&self) -> f32 {
        let up = (self.rotation * Vec3::Y).normalize_or_zero();
        let right = (self.rotation * Vec3::X).normalize_or_zero();
        // Project world up onto chassis right/up plane.
        let right_comp = Vec3::Y.dot(right);
        let up_comp = Vec3::Y.dot(up).max(1e-4);
        (-right_comp).atan2(up_comp)
    }

    /// Number of wheels currently in contact with ground.
    #[must_use]
    pub fn grounded_wheel_count(&self) -> usize {
        self.wheels.iter().filter(|w| w.state.is_in_contact).count()
    }

    /// Sync cached `position`, `rotation`, `linear_velocity`, and `angular_velocity` from `RapierSpace3D`.
    pub fn sync_from_space(&mut self, space: &RapierSpace3D) {
        if let Some(&handle) = space.node_to_body.get(&self.id)
            && let Some(rb) = space.bodies.get(handle)
        {
            let pose = rb.position();
            let lv = rb.linvel();
            let av = rb.angvel();
            self.position = Vec3::new(pose.translation.x, pose.translation.y, pose.translation.z);
            self.rotation = Quat::from_xyzw(
                pose.rotation.x,
                pose.rotation.y,
                pose.rotation.z,
                pose.rotation.w,
            )
            .normalize();
            self.linear_velocity = Vec3::new(lv.x, lv.y, lv.z);
            self.angular_velocity = Vec3::new(av.x, av.y, av.z);
        }
    }

    /// Evaluate suspension probes, Ackermann steering, anti-roll bars, and Pacejka tire forces,
    /// applying resulting impulses directly to the dynamic chassis rigid body in `space`
    /// without advancing `space.step(...)`.
    pub fn apply_forces(
        &mut self,
        dt_seconds: f32,
        input: VehicleInput3D,
        space: &mut RapierSpace3D,
    ) {
        if !dt_seconds.is_finite() || dt_seconds <= 1e-6 || self.wheels.is_empty() {
            return;
        }

        let Some(&body_handle) = space.node_to_body.get(&self.id) else {
            return;
        };
        if let Some(rb_mut) = space.bodies.get_mut(body_handle)
            && rb_mut.mass() + 1e-3 < self.chassis_mass
        {
            rb_mut.recompute_mass_properties_from_colliders(&space.colliders);
        }
        let Some(rb) = space.bodies.get(body_handle) else {
            return;
        };

        let pose = rb.position();
        let body_pos = Vec3::new(pose.translation.x, pose.translation.y, pose.translation.z);
        let body_rot = Quat::from_xyzw(
            pose.rotation.x,
            pose.rotation.y,
            pose.rotation.z,
            pose.rotation.w,
        )
        .normalize();
        let c = rb.center_of_mass();
        let body_com = Vec3::new(c.x, c.y, c.z);
        let body_mass = rb.mass().max(self.chassis_mass).max(50.0);
        let linvel = rb.linvel();
        let angvel = rb.angvel();
        self.position = body_pos;
        self.rotation = body_rot;
        self.linear_velocity = Vec3::new(linvel.x, linvel.y, linvel.z);
        self.angular_velocity = Vec3::new(angvel.x, angvel.y, angvel.z);

        let chassis_up = (body_rot * Vec3::Y).normalize_or_zero();
        let chassis_down = -chassis_up;

        // 1. Ackermann steering angles for front/steerable wheels.
        let center_steer = input.steer.clamp(-1.0, 1.0) * self.max_steer_angle_rad;
        let (ack_left, ack_right) =
            compute_ackermann_steer_angles(center_steer, self.wheelbase, self.track_width);

        let exclude = [self.id];
        let direct = space.direct_state();

        // Snapshot ground velocity & wheel contact probes in a read-only pass over `space`
        // (zero heap allocation for vehicles with <= 16 wheels).
        #[derive(Clone, Copy, Default)]
        struct ProbeSample {
            grounded: bool,
            hardpoint_world: Vec3,
            contact_point: Vec3,
            contact_normal: Vec3,
            contact_body: Option<NodeId>,
            ground_vel: Vec3,
            wheel_vel: Vec3,
            compression: f32,
            compression_vel: f32,
            base_suspension_force: f32,
            steer_rad: f32,
        }

        let ray_probe = |hardpoint: Vec3, max_len: f32| {
            direct
                .intersect_ray(
                    hardpoint,
                    hardpoint + chassis_down * max_len,
                    self.collision_mask,
                    &exclude,
                )
                .map(|h| (h.point, h.normal.normalize_or_zero(), h.distance, h.body_id))
        };

        let mut samples = StackOrVec::<ProbeSample, 16>::new();
        let mut grounded_count: usize = 0;

        for wheel in &mut self.wheels {
            let cfg = wheel.config;
            let steer_rad = if !cfg.is_steerable {
                0.0
            } else if cfg.local_position.x < -1e-3 {
                ack_left
            } else if cfg.local_position.x > 1e-3 {
                ack_right
            } else {
                center_steer
            };

            let hardpoint_world = body_pos + body_rot * cfg.local_position;
            let max_probe_len = (cfg.suspension_rest_length + cfg.wheel_radius).max(0.05);

            // Probe ground via Raycast or zero-alloc stack SphereCast.
            let hit_opt = match cfg.probe_kind {
                WheelProbeKind::Raycast => ray_probe(hardpoint_world, max_probe_len),
                WheelProbeKind::SphereCast { cast_radius } => {
                    let r = cast_radius.clamp(0.05, cfg.wheel_radius.max(0.05));
                    let ball = r3d::Ball::new(r);
                    // Start sphere center `r` above hardpoint so sphere bottom starts at hardpoint.
                    let start = hardpoint_world + chassis_up * r;
                    let end = start + chassis_down * max_probe_len;
                    if let Some(h) =
                        direct.cast_shape_ref(&ball, start, end, self.collision_mask, &exclude)
                    {
                        let normal = h.normal.normalize_or_zero();
                        let contact_pt = if normal.length_squared() > 0.5 {
                            start + chassis_down * h.distance - normal * r
                        } else {
                            h.point
                        };
                        Some((contact_pt, normal, h.distance, h.body_id))
                    } else {
                        ray_probe(hardpoint_world, max_probe_len)
                    }
                }
            };

            wheel.state.prev_compression = wheel.state.compression;
            wheel.state.steer_angle_rad = steer_rad;

            if let Some((contact_point, raw_normal, hit_dist, contact_body)) = hit_opt {
                let contact_normal = if raw_normal.dot(chassis_up) < 0.0 {
                    -raw_normal
                } else {
                    raw_normal
                };
                if contact_normal.length_squared() > 0.5 && contact_normal.dot(chassis_up) > 0.1 {
                    let max_travel = cfg
                        .suspension_max_travel
                        .min(cfg.suspension_rest_length)
                        .max(0.02);
                    let compression = (max_probe_len - hit_dist).clamp(0.0, max_travel);

                    let wv = rb.velocity_at_point(r3d::Vector::new(
                        contact_point.x,
                        contact_point.y,
                        contact_point.z,
                    ));
                    let wheel_vel = Vec3::new(wv.x, wv.y, wv.z);
                    let ground_vel = contact_body
                        .map(|bid| space.get_body_point_velocity(bid, contact_point).0)
                        .unwrap_or(Vec3::ZERO);

                    let compression_vel = -(wheel_vel - ground_vel).dot(chassis_up);
                    let damp_rate = if compression_vel >= 0.0 {
                        cfg.damping_compression
                    } else {
                        cfg.damping_relaxation
                    };
                    let base_suspension_force = (cfg.spring_stiffness * compression
                        + damp_rate * compression_vel)
                        .clamp(0.0, cfg.max_suspension_force);

                    let hub_offset = (hit_dist - cfg.wheel_radius).max(0.0);
                    wheel.state.world_hub_position = hardpoint_world + chassis_down * hub_offset;
                    grounded_count += 1;

                    samples.push(ProbeSample {
                        grounded: true,
                        hardpoint_world,
                        contact_point,
                        contact_normal,
                        contact_body,
                        ground_vel,
                        wheel_vel,
                        compression,
                        compression_vel,
                        base_suspension_force,
                        steer_rad,
                    });
                    continue;
                }
            }

            wheel.state.world_hub_position =
                hardpoint_world + chassis_down * cfg.suspension_rest_length;
            samples.push(ProbeSample {
                hardpoint_world,
                contact_normal: Vec3::Y,
                steer_rad,
                ..Default::default()
            });
        }

        // 2. Anti-roll bars transfer roll-resisting load between left and right wheels.
        let mut arb_deltas = StackOrVec::<f32, 16>::with_filled(self.wheels.len(), 0.0);
        let sample_count = samples.len();
        for bar in &self.anti_roll_bars {
            if bar.left_wheel >= sample_count
                || bar.right_wheel >= sample_count
                || bar.left_wheel == bar.right_wheel
                || bar.stiffness <= 0.0
            {
                continue;
            }
            let sl = samples.get(bar.left_wheel);
            let sr = samples.get(bar.right_wheel);
            let comp_l = if sl.grounded { sl.compression } else { 0.0 };
            let comp_r = if sr.grounded { sr.compression } else { 0.0 };
            let roll_force = (comp_l - comp_r) * bar.stiffness;
            if sl.grounded {
                *arb_deltas.get_mut(bar.left_wheel) += roll_force;
            }
            if sr.grounded {
                *arb_deltas.get_mut(bar.right_wheel) -= roll_force;
            }
        }

        // 3. Compute suspension + Pacejka longitudinal/lateral tire impulses for every wheel.
        let driven_count = self
            .wheels
            .iter()
            .enumerate()
            .filter(|(i, w)| w.config.is_driven && samples.get(*i).grounded)
            .count()
            .max(1) as f32;
        let eff_wheel_mass = body_mass / grounded_count.max(1) as f32;
        let inv_dt = 1.0 / dt_seconds;

        let throttle = input.throttle.clamp(-1.0, 1.0);
        let brake = input.brake.clamp(0.0, 1.0);
        let handbrake = input.handbrake.clamp(0.0, 1.0);

        let mut chassis_impulses = StackOrVec::<(Vec3, Vec3), 32>::new();
        let mut surface_reactions = StackOrVec::<(NodeId, Vec3, Vec3), 16>::new();

        for (i, wheel) in self.wheels.iter_mut().enumerate() {
            let cfg = wheel.config;
            let s = samples.get(i);
            let arb = arb_deltas.get(i);
            wheel.state.is_in_contact = s.grounded;
            wheel.state.contact_point = s.contact_point;
            wheel.state.contact_normal = s.contact_normal;
            wheel.state.contact_body = s.contact_body;
            wheel.state.compression = s.compression;
            wheel.state.compression_velocity = s.compression_vel;
            wheel.state.anti_roll_force = arb;

            if !s.grounded {
                wheel.state.suspension_force = 0.0;
                wheel.state.slip_ratio = 0.0;
                wheel.state.slip_angle_rad = 0.0;
                wheel.state.longitudinal_force = 0.0;
                wheel.state.lateral_force = 0.0;

                if cfg.is_handbrake && handbrake > 0.5 {
                    wheel.state.spin_rad_s = 0.0;
                } else {
                    if cfg.is_driven {
                        wheel.state.spin_rad_s += throttle * 35.0 * dt_seconds;
                    }
                    wheel.state.spin_rad_s *=
                        (1.0 - (2.5 + brake * 18.0) * dt_seconds).clamp(0.0, 1.0);
                }
                wheel.state.rotation_angle_rad = (wheel.state.rotation_angle_rad
                    + wheel.state.spin_rad_s * dt_seconds)
                    .rem_euclid(std::f32::consts::TAU);
                continue;
            }

            let normal_force = (s.base_suspension_force + arb).clamp(0.0, cfg.max_suspension_force);
            wheel.state.suspension_force = normal_force;

            if normal_force <= 1e-4 {
                wheel.state.longitudinal_force = 0.0;
                wheel.state.lateral_force = 0.0;
                wheel.state.slip_ratio = 0.0;
                wheel.state.slip_angle_rad = 0.0;
                continue;
            }

            // Suspension normal impulse applied along contact normal projected with chassis_up.
            let susp_dir =
                (s.contact_normal * s.contact_normal.dot(chassis_up)).normalize_or_zero();
            let susp_dir = if susp_dir.length_squared() > 0.5 {
                susp_dir
            } else {
                chassis_up
            };
            let susp_impulse = susp_dir * (normal_force * dt_seconds);
            chassis_impulses.push((susp_impulse, s.hardpoint_world));

            // Steered wheel tangent frame projected onto the ground contact plane.
            let raw_fwd = body_rot * (Quat::from_rotation_y(s.steer_rad) * Vec3::NEG_Z);
            let fwd_proj = raw_fwd - s.contact_normal * raw_fwd.dot(s.contact_normal);
            let wheel_fwd = if fwd_proj.length_squared() > 1e-6 {
                fwd_proj.normalize()
            } else {
                (body_rot * Vec3::NEG_Z).normalize_or_zero()
            };
            let wheel_right = wheel_fwd.cross(s.contact_normal).normalize_or_zero();

            let rel_vel = s.wheel_vel - s.ground_vel;
            let v_long = rel_vel.dot(wheel_fwd);
            let v_lat = rel_vel.dot(wheel_right);

            let p = cfg.pacejka;
            let handbrake_locked = cfg.is_handbrake && handbrake > 0.05;
            let lat_grip_scale = if handbrake_locked {
                1.0 - handbrake * (1.0 - p.handbrake_grip_scale.clamp(0.05, 1.0))
            } else {
                1.0
            };

            let f_long_max = (normal_force * p.d).max(1e-3);
            let f_lat_max = (normal_force * p.d * lat_grip_scale).max(1e-3);

            // Longitudinal slip & Pacejka traction / brake / handbrake force.
            let drive_f = if cfg.is_driven && !handbrake_locked {
                throttle * (self.max_engine_force / driven_count)
            } else {
                0.0
            };
            let brake_f = brake * cfg.max_brake_force;
            let hb_f = if cfg.is_handbrake {
                handbrake * cfg.max_handbrake_force
            } else {
                0.0
            };
            let roll_f = p.rolling_resistance * normal_force;

            let max_stop_force = (v_long.abs() * eff_wheel_mass * inv_dt) * 0.9;
            let (slip_ratio, mut f_long) = if handbrake_locked {
                let locked_slip = (-v_long / v_long.abs().max(2.0)).clamp(-1.0, 1.0);
                let raw_hb = normal_force * p.eval(locked_slip * p.longitudinal_stiffness);
                let lim = hb_f.min(max_stop_force);
                (locked_slip, raw_hb.clamp(-lim, lim))
            } else {
                let linear_slope = (p.b * p.c * p.longitudinal_stiffness).max(1.0);
                let u_drive = drive_f / f_long_max;
                let excess = (u_drive.abs() - 0.8).max(0.0);
                let drive_slip = (u_drive / linear_slope
                    + u_drive.signum() * excess * excess * 0.25)
                    .clamp(-1.5, 1.5);
                let f_drive = normal_force * p.eval(drive_slip * p.longitudinal_stiffness);

                let resist_demand = (brake_f + roll_f).min(max_stop_force);
                let f_resist = if v_long.abs() > 1e-3 && resist_demand > 1e-4 {
                    let br_slip = ((-v_long.signum() * resist_demand) / f_long_max / linear_slope)
                        .clamp(-1.0, 1.0);
                    (normal_force * p.eval(br_slip * p.longitudinal_stiffness))
                        .clamp(-max_stop_force, max_stop_force)
                } else {
                    0.0
                };

                let net_long = (f_drive + f_resist).clamp(-f_long_max, f_long_max);
                let net_slip = if brake_f > drive_f.abs() && v_long.abs() > 0.2 {
                    (-v_long.signum() * (brake_f / f_long_max).clamp(0.0, 1.0) * 0.25)
                        .clamp(-1.0, 1.0)
                } else {
                    drive_slip
                };
                (net_slip, net_long)
            };

            // Lateral slip angle & Pacejka cornering force with low-speed anti-jitter cap.
            let slip_angle = (-v_lat).atan2(v_long.abs().max(2.0));
            let f_lat_raw =
                normal_force * lat_grip_scale * p.eval(slip_angle * p.cornering_stiffness);
            let max_lat_stop = (v_lat.abs() * eff_wheel_mass * inv_dt) * 0.85;
            let mut f_lat = f_lat_raw.clamp(-max_lat_stop, max_lat_stop);

            // Elliptic combined-slip friction circle (Kamm's circle).
            let norm_long = f_long / f_long_max;
            let norm_lat = f_lat / f_lat_max;
            let circle_mag = (norm_long * norm_long + norm_lat * norm_lat).sqrt();
            if circle_mag > 1.0 {
                f_long /= circle_mag;
                f_lat /= circle_mag;
            }

            let tire_impulse = (wheel_fwd * f_long + wheel_right * f_lat) * dt_seconds;
            let roll_inf = cfg.roll_influence.clamp(0.0, 1.0);
            let com_height_at_patch =
                s.contact_point + chassis_up * (body_com - s.contact_point).dot(chassis_up);
            let force_app_point = com_height_at_patch.lerp(s.contact_point, roll_inf);
            chassis_impulses.push((tire_impulse, force_app_point));

            if let Some(hit_body_id) = s.contact_body {
                surface_reactions.push((
                    hit_body_id,
                    -(susp_impulse + tire_impulse),
                    s.contact_point,
                ));
            }

            let r_wheel = cfg.wheel_radius.max(0.05);
            wheel.state.spin_rad_s = if handbrake_locked && handbrake > 0.5 {
                0.0
            } else if v_long.abs() < 0.5 && slip_ratio.abs() > 0.02 {
                slip_ratio * 18.0
            } else {
                (v_long / r_wheel) * (1.0 + slip_ratio)
            };
            wheel.state.rotation_angle_rad = (wheel.state.rotation_angle_rad
                + wheel.state.spin_rad_s * dt_seconds)
                .rem_euclid(std::f32::consts::TAU);
            wheel.state.slip_ratio = slip_ratio;
            wheel.state.slip_angle_rad = slip_angle;
            wheel.state.longitudinal_force = f_long;
            wheel.state.lateral_force = f_lat;
        }

        // 4. Apply accumulated impulses directly onto the vehicle's dynamic Rapier rigid body.
        if let Some(rb_mut) = space.bodies.get_mut(body_handle) {
            chassis_impulses.for_each(|(imp, pt)| {
                if imp.is_finite() && pt.is_finite() && imp.length_squared() > 1e-12 {
                    rb_mut.apply_impulse_at_point(
                        r3d::Vector::new(imp.x, imp.y, imp.z),
                        r3d::Vector::new(pt.x, pt.y, pt.z),
                        true,
                    );
                }
            });
        }

        // 5. Apply equal-and-opposite reaction impulses onto any dynamic rigid bodies driven over.
        surface_reactions.for_each(|(hit_id, reaction_imp, pt)| {
            if let Some(&hit_handle) = space.node_to_body.get(&hit_id)
                && let Some(hit_rb) = space.bodies.get_mut(hit_handle)
                && hit_rb.is_dynamic()
                && reaction_imp.is_finite()
                && reaction_imp.length_squared() > 1e-12
            {
                hit_rb.apply_impulse_at_point(
                    r3d::Vector::new(reaction_imp.x, reaction_imp.y, reaction_imp.z),
                    r3d::Vector::new(pt.x, pt.y, pt.z),
                    true,
                );
            }
        });
    }

    /// Apply suspension & tire forces, advance `space.step(dt_seconds)`, and sync vehicle state.
    pub fn step(&mut self, dt_seconds: f32, input: VehicleInput3D, space: &mut RapierSpace3D) {
        self.apply_forces(dt_seconds, input, space);
        space.step(dt_seconds);
        self.sync_from_space(space);
    }
}

fn infer_wheelbase_and_track(wheels: &[VehicleWheel3D]) -> (f32, f32) {
    if wheels.is_empty() {
        return (2.8, 1.7);
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for w in wheels {
        min_x = min_x.min(w.config.local_position.x);
        max_x = max_x.max(w.config.local_position.x);
        min_z = min_z.min(w.config.local_position.z);
        max_z = max_z.max(w.config.local_position.z);
    }
    let track = (max_x - min_x).max(0.5);
    let wheelbase = (max_z - min_z).max(0.5);
    (wheelbase, track)
}

// ============================================================================
// 2. Greedy-Meshed TileMapLayer (2D) & GridMap (3D) Compound Colliders
// ============================================================================

/// Collider-reduction telemetry reported by 2D and 3D greedy meshing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GreedyMeshStats {
    /// Total solid input tiles/voxels before merging.
    pub input_cells: usize,
    /// Number of coalesced axis-aligned boxes emitted into the compound collider.
    pub merged_boxes: usize,
    /// Compression factor (`input_cells / merged_boxes`, or `1.0` when empty).
    pub reduction_ratio: f32,
}

impl GreedyMeshStats {
    #[inline]
    fn from_counts(input_cells: usize, merged_boxes: usize) -> Self {
        Self {
            input_cells,
            merged_boxes,
            reduction_ratio: if input_cells == 0 {
                1.0
            } else {
                input_cells as f32 / merged_boxes.max(1) as f32
            },
        }
    }
}

#[inline]
fn in_span(c: i32, min: i32, size: i32) -> bool {
    c >= min && c < min + size
}

fn group_cells_by_layer<C, T>(
    cells: impl IntoIterator<Item = (C, u32)>,
    build: impl Fn(Vec<C>) -> T,
) -> BTreeMap<u32, T> {
    let mut grouped: BTreeMap<u32, Vec<C>> = BTreeMap::new();
    for (coord, layer_id) in cells {
        grouped.entry(layer_id).or_default().push(coord);
    }
    grouped
        .into_iter()
        .map(|(layer, list)| (layer, build(list)))
        .collect()
}

/// One merged 2D rectangle emitted from a greedy-meshed [`TileMapLayerCollider2D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergedAabb2D {
    /// Minimum grid cell index `[min_x, min_y]`.
    pub min_cell: [i32; 2],
    /// Span in grid cells `[width_cells, height_cells]`.
    pub size_cells: [i32; 2],
    /// World-space box center `[cx, cy]`.
    pub center: [f32; 2],
    /// World-space half extents `[hx, hy]`.
    pub half_extents: [f32; 2],
}

impl MergedAabb2D {
    /// True if integer cell `[cx, cy]` falls inside this merged rectangle.
    #[must_use]
    pub fn contains_cell(&self, cx: i32, cy: i32) -> bool {
        in_span(cx, self.min_cell[0], self.size_cells[0])
            && in_span(cy, self.min_cell[1], self.size_cells[1])
    }
}

/// Greedy-meshed 2D tilemap compound collider (`ShapeConfig2D::Compound`).
///
/// Mirrors Godot 4 `TileMapLayer` physics tile coalescing (`scene/2d/tile_map_layer.cpp`),
/// merging contiguous solid tiles into minimal maximal rectangles to cut Rapier 2D collider
/// counts by 10x–50x+ while preserving exact cell-by-cell occupancy.
#[derive(Clone, Debug, PartialEq)]
pub struct TileMapLayerCollider2D {
    pub cell_size: [f32; 2],
    pub origin: [f32; 2],
    pub boxes: Vec<MergedAabb2D>,
    pub stats: GreedyMeshStats,
}

const DENSE_MAX_BITS: usize = 16_777_216;
const DENSE_SPARSITY_FACTOR: usize = 32;

#[inline]
fn span_mask_in_word(lo: usize, hi: usize) -> u64 {
    let width = hi - lo;
    let ones = if width == 64 {
        u64::MAX
    } else {
        (1_u64 << width) - 1
    };
    ones << lo
}

#[inline]
fn row_run_len(row: &[u64], x0: usize, width: usize) -> usize {
    let mut w_idx = x0 >> 6;
    let bit = x0 & 63;
    let first_run = (!(row[w_idx] >> bit)).trailing_zeros() as usize;
    if first_run < 64 - bit {
        return (x0 + first_run).min(width) - x0;
    }
    let mut x = x0 + (64 - bit);
    w_idx += 1;
    while x < width && w_idx < row.len() {
        let word = row[w_idx];
        if word == u64::MAX {
            x += 64;
            w_idx += 1;
        } else {
            x += (!word).trailing_zeros() as usize;
            break;
        }
    }
    x.min(width) - x0
}

#[inline]
fn row_span_is_full(row: &[u64], x0: usize, x1: usize) -> bool {
    let first_w = x0 >> 6;
    let last_w = (x1 - 1) >> 6;
    let first_b = x0 & 63;
    let last_b_excl = ((x1 - 1) & 63) + 1;
    if first_w == last_w {
        let mask = span_mask_in_word(first_b, last_b_excl);
        return (row[first_w] & mask) == mask;
    }
    let head_mask = span_mask_in_word(first_b, 64);
    if (row[first_w] & head_mask) != head_mask {
        return false;
    }
    for &word in &row[first_w + 1..last_w] {
        if word != u64::MAX {
            return false;
        }
    }
    let tail_mask = span_mask_in_word(0, last_b_excl);
    (row[last_w] & tail_mask) == tail_mask
}

#[inline]
fn row_span_clear(row: &mut [u64], x0: usize, x1: usize) {
    let first_w = x0 >> 6;
    let last_w = (x1 - 1) >> 6;
    let first_b = x0 & 63;
    let last_b_excl = ((x1 - 1) & 63) + 1;
    if first_w == last_w {
        row[first_w] &= !span_mask_in_word(first_b, last_b_excl);
        return;
    }
    row[first_w] &= !span_mask_in_word(first_b, 64);
    for word in &mut row[first_w + 1..last_w] {
        *word = 0;
    }
    row[last_w] &= !span_mask_in_word(0, last_b_excl);
}

#[inline]
fn dense_bitset_fits(volume: Option<i64>, count: usize) -> bool {
    let Some(v) = volume else {
        return false;
    };
    if v <= 0 || (v as u64) > DENSE_MAX_BITS as u64 {
        return false;
    }
    let cap = count.saturating_mul(DENSE_SPARSITY_FACTOR).max(65_536);
    (v as usize) <= cap
}

fn greedy_mesh_2d_bitset(
    min_xy: [i32; 2],
    dims: [usize; 2],
    words_per_row: usize,
    bits: &mut [u64],
    input_cells: usize,
    cell_size: [f32; 2],
    origin: [f32; 2],
) -> TileMapLayerCollider2D {
    let [cw, ch] = cell_size;
    let [w, h] = dims;
    let mut boxes = Vec::new();
    for ly in 0..h {
        let row_off = ly * words_per_row;
        for w_idx in 0..words_per_row {
            while bits[row_off + w_idx] != 0 {
                let bit = bits[row_off + w_idx].trailing_zeros() as usize;
                let x0 = w_idx * 64 + bit;
                if x0 >= w {
                    break;
                }
                let wx = row_run_len(&bits[row_off..row_off + words_per_row], x0, w);
                let x1 = x0 + wx;
                let mut hy = 1_usize;
                while ly + hy < h {
                    let next_off = (ly + hy) * words_per_row;
                    if !row_span_is_full(&bits[next_off..next_off + words_per_row], x0, x1) {
                        break;
                    }
                    hy += 1;
                }
                for dy in 0..hy {
                    let clr_off = (ly + dy) * words_per_row;
                    row_span_clear(&mut bits[clr_off..clr_off + words_per_row], x0, x1);
                }

                let x = (i64::from(min_xy[0]) + x0 as i64) as i32;
                let y = (i64::from(min_xy[1]) + ly as i64) as i32;
                let half_extents = [(wx as f32 * cw) * 0.5, (hy as f32 * ch) * 0.5];
                let center = [
                    origin[0] + x as f32 * cw + half_extents[0],
                    origin[1] + y as f32 * ch + half_extents[1],
                ];
                boxes.push(MergedAabb2D {
                    min_cell: [x, y],
                    size_cells: [wx as i32, hy as i32],
                    center,
                    half_extents,
                });
            }
        }
    }
    let stats = GreedyMeshStats::from_counts(input_cells, boxes.len());
    TileMapLayerCollider2D {
        cell_size: [cw, ch],
        origin,
        boxes,
        stats,
    }
}

fn greedy_mesh_3d_bitset(
    min_xyz: [i32; 3],
    dims: [usize; 3],
    words_per_row: usize,
    bits: &mut [u64],
    input_cells: usize,
    cs: Vec3,
    origin: Vec3,
) -> GridMapCollider3D {
    let [sx, sy, sz] = dims;
    let layer_words = sz * words_per_row;
    let mut boxes = Vec::new();
    for ly in 0..sy {
        let layer_off = ly * layer_words;
        for lz in 0..sz {
            let row_off = layer_off + lz * words_per_row;
            for w_idx in 0..words_per_row {
                while bits[row_off + w_idx] != 0 {
                    let bit = bits[row_off + w_idx].trailing_zeros() as usize;
                    let x0 = w_idx * 64 + bit;
                    if x0 >= sx {
                        break;
                    }
                    let wx = row_run_len(&bits[row_off..row_off + words_per_row], x0, sx);
                    let x1 = x0 + wx;

                    let mut wz = 1_usize;
                    while lz + wz < sz {
                        let next_row = layer_off + (lz + wz) * words_per_row;
                        if !row_span_is_full(&bits[next_row..next_row + words_per_row], x0, x1) {
                            break;
                        }
                        wz += 1;
                    }

                    let mut wy = 1_usize;
                    'y_grow: while ly + wy < sy {
                        let next_layer = (ly + wy) * layer_words;
                        for dz in 0..wz {
                            let next_row = next_layer + (lz + dz) * words_per_row;
                            if !row_span_is_full(&bits[next_row..next_row + words_per_row], x0, x1)
                            {
                                break 'y_grow;
                            }
                        }
                        wy += 1;
                    }

                    for dy in 0..wy {
                        let clr_layer = (ly + dy) * layer_words;
                        for dz in 0..wz {
                            let clr_row = clr_layer + (lz + dz) * words_per_row;
                            row_span_clear(&mut bits[clr_row..clr_row + words_per_row], x0, x1);
                        }
                    }

                    let x = (i64::from(min_xyz[0]) + x0 as i64) as i32;
                    let y = (i64::from(min_xyz[1]) + ly as i64) as i32;
                    let z = (i64::from(min_xyz[2]) + lz as i64) as i32;
                    let half_extents = Vec3::new(wx as f32, wy as f32, wz as f32) * cs * 0.5;
                    let center =
                        origin + Vec3::new(x as f32, y as f32, z as f32) * cs + half_extents;
                    boxes.push(MergedAabb3D {
                        min_cell: [x, y, z],
                        size_cells: [wx as i32, wy as i32, wz as i32],
                        center,
                        half_extents,
                    });
                }
            }
        }
    }
    let stats = GreedyMeshStats::from_counts(input_cells, boxes.len());
    GridMapCollider3D {
        cell_size: cs,
        origin,
        boxes,
        stats,
    }
}

impl TileMapLayerCollider2D {
    /// Build a greedy-meshed 2D tilemap collider from an arbitrary iterator of solid cell coordinates.
    #[must_use]
    pub fn from_cells(
        cell_size: [f32; 2],
        origin: [f32; 2],
        cells: impl IntoIterator<Item = [i32; 2]>,
    ) -> Self {
        let cw = cell_size[0].abs().max(1e-4);
        let ch = cell_size[1].abs().max(1e-4);
        let raw: Vec<[i32; 2]> = cells.into_iter().collect();
        if raw.is_empty() {
            return Self {
                cell_size: [cw, ch],
                origin,
                boxes: Vec::new(),
                stats: GreedyMeshStats::from_counts(0, 0),
            };
        }

        let mut min_x = raw[0][0];
        let mut max_x = raw[0][0];
        let mut min_y = raw[0][1];
        let mut max_y = raw[0][1];
        for &[x, y] in &raw[1..] {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let w_i64 = i64::from(max_x) - i64::from(min_x) + 1;
        let h_i64 = i64::from(max_y) - i64::from(min_y) + 1;
        if dense_bitset_fits(w_i64.checked_mul(h_i64), raw.len()) {
            let w = w_i64 as usize;
            let h = h_i64 as usize;
            let words_per_row = w.div_ceil(64);
            let total_words = h.checked_mul(words_per_row);
            if let Some(tw) = total_words
                && tw <= DENSE_MAX_BITS / 64 + 1
            {
                let mut bits = vec![0_u64; tw];
                let mut unique = 0_usize;
                for [x, y] in raw {
                    let lx = (i64::from(x) - i64::from(min_x)) as usize;
                    let ly = (i64::from(y) - i64::from(min_y)) as usize;
                    let word = &mut bits[ly * words_per_row + (lx >> 6)];
                    let mask = 1_u64 << (lx & 63);
                    if (*word & mask) == 0 {
                        *word |= mask;
                        unique += 1;
                    }
                }
                return greedy_mesh_2d_bitset(
                    [min_x, min_y],
                    [w, h],
                    words_per_row,
                    &mut bits,
                    unique,
                    [cw, ch],
                    origin,
                );
            }
        }

        // Sparse fallback: sort by (y, x) via BTreeSet for exact deterministic merging.
        let mut remaining: BTreeSet<(i32, i32)> = raw.into_iter().map(|[x, y]| (y, x)).collect();
        let input_cells = remaining.len();
        let mut boxes = Vec::new();

        while let Some(&(y, x)) = remaining.first() {
            let mut w = 1_i32;
            while remaining.contains(&(y, x + w)) {
                w += 1;
            }
            let mut h = 1_i32;
            while (0..w).all(|dx| remaining.contains(&(y + h, x + dx))) {
                h += 1;
            }
            for dy in 0..h {
                for dx in 0..w {
                    remaining.remove(&(y + dy, x + dx));
                }
            }

            let half_extents = [(w as f32 * cw) * 0.5, (h as f32 * ch) * 0.5];
            let center = [
                origin[0] + x as f32 * cw + half_extents[0],
                origin[1] + y as f32 * ch + half_extents[1],
            ];
            boxes.push(MergedAabb2D {
                min_cell: [x, y],
                size_cells: [w, h],
                center,
                half_extents,
            });
        }

        let stats = GreedyMeshStats::from_counts(input_cells, boxes.len());
        Self {
            cell_size: [cw, ch],
            origin,
            boxes,
            stats,
        }
    }

    /// Build from a row-major dense boolean grid (`solid[y * width + x]`).
    #[must_use]
    pub fn from_dense_grid(
        width: usize,
        height: usize,
        cell_size: [f32; 2],
        origin: [f32; 2],
        solid: &[bool],
    ) -> Self {
        let cw = cell_size[0].abs().max(1e-4);
        let ch = cell_size[1].abs().max(1e-4);
        if width == 0 || height == 0 || solid.is_empty() {
            return Self {
                cell_size: [cw, ch],
                origin,
                boxes: Vec::new(),
                stats: GreedyMeshStats::from_counts(0, 0),
            };
        }
        let words_per_row = width.div_ceil(64);
        if let Some(total_words) = height.checked_mul(words_per_row)
            && total_words <= DENSE_MAX_BITS / 64 + 1
        {
            let mut bits = vec![0_u64; total_words];
            let mut count = 0_usize;
            for y in 0..height {
                let Some(src_start) = y.checked_mul(width) else {
                    break;
                };
                if src_start >= solid.len() {
                    break;
                }
                let row_len = (solid.len() - src_start).min(width);
                let row_off = y * words_per_row;
                for (x, &occ) in solid[src_start..src_start + row_len].iter().enumerate() {
                    if occ {
                        bits[row_off + (x >> 6)] |= 1_u64 << (x & 63);
                        count += 1;
                    }
                }
            }
            return greedy_mesh_2d_bitset(
                [0, 0],
                [width, height],
                words_per_row,
                &mut bits,
                count,
                [cw, ch],
                origin,
            );
        }

        let iter = (0..height).flat_map(|y| {
            (0..width).filter_map(move |x| {
                solid
                    .get(y * width + x)
                    .copied()
                    .unwrap_or(false)
                    .then_some([x as i32, y as i32])
            })
        });
        Self::from_cells(cell_size, origin, iter)
    }

    /// Partition tiles by collision-layer/material ID and greedy-mesh each layer independently.
    #[must_use]
    pub fn from_cell_layers(
        cell_size: [f32; 2],
        origin: [f32; 2],
        cells: impl IntoIterator<Item = ([i32; 2], u32)>,
    ) -> BTreeMap<u32, Self> {
        group_cells_by_layer(cells, |list| Self::from_cells(cell_size, origin, list))
    }

    /// Emit a minimal [`ShapeConfig2D::Compound`] of axis-aligned cuboids (or `None` if empty).
    #[must_use]
    pub fn to_shape_config(&self) -> Option<ShapeConfig2D> {
        (!self.boxes.is_empty()).then(|| {
            ShapeConfig2D::Compound(
                self.boxes
                    .iter()
                    .map(|b| {
                        (
                            b.center,
                            0.0_f32,
                            ShapeConfig2D::Cuboid {
                                half_extents: b.half_extents,
                            },
                        )
                    })
                    .collect(),
            )
        })
    }

    /// Install this greedy-meshed tilemap as a fixed compound collider body in [`RapierSpace2D`].
    #[allow(clippy::too_many_arguments)]
    pub fn install_in_space_2d(
        &self,
        body_id: NodeId,
        space: &mut RapierSpace2D,
        restitution: f32,
        friction: f32,
        collision_layer: u32,
        collision_mask: u32,
    ) -> Option<r2d::ColliderHandle> {
        let shape = self.to_shape_config()?;
        space.add_rigid_body(
            body_id,
            &RigidBodyConfig2D {
                body_type: BodyType::Fixed,
                position: [0.0, 0.0],
                collision_layer,
                collision_mask,
                ..Default::default()
            },
        );
        space.add_collider(
            body_id,
            shape,
            restitution,
            friction,
            collision_layer,
            collision_mask,
        )
    }

    /// True if any merged rectangle contains grid cell `[cx, cy]`.
    #[must_use]
    pub fn contains_cell(&self, cx: i32, cy: i32) -> bool {
        self.boxes.iter().any(|b| b.contains_cell(cx, cy))
    }

    /// Verify 100% geometric occupancy equivalence with `expected` (no gaps, no extra cells, no overlaps).
    #[must_use]
    pub fn verify_exact_equivalence(&self, expected: &BTreeSet<[i32; 2]>) -> bool {
        let mut covered = BTreeSet::new();
        for b in &self.boxes {
            for dy in 0..b.size_cells[1] {
                for dx in 0..b.size_cells[0] {
                    if !covered.insert([b.min_cell[0] + dx, b.min_cell[1] + dy]) {
                        return false;
                    }
                }
            }
        }
        covered == *expected
    }
}

/// One merged 3D axis-aligned cuboid emitted from a greedy-meshed [`GridMapCollider3D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergedAabb3D {
    /// Minimum voxel index `[min_x, min_y, min_z]`.
    pub min_cell: [i32; 3],
    /// Span in voxels `[size_x, size_y, size_z]`.
    pub size_cells: [i32; 3],
    /// World-space cuboid center.
    pub center: Vec3,
    /// World-space cuboid half-extents.
    pub half_extents: Vec3,
}

impl MergedAabb3D {
    /// True if integer voxel `[cx, cy, cz]` falls inside this merged cuboid.
    #[must_use]
    pub fn contains_cell(&self, cx: i32, cy: i32, cz: i32) -> bool {
        in_span(cx, self.min_cell[0], self.size_cells[0])
            && in_span(cy, self.min_cell[1], self.size_cells[1])
            && in_span(cz, self.min_cell[2], self.size_cells[2])
    }
}

/// Greedy-meshed 3D voxel `GridMap` compound collider (`ShapeConfig3D::Compound`).
///
/// Mirrors Godot 4 `GridMap` collision baking (`modules/gridmap/grid_map.cpp`), coalescing
/// contiguous 3D voxel cells into maximal axis-aligned cuboids (X -> Z -> Y expansion order so
/// floors, ceilings, and walls merge into single slabs) to cut collider counts by 10x–50x+.
#[derive(Clone, Debug, PartialEq)]
pub struct GridMapCollider3D {
    pub cell_size: Vec3,
    pub origin: Vec3,
    pub boxes: Vec<MergedAabb3D>,
    pub stats: GreedyMeshStats,
}

impl GridMapCollider3D {
    /// Build a greedy-meshed 3D `GridMap` compound collider from an iterator of occupied voxel coordinates.
    #[must_use]
    pub fn from_cells(
        cell_size: Vec3,
        origin: Vec3,
        cells: impl IntoIterator<Item = [i32; 3]>,
    ) -> Self {
        let cs = cell_size.abs().max(Vec3::splat(1e-4));
        let raw: Vec<[i32; 3]> = cells.into_iter().collect();
        if raw.is_empty() {
            return Self {
                cell_size: cs,
                origin,
                boxes: Vec::new(),
                stats: GreedyMeshStats::from_counts(0, 0),
            };
        }

        let mut min_x = raw[0][0];
        let mut max_x = raw[0][0];
        let mut min_y = raw[0][1];
        let mut max_y = raw[0][1];
        let mut min_z = raw[0][2];
        let mut max_z = raw[0][2];
        for &[x, y, z] in &raw[1..] {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
        let sx_i64 = i64::from(max_x) - i64::from(min_x) + 1;
        let sy_i64 = i64::from(max_y) - i64::from(min_y) + 1;
        let sz_i64 = i64::from(max_z) - i64::from(min_z) + 1;
        let vol = sx_i64
            .checked_mul(sy_i64)
            .and_then(|xy| xy.checked_mul(sz_i64));
        if dense_bitset_fits(vol, raw.len()) {
            let sx = sx_i64 as usize;
            let sy = sy_i64 as usize;
            let sz = sz_i64 as usize;
            let words_per_row = sx.div_ceil(64);
            let total_words = sy
                .checked_mul(sz)
                .and_then(|yz| yz.checked_mul(words_per_row));
            if let Some(tw) = total_words
                && tw <= DENSE_MAX_BITS / 64 + 1
            {
                let layer_words = sz * words_per_row;
                let mut bits = vec![0_u64; tw];
                let mut unique = 0_usize;
                for [x, y, z] in raw {
                    let lx = (i64::from(x) - i64::from(min_x)) as usize;
                    let ly = (i64::from(y) - i64::from(min_y)) as usize;
                    let lz = (i64::from(z) - i64::from(min_z)) as usize;
                    let word = &mut bits[ly * layer_words + lz * words_per_row + (lx >> 6)];
                    let mask = 1_u64 << (lx & 63);
                    if (*word & mask) == 0 {
                        *word |= mask;
                        unique += 1;
                    }
                }
                return greedy_mesh_3d_bitset(
                    [min_x, min_y, min_z],
                    [sx, sy, sz],
                    words_per_row,
                    &mut bits,
                    unique,
                    cs,
                    origin,
                );
            }
        }

        // Sparse fallback: sort by (y, z, x) via BTreeSet for exact deterministic merging.
        let mut remaining: BTreeSet<(i32, i32, i32)> =
            raw.into_iter().map(|[x, y, z]| (y, z, x)).collect();
        let input_cells = remaining.len();
        let mut boxes = Vec::new();

        while let Some(&(y, z, x)) = remaining.first() {
            let mut wx = 1_i32;
            while remaining.contains(&(y, z, x + wx)) {
                wx += 1;
            }
            let mut wz = 1_i32;
            while (0..wx).all(|dx| remaining.contains(&(y, z + wz, x + dx))) {
                wz += 1;
            }
            let mut wy = 1_i32;
            while (0..wz).all(|dz| (0..wx).all(|dx| remaining.contains(&(y + wy, z + dz, x + dx))))
            {
                wy += 1;
            }
            for dy in 0..wy {
                for dz in 0..wz {
                    for dx in 0..wx {
                        remaining.remove(&(y + dy, z + dz, x + dx));
                    }
                }
            }

            let half_extents = Vec3::new(wx as f32, wy as f32, wz as f32) * cs * 0.5;
            let center = origin + Vec3::new(x as f32, y as f32, z as f32) * cs + half_extents;
            boxes.push(MergedAabb3D {
                min_cell: [x, y, z],
                size_cells: [wx, wy, wz],
                center,
                half_extents,
            });
        }

        let stats = GreedyMeshStats::from_counts(input_cells, boxes.len());
        Self {
            cell_size: cs,
            origin,
            boxes,
            stats,
        }
    }

    /// Build from a dense 3D boolean array indexed as `x + z * size_x + y * size_x * size_z`.
    #[must_use]
    pub fn from_dense_grid(
        size_x: usize,
        size_y: usize,
        size_z: usize,
        cell_size: Vec3,
        origin: Vec3,
        solid: &[bool],
    ) -> Self {
        let cs = cell_size.abs().max(Vec3::splat(1e-4));
        if size_x == 0 || size_y == 0 || size_z == 0 || solid.is_empty() {
            return Self {
                cell_size: cs,
                origin,
                boxes: Vec::new(),
                stats: GreedyMeshStats::from_counts(0, 0),
            };
        }
        let words_per_row = size_x.div_ceil(64);
        if let Some(total_words) = size_y
            .checked_mul(size_z)
            .and_then(|yz| yz.checked_mul(words_per_row))
            && total_words <= DENSE_MAX_BITS / 64 + 1
        {
            let layer_words = size_z * words_per_row;
            let mut bits = vec![0_u64; total_words];
            let mut count = 0_usize;
            for y in 0..size_y {
                let Some(layer_src) = y.checked_mul(size_z).and_then(|yz| yz.checked_mul(size_x))
                else {
                    break;
                };
                if layer_src >= solid.len() {
                    break;
                }
                let layer_off = y * layer_words;
                for z in 0..size_z {
                    let src_start = layer_src + z * size_x;
                    if src_start >= solid.len() {
                        break;
                    }
                    let row_len = (solid.len() - src_start).min(size_x);
                    let row_off = layer_off + z * words_per_row;
                    for (x, &occ) in solid[src_start..src_start + row_len].iter().enumerate() {
                        if occ {
                            bits[row_off + (x >> 6)] |= 1_u64 << (x & 63);
                            count += 1;
                        }
                    }
                }
            }
            return greedy_mesh_3d_bitset(
                [0, 0, 0],
                [size_x, size_y, size_z],
                words_per_row,
                &mut bits,
                count,
                cs,
                origin,
            );
        }

        let iter = (0..size_y).flat_map(|y| {
            (0..size_z).flat_map(move |z| {
                (0..size_x).filter_map(move |x| {
                    let idx = x + z * size_x + y * size_x * size_z;
                    solid
                        .get(idx)
                        .copied()
                        .unwrap_or(false)
                        .then_some([x as i32, y as i32, z as i32])
                })
            })
        });
        Self::from_cells(cell_size, origin, iter)
    }

    /// Partition 3D voxels by material/collision-layer ID and greedy-mesh each layer independently.
    #[must_use]
    pub fn from_cell_layers(
        cell_size: Vec3,
        origin: Vec3,
        cells: impl IntoIterator<Item = ([i32; 3], u32)>,
    ) -> BTreeMap<u32, Self> {
        group_cells_by_layer(cells, |list| Self::from_cells(cell_size, origin, list))
    }

    /// Emit a minimal [`ShapeConfig3D::Compound`] of axis-aligned cuboids (or `None` if empty).
    #[must_use]
    pub fn to_shape_config(&self) -> Option<ShapeConfig3D> {
        (!self.boxes.is_empty()).then(|| {
            ShapeConfig3D::Compound(
                self.boxes
                    .iter()
                    .map(|b| {
                        (
                            b.center,
                            Quat::IDENTITY,
                            ShapeConfig3D::Cuboid {
                                half_extents: b.half_extents,
                            },
                        )
                    })
                    .collect(),
            )
        })
    }

    /// Install this greedy-meshed 3D `GridMap` as a fixed compound collider in [`RapierSpace3D`].
    #[allow(clippy::too_many_arguments)]
    pub fn install_in_space_3d(
        &self,
        body_id: NodeId,
        space: &mut RapierSpace3D,
        restitution: f32,
        friction: f32,
        collision_layer: u32,
        collision_mask: u32,
    ) -> Option<r3d::ColliderHandle> {
        let shape = self.to_shape_config()?;
        space.add_rigid_body(
            body_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                collision_layer,
                collision_mask,
                ..Default::default()
            },
        );
        space.add_collider(
            body_id,
            shape,
            restitution,
            friction,
            collision_layer,
            collision_mask,
        )
    }

    /// True if any merged cuboid contains voxel `[cx, cy, cz]`.
    #[must_use]
    pub fn contains_cell(&self, cx: i32, cy: i32, cz: i32) -> bool {
        self.boxes.iter().any(|b| b.contains_cell(cx, cy, cz))
    }

    /// Verify 100% geometric occupancy equivalence with `expected` (no gaps, no extra voxels, no overlaps).
    #[must_use]
    pub fn verify_exact_equivalence(&self, expected: &BTreeSet<[i32; 3]>) -> bool {
        let mut covered = BTreeSet::new();
        for b in &self.boxes {
            for dy in 0..b.size_cells[1] {
                for dz in 0..b.size_cells[2] {
                    for dx in 0..b.size_cells[0] {
                        if !covered.insert([
                            b.min_cell[0] + dx,
                            b.min_cell[1] + dy,
                            b.min_cell[2] + dz,
                        ]) {
                            return false;
                        }
                    }
                }
            }
        }
        covered == *expected
    }
}

// ============================================================================
// 3. Streaming Chunked HeightMapShape3D Terrain Colliders & Nav Triangles
// ============================================================================

/// Integer grid coordinates `(cx, cz)` of a streaming terrain chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeightMapChunkCoord {
    pub cx: i32,
    pub cz: i32,
}

impl HeightMapChunkCoord {
    /// Construct a new chunk coordinate.
    #[must_use]
    pub const fn new(cx: i32, cz: i32) -> Self {
        Self { cx, cz }
    }
}

/// Indexed world-space terrain surface triangles ready for navmesh baking (`NavGeometryInput`).
///
/// Triangles use CCW upward-facing (`+Y`) winding matching `parry3d::shape::HeightField`'s exact
/// cell triangulation diagonal (`[v00, v10, v01]` and `[v10, v11, v01]`), with continuous
/// boundary seam normals stored in `vertex_normals`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerrainNavMeshTriangles {
    /// World-space vertex positions (`NavGeometryInput::vertices`).
    pub vertices: Vec<Vec3>,
    /// CCW upward-facing triangle index triplets (`NavGeometryInput::indices`).
    pub indices: Vec<[u32; 3]>,
    /// Smooth seam-continuous unit vertex normals aligned 1:1 with `vertices`.
    pub vertex_normals: Vec<Vec3>,
    /// Geometric unit face normals aligned 1:1 with `indices`.
    pub face_normals: Vec<Vec3>,
}

impl TerrainNavMeshTriangles {
    /// Borrow `(vertices, indices)` slices for `NavGeometryInput` consumers.
    #[must_use]
    pub fn as_nav_slices(&self) -> (&[Vec3], &[[u32; 3]]) {
        (&self.vertices, &self.indices)
    }

    /// Consume into `(vertices, indices)` compatible with `NavGeometryInput`.
    #[must_use]
    pub fn into_indexed_mesh(self) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        (self.vertices, self.indices)
    }
}

/// Summary returned by [`StreamingHeightMapTerrain3D::stream_around`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TerrainStreamReport {
    pub loaded: Vec<HeightMapChunkCoord>,
    pub unloaded: Vec<HeightMapChunkCoord>,
    pub active_chunks: usize,
}

/// Single heightfield terrain chunk registered in [`RapierSpace3D`].
///
/// Mirrors Godot 4 `HeightMapShape3D` (`scene/resources/3d/height_map_shape_3d.h`) mapped onto
/// `parry3d::shape::HeightField` column-major `Array2` storage (`heights[iz + ix * samples_per_side]`,
/// where row `iz` advances along `+Z` and column `ix` advances along `+X`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeightMapChunk3D {
    pub coord: HeightMapChunkCoord,
    pub body_id: NodeId,
    /// Number of height samples along each edge (`>= 2`; quads per edge = `samples_per_side - 1`).
    pub samples_per_side: usize,
    /// World-space width & depth of this square chunk in meters.
    pub chunk_world_size: f32,
    /// Column-major heights (`heights_col_major[iz + ix * samples_per_side]`) matching `parry3d::Array2`.
    pub heights_col_major: Vec<f32>,
    /// Seam-continuous vertex normals indexed identically to `heights_col_major` (`iz + ix * samples_per_side`).
    pub vertex_normals: Vec<Vec3>,
}

#[inline]
fn normal_from_slopes(dh_dx: f32, dh_dz: f32) -> Vec3 {
    Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero()
}

/// Emit CCW upward-facing triangles matching `parry3d::HeightField` cell diagonal (`[v00, v10, v01]`,
/// `[v10, v11, v01]`), shared by single-chunk and welded multi-chunk navmesh extraction.
fn emit_grid_nav_triangles(
    n: usize,
    vertices: &[Vec3],
    vid_at: impl Fn(usize, usize) -> u32,
    min_normal_y: Option<f32>,
    indices: &mut Vec<[u32; 3]>,
    face_normals: &mut Vec<Vec3>,
) {
    for iz in 0..(n - 1) {
        for ix in 0..(n - 1) {
            let v00 = vid_at(ix, iz);
            let v10 = vid_at(ix, iz + 1);
            let v01 = vid_at(ix + 1, iz);
            let v11 = vid_at(ix + 1, iz + 1);
            for tri in [[v00, v10, v01], [v10, v11, v01]] {
                let a = vertices[tri[0] as usize];
                let fnrm = (vertices[tri[1] as usize] - a)
                    .cross(vertices[tri[2] as usize] - a)
                    .normalize_or_zero();
                if min_normal_y.is_none_or(|min_y| fnrm.y >= min_y) {
                    indices.push(tri);
                    face_normals.push(fnrm);
                }
            }
        }
    }
}

impl HeightMapChunk3D {
    /// World-space cell spacing between adjacent height samples.
    #[must_use]
    pub fn cell_step(&self) -> f32 {
        self.chunk_world_size / (self.samples_per_side.saturating_sub(1).max(1) as f32)
    }

    /// World-space center of this chunk (the rigid-body pose passed to `RapierSpace3D`, since
    /// `parry3d::HeightField` spans `[-scale/2, +scale/2]` around its body origin).
    #[must_use]
    pub fn world_center(&self) -> Vec3 {
        Vec3::new(
            (self.coord.cx as f32 + 0.5) * self.chunk_world_size,
            0.0,
            (self.coord.cz as f32 + 0.5) * self.chunk_world_size,
        )
    }

    /// Global integer grid index `(global_ix, global_iz)` for local sample `(ix, iz)`.
    ///
    /// Guarantees bit-exact identical `(wx, wz)` coordinates on shared boundaries between
    /// adjacent chunks `(cx, cz)` and `(cx + 1, cz)` / `(cx, cz + 1)`.
    #[must_use]
    pub fn global_sample_index(&self, ix: usize, iz: usize) -> (i64, i64) {
        let cells = (self.samples_per_side - 1) as i64;
        (
            self.coord.cx as i64 * cells + ix as i64,
            self.coord.cz as i64 * cells + iz as i64,
        )
    }

    /// World-space position of local sample `(ix, iz)`.
    #[must_use]
    pub fn vertex_world_position(&self, ix: usize, iz: usize) -> Vec3 {
        let (gx, gz) = self.global_sample_index(ix, iz);
        let step = self.cell_step();
        Vec3::new(gx as f32 * step, self.height_at(ix, iz), gz as f32 * step)
    }

    /// Height value at local sample `(ix, iz)` (`ix` along `+X`, `iz` along `+Z`).
    #[must_use]
    pub fn height_at(&self, ix: usize, iz: usize) -> f32 {
        self.heights_col_major[iz.min(self.samples_per_side - 1)
            + ix.min(self.samples_per_side - 1) * self.samples_per_side]
    }

    /// Smooth seam-continuous unit vertex normal at local sample `(ix, iz)`.
    #[must_use]
    pub fn normal_at(&self, ix: usize, iz: usize) -> Vec3 {
        self.vertex_normals[iz.min(self.samples_per_side - 1)
            + ix.min(self.samples_per_side - 1) * self.samples_per_side]
    }

    /// Sample a chunk from a continuous height function `height_fn(world_x, world_z) -> y`
    /// using a 1-ring halo outside `[0..samples_per_side)` so boundary seam normals are
    /// bit-for-bit identical across adjacent chunk borders.
    #[must_use]
    pub fn from_height_fn(
        coord: HeightMapChunkCoord,
        body_id: NodeId,
        samples_per_side: usize,
        chunk_world_size: f32,
        height_fn: impl Fn(f32, f32) -> f32,
    ) -> Self {
        let n = samples_per_side.max(2);
        let size = chunk_world_size.abs().max(0.1);
        let cells = (n - 1) as i64;
        let step = size / (n - 1) as f32;
        let (base_gx, base_gz) = (coord.cx as i64 * cells, coord.cz as i64 * cells);

        // Evaluate (n + 2) x (n + 2) halo grid so central differences never clamp at seams.
        let halo_n = n + 2;
        let mut halo = vec![0.0_f32; halo_n * halo_n];
        for hz in 0..halo_n {
            let wz = (base_gz + hz as i64 - 1) as f32 * step;
            for hx in 0..halo_n {
                let wx = (base_gx + hx as i64 - 1) as f32 * step;
                let h = height_fn(wx, wz);
                halo[hz + hx * halo_n] = if h.is_finite() { h } else { 0.0 };
            }
        }

        let mut heights_col_major = vec![0.0_f32; n * n];
        let mut vertex_normals = vec![Vec3::Y; n * n];
        let inv_2step = 1.0 / (2.0 * step);

        for ix in 0..n {
            let hx = ix + 1;
            for iz in 0..n {
                let hz = iz + 1;
                let idx = iz + ix * n;
                heights_col_major[idx] = halo[hz + hx * halo_n];
                let dh_dx =
                    (halo[hz + (hx + 1) * halo_n] - halo[hz + (hx - 1) * halo_n]) * inv_2step;
                let dh_dz =
                    (halo[(hz + 1) + hx * halo_n] - halo[(hz - 1) + hx * halo_n]) * inv_2step;
                vertex_normals[idx] = normal_from_slopes(dh_dx, dh_dz);
            }
        }

        Self {
            coord,
            body_id,
            samples_per_side: n,
            chunk_world_size: size,
            heights_col_major,
            vertex_normals,
        }
    }

    /// Build a chunk from a row-major `[iz * samples_per_side + ix]` height slice (clamped interior
    /// normals initially; call [`StreamingHeightMapTerrain3D::stitch_seam_normals`] once neighboring
    /// chunks are present to compute continuous cross-seam central-difference normals).
    #[must_use]
    pub fn from_row_major_heights(
        coord: HeightMapChunkCoord,
        body_id: NodeId,
        samples_per_side: usize,
        chunk_world_size: f32,
        heights_row_major_zx: &[f32],
    ) -> Self {
        let n = samples_per_side.max(2);
        let size = chunk_world_size.abs().max(0.1);
        let mut heights_col_major = vec![0.0_f32; n * n];
        for iz in 0..n {
            for ix in 0..n {
                let h = heights_row_major_zx
                    .get(iz * n + ix)
                    .copied()
                    .unwrap_or(0.0);
                heights_col_major[iz + ix * n] = if h.is_finite() { h } else { 0.0 };
            }
        }
        let mut chunk = Self {
            coord,
            body_id,
            samples_per_side: n,
            chunk_world_size: size,
            heights_col_major,
            vertex_normals: vec![Vec3::Y; n * n],
        };
        chunk.recompute_local_normals();
        chunk
    }

    /// Recompute vertex normals from this chunk's internal height samples alone.
    pub fn recompute_local_normals(&mut self) {
        let n = self.samples_per_side;
        let step = self.cell_step();
        for ix in 0..n {
            let (ix_m, ix_p) = (ix.saturating_sub(1), (ix + 1).min(n - 1));
            let dx = ((ix_p - ix_m).max(1) as f32) * step;
            for iz in 0..n {
                let (iz_m, iz_p) = (iz.saturating_sub(1), (iz + 1).min(n - 1));
                let dz = ((iz_p - iz_m).max(1) as f32) * step;
                let dh_dx = (self.height_at(ix_p, iz) - self.height_at(ix_m, iz)) / dx;
                let dh_dz = (self.height_at(ix, iz_p) - self.height_at(ix, iz_m)) / dz;
                self.vertex_normals[iz + ix * n] = normal_from_slopes(dh_dx, dh_dz);
            }
        }
    }

    /// Build the [`ShapeConfig3D::HeightField`] matching this chunk's exact heights and scale.
    #[must_use]
    pub fn to_shape_config(&self) -> ShapeConfig3D {
        ShapeConfig3D::HeightField {
            nrows: self.samples_per_side,
            ncols: self.samples_per_side,
            heights: self.heights_col_major.clone(),
            scale: Vec3::new(self.chunk_world_size, 1.0, self.chunk_world_size),
        }
    }

    /// Evaluate exact barycentric terrain height and interpolated seam-continuous normal at
    /// `(world_x, world_z)` using `parry3d::HeightField`'s exact triangle split diagonal.
    #[must_use]
    pub fn sample_height_and_normal(&self, world_x: f32, world_z: f32) -> Option<(f32, Vec3)> {
        let min_x = self.coord.cx as f32 * self.chunk_world_size;
        let min_z = self.coord.cz as f32 * self.chunk_world_size;
        if world_x < min_x - 1e-4
            || world_x > min_x + self.chunk_world_size + 1e-4
            || world_z < min_z - 1e-4
            || world_z > min_z + self.chunk_world_size + 1e-4
        {
            return None;
        }

        let step = self.cell_step();
        let max_cell = self.samples_per_side - 2;
        let fx = ((world_x - min_x) / step).clamp(0.0, (self.samples_per_side - 1) as f32);
        let fz = ((world_z - min_z) / step).clamp(0.0, (self.samples_per_side - 1) as f32);
        let (ix, iz) = (
            (fx.floor() as usize).min(max_cell),
            (fz.floor() as usize).min(max_cell),
        );
        let (u, v) = (
            (fx - ix as f32).clamp(0.0, 1.0),
            (fz - iz as f32).clamp(0.0, 1.0),
        );

        let (h00, h10, h01, h11) = (
            self.height_at(ix, iz),
            self.height_at(ix, iz + 1),
            self.height_at(ix + 1, iz),
            self.height_at(ix + 1, iz + 1),
        );
        let (n00, n10, n01, n11) = (
            self.normal_at(ix, iz),
            self.normal_at(ix, iz + 1),
            self.normal_at(ix + 1, iz),
            self.normal_at(ix + 1, iz + 1),
        );

        // Matches parry3d::HeightField default diagonal (p10 <-> p01).
        if u + v <= 1.0 {
            let w00 = 1.0 - u - v;
            Some((
                w00 * h00 + v * h10 + u * h01,
                (n00 * w00 + n10 * v + n01 * u).normalize_or_zero(),
            ))
        } else {
            let (w11, w10, w01) = (u + v - 1.0, 1.0 - u, 1.0 - v);
            Some((
                w10 * h10 + w11 * h11 + w01 * h01,
                (n10 * w10 + n11 * w11 + n01 * w01).normalize_or_zero(),
            ))
        }
    }

    /// Extract CCW upward-facing surface triangles matching `parry3d::HeightField`'s exact mesh
    /// topology for navmesh baking (`NavGeometryInput`).
    #[must_use]
    pub fn extract_nav_triangles(&self) -> TerrainNavMeshTriangles {
        self.extract_nav_triangles_with_slope_filter(None)
    }

    /// Extract CCW upward-facing surface triangles optionally filtering out faces steeper than
    /// `max_walkable_slope_rad` (measured from `+Y`).
    #[must_use]
    pub fn extract_nav_triangles_with_slope_filter(
        &self,
        max_walkable_slope_rad: Option<f32>,
    ) -> TerrainNavMeshTriangles {
        let n = self.samples_per_side;
        let min_normal_y =
            max_walkable_slope_rad.map(|a| a.clamp(0.0, std::f32::consts::FRAC_PI_2).cos());
        let mut vertices = Vec::with_capacity(n * n);
        let mut vertex_normals = Vec::with_capacity(n * n);
        for iz in 0..n {
            for ix in 0..n {
                vertices.push(self.vertex_world_position(ix, iz));
                vertex_normals.push(self.normal_at(ix, iz));
            }
        }
        let num_tris = (n - 1) * (n - 1) * 2;
        let mut indices = Vec::with_capacity(num_tris);
        let mut face_normals = Vec::with_capacity(num_tris);
        emit_grid_nav_triangles(
            n,
            &vertices,
            |ix, iz| (iz * n + ix) as u32,
            min_normal_y,
            &mut indices,
            &mut face_normals,
        );
        TerrainNavMeshTriangles {
            vertices,
            indices,
            vertex_normals,
            face_normals,
        }
    }
}

/// Chunked streaming terrain collider manager over [`RapierSpace3D`].
///
/// Dynamically registers and unloads `ShapeConfig3D::HeightField` terrain chunks around a focus
/// position, maintains continuous cross-seam vertex normals across chunk borders, and exports
/// watertight welded `NavGeometryInput`-compatible triangle meshes for active terrain chunks.
#[derive(Clone, Debug)]
pub struct StreamingHeightMapTerrain3D {
    pub samples_per_side: usize,
    pub chunk_world_size: f32,
    pub friction: f32,
    pub restitution: f32,
    pub collision_layer: u32,
    pub collision_mask: u32,
    next_node_index: u32,
    chunks: BTreeMap<HeightMapChunkCoord, HeightMapChunk3D>,
}

impl StreamingHeightMapTerrain3D {
    /// Construct a new streaming terrain manager.
    ///
    /// - `samples_per_side`: height samples per chunk edge (`>= 2`, e.g. `17` or `33`).
    /// - `chunk_world_size`: world-space width/depth of each square chunk in meters.
    /// - `base_node_index`: starting `NodeId` index allocated deterministically to chunk bodies.
    #[must_use]
    pub fn new(samples_per_side: usize, chunk_world_size: f32, base_node_index: u32) -> Self {
        Self {
            samples_per_side: samples_per_side.max(2),
            chunk_world_size: chunk_world_size.abs().max(0.1),
            friction: 0.85,
            restitution: 0.0,
            collision_layer: 1,
            collision_mask: u32::MAX,
            next_node_index: base_node_index.max(1),
            chunks: BTreeMap::new(),
        }
    }

    fn alloc_node_id(&mut self) -> NodeId {
        let idx = self.next_node_index;
        self.next_node_index = self.next_node_index.saturating_add(1);
        NodeId::new(idx, 1)
            .unwrap_or_else(|| NodeId::new(1, 1).expect("non-zero generation NodeId must be valid"))
    }

    /// Convert a world position to its containing [`HeightMapChunkCoord`].
    #[must_use]
    pub fn world_to_chunk_coord(&self, world_pos: Vec3) -> HeightMapChunkCoord {
        HeightMapChunkCoord {
            cx: (world_pos.x / self.chunk_world_size).floor() as i32,
            cz: (world_pos.z / self.chunk_world_size).floor() as i32,
        }
    }

    /// Active loaded chunks keyed deterministically by [`HeightMapChunkCoord`].
    #[must_use]
    pub fn chunks(&self) -> &BTreeMap<HeightMapChunkCoord, HeightMapChunk3D> {
        &self.chunks
    }

    /// Look up a loaded chunk by coordinate.
    #[must_use]
    pub fn get_chunk(&self, coord: HeightMapChunkCoord) -> Option<&HeightMapChunk3D> {
        self.chunks.get(&coord)
    }

    /// Stream terrain chunks within Chebyshev radius `load_radius_chunks` around `focus_world_pos`.
    ///
    /// Entering chunks are sampled with 1-ring halo seam normals and registered as fixed
    /// `ShapeConfig3D::HeightField` bodies in `space`; leaving chunks are cleanly removed via
    /// `space.remove_rigid_body`.
    pub fn stream_around(
        &mut self,
        focus_world_pos: Vec3,
        load_radius_chunks: i32,
        space: &mut RapierSpace3D,
        height_fn: impl Fn(f32, f32) -> f32,
    ) -> TerrainStreamReport {
        let radius = load_radius_chunks.max(0);
        let center = self.world_to_chunk_coord(focus_world_pos);

        // 1. Unload out-of-range chunks deterministically via O(1) Chebyshev radius predicate (no BTreeSet).
        let mut unloaded = Vec::new();
        for &coord in self.chunks.keys() {
            if (coord.cx - center.cx).abs() > radius || (coord.cz - center.cz).abs() > radius {
                unloaded.push(coord);
            }
        }
        for &coord in &unloaded {
            self.unload_chunk(coord, space);
        }

        // 2. Load entering chunks deterministically in `(cx, cz)` order.
        let mut loaded = Vec::new();
        for cx in (center.cx - radius)..=(center.cx + radius) {
            for cz in (center.cz - radius)..=(center.cz + radius) {
                let coord = HeightMapChunkCoord::new(cx, cz);
                if self.chunks.contains_key(&coord) {
                    continue;
                }
                let body_id = self.alloc_node_id();
                let chunk = HeightMapChunk3D::from_height_fn(
                    coord,
                    body_id,
                    self.samples_per_side,
                    self.chunk_world_size,
                    &height_fn,
                );
                self.register_chunk_collider(&chunk, space);
                self.chunks.insert(coord, chunk);
                loaded.push(coord);
            }
        }

        TerrainStreamReport {
            loaded,
            unloaded,
            active_chunks: self.chunks.len(),
        }
    }

    /// Insert or replace a single chunk from pre-baked row-major heights `[iz * N + ix]` and
    /// register its `HeightField` collider in `space`. Call [`Self::stitch_seam_normals`] after
    /// inserting a batch of raw chunks to synchronize cross-seam central-difference normals.
    pub fn insert_chunk_from_heights(
        &mut self,
        coord: HeightMapChunkCoord,
        heights_row_major_zx: &[f32],
        space: &mut RapierSpace3D,
    ) -> NodeId {
        if self.chunks.contains_key(&coord) {
            self.unload_chunk(coord, space);
        }
        let body_id = self.alloc_node_id();
        let chunk = HeightMapChunk3D::from_row_major_heights(
            coord,
            body_id,
            self.samples_per_side,
            self.chunk_world_size,
            heights_row_major_zx,
        );
        self.register_chunk_collider(&chunk, space);
        self.chunks.insert(coord, chunk);
        body_id
    }

    /// Unload a chunk and remove its fixed `HeightField` rigid body & collider from `space`.
    pub fn unload_chunk(&mut self, coord: HeightMapChunkCoord, space: &mut RapierSpace3D) -> bool {
        if let Some(chunk) = self.chunks.remove(&coord) {
            space.remove_rigid_body(chunk.body_id);
            true
        } else {
            false
        }
    }

    /// Unload all active chunks from `space`.
    pub fn clear(&mut self, space: &mut RapierSpace3D) {
        let coords: Vec<HeightMapChunkCoord> = self.chunks.keys().copied().collect();
        for coord in coords {
            self.unload_chunk(coord, space);
        }
    }

    /// Stitch continuous boundary seam normals across all currently loaded adjacent chunks by
    /// exchanging 1-sample interior rows/columns across chunk borders.
    pub fn stitch_seam_normals(&mut self) {
        let n = self.samples_per_side;
        let step = self.chunk_world_size / (n - 1) as f32;
        let coords: Vec<HeightMapChunkCoord> = self.chunks.keys().copied().collect();
        let mut updated_normals: Vec<(HeightMapChunkCoord, Vec<Vec3>)> =
            Vec::with_capacity(coords.len());

        let axis_slope = |idx: usize,
                          cur_m: f32,
                          cur_0: f32,
                          cur_p: f32,
                          neg_nb: Option<f32>,
                          pos_nb: Option<f32>| {
            let (hm, dl) = if idx > 0 {
                (cur_m, step)
            } else if let Some(h) = neg_nb {
                (h, step)
            } else {
                (cur_0, 0.0)
            };
            let (hp, dr) = if idx + 1 < n {
                (cur_p, step)
            } else if let Some(h) = pos_nb {
                (h, step)
            } else {
                (cur_0, 0.0)
            };
            (hp - hm) / (dl + dr).max(step)
        };

        for coord in coords {
            let Some(chunk) = self.chunks.get(&coord) else {
                continue;
            };
            let west = self
                .chunks
                .get(&HeightMapChunkCoord::new(coord.cx - 1, coord.cz));
            let east = self
                .chunks
                .get(&HeightMapChunkCoord::new(coord.cx + 1, coord.cz));
            let north = self
                .chunks
                .get(&HeightMapChunkCoord::new(coord.cx, coord.cz - 1));
            let south = self
                .chunks
                .get(&HeightMapChunkCoord::new(coord.cx, coord.cz + 1));

            let mut normals = vec![Vec3::Y; n * n];
            for ix in 0..n {
                for iz in 0..n {
                    let h0 = chunk.height_at(ix, iz);
                    let dh_dx = axis_slope(
                        ix,
                        chunk.height_at(ix.saturating_sub(1), iz),
                        h0,
                        chunk.height_at((ix + 1).min(n - 1), iz),
                        west.map(|w| w.height_at(n - 2, iz)),
                        east.map(|e| e.height_at(1, iz)),
                    );
                    let dh_dz = axis_slope(
                        iz,
                        chunk.height_at(ix, iz.saturating_sub(1)),
                        h0,
                        chunk.height_at(ix, (iz + 1).min(n - 1)),
                        north.map(|nb| nb.height_at(ix, n - 2)),
                        south.map(|sb| sb.height_at(ix, 1)),
                    );
                    normals[iz + ix * n] = normal_from_slopes(dh_dx, dh_dz);
                }
            }
            updated_normals.push((coord, normals));
        }

        for (coord, normals) in updated_normals {
            if let Some(chunk) = self.chunks.get_mut(&coord) {
                chunk.vertex_normals = normals;
            }
        }
    }

    /// Sample terrain height and smooth normal at any world `(x, z)` covered by an active chunk.
    #[must_use]
    pub fn sample_height_and_normal(&self, world_x: f32, world_z: f32) -> Option<(f32, Vec3)> {
        let coord = self.world_to_chunk_coord(Vec3::new(world_x, 0.0, world_z));
        self.chunks
            .get(&coord)
            .and_then(|chunk| chunk.sample_height_and_normal(world_x, world_z))
    }

    /// Extract a single chunk's `NavGeometryInput`-compatible surface triangles.
    #[must_use]
    pub fn extract_chunk_nav_triangles(
        &self,
        coord: HeightMapChunkCoord,
    ) -> Option<TerrainNavMeshTriangles> {
        self.chunks
            .get(&coord)
            .map(HeightMapChunk3D::extract_nav_triangles)
    }

    /// Extract a single watertight, seam-welded `NavGeometryInput`-compatible triangle mesh
    /// spanning all active loaded chunks (welding shared boundary vertices by exact global grid
    /// coordinate `(global_ix, global_iz)` so navmesh baking sees zero boundary cracks).
    #[must_use]
    pub fn extract_active_nav_triangles(&self) -> TerrainNavMeshTriangles {
        self.extract_active_nav_triangles_with_slope_filter(None)
    }

    /// Extract seam-welded `NavGeometryInput`-compatible surface triangles across all active chunks,
    /// optionally filtering out faces steeper than `max_walkable_slope_rad`.
    #[must_use]
    pub fn extract_active_nav_triangles_with_slope_filter(
        &self,
        max_walkable_slope_rad: Option<f32>,
    ) -> TerrainNavMeshTriangles {
        let min_normal_y =
            max_walkable_slope_rad.map(|a| a.clamp(0.0, std::f32::consts::FRAC_PI_2).cos());

        let chunk_count = self.chunks.len();
        let est_tris = chunk_count * (self.samples_per_side.saturating_sub(1).pow(2)) * 2;
        let mut global_to_vid: BTreeMap<(i64, i64), u32> = BTreeMap::new();
        let mut vertices =
            Vec::with_capacity(chunk_count * self.samples_per_side * self.samples_per_side);
        let mut vertex_normals = Vec::with_capacity(vertices.capacity());
        let mut indices = Vec::with_capacity(est_tris);
        let mut face_normals = Vec::with_capacity(est_tris);
        let mut local_vids: Vec<u32> = Vec::new();

        for chunk in self.chunks.values() {
            let n = chunk.samples_per_side;
            local_vids.clear();
            local_vids.resize(n * n, 0);
            for iz in 0..n {
                for ix in 0..n {
                    let gkey = chunk.global_sample_index(ix, iz);
                    let vid = *global_to_vid.entry(gkey).or_insert_with(|| {
                        let id = vertices.len() as u32;
                        vertices.push(chunk.vertex_world_position(ix, iz));
                        vertex_normals.push(chunk.normal_at(ix, iz));
                        id
                    });
                    local_vids[iz * n + ix] = vid;
                }
            }
            emit_grid_nav_triangles(
                n,
                &vertices,
                |ix, iz| local_vids[iz * n + ix],
                min_normal_y,
                &mut indices,
                &mut face_normals,
            );
        }

        TerrainNavMeshTriangles {
            vertices,
            indices,
            vertex_normals,
            face_normals,
        }
    }

    fn register_chunk_collider(&self, chunk: &HeightMapChunk3D, space: &mut RapierSpace3D) {
        space.add_rigid_body(
            chunk.body_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: chunk.world_center(),
                collision_layer: self.collision_layer,
                collision_mask: self.collision_mask,
                ..Default::default()
            },
        );
        space.add_collider(
            chunk.body_id,
            chunk.to_shape_config(),
            self.restitution,
            self.friction,
            self.collision_layer,
            self.collision_mask,
        );
    }
}

// ============================================================================
// Unit & Determinism Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn nid(idx: u32) -> NodeId {
        NodeId::new(idx, 1).expect("valid test NodeId")
    }

    fn make_flat_floor_space(floor_id: NodeId) -> RapierSpace3D {
        let mut space = RapierSpace3D::new();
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
                half_extents: Vec3::new(250.0, 0.5, 250.0),
            },
            0.0,
            1.0,
            1,
            u32::MAX,
        );
        space
    }

    #[test]
    fn ackermann_steering_turns_inner_wheel_sharper_than_outer() {
        let (left_l, right_l) = compute_ackermann_steer_angles(0.40, 2.8, 1.7);
        assert!(left_l > 0.40 && right_l < 0.40 && right_l > 0.0);
        assert!(
            left_l > right_l + 0.05,
            "left turn must steer inner left wheel sharper: left={left_l}, right={right_l}"
        );

        let (left_r, right_r) = compute_ackermann_steer_angles(-0.40, 2.8, 1.7);
        assert!(right_r < -0.40 && left_r > -0.40 && left_r < 0.0);
        assert!((left_l + right_r).abs() < 1e-6 && (right_l + left_r).abs() < 1e-6);

        assert_eq!(compute_ackermann_steer_angles(0.0, 2.8, 1.7), (0.0, 0.0));
    }

    #[test]
    fn vehicle_body_3d_suspension_drive_steer_brake_handbrake_and_spherecast() {
        let dt = 1.0 / 60.0;

        for probe_kind in [
            WheelProbeKind::Raycast,
            WheelProbeKind::SphereCast { cast_radius: 0.25 },
        ] {
            let mut space = make_flat_floor_space(nid(7001));
            let mut car = VehicleBody3D::new_four_wheel_sedan(
                nid(7002),
                Vec3::new(0.0, 0.90, 0.0),
                probe_kind,
            );
            car.spawn_in_space(&mut space);

            // 1. Settle on flat ground with zero input.
            for _ in 0..90 {
                car.step(dt, VehicleInput3D::default(), &mut space);
            }
            assert_eq!(
                car.grounded_wheel_count(),
                4,
                "all 4 wheels should be grounded for probe {probe_kind:?}"
            );
            assert!(
                car.position.y > 0.65 && car.position.y < 0.90,
                "ride height should settle cleanly around ~0.76m, got y={} ({probe_kind:?})",
                car.position.y
            );
            let total_susp: f32 = car.wheels.iter().map(|w| w.state.suspension_force).sum();
            let expected_weight = car.chassis_mass * 9.81;
            assert!(
                (total_susp - expected_weight).abs() < 1_500.0,
                "total suspension force {total_susp} should support vehicle weight ~{expected_weight}"
            );

            // 2. Accelerate straight forward (-Z).
            for _ in 0..90 {
                car.step(
                    dt,
                    VehicleInput3D {
                        throttle: 1.0,
                        ..Default::default()
                    },
                    &mut space,
                );
            }
            let cruise_speed = car.forward_speed();
            assert!(
                cruise_speed > 7.0,
                "vehicle should accelerate forward > 7 m/s, got {cruise_speed} ({probe_kind:?})"
            );
            assert!(
                car.position.z < -4.0,
                "vehicle should advance along -Z, got z={}",
                car.position.z
            );

            // 3. Steer left (+1.0) while cruising -> Ackermann angles + leftward curve (-X, +Y yaw).
            let yaw_start = car.rotation.to_euler(bevy_math::EulerRot::YXZ).0;
            let x_start = car.position.x;
            for _ in 0..45 {
                car.step(
                    dt,
                    VehicleInput3D {
                        throttle: 0.4,
                        steer: 0.7,
                        ..Default::default()
                    },
                    &mut space,
                );
            }
            assert!(
                car.wheels[0].state.steer_angle_rad > car.wheels[1].state.steer_angle_rad,
                "front-left inner wheel must have larger steer angle than front-right outer wheel"
            );
            let yaw_after_turn = car.rotation.to_euler(bevy_math::EulerRot::YXZ).0;
            assert!(
                yaw_after_turn > yaw_start + 0.15,
                "left steer should produce positive yaw rotation: start={yaw_start}, after={yaw_after_turn}"
            );
            assert!(
                car.position.x < x_start - 0.5,
                "left turn should curve toward -X: start={x_start}, after={}",
                car.position.x
            );

            // 4. Service brake brings vehicle smoothly down toward rest without flipping backward.
            let pre_brake_speed = car.forward_speed();
            for _ in 0..120 {
                car.step(
                    dt,
                    VehicleInput3D {
                        brake: 1.0,
                        ..Default::default()
                    },
                    &mut space,
                );
            }
            let post_brake_speed = car.forward_speed();
            assert!(
                post_brake_speed.abs() < 0.35 && post_brake_speed < pre_brake_speed * 0.15,
                "service brake should stop vehicle smoothly: pre={pre_brake_speed}, post={post_brake_speed}"
            );

            // 5. Handbrake locks rear wheels and reduces rear lateral grip during cornering.
            for _ in 0..60 {
                car.step(
                    dt,
                    VehicleInput3D {
                        throttle: 1.0,
                        ..Default::default()
                    },
                    &mut space,
                );
            }
            car.step(
                dt,
                VehicleInput3D {
                    handbrake: 1.0,
                    steer: 0.8,
                    ..Default::default()
                },
                &mut space,
            );
            assert_eq!(
                car.wheels[2].state.spin_rad_s, 0.0,
                "rear-left wheel should lock under full handbrake"
            );
            assert_eq!(
                car.wheels[3].state.spin_rad_s, 0.0,
                "rear-right wheel should lock under full handbrake"
            );
        }
    }

    #[test]
    fn vehicle_anti_roll_bars_measurably_reduce_cornering_body_roll() {
        let dt = 1.0 / 60.0;

        let run_corner = |arb_stiffness: f32| -> f32 {
            let mut space = make_flat_floor_space(nid(7101));
            let mut car = VehicleBody3D::new_four_wheel_sedan(
                nid(7102),
                Vec3::new(0.0, 0.82, 0.0),
                WheelProbeKind::Raycast,
            );
            for w in &mut car.wheels {
                w.config.roll_influence = 1.0;
            }
            for bar in &mut car.anti_roll_bars {
                bar.stiffness = arb_stiffness;
            }
            car.spawn_in_space(&mut space);

            // Settle and build speed straight ahead.
            for _ in 0..60 {
                car.step(dt, VehicleInput3D::default(), &mut space);
            }
            for _ in 0..90 {
                car.step(
                    dt,
                    VehicleInput3D {
                        throttle: 1.0,
                        ..Default::default()
                    },
                    &mut space,
                );
            }

            // Hard left turn: measure peak chassis roll magnitude.
            let mut peak_roll = 0.0_f32;
            for _ in 0..45 {
                car.step(
                    dt,
                    VehicleInput3D {
                        throttle: 0.3,
                        steer: 0.9,
                        ..Default::default()
                    },
                    &mut space,
                );
                peak_roll = peak_roll.max(car.roll_angle_rad().abs());
            }
            peak_roll
        };

        let roll_no_arb = run_corner(0.0);
        let roll_with_arb = run_corner(18_000.0);

        assert!(
            roll_no_arb > 0.015,
            "cornering without anti-roll bar should induce measurable roll, got {roll_no_arb}"
        );
        assert!(
            roll_with_arb < roll_no_arb * 0.80,
            "anti-roll bar must reduce peak roll by >= 20%: without={roll_no_arb}, with={roll_with_arb}"
        );
    }

    #[test]
    fn vehicle_body_3d_bit_exact_determinism_over_rapier_space() {
        let dt = 1.0 / 60.0;
        let run_sim = || -> (Vec3, Quat, Vec3, Vec3, [f32; 4]) {
            let mut space = make_flat_floor_space(nid(7201));
            let mut car = VehicleBody3D::new_four_wheel_sedan(
                nid(7202),
                Vec3::new(0.0, 0.92, 0.0),
                WheelProbeKind::SphereCast { cast_radius: 0.22 },
            );
            car.spawn_in_space(&mut space);

            for tick in 0..120 {
                let input = if tick < 30 {
                    VehicleInput3D::default()
                } else if tick < 80 {
                    VehicleInput3D {
                        throttle: 0.85,
                        steer: 0.35,
                        ..Default::default()
                    }
                } else {
                    VehicleInput3D {
                        brake: 0.6,
                        steer: -0.25,
                        ..Default::default()
                    }
                };
                car.step(dt, input, &mut space);
            }
            let comps = [
                car.wheels[0].state.compression,
                car.wheels[1].state.compression,
                car.wheels[2].state.compression,
                car.wheels[3].state.compression,
            ];
            (
                car.position,
                car.rotation,
                car.linear_velocity,
                car.angular_velocity,
                comps,
            )
        };

        let a = run_sim();
        let b = run_sim();
        assert_eq!(
            a.0.to_array().map(f32::to_bits),
            b.0.to_array().map(f32::to_bits)
        );
        assert_eq!(
            a.1.to_array().map(f32::to_bits),
            b.1.to_array().map(f32::to_bits)
        );
        assert_eq!(
            a.2.to_array().map(f32::to_bits),
            b.2.to_array().map(f32::to_bits)
        );
        assert_eq!(
            a.3.to_array().map(f32::to_bits),
            b.3.to_array().map(f32::to_bits)
        );
        assert_eq!(a.4.map(f32::to_bits), b.4.map(f32::to_bits));
    }

    #[test]
    fn tilemap_2d_and_gridmap_3d_greedy_meshing_reduction_and_live_physics() {
        // 1. 2D TileMapLayer: 24x16 solid floor + walls + inner platform (hundreds of tiles -> ~5 boxes).
        let mut cells_2d = BTreeSet::new();
        for x in 0..24 {
            for y in 0..3 {
                cells_2d.insert([x, y]); // Thick 24x3 ground slab (72 tiles)
            }
            cells_2d.insert([x, 15]); // Ceiling (24 tiles)
        }
        for y in 3..15 {
            cells_2d.insert([0, y]); // Left wall (12 tiles)
            cells_2d.insert([23, y]); // Right wall (12 tiles)
        }
        for x in 6..18 {
            cells_2d.insert([x, 7]); // Mid platform (12 tiles)
        }

        let tilemap =
            TileMapLayerCollider2D::from_cells([1.0, 1.0], [0.0, 0.0], cells_2d.iter().copied());
        assert!(
            tilemap.verify_exact_equivalence(&cells_2d),
            "2D greedy mesh must match input occupancy with zero gaps or overlaps"
        );
        assert!(
            tilemap.stats.reduction_ratio >= 20.0,
            "expected >= 20x 2D tile reduction, got {}x ({} cells -> {} boxes)",
            tilemap.stats.reduction_ratio,
            tilemap.stats.input_cells,
            tilemap.stats.merged_boxes
        );

        // Install into live RapierSpace2D and drop a dynamic ball onto the mid platform at y=8.
        let mut space_2d = RapierSpace2D::new();
        let tm_handle =
            tilemap.install_in_space_2d(nid(7301), &mut space_2d, 0.0, 0.5, 1, u32::MAX);
        assert!(tm_handle.is_some());

        let ball_2d = nid(7302);
        space_2d.add_rigid_body(
            ball_2d,
            &RigidBodyConfig2D {
                body_type: BodyType::Dynamic,
                position: [12.0, 10.0],
                ..Default::default()
            },
        );
        space_2d.add_collider(
            ball_2d,
            ShapeConfig2D::Ball { radius: 0.4 },
            0.0,
            0.5,
            1,
            u32::MAX,
        );

        for _ in 0..90 {
            space_2d.step(1.0 / 60.0);
        }
        let pos_2d = space_2d.get_body_position(ball_2d).unwrap();
        // Mid platform occupies y in [7, 8], so top surface is y = 8.0, ball center ~ 8.4.
        assert!(
            (pos_2d[1] - 8.4).abs() < 0.08,
            "2D ball should land on greedy-meshed mid platform top (y~8.4), got {:?}",
            pos_2d
        );

        // 2. 3D GridMap: 16x4x16 voxel room (floor slab + 4 walls = 436 voxels -> 5 boxes => 87x reduction!).
        let mut voxels_3d = BTreeSet::new();
        for x in 0..16 {
            for z in 0..16 {
                voxels_3d.insert([x, 0, z]); // Floor: 256 voxels -> 1 slab
            }
        }
        for y in 1..4 {
            for x in 0..16 {
                voxels_3d.insert([x, y, 0]);
                voxels_3d.insert([x, y, 15]);
            }
            for z in 1..15 {
                voxels_3d.insert([0, y, z]);
                voxels_3d.insert([15, y, z]);
            }
        }

        let gridmap =
            GridMapCollider3D::from_cells(Vec3::ONE, Vec3::ZERO, voxels_3d.iter().copied());
        assert!(
            gridmap.verify_exact_equivalence(&voxels_3d),
            "3D greedy mesh must match voxel occupancy with zero gaps or overlaps"
        );
        assert_eq!(gridmap.stats.input_cells, 436);
        assert_eq!(gridmap.stats.merged_boxes, 5);
        assert!(
            gridmap.stats.reduction_ratio > 80.0,
            "expected > 80x reduction on 16x4x16 voxel room, got {}x",
            gridmap.stats.reduction_ratio
        );

        // Install into live RapierSpace3D and verify raycast + dynamic sphere landing.
        let mut space_3d = RapierSpace3D::new();
        let gm_handle =
            gridmap.install_in_space_3d(nid(7303), &mut space_3d, 0.0, 0.6, 1, u32::MAX);
        assert!(gm_handle.is_some());

        let ray_hit = space_3d
            .direct_state()
            .intersect_ray(
                Vec3::new(8.0, 5.0, 8.0),
                Vec3::new(8.0, -2.0, 8.0),
                u32::MAX,
                &[],
            )
            .expect("raycast should hit merged 3D floor slab at y=1.0");
        assert!(
            (ray_hit.point.y - 1.0).abs() < 1e-3 && ray_hit.normal.y > 0.99,
            "unexpected floor hit: {ray_hit:?}"
        );

        let sphere_id = nid(7304);
        space_3d.add_rigid_body(
            sphere_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Dynamic,
                position: Vec3::new(8.0, 3.5, 8.0),
                ..Default::default()
            },
        );
        space_3d.add_collider(
            sphere_id,
            ShapeConfig3D::Ball { radius: 0.5 },
            0.0,
            0.5,
            1,
            u32::MAX,
        );
        for _ in 0..90 {
            space_3d.step(1.0 / 60.0);
        }
        let sphere_pos = space_3d.get_body_position(sphere_id).unwrap();
        assert!(
            (sphere_pos.y - 1.5).abs() < 0.06,
            "dynamic ball should rest on 3D GridMap floor at y~1.5, got {sphere_pos:?}"
        );
    }

    #[test]
    fn streaming_heightmap_terrain_seam_normals_rapier_alignment_and_nav_triangles() {
        let terrain_fn = |x: f32, z: f32| -> f32 {
            (x * 0.14).sin() * 1.4 + (z * 0.11).cos() * 1.1 + 0.03 * x - 0.02 * z
        };

        let mut space = RapierSpace3D::new();
        let mut terrain = StreamingHeightMapTerrain3D::new(17, 16.0, 80_000);

        // 1. Stream 3x3 chunk grid around origin: coords [-1..=1] x [-1..=1].
        let report1 = terrain.stream_around(Vec3::new(1.0, 0.0, 1.0), 1, &mut space, terrain_fn);
        assert_eq!(report1.loaded.len(), 9);
        assert_eq!(report1.unloaded.len(), 0);
        assert_eq!(report1.active_chunks, 9);

        // 2. Verify bit-exact shared seam heights & continuous normals across East-West and North-South borders.
        let c00 = terrain.get_chunk(HeightMapChunkCoord::new(0, 0)).unwrap();
        let c10 = terrain.get_chunk(HeightMapChunkCoord::new(1, 0)).unwrap();
        let c01 = terrain.get_chunk(HeightMapChunkCoord::new(0, 1)).unwrap();
        let n = terrain.samples_per_side;

        for iz in 0..n {
            assert_eq!(
                c00.height_at(n - 1, iz).to_bits(),
                c10.height_at(0, iz).to_bits(),
                "shared E-W seam height must be bit-identical at iz={iz}"
            );
            let na = c00.normal_at(n - 1, iz);
            let nb = c10.normal_at(0, iz);
            assert!(
                na.distance(nb) < 1e-5,
                "shared E-W seam normal must match seamlessly: {na:?} vs {nb:?}"
            );
        }
        for ix in 0..n {
            assert_eq!(
                c00.height_at(ix, n - 1).to_bits(),
                c01.height_at(ix, 0).to_bits(),
                "shared N-S seam height must be bit-identical at ix={ix}"
            );
            let na = c00.normal_at(ix, n - 1);
            let nb = c01.normal_at(ix, 0);
            assert!(
                na.distance(nb) < 1e-5,
                "shared N-S seam normal must match seamlessly: {na:?} vs {nb:?}"
            );
        }

        // 3. Verify RapierSpace3D HeightField raycasts match sampled terrain elevations everywhere
        //    (explicitly testing asymmetric (x != z) points to prove zero row/col transpose!).
        let direct = space.direct_state();
        for (wx, wz) in [
            (3.7, 11.3),
            (16.0, 7.2), // Exact E-W seam x = 16.0!
            (9.4, 16.0), // Exact N-S seam z = 16.0!
            (-11.2, 5.8),
            (19.3, -6.4),
        ] {
            let (expected_h, expected_n) = terrain
                .sample_height_and_normal(wx, wz)
                .expect("point inside loaded 3x3 chunks");
            let hit = direct
                .intersect_ray(
                    Vec3::new(wx, 50.0, wz),
                    Vec3::new(wx, -50.0, wz),
                    u32::MAX,
                    &[],
                )
                .expect("Rapier HeightField raycast must hit streamed terrain");
            assert!(
                (hit.point.y - expected_h).abs() < 0.015,
                "Rapier HeightField mismatch at ({wx}, {wz}): ray_y={}, expected_h={expected_h}",
                hit.point.y
            );
            assert!(
                hit.normal.dot(expected_n) > 0.95,
                "Rapier normal {:?} should align with smooth normal {expected_n:?}",
                hit.normal
            );
        }

        // 4. Verify welded NavGeometryInput triangle extraction across all 9 chunks.
        let nav = terrain.extract_active_nav_triangles();
        // 3x3 chunks of 16x16 quads each = 48x48 quads -> 49x49 = 2401 welded vertices, 48*48*2 = 4608 tris!
        assert_eq!(nav.vertices.len(), 49 * 49);
        assert_eq!(nav.indices.len(), 48 * 48 * 2);
        assert_eq!(nav.vertex_normals.len(), nav.vertices.len());
        assert_eq!(nav.face_normals.len(), nav.indices.len());
        for (i, fnrm) in nav.face_normals.iter().enumerate() {
            assert!(
                fnrm.is_finite() && fnrm.y > 0.5,
                "nav triangle {i} must be CCW upward-facing, got normal {fnrm:?}"
            );
        }

        // 5. Verify raw-height chunk stitching (`insert_chunk_from_heights` + `stitch_seam_normals`).
        let mut raw_space = RapierSpace3D::new();
        let mut raw_terrain = StreamingHeightMapTerrain3D::new(9, 8.0, 90_000);
        for cx in 0..=1 {
            let mut h_row = vec![0.0_f32; 9 * 9];
            for iz in 0..9 {
                for ix in 0..9 {
                    let wx = (cx * 8 + ix as i32) as f32;
                    let wz = iz as f32;
                    h_row[iz * 9 + ix] = terrain_fn(wx, wz);
                }
            }
            raw_terrain.insert_chunk_from_heights(
                HeightMapChunkCoord::new(cx, 0),
                &h_row,
                &mut raw_space,
            );
        }
        raw_terrain.stitch_seam_normals();
        let r0 = raw_terrain
            .get_chunk(HeightMapChunkCoord::new(0, 0))
            .unwrap();
        let r1 = raw_terrain
            .get_chunk(HeightMapChunkCoord::new(1, 0))
            .unwrap();
        for iz in 0..9 {
            assert!(
                r0.normal_at(8, iz).distance(r1.normal_at(0, iz)) < 1e-5,
                "stitched raw chunk seam normals must match identically at iz={iz}"
            );
        }

        // 6. Stream far away -> old chunks unload cleanly from RapierSpace3D!
        let report2 =
            terrain.stream_around(Vec3::new(200.0, 0.0, 200.0), 1, &mut space, terrain_fn);
        assert_eq!(report2.unloaded.len(), 9);
        assert_eq!(report2.loaded.len(), 9);
        assert_eq!(report2.active_chunks, 9);
        assert!(
            space
                .direct_state()
                .intersect_ray(
                    Vec3::new(4.0, 50.0, 4.0),
                    Vec3::new(4.0, -50.0, 4.0),
                    u32::MAX,
                    &[]
                )
                .is_none(),
            "unloaded terrain chunk collider must be removed from RapierSpace3D"
        );
    }

    #[test]
    fn vehicle_drives_smoothly_across_streamed_heightmap_chunk_seam() {
        let dt = 1.0 / 60.0;
        let gentle_hills =
            |x: f32, z: f32| -> f32 { (x * 0.06).sin() * 0.45 + (z * 0.07).cos() * 0.45 };

        let mut space = RapierSpace3D::new();
        let mut terrain = StreamingHeightMapTerrain3D::new(17, 16.0, 95_000);
        terrain.stream_around(Vec3::new(8.0, 0.0, 2.0), 1, &mut space, gentle_hills);

        let start_y = gentle_hills(8.0, 4.0) + 0.90;
        let mut car = VehicleBody3D::new_four_wheel_sedan(
            nid(7401),
            Vec3::new(8.0, start_y, 4.0),
            WheelProbeKind::SphereCast { cast_radius: 0.22 },
        );
        car.spawn_in_space(&mut space);

        for _ in 0..45 {
            car.step(dt, VehicleInput3D::default(), &mut space);
        }
        assert_eq!(car.grounded_wheel_count(), 4);

        // Drive north (-Z) across the z = 0.0 chunk boundary from chunk (0, 0) into chunk (0, -1).
        for _ in 0..120 {
            car.step(
                dt,
                VehicleInput3D {
                    throttle: 0.75,
                    ..Default::default()
                },
                &mut space,
            );
        }

        assert!(
            car.position.z < -2.0,
            "vehicle should have driven smoothly across z=0 chunk seam into chunk (0,-1), got z={}",
            car.position.z
        );
        assert!(
            car.grounded_wheel_count() >= 3,
            "vehicle should stay planted across chunk seam, grounded={}",
            car.grounded_wheel_count()
        );
        assert!(
            car.roll_angle_rad().abs() < 0.35,
            "vehicle must remain upright crossing terrain seam, roll={}",
            car.roll_angle_rad()
        );
    }

    #[test]
    fn throughput_10k_ticks_per_sec_vehicle_raycast_and_spherecast() {
        use std::hint::black_box;
        use std::time::Instant;

        let dt = 1.0 / 60.0;
        let ticks: u32 = if cfg!(debug_assertions) { 500 } else { 10_000 };

        for (label, probe_kind) in [
            ("Raycast", WheelProbeKind::Raycast),
            (
                "SphereCast",
                WheelProbeKind::SphereCast { cast_radius: 0.25 },
            ),
        ] {
            let mut space = make_flat_floor_space(nid(7501));
            let mut car = VehicleBody3D::new_four_wheel_sedan(
                nid(7502),
                Vec3::new(0.0, 0.85, 0.0),
                probe_kind,
            );
            car.spawn_in_space(&mut space);

            // Warmup & settle suspension.
            for _ in 0..40 {
                car.step(dt, VehicleInput3D::default(), &mut space);
            }
            let step_caps = space.step_scratch_capacities();

            let start = Instant::now();
            for tick in 0..ticks {
                // Alternate throttle/steer and braking every 90 ticks so the sedan exercises
                // full Pacejka drive/corner/brake curves while staying inside the 500m test pad.
                let input = if (tick / 90) % 2 == 0 {
                    VehicleInput3D {
                        throttle: 0.45,
                        steer: 0.35,
                        ..Default::default()
                    }
                } else {
                    VehicleInput3D {
                        brake: 0.75,
                        steer: -0.25,
                        ..Default::default()
                    }
                };
                car.step(dt, input, &mut space);
                black_box(car.position);
            }
            let tps = ticks as f64 / start.elapsed().as_secs_f64();
            eprintln!(
                "[physics-bench] Vehicle3D({label}): {tps:.0} ticks/s ({:.2} us/tick)",
                1e6 / tps
            );
            assert_eq!(
                space.step_scratch_capacities(),
                step_caps,
                "RapierSpace3D step scratch must stay invariant"
            );
            assert!(car.position.is_finite() && car.grounded_wheel_count() >= 3);

            #[cfg(not(debug_assertions))]
            assert!(
                tps >= 10_000.0,
                "Vehicle3D({label}) throughput must exceed 10,000 ticks/s in release, got {tps:.0}"
            );
        }
    }

    fn ref_greedy_2d(
        cell_size: [f32; 2],
        origin: [f32; 2],
        cells: impl IntoIterator<Item = [i32; 2]>,
    ) -> TileMapLayerCollider2D {
        let cw = cell_size[0].abs().max(1e-4);
        let ch = cell_size[1].abs().max(1e-4);
        let mut remaining: BTreeSet<(i32, i32)> = cells.into_iter().map(|[x, y]| (y, x)).collect();
        let input_cells = remaining.len();
        let mut boxes = Vec::new();
        while let Some(&(y, x)) = remaining.first() {
            let mut w = 1_i32;
            while remaining.contains(&(y, x + w)) {
                w += 1;
            }
            let mut h = 1_i32;
            while (0..w).all(|dx| remaining.contains(&(y + h, x + dx))) {
                h += 1;
            }
            for dy in 0..h {
                for dx in 0..w {
                    remaining.remove(&(y + dy, x + dx));
                }
            }
            let half_extents = [(w as f32 * cw) * 0.5, (h as f32 * ch) * 0.5];
            let center = [
                origin[0] + x as f32 * cw + half_extents[0],
                origin[1] + y as f32 * ch + half_extents[1],
            ];
            boxes.push(MergedAabb2D {
                min_cell: [x, y],
                size_cells: [w, h],
                center,
                half_extents,
            });
        }
        TileMapLayerCollider2D {
            cell_size: [cw, ch],
            origin,
            stats: GreedyMeshStats::from_counts(input_cells, boxes.len()),
            boxes,
        }
    }

    fn ref_greedy_3d(
        cell_size: Vec3,
        origin: Vec3,
        cells: impl IntoIterator<Item = [i32; 3]>,
    ) -> GridMapCollider3D {
        let cs = cell_size.abs().max(Vec3::splat(1e-4));
        let mut remaining: BTreeSet<(i32, i32, i32)> =
            cells.into_iter().map(|[x, y, z]| (y, z, x)).collect();
        let input_cells = remaining.len();
        let mut boxes = Vec::new();
        while let Some(&(y, z, x)) = remaining.first() {
            let mut wx = 1_i32;
            while remaining.contains(&(y, z, x + wx)) {
                wx += 1;
            }
            let mut wz = 1_i32;
            while (0..wx).all(|dx| remaining.contains(&(y, z + wz, x + dx))) {
                wz += 1;
            }
            let mut wy = 1_i32;
            while (0..wz).all(|dz| (0..wx).all(|dx| remaining.contains(&(y + wy, z + dz, x + dx))))
            {
                wy += 1;
            }
            for dy in 0..wy {
                for dz in 0..wz {
                    for dx in 0..wx {
                        remaining.remove(&(y + dy, z + dz, x + dx));
                    }
                }
            }
            let half_extents = Vec3::new(wx as f32, wy as f32, wz as f32) * cs * 0.5;
            let center = origin + Vec3::new(x as f32, y as f32, z as f32) * cs + half_extents;
            boxes.push(MergedAabb3D {
                min_cell: [x, y, z],
                size_cells: [wx, wy, wz],
                center,
                half_extents,
            });
        }
        GridMapCollider3D {
            cell_size: cs,
            origin,
            stats: GreedyMeshStats::from_counts(input_cells, boxes.len()),
            boxes,
        }
    }

    #[test]
    fn bitset_greedy_mesh_matches_reference_btreeset_across_word_boundaries_and_sparse_fallback() {
        // 2D across multiple 64-bit words, negative coordinates, and duplicates.
        let mut cells_2d = Vec::new();
        for y in -3..12_i32 {
            for x in -5..135_i32 {
                let full_bar = (y == -3 || y == 0 || y == 1) && (0..128).contains(&x);
                let cross_word = (58..70).contains(&x) && (2..8).contains(&y);
                let hole = (x == 63 || x == 64) && y == 5;
                let scattered = ((x * 31 + y * 17) & 7) == 0;
                if (full_bar || cross_word || scattered) && !hole {
                    cells_2d.push([x, y]);
                    if (x + y) % 5 == 0 {
                        cells_2d.push([x, y]); // duplicate
                    }
                }
            }
        }
        let got_2d = TileMapLayerCollider2D::from_cells([0.5, 1.25], [-2.0, 3.0], cells_2d.clone());
        let exp_2d = ref_greedy_2d([0.5, 1.25], [-2.0, 3.0], cells_2d);
        assert_eq!(got_2d, exp_2d);

        // 2D empty + sparse fallback + truncated dense slice.
        assert_eq!(
            TileMapLayerCollider2D::from_cells([1.0, 1.0], [0.0, 0.0], std::iter::empty()),
            ref_greedy_2d([1.0, 1.0], [0.0, 0.0], std::iter::empty())
        );
        let sparse_2d = vec![[-100_000, 0], [-99_999, 0], [100_000, 50_000]];
        assert_eq!(
            TileMapLayerCollider2D::from_cells([1.0, 1.0], [0.0, 0.0], sparse_2d.clone()),
            ref_greedy_2d([1.0, 1.0], [0.0, 0.0], sparse_2d)
        );
        let short_solid_2d: Vec<bool> = (0..200).map(|i| i % 3 != 1).collect();
        let dense_2d =
            TileMapLayerCollider2D::from_dense_grid(130, 3, [1.0, 1.0], [0.0, 0.0], &short_solid_2d);
        let expected_dense_2d = ref_greedy_2d(
            [1.0, 1.0],
            [0.0, 0.0],
            (0..3_usize).flat_map(|y| {
                let s = short_solid_2d.clone();
                (0..130_usize).filter_map(move |x| s.get(y * 130 + x).copied().unwrap_or(false).then_some([x as i32, y as i32]))
            }),
        );
        assert_eq!(dense_2d, expected_dense_2d);

        // 3D across multiple 64-bit words, negative coordinates, and duplicates.
        let mut cells_3d = Vec::new();
        for y in -1..5_i32 {
            for z in -2..7_i32 {
                for x in -4..133_i32 {
                    let slab = y == -1 && (0..128).contains(&x) && (0..5).contains(&z);
                    let pillar = (61..68).contains(&x) && (1..4).contains(&z) && y < 4;
                    let speckle = ((x * 13 + y * 29 + z * 7) & 15) == 0;
                    if slab || pillar || speckle {
                        cells_3d.push([x, y, z]);
                        if (x + z) % 7 == 0 {
                            cells_3d.push([x, y, z]); // duplicate
                        }
                    }
                }
            }
        }
        let cs = Vec3::new(1.0, 0.5, 2.0);
        let org = Vec3::new(-1.0, 2.0, -3.0);
        let got_3d = GridMapCollider3D::from_cells(cs, org, cells_3d.clone());
        let exp_3d = ref_greedy_3d(cs, org, cells_3d);
        assert_eq!(got_3d, exp_3d);

        // 3D empty + sparse fallback + truncated dense slice.
        assert_eq!(
            GridMapCollider3D::from_cells(cs, org, std::iter::empty()),
            ref_greedy_3d(cs, org, std::iter::empty())
        );
        let sparse_3d = vec![[-100_000, 0, 0], [-99_999, 0, 0], [100_000, 10_000, -50_000]];
        assert_eq!(
            GridMapCollider3D::from_cells(cs, org, sparse_3d.clone()),
            ref_greedy_3d(cs, org, sparse_3d)
        );
        let short_solid_3d: Vec<bool> = (0..500).map(|i| i % 5 != 0).collect();
        let dense_3d = GridMapCollider3D::from_dense_grid(131, 3, 4, cs, org, &short_solid_3d);
        let expected_dense_3d = ref_greedy_3d(
            cs,
            org,
            (0..3_usize).flat_map(|y| {
                let s = short_solid_3d.clone();
                (0..4_usize).flat_map(move |z| {
                    let s2 = s.clone();
                    (0..131_usize).filter_map(move |x| {
                        s2.get(x + z * 131 + y * 131 * 4)
                            .copied()
                            .unwrap_or(false)
                            .then_some([x as i32, y as i32, z as i32])
                    })
                })
            }),
        );
        assert_eq!(dense_3d, expected_dense_3d);
    }
}
