//! Parkour, Free-Climbing, Rope Grapple Pendulum & Swimming Physics (`foreplay-physics::parkour_climb`).
//!
//! Clean-room `MPL-2.0` character traversal solvers inspired by UE4 `UltimateCharacter`'s
//! 12-state climbing component (`UMC`), ladder/ledge traces, and rope swing metadata—upgraded
//! with analytic curved-wall tangent projection, inner/outer 90-degree corner wrap transitions,
//! stamina-gated climb leaps, clearance-checked ledge top-out mantles, constraint-enforced
//! grapple pendulum/winch dynamics, and 3D underwater dive + buoyancy + oxygen simulation.
//!
//! Coordinate convention (matching `foreplay-physics::vehicle` & Godot 4 / Bevy):
//! `-Z` forward, `+X` right, `+Y` up.

use crate::PhysicsWorldState;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

// ============================================================================
// 1. FreeClimbController
// ============================================================================

/// High-level climbing/parkour locomotion state.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum ClimbState {
    /// Normal ground or airborne non-climbing movement.
    #[default]
    Grounded,
    /// Climbing with foot bracing support (vertical or sloped wall).
    BracedClimbing,
    /// Hanging or traversing on an overhang with no lower foot support.
    FreeHanging,
    /// Hanging at a detected top ledge lip ready to shimmy or top-out mantle.
    LedgeGrabbed,
    /// Smoothly wrapping around an inner or outer 90-degree corner.
    CornerWrapping,
    /// Airborne stamina-gated directional leap from a wall/ledge.
    Leaping,
    /// Topping out over a ledge onto the walkable upper surface.
    Mantling,
}

/// Kind of corner transition detected by lateral feeler probes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum CornerTransitionKind {
    /// Concave intersection where a perpendicular wall blocks lateral shimmy.
    Inner90,
    /// Convex wall edge wrapping around onto an adjacent perpendicular face.
    Outer90,
}

/// Telemetry from the multi-ray wall & ledge-lip probe array.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WallProbeResult {
    /// Whether the chest/torso forward probe contacted a climbable wall.
    pub chest_hit: bool,
    /// Whether the upper head forward probe contacted a wall above the torso.
    pub head_hit: bool,
    /// Whether the lower foot probe found bracing support.
    pub foot_hit: bool,
    /// Blended outward wall normal at the probed region.
    pub surface_normal: Vec3,
    /// Surface contact point corresponding to the center/primary probe.
    pub surface_point: Vec3,
    /// Walkable top ledge lip point when detected ahead and above the chest.
    pub ledge_lip_point: Option<Vec3>,
    /// Outward floor normal of the detected top ledge lip.
    pub ledge_lip_normal: Option<Vec3>,
}

/// Per-frame climbing control inputs.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ClimbInput {
    /// Lateral wall shimmy input in `-1.0..=1.0` (`+1.0` climber right, `-1.0` climber left).
    pub move_right: f32,
    /// Vertical climb input in `-1.0..=1.0` (`+1.0` up, `-1.0` down).
    pub move_up: f32,
    /// Request a stamina-gated climb leap along `(move_right, move_up)`.
    pub leap_requested: bool,
    /// Explicit request to mantle onto a detected top ledge.
    pub mantle_requested: bool,
    /// Explicit request to let go of the wall/ledge.
    pub release_requested: bool,
}

/// Outcome of a climb step or explicit action request.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum ClimbActionResult {
    /// Normal simulation step completed.
    Stepped,
    /// Attached to a wall or ledge.
    GrabbedWall,
    /// Executed an inner or outer 90-degree corner wrap transition.
    WrappedCorner(CornerTransitionKind),
    /// Executed a stamina-gated directional leap.
    Leaped,
    /// Leap rejected because remaining stamina is below `leap_stamina_cost`.
    InsufficientStamina,
    /// Started or completed a ledge top-out mantle.
    Mantling,
    /// Released wall back into free movement.
    Released,
}

/// Data-driven `FeelSpec` tuning parameters for [`FreeClimbController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ClimbFeelSpec {
    /// Vertical climb speed (`m/s`).
    pub climb_speed: f32,
    /// Horizontal shimmy speed (`m/s`).
    pub shimmy_speed: f32,
    /// Launch speed of stamina-gated directional climb leaps (`m/s`).
    pub leap_speed: f32,
    /// Stamina consumed by a single climb leap.
    pub leap_stamina_cost: f32,
    /// Maximum climber stamina pool.
    pub max_stamina: f32,
    /// Passive stamina drain per second while actively moving on a wall.
    pub active_drain_per_s: f32,
    /// Passive stamina drain per second while hanging stationary.
    pub idle_hang_drain_per_s: f32,
    /// Stamina recovery rate per second when grounded/released.
    pub stamina_regen_per_s: f32,
    /// Desired standoff distance between climber torso center and wall surface (`m`).
    pub standoff_distance: f32,
    /// Duration of a 90-degree corner wrap transition (`s`).
    pub corner_wrap_duration_s: f32,
    /// Duration of a ledge top-out mantle animation/interpolation (`s`).
    pub mantle_duration_s: f32,
    /// Minimum grace time after a leap before re-grabbing a wall (`s`).
    pub leap_regrab_cooldown_s: f32,
    /// Forward raycast probe length (`m`).
    pub wall_probe_distance: f32,
    /// Height above chest at which the ledge-lip downward probe originates (`m`).
    pub ledge_probe_height: f32,
    /// Horizontal reach into the ledge top for downward lip detection (`m`).
    pub ledge_probe_depth: f32,
    /// Minimum vertical clearance above a ledge lip required to mantle (`m`).
    pub mantle_clearance_height: f32,
    /// Standing torso half-height placed above the ledge lip after mantling (`m`).
    pub stand_half_height: f32,
    /// Collision bitmask used for world ray/shape probes.
    pub collision_mask: u32,
}

impl Default for ClimbFeelSpec {
    fn default() -> Self {
        Self {
            climb_speed: 3.2,
            shimmy_speed: 2.6,
            leap_speed: 8.5,
            leap_stamina_cost: 25.0,
            max_stamina: 100.0,
            active_drain_per_s: 6.0,
            idle_hang_drain_per_s: 1.5,
            stamina_regen_per_s: 28.0,
            standoff_distance: 0.45,
            corner_wrap_duration_s: 0.16,
            mantle_duration_s: 0.35,
            leap_regrab_cooldown_s: 0.14,
            wall_probe_distance: 1.25,
            ledge_probe_height: 0.95,
            ledge_probe_depth: 0.55,
            mantle_clearance_height: 1.6,
            stand_half_height: 0.9,
            collision_mask: 1,
        }
    }
}

impl ClimbFeelSpec {
    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s for live editor & agent tuning.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "climb.climb_speed".into(),
                intent: "Vertical free-climbing speed along walls".into(),
                unit: "m/s".into(),
                min: 0.5,
                max: 10.0,
                default_value: f64::from(self.climb_speed),
            },
            FeelSpecKnob {
                key: "climb.shimmy_speed".into(),
                intent: "Lateral shimmy speed across curved walls and ledges".into(),
                unit: "m/s".into(),
                min: 0.5,
                max: 8.0,
                default_value: f64::from(self.shimmy_speed),
            },
            FeelSpecKnob {
                key: "climb.leap_speed".into(),
                intent: "Launch speed during stamina-gated directional climb leaps".into(),
                unit: "m/s".into(),
                min: 2.0,
                max: 20.0,
                default_value: f64::from(self.leap_speed),
            },
            FeelSpecKnob {
                key: "climb.leap_stamina_cost".into(),
                intent: "Stamina cost required to execute a directional climb leap".into(),
                unit: "stamina".into(),
                min: 5.0,
                max: 100.0,
                default_value: f64::from(self.leap_stamina_cost),
            },
            FeelSpecKnob {
                key: "climb.max_stamina".into(),
                intent: "Maximum climber stamina pool".into(),
                unit: "stamina".into(),
                min: 20.0,
                max: 300.0,
                default_value: f64::from(self.max_stamina),
            },
            FeelSpecKnob {
                key: "climb.standoff_distance".into(),
                intent: "Torso center clearance distance from wall surface".into(),
                unit: "m".into(),
                min: 0.2,
                max: 1.2,
                default_value: f64::from(self.standoff_distance),
            },
            FeelSpecKnob {
                key: "climb.corner_wrap_duration_s".into(),
                intent: "Duration of inner and outer 90-degree corner wraps".into(),
                unit: "s".into(),
                min: 0.04,
                max: 0.6,
                default_value: f64::from(self.corner_wrap_duration_s),
            },
            FeelSpecKnob {
                key: "climb.mantle_duration_s".into(),
                intent: "Duration of ledge top-out mantle interpolation".into(),
                unit: "s".into(),
                min: 0.1,
                max: 1.0,
                default_value: f64::from(self.mantle_duration_s),
            },
        ]
    }

    /// Apply a live [`FeelSpecKnob`] update by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "climb.climb_speed" => self.climb_speed = v.clamp(0.5, 10.0),
            "climb.shimmy_speed" => self.shimmy_speed = v.clamp(0.5, 8.0),
            "climb.leap_speed" => self.leap_speed = v.clamp(2.0, 20.0),
            "climb.leap_stamina_cost" => self.leap_stamina_cost = v.clamp(5.0, 100.0),
            "climb.max_stamina" => self.max_stamina = v.clamp(20.0, 300.0),
            "climb.standoff_distance" => self.standoff_distance = v.clamp(0.2, 1.2),
            "climb.corner_wrap_duration_s" => self.corner_wrap_duration_s = v.clamp(0.04, 0.6),
            "climb.mantle_duration_s" => self.mantle_duration_s = v.clamp(0.1, 1.0),
            _ => return false,
        }
        true
    }
}

/// Active corner wrap interpolation state.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
struct ActiveCornerWrap {
    kind: CornerTransitionKind,
    start_pos: Vec3,
    target_pos: Vec3,
    start_normal: Vec3,
    target_normal: Vec3,
    elapsed: f32,
    duration: f32,
}

/// Active ledge top-out mantle interpolation state.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
struct ActiveMantle {
    start_pos: Vec3,
    target_pos: Vec3,
    elapsed: f32,
    duration: f32,
}

/// Multi-ray surface normal & ledge-lip free-climbing controller.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FreeClimbController {
    /// Climber torso/center world position.
    pub position: Vec3,
    /// Current linear velocity (`m/s`, active while leaping or falling).
    pub velocity: Vec3,
    /// Unit outward surface normal of the wall currently climbed.
    pub wall_normal: Vec3,
    /// High-level climbing state.
    pub state: ClimbState,
    /// Remaining stamina (`0.0..=feel.max_stamina`).
    pub stamina: f32,
    /// Most recent wall/ledge probe telemetry.
    pub last_probe: WallProbeResult,
    /// Tuning parameters.
    pub feel: ClimbFeelSpec,
    regrab_cooldown: f32,
    active_corner: Option<ActiveCornerWrap>,
    active_mantle: Option<ActiveMantle>,
}

impl FreeClimbController {
    /// Construct a new free-climb controller at `position` with full stamina.
    #[must_use]
    pub fn new(position: Vec3, feel: ClimbFeelSpec) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            wall_normal: Vec3::Z,
            state: ClimbState::Grounded,
            stamina: feel.max_stamina,
            last_probe: WallProbeResult::default(),
            feel,
            regrab_cooldown: 0.0,
            active_corner: None,
            active_mantle: None,
        }
    }

    /// Compute the right-handed tangent basis `(tangent_right, tangent_up)` on the wall plane.
    ///
    /// When `wall_normal` points toward `+Z` (climber facing `-Z`), `tangent_right` is `+X`
    /// and `tangent_up` is `+Y`.
    #[must_use]
    pub fn wall_tangent_frame(wall_normal: Vec3) -> (Vec3, Vec3) {
        let n = wall_normal.normalize_or_zero();
        let n = if n.length_squared() < 1e-6 {
            Vec3::Z
        } else {
            n
        };
        let wall_forward = -n;
        let mut right = wall_forward.cross(Vec3::Y);
        if right.length_squared() < 1e-5 {
            right = wall_forward.cross(Vec3::Z);
        }
        right = right.normalize_or_zero();
        let up = n.cross(right).normalize_or_zero();
        (right, up)
    }

    /// Cast multi-ray chest, head, foot, lateral, and downward ledge-lip probes.
    #[must_use]
    pub fn probe_surface(
        &self,
        world: &PhysicsWorldState,
        origin: Vec3,
        hint_normal: Vec3,
    ) -> WallProbeResult {
        let hint_n = if hint_normal.length_squared() > 1e-6 {
            hint_normal.normalize()
        } else {
            Vec3::Z
        };
        let (right, up) = Self::wall_tangent_frame(hint_n);
        let forward = -hint_n;
        let back_offset = 0.25_f32;
        let max_dist = self.feel.wall_probe_distance + back_offset;
        let mask = self.feel.collision_mask;

        let cast_wall = |sample_origin: Vec3| {
            let from = sample_origin + hint_n * back_offset;
            let to = from + forward * max_dist;
            world
                .ray_cast_3d(from, to, mask)
                .filter(|hit| hit.normal.y.abs() < 0.72)
        };

        let chest = cast_wall(origin);
        let head = cast_wall(origin + up * 0.55);
        let foot = cast_wall(origin - up * 0.65);
        let left = cast_wall(origin - right * 0.28);
        let right_hit = cast_wall(origin + right * 0.28);

        let mut accum_normal = Vec3::ZERO;
        let mut weight_sum = 0.0_f32;
        for (hit_opt, w) in [
            (chest, 2.0_f32),
            (head, 1.0_f32),
            (foot, 1.0_f32),
            (left, 0.75_f32),
            (right_hit, 0.75_f32),
        ] {
            if let Some(hit) = hit_opt {
                accum_normal += hit.normal * w;
                weight_sum += w;
            }
        }

        let primary = chest.or(head).or(foot);
        let surface_normal = if weight_sum > 0.0 {
            accum_normal.normalize_or_zero()
        } else {
            hint_n
        };
        let surface_point = primary.map_or(origin, |h| h.point);

        // Downward ledge-lip probe ahead of the wall surface above head level.
        let lip_start = origin
            + up * self.feel.ledge_probe_height
            + forward * (self.feel.standoff_distance + self.feel.ledge_probe_depth);
        let lip_end = lip_start - Vec3::Y * (self.feel.ledge_probe_height + 0.65);
        let lip_hit = world
            .ray_cast_3d(lip_start, lip_end, mask)
            .filter(|hit| hit.normal.y >= 0.70);

        WallProbeResult {
            chest_hit: chest.is_some(),
            head_hit: head.is_some(),
            foot_hit: foot.is_some(),
            surface_normal,
            surface_point,
            ledge_lip_point: lip_hit.map(|h| h.point),
            ledge_lip_normal: lip_hit.map(|h| h.normal),
        }
    }

    /// Attempt to grab a climbable wall or ledge in `facing_dir` (`-Z` style forward vector).
    pub fn try_grab(&mut self, world: &PhysicsWorldState, facing_dir: Vec3) -> bool {
        let dir = facing_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 || self.stamina <= 0.0 {
            return false;
        }
        let probe = self.probe_surface(world, self.position, -dir);
        self.last_probe = probe;

        if !probe.chest_hit && !probe.head_hit && probe.ledge_lip_point.is_none() {
            return false;
        }

        self.wall_normal = probe.surface_normal;
        if probe.chest_hit || probe.head_hit {
            self.position = probe.surface_point + self.wall_normal * self.feel.standoff_distance;
        }
        self.velocity = Vec3::ZERO;
        self.active_corner = None;
        self.active_mantle = None;

        self.state = if probe.ledge_lip_point.is_some() && !probe.head_hit {
            ClimbState::LedgeGrabbed
        } else if probe.foot_hit {
            ClimbState::BracedClimbing
        } else {
            ClimbState::FreeHanging
        };
        true
    }

    /// Execute a stamina-gated directional climb leap.
    pub fn trigger_climb_leap(&mut self, move_right: f32, move_up: f32) -> ClimbActionResult {
        if !matches!(
            self.state,
            ClimbState::BracedClimbing | ClimbState::FreeHanging | ClimbState::LedgeGrabbed
        ) {
            return ClimbActionResult::Stepped;
        }
        if self.stamina < self.feel.leap_stamina_cost {
            return ClimbActionResult::InsufficientStamina;
        }

        self.stamina = (self.stamina - self.feel.leap_stamina_cost).max(0.0);
        let (right, up) = Self::wall_tangent_frame(self.wall_normal);
        let mut dir = right * move_right + up * move_up;
        if dir.length_squared() < 1e-4 {
            dir = up;
        }
        let leap_dir = (dir.normalize_or_zero() + self.wall_normal * 0.15).normalize_or_zero();
        self.velocity = leap_dir * self.feel.leap_speed;
        self.state = ClimbState::Leaping;
        self.regrab_cooldown = self.feel.leap_regrab_cooldown_s;
        self.active_corner = None;
        ClimbActionResult::Leaped
    }

    /// Attempt a ledge top-out mantle onto the detected ledge lip if overhead clearance exists.
    pub fn try_mantle_top_out(&mut self, world: &PhysicsWorldState) -> ClimbActionResult {
        let probe = self.probe_surface(world, self.position, self.wall_normal);
        self.last_probe = probe;
        let Some(lip_point) = probe.ledge_lip_point else {
            return ClimbActionResult::Stepped;
        };

        // Verify standing clearance above the ledge lip.
        let clearance_from = lip_point + Vec3::Y * 0.15;
        let clearance_to = lip_point + Vec3::Y * self.feel.mantle_clearance_height;
        if world
            .ray_cast_3d(clearance_from, clearance_to, self.feel.collision_mask)
            .is_some()
        {
            return ClimbActionResult::Stepped;
        }

        let target_pos = lip_point + Vec3::Y * self.feel.stand_half_height;
        self.active_mantle = Some(ActiveMantle {
            start_pos: self.position,
            target_pos,
            elapsed: 0.0,
            duration: self.feel.mantle_duration_s.max(0.05),
        });
        self.state = ClimbState::Mantling;
        self.velocity = Vec3::ZERO;
        ClimbActionResult::Mantling
    }

    /// Step the climbing state machine forward by `dt_seconds`.
    pub fn step(
        &mut self,
        dt_seconds: f32,
        world: &PhysicsWorldState,
        input: &ClimbInput,
        gravity_y: f32,
    ) -> ClimbActionResult {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return ClimbActionResult::Stepped;
        }

        if input.release_requested
            && !matches!(self.state, ClimbState::Grounded | ClimbState::Mantling)
        {
            self.release();
            return ClimbActionResult::Released;
        }

        if self.regrab_cooldown > 0.0 {
            self.regrab_cooldown = (self.regrab_cooldown - dt_seconds).max(0.0);
        }

        match self.state {
            ClimbState::Grounded => {
                self.stamina = (self.stamina + self.feel.stamina_regen_per_s * dt_seconds)
                    .min(self.feel.max_stamina);
                ClimbActionResult::Stepped
            }
            ClimbState::Mantling => self.step_mantle(dt_seconds),
            ClimbState::CornerWrapping => self.step_corner_wrap(dt_seconds, world),
            ClimbState::Leaping => self.step_leap(dt_seconds, world, gravity_y),
            ClimbState::BracedClimbing | ClimbState::FreeHanging | ClimbState::LedgeGrabbed => {
                self.step_wall_traversal(dt_seconds, world, input)
            }
        }
    }

    /// Release from wall back to normal movement.
    pub fn release(&mut self) {
        self.state = ClimbState::Grounded;
        self.active_corner = None;
        self.active_mantle = None;
    }

    fn step_mantle(&mut self, dt: f32) -> ClimbActionResult {
        let Some(mut mantle) = self.active_mantle else {
            self.state = ClimbState::Grounded;
            return ClimbActionResult::Stepped;
        };

        mantle.elapsed += dt;
        let alpha = (mantle.elapsed / mantle.duration).clamp(0.0, 1.0);
        // Smoothstep rise-then-forward trajectory over the ledge lip.
        let smooth = alpha * alpha * (3.0 - 2.0 * alpha);
        let y_alpha = (alpha * 1.45).clamp(0.0, 1.0);
        let xz_alpha = ((alpha - 0.25) / 0.75).clamp(0.0, 1.0);
        self.position = Vec3::new(
            mantle.start_pos.x + (mantle.target_pos.x - mantle.start_pos.x) * xz_alpha,
            mantle.start_pos.y + (mantle.target_pos.y - mantle.start_pos.y) * y_alpha.max(smooth),
            mantle.start_pos.z + (mantle.target_pos.z - mantle.start_pos.z) * xz_alpha,
        );

        if alpha >= 1.0 {
            self.position = mantle.target_pos;
            self.active_mantle = None;
            self.state = ClimbState::Grounded;
        } else {
            self.active_mantle = Some(mantle);
        }
        ClimbActionResult::Mantling
    }

    fn step_corner_wrap(&mut self, dt: f32, world: &PhysicsWorldState) -> ClimbActionResult {
        let Some(mut wrap) = self.active_corner else {
            self.state = ClimbState::BracedClimbing;
            return ClimbActionResult::Stepped;
        };

        wrap.elapsed += dt;
        let alpha = (wrap.elapsed / wrap.duration).clamp(0.0, 1.0);
        let smooth = alpha * alpha * (3.0 - 2.0 * alpha);
        self.position = wrap.start_pos.lerp(wrap.target_pos, smooth);
        self.wall_normal = wrap
            .start_normal
            .lerp(wrap.target_normal, smooth)
            .normalize_or_zero();

        if alpha >= 1.0 {
            self.position = wrap.target_pos;
            self.wall_normal = wrap.target_normal;
            self.active_corner = None;
            let probe = self.probe_surface(world, self.position, self.wall_normal);
            self.last_probe = probe;
            self.state = if probe.foot_hit {
                ClimbState::BracedClimbing
            } else {
                ClimbState::FreeHanging
            };
        } else {
            self.active_corner = Some(wrap);
        }
        ClimbActionResult::WrappedCorner(wrap.kind)
    }

    fn step_leap(
        &mut self,
        dt: f32,
        world: &PhysicsWorldState,
        gravity_y: f32,
    ) -> ClimbActionResult {
        self.velocity.y += gravity_y * dt;
        self.position += self.velocity * dt;

        if self.regrab_cooldown <= 0.0 && self.try_grab(world, -self.wall_normal) {
            return ClimbActionResult::GrabbedWall;
        }

        if self.position.y <= self.feel.stand_half_height && self.velocity.y < 0.0 {
            self.position.y = self.feel.stand_half_height;
            self.velocity = Vec3::ZERO;
            self.state = ClimbState::Grounded;
            return ClimbActionResult::Released;
        }
        ClimbActionResult::Stepped
    }

    fn step_wall_traversal(
        &mut self,
        dt: f32,
        world: &PhysicsWorldState,
        input: &ClimbInput,
    ) -> ClimbActionResult {
        if input.leap_requested {
            let res = self.trigger_climb_leap(input.move_right, input.move_up);
            if matches!(
                res,
                ClimbActionResult::Leaped | ClimbActionResult::InsufficientStamina
            ) {
                return res;
            }
        }

        let probe_now = self.probe_surface(world, self.position, self.wall_normal);
        self.last_probe = probe_now;

        // Top-out mantle if requested or pushing upward when perched at top ledge lip.
        if (input.mantle_requested || (input.move_up > 0.35 && !probe_now.head_hit))
            && probe_now.ledge_lip_point.is_some()
        {
            let mantle_res = self.try_mantle_top_out(world);
            if mantle_res == ClimbActionResult::Mantling {
                return mantle_res;
            }
        }

        let is_moving = input.move_right.abs() > 0.05 || input.move_up.abs() > 0.05;
        let drain = if is_moving {
            self.feel.active_drain_per_s
        } else {
            self.feel.idle_hang_drain_per_s
        };
        self.stamina = (self.stamina - drain * dt).max(0.0);
        if self.stamina <= 0.0 {
            self.release();
            return ClimbActionResult::Released;
        }

        let (right, up) = Self::wall_tangent_frame(self.wall_normal);
        let right_delta = input.move_right.clamp(-1.0, 1.0) * self.feel.shimmy_speed * dt;
        let up_delta = input.move_up.clamp(-1.0, 1.0) * self.feel.climb_speed * dt;

        // 1. Check for Inner 90-degree corner along lateral motion direction.
        if input.move_right.abs() > 0.1 {
            let side_dir = right * input.move_right.signum();
            if let Some(wrap_res) = self.try_detect_inner_corner(world, side_dir) {
                return wrap_res;
            }
        }

        // Prevent climbing above the top ledge lip when head probe is already clear.
        let clamped_up_delta =
            if up_delta > 0.0 && !probe_now.head_hit && probe_now.ledge_lip_point.is_some() {
                0.0
            } else {
                up_delta
            };

        let candidate_pos = self.position + right * right_delta + up * clamped_up_delta;
        let candidate_probe = self.probe_surface(world, candidate_pos, self.wall_normal);

        // 2. If lateral shimmy stepped off a wall edge, check for Outer 90-degree corner wrap.
        if !candidate_probe.chest_hit && !candidate_probe.head_hit && input.move_right.abs() > 0.1 {
            let side_dir = right * input.move_right.signum();
            if let Some(wrap_res) = self.try_detect_outer_corner(world, side_dir) {
                return wrap_res;
            }
            // No wrap wall around edge: hold safely at edge instead of detaching.
            return ClimbActionResult::Stepped;
        }

        if candidate_probe.chest_hit || candidate_probe.head_hit {
            self.wall_normal = candidate_probe.surface_normal;
            self.position =
                candidate_probe.surface_point + self.wall_normal * self.feel.standoff_distance;
            self.last_probe = candidate_probe;

            self.state = if candidate_probe.ledge_lip_point.is_some() && !candidate_probe.head_hit {
                ClimbState::LedgeGrabbed
            } else if candidate_probe.foot_hit {
                ClimbState::BracedClimbing
            } else {
                ClimbState::FreeHanging
            };
        }

        ClimbActionResult::Stepped
    }

    fn try_detect_inner_corner(
        &mut self,
        world: &PhysicsWorldState,
        side_dir: Vec3,
    ) -> Option<ClimbActionResult> {
        let side_dist = self.feel.standoff_distance + 0.35;
        let hit = world.ray_cast_3d(
            self.position,
            self.position + side_dir * side_dist,
            self.feel.collision_mask,
        )?;

        if hit.normal.y.abs() >= 0.65 || hit.normal.dot(self.wall_normal).abs() >= 0.45 {
            return None;
        }

        // Preserve clearance from the old wall face while snapping to the perpendicular inner face.
        let target_pos =
            hit.point + hit.normal * self.feel.standoff_distance + self.wall_normal * 0.12;
        self.active_corner = Some(ActiveCornerWrap {
            kind: CornerTransitionKind::Inner90,
            start_pos: self.position,
            target_pos,
            start_normal: self.wall_normal,
            target_normal: hit.normal,
            elapsed: 0.0,
            duration: self.feel.corner_wrap_duration_s.max(0.02),
        });
        self.state = ClimbState::CornerWrapping;
        Some(ClimbActionResult::WrappedCorner(
            CornerTransitionKind::Inner90,
        ))
    }

    fn try_detect_outer_corner(
        &mut self,
        world: &PhysicsWorldState,
        side_dir: Vec3,
    ) -> Option<ClimbActionResult> {
        let step_past = self.feel.standoff_distance + 0.35;
        let depth_inward = self.feel.standoff_distance + 0.35;
        let wrap_from = self.position + side_dir * step_past - self.wall_normal * depth_inward;
        let wrap_to = wrap_from - side_dir * (step_past + self.feel.standoff_distance * 2.0);
        let hit = world.ray_cast_3d(wrap_from, wrap_to, self.feel.collision_mask)?;

        if hit.normal.y.abs() >= 0.65 || hit.normal.dot(self.wall_normal).abs() >= 0.45 {
            return None;
        }

        let target_pos = hit.point + hit.normal * self.feel.standoff_distance;
        self.active_corner = Some(ActiveCornerWrap {
            kind: CornerTransitionKind::Outer90,
            start_pos: self.position,
            target_pos,
            start_normal: self.wall_normal,
            target_normal: hit.normal,
            elapsed: 0.0,
            duration: self.feel.corner_wrap_duration_s.max(0.02),
        });
        self.state = ClimbState::CornerWrapping;
        Some(ClimbActionResult::WrappedCorner(
            CornerTransitionKind::Outer90,
        ))
    }
}

// ============================================================================
// 2. GrapplePendulumSolver
// ============================================================================

/// Active grapple constraint state.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum GrappleState {
    /// No grapple line attached.
    #[default]
    Detached,
    /// Attached to `anchor` with constrained `rope_length`.
    Swinging {
        anchor: Vec3,
        rope_length: f32,
        current_distance: f32,
        tension: f32,
    },
}

/// Per-frame player control inputs for [`GrapplePendulumSolver`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct GrappleInput {
    /// World-space desired horizontal swing pump direction (orthogonalized against rope).
    pub swing_pump_dir: Vec3,
    /// Winch reel command in `-1.0..=1.0` (`+1.0` reel in, `-1.0` pay out).
    pub reel_input: f32,
    /// Release grapple and launch with preserved momentum.
    pub detach_requested: bool,
}

/// Data-driven `FeelSpec` tuning parameters for [`GrapplePendulumSolver`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GrappleFeelSpec {
    /// Maximum deployable grapple cable length (`m`).
    pub max_rope_length: f32,
    /// Minimum winch reel-in distance from anchor (`m`).
    pub min_rope_length: f32,
    /// Reel-in / pay-out winch speed (`m/s`).
    pub winch_speed: f32,
    /// Active inward winch impulse acceleration while reeling (`m/s^2`).
    pub winch_pull_accel: f32,
    /// Tangential air-pump acceleration during swing (`m/s^2`).
    pub swing_pump_accel: f32,
    /// Quadratic aerodynamic air drag (`1/m`).
    pub air_drag: f32,
    /// Vertical launch boost added on detach (`m/s`).
    pub detach_up_boost: f32,
    /// Forward tangential velocity multiplier on detach (`>= 1.0`).
    pub detach_momentum_scale: f32,
    /// Character mass used for tension telemetry (`kg`).
    pub mass_kg: f32,
    /// Collision bitmask for raycast grappling.
    pub collision_mask: u32,
}

impl Default for GrappleFeelSpec {
    fn default() -> Self {
        Self {
            max_rope_length: 35.0,
            min_rope_length: 1.5,
            winch_speed: 10.0,
            winch_pull_accel: 18.0,
            swing_pump_accel: 14.0,
            air_drag: 0.015,
            detach_up_boost: 3.5,
            detach_momentum_scale: 1.05,
            mass_kg: 75.0,
            collision_mask: 1,
        }
    }
}

impl GrappleFeelSpec {
    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "grapple.max_rope_length".into(),
                intent: "Maximum grapple hook cable reach".into(),
                unit: "m".into(),
                min: 5.0,
                max: 80.0,
                default_value: f64::from(self.max_rope_length),
            },
            FeelSpecKnob {
                key: "grapple.winch_speed".into(),
                intent: "Cable reel-in / pay-out winch speed".into(),
                unit: "m/s".into(),
                min: 1.0,
                max: 30.0,
                default_value: f64::from(self.winch_speed),
            },
            FeelSpecKnob {
                key: "grapple.winch_pull_accel".into(),
                intent: "Inward winch impulse acceleration toward anchor".into(),
                unit: "m/s^2".into(),
                min: 0.0,
                max: 60.0,
                default_value: f64::from(self.winch_pull_accel),
            },
            FeelSpecKnob {
                key: "grapple.swing_pump_accel".into(),
                intent: "Tangential swing pump acceleration controlled by player".into(),
                unit: "m/s^2".into(),
                min: 0.0,
                max: 40.0,
                default_value: f64::from(self.swing_pump_accel),
            },
            FeelSpecKnob {
                key: "grapple.detach_up_boost".into(),
                intent: "Upward launch pop added when releasing grapple".into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 15.0,
                default_value: f64::from(self.detach_up_boost),
            },
            FeelSpecKnob {
                key: "grapple.detach_momentum_scale".into(),
                intent: "Momentum preservation / boost multiplier on detach".into(),
                unit: "ratio".into(),
                min: 0.8,
                max: 1.5,
                default_value: f64::from(self.detach_momentum_scale),
            },
        ]
    }

    /// Apply a live [`FeelSpecKnob`] update by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "grapple.max_rope_length" => self.max_rope_length = v.clamp(5.0, 80.0),
            "grapple.winch_speed" => self.winch_speed = v.clamp(1.0, 30.0),
            "grapple.winch_pull_accel" => self.winch_pull_accel = v.clamp(0.0, 60.0),
            "grapple.swing_pump_accel" => self.swing_pump_accel = v.clamp(0.0, 40.0),
            "grapple.detach_up_boost" => self.detach_up_boost = v.clamp(0.0, 15.0),
            "grapple.detach_momentum_scale" => self.detach_momentum_scale = v.clamp(0.8, 1.5),
            _ => return false,
        }
        true
    }
}

/// Constraint-enforced taut rope pendulum + reel-in winch + momentum-preserving detach solver.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GrapplePendulumSolver {
    /// Player body position.
    pub position: Vec3,
    /// Player body velocity.
    pub velocity: Vec3,
    /// Current grapple state.
    pub state: GrappleState,
    /// Tuning parameters.
    pub feel: GrappleFeelSpec,
}

impl GrapplePendulumSolver {
    /// Construct a new detached grapple pendulum solver.
    #[must_use]
    pub fn new(position: Vec3, feel: GrappleFeelSpec) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            state: GrappleState::Detached,
            feel,
        }
    }

    /// Directly attach grapple cable to `anchor`. Returns `false` if beyond `max_rope_length`.
    pub fn attach(&mut self, anchor: Vec3) -> bool {
        let dist = (anchor - self.position).length();
        if dist < 0.1 || dist > self.feel.max_rope_length {
            return false;
        }
        let rope_length = dist.clamp(self.feel.min_rope_length, self.feel.max_rope_length);
        self.state = GrappleState::Swinging {
            anchor,
            rope_length,
            current_distance: dist,
            tension: 0.0,
        };
        true
    }

    /// Fire a grapple raycast into [`PhysicsWorldState`] and attach if a target is within range.
    pub fn attach_via_raycast(
        &mut self,
        world: &PhysicsWorldState,
        origin: Vec3,
        aim_dir: Vec3,
    ) -> Option<Vec3> {
        let dir = aim_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        let hit = world.ray_cast_3d(
            origin,
            origin + dir * self.feel.max_rope_length,
            self.feel.collision_mask,
        )?;
        if self.attach(hit.point) {
            Some(hit.point)
        } else {
            None
        }
    }

    /// Detach the grapple, preserving full swing velocity plus configured launch boost.
    pub fn detach(&mut self) -> Vec3 {
        if matches!(self.state, GrappleState::Swinging { .. }) {
            self.velocity *= self.feel.detach_momentum_scale;
            self.velocity.y += self.feel.detach_up_boost;
        }
        self.state = GrappleState::Detached;
        self.velocity
    }

    /// Advance pendulum dynamics, winch reel-in, and taut rope distance constraint by `dt_seconds`.
    pub fn step(&mut self, dt_seconds: f32, input: &GrappleInput, gravity: Vec3) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return;
        }
        if input.detach_requested {
            let _ = self.detach();
        }

        // Integrate gravity + aerodynamic drag.
        self.velocity += gravity * dt_seconds;
        let speed = self.velocity.length();
        if speed > 1e-4 {
            let drag = (1.0 - self.feel.air_drag * speed * dt_seconds).clamp(0.0, 1.0);
            self.velocity *= drag;
        }

        let GrappleState::Swinging {
            anchor,
            mut rope_length,
            ..
        } = self.state
        else {
            self.position += self.velocity * dt_seconds;
            return;
        };

        // Update winch rope length and apply inward winch impulse when reeling in.
        let reel = input.reel_input.clamp(-1.0, 1.0);
        if reel.abs() > 1e-3 {
            rope_length = (rope_length - reel * self.feel.winch_speed * dt_seconds)
                .clamp(self.feel.min_rope_length, self.feel.max_rope_length);
        }

        let to_anchor = anchor - self.position;
        let dist_pre = to_anchor.length();
        if dist_pre > 1e-4 {
            let rope_dir = to_anchor / dist_pre;
            if reel > 0.0 {
                // Active winch impulse pulling player along the rope toward anchor.
                self.velocity += rope_dir * (self.feel.winch_pull_accel * reel * dt_seconds);
            }
            if input.swing_pump_dir.length_squared() > 1e-4 {
                // Project player pump input onto the tangent plane orthogonal to the rope.
                let tangent = input.swing_pump_dir - rope_dir * input.swing_pump_dir.dot(rope_dir);
                if tangent.length_squared() > 1e-5 {
                    self.velocity +=
                        tangent.normalize() * (self.feel.swing_pump_accel * dt_seconds);
                }
            }
        }

        // Advance candidate position.
        self.position += self.velocity * dt_seconds;

        // Enforce inelastic taut-rope radial constraint (position + outward velocity projection).
        let to_anchor_post = anchor - self.position;
        let dist_post = to_anchor_post.length();
        let mut tension = 0.0_f32;
        if dist_post > rope_length && dist_post > 1e-5 {
            let rope_dir = to_anchor_post / dist_post;
            self.position = anchor - rope_dir * rope_length;

            let outward_speed = (-rope_dir).dot(self.velocity);
            if outward_speed > 0.0 {
                self.velocity += rope_dir * outward_speed;
            }

            let tangent_vel = self.velocity - rope_dir * self.velocity.dot(rope_dir);
            let centripetal = tangent_vel.length_squared() / rope_length.max(0.25);
            let gravity_load = (-gravity).dot(rope_dir).max(0.0);
            tension = self.feel.mass_kg * (centripetal + gravity_load);
        }

        self.state = GrappleState::Swinging {
            anchor,
            rope_length,
            current_distance: (anchor - self.position).length(),
            tension,
        };
    }
}

// ============================================================================
// 3. SwimController
// ============================================================================

/// Aquatic locomotion mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum SwimMode {
    /// Out of water or ankle-deep wading.
    #[default]
    Dry,
    /// Buoyant surface treading with lateral steering and surface bob damping.
    SurfaceTread,
    /// Full 3D underwater pitch/yaw propulsion with neutral-depth buoyancy trim.
    UnderwaterDive,
}

/// Water body parameters consumed by [`SwimController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WaterVolume {
    /// World Y height of the water surface (`m`).
    pub surface_y: f32,
    /// World Y height of the seabed/pool floor (`m`).
    pub floor_y: f32,
    /// Fluid density relative to standard water (`1.0` = freshwater).
    pub fluid_density: f32,
    /// Linear hydrodynamic damping (`1/s`).
    pub linear_drag: f32,
    /// Quadratic hydrodynamic drag (`1/m`).
    pub quadratic_drag: f32,
}

impl Default for WaterVolume {
    fn default() -> Self {
        Self {
            surface_y: 0.0,
            floor_y: -30.0,
            fluid_density: 1.0,
            linear_drag: 2.2,
            quadratic_drag: 0.25,
        }
    }
}

/// Per-frame swimming input controls.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct SwimInput {
    /// Forward/backward swim throttle (`-1.0..=1.0`).
    pub move_forward: f32,
    /// Lateral strafe throttle (`-1.0..=1.0`).
    pub move_right: f32,
    /// Explicit vertical ascend (`+1.0`) / dive (`-1.0`) command.
    pub vertical_input: f32,
    /// World camera/character yaw in radians (`0.0` faces `-Z`, `+pi/2` faces `-X`).
    pub yaw_rad: f32,
    /// World pitch in radians (`+` pitches upward, `-` pitches downward for dive).
    pub pitch_rad: f32,
    /// Swim sprint multiplier toggle.
    pub sprint: bool,
}

/// Output telemetry emitted by [`SwimController::step`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SwimStepOutput {
    pub mode: SwimMode,
    /// Fraction of character height submerged in `0.0..=1.0`.
    pub submersion_ratio: f32,
    /// Whether the character's head/eyes are below `surface_y`.
    pub is_head_submerged: bool,
    /// Remaining oxygen in `0.0..=feel.max_oxygen`.
    pub oxygen: f32,
    /// Hypoxia damage accumulated during this step when oxygen is depleted.
    pub hypoxia_damage: f32,
}

/// Data-driven `FeelSpec` tuning parameters for [`SwimController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SwimFeelSpec {
    /// Horizontal surface-tread speed acceleration force (`m/s^2`).
    pub surface_accel: f32,
    /// 3D underwater dive propulsion acceleration (`m/s^2`).
    pub dive_accel: f32,
    /// Sprint speed multiplier (`>= 1.0`).
    pub sprint_multiplier: f32,
    /// Neutral-depth buoyancy trim in `-1.0..=1.0` (`0.0` = exact neutral hover at depth).
    pub buoyancy_trim: f32,
    /// Vertical spring stiffness holding torso at surface during `SurfaceTread`.
    pub surface_buoyancy_stiffness: f32,
    /// Vertical damping during `SurfaceTread`.
    pub surface_buoyancy_damping: f32,
    /// Character half-height (`m`).
    pub half_height: f32,
    /// Eye/mouth vertical offset relative to center (`m`).
    pub eye_offset_y: f32,
    /// Target torso immersion depth below `surface_y` when treading water (`m`).
    pub surface_trim_depth: f32,
    /// Maximum oxygen pool (`seconds` equivalent).
    pub max_oxygen: f32,
    /// Oxygen drain rate per second while head is submerged.
    pub oxygen_drain_per_s: f32,
    /// Oxygen regeneration rate per second while head is above water.
    pub oxygen_regen_per_s: f32,
    /// Hypoxia damage per second once oxygen reaches `0.0`.
    pub hypoxia_damage_per_s: f32,
}

impl Default for SwimFeelSpec {
    fn default() -> Self {
        Self {
            surface_accel: 12.0,
            dive_accel: 15.0,
            sprint_multiplier: 1.55,
            buoyancy_trim: 0.0,
            surface_buoyancy_stiffness: 28.0,
            surface_buoyancy_damping: 7.5,
            half_height: 0.9,
            eye_offset_y: 0.65,
            surface_trim_depth: 0.45,
            max_oxygen: 30.0,
            oxygen_drain_per_s: 1.0,
            oxygen_regen_per_s: 6.0,
            hypoxia_damage_per_s: 12.0,
        }
    }
}

impl SwimFeelSpec {
    /// Export tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "swim.surface_accel".into(),
                intent: "Surface treading lateral swim acceleration".into(),
                unit: "m/s^2".into(),
                min: 2.0,
                max: 35.0,
                default_value: f64::from(self.surface_accel),
            },
            FeelSpecKnob {
                key: "swim.dive_accel".into(),
                intent: "Underwater 3D pitch/yaw dive propulsion acceleration".into(),
                unit: "m/s^2".into(),
                min: 2.0,
                max: 45.0,
                default_value: f64::from(self.dive_accel),
            },
            FeelSpecKnob {
                key: "swim.buoyancy_trim".into(),
                intent: "Neutral-depth buoyancy trim (-1 sink, 0 neutral hover, +1 float)".into(),
                unit: "ratio".into(),
                min: -1.0,
                max: 1.0,
                default_value: f64::from(self.buoyancy_trim),
            },
            FeelSpecKnob {
                key: "swim.max_oxygen".into(),
                intent: "Maximum underwater breath/oxygen pool".into(),
                unit: "s".into(),
                min: 5.0,
                max: 120.0,
                default_value: f64::from(self.max_oxygen),
            },
            FeelSpecKnob {
                key: "swim.oxygen_drain_per_s".into(),
                intent: "Oxygen drain rate per second while head is submerged".into(),
                unit: "O2/s".into(),
                min: 0.1,
                max: 10.0,
                default_value: f64::from(self.oxygen_drain_per_s),
            },
            FeelSpecKnob {
                key: "swim.oxygen_regen_per_s".into(),
                intent: "Oxygen recovery rate per second on surface".into(),
                unit: "O2/s".into(),
                min: 1.0,
                max: 30.0,
                default_value: f64::from(self.oxygen_regen_per_s),
            },
        ]
    }

    /// Apply a live [`FeelSpecKnob`] update by key. Returns `true` if recognized.
    pub fn apply_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "swim.surface_accel" => self.surface_accel = v.clamp(2.0, 35.0),
            "swim.dive_accel" => self.dive_accel = v.clamp(2.0, 45.0),
            "swim.buoyancy_trim" => self.buoyancy_trim = v.clamp(-1.0, 1.0),
            "swim.max_oxygen" => self.max_oxygen = v.clamp(5.0, 120.0),
            "swim.oxygen_drain_per_s" => self.oxygen_drain_per_s = v.clamp(0.1, 10.0),
            "swim.oxygen_regen_per_s" => self.oxygen_regen_per_s = v.clamp(1.0, 30.0),
            _ => return false,
        }
        true
    }
}

/// Aquatic surface tread, 3D underwater dive, buoyancy trim, and oxygen controller.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SwimController {
    /// Character torso center position.
    pub position: Vec3,
    /// Character linear velocity.
    pub velocity: Vec3,
    /// Active swimming mode.
    pub mode: SwimMode,
    /// Remaining oxygen in `0.0..=feel.max_oxygen`.
    pub oxygen: f32,
    /// Tuning parameters.
    pub feel: SwimFeelSpec,
}

impl SwimController {
    /// Construct a new swimming controller at `position` with full oxygen.
    #[must_use]
    pub fn new(position: Vec3, feel: SwimFeelSpec) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            mode: SwimMode::Dry,
            oxygen: feel.max_oxygen,
            feel,
        }
    }

    /// Step aquatic simulation forward by `dt_seconds`.
    pub fn step(
        &mut self,
        dt_seconds: f32,
        water: &WaterVolume,
        input: &SwimInput,
        gravity_y: f32,
    ) -> SwimStepOutput {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return SwimStepOutput {
                mode: self.mode,
                submersion_ratio: self.compute_submersion(water.surface_y),
                is_head_submerged: self.is_head_submerged(water.surface_y),
                oxygen: self.oxygen,
                hypoxia_damage: 0.0,
            };
        }

        let submersion = self.compute_submersion(water.surface_y);
        let target_surface_y = water.surface_y - self.feel.surface_trim_depth;
        let clamped_pitch = input.pitch_rad.clamp(-1.48, 1.48);

        // Determine mode transitions between Dry, SurfaceTread, and UnderwaterDive.
        if submersion < 0.35 {
            self.mode = SwimMode::Dry;
        } else {
            let dive_intent =
                input.vertical_input < -0.15 || (input.move_forward > 0.1 && clamped_pitch < -0.22);
            if self.mode == SwimMode::Dry {
                self.mode = if submersion > 0.92 && dive_intent {
                    SwimMode::UnderwaterDive
                } else {
                    SwimMode::SurfaceTread
                };
            } else if self.mode == SwimMode::SurfaceTread && dive_intent {
                self.mode = SwimMode::UnderwaterDive;
            } else if self.mode == SwimMode::UnderwaterDive
                && self.position.y >= target_surface_y - 0.08
                && (input.vertical_input > 0.05 || clamped_pitch > 0.15)
            {
                self.mode = SwimMode::SurfaceTread;
            }
        }

        let (sin_yaw, cos_yaw) = input.yaw_rad.sin_cos();
        let flat_forward = Vec3::new(-sin_yaw, 0.0, -cos_yaw);
        let right = Vec3::new(cos_yaw, 0.0, -sin_yaw);
        let sprint_mul = if input.sprint {
            self.feel.sprint_multiplier
        } else {
            1.0
        };

        match self.mode {
            SwimMode::Dry => {
                self.velocity.y += gravity_y * dt_seconds;
            }
            SwimMode::SurfaceTread => {
                // Planar horizontal steering + spring-damped Archimedes surface lock.
                let wish = (flat_forward * input.move_forward.clamp(-1.0, 1.0)
                    + right * input.move_right.clamp(-1.0, 1.0))
                .clamp_length_max(1.0);
                self.velocity += wish * (self.feel.surface_accel * sprint_mul * dt_seconds);

                let depth_error = target_surface_y - self.position.y;
                let buoyancy_acc = depth_error * self.feel.surface_buoyancy_stiffness
                    - self.velocity.y * self.feel.surface_buoyancy_damping
                    + input.vertical_input.max(0.0) * self.feel.surface_accel * 0.6;
                self.velocity.y += buoyancy_acc * dt_seconds;
                self.apply_water_drag(dt_seconds, water);
            }
            SwimMode::UnderwaterDive => {
                // Full 3D pitch/yaw underwater propulsion.
                let (sin_pitch, cos_pitch) = clamped_pitch.sin_cos();
                let dive_forward = Vec3::new(-sin_yaw * cos_pitch, sin_pitch, -cos_yaw * cos_pitch);
                let mut thrust = dive_forward * input.move_forward.clamp(-1.0, 1.0)
                    + right * input.move_right.clamp(-1.0, 1.0)
                    + Vec3::Y * input.vertical_input.clamp(-1.0, 1.0);
                if thrust.length_squared() > 1.0 {
                    thrust = thrust.normalize();
                }
                self.velocity += thrust * (self.feel.dive_accel * sprint_mul * dt_seconds);

                // Neutral-depth buoyancy trim: 0.0 exactly balances Earth gravity when fully submerged.
                let buoyancy_accel = -gravity_y * water.fluid_density * submersion
                    + self.feel.buoyancy_trim * (-gravity_y) * 0.25;
                self.velocity.y += (gravity_y + buoyancy_accel) * dt_seconds;

                self.apply_water_drag(dt_seconds, water);
            }
        }

        self.position += self.velocity * dt_seconds;

        // Clamp against seabed floor.
        let min_center_y = water.floor_y + self.feel.half_height;
        if self.position.y < min_center_y {
            self.position.y = min_center_y;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
        }

        // Prevent surfacing past surface_y during underwater dive unless surfacing to SurfaceTread.
        if self.mode == SwimMode::UnderwaterDive && self.position.y > target_surface_y {
            self.mode = SwimMode::SurfaceTread;
        }

        // Update oxygen / breath pool.
        let head_submerged = self.is_head_submerged(water.surface_y);
        let mut hypoxia_damage = 0.0_f32;
        if head_submerged {
            self.oxygen = (self.oxygen - self.feel.oxygen_drain_per_s * dt_seconds).max(0.0);
            if self.oxygen <= 0.0 {
                hypoxia_damage = self.feel.hypoxia_damage_per_s * dt_seconds;
            }
        } else {
            self.oxygen =
                (self.oxygen + self.feel.oxygen_regen_per_s * dt_seconds).min(self.feel.max_oxygen);
        }

        SwimStepOutput {
            mode: self.mode,
            submersion_ratio: self.compute_submersion(water.surface_y),
            is_head_submerged: head_submerged,
            oxygen: self.oxygen,
            hypoxia_damage,
        }
    }

    #[must_use]
    fn compute_submersion(&self, surface_y: f32) -> f32 {
        let bottom = self.position.y - self.feel.half_height;
        let height = (self.feel.half_height * 2.0).max(0.1);
        ((surface_y - bottom) / height).clamp(0.0, 1.0)
    }

    #[must_use]
    fn is_head_submerged(&self, surface_y: f32) -> bool {
        (self.position.y + self.feel.eye_offset_y) < surface_y
    }

    fn apply_water_drag(&mut self, dt: f32, water: &WaterVolume) {
        let speed = self.velocity.length();
        if speed > 1e-5 {
            let drag_factor =
                (1.0 - (water.linear_drag + water.quadratic_drag * speed) * dt).clamp(0.0, 1.0);
            self.velocity *= drag_factor;
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

// ============================================================================
// 4. Pendulum Web-Swing & Point-Launch Traversal (`spider-city`)
// ============================================================================

/// Active state of [`PendulumWebTether`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum WebTetherState {
    #[default]
    Detached,
    Swinging,
    Zipping,
}

/// Tuning specification for pendulum web-swinging and web-zip point launches.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WebTetherConfig {
    pub gravity_mps2: f32,
    pub min_rope_len_m: f32,
    pub max_rope_len_m: f32,
    pub reel_speed_mps: f32,
    pub pump_accel_mps2: f32,
    pub steer_accel_mps2: f32,
    pub release_boost_gain: f32,
    pub release_loft_mps: f32,
    pub zip_speed_mps: f32,
    pub zip_arrival_radius_m: f32,
    pub substeps: u32,
}

impl Default for WebTetherConfig {
    fn default() -> Self {
        Self {
            gravity_mps2: 26.0,
            min_rope_len_m: 6.0,
            max_rope_len_m: 145.0,
            reel_speed_mps: 12.0,
            pump_accel_mps2: 27.0,
            steer_accel_mps2: 13.0,
            release_boost_gain: 1.10,
            release_loft_mps: 12.0,
            zip_speed_mps: 78.0,
            zip_arrival_radius_m: 2.6,
            substeps: 8,
        }
    }
}

/// Per-frame traversal inputs for [`PendulumWebTether`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WebTetherInput {
    /// Forward swing pump input (`0.0..=1.0`).
    pub pump: f32,
    /// Rope reel control (`+1.0` = reel in, `-1.0` = reel out).
    pub reel: f32,
    /// Lateral/camera steer vector projected onto the swing tangent plane.
    pub steer_dir: Vec3,
    /// Camera aim direction used for release loft angle.
    pub aim_dir: Vec3,
}

/// Telemetry returned by [`PendulumWebTether::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WebTetherStepResult {
    pub state: WebTetherState,
    pub distance_to_anchor: f32,
    pub is_taut: bool,
    pub centripetal_tension_accel: f32,
    pub arrived_at_zip_target: bool,
}

/// Unilateral pendulum web-swing & point-launch traversal solver (`spider-city/Player.js`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PendulumWebTether {
    pub state: WebTetherState,
    pub anchor: Vec3,
    pub rope_length: f32,
    pub tension_accel: f32,
    pub config: WebTetherConfig,
}

impl Default for PendulumWebTether {
    fn default() -> Self {
        Self::new(WebTetherConfig::default())
    }
}

impl PendulumWebTether {
    /// Construct a detached web tether with the supplied config.
    #[must_use]
    pub const fn new(config: WebTetherConfig) -> Self {
        Self {
            state: WebTetherState::Detached,
            anchor: Vec3::ZERO,
            rope_length: 0.0,
            tension_accel: 0.0,
            config,
        }
    }

    /// Attach the pendulum tether to a known world `anchor` point, initializing `rope_length` to
    /// the current distance clamped inside `[min_rope_len_m, max_rope_len_m]`.
    pub fn attach(&mut self, body_pos: Vec3, anchor: Vec3) {
        let dist = (anchor - body_pos).length();
        self.anchor = anchor;
        self.rope_length = dist.clamp(self.config.min_rope_len_m, self.config.max_rope_len_m);
        self.tension_accel = 0.0;
        self.state = WebTetherState::Swinging;
    }

    /// Raycast into `world` along `aim_dir` from `origin` and dynamically attach if geometry is hit.
    pub fn attach_with_raycast(
        &mut self,
        origin: Vec3,
        aim_dir: Vec3,
        world: &PhysicsWorldState,
    ) -> Option<Vec3> {
        let dir = aim_dir.normalize_or_zero();
        if dir.length_squared() <= 1e-6 {
            return None;
        }
        let to = origin + dir * self.config.max_rope_len_m;
        let hit = world.ray_cast_3d(origin, to, u32::MAX)?;
        if hit.distance < self.config.min_rope_len_m {
            return None;
        }
        self.attach(origin, hit.point);
        Some(hit.point)
    }

    /// Initiate a web-zip point-launch toward `perch_target`, returning the velocity impulse delta
    /// applied to launch the character cleanly toward the perch.
    pub fn point_launch_impulse(
        &mut self,
        body_pos: Vec3,
        perch_target: Vec3,
        current_vel: Vec3,
    ) -> Vec3 {
        let to = perch_target - body_pos;
        let dist = to.length();
        if dist <= 1e-5 {
            return Vec3::ZERO;
        }
        self.anchor = perch_target;
        self.rope_length = dist.clamp(self.config.min_rope_len_m, self.config.max_rope_len_m);
        self.state = WebTetherState::Zipping;
        let target_vel = (to / dist) * self.config.zip_speed_mps + Vec3::Y * 2.5;
        target_vel - current_vel
    }

    /// Release the active web tether, optionally applying `spider-city`'s bottom-of-arc boost
    /// and aim-pitch loft kick. Returns the post-release velocity.
    pub fn release(
        &mut self,
        body_pos: Vec3,
        velocity: &mut Vec3,
        aim_dir: Vec3,
        apply_boost: bool,
    ) -> Vec3 {
        if self.state == WebTetherState::Swinging && apply_boost {
            let rel = body_pos - self.anchor;
            let n = rel.normalize_or_zero();
            let bottom = ((-n.y - 0.25) / 0.75).clamp(0.0, 1.0);
            let gain = 1.0 + (self.config.release_boost_gain - 1.0) * (0.65 + 0.55 * bottom);
            *velocity *= gain;
            let up_aim = (aim_dir.normalize_or_zero().y * 1.6).clamp(0.0, 1.0);
            let rising_carry = (velocity.y / 20.0).clamp(0.0, 1.0);
            velocity.y += up_aim * self.config.release_loft_mps + rising_carry * 4.5;
        }
        self.state = WebTetherState::Detached;
        self.tension_accel = 0.0;
        *velocity
    }

    /// Advance pendulum or zip simulation over `dt_seconds`.
    ///
    /// When `state == Swinging`:
    /// - If `dist < rope_length`, the rope is **slack** and integrates ballistic freefall only.
    /// - If `dist >= rope_length`, projects position back onto `rope_length` and removes outward
    ///   radial velocity (`v_rad > 0`) without injecting artificial energy.
    pub fn step(
        &mut self,
        position: &mut Vec3,
        velocity: &mut Vec3,
        input: &WebTetherInput,
        dt_seconds: f32,
    ) -> WebTetherStepResult {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return WebTetherStepResult {
                state: self.state,
                distance_to_anchor: (*position - self.anchor).length(),
                is_taut: false,
                centripetal_tension_accel: self.tension_accel,
                arrived_at_zip_target: false,
            };
        }

        match self.state {
            WebTetherState::Detached => {
                velocity.y -= self.config.gravity_mps2 * dt_seconds;
                *position += *velocity * dt_seconds;
                WebTetherStepResult {
                    state: WebTetherState::Detached,
                    distance_to_anchor: 0.0,
                    is_taut: false,
                    centripetal_tension_accel: 0.0,
                    arrived_at_zip_target: false,
                }
            }
            WebTetherState::Zipping => {
                let to = self.anchor - *position;
                let dist = to.length();
                if dist <= self.config.zip_arrival_radius_m {
                    self.state = WebTetherState::Detached;
                    *velocity *= 0.25;
                    return WebTetherStepResult {
                        state: WebTetherState::Detached,
                        distance_to_anchor: dist,
                        is_taut: false,
                        centripetal_tension_accel: 0.0,
                        arrived_at_zip_target: true,
                    };
                }
                let dir = to / dist;
                *velocity = dir * self.config.zip_speed_mps;
                *position += *velocity * dt_seconds;
                WebTetherStepResult {
                    state: WebTetherState::Zipping,
                    distance_to_anchor: (*position - self.anchor).length(),
                    is_taut: true,
                    centripetal_tension_accel: 0.0,
                    arrived_at_zip_target: false,
                }
            }
            WebTetherState::Swinging => {
                let steps = self.config.substeps.max(1);
                let h = dt_seconds / (steps as f32);
                let mut is_taut = false;
                let mut tension = 0.0_f32;
                let g_vec = Vec3::new(0.0, -self.config.gravity_mps2, 0.0);

                // Reel rope length monotonically within [min_rope_len_m, max_rope_len_m].
                let reel = input.reel.clamp(-1.0, 1.0);
                if reel.abs() > 1e-4 {
                    self.rope_length = (self.rope_length
                        - reel * self.config.reel_speed_mps * dt_seconds)
                        .clamp(self.config.min_rope_len_m, self.config.max_rope_len_m);
                }

                let pump = input.pump.clamp(0.0, 1.0);
                let steer = input.steer_dir.normalize_or_zero();

                for _ in 0..steps {
                    *velocity += g_vec * h;

                    let rel = *position - self.anchor;
                    let dist = rel.length();
                    if dist > 1e-5 {
                        let n = rel / dist;
                        if pump > 0.0 {
                            let tang = *velocity - n * velocity.dot(n);
                            if tang.length_squared() > 1e-5 {
                                *velocity +=
                                    tang.normalize() * (pump * self.config.pump_accel_mps2 * h);
                            }
                        }
                        if steer.length_squared() > 1e-5 {
                            let steer_tang = steer - n * steer.dot(n);
                            if steer_tang.length_squared() > 1e-5 {
                                *velocity +=
                                    steer_tang.normalize() * (self.config.steer_accel_mps2 * h);
                            }
                        }
                    }

                    *position += *velocity * h;

                    // Unilateral inextensible rope constraint: enforce only when dist >= rope_length.
                    let rel_post = *position - self.anchor;
                    let dist_post = rel_post.length();
                    if dist_post >= self.rope_length && dist_post > 1e-5 {
                        let n = rel_post / dist_post;
                        *position = self.anchor + n * self.rope_length;
                        let v_rad = velocity.dot(n);
                        if v_rad > 0.0 {
                            *velocity -= n * v_rad;
                        }
                        let v_tan_sq = (*velocity - n * velocity.dot(n)).length_squared();
                        tension = (g_vec.dot(n) + v_tan_sq / self.rope_length.max(0.1)).max(0.0);
                        is_taut = true;
                    } else {
                        is_taut = false;
                        tension = 0.0;
                    }
                }

                self.tension_accel = tension;
                WebTetherStepResult {
                    state: WebTetherState::Swinging,
                    distance_to_anchor: (*position - self.anchor).length(),
                    is_taut,
                    centripetal_tension_accel: tension,
                    arrived_at_zip_target: false,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Collider3D, PhysicsBody3D};
    use foreplay_ir::NodeId;

    #[test]
    fn curved_wall_shimmy_follows_sphere_curvature_and_normals() {
        let mut world = PhysicsWorldState::new();
        // Large cylindrical/spherical tower at (0, 2, -5) of radius 5.0 -> front face at z = 0.0
        let tower_id = NodeId::new(1, 1).unwrap();
        world.add_body(PhysicsBody3D::new(
            tower_id,
            Vec3::new(0.0, 2.0, -5.0),
            Collider3D::Sphere { radius: 5.0 },
        ));

        let feel = ClimbFeelSpec::default();
        let mut climb = FreeClimbController::new(Vec3::new(0.0, 2.5, 0.5), feel);
        assert!(climb.try_grab(&world, Vec3::NEG_Z));
        assert_eq!(climb.state, ClimbState::BracedClimbing);

        // Shimmy right continuously for 0.8 seconds around the curved sphere face.
        let dt = 1.0 / 60.0;
        for _ in 0..48 {
            let res = climb.step(
                dt,
                &world,
                &ClimbInput {
                    move_right: 1.0,
                    ..Default::default()
                },
                -9.81,
            );
            assert_eq!(res, ClimbActionResult::Stepped);
        }

        // Climber moved substantially +X, curved inward toward -Z, and wall_normal rotated +X!
        assert!(
            climb.position.x > 1.2,
            "expected lateral shimmy +X, got {}",
            climb.position.x
        );
        assert!(
            climb.position.z < 0.4,
            "expected curvature wrap toward -Z, got {}",
            climb.position.z
        );
        assert!(
            climb.wall_normal.x > 0.2,
            "expected rotated normal +X, got {:?}",
            climb.wall_normal
        );

        // Standoff distance from sphere center (radius + standoff) should remain tight.
        let dist_from_center = (climb.position - Vec3::new(0.0, climb.position.y, -5.0)).length();
        assert!(
            (dist_from_center - (5.0 + feel.standoff_distance)).abs() < 0.25,
            "standoff drift on curve: {dist_from_center}"
        );
    }

    #[test]
    fn corner_wrap_outer_and_inner_90_degree_transitions() {
        // 1. Outer 90-degree corner on a rectangular column: x in [-1, 1], y in [0, 6], z in [-2, 0]
        let mut world = PhysicsWorldState::new();
        world.add_static_aabb(Vec3::new(-1.0, 0.0, -2.0), Vec3::new(1.0, 6.0, 0.0));

        let feel = ClimbFeelSpec {
            corner_wrap_duration_s: 0.1,
            ..ClimbFeelSpec::default()
        };
        let mut climb = FreeClimbController::new(Vec3::new(0.75, 2.5, 0.45), feel);
        assert!(climb.try_grab(&world, Vec3::NEG_Z));
        assert!((climb.wall_normal - Vec3::Z).length() < 1e-3);

        let dt = 1.0 / 60.0;
        let mut saw_outer_wrap = false;
        for _ in 0..30 {
            let res = climb.step(
                dt,
                &world,
                &ClimbInput {
                    move_right: 1.0,
                    ..Default::default()
                },
                -9.81,
            );
            if res == ClimbActionResult::WrappedCorner(CornerTransitionKind::Outer90) {
                saw_outer_wrap = true;
            }
        }
        assert!(saw_outer_wrap, "expected outer 90-degree corner wrap");
        assert!(
            (climb.wall_normal - Vec3::X).length() < 0.15,
            "expected wrapped wall_normal ~= +X, got {:?}",
            climb.wall_normal
        );

        // 2. Inner 90-degree concave corner: wall A (z in [-2, 0], x in [-4, 2]) + wall B (x in [2, 4], z in [0, 4])
        let mut inner_world = PhysicsWorldState::new();
        inner_world.add_static_aabb(Vec3::new(-4.0, 0.0, -2.0), Vec3::new(2.0, 6.0, 0.0));
        inner_world.add_static_aabb(Vec3::new(2.0, 0.0, 0.0), Vec3::new(4.0, 6.0, 4.0));

        let mut inner_climb = FreeClimbController::new(Vec3::new(1.4, 2.5, 0.45), feel);
        assert!(inner_climb.try_grab(&inner_world, Vec3::NEG_Z));
        let mut saw_inner_wrap = false;
        for _ in 0..30 {
            let res = inner_climb.step(
                dt,
                &inner_world,
                &ClimbInput {
                    move_right: 1.0,
                    ..Default::default()
                },
                -9.81,
            );
            if res == ClimbActionResult::WrappedCorner(CornerTransitionKind::Inner90) {
                saw_inner_wrap = true;
            }
        }
        assert!(saw_inner_wrap, "expected inner 90-degree corner wrap");
        assert!(
            (inner_climb.wall_normal - Vec3::NEG_X).length() < 0.15,
            "expected wrapped wall_normal ~= -X, got {:?}",
            inner_climb.wall_normal
        );
    }

    #[test]
    fn stamina_gated_climb_leap_and_ledge_top_out_mantle() {
        let mut world = PhysicsWorldState::new();
        // Climbable block of height 3.0m (y in [0, 3], z in [-2, 0])
        world.add_static_aabb(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 3.0, 0.0));

        let feel = ClimbFeelSpec::default();
        let mut climb = FreeClimbController::new(Vec3::new(0.0, 1.5, 0.45), feel);
        assert!(climb.try_grab(&world, Vec3::NEG_Z));

        // 1. Stamina gate refuses leap when stamina < cost
        climb.stamina = feel.leap_stamina_cost - 5.0;
        let denied = climb.trigger_climb_leap(0.0, 1.0);
        assert_eq!(denied, ClimbActionResult::InsufficientStamina);
        assert_eq!(climb.state, ClimbState::BracedClimbing);

        // 2. Leap succeeds when stamina >= cost and reaches near top ledge, then re-grabs
        climb.stamina = feel.max_stamina;
        let leaped = climb.trigger_climb_leap(0.0, 1.0);
        assert_eq!(leaped, ClimbActionResult::Leaped);
        assert!((climb.stamina - (feel.max_stamina - feel.leap_stamina_cost)).abs() < 1e-4);

        let dt = 1.0 / 60.0;
        for _ in 0..30 {
            climb.step(dt, &world, &ClimbInput::default(), -9.81);
            if climb.state == ClimbState::LedgeGrabbed {
                break;
            }
        }

        // Climb up near top ledge (y = 2.65) and trigger top-out mantle onto y = 3.0 + stand_half_height
        climb.position = Vec3::new(0.0, 2.65, 0.45);
        climb.state = ClimbState::BracedClimbing;
        let mantle_start = climb.step(
            dt,
            &world,
            &ClimbInput {
                move_up: 1.0,
                mantle_requested: true,
                ..Default::default()
            },
            -9.81,
        );
        assert_eq!(mantle_start, ClimbActionResult::Mantling);

        for _ in 0..30 {
            climb.step(dt, &world, &ClimbInput::default(), -9.81);
        }
        assert_eq!(climb.state, ClimbState::Grounded);
        assert!(
            (climb.position.y - (3.0 + feel.stand_half_height)).abs() < 0.05,
            "expected mantled onto top platform, got y={}",
            climb.position.y
        );
        assert!(
            climb.position.z < 0.0,
            "expected stepped onto ledge top (-Z), got z={}",
            climb.position.z
        );
    }

    #[test]
    fn grapple_pendulum_taut_constraint_winch_and_momentum_detach() {
        let feel = GrappleFeelSpec::default();
        let anchor = Vec3::new(0.0, 15.0, 0.0);
        let mut grapple = GrapplePendulumSolver::new(Vec3::new(-10.0, 15.0, 0.0), feel);
        assert!(grapple.attach(anchor));

        let dt = 1.0 / 60.0;
        // Swing downward through bottom of arc; rope must stay taut (dist <= rope_length)
        for _ in 0..75 {
            grapple.step(
                dt,
                &GrappleInput {
                    swing_pump_dir: Vec3::X,
                    reel_input: 0.0,
                    detach_requested: false,
                },
                Vec3::new(0.0, -9.81, 0.0),
            );
            if let GrappleState::Swinging {
                rope_length,
                current_distance,
                ..
            } = grapple.state
            {
                assert!(
                    current_distance <= rope_length + 1e-3,
                    "rope stretched past constraint: {current_distance} > {rope_length}"
                );
            }
        }

        // Engage reel-in winch and confirm rope shortens + player pulls closer/higher
        let rope_before = match grapple.state {
            GrappleState::Swinging { rope_length, .. } => rope_length,
            _ => panic!("expected Swinging"),
        };
        for _ in 0..20 {
            grapple.step(
                dt,
                &GrappleInput {
                    swing_pump_dir: Vec3::ZERO,
                    reel_input: 1.0,
                    detach_requested: false,
                },
                Vec3::new(0.0, -9.81, 0.0),
            );
        }
        let rope_after = match grapple.state {
            GrappleState::Swinging { rope_length, .. } => rope_length,
            _ => panic!("expected Swinging"),
        };
        assert!(rope_after < rope_before - 2.0, "expected winch reel-in");

        // Detach preserves high forward swing speed + upward launch boost
        let pre_detach_x = grapple.velocity.x;
        let launch_vel = grapple.detach();
        assert_eq!(grapple.state, GrappleState::Detached);
        assert!(launch_vel.x >= pre_detach_x);
    }

    #[test]
    fn swim_surface_tread_3d_dive_neutral_buoyancy_and_oxygen() {
        let water = WaterVolume {
            surface_y: 10.0,
            floor_y: -10.0,
            ..WaterVolume::default()
        };
        let feel = SwimFeelSpec::default();
        let mut swim = SwimController::new(Vec3::new(0.0, 9.5, 0.0), feel);

        let dt = 1.0 / 60.0;
        // 1. Surface tread settles cleanly around target surface trim depth with full oxygen regen.
        for _ in 0..60 {
            let out = swim.step(
                dt,
                &water,
                &SwimInput {
                    move_forward: 1.0,
                    ..Default::default()
                },
                -9.81,
            );
            assert_eq!(out.mode, SwimMode::SurfaceTread);
            assert!(!out.is_head_submerged);
        }
        assert!(swim.position.z < -1.0, "expected horizontal swim along -Z");

        // 2. Pitch downward and dive 3D underwater; oxygen drains while head is submerged.
        let initial_o2 = swim.oxygen;
        for _ in 0..90 {
            let out = swim.step(
                dt,
                &water,
                &SwimInput {
                    move_forward: 1.0,
                    pitch_rad: -0.75,
                    vertical_input: -0.5,
                    ..Default::default()
                },
                -9.81,
            );
            assert_eq!(out.mode, SwimMode::UnderwaterDive);
        }
        assert!(swim.position.y < 8.0, "expected dive depth below surface");
        assert!(
            swim.oxygen < initial_o2 - 1.0,
            "expected oxygen drain underwater"
        );

        // 3. Release controls underwater: allow residual dive momentum to damp, then verify
        // neutral buoyancy trim = 0.0 holds depth stably!
        for _ in 0..150 {
            swim.step(dt, &water, &SwimInput::default(), -9.81);
        }
        let settled_y = swim.position.y;
        for _ in 0..60 {
            swim.step(dt, &water, &SwimInput::default(), -9.81);
        }
        assert!(
            (swim.position.y - settled_y).abs() < 0.02,
            "expected neutral buoyancy hover, drifted from {settled_y} to {}",
            swim.position.y
        );

        // 4. Exhaust oxygen and confirm hypoxia telemetry triggers.
        swim.oxygen = 0.05;
        let out = swim.step(dt, &water, &SwimInput::default(), -9.81);
        let out2 = swim.step(dt, &water, &SwimInput::default(), -9.81);
        let out3 = swim.step(dt, &water, &SwimInput::default(), -9.81);
        let out4 = swim.step(dt, &water, &SwimInput::default(), -9.81);
        assert!(
            out.hypoxia_damage + out2.hypoxia_damage + out3.hypoxia_damage + out4.hypoxia_damage
                > 0.0
        );
    }

    #[test]
    fn parkour_climb_feel_knobs_round_trip() {
        let mut climb = ClimbFeelSpec::default();
        assert!(!climb.to_feel_spec_knobs().is_empty());
        assert!(climb.apply_knob("climb.leap_stamina_cost", 40.0));
        assert!((climb.leap_stamina_cost - 40.0).abs() < 1e-4);
        assert!(!climb.apply_knob("climb.unknown", 1.0));

        let mut grapple = GrappleFeelSpec::default();
        assert!(!grapple.to_feel_spec_knobs().is_empty());
        assert!(grapple.apply_knob("grapple.winch_speed", 22.0));
        assert!((grapple.winch_speed - 22.0).abs() < 1e-4);

        let mut swim = SwimFeelSpec::default();
        assert!(!swim.to_feel_spec_knobs().is_empty());
        assert!(swim.apply_knob("swim.buoyancy_trim", 0.5));
        assert!((swim.buoyancy_trim - 0.5).abs() < 1e-4);
    }

    #[test]
    fn pendulum_web_conserves_mechanical_energy_and_bounds_radius() {
        let mut tether = PendulumWebTether::new(WebTetherConfig {
            gravity_mps2: 9.81,
            substeps: 16,
            ..WebTetherConfig::default()
        });
        let anchor = Vec3::new(0.0, 30.0, 0.0);
        let mut pos = Vec3::new(20.0, 30.0, 0.0); // Horizontal release at L = 20m.
        let mut vel = Vec3::ZERO;
        tether.attach(pos, anchor);
        assert!((tether.rope_length - 20.0).abs() < 1e-4);

        let e0 = 0.5 * vel.length_squared() + tether.config.gravity_mps2 * pos.y;
        let input = WebTetherInput::default();
        let mut max_dist = 0.0_f32;
        for _ in 0..180 {
            let res = tether.step(&mut pos, &mut vel, &input, 1.0 / 60.0);
            max_dist = max_dist.max(res.distance_to_anchor);
            let e = 0.5 * vel.length_squared() + tether.config.gravity_mps2 * pos.y;
            assert!(
                e <= e0 + 0.35,
                "passive pendulum must not gain explosive energy: e={e}, e0={e0}"
            );
        }
        assert!(max_dist <= tether.rope_length + 1e-3);
    }

    #[test]
    fn pendulum_web_allows_slack_freefall_inside_rope_radius() {
        let mut tether = PendulumWebTether::default();
        let anchor = Vec3::new(0.0, 30.0, 0.0);
        let mut pos = Vec3::new(0.0, 10.0, 0.0);
        let mut vel = Vec3::new(0.0, 8.0, 0.0); // Moving upward toward anchor -> slack!
        tether.attach(pos, anchor);

        let res = tether.step(&mut pos, &mut vel, &WebTetherInput::default(), 1.0 / 60.0);
        assert!(!res.is_taut);
        assert_eq!(res.centripetal_tension_accel, 0.0);
        assert!(res.distance_to_anchor < tether.rope_length);
    }

    #[test]
    fn pendulum_web_raycast_attach_zip_and_release_loft() {
        let mut world = PhysicsWorldState::new();
        world.add_static_aabb(Vec3::new(15.0, 20.0, -2.0), Vec3::new(20.0, 40.0, 2.0));

        let mut tether = PendulumWebTether::default();
        let origin = Vec3::new(0.0, 10.0, 0.0);
        let aim = Vec3::new(15.0, 18.0, 0.0).normalize();
        let hit = tether.attach_with_raycast(origin, aim, &world);
        assert!(hit.is_some());
        assert_eq!(tether.state, WebTetherState::Swinging);

        let mut pos = origin;
        let mut vel = Vec3::new(18.0, 0.0, 0.0);
        let post_release = tether.release(pos, &mut vel, Vec3::new(1.0, 0.6, 0.0), true);
        assert_eq!(tether.state, WebTetherState::Detached);
        assert!(post_release.y > 4.0);

        let perch = Vec3::new(15.0, 25.0, 0.0);
        let zip_impulse = tether.point_launch_impulse(pos, perch, vel);
        assert_eq!(tether.state, WebTetherState::Zipping);
        assert!(zip_impulse.length() > 10.0);
        vel += zip_impulse;
        for _ in 0..30 {
            let res = tether.step(&mut pos, &mut vel, &WebTetherInput::default(), 1.0 / 60.0);
            if res.arrived_at_zip_target {
                break;
            }
        }
        assert_eq!(tether.state, WebTetherState::Detached);
    }

    #[test]
    fn pendulum_web_reel_in_shortens_rope_and_pumps_speed() {
        let mut tether = PendulumWebTether::default();
        let anchor = Vec3::new(0.0, 40.0, 0.0);
        let mut pos = Vec3::new(25.0, 30.0, 0.0);
        let mut vel = Vec3::new(0.0, -4.0, 0.0);
        tether.attach(pos, anchor);
        let initial_len = tether.rope_length;

        let input = WebTetherInput {
            pump: 1.0,
            reel: 1.0,
            steer_dir: Vec3::ZERO,
            aim_dir: Vec3::X,
        };
        for _ in 0..45 {
            tether.step(&mut pos, &mut vel, &input, 1.0 / 60.0);
        }
        assert!(tether.rope_length < initial_len);
        assert!(vel.length() > 10.0);
    }
}
