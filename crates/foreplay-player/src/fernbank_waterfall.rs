// SPDX-License-Identifier: MPL-2.0
//! Fernbank Mountain Waterfall, Flood-Surge Cascade & Wingsuit Cliff Module (`MPL-2.0`).
//!
//! Self-contained, zero-dependency procedural geometry, ballistic trajectory, flood-pulse state,
//! and plunging mist/spray particle emitter for the Fernbank coastal mountain cliff overlook.
//! Designed to drop cleanly into `foreplay-player` (`fernbank_vfx_pass` + `hyper_draw.rs`) while
//! compiling standalone with zero warnings.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Default gravitational acceleration in `m/s²`.
pub const DEFAULT_GRAVITY_MPS2: f32 = 9.81;

/// Default downward camera pitch in radians on the cliff overlook (`-0.22 rad`, ~`-12.6°`).
pub const DEFAULT_OVERLOOK_PITCH_RAD: f32 = -0.22;

// ============================================================================
// 1. Small Internal Vec3 Helpers (Zero External Dependencies)
// ============================================================================

#[inline]
fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_len(a: [f32; 3]) -> f32 {
    v3_dot(a, a).sqrt()
}

#[inline]
fn v3_normalize(a: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = v3_len(a);
    if len > 1e-6 && len.is_finite() {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        fallback
    }
}

#[inline]
fn v3_is_finite(a: [f32; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn det_hash01(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

// ============================================================================
// 2. Wingsuit Launch Transform & Cliff Overlook Site
// ============================================================================

/// Player launch pose perched just above the waterfall cliff lip, facing out over the
/// cascade and coastal ocean bay for immediate wingsuit glide takeoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WingsuitLaunchTransform {
    /// World-space launch position (meters, Y-up).
    pub position: [f32; 3],
    /// Unit forward vector pointing out over the waterfall drop and ocean bay.
    pub forward: [f32; 3],
    /// Unit right vector perpendicular to `forward` and `up`.
    pub right: [f32; 3],
    /// Unit up vector completing the right-handed orthonormal basis.
    pub up: [f32; 3],
    /// Heading yaw in radians (`atan2(forward.x, -forward.z)` matching `Expedition::forward()`).
    pub yaw_rad: f32,
    /// Slight downward pitch in radians (`< 0.0`) clearing the cliff lip into the glide dive.
    pub pitch_rad: f32,
}

/// Scenic coastal mountain waterfall cliff overlook and plunge pool definition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterfallCliffSite {
    /// World-space coordinates of the cliff spillway lip center (`[x, y, z]` in meters, Y-up).
    pub cliff_lip_pos: [f32; 3],
    /// World-space coordinates of the plunge pool impact center (`[x, y, z]` in meters, Y-up).
    pub plunge_pool_pos: [f32; 3],
    /// Vertical drop height from cliff lip to plunge pool water surface in meters.
    pub drop_height_m: f32,
    /// Base horizontal width of the waterfall sheet at the cliff lip in meters.
    pub cascade_width_m: f32,
    /// Horizontal unit direction pointing outward over the waterfall lip toward the bay.
    pub outward_dir: [f32; 3],
    /// Base horizontal exit speed of water cresting the cliff lip in `m/s`.
    pub lip_exit_speed_mps: f32,
    /// Gravitational acceleration in `m/s²` (default `9.81`).
    pub gravity_mps2: f32,
}

impl Default for WaterfallCliffSite {
    fn default() -> Self {
        Self::fernbank_coastal_overlook()
    }
}

impl WaterfallCliffSite {
    /// Default scenic Fernbank coastal mountain overlook (34 m drop into a turquoise plunge pool
    /// overlooking the coastal bay).
    #[must_use]
    pub fn fernbank_coastal_overlook() -> Self {
        Self::new([142.0, 36.5, -88.0], [0.58, 0.0, 0.8146], 34.0, 8.5, 4.4)
    }

    /// Construct a validated waterfall cliff site from lip position, outward bay direction,
    /// vertical drop height, base cascade width, and base lip exit velocity.
    #[must_use]
    pub fn new(
        cliff_lip_pos: [f32; 3],
        outward_dir_xz: [f32; 3],
        drop_height_m: f32,
        cascade_width_m: f32,
        lip_exit_speed_mps: f32,
    ) -> Self {
        let drop_h = drop_height_m.max(1.0);
        let width = cascade_width_m.max(0.5);
        let exit_v = lip_exit_speed_mps.clamp(0.5, 25.0);
        let outward_dir =
            v3_normalize([outward_dir_xz[0], 0.0, outward_dir_xz[2]], [0.0, 0.0, 1.0]);
        let g = DEFAULT_GRAVITY_MPS2;
        let fall_t = (2.0 * drop_h / g).sqrt();
        let horiz_throw = exit_v * fall_t;
        let plunge_pool_pos = [
            cliff_lip_pos[0] + outward_dir[0] * horiz_throw,
            cliff_lip_pos[1] - drop_h,
            cliff_lip_pos[2] + outward_dir[2] * horiz_throw,
        ];
        Self {
            cliff_lip_pos,
            plunge_pool_pos,
            drop_height_m: drop_h,
            cascade_width_m: width,
            outward_dir,
            lip_exit_speed_mps: exit_v,
            gravity_mps2: g,
        }
    }

    /// Horizontal right vector along the cliff rim (`cross(up, outward_dir)`).
    #[inline]
    #[must_use]
    pub fn lateral_right(&self) -> [f32; 3] {
        v3_normalize(v3_cross([0.0, 1.0, 0.0], self.outward_dir), [1.0, 0.0, 0.0])
    }

    /// Total free-fall duration `t_fall = sqrt(2 * H / g)` in seconds.
    #[inline]
    #[must_use]
    pub fn fall_duration_s(&self) -> f32 {
        (2.0 * self.drop_height_m.max(0.1) / self.gravity_mps2.max(0.1)).sqrt()
    }

    /// Evaluate the exact ballistic free-fall trajectory
    /// `y(t) = y0 - 0.5 * g * t^2`, `xz(t) = xz0 + outward_dir * v_exit * t`
    /// at normalized fall parameter `t_norm in [0.0, 1.0]` with lateral offset `lateral_m`.
    #[must_use]
    pub fn ballistic_point(&self, t_norm: f32, lateral_m: f32, exit_speed_scale: f32) -> [f32; 3] {
        let u = t_norm.clamp(0.0, 1.0);
        let t = u * self.fall_duration_s();
        let v_exit = self.lip_exit_speed_mps * exit_speed_scale.max(0.2);
        let right = self.lateral_right();
        let horiz_dist = v_exit * t;
        let drop_y = 0.5 * self.gravity_mps2 * t * t;
        [
            self.cliff_lip_pos[0] + self.outward_dir[0] * horiz_dist + right[0] * lateral_m,
            self.cliff_lip_pos[1] - drop_y,
            self.cliff_lip_pos[2] + self.outward_dir[2] * horiz_dist + right[2] * lateral_m,
        ]
    }

    /// Evaluate the ballistic tangent velocity vector `[vx, vy, vz]` in `m/s` at `t_norm in [0.0, 1.0]`.
    #[must_use]
    pub fn ballistic_velocity(&self, t_norm: f32, exit_speed_scale: f32) -> [f32; 3] {
        let u = t_norm.clamp(0.0, 1.0);
        let t = u * self.fall_duration_s();
        let v_exit = self.lip_exit_speed_mps * exit_speed_scale.max(0.2);
        [
            self.outward_dir[0] * v_exit,
            -self.gravity_mps2 * t,
            self.outward_dir[2] * v_exit,
        ]
    }

    /// Compute the scenic wingsuit takeoff transform positioned just above and slightly
    /// forward of the cliff lip, facing directly out over the waterfall cascade and ocean bay.
    #[must_use]
    pub fn wingsuit_launch_transform(&self) -> WingsuitLaunchTransform {
        // Place player on the side overlook rim clear of the main water jet, 2.2 m above the lip
        // and 1.2 m forward so jumping immediately clears the rock face.
        let right = self.lateral_right();
        let side_offset = self.cascade_width_m * 0.5 + 1.8;
        let position = [
            self.cliff_lip_pos[0] + self.outward_dir[0] * 1.2 + right[0] * side_offset,
            self.cliff_lip_pos[1] + 2.2,
            self.cliff_lip_pos[2] + self.outward_dir[2] * 1.2 + right[2] * side_offset,
        ];

        // Aim gently downward (-12 degrees) out over the plunge pool and coastal bay.
        let pitch_rad = -12.0_f32.to_radians();
        let cos_p = pitch_rad.cos();
        let sin_p = pitch_rad.sin();
        let forward = v3_normalize(
            [
                self.outward_dir[0] * cos_p,
                sin_p,
                self.outward_dir[2] * cos_p,
            ],
            [0.0, -0.2, 1.0],
        );
        let right_basis = v3_normalize(v3_cross([0.0, 1.0, 0.0], forward), [1.0, 0.0, 0.0]);
        let up_basis = v3_normalize(v3_cross(forward, right_basis), [0.0, 1.0, 0.0]);
        let yaw_rad = forward[0].atan2(-forward[2]);

        WingsuitLaunchTransform {
            position,
            forward,
            right: right_basis,
            up: up_basis,
            yaw_rad,
            pitch_rad,
        }
    }

    /// Transform a local gorge-space coordinate `(u_lateral, y_world, w_outward)` anchored at
    /// `self.cliff_lip_pos` into world-space `[x, y, z]`.
    #[inline]
    #[must_use]
    fn local_to_world(&self, u_lateral: f32, y_world: f32, w_outward: f32) -> [f32; 3] {
        let right = self.lateral_right();
        [
            self.cliff_lip_pos[0] + right[0] * u_lateral + self.outward_dir[0] * w_outward,
            y_world,
            self.cliff_lip_pos[2] + right[2] * u_lateral + self.outward_dir[2] * w_outward,
        ]
    }

    /// Project a world-space `(x, z)` coordinate into local gorge coordinates `(u_lateral, w_outward)`
    /// relative to `self.cliff_lip_pos`.
    #[inline]
    #[must_use]
    fn world_xz_to_local(&self, x: f32, z: f32) -> (f32, f32) {
        let right = self.lateral_right();
        let dx = x - self.cliff_lip_pos[0];
        let dz = z - self.cliff_lip_pos[2];
        let u = dx * right[0] + dz * right[2];
        let w = dx * self.outward_dir[0] + dz * self.outward_dir[2];
        (u, w)
    }

    /// Solid standing position on the FluxFluid-modeled basalt cliff overlook platform, a few
    /// meters back from the waterfall lip (`[143.0, 36.0, -98.0]` for the Fernbank overlook).
    #[must_use]
    pub fn overlook_stand_pos(&self) -> [f32; 3] {
        let u_stand = self.cascade_width_m * 0.5 + 2.364_689;
        let w_stand = -7.566_101;
        let y_stand = self.cliff_lip_pos[1] - 0.5;
        self.local_to_world(u_stand, y_stand, w_stand)
    }

    /// Engine camera `(yaw_rad, pitch_rad)` on the cliff overlook looking straight at the roaring
    /// waterfall cascade, lip spillway, and turquoise plunge pool below.
    ///
    /// Uses the `Expedition::forward()` / `horizontal_forward()` convention:
    /// `forward = [yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos()]`.
    #[must_use]
    pub fn overlook_view_yaw_pitch(&self) -> (f32, f32) {
        let stand = self.overlook_stand_pos();
        let cascade_focus = self.ballistic_point(0.45, 0.0, 1.0);
        let dx = cascade_focus[0] - stand[0];
        let dz = cascade_focus[2] - stand[2];
        let yaw_rad = dx.atan2(-dz);
        (yaw_rad, DEFAULT_OVERLOOK_PITCH_RAD)
    }

    /// Normalized 3D camera view direction from `overlook_stand_pos()` toward the waterfall cascade
    /// and plunge lagoon.
    #[must_use]
    pub fn overlook_view_direction(&self) -> [f32; 3] {
        let (yaw_rad, pitch_rad) = self.overlook_view_yaw_pitch();
        let (sin_p, cos_p) = pitch_rad.sin_cos();
        let (sin_y, cos_y) = yaw_rad.sin_cos();
        v3_normalize([sin_y * cos_p, sin_p, -cos_y * cos_p], self.outward_dir)
    }

    /// Build the complete FluxFluid-modeled [`WaterfallGorgeGeometry`] anchored to this site.
    #[must_use]
    pub fn gorge_geometry(&self) -> WaterfallGorgeGeometry {
        WaterfallGorgeGeometry::from_site(self)
    }

    /// Export all world-space basalt gorge walls, viewing overlook platform, stone parapet,
    /// approach ramp, river spillway channel, tiered waterfall rock ledges, and plunge-pool
    /// lagoon/boulder props ready for `fernbank_world_props.rs`.
    #[must_use]
    pub fn gorge_prop_boxes(&self) -> Vec<GorgePropBox> {
        WaterfallGorgeGeometry::from_site(self).prop_boxes
    }

    /// Exact analytical floor height `Some(y)` over the basalt cliff overlook platform, outer rim
    /// launch spur, approach trail ramp, and river spillway channel bed; returns `None` out over
    /// the open 34 m waterfall drop or outside the gorge footprint.
    #[must_use]
    pub fn cliff_floor_height_at(&self, x: f32, z: f32) -> Option<f32> {
        if !x.is_finite() || !z.is_finite() {
            return None;
        }
        let (u, w) = self.world_xz_to_local(x, z);
        let half_w = self.cascade_width_m * 0.5;
        let overlook_y = self.cliff_lip_pos[1] - 0.5;
        let spillway_lip_y = self.cliff_lip_pos[1] - 0.35;

        let mut best: Option<f32> = None;
        let mut consider = |h: f32| {
            best = Some(match best {
                Some(prev) => prev.max(h),
                None => h,
            });
        };

        // 1. Main basalt cliff overlook platform under `overlook_stand_pos()`.
        if u >= half_w + 0.45 && u <= half_w + 6.20 && w >= -13.50 && w <= -6.75 {
            consider(overlook_y);
        }

        // 2. Outer rim basalt spur extending forward toward the cliff launch edge.
        if u >= half_w + 3.15 && u <= half_w + 6.20 && w > -6.75 && w <= -0.30 {
            consider(overlook_y);
        }

        // 3. Approach trail ramp sloping smoothly from mountain trail (-22.5 m) up to overlook (-13.5 m).
        if u >= half_w + 0.95 && u <= half_w + 5.55 && w >= -22.50 && w < -13.50 {
            let t = ((w + 22.50) / 9.0).clamp(0.0, 1.0);
            consider((overlook_y - 2.4) + 2.4 * t);
        }

        // 4. River spillway channel bed feeding the waterfall cliff lip.
        if u.abs() <= half_w + 0.50 && w >= -26.00 && w <= 0.15 {
            let h = if w >= -2.0 {
                spillway_lip_y
            } else {
                let t = ((-2.0 - w) / 24.0).clamp(0.0, 1.0);
                spillway_lip_y + 1.0 * t
            };
            consider(h);
        }

        best
    }
}

// ============================================================================
// 3. Mountain Flood Pulse State (Live Surge Trigger)
// ============================================================================

/// Live player-triggerable "Mountain Flood Surge" state machine.
///
/// Drives a surge wave racing down the cliff channel into a raging waterfall cascade and an
/// expanding aerated foam ring in the plunge pool below.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloodPulseState {
    /// Whether a flood surge pulse is currently active.
    pub active: bool,
    /// Time elapsed since the surge was triggered in seconds.
    pub elapsed_s: f32,
    /// Total duration of the flood surge event in seconds.
    pub duration_s: f32,
    /// Base dry-weather river discharge in `m³/s`.
    pub base_discharge_m3_s: f32,
    /// Peak discharge multiplier during flood surge crest (e.g., `4.5x`).
    pub peak_discharge_multiplier: f32,
    /// Base plunge pool foam ring radius in meters.
    pub base_foam_ring_radius_m: f32,
    /// Current plunge pool foam ring radius in meters (expands during surge, decays smoothly).
    pub plunge_foam_ring_radius_m: f32,
}

impl Default for FloodPulseState {
    fn default() -> Self {
        Self {
            active: false,
            elapsed_s: 0.0,
            duration_s: 16.0,
            base_discharge_m3_s: 12.0,
            peak_discharge_multiplier: 4.5,
            base_foam_ring_radius_m: 6.5,
            plunge_foam_ring_radius_m: 6.5,
        }
    }
}

impl FloodPulseState {
    /// Trigger a live mountain flood surge from `t = 0`.
    pub fn trigger(&mut self) {
        self.active = true;
        self.elapsed_s = 0.0;
    }

    /// Advance the flood surge timer by `dt_s` seconds and update the plunge-pool foam ring.
    pub fn update(&mut self, dt_s: f32) {
        let dt = dt_s.max(0.0);
        if self.active {
            self.elapsed_s += dt;
            if self.elapsed_s >= self.duration_s {
                self.active = false;
                self.elapsed_s = self.duration_s;
            }
        }
        let intensity = self.surge_intensity();
        let target_radius = self.base_foam_ring_radius_m * (1.0 + 1.65 * intensity);
        let blend = 1.0 - (-dt * 1.8).exp();
        self.plunge_foam_ring_radius_m += (target_radius - self.plunge_foam_ring_radius_m) * blend;
    }

    /// Smooth C¹ flood surge intensity in `[0.0, 1.0]`.
    #[must_use]
    pub fn surge_intensity(&self) -> f32 {
        if !self.active || self.duration_s <= 0.0 {
            return 0.0;
        }
        let u = (self.elapsed_s / self.duration_s).clamp(0.0, 1.0);
        let rise = smoothstep(0.0, 0.18, u);
        let fall = 1.0 - smoothstep(0.45, 1.0, u);
        (rise * fall).clamp(0.0, 1.0)
    }

    /// Instantaneous waterfall discharge in `m³/s`.
    #[must_use]
    pub fn current_discharge_m3_s(&self) -> f32 {
        let mul = 1.0 + (self.peak_discharge_multiplier.max(1.0) - 1.0) * self.surge_intensity();
        self.base_discharge_m3_s.max(0.1) * mul
    }

    /// Cascade horizontal width multiplier (`1.0` at rest, up to `1.55x` during peak flood).
    #[inline]
    #[must_use]
    pub fn cascade_width_scale(&self) -> f32 {
        1.0 + 0.55 * self.surge_intensity()
    }

    /// Lip horizontal exit velocity multiplier (`1.0` at rest, up to `1.65x` during peak flood,
    /// throwing the waterfall arc visibly further out from the cliff face).
    #[inline]
    #[must_use]
    pub fn exit_speed_scale(&self) -> f32 {
        1.0 + 0.65 * self.surge_intensity()
    }

    /// Current expanding plunge-pool foam ring radius in meters.
    #[inline]
    #[must_use]
    pub fn foam_ring_radius_m(&self) -> f32 {
        self.plunge_foam_ring_radius_m
    }
}

// ============================================================================
// 4. Waterfall Cascade Mesh, Tiered Rock-Ledge Splashes & Particle Emitter
// ============================================================================

/// Single vertex of the ballistic waterfall ribbon or rock-ledge splash sheet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterfallVertex {
    /// World-space vertex position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Flowing texture coordinates `[u, v]` (`u in [0, 1]` across width, `v in [0, 1]` lip -> plunge).
    pub uv: [f32; 2],
    /// Aerated whitewater foam intensity in `[0.0, 1.0]` (increases down the drop & on edges).
    pub foam_weight: f32,
}

/// Tiered rock-ledge splash sheet positioned partway down the cliff face where falling water
/// shatters off protruding basalt ledges.
#[derive(Clone, Debug, PartialEq)]
pub struct RockLedgeSplash {
    /// Normalized drop height fraction `t_norm in (0.0, 1.0)` along the waterfall fall.
    pub drop_fraction: f32,
    /// World-space center of the ledge impact zone.
    pub center_pos: [f32; 3],
    /// Splash sheet vertices.
    pub vertices: Vec<WaterfallVertex>,
    /// Triangle index list into `vertices`.
    pub indices: Vec<u32>,
}

/// Ready-to-render plunging mist, spray droplet, or plunge-pool foam particle
/// compatible with `fernbank_vfx_pass` and `hyper_draw.rs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterfallParticle {
    /// World-space particle position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// World-space particle velocity `[vx, vy, vz]` in `m/s`.
    pub velocity: [f32; 3],
    /// Billboard diameter in meters.
    pub size_m: f32,
    /// Opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Linear RGBA spray/mist tint (bright aerated foam to cool turquoise plunge mist).
    pub tint_rgba: [f32; 4],
    /// Normalized particle age in `[0.0, 1.0]`.
    pub age_norm: f32,
}

/// Procedural ballistic waterfall ribbon mesh + tiered rock-ledge splash sheets + emitter anchors.
#[derive(Clone, Debug, PartialEq)]
pub struct WaterfallCascadeMesh {
    /// Primary curved ballistic waterfall ribbon vertices.
    pub vertices: Vec<WaterfallVertex>,
    /// Primary ribbon triangle indices (`3 * triangles`).
    pub indices: Vec<u32>,
    /// Tiered rock-ledge splash sheets along the cliff face.
    pub ledge_splashes: Vec<RockLedgeSplash>,
    /// Plunge-pool mist & foam emitter anchor points around the impact zone.
    pub plunge_emitters: Vec<[f32; 3]>,
}

impl WaterfallCascadeMesh {
    /// Generate the ballistic waterfall ribbon mesh (`y = y0 - 0.5 * g * t^2`), tiered rock-ledge
    /// splash sheets, and plunge-pool mist emitter anchors for the current [`FloodPulseState`].
    #[must_use]
    pub fn generate(
        site: &WaterfallCliffSite,
        flood: &FloodPulseState,
        segments_y: usize,
        segments_x: usize,
    ) -> Self {
        let seg_y = segments_y.max(4);
        let seg_x = segments_x.max(2);
        let rows = seg_y + 1;
        let cols = seg_x + 1;

        let width_scale = flood.cascade_width_scale();
        let exit_scale = flood.exit_speed_scale();
        let surge = flood.surge_intensity();
        let base_half_w = 0.5 * site.cascade_width_m * width_scale;
        let right = site.lateral_right();

        let mut vertices = Vec::with_capacity(rows * cols);
        for iy in 0..rows {
            let v = (iy as f32) / (seg_y as f32);
            // Water sheet fans out slightly as air drag aerates the curtain toward the plunge pool.
            let spread = 1.0 + 0.24 * v * v + 0.12 * surge * v;
            let row_half_w = base_half_w * spread;

            // Compute tangent along the ballistic fall for smooth analytical outward normals.
            let vel = site.ballistic_velocity(v, exit_scale);
            let down_tan = v3_normalize(vel, [0.0, -1.0, 0.0]);
            // Outward normal is perpendicular to both lateral `right` and `down_tan`.
            let base_normal = v3_normalize(v3_cross(down_tan, right), site.outward_dir);

            for ix in 0..cols {
                let u = (ix as f32) / (seg_x as f32);
                let s = u * 2.0 - 1.0; // [-1, 1]
                let lateral = s * row_half_w;
                let mut pos = site.ballistic_point(v, lateral, exit_scale);
                // Subtle natural convex pillowing at the center of the water curtain.
                let crown = (1.0 - s * s) * (0.28 + 0.22 * surge) * (0.35 + 0.65 * v);
                pos = v3_add(pos, v3_scale(site.outward_dir, crown));

                // Tilt edge normals slightly outward for soft specular wrap on the waterfall sheet.
                let edge_tilt = v3_scale(right, s * 0.22);
                let normal = v3_normalize(v3_add(base_normal, edge_tilt), site.outward_dir);

                let edge_aeration = s.abs().powf(1.6) * 0.45;
                let drop_aeration = smoothstep(0.08, 0.85, v) * 0.65;
                let foam_weight =
                    (0.18 + edge_aeration + drop_aeration + 0.25 * surge).clamp(0.0, 1.0);

                vertices.push(WaterfallVertex {
                    position: pos,
                    normal,
                    uv: [u, v],
                    foam_weight,
                });
            }
        }

        let mut indices = Vec::with_capacity(seg_y * seg_x * 6);
        for iy in 0..seg_y {
            for ix in 0..seg_x {
                let i0 = (iy * cols + ix) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + (cols as u32);
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        // Generate 2 tiered rock-ledge splash sheets at 38% and 71% of the cliff drop.
        let ledge_fractions = [0.38_f32, 0.71_f32];
        let mut ledge_splashes = Vec::with_capacity(ledge_fractions.len());
        for (tier_idx, &frac) in ledge_fractions.iter().enumerate() {
            let lateral_shift = if tier_idx == 0 { -0.22 } else { 0.24 } * base_half_w;
            let center = site.ballistic_point(frac, lateral_shift, exit_scale);
            let sheet_half_w = base_half_w * (0.48 + 0.14 * surge);
            let sheet_drop = site.drop_height_m * 0.16;
            let sheet_throw = 1.6 + 1.1 * surge;

            let l_cols = 5_usize;
            let l_rows = 4_usize;
            let mut l_verts = Vec::with_capacity(l_rows * l_cols);
            for ry in 0..l_rows {
                let tv = (ry as f32) / ((l_rows - 1) as f32);
                for rx in 0..l_cols {
                    let tu = (rx as f32) / ((l_cols - 1) as f32);
                    let ls = tu * 2.0 - 1.0;
                    // Fan outward from the rock ledge impact point in a parabolic spray arc.
                    let fan_lat = ls * sheet_half_w * (0.65 + 0.55 * tv);
                    let fan_out = sheet_throw * tv * (1.0 - 0.25 * ls * ls);
                    let fan_y = -sheet_drop * (tv * tv);
                    let p = [
                        center[0] + right[0] * fan_lat + site.outward_dir[0] * fan_out,
                        center[1] + fan_y,
                        center[2] + right[2] * fan_lat + site.outward_dir[2] * fan_out,
                    ];
                    let n = v3_normalize(
                        v3_add(
                            v3_scale(site.outward_dir, 0.85),
                            v3_add(v3_scale(right, ls * 0.35), [0.0, 0.35 * (1.0 - tv), 0.0]),
                        ),
                        site.outward_dir,
                    );
                    l_verts.push(WaterfallVertex {
                        position: p,
                        normal: n,
                        uv: [tu, tv],
                        foam_weight: (0.62 + 0.30 * tv + 0.12 * surge).clamp(0.0, 1.0),
                    });
                }
            }
            let mut l_indices = Vec::with_capacity((l_rows - 1) * (l_cols - 1) * 6);
            for ry in 0..(l_rows - 1) {
                for rx in 0..(l_cols - 1) {
                    let i0 = (ry * l_cols + rx) as u32;
                    let i1 = i0 + 1;
                    let i2 = i0 + (l_cols as u32);
                    let i3 = i2 + 1;
                    l_indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                }
            }
            ledge_splashes.push(RockLedgeSplash {
                drop_fraction: frac,
                center_pos: center,
                vertices: l_verts,
                indices: l_indices,
            });
        }

        // Plunge-pool mist & expanding foam-ring emitter points around the current impact zone.
        let impact_center = site.ballistic_point(1.0, 0.0, exit_scale);
        let ring_r = flood.foam_ring_radius_m().max(1.5);
        let ring_points = 12_usize;
        let mut plunge_emitters = Vec::with_capacity(ring_points + 1);
        plunge_emitters.push(impact_center);
        for i in 0..ring_points {
            let theta = (i as f32 / ring_points as f32) * TAU;
            let cx = theta.cos() * ring_r;
            let cz = theta.sin() * ring_r;
            plunge_emitters.push([
                impact_center[0] + right[0] * cx + site.outward_dir[0] * cz,
                impact_center[1] + 0.25,
                impact_center[2] + right[2] * cx + site.outward_dir[2] * cz,
            ]);
        }

        Self {
            vertices,
            indices,
            ledge_splashes,
            plunge_emitters,
        }
    }

    /// Emit plunging mist, rock-ledge shatter spray, and expanding plunge-pool foam particles
    /// ready to plug directly into `fernbank_vfx_pass` and `hyper_draw.rs`.
    #[must_use]
    pub fn emit_waterfall_particles(
        &self,
        site: &WaterfallCliffSite,
        flood: &FloodPulseState,
        time_s: f32,
        budget: usize,
    ) -> Vec<WaterfallParticle> {
        if budget == 0 {
            return Vec::new();
        }
        let surge = flood.surge_intensity();
        let exit_scale = flood.exit_speed_scale();
        let ring_r = flood.foam_ring_radius_m().max(1.5);
        let right = site.lateral_right();
        let impact_center = site.ballistic_point(1.0, 0.0, exit_scale);

        // Scale active emission count with flood surge while strictly honoring `budget`.
        let active_count = ((budget as f32) * (0.55 + 0.45 * surge)).round() as usize;
        let count = active_count.clamp(1, budget);
        let mut particles = Vec::with_capacity(count);

        for i in 0..count {
            let seed = (i as u32).wrapping_mul(1664525).wrapping_add(1013904223);
            let r0 = det_hash01(seed);
            let r1 = det_hash01(seed ^ 0x51F2_39A1);
            let r2 = det_hash01(seed ^ 0xA3C5_9E17);
            let r3 = det_hash01(seed ^ 0x2B7E_1516);

            let cycle_s = 1.6 + 1.8 * r0;
            let age_norm = ((time_s / cycle_s) + r1).fract();
            let fade_in = smoothstep(0.0, 0.14, age_norm);
            let fade_out = 1.0 - smoothstep(0.62, 1.0, age_norm);
            let life_alpha = (fade_in * fade_out).clamp(0.0, 1.0);

            if i % 5 == 0 && !self.ledge_splashes.is_empty() {
                // Tiered rock-ledge shatter spray droplets.
                let ledge = &self.ledge_splashes[(i / 5) % self.ledge_splashes.len()];
                let spread = (r2 - 0.5) * site.cascade_width_m * 0.65;
                let speed = (3.5 + 3.0 * r3) * (1.0 + 0.65 * surge);
                let vel = [
                    site.outward_dir[0] * speed + right[0] * (r2 - 0.5) * 3.0,
                    1.2 + 1.8 * r0 - 6.5 * age_norm,
                    site.outward_dir[2] * speed + right[2] * (r2 - 0.5) * 3.0,
                ];
                let pos = [
                    ledge.center_pos[0] + right[0] * spread + vel[0] * age_norm * 0.55,
                    ledge.center_pos[1] + vel[1] * age_norm * 0.45,
                    ledge.center_pos[2] + right[2] * spread + vel[2] * age_norm * 0.55,
                ];
                particles.push(WaterfallParticle {
                    position: pos,
                    velocity: vel,
                    size_m: (0.45 + 0.75 * age_norm) * (1.0 + 0.35 * surge),
                    alpha: life_alpha * (0.42 + 0.28 * surge),
                    tint_rgba: [0.92, 0.97, 0.98, 1.0],
                    age_norm,
                });
            } else if i % 3 == 0 {
                // Rising billowing plunge-pool mist plume.
                let angle = r2 * TAU;
                let rad = (0.15 + 0.85 * r3.sqrt()) * ring_r * (0.5 + 0.65 * age_norm);
                let dir_x = right[0] * angle.cos() + site.outward_dir[0] * angle.sin();
                let dir_z = right[2] * angle.cos() + site.outward_dir[2] * angle.sin();
                let radial_v = (2.2 + 2.8 * r0) * (1.0 + 0.85 * surge);
                let lift_v = (1.6 + 2.4 * r1) * (1.0 + 0.75 * surge);
                let pos = [
                    impact_center[0] + dir_x * rad,
                    impact_center[1] + 0.4 + lift_v * age_norm * 1.4,
                    impact_center[2] + dir_z * rad,
                ];
                particles.push(WaterfallParticle {
                    position: pos,
                    velocity: [
                        dir_x * radial_v,
                        lift_v * (1.0 - 0.4 * age_norm),
                        dir_z * radial_v,
                    ],
                    size_m: (1.6 + 3.4 * age_norm) * (1.0 + 0.45 * surge),
                    alpha: life_alpha * (0.30 + 0.25 * surge),
                    tint_rgba: [0.84, 0.95, 0.96, 1.0],
                    age_norm,
                });
            } else {
                // Expanding aerated plunge-pool foam ring & ballistic splash spray.
                let angle = r2 * TAU;
                let radial_dir = [
                    right[0] * angle.cos() + site.outward_dir[0] * angle.sin(),
                    0.0,
                    right[2] * angle.cos() + site.outward_dir[2] * angle.sin(),
                ];
                let ring_dist = ring_r * (0.35 + 0.75 * age_norm);
                let speed = (3.0 + 3.2 * r3) * (1.0 + 0.75 * surge);
                let pos = [
                    impact_center[0] + radial_dir[0] * ring_dist,
                    impact_center[1] + 0.12 + (1.0 - age_norm) * 0.45 * r0,
                    impact_center[2] + radial_dir[2] * ring_dist,
                ];
                particles.push(WaterfallParticle {
                    position: pos,
                    velocity: [
                        radial_dir[0] * speed,
                        0.45 * (1.0 - age_norm),
                        radial_dir[2] * speed,
                    ],
                    size_m: (0.75 + 1.45 * age_norm) * (1.0 + 0.40 * surge),
                    alpha: life_alpha * (0.55 + 0.30 * surge),
                    tint_rgba: [0.95, 0.99, 0.99, 1.0],
                    age_norm,
                });
            }
        }

        particles
    }
}

/// Angle helper verifying the launch pitch is strictly between straight down and level.
#[inline]
#[must_use]
pub fn is_valid_glide_pitch(pitch_rad: f32) -> bool {
    pitch_rad.is_finite() && pitch_rad < 0.0 && pitch_rad > -FRAC_PI_2
}

// ============================================================================
// 5. FluxFluid-Modeled Cliff Gorge & Viewing Platform Geometry
// ============================================================================

/// Semantic category for FluxFluid-modeled basalt waterfall gorge & overlook geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GorgePropKind {
    /// Solid basalt cliff overlook deck and outer launch rim spur.
    OverlookPlatform,
    /// Carved basalt stone viewing parapet walls, corner piers, and low safety curb.
    StoneParapet,
    /// Sloped basalt approach trail ramp ascending from the ridge path to the overlook.
    ApproachRamp,
    /// Towering columnar basalt gorge flank walls and wet backing cliff face.
    GorgeCliffWall,
    /// Wet basalt riverbed channel feeding water into the waterfall spillway lip.
    SpillwayBed,
    /// Flowing turquoise-jade river water sheet cresting the cliff lip.
    SpillwayWater,
    /// Protruding wet basalt rock ledges shattering the falling waterfall curtain.
    RockLedge,
    /// Glowing turquoise plunge-pool lagoon surface at the base of the cascade.
    PlungeLagoon,
    /// Wet volcanic basalt boulders ringing the plunge lagoon basin.
    PlungeBoulder,
}

/// World-space oriented box or wedge ramp descriptor ready for `fernbank_world_props.rs`
/// (`push_box` / `push_ramp`) GPU mesh rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GorgePropBox {
    /// Human-readable prop identifier.
    pub label: &'static str,
    /// Semantic gorge prop category.
    pub kind: GorgePropKind,
    /// World-space center `[x, y, z]` in meters (Y-up).
    pub center: [f32; 3],
    /// Local half-extents `[hx, hy, hz]` in meters.
    pub half_extents: [f32; 3],
    /// Heading rotation around Y in radians (`Quat::from_rotation_y(yaw_rad)`).
    pub yaw_rad: f32,
    /// Pitch tilt around X in radians (`Quat::from_rotation_x(pitch_rad)`).
    pub pitch_rad: f32,
    /// World-space primary top/slope unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// True for a sloped wedge ramp (`push_ramp`: rises from local `-Z` to `+Z`), false for box (`push_box`).
    pub is_ramp: bool,
    /// Linear base albedo color `[r, g, b, a]`.
    pub color_rgba: [f32; 4],
    /// PBR metallic factor `[0.0, 1.0]`.
    pub metallic: f32,
    /// PBR roughness factor `[0.0, 1.0]`.
    pub roughness: f32,
    /// Emissive strength (`> 0.0` for glowing turquoise plunge lagoon / sunlit water crest).
    pub emissive_strength: f32,
}

#[inline]
fn rotate_y_pitch_up_normal(yaw_rad: f32, pitch_rad: f32) -> [f32; 3] {
    let (sp, cp) = pitch_rad.sin_cos();
    let (sy, cy) = yaw_rad.sin_cos();
    v3_normalize([sy * sp, cp, cy * sp], [0.0, 1.0, 0.0])
}

#[inline]
fn ramp_slope_normal(yaw_rad: f32, hy: f32, hz: f32) -> [f32; 3] {
    let local = v3_normalize([0.0, hz, -hy], [0.0, 1.0, 0.0]);
    let (sy, cy) = yaw_rad.sin_cos();
    v3_normalize([local[2] * sy, local[1], local[2] * cy], [0.0, 1.0, 0.0])
}

/// Complete FluxFluid-modeled basalt waterfall gorge, solid viewing overlook platform,
/// stone parapet, approach ramp, river spillway channel, tiered rock ledges, and plunge-pool
/// lagoon rim anchored to a [`WaterfallCliffSite`].
#[derive(Clone, Debug, PartialEq)]
pub struct WaterfallGorgeGeometry {
    /// Source waterfall cliff site definition.
    pub site: WaterfallCliffSite,
    /// Solid standing coordinates on the basalt cliff overlook platform.
    pub overlook_stand_pos: [f32; 3],
    /// Camera heading yaw in radians (`Expedition` convention: `atan2(dx, -dz)`).
    pub overlook_yaw_rad: f32,
    /// Camera pitch in radians (`-0.22` overlooking cascade & plunge lagoon).
    pub overlook_pitch_rad: f32,
    /// Elevation of the solid overlook platform floor in world meters.
    pub overlook_floor_y: f32,
    /// Exported world-space basalt cliff, platform, spillway, ledge, and lagoon prop descriptors.
    pub prop_boxes: Vec<GorgePropBox>,
}

impl Default for WaterfallGorgeGeometry {
    fn default() -> Self {
        Self::from_site(&WaterfallCliffSite::fernbank_coastal_overlook())
    }
}

impl WaterfallGorgeGeometry {
    /// Construct the complete FluxFluid-modeled basalt cliff gorge and viewing platform
    /// anchored to `site`.
    #[must_use]
    pub fn from_site(site: &WaterfallCliffSite) -> Self {
        let overlook_stand_pos = site.overlook_stand_pos();
        let (overlook_yaw_rad, overlook_pitch_rad) = site.overlook_view_yaw_pitch();
        let overlook_floor_y = overlook_stand_pos[1];
        let lip_y = site.cliff_lip_pos[1];
        let pool_y = site.plunge_pool_pos[1];
        let half_w = site.cascade_width_m * 0.5;
        let gorge_yaw = site.outward_dir[0].atan2(site.outward_dir[2]);
        let spillway_lip_y = lip_y - 0.35;

        // Basalt & wet volcanic stone palette (FluxFluid coastal volcanic cliff palette).
        let basalt_dry = [0.18, 0.20, 0.22, 1.0];
        let basalt_deck = [0.22, 0.24, 0.26, 1.0];
        let basalt_parapet = [0.27, 0.29, 0.31, 1.0];
        let basalt_wet = [0.11, 0.13, 0.15, 1.0];
        let basalt_mossy = [0.14, 0.19, 0.16, 1.0];

        let mut props = Vec::with_capacity(38);

        let push_box_local = |props: &mut Vec<GorgePropBox>,
                              label: &'static str,
                              kind: GorgePropKind,
                              u_center: f32,
                              y_min: f32,
                              y_max: f32,
                              w_center: f32,
                              hx: f32,
                              hz: f32,
                              yaw_rad: f32,
                              pitch_rad: f32,
                              color_rgba: [f32; 4],
                              roughness: f32,
                              emissive_strength: f32| {
            let hy = ((y_max - y_min) * 0.5).max(0.04);
            let y_center = (y_min + y_max) * 0.5;
            props.push(GorgePropBox {
                label,
                kind,
                center: site.local_to_world(u_center, y_center, w_center),
                half_extents: [hx.max(0.05), hy, hz.max(0.05)],
                yaw_rad,
                pitch_rad,
                normal: rotate_y_pitch_up_normal(yaw_rad, pitch_rad),
                is_ramp: false,
                color_rgba,
                metallic: 0.04,
                roughness,
                emissive_strength,
            });
        };

        // --------------------------------------------------------------------
        // 1. Basalt Cliff Overlook Viewing Platform & Support Buttresses
        // --------------------------------------------------------------------
        let plat_u_min = half_w + 0.45;
        let plat_u_max = half_w + 6.20;
        let plat_u_c = (plat_u_min + plat_u_max) * 0.5;
        let plat_hx = (plat_u_max - plat_u_min) * 0.5;
        let plat_w_min = -13.50;
        let plat_w_max = -6.75;
        let plat_w_c = (plat_w_min + plat_w_max) * 0.5;
        let plat_hz = (plat_w_max - plat_w_min) * 0.5;

        push_box_local(
            &mut props,
            "Overlook Basalt Terrace",
            GorgePropKind::OverlookPlatform,
            plat_u_c,
            overlook_floor_y - 2.2,
            overlook_floor_y,
            plat_w_c,
            plat_hx,
            plat_hz,
            gorge_yaw,
            0.0,
            basalt_deck,
            0.76,
            0.0,
        );
        push_box_local(
            &mut props,
            "Overlook Cliff Foundation Buttress",
            GorgePropKind::OverlookPlatform,
            plat_u_c + 0.10,
            pool_y - 2.0,
            overlook_floor_y - 2.2,
            plat_w_c - 0.15,
            plat_hx - 0.20,
            plat_hz - 0.15,
            gorge_yaw,
            0.0,
            basalt_dry,
            0.86,
            0.0,
        );

        // Outer rim walkable launch spur flanking the cascade toward the cliff lip.
        let spur_u_min = half_w + 3.15;
        let spur_u_max = half_w + 6.20;
        let spur_u_c = (spur_u_min + spur_u_max) * 0.5;
        let spur_hx = (spur_u_max - spur_u_min) * 0.5;
        let spur_w_min = -6.75;
        let spur_w_max = -0.30;
        let spur_w_c = (spur_w_min + spur_w_max) * 0.5;
        let spur_hz = (spur_w_max - spur_w_min) * 0.5;

        push_box_local(
            &mut props,
            "Overlook Rim Launch Spur",
            GorgePropKind::OverlookPlatform,
            spur_u_c,
            overlook_floor_y - 2.6,
            overlook_floor_y,
            spur_w_c,
            spur_hx,
            spur_hz,
            gorge_yaw,
            0.0,
            basalt_deck,
            0.74,
            0.0,
        );
        push_box_local(
            &mut props,
            "Rim Launch Spur Cliff Column",
            GorgePropKind::OverlookPlatform,
            spur_u_c + 0.05,
            pool_y - 2.0,
            overlook_floor_y - 2.6,
            spur_w_c - 0.25,
            spur_hx - 0.20,
            spur_hz - 0.25,
            gorge_yaw,
            0.0,
            basalt_dry,
            0.84,
            0.0,
        );

        // --------------------------------------------------------------------
        // 2. Carved Stone Parapet & Corner Pillars (Unobstructed Cascade Sightline)
        // --------------------------------------------------------------------
        // Low front safety curb (14 cm high so the plunge pool below stays 100% visible).
        push_box_local(
            &mut props,
            "Overlook Front Basalt Curb",
            GorgePropKind::StoneParapet,
            half_w + 1.98,
            overlook_floor_y,
            overlook_floor_y + 0.14,
            -6.88,
            1.35,
            0.13,
            gorge_yaw,
            0.0,
            basalt_parapet,
            0.72,
            0.0,
        );
        // Left & right carved parapet corner piers framing the vista.
        push_box_local(
            &mut props,
            "Overlook Left Parapet Pier",
            GorgePropKind::StoneParapet,
            half_w + 0.50,
            overlook_floor_y,
            overlook_floor_y + 0.94,
            -6.88,
            0.24,
            0.24,
            gorge_yaw,
            0.0,
            basalt_parapet,
            0.70,
            0.0,
        );
        push_box_local(
            &mut props,
            "Overlook Right Parapet Pier",
            GorgePropKind::StoneParapet,
            half_w + 3.40,
            overlook_floor_y,
            overlook_floor_y + 0.94,
            -6.88,
            0.24,
            0.24,
            gorge_yaw,
            0.0,
            basalt_parapet,
            0.70,
            0.0,
        );
        // Left gorge-side parapet & outer canyon-side parapet.
        push_box_local(
            &mut props,
            "Overlook Gorge Parapet Wall",
            GorgePropKind::StoneParapet,
            half_w + 0.50,
            overlook_floor_y,
            overlook_floor_y + 0.88,
            -10.25,
            0.20,
            3.15,
            gorge_yaw,
            0.0,
            basalt_parapet,
            0.74,
            0.0,
        );
        push_box_local(
            &mut props,
            "Overlook Outer Parapet Wall",
            GorgePropKind::StoneParapet,
            half_w + 6.00,
            overlook_floor_y,
            overlook_floor_y + 0.88,
            -7.00,
            0.22,
            6.50,
            gorge_yaw,
            0.0,
            basalt_parapet,
            0.74,
            0.0,
        );

        // --------------------------------------------------------------------
        // 3. Approach Trail Ramp (Mountain Path -> Overlook Terrace)
        // --------------------------------------------------------------------
        let ramp_u_c = half_w + 3.25;
        let ramp_hx = 2.30;
        let ramp_hz = 4.50;
        let ramp_hy = 1.20;
        let ramp_w_c = -18.0;
        let ramp_y_c = overlook_floor_y - ramp_hy;
        props.push(GorgePropBox {
            label: "Overlook Approach Basalt Ramp",
            kind: GorgePropKind::ApproachRamp,
            center: site.local_to_world(ramp_u_c, ramp_y_c, ramp_w_c),
            half_extents: [ramp_hx, ramp_hy, ramp_hz],
            yaw_rad: gorge_yaw,
            pitch_rad: 0.0,
            normal: ramp_slope_normal(gorge_yaw, ramp_hy, ramp_hz),
            is_ramp: true,
            color_rgba: basalt_deck,
            metallic: 0.04,
            roughness: 0.80,
            emissive_strength: 0.0,
        });
        push_box_local(
            &mut props,
            "Overlook Approach Ramp Foundation",
            GorgePropKind::ApproachRamp,
            ramp_u_c,
            pool_y - 2.0,
            overlook_floor_y - 2.4,
            ramp_w_c,
            ramp_hx,
            ramp_hz,
            gorge_yaw,
            0.0,
            basalt_dry,
            0.88,
            0.0,
        );

        // --------------------------------------------------------------------
        // 4. River Spillway Channel (Bed, Riverbanks & Flowing Water Sheet)
        // --------------------------------------------------------------------
        let spill_hx = half_w + 0.50;
        let spill_ramp_hz = 12.0;
        let spill_ramp_hy = 0.50;
        let spill_ramp_yaw = gorge_yaw + PI; // Slopes up upstream (-outward_dir)
        props.push(GorgePropBox {
            label: "River Spillway Sloped Bed",
            kind: GorgePropKind::SpillwayBed,
            center: site.local_to_world(0.0, spillway_lip_y + 0.50, -14.0),
            half_extents: [spill_hx, spill_ramp_hy, spill_ramp_hz],
            yaw_rad: spill_ramp_yaw,
            pitch_rad: 0.0,
            normal: ramp_slope_normal(spill_ramp_yaw, spill_ramp_hy, spill_ramp_hz),
            is_ramp: true,
            color_rgba: basalt_wet,
            metallic: 0.06,
            roughness: 0.28,
            emissive_strength: 0.0,
        });
        push_box_local(
            &mut props,
            "River Spillway Lip Apron",
            GorgePropKind::SpillwayBed,
            0.0,
            spillway_lip_y - 1.50,
            spillway_lip_y,
            -0.925,
            spill_hx,
            1.075,
            gorge_yaw,
            0.0,
            basalt_wet,
            0.24,
            0.0,
        );
        push_box_local(
            &mut props,
            "Spillway Left Basalt Riverbank",
            GorgePropKind::SpillwayBed,
            -(half_w + 0.70),
            spillway_lip_y - 1.0,
            lip_y + 1.05,
            -13.0,
            0.45,
            13.0,
            gorge_yaw,
            0.0,
            basalt_mossy,
            0.62,
            0.0,
        );
        push_box_local(
            &mut props,
            "Spillway Right Upstream Bank",
            GorgePropKind::SpillwayBed,
            half_w + 0.70,
            spillway_lip_y - 1.0,
            lip_y + 1.05,
            -19.75,
            0.45,
            6.25,
            gorge_yaw,
            0.0,
            basalt_mossy,
            0.62,
            0.0,
        );
        push_box_local(
            &mut props,
            "Spillway Right Lip Curb",
            GorgePropKind::SpillwayBed,
            half_w + 0.65,
            spillway_lip_y - 1.0,
            lip_y + 0.15,
            -3.375,
            0.35,
            3.375,
            gorge_yaw,
            0.0,
            basalt_wet,
            0.36,
            0.0,
        );
        push_box_local(
            &mut props,
            "River Spillway Flowing Water Sheet",
            GorgePropKind::SpillwayWater,
            0.0,
            lip_y - 0.14,
            lip_y + 0.02,
            -12.75,
            half_w,
            12.80,
            gorge_yaw,
            0.038,
            [0.10, 0.70, 0.72, 0.92],
            0.08,
            0.12,
        );

        // --------------------------------------------------------------------
        // 5. Left & Right Basalt Gorge Cliff Walls & Cascade Backing Face
        // --------------------------------------------------------------------
        push_box_local(
            &mut props,
            "Waterfall Wet Basalt Backing Cliff",
            GorgePropKind::GorgeCliffWall,
            0.0,
            pool_y - 2.0,
            spillway_lip_y,
            -5.20,
            half_w + 1.25,
            4.85,
            gorge_yaw,
            0.0,
            basalt_wet,
            0.38,
            0.0,
        );
        push_box_local(
            &mut props,
            "Left Gorge Upper Basalt Wall",
            GorgePropKind::GorgeCliffWall,
            -(half_w + 5.15),
            pool_y - 2.0,
            lip_y + 7.20,
            -13.60,
            4.35,
            14.40,
            gorge_yaw,
            0.0,
            basalt_dry,
            0.84,
            0.0,
        );
        push_box_local(
            &mut props,
            "Left Gorge Columnar Buttress Tier 1",
            GorgePropKind::GorgeCliffWall,
            -(half_w + 2.60),
            pool_y - 2.0,
            lip_y - 1.80,
            2.10,
            2.10,
            2.40,
            gorge_yaw,
            0.0,
            basalt_wet,
            0.46,
            0.0,
        );
        push_box_local(
            &mut props,
            "Left Gorge Columnar Buttress Tier 2",
            GorgePropKind::GorgeCliffWall,
            -(half_w + 4.40),
            pool_y - 2.0,
            lip_y - 11.20,
            5.00,
            2.40,
            2.60,
            gorge_yaw,
            0.0,
            basalt_dry,
            0.78,
            0.0,
        );
        push_box_local(
            &mut props,
            "Left Gorge Columnar Buttress Tier 3",
            GorgePropKind::GorgeCliffWall,
            -(half_w + 6.10),
            pool_y - 2.0,
            lip_y - 20.50,
            8.30,
            2.60,
            2.80,
            gorge_yaw,
            0.0,
            basalt_mossy,
            0.74,
            0.0,
        );
        push_box_local(
            &mut props,
            "Right Canyon Outer Ridge Wall",
            GorgePropKind::GorgeCliffWall,
            half_w + 10.35,
            pool_y - 2.0,
            lip_y + 6.80,
            -15.00,
            4.15,
            13.00,
            gorge_yaw,
            0.0,
            basalt_dry,
            0.84,
            0.0,
        );
        push_box_local(
            &mut props,
            "Right Gorge Lower Buttress",
            GorgePropKind::GorgeCliffWall,
            half_w + 7.80,
            pool_y - 2.0,
            lip_y - 14.50,
            2.20,
            3.20,
            4.40,
            gorge_yaw,
            0.0,
            basalt_wet,
            0.60,
            0.0,
        );
        push_box_local(
            &mut props,
            "Upstream Left Canyon Headwall",
            GorgePropKind::GorgeCliffWall,
            -(half_w + 4.50),
            lip_y,
            lip_y + 10.20,
            -23.00,
            3.60,
            5.00,
            gorge_yaw,
            0.0,
            basalt_dry,
            0.86,
            0.0,
        );

        // --------------------------------------------------------------------
        // 6. Tiered Waterfall Rock Ledges (Aligned to Cascade Shatter Points)
        // --------------------------------------------------------------------
        let fall_t = site.fall_duration_s();
        let tier_specs = [
            (
                "Upper Waterfall Shatter Ledge",
                0.38_f32,
                -0.22_f32,
                0.46_f32,
                1.05_f32,
                0.14_f32,
            ),
            (
                "Lower Waterfall Shatter Ledge",
                0.71_f32,
                0.24_f32,
                0.54_f32,
                1.35_f32,
                0.16_f32,
            ),
        ];
        for (label, frac, lat_frac, width_frac, thickness, pitch) in tier_specs {
            let t = frac * fall_t;
            let ledge_w_tip = site.lip_exit_speed_mps * t - 0.20;
            let ledge_y_top = lip_y - 0.5 * site.gravity_mps2 * t * t - 0.15;
            let ledge_w_c = (-0.35 + ledge_w_tip) * 0.5;
            let ledge_hz = ((ledge_w_tip - (-0.35)) * 0.5).max(0.6);
            push_box_local(
                &mut props,
                label,
                GorgePropKind::RockLedge,
                lat_frac * half_w,
                ledge_y_top - thickness * 2.0,
                ledge_y_top,
                ledge_w_c,
                half_w * width_frac,
                ledge_hz,
                gorge_yaw,
                pitch,
                basalt_wet,
                0.24,
                0.0,
            );
        }
        push_box_local(
            &mut props,
            "Left Cascade Cheek Rock Shelf",
            GorgePropKind::RockLedge,
            -(half_w + 0.55),
            lip_y - 12.2,
            lip_y - 9.8,
            2.20,
            1.45,
            1.65,
            gorge_yaw + 0.15,
            0.12,
            basalt_mossy,
            0.40,
            0.0,
        );
        push_box_local(
            &mut props,
            "Right Cascade Cheek Rock Shelf",
            GorgePropKind::RockLedge,
            half_w + 0.65,
            lip_y - 16.4,
            lip_y - 13.8,
            2.90,
            1.55,
            1.75,
            gorge_yaw - 0.18,
            0.12,
            basalt_mossy,
            0.40,
            0.0,
        );

        // --------------------------------------------------------------------
        // 7. Glowing Turquoise Plunge Pool Lagoon & Rim Boulders
        // --------------------------------------------------------------------
        let pool_w = (site.plunge_pool_pos[0] - site.cliff_lip_pos[0]) * site.outward_dir[0]
            + (site.plunge_pool_pos[2] - site.cliff_lip_pos[2]) * site.outward_dir[2];
        let pool_rad = (site.cascade_width_m * 1.25).max(10.5);

        push_box_local(
            &mut props,
            "Turquoise Plunge Pool Lagoon Core",
            GorgePropKind::PlungeLagoon,
            0.0,
            pool_y - 0.28,
            pool_y,
            pool_w,
            pool_rad,
            pool_rad,
            gorge_yaw,
            0.0,
            [0.06, 0.78, 0.80, 1.0],
            0.08,
            0.28,
        );
        push_box_local(
            &mut props,
            "Turquoise Plunge Pool Outer Apron",
            GorgePropKind::PlungeLagoon,
            0.0,
            pool_y - 0.34,
            pool_y - 0.04,
            pool_w,
            pool_rad * 1.25,
            pool_rad * 1.18,
            gorge_yaw + FRAC_PI_4,
            0.0,
            [0.08, 0.62, 0.68, 1.0],
            0.12,
            0.16,
        );

        // Ring of 10 wet volcanic basalt rim boulders encircling the plunge lagoon (leaving bay outlet clear).
        let boulder_count = 10_usize;
        for i in 0..boulder_count {
            let frac = (i as f32 + 0.5) / boulder_count as f32;
            // Arc spans from +0.55 rad around the rear/sides to TAU - 0.55 rad (leaving +outward_dir open).
            let theta = 0.55 + frac * (TAU - 1.10);
            let h0 = det_hash01((i as u32).wrapping_mul(2654435761));
            let h1 = det_hash01((i as u32).wrapping_mul(2246822519) ^ 0x9E37_79B9);
            let ring_r = pool_rad + 1.4 + 2.6 * h0;
            let bu = theta.sin() * ring_r;
            let bw = pool_w + theta.cos() * ring_r;
            let rx = 1.65 + 1.15 * h1;
            let ry = 1.10 + 1.25 * h0;
            let rz = 1.55 + 1.05 * (1.0 - h1);
            let b_yaw = gorge_yaw + theta * 0.7 + (h0 - 0.5) * 0.6;
            let b_pitch = (h1 - 0.5) * 0.28;
            let color = if i % 3 == 0 { basalt_mossy } else { basalt_wet };
            props.push(GorgePropBox {
                label: "Plunge Pool Rim Basalt Boulder",
                kind: GorgePropKind::PlungeBoulder,
                center: site.local_to_world(bu, pool_y + ry * 0.35 - 0.25, bw),
                half_extents: [rx, ry, rz],
                yaw_rad: b_yaw,
                pitch_rad: b_pitch,
                normal: rotate_y_pitch_up_normal(b_yaw, b_pitch),
                is_ramp: false,
                color_rgba: color,
                metallic: 0.04,
                roughness: 0.26 + 0.16 * h1,
                emissive_strength: 0.0,
            });
        }

        Self {
            site: *site,
            overlook_stand_pos,
            overlook_yaw_rad,
            overlook_pitch_rad,
            overlook_floor_y,
            prop_boxes: props,
        }
    }

    /// Analytical walkable floor height `Some(y)` over the cliff overlook platform, outer rim
    /// launch spur, approach ramp, and river spillway channel bed.
    #[must_use]
    pub fn cliff_floor_height_at(&self, x: f32, z: f32) -> Option<f32> {
        self.site.cliff_floor_height_at(x, z)
    }

    /// Exported world-space gorge, overlook, spillway, ledge, and plunge-pool props.
    #[must_use]
    pub fn gorge_prop_boxes(&self) -> &[GorgePropBox] {
        &self.prop_boxes
    }
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ballistic_trajectory_is_strictly_monotonic_and_follows_gravity() {
        let site = WaterfallCliffSite::fernbank_coastal_overlook();
        let t_fall = site.fall_duration_s();
        assert!(t_fall > 1.5 && t_fall.is_finite());

        let samples = 32;
        let mut prev_y = f32::INFINITY;
        for i in 0..=samples {
            let u = (i as f32) / (samples as f32);
            let p = site.ballistic_point(u, 0.0, 1.0);
            assert!(v3_is_finite(p), "ballistic point must be finite at u={u}");
            assert!(
                p[1] < prev_y,
                "ballistic Y must strictly decrease: prev={prev_y}, cur={} at u={u}",
                p[1]
            );
            let t = u * t_fall;
            let expected_y = site.cliff_lip_pos[1] - 0.5 * site.gravity_mps2 * t * t;
            assert!(
                (p[1] - expected_y).abs() < 1e-4,
                "y(t) must match y0 - 0.5*g*t^2: got {}, expected {expected_y}",
                p[1]
            );
            prev_y = p[1];
        }

        let end = site.ballistic_point(1.0, 0.0, 1.0);
        assert!(
            (end[1] - site.plunge_pool_pos[1]).abs() < 1e-3,
            "Trajectory endpoint must meet plunge pool elevation: end_y={}, pool_y={}",
            end[1],
            site.plunge_pool_pos[1]
        );
    }

    #[test]
    fn cascade_mesh_and_ledge_splashes_have_valid_finite_geometry() {
        let site = WaterfallCliffSite::fernbank_coastal_overlook();
        let flood = FloodPulseState::default();
        let mesh = WaterfallCascadeMesh::generate(&site, &flood, 20, 8);

        assert!(
            !mesh.vertices.is_empty(),
            "waterfall mesh must have vertices"
        );
        assert!(!mesh.indices.is_empty(), "waterfall mesh must have indices");
        assert_eq!(mesh.indices.len() % 3, 0, "indices must form triangles");
        assert!(
            mesh.ledge_splashes.len() >= 2,
            "must generate tiered rock-ledge splash sheets"
        );
        assert!(
            !mesh.plunge_emitters.is_empty(),
            "must generate plunge-pool emitter points"
        );

        let v_count = mesh.vertices.len() as u32;
        for &idx in &mesh.indices {
            assert!(idx < v_count, "index {idx} out of bounds ({v_count})");
        }
        for (i, v) in mesh.vertices.iter().enumerate() {
            assert!(v3_is_finite(v.position), "vertex {i} position non-finite");
            assert!(v3_is_finite(v.normal), "vertex {i} normal non-finite");
            let n_len = v3_len(v.normal);
            assert!(
                (n_len - 1.0).abs() < 1e-3,
                "vertex {i} normal must be unit length, got {n_len}"
            );
            assert!(
                v.uv[0].is_finite()
                    && v.uv[1].is_finite()
                    && (0.0..=1.0).contains(&v.uv[0])
                    && (0.0..=1.0).contains(&v.uv[1]),
                "vertex {i} UV out of [0,1]: {:?}",
                v.uv
            );
            assert!(
                (0.0..=1.0).contains(&v.foam_weight),
                "vertex {i} foam_weight out of range: {}",
                v.foam_weight
            );
        }

        for (t_idx, ledge) in mesh.ledge_splashes.iter().enumerate() {
            assert!(!ledge.vertices.is_empty() && !ledge.indices.is_empty());
            assert!(
                ledge.center_pos[1] < site.cliff_lip_pos[1]
                    && ledge.center_pos[1] > site.plunge_pool_pos[1],
                "ledge {t_idx} must lie strictly between cliff lip and plunge pool"
            );
            let l_count = ledge.vertices.len() as u32;
            for &idx in &ledge.indices {
                assert!(idx < l_count, "ledge {t_idx} index out of bounds");
            }
            for v in &ledge.vertices {
                assert!(v3_is_finite(v.position) && v3_is_finite(v.normal));
                assert!((v3_len(v.normal) - 1.0).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn flood_pulse_amplifies_cascade_discharge_foam_ring_and_particles() {
        let site = WaterfallCliffSite::fernbank_coastal_overlook();
        let mut flood = FloodPulseState::default();
        let base_q = flood.current_discharge_m3_s();
        let base_r = flood.foam_ring_radius_m();
        let base_mesh = WaterfallCascadeMesh::generate(&site, &flood, 16, 6);
        let base_particles = base_mesh.emit_waterfall_particles(&site, &flood, 1.25, 120);

        flood.trigger();
        for _ in 0..45 {
            flood.update(0.1); // t = 4.5 s (peak flood surge window)
        }
        let peak_q = flood.current_discharge_m3_s();
        let peak_r = flood.foam_ring_radius_m();
        let peak_mesh = WaterfallCascadeMesh::generate(&site, &flood, 16, 6);
        let peak_particles = peak_mesh.emit_waterfall_particles(&site, &flood, 5.75, 120);

        assert!(
            peak_q > base_q * 3.0,
            "Flood pulse must strongly amplify discharge: base={base_q}, peak={peak_q}"
        );
        assert!(
            peak_r > base_r * 1.8,
            "Flood pulse must expand plunge foam ring radius: base={base_r}, peak={peak_r}"
        );
        assert!(
            peak_particles.len() > base_particles.len(),
            "Flood pulse must increase active particle emission: base={}, peak={}",
            base_particles.len(),
            peak_particles.len()
        );
        for p in &peak_particles {
            assert!(v3_is_finite(p.position) && v3_is_finite(p.velocity));
            assert!(p.size_m > 0.0 && p.size_m.is_finite());
            assert!((0.0..=1.0).contains(&p.alpha));
        }

        // Advance past flood duration and confirm surge settles back cleanly.
        for _ in 0..200 {
            flood.update(0.1);
        }
        assert!(!flood.active, "Flood pulse must deactivate after duration");
        assert!((flood.current_discharge_m3_s() - base_q).abs() < 1e-4);
    }

    #[test]
    fn wingsuit_launch_transform_faces_out_over_cliff_drop_with_orthonormal_basis() {
        let site = WaterfallCliffSite::fernbank_coastal_overlook();
        let launch = site.wingsuit_launch_transform();

        assert!(v3_is_finite(launch.position));
        assert!(
            launch.position[1] > site.cliff_lip_pos[1],
            "Wingsuit launch must sit above the cliff lip"
        );
        assert!(
            is_valid_glide_pitch(launch.pitch_rad),
            "Launch pitch must point gently downward into the glide dive"
        );

        // Orthonormal basis check
        assert!((v3_len(launch.forward) - 1.0).abs() < 1e-4);
        assert!((v3_len(launch.right) - 1.0).abs() < 1e-4);
        assert!((v3_len(launch.up) - 1.0).abs() < 1e-4);
        assert!(v3_dot(launch.forward, launch.right).abs() < 1e-4);
        assert!(v3_dot(launch.forward, launch.up).abs() < 1e-4);
        assert!(v3_dot(launch.right, launch.up).abs() < 1e-4);

        // Forward direction must align horizontally with outward cliff direction over the plunge pool
        let horiz_dot =
            launch.forward[0] * site.outward_dir[0] + launch.forward[2] * site.outward_dir[2];
        assert!(
            horiz_dot > 0.9,
            "Wingsuit launch must face outward over the waterfall & bay, got horiz_dot={horiz_dot}"
        );

        // Engine yaw_rad must match `[yaw.sin(), 0, -yaw.cos()]` used by `Expedition::forward()`.
        let yaw_fwd_xz = [launch.yaw_rad.sin(), 0.0, -launch.yaw_rad.cos()];
        let yaw_align = yaw_fwd_xz[0] * site.outward_dir[0] + yaw_fwd_xz[2] * site.outward_dir[2];
        assert!(
            yaw_align > 0.99,
            "Wingsuit launch yaw_rad must map to outward_dir via [sin(yaw), 0, -cos(yaw)], got {yaw_align}"
        );
    }

    #[test]
    fn overlook_stand_pos_is_solidly_supported_and_faces_waterfall_cascade_and_plunge() {
        let site = WaterfallCliffSite::fernbank_coastal_overlook();
        let gorge = WaterfallGorgeGeometry::from_site(&site);
        let stand = site.overlook_stand_pos();

        assert!(v3_is_finite(stand));
        assert!(
            (stand[0] - 143.0).abs() < 1e-3
                && (stand[1] - 36.0).abs() < 1e-3
                && (stand[2] - (-98.0)).abs() < 1e-3,
            "Expected overlook_stand_pos near [143.0, 36.0, -98.0], got {stand:?}"
        );

        // Exact analytical floor height at `overlook_stand_pos()` must equal `stand[1]`.
        let floor_at_stand = site.cliff_floor_height_at(stand[0], stand[2]);
        assert_eq!(
            floor_at_stand,
            Some(stand[1]),
            "overlook_stand_pos() must rest directly on solid cliff overlook floor"
        );
        assert_eq!(
            gorge.cliff_floor_height_at(stand[0], stand[2]),
            Some(stand[1])
        );

        // Nearby walking margin around `overlook_stand_pos` must also stay supported.
        let right = site.lateral_right();
        for (du, dw) in [(-1.0_f32, 0.0_f32), (1.0, 0.0), (0.0, -2.5), (0.0, 0.4)] {
            let p = [
                stand[0] + right[0] * du + site.outward_dir[0] * dw,
                stand[1],
                stand[2] + right[2] * du + site.outward_dir[2] * dw,
            ];
            let h = site.cliff_floor_height_at(p[0], p[2]);
            assert_eq!(
                h,
                Some(stand[1]),
                "Overlook margin (du={du}, dw={dw}) must be supported at {}",
                stand[1]
            );
        }

        // Approach ramp slopes monotonically up to the overlook platform, and spillway bed is supported.
        let ramp_low = site.local_to_world(site.cascade_width_m * 0.5 + 3.25, 0.0, -22.5);
        let ramp_mid = site.local_to_world(site.cascade_width_m * 0.5 + 3.25, 0.0, -18.0);
        let ramp_h_low = site
            .cliff_floor_height_at(ramp_low[0], ramp_low[2])
            .unwrap();
        let ramp_h_mid = site
            .cliff_floor_height_at(ramp_mid[0], ramp_mid[2])
            .unwrap();
        assert!(
            ramp_h_low < ramp_h_mid && ramp_h_mid < stand[1],
            "Approach ramp must ascend smoothly: low={ramp_h_low}, mid={ramp_h_mid}, top={}",
            stand[1]
        );
        assert!(
            site.cliff_floor_height_at(site.cliff_lip_pos[0], site.cliff_lip_pos[2])
                .is_some(),
            "River spillway lip channel must have solid riverbed support"
        );

        // Open drop out over the plunge pool & far terrain must return `None` (no invisible sky floor).
        assert_eq!(
            site.cliff_floor_height_at(site.plunge_pool_pos[0], site.plunge_pool_pos[2]),
            None,
            "Open waterfall drop over plunge pool must not have cliff floor"
        );
        assert_eq!(site.cliff_floor_height_at(0.0, 0.0), None);

        // Camera view direction from `overlook_stand_pos` must face straight toward lip, cascade & plunge pool.
        let view_dir = site.overlook_view_direction();
        let (yaw_rad, pitch_rad) = site.overlook_view_yaw_pitch();
        assert!((pitch_rad - DEFAULT_OVERLOOK_PITCH_RAD).abs() < 1e-6);
        assert!((v3_len(view_dir) - 1.0).abs() < 1e-4);

        let to_lip = v3_normalize(v3_sub(site.cliff_lip_pos, stand), [0.0, 0.0, 1.0]);
        let dot_lip_3d = v3_dot(view_dir, to_lip);
        assert!(
            dot_lip_3d > 0.85,
            "Overlook view_dir must align with cliff_lip_pos (dot > 0.85), got {dot_lip_3d}"
        );

        let view_xz = v3_normalize([yaw_rad.sin(), 0.0, -yaw_rad.cos()], [0.0, 0.0, 1.0]);
        let to_lip_xz = v3_normalize(
            [
                site.cliff_lip_pos[0] - stand[0],
                0.0,
                site.cliff_lip_pos[2] - stand[2],
            ],
            [0.0, 0.0, 1.0],
        );
        let to_plunge_xz = v3_normalize(
            [
                site.plunge_pool_pos[0] - stand[0],
                0.0,
                site.plunge_pool_pos[2] - stand[2],
            ],
            [0.0, 0.0, 1.0],
        );
        let dot_lip_xz = v3_dot(view_xz, to_lip_xz);
        let dot_plunge_xz = v3_dot(view_xz, to_plunge_xz);
        assert!(
            dot_lip_xz > 0.85 && dot_plunge_xz > 0.85,
            "Overlook yaw must point directly toward lip & plunge pool: lip_xz={dot_lip_xz}, plunge_xz={dot_plunge_xz}"
        );
    }

    #[test]
    fn gorge_prop_boxes_emit_finite_complete_cliff_and_lagoon_geometry() {
        let site = WaterfallCliffSite::fernbank_coastal_overlook();
        let boxes = site.gorge_prop_boxes();
        assert!(
            boxes.len() >= 25,
            "Expected full basalt gorge + overlook + spillway + ledge + boulder props, got {}",
            boxes.len()
        );

        let required_kinds = [
            GorgePropKind::OverlookPlatform,
            GorgePropKind::StoneParapet,
            GorgePropKind::ApproachRamp,
            GorgePropKind::GorgeCliffWall,
            GorgePropKind::SpillwayBed,
            GorgePropKind::SpillwayWater,
            GorgePropKind::RockLedge,
            GorgePropKind::PlungeLagoon,
            GorgePropKind::PlungeBoulder,
        ];
        for kind in required_kinds {
            assert!(
                boxes.iter().any(|b| b.kind == kind),
                "Missing gorge prop kind {kind:?}"
            );
        }

        for (i, b) in boxes.iter().enumerate() {
            assert!(!b.label.is_empty(), "prop {i} missing label");
            assert!(
                v3_is_finite(b.center),
                "prop {i} ({}) non-finite center",
                b.label
            );
            assert!(
                v3_is_finite(b.half_extents)
                    && b.half_extents[0] > 0.0
                    && b.half_extents[1] > 0.0
                    && b.half_extents[2] > 0.0,
                "prop {i} ({}) invalid half_extents: {:?}",
                b.label,
                b.half_extents
            );
            assert!(
                b.yaw_rad.is_finite() && b.pitch_rad.is_finite(),
                "prop {i} ({}) non-finite orientation",
                b.label
            );
            assert!(
                v3_is_finite(b.normal) && (v3_len(b.normal) - 1.0).abs() < 1e-3,
                "prop {i} ({}) non-unit normal: {:?}",
                b.label,
                b.normal
            );
            assert!(
                b.color_rgba
                    .iter()
                    .all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
                "prop {i} ({}) invalid color: {:?}",
                b.label,
                b.color_rgba
            );
            assert!(
                b.roughness.is_finite() && (0.04..=1.0).contains(&b.roughness),
                "prop {i} ({}) invalid roughness: {}",
                b.label,
                b.roughness
            );
            assert!(
                b.metallic.is_finite() && (0.0..=1.0).contains(&b.metallic),
                "prop {i} ({}) invalid metallic: {}",
                b.label,
                b.metallic
            );
            assert!(
                b.emissive_strength.is_finite() && b.emissive_strength >= 0.0,
                "prop {i} ({}) invalid emissive: {}",
                b.label,
                b.emissive_strength
            );
        }
    }
}
