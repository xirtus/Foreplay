// SPDX-License-Identifier: MPL-2.0
//! Fernbank Mountain Waterfall, Flood-Surge Cascade & Wingsuit Cliff Module (`MPL-2.0`).
//!
//! Self-contained, zero-dependency procedural geometry, ballistic trajectory, flood-pulse state,
//! and plunging mist/spray particle emitter for the Fernbank coastal mountain cliff overlook.
//! Designed to drop cleanly into `foreplay-player` (`fernbank_vfx_pass` + `hyper_draw.rs`) while
//! compiling standalone with zero warnings.

use std::f32::consts::{FRAC_PI_2, TAU};

/// Default gravitational acceleration in `m/s²`.
pub const DEFAULT_GRAVITY_MPS2: f32 = 9.81;

// ============================================================================
// 1. Small Internal Vec3 Helpers (Zero External Dependencies)
// ============================================================================

#[inline]
fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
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
    /// Heading yaw in radians (`atan2(forward.x, forward.z)`).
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
        let outward_dir = v3_normalize([outward_dir_xz[0], 0.0, outward_dir_xz[2]], [0.0, 0.0, 1.0]);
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
        let yaw_rad = forward[0].atan2(forward[2]);

        WingsuitLaunchTransform {
            position,
            forward,
            right: right_basis,
            up: up_basis,
            yaw_rad,
            pitch_rad,
        }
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
                let foam_weight = (0.18 + edge_aeration + drop_aeration + 0.25 * surge).clamp(0.0, 1.0);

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
                    velocity: [dir_x * radial_v, lift_v * (1.0 - 0.4 * age_norm), dir_z * radial_v],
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
// 5. Unit Tests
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

        assert!(!mesh.vertices.is_empty(), "waterfall mesh must have vertices");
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
        let horiz_dot = launch.forward[0] * site.outward_dir[0] + launch.forward[2] * site.outward_dir[2];
        assert!(
            horiz_dot > 0.9,
            "Wingsuit launch must face outward over the waterfall & bay, got horiz_dot={horiz_dot}"
        );
    }
}
