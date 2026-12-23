// SPDX-License-Identifier: MPL-2.0
//! Fernbank Dual Action-Sports Mode: **X-Tricky Alpine Snowboarding** & **Skate3 Coastal Plaza**
//! (`MPL-2.0`).
//!
//! Pure-`std`, deterministic 120 Hz action-sports simulation and procedural 3D prop/VFX exporter
//! designed to wire directly into `foreplay-player --fernbank` (`hyper_view.rs`,
//! `fernbank_world_props.rs`, `fernbank_vfx_pass.rs`, and `fernbank_hud.rs`) while keeping
//! Track H (`--hyper`) 100% untouched.
//!
//! ## Modes
//! 1. **X-Tricky Alpine Snowboarding ([`XTrickyLiveSession`], Zone 5 `XTrickyPeak` `[220, 95, 180]`):**
//!    - Deformable snowpack carving ring-buffer (`MAX_CARVE_MARKS = 96`) recording real world-space
//!      carved trench ribbons and displaced snow berms.
//!    - Edge-bite carving physics, crouch-charge jump (`Space`), big-air launch off 3 placed
//!      alpine snow kickers, mid-air tricks (`Spin 360/720/1080`, `Backflip`, `IndyGrab`,
//!      `MethodGrab`, `UberTricky`), and the **TRICKY / UBER** boost meter with blazing
//!      golden-cyan speed trail + extra air.
//!    - 3D snow rooster-tail spray particles proportional to carve edge angle × speed, clean-landing
//!      combo multipliers, tumble-wipeout recovery, and seamless **Wingsuit (`X`)** cliff handoff.
//! 2. **Skate3 Coastal Plaza ([`Skate3LiveSession`], Zone 6 `SkatePlaza` `[-95, 6, -130]`):**
//!    - 120 Hz board/body/feet decoupled skateboarding with push (`W`), carve (`A`/`D`), crouch-pop
//!      Ollie (`Space`), mid-air Kickflip (`Q`) / Heelflip (`E`) / 360 Shuvit (`R`).
//!    - Automatic magnetic lock-on to 3 placed steel Grind Rails with balance meter & metallic
//!      grinding sparks, manual balance, 180° revert, quarter-pipe transition pump, and high-speed
//!      bail tumble recovery.
//! 3. **Unified Coordinator ([`FernbankSportsMode`]):**
//!    - Manages [`ActiveSport`], unified HUD telemetry ([`SportsHudTelemetry`]), active VFX
//!      particles, procedural 3D prop meshes, and alpine-cliff wingsuit handoff.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Fixed physics simulation frequency in Hz.
pub const SPORTS_SIM_HZ: u32 = 120;
/// Fixed physics timestep in seconds (`1 / 120`).
pub const SPORTS_SIM_DT: f32 = 1.0 / SPORTS_SIM_HZ as f32;
/// Standard gravitational acceleration in `m/s²`.
pub const GRAVITY_MPS2: f32 = 9.81;

/// Zone 5 (`XTrickyPeak`) world-space spawn origin in meters (Y-up).
pub const XTRICKY_PEAK_ORIGIN: [f32; 3] = [220.0, 95.0, 180.0];
/// Zone 6 (`SkatePlaza`) world-space spawn origin in meters (Y-up).
pub const SKATE_PLAZA_ORIGIN: [f32; 3] = [-95.0, 6.0, -130.0];

/// Maximum number of world-space snow carve trench marks retained in the ring buffer.
pub const MAX_CARVE_MARKS: usize = 96;
/// Maximum number of live 3D VFX particles retained per sport session.
pub const MAX_SPORT_PARTICLES: usize = 256;

/// Proximity radius in meters for detecting entry into Zone 5 or Zone 6.
pub const ZONE_ENTRY_RADIUS_M: f32 = 32.0;

// ============================================================================
// 1. Minimal Pure-Std Vec3 & Deterministic Math Helpers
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
fn v3_len_xz(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[2] * a[2]).sqrt()
}

#[inline]
fn v3_dist_xz(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    (dx * dx + dz * dz).sqrt()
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
fn horizontal_forward(yaw_rad: f32) -> [f32; 3] {
    [yaw_rad.sin(), 0.0, -yaw_rad.cos()]
}

#[inline]
fn horizontal_right(yaw_rad: f32) -> [f32; 3] {
    [yaw_rad.cos(), 0.0, yaw_rad.sin()]
}

#[inline]
fn wrap_angle_pi(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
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

#[inline]
fn rotate_euler_yxz(p: [f32; 3], yaw: f32, pitch: f32, roll: f32) -> [f32; 3] {
    // Local roll around Z (forward-back axis is -Z, right is +X, up is +Y).
    let (sr, cr) = roll.sin_cos();
    let x1 = p[0] * cr - p[1] * sr;
    let y1 = p[0] * sr + p[1] * cr;
    let z1 = p[2];

    // Local pitch around X.
    let (sp, cp) = pitch.sin_cos();
    let x2 = x1;
    let y2 = y1 * cp - z1 * sp;
    let z2 = y1 * sp + z1 * cp;

    // World yaw around Y matching `horizontal_forward(yaw) = [sin(yaw), 0, -cos(yaw)]`.
    let (sy, cy) = yaw.sin_cos();
    [x2 * cy - z2 * sy, y2, x2 * sy + z2 * cy]
}

// ============================================================================
// 2. Shared Procedural 3D Prop Mesh & VFX Particle Export Types
// ============================================================================

/// Vertex format for procedural 3D action-sports world props (snow kickers, carved trenches,
/// steel grind rails, quarter-pipe ramps, and live skateboard geometry) exported to
/// `fernbank_world_props.rs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SportPropVertex {
    /// World-space position `[x, y, z]` in meters (Y-up).
    pub position: [f32; 3],
    /// Unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Texture coordinates `[u, v]`.
    pub uv: [f32; 2],
    /// Linear RGBA material/vertex tint.
    pub color: [f32; 4],
}

/// Indexed triangle mesh for a procedural 3D action-sports prop or dynamic ribbon.
#[derive(Debug, Clone, PartialEq)]
pub struct SportPropMesh {
    /// Human-readable prop identifier for debugging and material routing.
    pub label: &'static str,
    /// Mesh vertices.
    pub vertices: Vec<SportPropVertex>,
    /// Triangle index list (`len % 3 == 0`).
    pub indices: Vec<u32>,
}

impl SportPropMesh {
    /// Returns `true` if the mesh has at least one triangle, all vertex attributes are finite,
    /// normals are non-degenerate, and every index is within `vertices.len()`.
    #[must_use]
    pub fn is_valid_finite(&self) -> bool {
        if self.vertices.is_empty()
            || self.indices.is_empty()
            || !self.indices.len().is_multiple_of(3)
        {
            return false;
        }
        let vcount = self.vertices.len() as u32;
        if self.indices.iter().any(|&i| i >= vcount) {
            return false;
        }
        self.vertices.iter().all(|v| {
            v3_is_finite(v.position)
                && v3_is_finite(v.normal)
                && v3_len(v.normal) > 0.5
                && v.uv[0].is_finite()
                && v.uv[1].is_finite()
                && v.color.iter().all(|c| c.is_finite())
        })
    }

    fn push_quad(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
        color: [f32; 4],
        uv0: [f32; 2],
        uv1: [f32; 2],
    ) {
        let e1 = v3_sub(p1, p0);
        let e2 = v3_sub(p2, p0);
        let normal = v3_normalize(v3_cross(e1, e2), [0.0, 1.0, 0.0]);
        let base = self.vertices.len() as u32;
        self.vertices.push(SportPropVertex {
            position: p0,
            normal,
            uv: uv0,
            color,
        });
        self.vertices.push(SportPropVertex {
            position: p1,
            normal,
            uv: [uv1[0], uv0[1]],
            color,
        });
        self.vertices.push(SportPropVertex {
            position: p2,
            normal,
            uv: uv1,
            color,
        });
        self.vertices.push(SportPropVertex {
            position: p3,
            normal,
            uv: [uv0[0], uv1[1]],
            color,
        });
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Visual category of a live 3D action-sports VFX particle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SportParticleKind {
    /// Powder snow rooster-tail spray kicked up by hard snowboard edge carving.
    SnowRoosterTail,
    /// Blazing golden-cyan speed ribbon sparks during active X-Tricky UBER boost.
    UberSpeedTrail,
    /// Bright orange-gold metallic sparks emitted by skateboard trucks grinding a steel rail.
    GrindSpark,
    /// Explosive snow/dust puff on big-air landing.
    LandPowderBurst,
}

/// Live 3D world-space VFX particle ready for `fernbank_vfx_pass.rs` / `hyper_draw.rs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SportParticle {
    /// World-space position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// World-space velocity `[vx, vy, vz]` in `m/s`.
    pub velocity: [f32; 3],
    /// Billboard diameter in meters.
    pub size_m: f32,
    /// Current opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Linear HDR RGBA tint (values `> 1.0` bloom through AgX).
    pub color_rgba: [f32; 4],
    /// Elapsed particle age in seconds.
    pub age_s: f32,
    /// Total particle lifetime in seconds.
    pub max_age_s: f32,
    /// Particle emitter category.
    pub kind: SportParticleKind,
}

impl SportParticle {
    /// Normalized age in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn age_norm(&self) -> f32 {
        if !self.max_age_s.is_finite() || self.max_age_s <= 1e-5 {
            1.0
        } else {
            (self.age_s / self.max_age_s).clamp(0.0, 1.0)
        }
    }
}

fn push_particle_capped(particles: &mut Vec<SportParticle>, p: SportParticle) {
    if particles.len() >= MAX_SPORT_PARTICLES {
        particles.remove(0);
    }
    particles.push(p);
}

fn step_particles(particles: &mut Vec<SportParticle>, dt: f32) {
    let mut i = 0;
    while i < particles.len() {
        let p = &mut particles[i];
        p.age_s += dt;
        if p.age_s >= p.max_age_s {
            particles.swap_remove(i);
            continue;
        }
        let drag = match p.kind {
            SportParticleKind::SnowRoosterTail | SportParticleKind::LandPowderBurst => 2.2,
            SportParticleKind::UberSpeedTrail => 0.8,
            SportParticleKind::GrindSpark => 1.1,
        };
        let grav = match p.kind {
            SportParticleKind::UberSpeedTrail => 0.5,
            SportParticleKind::GrindSpark => GRAVITY_MPS2 * 0.9,
            SportParticleKind::SnowRoosterTail | SportParticleKind::LandPowderBurst => {
                GRAVITY_MPS2 * 0.55
            }
        };
        let damp = (1.0 - drag * dt).clamp(0.0, 1.0);
        p.velocity[0] *= damp;
        p.velocity[1] = p.velocity[1] * damp - grav * dt;
        p.velocity[2] *= damp;
        p.position = v3_add(p.position, v3_scale(p.velocity, dt));
        p.alpha = (1.0 - p.age_norm()).powf(1.3);
        i += 1;
    }
}

// ============================================================================
// 3. X-Tricky Alpine Snowboarding Mode (Zone 5: XTrickyPeak)
// ============================================================================

/// Alpine mountain slope surface model descending from Zone 5 `XTrickyPeak` `[220, 95, 180]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlpineSlopeProfile {
    /// Summit origin `[220, 95, 180]`.
    pub peak_origin: [f32; 3],
    /// Horizontal unit downhill vector along the alpine run.
    pub downhill_dir: [f32; 3],
    /// Horizontal unit lateral vector perpendicular to `downhill_dir`.
    pub lateral_dir: [f32; 3],
    /// Average downhill slope tangent (`rise / run`, e.g. `0.36` ≈ `20°`).
    pub slope_grade: f32,
    /// Distance down-run in meters where the alpine cliff drop-off begins (Wingsuit launch lip).
    pub cliff_lip_run_m: f32,
}

impl Default for AlpineSlopeProfile {
    fn default() -> Self {
        let downhill_dir = v3_normalize([-0.24, 0.0, -0.97], [0.0, 0.0, -1.0]);
        let lateral_dir = v3_normalize(v3_cross(downhill_dir, [0.0, 1.0, 0.0]), [1.0, 0.0, 0.0]);
        Self {
            peak_origin: XTRICKY_PEAK_ORIGIN,
            downhill_dir,
            lateral_dir,
            slope_grade: 0.36,
            cliff_lip_run_m: 165.0,
        }
    }
}

impl AlpineSlopeProfile {
    /// Project world `(x, z)` into `(run_dist_m, lateral_m)` relative to `peak_origin`.
    #[inline]
    #[must_use]
    pub fn run_coords(&self, x: f32, z: f32) -> (f32, f32) {
        let dx = x - self.peak_origin[0];
        let dz = z - self.peak_origin[2];
        let run = dx * self.downhill_dir[0] + dz * self.downhill_dir[2];
        let lat = dx * self.lateral_dir[0] + dz * self.lateral_dir[2];
        (run, lat)
    }

    /// Convert `(run_dist_m, lateral_m)` into world-space `[x, y, z]` resting on the snowpack.
    #[must_use]
    pub fn world_point_on_snow(&self, run_m: f32, lateral_m: f32) -> [f32; 3] {
        let x =
            self.peak_origin[0] + self.downhill_dir[0] * run_m + self.lateral_dir[0] * lateral_m;
        let z =
            self.peak_origin[2] + self.downhill_dir[2] * run_m + self.lateral_dir[2] * lateral_m;
        let (y, _) = self.sample_height_and_normal(x, z);
        [x, y, z]
    }

    /// Sample snowpack elevation `y` and outward unit normal at world `(x, z)`.
    /// Beyond `cliff_lip_run_m`, the terrain plunges sharply into the coastal canyon for
    /// seamless Wingsuit (`X`) cliff deployment!
    #[must_use]
    pub fn sample_height_and_normal(&self, x: f32, z: f32) -> (f32, [f32; 3]) {
        let (run, lat) = self.run_coords(x, z);
        let base_y = if run <= self.cliff_lip_run_m {
            let gentle_undulation = (run * 0.045).sin() * 1.4;
            let banked_halfpipe = (lat / 36.0).powi(2) * 3.8;
            self.peak_origin[1] - run.max(-20.0) * self.slope_grade
                + gentle_undulation
                + banked_halfpipe
        } else {
            let over = run - self.cliff_lip_run_m;
            let lip_y = self.peak_origin[1] - self.cliff_lip_run_m * self.slope_grade
                + (self.cliff_lip_run_m * 0.045).sin() * 1.4;
            (lip_y - over * 2.8).max(4.0)
        };

        // Finite-difference normal.
        let eps = 0.25;
        let (run_px, lat_px) = self.run_coords(x + eps, z);
        let (run_pz, lat_pz) = self.run_coords(x, z + eps);
        let y_px = self.eval_height_fast(run_px, lat_px);
        let y_pz = self.eval_height_fast(run_pz, lat_pz);
        let dydx = (y_px - base_y) / eps;
        let dydz = (y_pz - base_y) / eps;
        let normal = v3_normalize([-dydx, 1.0, -dydz], [0.0, 1.0, 0.0]);
        (base_y, normal)
    }

    fn eval_height_fast(&self, run: f32, lat: f32) -> f32 {
        if run <= self.cliff_lip_run_m {
            let gentle_undulation = (run * 0.045).sin() * 1.4;
            let banked_halfpipe = (lat / 36.0).powi(2) * 3.8;
            self.peak_origin[1] - run.max(-20.0) * self.slope_grade
                + gentle_undulation
                + banked_halfpipe
        } else {
            let over = run - self.cliff_lip_run_m;
            let lip_y = self.peak_origin[1] - self.cliff_lip_run_m * self.slope_grade
                + (self.cliff_lip_run_m * 0.045).sin() * 1.4;
            (lip_y - over * 2.8).max(4.0)
        }
    }

    /// Returns `true` once the rider has cleared the alpine cliff lip (ideal Wingsuit handoff zone).
    #[inline]
    #[must_use]
    pub fn is_past_cliff_lip(&self, pos: [f32; 3]) -> bool {
        let (run, _) = self.run_coords(pos[0], pos[2]);
        run >= self.cliff_lip_run_m - 2.0
    }
}

/// Placed alpine snow kicker ramp for X-Tricky big-air launches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowKicker {
    /// Kicker identifier (`0..3`).
    pub id: u8,
    /// Display name for HUD callouts & world props.
    pub name: &'static str,
    /// World-space base entry center `[x, y, z]`.
    pub base_pos: [f32; 3],
    /// Unit horizontal forward direction along the kicker deck.
    pub forward_dir: [f32; 3],
    /// Ramp width in meters.
    pub width_m: f32,
    /// Ramp horizontal length from base to launch lip in meters.
    pub length_m: f32,
    /// Vertical height of the launch lip above the snowpack in meters.
    pub lip_height_m: f32,
    /// Launch angle at the lip in radians (e.g. `0.52 rad` ≈ `30°`).
    pub launch_angle_rad: f32,
}

impl SnowKicker {
    /// Horizontal right vector perpendicular to `forward_dir`.
    #[inline]
    #[must_use]
    pub fn right_dir(&self) -> [f32; 3] {
        v3_normalize(v3_cross(self.forward_dir, [0.0, 1.0, 0.0]), [1.0, 0.0, 0.0])
    }

    /// Evaluate whether `(x, z)` lies on this kicker ramp, returning `(u_along_01, ramp_height_offset_m)`.
    #[must_use]
    pub fn sample_offset(&self, x: f32, z: f32) -> Option<(f32, f32)> {
        let rel = [x - self.base_pos[0], 0.0, z - self.base_pos[2]];
        let along = v3_dot(rel, self.forward_dir);
        if along < 0.0 || along > self.length_m {
            return None;
        }
        let lat = v3_dot(rel, self.right_dir());
        if lat.abs() > self.width_m * 0.5 {
            return None;
        }
        let u = (along / self.length_m).clamp(0.0, 1.0);
        // Smooth concave upward curve (`u^1.75`) for crisp big-air pop.
        let h = self.lip_height_m * u.powf(1.75);
        Some((u, h))
    }

    /// Build a 3D snow kicker ramp mesh (curved launch deck, lip face, and snow side banks).
    #[must_use]
    pub fn build_mesh(&self, slope: &AlpineSlopeProfile) -> SportPropMesh {
        let mut mesh = SportPropMesh {
            label: self.name,
            vertices: Vec::with_capacity(96),
            indices: Vec::with_capacity(144),
        };
        let segs = 8usize;
        let half_w = self.width_m * 0.5;
        let right = self.right_dir();
        let snow_top = [0.94, 0.97, 1.0, 1.0];
        let snow_side = [0.76, 0.86, 0.96, 1.0];

        let mut left_top = Vec::with_capacity(segs + 1);
        let mut right_top = Vec::with_capacity(segs + 1);
        let mut left_base = Vec::with_capacity(segs + 1);
        let mut right_base = Vec::with_capacity(segs + 1);

        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let along = u * self.length_m;
            let cx = self.base_pos[0] + self.forward_dir[0] * along;
            let cz = self.base_pos[2] + self.forward_dir[2] * along;
            let h = self.lip_height_m * u.powf(1.75);

            let lx = cx - right[0] * half_w;
            let lz = cz - right[2] * half_w;
            let (ly_g, _) = slope.sample_height_and_normal(lx, lz);
            left_base.push([lx, ly_g - 0.15, lz]);
            left_top.push([lx, ly_g + h, lz]);

            let rx = cx + right[0] * half_w;
            let rz = cz + right[2] * half_w;
            let (ry_g, _) = slope.sample_height_and_normal(rx, rz);
            right_base.push([rx, ry_g - 0.15, rz]);
            right_top.push([rx, ry_g + h, rz]);
        }

        for i in 0..segs {
            let u0 = i as f32 / segs as f32;
            let u1 = (i + 1) as f32 / segs as f32;
            // Curved launch deck.
            mesh.push_quad(
                left_top[i],
                right_top[i],
                right_top[i + 1],
                left_top[i + 1],
                snow_top,
                [0.0, u0],
                [1.0, u1],
            );
            // Left snow bank wall.
            mesh.push_quad(
                left_base[i],
                left_top[i],
                left_top[i + 1],
                left_base[i + 1],
                snow_side,
                [0.0, u0],
                [1.0, u1],
            );
            // Right snow bank wall.
            mesh.push_quad(
                right_top[i],
                right_base[i],
                right_base[i + 1],
                right_top[i + 1],
                snow_side,
                [0.0, u0],
                [1.0, u1],
            );
        }
        // Vertical back face at the launch lip.
        mesh.push_quad(
            left_top[segs],
            right_top[segs],
            right_base[segs],
            left_base[segs],
            snow_side,
            [0.0, 0.0],
            [1.0, 1.0],
        );

        mesh
    }
}

/// Single world-space snowpack carving record stored in the deformable ring buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowCarveMark {
    /// World-space center of the carved trench on the snow surface.
    pub position: [f32; 3],
    /// Unit travel direction along the carve.
    pub forward: [f32; 3],
    /// Unit lateral vector across the snowboard trench.
    pub right: [f32; 3],
    /// Depressed trench depth in meters (`0.04..=0.22`).
    pub trench_depth_m: f32,
    /// Trench half-width in meters (`0.18..=0.38`).
    pub trench_half_width_m: f32,
    /// Displaced outer snow berm height in meters (`0.05..=0.28`).
    pub berm_height_m: f32,
    /// Edge side sign (`-1.0` left / `+1.0` right) indicating which side accumulates the berm.
    pub edge_sign: f32,
    /// Rider speed in `m/s` when the carve mark was stamped.
    pub speed_mps: f32,
    /// Elapsed age of the mark in seconds.
    pub age_s: f32,
}

/// Fixed-capacity ring buffer (`MAX_CARVE_MARKS = 96`) of world-space carved snow trenches.
#[derive(Debug, Clone, PartialEq)]
pub struct SnowCarveRingBuffer {
    slots: [Option<SnowCarveMark>; MAX_CARVE_MARKS],
    head: usize,
    len: usize,
    total_emitted: u64,
}

impl Default for SnowCarveRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl SnowCarveRingBuffer {
    /// Create an empty carving ring buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: [None; MAX_CARVE_MARKS],
            head: 0,
            len: 0,
            total_emitted: 0,
        }
    }

    /// Push a new carve mark, overwriting the oldest mark once `MAX_CARVE_MARKS` is reached.
    pub fn push(&mut self, mark: SnowCarveMark) {
        self.slots[self.head] = Some(mark);
        self.head = (self.head + 1) % MAX_CARVE_MARKS;
        if self.len < MAX_CARVE_MARKS {
            self.len += 1;
        }
        self.total_emitted += 1;
    }

    /// Number of active marks currently stored (`0..=MAX_CARVE_MARKS`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no carve marks have been recorded.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total carve marks emitted over the lifetime of the session.
    #[inline]
    #[must_use]
    pub fn total_emitted(&self) -> u64 {
        self.total_emitted
    }

    /// Return the most recently emitted carve mark, if any.
    #[must_use]
    pub fn latest(&self) -> Option<&SnowCarveMark> {
        if self.len == 0 {
            return None;
        }
        let idx = (self.head + MAX_CARVE_MARKS - 1) % MAX_CARVE_MARKS;
        self.slots[idx].as_ref()
    }

    /// Collect active marks ordered from oldest to newest.
    #[must_use]
    pub fn ordered_marks(&self) -> Vec<SnowCarveMark> {
        let mut out = Vec::with_capacity(self.len);
        let start = if self.len < MAX_CARVE_MARKS {
            0
        } else {
            self.head
        };
        for i in 0..self.len {
            let idx = (start + i) % MAX_CARVE_MARKS;
            if let Some(m) = self.slots[idx] {
                out.push(m);
            }
        }
        out
    }

    /// Advance age on all active carve marks.
    pub fn age_all(&mut self, dt: f32) {
        for mark in self.slots.iter_mut().flatten() {
            mark.age_s += dt;
        }
    }

    /// Export a 3D carved trench + displaced snow berm ribbon mesh for `fernbank_world_props.rs`.
    #[must_use]
    pub fn export_trench_ribbon_mesh(&self) -> SportPropMesh {
        let mut mesh = SportPropMesh {
            label: "xtricky_carved_snow_trench",
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        let marks = self.ordered_marks();
        if marks.len() < 2 {
            return mesh;
        }

        let trench_col = [0.68, 0.82, 0.96, 0.95];
        let berm_col = [0.97, 0.99, 1.0, 1.0];

        for pair in marks.windows(2) {
            let a = pair[0];
            let b = pair[1];
            // Skip disconnected jumps (e.g., landing after big air).
            if v3_len(v3_sub(b.position, a.position)) > 3.5 {
                continue;
            }
            let a_left = v3_add(a.position, v3_scale(a.right, -a.trench_half_width_m));
            let a_mid = [
                a.position[0],
                a.position[1] - a.trench_depth_m,
                a.position[2],
            ];
            let a_right = v3_add(a.position, v3_scale(a.right, a.trench_half_width_m));

            let b_left = v3_add(b.position, v3_scale(b.right, -b.trench_half_width_m));
            let b_mid = [
                b.position[0],
                b.position[1] - b.trench_depth_m,
                b.position[2],
            ];
            let b_right = v3_add(b.position, v3_scale(b.right, b.trench_half_width_m));

            // Depressed V-trench left & right faces.
            mesh.push_quad(
                a_left,
                a_mid,
                b_mid,
                b_left,
                trench_col,
                [0.0, 0.0],
                [0.5, 1.0],
            );
            mesh.push_quad(
                a_mid,
                a_right,
                b_right,
                b_mid,
                trench_col,
                [0.5, 0.0],
                [1.0, 1.0],
            );

            // Displaced snow berm ridge on the outside edge of the carve.
            let sign = if a.edge_sign >= 0.0 { 1.0 } else { -1.0 };
            let a_inner = if sign > 0.0 { a_right } else { a_left };
            let b_inner = if sign > 0.0 { b_right } else { b_left };
            let a_crest = v3_add(
                v3_add(
                    a.position,
                    v3_scale(a.right, sign * (a.trench_half_width_m + 0.24)),
                ),
                [0.0, a.berm_height_m, 0.0],
            );
            let b_crest = v3_add(
                v3_add(
                    b.position,
                    v3_scale(b.right, sign * (b.trench_half_width_m + 0.24)),
                ),
                [0.0, b.berm_height_m, 0.0],
            );
            let a_outer = v3_add(
                a.position,
                v3_scale(a.right, sign * (a.trench_half_width_m + 0.52)),
            );
            let b_outer = v3_add(
                b.position,
                v3_scale(b.right, sign * (b.trench_half_width_m + 0.52)),
            );

            mesh.push_quad(
                a_inner,
                a_crest,
                b_crest,
                b_inner,
                berm_col,
                [0.0, 0.0],
                [0.5, 1.0],
            );
            mesh.push_quad(
                a_crest,
                a_outer,
                b_outer,
                b_crest,
                berm_col,
                [0.5, 0.0],
                [1.0, 1.0],
            );
        }

        mesh
    }
}

/// Mid-air X-Tricky snowboarding tricks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XTrickyTrick {
    Spin360,
    Spin720,
    Spin1080,
    Backflip,
    IndyGrab,
    MethodGrab,
    UberTricky,
}

impl XTrickyTrick {
    /// Display name for HUD trick callouts.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Spin360 => "360 SPIN",
            Self::Spin720 => "720 SPIN",
            Self::Spin1080 => "1080 SUPER SPIN",
            Self::Backflip => "BACKFLIP",
            Self::IndyGrab => "INDY GRAB",
            Self::MethodGrab => "METHOD GRAB",
            Self::UberTricky => "UBER TRICKY!",
        }
    }

    /// Base points awarded for landing this trick cleanly.
    #[must_use]
    pub const fn base_points(self) -> u64 {
        match self {
            Self::Spin360 => 500,
            Self::Spin720 => 1_200,
            Self::Spin1080 => 2_500,
            Self::Backflip => 1_400,
            Self::IndyGrab => 650,
            Self::MethodGrab => 850,
            Self::UberTricky => 4_500,
        }
    }

    /// Boost meter gain (`0.0..=1.0`) when landed cleanly.
    #[must_use]
    pub const fn tricky_meter_gain(self) -> f32 {
        match self {
            Self::Spin360 => 0.18,
            Self::Spin720 => 0.34,
            Self::Spin1080 => 0.55,
            Self::Backflip => 0.36,
            Self::IndyGrab => 0.20,
            Self::MethodGrab => 0.25,
            Self::UberTricky => 0.45,
        }
    }
}

/// Rider state for [`XTrickyLiveSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnowboardState {
    /// Carving down the alpine snowpack.
    Carving,
    /// Airborne after a jump or kicker launch.
    Airborne,
    /// Tumble wipeout recovery after a botched landing.
    Wipeout,
}

/// Per-tick player input snapshot for [`XTrickyLiveSession`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct XTrickyInput {
    /// Steering / carve / air-spin input in `[-1.0, 1.0]` (`A` = `-1`, `D` = `+1`).
    pub steer: f32,
    /// Forward tuck (`W`) for lower drag and faster downhill acceleration.
    pub tuck: bool,
    /// Heel-edge brake / hard snow-spray stop (`S`).
    pub brake_carve: bool,
    /// Holding `Space` crouches to charge jump pop.
    pub jump_held: bool,
    /// Rising edge on `Space` release fires the crouch-charged jump.
    pub jump_released: bool,
    /// Holding `Shift` burns TRICKY / UBER boost for blazing golden-cyan speed trail + extra air.
    pub boost_held: bool,
    /// Mid-air Indy Grab (`Q`).
    pub grab_indy: bool,
    /// Mid-air Method Grab (`E`).
    pub grab_method: bool,
    /// Mid-air signature UBER Tricky (`R`, available when `is_tricky_uber` is true).
    pub uber_trick: bool,
    /// Mid-air pitch flip input in `[-1.0, 1.0]` (`-1` backflip).
    pub flip_pitch: f32,
    /// Request seamless Wingsuit (`X`) deployment when airborne over the alpine cliff.
    pub wingsuit_deploy: bool,
}

/// Seamless takeoff handoff payload from X-Tricky snowboarding into Wingsuit flight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WingsuitHandoff {
    /// World-space handoff position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// World-space velocity `[vx, vy, vz]` in `m/s`.
    pub velocity: [f32; 3],
    /// Heading yaw in radians.
    pub yaw_rad: f32,
    /// Initial glide pitch in radians.
    pub pitch_rad: f32,
}

/// Live X-Tricky Alpine Snowboarding session (Zone 5 `XTrickyPeak`).
#[derive(Debug, Clone)]
pub struct XTrickyLiveSession {
    /// Alpine mountain slope model.
    pub slope: AlpineSlopeProfile,
    /// 3 placed alpine snow kickers descending the run.
    pub kickers: [SnowKicker; 3],
    /// Deformable snowpack carving ring-buffer (`MAX_CARVE_MARKS = 96`).
    pub carve_marks: SnowCarveRingBuffer,
    /// Live 3D VFX particles (snow rooster-tail spray, UBER golden-cyan trail, powder bursts).
    pub particles: Vec<SportParticle>,

    /// Rider world-space position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Rider world-space velocity `[vx, vy, vz]` in `m/s`.
    pub velocity: [f32; 3],
    /// Board heading yaw in radians.
    pub yaw_rad: f32,
    /// Board pitch angle in radians (used for backflips and slope alignment).
    pub pitch_rad: f32,
    /// Board carve edge angle in radians (`-0.92..=0.92`).
    pub edge_angle_rad: f32,
    /// Current rider state.
    pub state: SnowboardState,
    /// Crouch jump charge in `[0.0, 1.0]`.
    pub crouch_charge: f32,
    /// Remaining tumble wipeout recovery timer in seconds.
    pub wipeout_timer_s: f32,

    /// Accumulated mid-air yaw spin in radians.
    pub air_spin_accum_rad: f32,
    /// Accumulated mid-air pitch flip in radians.
    pub air_flip_accum_rad: f32,
    /// Current air time in seconds.
    pub air_time_s: f32,
    /// Highest spin milestone already awarded in the current jump (`0, 1, 2, 3` for 360/720/1080).
    air_spin_tier: u8,
    /// Number of backflips already awarded in the current jump.
    air_backflips: u8,
    /// Currently active mid-air grab or UBER trick.
    pub active_air_trick: Option<XTrickyTrick>,
    /// Hold duration of the current mid-air grab in seconds.
    active_grab_hold_s: f32,
    /// Tricks chained in the current jump/combo.
    pub current_air_tricks: Vec<XTrickyTrick>,

    /// Unbanked combo score.
    pub combo_score: u64,
    /// Active combo multiplier (`>= 1`).
    pub combo_multiplier: u32,
    /// Banked total session score.
    pub total_score: u64,
    /// TRICKY / UBER boost meter in `[0.0, 1.0]`.
    pub tricky_meter: f32,
    /// True once `tricky_meter` reaches full UBER state (stays active until drained below `0.05`).
    pub is_tricky_uber: bool,
    /// True while the player is actively firing boost.
    pub boost_active: bool,
    /// Latest HUD trick callout string.
    pub trick_callout: String,

    /// Distance accumulated since the last snow carve mark was stamped.
    carve_dist_accum_m: f32,
    /// Track whether the rider was on a kicker ramp on the previous tick (for lip launch).
    on_kicker_id: Option<u8>,
    /// Deterministic particle seed counter.
    vfx_seed: u32,
}

impl Default for XTrickyLiveSession {
    fn default() -> Self {
        Self::new()
    }
}

impl XTrickyLiveSession {
    /// Create a new X-Tricky Alpine Snowboarding session at Zone 5 `XTrickyPeak` `[220, 95, 180]`.
    #[must_use]
    pub fn new() -> Self {
        let slope = AlpineSlopeProfile::default();
        let kickers = [
            SnowKicker {
                id: 0,
                name: "xtricky_kicker_upper_ridge",
                base_pos: slope.world_point_on_snow(28.0, 0.0),
                forward_dir: slope.downhill_dir,
                width_m: 8.5,
                length_m: 11.0,
                lip_height_m: 2.6,
                launch_angle_rad: 0.48,
            },
            SnowKicker {
                id: 1,
                name: "xtricky_kicker_mid_canyon",
                base_pos: slope.world_point_on_snow(74.0, -3.5),
                forward_dir: slope.downhill_dir,
                width_m: 10.0,
                length_m: 14.0,
                lip_height_m: 3.8,
                launch_angle_rad: 0.56,
            },
            SnowKicker {
                id: 2,
                name: "xtricky_kicker_cliff_super",
                base_pos: slope.world_point_on_snow(134.0, 2.0),
                forward_dir: slope.downhill_dir,
                width_m: 11.5,
                length_m: 16.0,
                lip_height_m: 4.8,
                launch_angle_rad: 0.62,
            },
        ];

        let start_pos = slope.world_point_on_snow(0.0, 0.0);
        let initial_yaw = slope.downhill_dir[0].atan2(-slope.downhill_dir[2]);

        Self {
            slope,
            kickers,
            carve_marks: SnowCarveRingBuffer::new(),
            particles: Vec::with_capacity(128),
            position: start_pos,
            velocity: v3_scale(slope.downhill_dir, 8.0),
            yaw_rad: initial_yaw,
            pitch_rad: 0.0,
            edge_angle_rad: 0.0,
            state: SnowboardState::Carving,
            crouch_charge: 0.0,
            wipeout_timer_s: 0.0,
            air_spin_accum_rad: 0.0,
            air_flip_accum_rad: 0.0,
            air_time_s: 0.0,
            air_spin_tier: 0,
            air_backflips: 0,
            active_air_trick: None,
            active_grab_hold_s: 0.0,
            current_air_tricks: Vec::new(),
            combo_score: 0,
            combo_multiplier: 1,
            total_score: 0,
            tricky_meter: 0.0,
            is_tricky_uber: false,
            boost_active: false,
            trick_callout: "X-TRICKY PEAK READY".to_string(),
            carve_dist_accum_m: 0.0,
            on_kicker_id: None,
            vfx_seed: 1,
        }
    }

    /// Current rider speed in `km/h`.
    #[inline]
    #[must_use]
    pub fn speed_kmh(&self) -> f32 {
        v3_len(self.velocity) * 3.6
    }

    /// Advance the X-Tricky snowboarding simulation by `dt` seconds.
    /// Returns `Some(WingsuitHandoff)` if the rider deploys the wingsuit (`X`) off the alpine cliff
    /// or while airborne with sufficient clearance.
    pub fn step(&mut self, input: XTrickyInput, dt: f32) -> Option<WingsuitHandoff> {
        let dt = dt.clamp(1e-4, 0.05);
        self.carve_marks.age_all(dt);
        step_particles(&mut self.particles, dt);

        // Update boost activation & drain.
        let can_boost = self.tricky_meter > 0.02;
        self.boost_active = input.boost_held && can_boost && self.state != SnowboardState::Wipeout;
        if self.boost_active {
            let drain = if self.is_tricky_uber { 0.16 } else { 0.24 };
            self.tricky_meter = (self.tricky_meter - drain * dt).max(0.0);
            if self.tricky_meter <= 0.05 {
                self.is_tricky_uber = false;
            }
            self.emit_uber_trail_particles();
        }

        match self.state {
            SnowboardState::Wipeout => {
                self.step_wipeout(dt);
                None
            }
            SnowboardState::Carving => {
                self.step_carving(input, dt);
                None
            }
            SnowboardState::Airborne => self.step_airborne(input, dt),
        }
    }

    fn step_wipeout(&mut self, dt: f32) {
        self.wipeout_timer_s = (self.wipeout_timer_s - dt).max(0.0);
        let damp = (1.0 - 2.6 * dt).clamp(0.0, 1.0);
        self.velocity = v3_scale(self.velocity, damp);
        self.position = v3_add(self.position, v3_scale(self.velocity, dt));
        let (ground_y, _) = self
            .slope
            .sample_height_and_normal(self.position[0], self.position[2]);
        self.position[1] = ground_y;
        self.pitch_rad *= (1.0 - 4.0 * dt).clamp(0.0, 1.0);
        self.edge_angle_rad *= (1.0 - 5.0 * dt).clamp(0.0, 1.0);

        if self.wipeout_timer_s <= 0.0 {
            self.state = SnowboardState::Carving;
            self.pitch_rad = 0.0;
            self.trick_callout = "RECOVERED — KEEP CARVING!".to_string();
        }
    }

    fn step_carving(&mut self, input: XTrickyInput, dt: f32) {
        let steer = input.steer.clamp(-1.0, 1.0);

        // Edge-bite angle smoothly tracks steering input.
        let target_edge = steer * 0.92;
        self.edge_angle_rad += (target_edge - self.edge_angle_rad) * (10.0 * dt).min(1.0);

        // Steering turns board yaw proportional to edge angle & speed.
        let horiz_speed = v3_len_xz(self.velocity);
        let turn_rate = 1.95 * self.edge_angle_rad * (0.45 + 0.55 * (horiz_speed / 16.0).min(1.5));
        self.yaw_rad = wrap_angle_pi(self.yaw_rad + turn_rate * dt);

        let board_fwd = horizontal_forward(self.yaw_rad);
        let board_right = horizontal_right(self.yaw_rad);

        // Sample snowpack + check if riding on one of the 3 alpine snow kickers.
        let (snow_y, snow_normal) = self
            .slope
            .sample_height_and_normal(self.position[0], self.position[2]);
        let mut surface_y = snow_y;
        let mut active_kicker: Option<(usize, f32)> = None;
        for (idx, kicker) in self.kickers.iter().enumerate() {
            if let Some((u, ramp_h)) = kicker.sample_offset(self.position[0], self.position[2]) {
                surface_y = snow_y + ramp_h;
                active_kicker = Some((idx, u));
                break;
            }
        }

        // Gravity projected down the alpine slope.
        let grav = [0.0, -GRAVITY_MPS2, 0.0];
        let grav_n = v3_scale(snow_normal, v3_dot(grav, snow_normal));
        let slope_accel = v3_sub(grav, grav_n);

        // Tuck, boost, and edge-bite forces.
        let mut forward_accel = if input.tuck { 5.2 } else { 2.0 };
        if self.boost_active {
            forward_accel += if self.is_tricky_uber { 14.5 } else { 9.5 };
        }
        if input.brake_carve {
            forward_accel -= 11.0;
        }

        // Decompose velocity into board-aligned forward and lateral slip.
        let mut v_fwd = v3_dot(self.velocity, board_fwd);
        let mut v_lat = v3_dot(self.velocity, board_right);

        let slope_fwd = v3_dot(slope_accel, board_fwd);
        let slope_lat = v3_dot(slope_accel, board_right);

        // Edge-bite strongly resists lateral skidding and converts carve energy cleanly.
        let edge_bite = 3.2 + 9.5 * self.edge_angle_rad.abs();
        let drag_coeff = if input.tuck { 0.008 } else { 0.015 };
        let max_speed = if self.boost_active {
            if self.is_tricky_uber { 44.0 } else { 37.0 }
        } else if input.tuck {
            32.0
        } else {
            26.0
        };

        v_fwd += (slope_fwd + forward_accel - drag_coeff * v_fwd * v_fwd.abs()) * dt;
        v_fwd = v_fwd.clamp(0.0, max_speed);
        v_lat += slope_lat * dt;
        v_lat *= (1.0 - edge_bite * dt).clamp(0.0, 1.0);

        let prev_pos = self.position;
        self.velocity = v3_add(v3_scale(board_fwd, v_fwd), v3_scale(board_right, v_lat));
        self.position[0] += self.velocity[0] * dt;
        self.position[2] += self.velocity[2] * dt;

        // Re-sample surface height at new XZ.
        let (new_snow_y, _) = self
            .slope
            .sample_height_and_normal(self.position[0], self.position[2]);
        let mut new_surface_y = new_snow_y;
        let mut new_kicker: Option<(usize, f32)> = None;
        for (idx, kicker) in self.kickers.iter().enumerate() {
            if let Some((u, ramp_h)) = kicker.sample_offset(self.position[0], self.position[2]) {
                new_surface_y = new_snow_y + ramp_h;
                new_kicker = Some((idx, u));
                break;
            }
        }

        // Crouch-charge jump (`Space`).
        if input.jump_held {
            self.crouch_charge = (self.crouch_charge + 1.45 * dt).min(1.0);
        }

        // Check kicker lip big-air launch!
        let left_kicker_lip = match (self.on_kicker_id, new_kicker) {
            (Some(prev_id), None) => {
                let kicker = self.kickers[prev_id as usize];
                let rel = [
                    self.position[0] - kicker.base_pos[0],
                    0.0,
                    self.position[2] - kicker.base_pos[2],
                ];
                v3_dot(rel, kicker.forward_dir) >= kicker.length_m * 0.85
            }
            (Some(prev_id), Some((cur_id, u))) if prev_id as usize == cur_id && u >= 0.94 => true,
            _ => false,
        };

        let cliff_drop = self.slope.is_past_cliff_lip(self.position) && v_fwd > 8.0;

        if left_kicker_lip {
            let kicker = self.kickers[self.on_kicker_id.unwrap_or(0) as usize];
            let boost_air = if self.boost_active { 1.28 } else { 1.0 };
            let speed = v_fwd.max(14.0);
            let launch_vy =
                (speed * kicker.launch_angle_rad.sin() + 4.8 + self.crouch_charge * 3.8)
                    * boost_air;
            let launch_fwd = (speed * kicker.launch_angle_rad.cos())
                * (if self.boost_active { 1.12 } else { 1.0 });
            self.velocity = [
                board_fwd[0] * launch_fwd,
                launch_vy,
                board_fwd[2] * launch_fwd,
            ];
            self.position[1] = surface_y + 0.35;
            self.enter_airborne();
            self.trick_callout = format!("BIG AIR — {}!", kicker.name.to_uppercase());
            self.on_kicker_id = None;
            return;
        }

        if input.jump_released {
            let boost_air = if self.boost_active { 1.22 } else { 1.0 };
            let kicker_bonus = if active_kicker.is_some() { 2.8 } else { 0.0 };
            let jump_vy = (6.2 + self.crouch_charge * 4.4 + kicker_bonus) * boost_air;
            self.velocity[1] = jump_vy;
            self.position[1] = new_surface_y + 0.15;
            self.enter_airborne();
            self.on_kicker_id = None;
            return;
        }

        if cliff_drop {
            self.position[1] = surface_y + 0.2;
            self.velocity[1] = 2.0;
            self.enter_airborne();
            self.trick_callout = "ALPINE CLIFF DROP — PRESS [X] FOR WINGSUIT!".to_string();
            self.on_kicker_id = None;
            return;
        }

        self.position[1] = new_surface_y;
        self.velocity[1] = (new_surface_y - surface_y) / dt;
        self.pitch_rad = 0.0;
        self.on_kicker_id = new_kicker.map(|(id, _)| id as u8);

        // Stamp deformable snowpack carve mark & emit 3D rooster-tail spray particles!
        let step_dist = v3_len(v3_sub(self.position, prev_pos));
        self.carve_dist_accum_m += step_dist;
        if self.carve_dist_accum_m >= 0.55 && v_fwd > 2.5 {
            self.carve_dist_accum_m = 0.0;
            let edge_abs = self.edge_angle_rad.abs();
            let depth = (0.04 + 0.18 * edge_abs * (v_fwd / 22.0).min(1.2)).clamp(0.04, 0.22);
            let berm = (0.05 + 0.23 * edge_abs * (v_fwd / 20.0).min(1.3)).clamp(0.05, 0.28);
            self.carve_marks.push(SnowCarveMark {
                position: self.position,
                forward: board_fwd,
                right: board_right,
                trench_depth_m: depth,
                trench_half_width_m: 0.22 + 0.14 * edge_abs,
                berm_height_m: berm,
                edge_sign: if self.edge_angle_rad >= 0.0 {
                    1.0
                } else {
                    -1.0
                },
                speed_mps: v_fwd,
                age_s: 0.0,
            });
        }

        // Rooster-tail snow spray proportional to |edge_angle| * speed.
        let spray_intensity = self.edge_angle_rad.abs() * v_fwd;
        if spray_intensity > 2.2 {
            let count = ((spray_intensity / 5.5).ceil() as usize).clamp(1, 4);
            let out_sign = if self.edge_angle_rad >= 0.0 {
                1.0
            } else {
                -1.0
            };
            for _ in 0..count {
                self.vfx_seed = self.vfx_seed.wrapping_add(1);
                let r1 = det_hash01(self.vfx_seed);
                let r2 = det_hash01(self.vfx_seed.wrapping_mul(17));
                let tail_pos = v3_sub(self.position, v3_scale(board_fwd, 0.75));
                let spray_vel = [
                    board_right[0] * out_sign * (3.2 + r1 * 4.5) - board_fwd[0] * (1.8 + r2 * 2.5),
                    2.0 + r2 * 3.6 + (spray_intensity * 0.12).min(3.5),
                    board_right[2] * out_sign * (3.2 + r1 * 4.5) - board_fwd[2] * (1.8 + r2 * 2.5),
                ];
                push_particle_capped(
                    &mut self.particles,
                    SportParticle {
                        position: [tail_pos[0], tail_pos[1] + 0.18, tail_pos[2]],
                        velocity: spray_vel,
                        size_m: 0.24 + r1 * 0.26,
                        alpha: 0.88,
                        color_rgba: [0.95, 0.98, 1.0, 0.9],
                        age_s: 0.0,
                        max_age_s: 0.45 + r2 * 0.35,
                        kind: SportParticleKind::SnowRoosterTail,
                    },
                );
            }
        }
    }

    fn enter_airborne(&mut self) {
        self.state = SnowboardState::Airborne;
        self.crouch_charge = 0.0;
        self.air_spin_accum_rad = 0.0;
        self.air_flip_accum_rad = 0.0;
        self.air_time_s = 0.0;
        self.air_spin_tier = 0;
        self.air_backflips = 0;
        self.active_air_trick = None;
        self.active_grab_hold_s = 0.0;
        self.current_air_tricks.clear();
    }

    fn step_airborne(&mut self, input: XTrickyInput, dt: f32) -> Option<WingsuitHandoff> {
        self.air_time_s += dt;
        self.velocity[1] -= GRAVITY_MPS2 * dt;
        self.position = v3_add(self.position, v3_scale(self.velocity, dt));

        let (ground_y, _) = self
            .slope
            .sample_height_and_normal(self.position[0], self.position[2]);
        let altitude_agl = self.position[1] - ground_y;

        // Seamless Wingsuit (`X`) cliff handoff!
        if input.wingsuit_deploy
            && (altitude_agl >= 3.5 || self.slope.is_past_cliff_lip(self.position))
        {
            self.trick_callout = "WINGSUIT DEPLOYED FROM ALPINE CLIFF!".to_string();
            return Some(WingsuitHandoff {
                position: self.position,
                velocity: self.velocity,
                yaw_rad: self.yaw_rad,
                pitch_rad: -0.18,
            });
        }

        // Mid-air spins (`Spin 360 / 720 / 1080`).
        let spin_rate = if self.boost_active { 7.6 } else { 6.2 };
        let dyaw = input.steer.clamp(-1.0, 1.0) * spin_rate * dt;
        self.yaw_rad = wrap_angle_pi(self.yaw_rad + dyaw);
        self.air_spin_accum_rad += dyaw.abs();

        let spin_deg = self.air_spin_accum_rad.to_degrees();
        if spin_deg >= 300.0 && self.air_spin_tier < 1 {
            self.air_spin_tier = 1;
            self.register_air_trick(XTrickyTrick::Spin360);
        } else if spin_deg >= 660.0 && self.air_spin_tier < 2 {
            self.air_spin_tier = 2;
            self.register_air_trick(XTrickyTrick::Spin720);
        } else if spin_deg >= 1020.0 && self.air_spin_tier < 3 {
            self.air_spin_tier = 3;
            self.register_air_trick(XTrickyTrick::Spin1080);
        }

        // Mid-air backflip.
        let flip_rate = 5.4;
        let dpitch = input.flip_pitch.clamp(-1.0, 1.0) * flip_rate * dt;
        self.pitch_rad = wrap_angle_pi(self.pitch_rad + dpitch);
        if dpitch < 0.0 {
            self.air_flip_accum_rad += dpitch.abs();
            let completed_flips = ((self.air_flip_accum_rad + 0.65) / TAU).floor() as u8;
            if completed_flips > self.air_backflips {
                self.air_backflips = completed_flips;
                self.register_air_trick(XTrickyTrick::Backflip);
            }
        }

        // Mid-air Grabs & Signature UBER Tricky!
        let requested_grab =
            if input.uber_trick && (self.is_tricky_uber || self.tricky_meter >= 0.85) {
                Some(XTrickyTrick::UberTricky)
            } else if input.grab_method {
                Some(XTrickyTrick::MethodGrab)
            } else if input.grab_indy {
                Some(XTrickyTrick::IndyGrab)
            } else {
                None
            };

        if let Some(grab) = requested_grab {
            if self.active_air_trick != Some(grab) {
                self.active_air_trick = Some(grab);
                self.active_grab_hold_s = 0.0;
                self.register_air_trick(grab);
            } else {
                self.active_grab_hold_s += dt;
                self.combo_score += (420.0 * dt) as u64;
            }
        } else {
            self.active_air_trick = None;
            self.active_grab_hold_s = 0.0;
        }

        // Touchdown check.
        if self.position[1] <= ground_y && self.velocity[1] <= 0.0 {
            self.position[1] = ground_y;
            self.resolve_landing();
        }
        None
    }

    fn register_air_trick(&mut self, trick: XTrickyTrick) {
        self.current_air_tricks.push(trick);
        self.combo_score += trick.base_points();
        self.combo_multiplier = (self.current_air_tricks.len() as u32).max(1);
        self.trick_callout = format!(
            "{}  x{}  (+{})",
            trick.label(),
            self.combo_multiplier,
            trick.base_points()
        );
        if trick == XTrickyTrick::UberTricky {
            self.emit_uber_trail_particles();
        }
    }

    fn resolve_landing(&mut self) {
        let pitch_err = self.pitch_rad.abs();
        let clean_landing = pitch_err < 0.85 && self.active_air_trick.is_none();

        if clean_landing {
            let banked = self.combo_score * u64::from(self.combo_multiplier);
            self.total_score += banked;

            // Fill TRICKY / UBER boost meter.
            let mut meter_gain = 0.0_f32;
            for &t in &self.current_air_tricks {
                meter_gain += t.tricky_meter_gain();
            }
            if banked > 0 {
                self.tricky_meter = (self.tricky_meter + meter_gain).min(1.0);
                if self.tricky_meter >= 1.0 {
                    self.is_tricky_uber = true;
                    self.trick_callout = format!("TRICKY UBER! CLEAN LANDING (+{banked})");
                } else {
                    self.trick_callout =
                        format!("CLEAN LANDING x{} (+{banked})", self.combo_multiplier);
                }
                self.emit_landing_powder_burst();
            }
            self.combo_score = 0;
            self.combo_multiplier = 1;
            self.current_air_tricks.clear();
            self.pitch_rad = 0.0;
            self.velocity[1] = 0.0;
            self.state = SnowboardState::Carving;
        } else {
            // Tumble wipeout!
            self.combo_score = 0;
            self.combo_multiplier = 1;
            self.current_air_tricks.clear();
            self.active_air_trick = None;
            self.state = SnowboardState::Wipeout;
            self.wipeout_timer_s = 1.15;
            self.velocity[1] = 0.0;
            self.trick_callout = "WIPEOUT — TUMBLE RECOVERY!".to_string();
            self.emit_landing_powder_burst();
        }
    }

    fn emit_uber_trail_particles(&mut self) {
        for i in 0..2 {
            self.vfx_seed = self.vfx_seed.wrapping_add(1);
            let r = det_hash01(self.vfx_seed);
            // Alternating blazing gold and electric cyan HDR colors.
            let color = if i == 0 {
                [2.4, 1.75, 0.35, 1.0]
            } else {
                [0.25, 2.1, 2.5, 1.0]
            };
            push_particle_capped(
                &mut self.particles,
                SportParticle {
                    position: [
                        self.position[0] + (r - 0.5) * 0.4,
                        self.position[1] + 0.35,
                        self.position[2] + (r - 0.5) * 0.4,
                    ],
                    velocity: [
                        -self.velocity[0] * 0.15,
                        0.6 + r * 1.1,
                        -self.velocity[2] * 0.15,
                    ],
                    size_m: 0.32 + r * 0.18,
                    alpha: 1.0,
                    color_rgba: color,
                    age_s: 0.0,
                    max_age_s: 0.38,
                    kind: SportParticleKind::UberSpeedTrail,
                },
            );
        }
    }

    fn emit_landing_powder_burst(&mut self) {
        for i in 0..8 {
            let angle = (i as f32 / 8.0) * TAU;
            push_particle_capped(
                &mut self.particles,
                SportParticle {
                    position: [self.position[0], self.position[1] + 0.15, self.position[2]],
                    velocity: [angle.cos() * 4.2, 2.6, angle.sin() * 4.2],
                    size_m: 0.42,
                    alpha: 0.9,
                    color_rgba: [0.96, 0.99, 1.0, 0.95],
                    age_s: 0.0,
                    max_age_s: 0.55,
                    kind: SportParticleKind::LandPowderBurst,
                },
            );
        }
    }

    /// Export all 3 alpine snow kicker ramp meshes for `fernbank_world_props.rs`.
    #[must_use]
    pub fn export_kicker_meshes(&self) -> Vec<SportPropMesh> {
        self.kickers
            .iter()
            .map(|k| k.build_mesh(&self.slope))
            .collect()
    }

    /// Export the live carved snow trench & displaced snow berm ribbon mesh.
    #[must_use]
    pub fn export_carved_trench_mesh(&self) -> SportPropMesh {
        self.carve_marks.export_trench_ribbon_mesh()
    }
}

// ============================================================================
// 4. Skate3 Coastal Plaza Mode (Zone 6: SkatePlaza)
// ============================================================================

/// Placed galvanized steel grind rail in Zone 6 `SkatePlaza`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrindRail {
    /// Rail identifier (`0..3`).
    pub id: u8,
    /// Human-readable rail name.
    pub name: &'static str,
    /// Rail top-bar start point `[x, y, z]`.
    pub start: [f32; 3],
    /// Rail top-bar end point `[x, y, z]`.
    pub end: [f32; 3],
    /// Steel bar radius in meters (`0.045`).
    pub radius_m: f32,
    /// Plaza deck elevation under the rail in meters.
    pub deck_y: f32,
}

impl GrindRail {
    /// Length of the steel rail in meters.
    #[inline]
    #[must_use]
    pub fn length_m(&self) -> f32 {
        v3_len(v3_sub(self.end, self.start)).max(0.1)
    }

    /// Unit tangent vector from `start` toward `end`.
    #[inline]
    #[must_use]
    pub fn tangent(&self) -> [f32; 3] {
        v3_normalize(v3_sub(self.end, self.start), [0.0, 0.0, -1.0])
    }

    /// Point on the rail at normalized parameter `t in [0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn point_at(&self, t: f32) -> [f32; 3] {
        let u = t.clamp(0.0, 1.0);
        [
            self.start[0] + (self.end[0] - self.start[0]) * u,
            self.start[1] + (self.end[1] - self.start[1]) * u,
            self.start[2] + (self.end[2] - self.start[2]) * u,
        ]
    }

    /// Project a world position onto the rail segment, returning `(t_01, closest_point, horiz_dist, dy)`.
    #[must_use]
    pub fn project(&self, pos: [f32; 3]) -> (f32, [f32; 3], f32, f32) {
        let ab = v3_sub(self.end, self.start);
        let len_sq = v3_dot(ab, ab).max(1e-5);
        let t = (v3_dot(v3_sub(pos, self.start), ab) / len_sq).clamp(0.0, 1.0);
        let closest = self.point_at(t);
        let horiz_dist = v3_dist_xz(pos, closest);
        let dy = pos[1] - closest[1];
        (t, closest, horiz_dist, dy)
    }

    /// Build a 3D galvanized steel grind rail mesh (hexagonal top bar + stanchion legs).
    #[must_use]
    pub fn build_mesh(&self) -> SportPropMesh {
        let mut mesh = SportPropMesh {
            label: self.name,
            vertices: Vec::with_capacity(64),
            indices: Vec::with_capacity(96),
        };
        let steel = [0.78, 0.82, 0.87, 1.0];
        let dark_steel = [0.36, 0.40, 0.46, 1.0];
        let tang = self.tangent();
        let right = v3_normalize(v3_cross(tang, [0.0, 1.0, 0.0]), [1.0, 0.0, 0.0]);
        let up = v3_normalize(v3_cross(right, tang), [0.0, 1.0, 0.0]);

        // 6-sided steel rail bar.
        let sides = 6usize;
        for i in 0..sides {
            let a0 = (i as f32 / sides as f32) * TAU;
            let a1 = ((i + 1) as f32 / sides as f32) * TAU;
            let off0 = v3_add(
                v3_scale(right, a0.cos() * self.radius_m),
                v3_scale(up, a0.sin() * self.radius_m),
            );
            let off1 = v3_add(
                v3_scale(right, a1.cos() * self.radius_m),
                v3_scale(up, a1.sin() * self.radius_m),
            );
            mesh.push_quad(
                v3_add(self.start, off0),
                v3_add(self.start, off1),
                v3_add(self.end, off1),
                v3_add(self.end, off0),
                steel,
                [0.0, 0.0],
                [1.0, 1.0],
            );
        }

        // Two support stanchion posts near 12% and 88% along the rail.
        for t in [0.12_f32, 0.88_f32] {
            let top = self.point_at(t);
            let bot = [top[0], self.deck_y, top[2]];
            let r = 0.035;
            let c0 = [bot[0] - r, bot[1], bot[2] - r];
            let c1 = [bot[0] + r, bot[1], bot[2] - r];
            let c2 = [bot[0] + r, bot[1], bot[2] + r];
            let c3 = [bot[0] - r, bot[1], bot[2] + r];
            let t0 = [top[0] - r, top[1], top[2] - r];
            let t1 = [top[0] + r, top[1], top[2] - r];
            let t2 = [top[0] + r, top[1], top[2] + r];
            let t3 = [top[0] - r, top[1], top[2] + r];
            mesh.push_quad(c0, c1, t1, t0, dark_steel, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(c1, c2, t2, t1, dark_steel, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(c2, c3, t3, t2, dark_steel, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(c3, c0, t0, t3, dark_steel, [0.0, 0.0], [1.0, 1.0]);
        }

        mesh
    }
}

/// Placed coastal concrete quarter-pipe transition ramp in Zone 6 `SkatePlaza`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuarterPipeRamp {
    /// Ramp identifier.
    pub id: u8,
    /// Human-readable ramp name.
    pub name: &'static str,
    /// Base transition entry center `[x, y, z]`.
    pub base_pos: [f32; 3],
    /// Unit horizontal direction pointing up into the transition wall.
    pub climb_dir: [f32; 3],
    /// Ramp width in meters.
    pub width_m: f32,
    /// Quarter-circle transition radius (= height and horizontal depth) in meters.
    pub radius_m: f32,
}

impl QuarterPipeRamp {
    /// Horizontal right vector perpendicular to `climb_dir`.
    #[inline]
    #[must_use]
    pub fn right_dir(&self) -> [f32; 3] {
        v3_normalize(v3_cross(self.climb_dir, [0.0, 1.0, 0.0]), [1.0, 0.0, 0.0])
    }

    /// Sample quarter-pipe height and transition angle `theta in [0, pi/2]` at `(x, z)`.
    #[must_use]
    pub fn sample_transition(&self, x: f32, z: f32) -> Option<(f32, f32)> {
        let rel = [x - self.base_pos[0], 0.0, z - self.base_pos[2]];
        let along = v3_dot(rel, self.climb_dir);
        if along < 0.0 || along > self.radius_m {
            return None;
        }
        let lat = v3_dot(rel, self.right_dir());
        if lat.abs() > self.width_m * 0.5 {
            return None;
        }
        let sin_t = (along / self.radius_m).clamp(0.0, 1.0);
        let theta = sin_t.asin();
        let height = self.radius_m * (1.0 - theta.cos());
        Some((self.base_pos[1] + height, theta))
    }

    /// Build a 3D concrete quarter-pipe transition ramp mesh with steel coping bar.
    #[must_use]
    pub fn build_mesh(&self) -> SportPropMesh {
        let mut mesh = SportPropMesh {
            label: self.name,
            vertices: Vec::with_capacity(96),
            indices: Vec::with_capacity(144),
        };
        let segs = 8usize;
        let half_w = self.width_m * 0.5;
        let right = self.right_dir();
        let concrete = [0.76, 0.75, 0.72, 1.0];
        let coping = [0.85, 0.88, 0.92, 1.0];

        let mut left_curve = Vec::with_capacity(segs + 1);
        let mut right_curve = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let theta = (i as f32 / segs as f32) * FRAC_PI_2;
            let along = self.radius_m * theta.sin();
            let h = self.radius_m * (1.0 - theta.cos());
            let center = [
                self.base_pos[0] + self.climb_dir[0] * along,
                self.base_pos[1] + h,
                self.base_pos[2] + self.climb_dir[2] * along,
            ];
            left_curve.push(v3_sub(center, v3_scale(right, half_w)));
            right_curve.push(v3_add(center, v3_scale(right, half_w)));
        }

        for i in 0..segs {
            let u0 = i as f32 / segs as f32;
            let u1 = (i + 1) as f32 / segs as f32;
            mesh.push_quad(
                left_curve[i],
                right_curve[i],
                right_curve[i + 1],
                left_curve[i + 1],
                concrete,
                [0.0, u0],
                [1.0, u1],
            );
        }

        // Top flat deck + coping strip behind the lip.
        let deck_depth = 1.4;
        let l_lip = left_curve[segs];
        let r_lip = right_curve[segs];
        let l_back = v3_add(l_lip, v3_scale(self.climb_dir, deck_depth));
        let r_back = v3_add(r_lip, v3_scale(self.climb_dir, deck_depth));
        mesh.push_quad(l_lip, r_lip, r_back, l_back, coping, [0.0, 0.0], [1.0, 1.0]);

        // Back vertical wall.
        let l_bot = [l_back[0], self.base_pos[1], l_back[2]];
        let r_bot = [r_back[0], self.base_pos[1], r_back[2]];
        mesh.push_quad(
            l_back,
            r_back,
            r_bot,
            l_bot,
            concrete,
            [0.0, 0.0],
            [1.0, 1.0],
        );

        mesh
    }
}

/// Decoupled skateboard deck, truck, and wheel transform for 120 Hz Skate3 rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkateboardTransform {
    /// World-space deck center position `[x, y, z]`.
    pub position: [f32; 3],
    /// Travel heading yaw in radians.
    pub yaw_rad: f32,
    /// Deck pitch in radians (ollie pop, manual tilt, transition angle).
    pub pitch_rad: f32,
    /// Deck carve roll in radians.
    pub roll_rad: f32,
    /// Decoupled mid-air shuvit yaw spin in radians.
    pub deck_spin_yaw_rad: f32,
    /// Decoupled mid-air kickflip / heelflip roll spin in radians.
    pub deck_flip_roll_rad: f32,
    /// Truck steering angle in radians.
    pub truck_steer_rad: f32,
    /// Cumulative urethane wheel rotation in radians.
    pub wheel_spin_rad: f32,
}

/// Decoupled skater body & feet pose for 120 Hz Skate3 animation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkaterBodyPose {
    /// World-space pelvis/hip anchor `[x, y, z]`.
    pub hip_position: [f32; 3],
    /// Torso yaw in radians.
    pub torso_yaw_rad: f32,
    /// Crouch compression in `[0.0, 1.0]`.
    pub crouch_norm: f32,
    /// Arm balance roll offset in `[-1.0, 1.0]` during grinds and manuals.
    pub arm_balance_tilt: f32,
    /// Front foot local offset relative to board center `[x, y, z]`.
    pub front_foot_local: [f32; 3],
    /// Back foot local offset relative to board center `[x, y, z]`.
    pub back_foot_local: [f32; 3],
    /// Whether the skater is currently riding switch stance.
    pub switch_stance: bool,
}

/// Skate3 trick catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skate3Trick {
    Ollie,
    Kickflip,
    Heelflip,
    Shuvit360,
    BoardslideGrind,
    FiftyFiftyGrind,
    Manual,
    Revert180,
    QuarterPipeAir,
}

impl Skate3Trick {
    /// Display name for HUD callouts.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ollie => "OLLIE",
            Self::Kickflip => "KICKFLIP",
            Self::Heelflip => "HEELFLIP",
            Self::Shuvit360 => "360 SHUVIT",
            Self::BoardslideGrind => "BOARDSLIDE GRIND",
            Self::FiftyFiftyGrind => "50-50 GRIND",
            Self::Manual => "MANUAL",
            Self::Revert180 => "180° REVERT",
            Self::QuarterPipeAir => "QUARTER-PIPE AIR",
        }
    }

    /// Base points for landing this trick cleanly.
    #[must_use]
    pub const fn base_points(self) -> u64 {
        match self {
            Self::Ollie => 250,
            Self::Kickflip => 750,
            Self::Heelflip => 800,
            Self::Shuvit360 => 950,
            Self::BoardslideGrind => 900,
            Self::FiftyFiftyGrind => 850,
            Self::Manual => 400,
            Self::Revert180 => 450,
            Self::QuarterPipeAir => 1_100,
        }
    }
}

/// Live skateboarding physics state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkateState {
    /// Rolling & carving on the coastal plaza concrete or transition ramp.
    Rolling,
    /// Balancing a nose/tail manual on two wheels to extend combos.
    Manual,
    /// Airborne after an Ollie or Quarter-Pipe launch.
    Airborne,
    /// Magnetically locked onto one of the 3 steel grind rails.
    Grinding { rail_id: u8 },
    /// High-speed bail tumble recovery.
    Bail,
}

/// Per-tick player input snapshot for [`Skate3LiveSession`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Skate3Input {
    /// Push forward (`W`).
    pub push: bool,
    /// Foot-brake / slow down (`S`).
    pub brake: bool,
    /// Carve steering / grind-balance counter-steer in `[-1.0, 1.0]` (`A`/`D`).
    pub carve: f32,
    /// Hold `Space` to crouch-load an Ollie.
    pub ollie_held: bool,
    /// Release `Space` to pop the Ollie.
    pub ollie_released: bool,
    /// Mid-air Kickflip (`Q`).
    pub kickflip: bool,
    /// Mid-air Heelflip (`E`).
    pub heelflip: bool,
    /// Mid-air 360 Shuvit (`R`).
    pub shuvit_360: bool,
    /// Manual balance pitch input in `[-1.0, 1.0]` (`!= 0` engages manual on flat ground).
    pub manual_tilt: f32,
    /// Trigger a grounded 180° Revert (`F`).
    pub revert_pressed: bool,
    /// Hold `Shift` to pump quarter-pipe transitions for speed & extra air.
    pub pump_held: bool,
}

/// Live Skate3 Coastal Plaza session (Zone 6 `SkatePlaza` `[-95, 6, -130]`).
#[derive(Debug, Clone)]
pub struct Skate3LiveSession {
    /// Plaza origin `[-95, 6, -130]`.
    pub origin: [f32; 3],
    /// 3 placed steel grind rails.
    pub rails: [GrindRail; 3],
    /// 2 placed concrete quarter-pipe transition ramps.
    pub quarter_pipes: [QuarterPipeRamp; 2],
    /// Live 3D VFX particles (metallic grind sparks + landing puffs).
    pub particles: Vec<SportParticle>,

    /// Decoupled skateboard deck/truck/wheel transform.
    pub board: SkateboardTransform,
    /// Decoupled skater body & feet pose.
    pub body: SkaterBodyPose,
    /// World-space linear velocity `[vx, vy, vz]` in `m/s`.
    pub velocity: [f32; 3],
    /// Current skateboarding state.
    pub state: SkateState,

    /// Crouch-pop Ollie charge in `[0.0, 1.0]`.
    pub ollie_charge: f32,
    /// Grind / Manual balance meter in `[-1.0, 1.0]` (`0.0` is dead center; `|b| >= 1.0` bails).
    pub grind_balance: f32,
    /// Normalized parameter `t in [0, 1]` along the active grind rail.
    grind_t: f32,
    /// Travel direction along the active grind rail (`+1.0` or `-1.0`).
    grind_dir_sign: f32,
    /// Remaining bail tumble recovery timer in seconds.
    pub bail_timer_s: f32,
    /// Cooldown preventing instant re-lock onto the rail just ollied off.
    rail_regrab_cooldown_s: f32,

    /// Active mid-air flip angular velocity around board roll axis (`rad/s`).
    air_flip_vel: f32,
    /// Active mid-air shuvit angular velocity around board yaw axis (`rad/s`).
    air_shuvit_vel: f32,
    /// Remaining target flip angle to complete cleanly (`rad`).
    air_flip_remaining: f32,
    /// Remaining target shuvit angle to complete cleanly (`rad`).
    air_shuvit_remaining: f32,
    /// Push cadence timer in seconds.
    push_cooldown_s: f32,

    /// Unbanked combo score.
    pub combo_score: u64,
    /// Active combo multiplier.
    pub combo_multiplier: u32,
    /// Banked total score.
    pub total_score: u64,
    /// Latest HUD trick callout.
    pub trick_callout: String,
    /// Tricks chained in the current line.
    pub current_line_tricks: Vec<Skate3Trick>,
    /// Deterministic VFX seed.
    vfx_seed: u32,
}

impl Default for Skate3LiveSession {
    fn default() -> Self {
        Self::new()
    }
}

impl Skate3LiveSession {
    /// Create a new Skate3 Coastal Plaza session at Zone 6 `SkatePlaza` `[-95, 6, -130]`.
    #[must_use]
    pub fn new() -> Self {
        let o = SKATE_PLAZA_ORIGIN;
        let deck_y = o[1];

        let rails = [
            GrindRail {
                id: 0,
                name: "skate3_rail_plaza_flatbar",
                start: [o[0], deck_y + 0.62, o[2] - 7.0],
                end: [o[0], deck_y + 0.62, o[2] - 19.0],
                radius_m: 0.045,
                deck_y,
            },
            GrindRail {
                id: 1,
                name: "skate3_rail_coastal_downrail",
                start: [o[0] + 9.5, deck_y + 1.05, o[2] - 6.0],
                end: [o[0] + 9.5, deck_y + 0.48, o[2] - 17.5],
                radius_m: 0.045,
                deck_y,
            },
            GrindRail {
                id: 2,
                name: "skate3_rail_promenade_highbar",
                start: [o[0] - 9.5, deck_y + 0.85, o[2] - 8.5],
                end: [o[0] - 9.5, deck_y + 0.85, o[2] - 21.0],
                radius_m: 0.045,
                deck_y,
            },
        ];

        let quarter_pipes = [
            QuarterPipeRamp {
                id: 0,
                name: "skate3_quarter_pipe_north",
                base_pos: [o[0], deck_y, o[2] - 27.0],
                climb_dir: [0.0, 0.0, -1.0],
                width_m: 14.0,
                radius_m: 2.8,
            },
            QuarterPipeRamp {
                id: 1,
                name: "skate3_quarter_pipe_south",
                base_pos: [o[0], deck_y, o[2] + 10.0],
                climb_dir: [0.0, 0.0, 1.0],
                width_m: 14.0,
                radius_m: 2.8,
            },
        ];

        let board = SkateboardTransform {
            position: [o[0], deck_y + 0.09, o[2]],
            yaw_rad: 0.0, // Facing -Z straight toward Plaza Flatbar & North Quarter-Pipe!
            pitch_rad: 0.0,
            roll_rad: 0.0,
            deck_spin_yaw_rad: 0.0,
            deck_flip_roll_rad: 0.0,
            truck_steer_rad: 0.0,
            wheel_spin_rad: 0.0,
        };

        let body = SkaterBodyPose {
            hip_position: [o[0], deck_y + 0.98, o[2]],
            torso_yaw_rad: 0.0,
            crouch_norm: 0.0,
            arm_balance_tilt: 0.0,
            front_foot_local: [0.0, 0.08, -0.22],
            back_foot_local: [0.0, 0.08, 0.24],
            switch_stance: false,
        };

        Self {
            origin: o,
            rails,
            quarter_pipes,
            particles: Vec::with_capacity(128),
            board,
            body,
            velocity: [0.0, 0.0, 0.0],
            state: SkateState::Rolling,
            ollie_charge: 0.0,
            grind_balance: 0.0,
            grind_t: 0.0,
            grind_dir_sign: 1.0,
            bail_timer_s: 0.0,
            rail_regrab_cooldown_s: 0.0,
            air_flip_vel: 0.0,
            air_shuvit_vel: 0.0,
            air_flip_remaining: 0.0,
            air_shuvit_remaining: 0.0,
            push_cooldown_s: 0.0,
            combo_score: 0,
            combo_multiplier: 1,
            total_score: 0,
            trick_callout: "SKATE3 COASTAL PLAZA READY".to_string(),
            current_line_tricks: Vec::new(),
            vfx_seed: 101,
        }
    }

    /// Current skater speed in `km/h`.
    #[inline]
    #[must_use]
    pub fn speed_kmh(&self) -> f32 {
        v3_len(self.velocity) * 3.6
    }

    /// Advance the 120 Hz Skate3 simulation by `dt` seconds.
    pub fn step(&mut self, input: Skate3Input, dt: f32) {
        let dt = dt.clamp(1e-4, 0.05);
        step_particles(&mut self.particles, dt);
        self.rail_regrab_cooldown_s = (self.rail_regrab_cooldown_s - dt).max(0.0);
        self.push_cooldown_s = (self.push_cooldown_s - dt).max(0.0);

        match self.state {
            SkateState::Bail => self.step_bail(dt),
            SkateState::Rolling => self.step_rolling(input, dt, false),
            SkateState::Manual => self.step_rolling(input, dt, true),
            SkateState::Airborne => self.step_airborne(input, dt),
            SkateState::Grinding { rail_id } => self.step_grinding(rail_id, input, dt),
        }

        self.sync_decoupled_body_pose();
    }

    fn step_bail(&mut self, dt: f32) {
        self.bail_timer_s = (self.bail_timer_s - dt).max(0.0);
        let damp = (1.0 - 3.0 * dt).clamp(0.0, 1.0);
        self.velocity = v3_scale(self.velocity, damp);
        self.board.position = v3_add(self.board.position, v3_scale(self.velocity, dt));
        self.board.position[1] = self.origin[1] + 0.09;
        self.board.deck_flip_roll_rad += 5.5 * dt;
        self.board.deck_spin_yaw_rad += 3.2 * dt;
        self.grind_balance = 0.0;

        if self.bail_timer_s <= 0.0 {
            self.state = SkateState::Rolling;
            self.board.pitch_rad = 0.0;
            self.board.roll_rad = 0.0;
            self.board.deck_flip_roll_rad = 0.0;
            self.board.deck_spin_yaw_rad = 0.0;
            self.trick_callout = "BACK ON BOARD!".to_string();
        }
    }

    fn step_rolling(&mut self, input: Skate3Input, dt: f32, is_manual: bool) {
        let carve = input.carve.clamp(-1.0, 1.0);
        self.board.truck_steer_rad = carve * 0.42;
        self.board.roll_rad = carve * 0.22;

        // 180° Revert!
        if input.revert_pressed && v3_len_xz(self.velocity) > 3.0 && !is_manual {
            self.board.yaw_rad = wrap_angle_pi(self.board.yaw_rad + PI);
            self.body.switch_stance = !self.body.switch_stance;
            self.velocity[0] *= 0.86;
            self.velocity[2] *= 0.86;
            self.record_trick(Skate3Trick::Revert180);
            if self.combo_score > 0 {
                // Revert cleanly extends or banks a crisp flatground line.
                self.trick_callout = format!(
                    "180° REVERT!  LINE x{} ({})",
                    self.combo_multiplier, self.combo_score
                );
            }
        }

        let fwd = horizontal_forward(self.board.yaw_rad);
        let speed_signed = v3_dot(self.velocity, fwd);

        // Steer board yaw proportional to truck steer angle & rolling speed.
        let turn = carve * 2.4 * (speed_signed.abs() / 9.0).clamp(0.25, 1.35);
        self.board.yaw_rad = wrap_angle_pi(self.board.yaw_rad + turn * dt);
        let fwd = horizontal_forward(self.board.yaw_rad);

        let mut speed = speed_signed;
        if input.push && self.push_cooldown_s <= 0.0 && speed < 13.5 {
            speed = (speed + 3.4).min(13.5);
            self.push_cooldown_s = 0.28;
        }
        if input.brake {
            speed = (speed - 11.5 * dt).max(0.0);
        } else {
            // Smooth urethane bearing roll friction.
            speed *= (1.0 - 0.16 * dt).clamp(0.0, 1.0);
        }

        // Check if entering / riding a Quarter-Pipe Transition Ramp.
        let mut on_qp: Option<(usize, f32, f32)> = None;
        for (idx, qp) in self.quarter_pipes.iter().enumerate() {
            if let Some((y, theta)) =
                qp.sample_transition(self.board.position[0], self.board.position[2])
            {
                on_qp = Some((idx, y, theta));
                break;
            }
        }

        if let Some((qp_idx, qp_y, theta)) = on_qp {
            let qp = self.quarter_pipes[qp_idx];
            // Transition pump adds speed when holding Shift!
            if input.pump_held {
                speed = (speed + 4.8 * dt).min(18.5);
            }
            // Gravity pulls down the curved wall.
            let climbing = v3_dot(fwd, qp.climb_dir) > 0.0;
            let grav_along = GRAVITY_MPS2 * theta.sin();
            if climbing {
                speed -= grav_along * dt;
            } else {
                speed += grav_along * dt;
            }
            self.board.pitch_rad = if climbing { theta } else { -theta };
            self.board.position[1] = qp_y + 0.09;

            // Launch cleanly off the quarter-pipe coping lip!
            if climbing && theta > 1.15 && speed > 4.5 {
                let pump_bonus = if input.pump_held { 1.24 } else { 1.0 };
                let launch_vy = (speed * 0.92 + 3.2) * pump_bonus;
                let back_off = v3_scale(qp.climb_dir, -1.2);
                self.velocity = [back_off[0], launch_vy, back_off[2]];
                self.board.position[1] = qp.base_pos[1] + qp.radius_m + 0.22;
                self.enter_airborne();
                self.record_trick(Skate3Trick::QuarterPipeAir);
                return;
            }
        } else {
            self.board.position[1] = self.origin[1] + 0.09;
            self.board.pitch_rad = if is_manual {
                input.manual_tilt.clamp(-1.0, 1.0) * 0.26
            } else {
                0.0
            };
        }

        self.velocity = [fwd[0] * speed, 0.0, fwd[2] * speed];
        self.board.position[0] += self.velocity[0] * dt;
        self.board.position[2] += self.velocity[2] * dt;
        self.board.wheel_spin_rad += (speed / 0.028) * dt;

        // Manual balance management.
        if is_manual {
            let drift = (self.grind_balance.signum() * 0.55
                + (self.board.wheel_spin_rad * 0.3).sin() * 0.35)
                * dt;
            self.grind_balance += drift + input.manual_tilt.clamp(-1.0, 1.0) * 1.35 * dt;
            self.combo_score += (260.0 * dt) as u64;
            if self.grind_balance.abs() >= 1.0 {
                self.trigger_bail("MANUAL OVER-TIP BAIL!");
                return;
            }
            if input.manual_tilt.abs() < 0.05 {
                self.bank_combo("CLEAN MANUAL");
                self.state = SkateState::Rolling;
                self.grind_balance = 0.0;
            }
        } else if input.manual_tilt.abs() > 0.35 && on_qp.is_none() && speed.abs() > 2.0 {
            self.state = SkateState::Manual;
            self.grind_balance = 0.0;
            self.record_trick(Skate3Trick::Manual);
        } else {
            self.grind_balance = 0.0;
        }

        // Crouch-pop Ollie (`Space`).
        if input.ollie_held {
            self.ollie_charge = (self.ollie_charge + 2.2 * dt).min(1.0);
        }
        if input.ollie_released {
            let pop_vy = 5.4 + self.ollie_charge * 2.6;
            self.velocity[1] = pop_vy;
            self.board.pitch_rad = 0.32;
            self.enter_airborne();
            self.record_trick(Skate3Trick::Ollie);
        }
    }

    fn enter_airborne(&mut self) {
        self.state = SkateState::Airborne;
        self.ollie_charge = 0.0;
        self.grind_balance = 0.0;
        self.air_flip_vel = 0.0;
        self.air_shuvit_vel = 0.0;
        self.air_flip_remaining = 0.0;
        self.air_shuvit_remaining = 0.0;
    }

    fn step_airborne(&mut self, input: Skate3Input, dt: f32) {
        self.velocity[1] -= GRAVITY_MPS2 * dt;
        self.board.position = v3_add(self.board.position, v3_scale(self.velocity, dt));
        self.board.yaw_rad =
            wrap_angle_pi(self.board.yaw_rad + input.carve.clamp(-1.0, 1.0) * 3.6 * dt);
        self.board.pitch_rad *= (1.0 - 4.0 * dt).clamp(0.0, 1.0);

        // Trigger mid-air Kickflip (`Q`), Heelflip (`E`), or 360 Shuvit (`R`).
        if input.kickflip && self.air_flip_remaining <= 0.05 {
            self.air_flip_vel = 13.8;
            self.air_flip_remaining = TAU;
            self.record_trick(Skate3Trick::Kickflip);
        } else if input.heelflip && self.air_flip_remaining <= 0.05 {
            self.air_flip_vel = -13.8;
            self.air_flip_remaining = TAU;
            self.record_trick(Skate3Trick::Heelflip);
        }

        if input.shuvit_360 && self.air_shuvit_remaining <= 0.05 {
            self.air_shuvit_vel = 13.0;
            self.air_shuvit_remaining = TAU;
            self.record_trick(Skate3Trick::Shuvit360);
        }

        // Advance decoupled board flip/shuvit spins.
        if self.air_flip_remaining > 0.0 {
            let step = (self.air_flip_vel.abs() * dt).min(self.air_flip_remaining);
            self.board.deck_flip_roll_rad += step * self.air_flip_vel.signum();
            self.air_flip_remaining -= step;
            if self.air_flip_remaining <= 1e-3 {
                self.board.deck_flip_roll_rad = 0.0;
                self.air_flip_vel = 0.0;
                self.air_flip_remaining = 0.0;
            }
        }
        if self.air_shuvit_remaining > 0.0 {
            let step = (self.air_shuvit_vel.abs() * dt).min(self.air_shuvit_remaining);
            self.board.deck_spin_yaw_rad += step * self.air_shuvit_vel.signum();
            self.air_shuvit_remaining -= step;
            if self.air_shuvit_remaining <= 1e-3 {
                self.board.deck_spin_yaw_rad = 0.0;
                self.air_shuvit_vel = 0.0;
                self.air_shuvit_remaining = 0.0;
            }
        }

        // Automatic magnetic lock-on to the 3 placed steel Grind Rails!
        if self.rail_regrab_cooldown_s <= 0.0 && self.velocity[1] <= 3.5 {
            for rail in &self.rails {
                let (t, closest, horiz_dist, dy) = rail.project(self.board.position);
                if t > 0.02 && t < 0.98 && horiz_dist <= 0.95 && (-0.35..=0.85).contains(&dy) {
                    let tang = rail.tangent();
                    let along_v = v3_dot(self.velocity, tang);
                    let dir_sign = if along_v >= 0.0 { 1.0 } else { -1.0 };
                    let grind_speed = along_v.abs().max(v3_len_xz(self.velocity)).max(6.5);

                    self.state = SkateState::Grinding { rail_id: rail.id };
                    self.grind_t = t;
                    self.grind_dir_sign = dir_sign;
                    self.grind_balance = 0.0;
                    self.board.position =
                        [closest[0], closest[1] + rail.radius_m + 0.06, closest[2]];
                    self.board.deck_flip_roll_rad = 0.0;
                    self.board.deck_spin_yaw_rad = 0.0;
                    self.air_flip_remaining = 0.0;
                    self.air_shuvit_remaining = 0.0;
                    self.velocity = v3_scale(tang, dir_sign * grind_speed);

                    let rail_yaw = (tang[0] * dir_sign).atan2(-(tang[2] * dir_sign));
                    let angle_diff = wrap_angle_pi(self.board.yaw_rad - rail_yaw).abs();
                    let grind_trick = if angle_diff > 0.65 {
                        Skate3Trick::BoardslideGrind
                    } else {
                        Skate3Trick::FiftyFiftyGrind
                    };
                    self.board.yaw_rad = if grind_trick == Skate3Trick::BoardslideGrind {
                        wrap_angle_pi(rail_yaw + FRAC_PI_2)
                    } else {
                        rail_yaw
                    };
                    self.record_trick(grind_trick);
                    self.emit_grind_sparks(tang);
                    return;
                }
            }
        }

        // Ground / Quarter-Pipe landing check.
        let mut floor_y = self.origin[1] + 0.09;
        for qp in &self.quarter_pipes {
            if let Some((qy, _)) =
                qp.sample_transition(self.board.position[0], self.board.position[2])
            {
                floor_y = floor_y.max(qy + 0.09);
            }
        }

        if self.board.position[1] <= floor_y && self.velocity[1] <= 0.0 {
            self.board.position[1] = floor_y;
            self.velocity[1] = 0.0;

            let mid_flip_botched =
                self.air_flip_remaining > 0.55 || self.air_shuvit_remaining > 0.55;
            if mid_flip_botched {
                self.trigger_bail("PRIMO BAIL — UNFINISHED FLIP!");
            } else {
                self.board.deck_flip_roll_rad = 0.0;
                self.board.deck_spin_yaw_rad = 0.0;
                if input.manual_tilt.abs() > 0.35 {
                    self.state = SkateState::Manual;
                    self.record_trick(Skate3Trick::Manual);
                } else {
                    self.bank_combo("CLEAN LANDING");
                    self.state = SkateState::Rolling;
                }
            }
        }
    }

    fn step_grinding(&mut self, rail_id: u8, input: Skate3Input, dt: f32) {
        let rail = self.rails[rail_id as usize];
        let tang = rail.tangent();
        let len = rail.length_m();

        // Maintain brisk rail grind speed with slight metallic friction + slope assist.
        let mut speed = v3_len(self.velocity).max(5.5);
        let slope_assist = -tang[1] * self.grind_dir_sign * GRAVITY_MPS2;
        speed = (speed + (slope_assist - 0.55) * dt).clamp(4.5, 16.5);
        self.velocity = v3_scale(tang, self.grind_dir_sign * speed);

        self.grind_t += (self.grind_dir_sign * speed / len) * dt;
        let pt = rail.point_at(self.grind_t);
        self.board.position = [pt[0], pt[1] + rail.radius_m + 0.06, pt[2]];

        // Live grind balance meter (`-1.0..=1.0`): natural instability countered by `carve` (`A`/`D`).
        let instability = if self.grind_balance.abs() < 0.02 {
            0.38
        } else {
            self.grind_balance.signum() * (0.45 + 0.65 * self.grind_balance.abs())
        };
        self.grind_balance += (instability + input.carve.clamp(-1.0, 1.0) * 1.95) * dt;
        self.combo_score += (480.0 * dt) as u64;

        // Emit metallic grinding sparks!
        self.emit_grind_sparks(tang);

        if self.grind_balance.abs() >= 1.0 {
            self.trigger_bail("RAIL GRIND BAIL!");
            return;
        }

        // Ollie off the rail cleanly!
        if input.ollie_released {
            self.velocity[1] = 5.8;
            self.rail_regrab_cooldown_s = 0.25;
            self.enter_airborne();
            self.trick_callout = "OLLIE OUT OF GRIND!".to_string();
            return;
        }

        // Slide smoothly off the end of the rail into air.
        if self.grind_t <= 0.0 || self.grind_t >= 1.0 {
            self.velocity[1] = 1.8;
            self.rail_regrab_cooldown_s = 0.25;
            self.enter_airborne();
        }
    }

    fn emit_grind_sparks(&mut self, rail_tangent: [f32; 3]) {
        for _ in 0..2 {
            self.vfx_seed = self.vfx_seed.wrapping_add(1);
            let r1 = det_hash01(self.vfx_seed);
            let r2 = det_hash01(self.vfx_seed.wrapping_mul(31));
            let back = v3_scale(rail_tangent, -self.grind_dir_sign * (2.5 + r1 * 3.5));
            push_particle_capped(
                &mut self.particles,
                SportParticle {
                    position: [
                        self.board.position[0],
                        self.board.position[1] - 0.05,
                        self.board.position[2],
                    ],
                    velocity: [
                        back[0] + (r1 - 0.5) * 3.2,
                        1.4 + r2 * 2.8,
                        back[2] + (r2 - 0.5) * 3.2,
                    ],
                    size_m: 0.08 + r1 * 0.06,
                    alpha: 1.0,
                    color_rgba: [2.8, 1.55, 0.32, 1.0],
                    age_s: 0.0,
                    max_age_s: 0.24 + r2 * 0.18,
                    kind: SportParticleKind::GrindSpark,
                },
            );
        }
    }

    fn record_trick(&mut self, trick: Skate3Trick) {
        self.current_line_tricks.push(trick);
        self.combo_score += trick.base_points();
        self.combo_multiplier = (self.current_line_tricks.len() as u32).max(1);
        self.trick_callout = format!(
            "{}  x{}  (+{})",
            trick.label(),
            self.combo_multiplier,
            trick.base_points()
        );
    }

    fn bank_combo(&mut self, prefix: &str) {
        if self.combo_score > 0 {
            let banked = self.combo_score * u64::from(self.combo_multiplier);
            self.total_score += banked;
            self.trick_callout = format!("{prefix} x{} (+{banked})", self.combo_multiplier);
            self.combo_score = 0;
            self.combo_multiplier = 1;
            self.current_line_tricks.clear();
        }
    }

    /// Trigger a high-speed bail tumble recovery (also callable externally on wall collisions).
    pub fn trigger_bail(&mut self, reason: &str) {
        self.state = SkateState::Bail;
        self.bail_timer_s = 1.05;
        self.combo_score = 0;
        self.combo_multiplier = 1;
        self.current_line_tricks.clear();
        self.grind_balance = 0.0;
        self.air_flip_remaining = 0.0;
        self.air_shuvit_remaining = 0.0;
        self.trick_callout = reason.to_string();
    }

    fn sync_decoupled_body_pose(&mut self) {
        let crouch = if self.state == SkateState::Rolling {
            self.ollie_charge * 0.45
        } else if self.state == SkateState::Airborne {
            0.35
        } else {
            0.15
        };
        let hip_y_offset = 0.89 - crouch * 0.28;
        self.body.hip_position = [
            self.board.position[0],
            self.board.position[1] + hip_y_offset,
            self.board.position[2],
        ];
        self.body.torso_yaw_rad = self.board.yaw_rad;
        self.body.crouch_norm = crouch;
        self.body.arm_balance_tilt = self.grind_balance;

        let foot_lift = if self.state == SkateState::Airborne
            && (self.air_flip_remaining > 0.0 || self.air_shuvit_remaining > 0.0)
        {
            0.22
        } else {
            0.08
        };
        let stance_sign = if self.body.switch_stance { -1.0 } else { 1.0 };
        self.body.front_foot_local = [0.0, foot_lift, -0.22 * stance_sign];
        self.body.back_foot_local = [0.0, foot_lift, 0.24 * stance_sign];
    }

    /// Export all 3 galvanized steel grind rail meshes for `fernbank_world_props.rs`.
    #[must_use]
    pub fn export_grind_rail_meshes(&self) -> Vec<SportPropMesh> {
        self.rails.iter().map(GrindRail::build_mesh).collect()
    }

    /// Export all concrete quarter-pipe transition ramp meshes for `fernbank_world_props.rs`.
    #[must_use]
    pub fn export_quarter_pipe_meshes(&self) -> Vec<SportPropMesh> {
        self.quarter_pipes
            .iter()
            .map(QuarterPipeRamp::build_mesh)
            .collect()
    }

    /// Export the live world-transformed skateboard mesh (maple deck, 2 metallic trucks, 4 wheels).
    #[must_use]
    pub fn export_skateboard_mesh(&self) -> SportPropMesh {
        let mut mesh = SportPropMesh {
            label: "skate3_live_skateboard",
            vertices: Vec::with_capacity(96),
            indices: Vec::with_capacity(144),
        };

        let yaw = self.board.yaw_rad + self.board.deck_spin_yaw_rad;
        let pitch = self.board.pitch_rad;
        let roll = self.board.roll_rad + self.board.deck_flip_roll_rad;
        let origin = self.board.position;

        let xform = |local: [f32; 3]| -> [f32; 3] {
            v3_add(origin, rotate_euler_yxz(local, yaw, pitch, roll))
        };

        // Helper to push an oriented local box.
        let mut push_box = |center: [f32; 3], half: [f32; 3], color: [f32; 4]| {
            let [cx, cy, cz] = center;
            let [hx, hy, hz] = half;
            let p000 = xform([cx - hx, cy - hy, cz - hz]);
            let p100 = xform([cx + hx, cy - hy, cz - hz]);
            let p110 = xform([cx + hx, cy + hy, cz - hz]);
            let p010 = xform([cx - hx, cy + hy, cz - hz]);
            let p001 = xform([cx - hx, cy - hy, cz + hz]);
            let p101 = xform([cx + hx, cy - hy, cz + hz]);
            let p111 = xform([cx + hx, cy + hy, cz + hz]);
            let p011 = xform([cx - hx, cy + hy, cz + hz]);

            // Top, bottom, front, back, left, right faces.
            mesh.push_quad(p010, p110, p111, p011, color, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(p001, p101, p100, p000, color, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(p000, p100, p110, p010, color, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(p101, p001, p011, p111, color, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(p001, p000, p010, p011, color, [0.0, 0.0], [1.0, 1.0]);
            mesh.push_quad(p100, p101, p111, p110, color, [0.0, 0.0], [1.0, 1.0]);
        };

        // Grip-tape maple deck (`0.21 m` wide × `0.80 m` long × `0.016 m` thick).
        push_box(
            [0.0, 0.02, 0.0],
            [0.105, 0.008, 0.40],
            [0.14, 0.15, 0.17, 1.0],
        );
        // Two metallic trucks (front & rear axles).
        let truck_col = [0.78, 0.81, 0.86, 1.0];
        push_box([0.0, -0.025, -0.22], [0.095, 0.02, 0.022], truck_col);
        push_box([0.0, -0.025, 0.22], [0.095, 0.02, 0.022], truck_col);
        // Four coastal-cream urethane wheels.
        let wheel_col = [0.96, 0.90, 0.72, 1.0];
        for wz in [-0.22_f32, 0.22_f32] {
            for wx in [-0.10_f32, 0.10_f32] {
                push_box([wx, -0.045, wz], [0.018, 0.028, 0.028], wheel_col);
            }
        }

        mesh
    }
}

// ============================================================================
// 5. Unified Coordinator (`FernbankSportsMode`) & HUD Telemetry
// ============================================================================

/// Active Fernbank action-sports mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActiveSport {
    /// On-foot / standard Fernbank exploration.
    #[default]
    None,
    /// Zone 5 `XTrickyPeak` live alpine snowboarding.
    XTrickySnow,
    /// Zone 6 `SkatePlaza` live coastal skateboarding.
    Skate3,
}

/// Clean HUD telemetry snapshot exported to `fernbank_hud.rs` and `hyper_view.rs`.
#[derive(Debug, Clone, PartialEq)]
pub struct SportsHudTelemetry {
    /// Currently active sport mode.
    pub active_sport: ActiveSport,
    /// Latest trick / status callout banner.
    pub trick_callout: String,
    /// Unbanked combo score.
    pub combo_score: u64,
    /// Active combo multiplier (`>= 1`).
    pub combo_multiplier: u32,
    /// Total banked score for the active sport.
    pub total_score: u64,
    /// TRICKY / UBER boost meter in `[0.0, 1.0]` (`0.0` in Skate3).
    pub tricky_meter: f32,
    /// Current rider speed in `km/h`.
    pub speed_kmh: f32,
    /// Live grind/manual balance in `[-1.0, 1.0]` (`0.0` when not balancing).
    pub grind_balance: f32,
    /// True when X-Tricky UBER mode is charged and ready/active.
    pub is_tricky_uber: bool,
    /// True while airborne.
    pub is_airborne: bool,
    /// True while grinding a steel rail.
    pub is_grinding: bool,
    /// True while recovering from a wipeout or bail.
    pub is_wiped_out: bool,
}

/// Unified Fernbank dual action-sports coordinator (`X-Tricky Snowboarding` + `Skate3 Plaza`).
#[derive(Debug, Clone)]
pub struct FernbankSportsMode {
    /// Currently active action sport.
    pub active_sport: ActiveSport,
    /// Live X-Tricky Alpine Snowboarding session (Zone 5).
    pub xtricky: XTrickyLiveSession,
    /// Live Skate3 Coastal Plaza session (Zone 6).
    pub skate3: Skate3LiveSession,
    /// Pending Wingsuit (`X`) cliff handoff payload emitted when launching off the alpine mountain.
    pub pending_wingsuit_handoff: Option<WingsuitHandoff>,
}

impl Default for FernbankSportsMode {
    fn default() -> Self {
        Self::new()
    }
}

impl FernbankSportsMode {
    /// Create a new unified Fernbank sports coordinator with both zones initialized.
    #[must_use]
    pub fn new() -> Self {
        Self {
            active_sport: ActiveSport::None,
            xtricky: XTrickyLiveSession::new(),
            skate3: Skate3LiveSession::new(),
            pending_wingsuit_handoff: None,
        }
    }

    /// Enter Zone 5 X-Tricky Alpine Snowboarding at `[220, 95, 180]`.
    pub fn enter_xtricky_snow(&mut self) {
        self.xtricky = XTrickyLiveSession::new();
        self.active_sport = ActiveSport::XTrickySnow;
        self.pending_wingsuit_handoff = None;
    }

    /// Enter Zone 6 Skate3 Coastal Plaza at `[-95, 6, -130]`.
    pub fn enter_skate3_plaza(&mut self) {
        self.skate3 = Skate3LiveSession::new();
        self.active_sport = ActiveSport::Skate3;
        self.pending_wingsuit_handoff = None;
    }

    /// Exit any active action-sports mode back to on-foot exploration.
    pub fn exit_sport(&mut self) {
        self.active_sport = ActiveSport::None;
    }

    /// Check whether a world position is within entry proximity of Zone 5 or Zone 6.
    #[must_use]
    pub fn detect_zone_proximity(player_pos: [f32; 3]) -> Option<ActiveSport> {
        if v3_dist_xz(player_pos, XTRICKY_PEAK_ORIGIN) <= ZONE_ENTRY_RADIUS_M {
            Some(ActiveSport::XTrickySnow)
        } else if v3_dist_xz(player_pos, SKATE_PLAZA_ORIGIN) <= ZONE_ENTRY_RADIUS_M {
            Some(ActiveSport::Skate3)
        } else {
            None
        }
    }

    /// Step X-Tricky Alpine Snowboarding when active. If the player deploys the Wingsuit (`X`)
    /// off the alpine cliff, exits snowboarding cleanly and returns `Some(WingsuitHandoff)`.
    pub fn step_xtricky(&mut self, input: XTrickyInput, dt: f32) -> Option<WingsuitHandoff> {
        if self.active_sport != ActiveSport::XTrickySnow {
            return None;
        }
        if let Some(handoff) = self.xtricky.step(input, dt) {
            self.pending_wingsuit_handoff = Some(handoff);
            self.active_sport = ActiveSport::None;
            return Some(handoff);
        }
        None
    }

    /// Step Skate3 Coastal Plaza when active.
    pub fn step_skate3(&mut self, input: Skate3Input, dt: f32) {
        if self.active_sport != ActiveSport::Skate3 {
            return;
        }
        self.skate3.step(input, dt);
    }

    /// Consume any pending alpine-cliff Wingsuit handoff payload.
    pub fn take_wingsuit_handoff(&mut self) -> Option<WingsuitHandoff> {
        self.pending_wingsuit_handoff.take()
    }

    /// Snapshot unified HUD telemetry for `fernbank_hud.rs`.
    #[must_use]
    pub fn hud_telemetry(&self) -> SportsHudTelemetry {
        match self.active_sport {
            ActiveSport::None => SportsHudTelemetry {
                active_sport: ActiveSport::None,
                trick_callout: String::new(),
                combo_score: 0,
                combo_multiplier: 1,
                total_score: self.xtricky.total_score + self.skate3.total_score,
                tricky_meter: 0.0,
                speed_kmh: 0.0,
                grind_balance: 0.0,
                is_tricky_uber: false,
                is_airborne: false,
                is_grinding: false,
                is_wiped_out: false,
            },
            ActiveSport::XTrickySnow => SportsHudTelemetry {
                active_sport: ActiveSport::XTrickySnow,
                trick_callout: self.xtricky.trick_callout.clone(),
                combo_score: self.xtricky.combo_score,
                combo_multiplier: self.xtricky.combo_multiplier,
                total_score: self.xtricky.total_score,
                tricky_meter: self.xtricky.tricky_meter,
                speed_kmh: self.xtricky.speed_kmh(),
                grind_balance: 0.0,
                is_tricky_uber: self.xtricky.is_tricky_uber,
                is_airborne: self.xtricky.state == SnowboardState::Airborne,
                is_grinding: false,
                is_wiped_out: self.xtricky.state == SnowboardState::Wipeout,
            },
            ActiveSport::Skate3 => SportsHudTelemetry {
                active_sport: ActiveSport::Skate3,
                trick_callout: self.skate3.trick_callout.clone(),
                combo_score: self.skate3.combo_score,
                combo_multiplier: self.skate3.combo_multiplier,
                total_score: self.skate3.total_score,
                tricky_meter: 0.0,
                speed_kmh: self.skate3.speed_kmh(),
                grind_balance: self.skate3.grind_balance,
                is_tricky_uber: false,
                is_airborne: self.skate3.state == SkateState::Airborne,
                is_grinding: matches!(self.skate3.state, SkateState::Grinding { .. }),
                is_wiped_out: self.skate3.state == SkateState::Bail,
            },
        }
    }

    /// Borrow active 3D VFX particles for the currently active sport.
    #[must_use]
    pub fn active_particles(&self) -> &[SportParticle] {
        match self.active_sport {
            ActiveSport::None => &[],
            ActiveSport::XTrickySnow => &self.xtricky.particles,
            ActiveSport::Skate3 => &self.skate3.particles,
        }
    }

    /// Export all procedural 3D world prop meshes (3 alpine kickers, carved snow trench ribbon if
    /// present, 3 steel grind rails, 2 concrete quarter-pipes, and live skateboard mesh).
    #[must_use]
    pub fn export_all_world_prop_meshes(&self) -> Vec<SportPropMesh> {
        let mut meshes = Vec::with_capacity(10);
        meshes.extend(self.xtricky.export_kicker_meshes());
        let trench = self.xtricky.export_carved_trench_mesh();
        if !trench.indices.is_empty() {
            meshes.push(trench);
        }
        meshes.extend(self.skate3.export_grind_rail_meshes());
        meshes.extend(self.skate3.export_quarter_pipe_meshes());
        meshes.push(self.skate3.export_skateboard_mesh());
        meshes
    }
}

// ============================================================================
// 6. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xtricky_carving_emits_trench_ring_buffer_and_rooster_tail_spray() {
        let mut snow = XTrickyLiveSession::new();
        let mut saw_spray = false;

        // Carve hard down the alpine mountain for 2.5 seconds at 120 Hz.
        for tick in 0..300 {
            let steer = if (tick / 60) % 2 == 0 { 0.85 } else { -0.85 };
            let input = XTrickyInput {
                steer,
                tuck: true,
                ..Default::default()
            };
            let _ = snow.step(input, SPORTS_SIM_DT);
            if snow
                .particles
                .iter()
                .any(|p| p.kind == SportParticleKind::SnowRoosterTail)
            {
                saw_spray = true;
            }
        }

        assert!(
            snow.carve_marks.len() >= 12,
            "expected carved snowpack marks, got {}",
            snow.carve_marks.len()
        );
        assert!(snow.carve_marks.len() <= MAX_CARVE_MARKS);
        assert!(saw_spray, "expected 3D snow rooster-tail spray particles");

        let trench = snow.export_carved_trench_mesh();
        assert!(
            trench.is_valid_finite(),
            "carved snow trench & berm ribbon mesh must be finite and non-empty"
        );
    }

    #[test]
    fn xtricky_kicker_big_air_tricks_uber_boost_and_clean_landing() {
        let mut snow = XTrickyLiveSession::new();
        // Pre-charge meter close to UBER so landing tricks pushes into full TRICKY UBER.
        snow.tricky_meter = 0.72;

        // Approach Kicker 0 straight downhill with tuck + crouch-charge.
        let mut launched = false;
        for _ in 0..360 {
            let input = XTrickyInput {
                tuck: true,
                jump_held: true,
                ..Default::default()
            };
            let _ = snow.step(input, SPORTS_SIM_DT);
            if snow.state == SnowboardState::Airborne {
                launched = true;
                break;
            }
        }
        assert!(launched, "rider should launch into big air off kicker 0");

        // Spin + Method Grab in mid-air, then release grab before touchdown for a clean landing.
        let mut landed = false;
        for air_tick in 0..720 {
            let still_high = snow.velocity[1] > -4.0 || air_tick < 60;
            let input = XTrickyInput {
                steer: if still_high { 1.0 } else { 0.0 },
                grab_method: still_high && air_tick < 55,
                ..Default::default()
            };
            let _ = snow.step(input, SPORTS_SIM_DT);
            if snow.state == SnowboardState::Carving && air_tick > 10 {
                landed = true;
                break;
            }
        }

        assert!(landed, "rider should land cleanly back onto snowpack");
        assert!(
            snow.total_score >= 1_000,
            "expected substantial landed trick score, got {}",
            snow.total_score
        );
        assert!(
            snow.is_tricky_uber,
            "expected TRICKY UBER mode unlocked after big-air combo (meter={})",
            snow.tricky_meter
        );

        // Engage UBER boost and verify golden-cyan speed trail particles emit.
        let _ = snow.step(
            XTrickyInput {
                tuck: true,
                boost_held: true,
                ..Default::default()
            },
            SPORTS_SIM_DT,
        );
        assert!(snow.boost_active);
        assert!(
            snow.particles
                .iter()
                .any(|p| p.kind == SportParticleKind::UberSpeedTrail),
            "expected blazing golden-cyan UBER speed trail particles"
        );
    }

    #[test]
    fn xtricky_cliff_wingsuit_handoff_and_wipeout_recovery() {
        let mut mode = FernbankSportsMode::new();
        mode.enter_xtricky_snow();
        assert_eq!(mode.active_sport, ActiveSport::XTrickySnow);

        // Place rider airborne above the alpine cliff lip and deploy Wingsuit (`X`).
        let lip = mode.xtricky.slope.world_point_on_snow(168.0, 0.0);
        mode.xtricky.position = [lip[0], lip[1] + 8.0, lip[2]];
        mode.xtricky.velocity = [-4.0, -1.0, -20.0];
        mode.xtricky.state = SnowboardState::Airborne;

        let handoff = mode.step_xtricky(
            XTrickyInput {
                wingsuit_deploy: true,
                ..Default::default()
            },
            SPORTS_SIM_DT,
        );
        assert!(handoff.is_some(), "expected seamless Wingsuit handoff");
        assert_eq!(mode.active_sport, ActiveSport::None);
        assert!(mode.take_wingsuit_handoff().is_some());

        // Verify tumble wipeout recovery on a botched backflip landing.
        let mut snow = XTrickyLiveSession::new();
        snow.state = SnowboardState::Airborne;
        snow.position[1] += 0.1;
        snow.velocity[1] = -8.0;
        snow.pitch_rad = 1.6; // Inverted mid-flip impact -> wipeout!
        for _ in 0..10 {
            let _ = snow.step(XTrickyInput::default(), SPORTS_SIM_DT);
            if snow.state == SnowboardState::Wipeout {
                break;
            }
        }
        assert_eq!(snow.state, SnowboardState::Wipeout);

        for _ in 0..160 {
            let _ = snow.step(XTrickyInput::default(), SPORTS_SIM_DT);
        }
        assert_eq!(
            snow.state,
            SnowboardState::Carving,
            "rider should recover cleanly from wipeout tumble"
        );
    }

    #[test]
    fn skate3_ollie_into_rail_grind_lock_balance_and_sparks() {
        let mut skate = Skate3LiveSession::new();

        // Push straight toward Rail 0 (Plaza Flatbar at z = origin.z - 7..19).
        for _ in 0..85 {
            skate.step(
                Skate3Input {
                    push: true,
                    ollie_held: true,
                    ..Default::default()
                },
                SPORTS_SIM_DT,
            );
        }

        // Pop Ollie right before the rail start.
        skate.step(
            Skate3Input {
                ollie_released: true,
                ..Default::default()
            },
            SPORTS_SIM_DT,
        );
        assert_eq!(skate.state, SkateState::Airborne);

        // Fly onto Rail 0 and verify automatic magnetic lock-on + sparks + balance meter.
        let mut locked_rail = None;
        let mut saw_sparks = false;
        let mut grind_ticks = 0;
        for _ in 0..180 {
            // Actively counter-steer balance while grinding.
            let counter = -skate.grind_balance.clamp(-0.6, 0.6);
            skate.step(
                Skate3Input {
                    carve: counter,
                    ..Default::default()
                },
                SPORTS_SIM_DT,
            );
            if let SkateState::Grinding { rail_id } = skate.state {
                locked_rail = Some(rail_id);
                grind_ticks += 1;
                if skate
                    .particles
                    .iter()
                    .any(|p| p.kind == SportParticleKind::GrindSpark)
                {
                    saw_sparks = true;
                }
                if grind_ticks >= 30 {
                    break;
                }
            }
        }

        assert_eq!(
            locked_rail,
            Some(0),
            "expected magnetic lock-on to Plaza Flatbar rail 0"
        );
        assert!(
            saw_sparks,
            "expected metallic grind sparks during rail grind"
        );
        assert!(
            skate.grind_balance.abs() < 1.0,
            "counter-steering should hold grind balance in bounds"
        );
        assert!(skate.combo_score > 0);
    }

    #[test]
    fn skate3_kickflip_revert_and_bail_recovery() {
        let mut skate = Skate3LiveSession::new();
        // Offset laterally onto the open flatground plaza lane clear of the center flatbar.
        skate.board.position[0] += 4.0;

        // Build rolling speed, then execute a 180° Revert.
        for _ in 0..45 {
            skate.step(
                Skate3Input {
                    push: true,
                    ..Default::default()
                },
                SPORTS_SIM_DT,
            );
        }
        let yaw_before = skate.board.yaw_rad;
        skate.step(
            Skate3Input {
                revert_pressed: true,
                ..Default::default()
            },
            SPORTS_SIM_DT,
        );
        assert!(
            skate.body.switch_stance,
            "180° revert should toggle switch stance"
        );
        assert!(
            wrap_angle_pi(skate.board.yaw_rad - yaw_before).abs() > 2.5,
            "180° revert should pivot board yaw by ~pi"
        );

        // Pop an Ollie and execute a clean Kickflip.
        for _ in 0..30 {
            skate.step(
                Skate3Input {
                    ollie_held: true,
                    ..Default::default()
                },
                SPORTS_SIM_DT,
            );
        }
        skate.step(
            Skate3Input {
                ollie_released: true,
                ..Default::default()
            },
            SPORTS_SIM_DT,
        );
        skate.step(
            Skate3Input {
                kickflip: true,
                ..Default::default()
            },
            SPORTS_SIM_DT,
        );
        assert!(
            skate.current_line_tricks.contains(&Skate3Trick::Kickflip),
            "expected Kickflip registered in trick line"
        );

        // Let the kickflip finish cleanly and land.
        for _ in 0..200 {
            skate.step(Skate3Input::default(), SPORTS_SIM_DT);
            if skate.state == SkateState::Rolling {
                break;
            }
        }
        assert_eq!(skate.state, SkateState::Rolling);
        assert!(
            skate.total_score >= 1_000,
            "expected banked Kickflip + Ollie score"
        );

        // Trigger a high-speed bail and verify tumble recovery back to Rolling.
        skate.trigger_bail("HIGH-SPEED RAIL IMPACT BAIL!");
        assert_eq!(skate.state, SkateState::Bail);
        for _ in 0..140 {
            skate.step(Skate3Input::default(), SPORTS_SIM_DT);
        }
        assert_eq!(
            skate.state,
            SkateState::Rolling,
            "skater should cleanly recover from bail tumble"
        );
    }

    #[test]
    fn finite_3d_prop_meshes_and_unified_hud_telemetry() {
        let mut mode = FernbankSportsMode::new();

        // Proximity detection checks.
        assert_eq!(
            FernbankSportsMode::detect_zone_proximity(XTRICKY_PEAK_ORIGIN),
            Some(ActiveSport::XTrickySnow)
        );
        assert_eq!(
            FernbankSportsMode::detect_zone_proximity(SKATE_PLAZA_ORIGIN),
            Some(ActiveSport::Skate3)
        );

        // Generate some carved snow marks so the trench ribbon is also exported.
        mode.enter_xtricky_snow();
        for _ in 0..90 {
            let _ = mode.step_xtricky(
                XTrickyInput {
                    steer: 0.7,
                    tuck: true,
                    ..Default::default()
                },
                SPORTS_SIM_DT,
            );
        }
        let hud_snow = mode.hud_telemetry();
        assert_eq!(hud_snow.active_sport, ActiveSport::XTrickySnow);
        assert!(hud_snow.speed_kmh > 10.0);

        // Export all 3D world prop meshes (3 kickers + carved trench + 3 rails + 2 quarter-pipes + skateboard).
        let meshes = mode.export_all_world_prop_meshes();
        assert_eq!(
            meshes.len(),
            10,
            "expected 3 kickers + 1 trench + 3 rails + 2 quarter-pipes + 1 skateboard"
        );
        for mesh in &meshes {
            assert!(
                mesh.is_valid_finite(),
                "prop mesh '{}' failed finite geometry validation",
                mesh.label
            );
        }

        // Switch to Skate3 and verify HUD telemetry.
        mode.enter_skate3_plaza();
        mode.step_skate3(
            Skate3Input {
                push: true,
                ..Default::default()
            },
            SPORTS_SIM_DT,
        );
        let hud_skate = mode.hud_telemetry();
        assert_eq!(hud_skate.active_sport, ActiveSport::Skate3);
        assert!(hud_skate.speed_kmh > 5.0);
    }
}
