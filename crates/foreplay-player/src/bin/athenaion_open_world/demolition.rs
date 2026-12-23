// SPDX-License-Identifier: MPL-2.0
//! Vehicle Demolition, 4-Wheel Terrain Suspension, Hydroplaning & Cooperative Handoff
//! for the Athenaion Aegean Open World (`foreplay-player`).
//!
//! Pure-`std` (`#![forbid(unsafe_code)]`) simulation module providing:
//! - [`VehicleCrushRig`]: 8 perimeter [`CrushZone`]s with elastic yield threshold, 105 ms
//!   damped-cosine rebound, permanent plastic dent accumulation, neighbor spillover,
//!   10 detachable/hinged parts (`Latched -> Flapping -> Detached`) with ballistic
//!   [`DetachedPartDebris`], hanging/scraping bumper spring-damper, radiator smoke/fire
//!   flags, alignment steering pull, engine power loss, and `B`-key repair/reset.
//! - [`WheelTerrainSuspension`]: 4-wheel (`FL`, `FR`, `RL`, `RR`) terrain + procedural
//!   [`road_bump_at`] micro-relief sampling, sprung chassis heave/pitch/roll, airborne
//!   detection, landing impact shock, and NASA Horne [`hydroplane_traction`].
//! - [`VehicleHandoffAndCollision`]: `F`-key cooperative flag-down of moving traffic
//!   within 35 m (24 s stop timer), `E`-key vehicle swap, and momentum-conserving
//!   car-to-car & car-to-building impact solvers emitting crush zones and spark/debris events.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::PI;

// ============================================================================
// Constants
// ============================================================================

/// Number of perimeter crush zones around the vehicle chassis.
pub const CRUSH_ZONE_COUNT: usize = 8;

/// Number of detachable / hinged vehicle parts.
pub const DETACHABLE_PART_COUNT: usize = 10;

/// Elastic rebound peak time in seconds (105 ms, matching `crush.js`).
pub const ELASTIC_PEAK_TIME_S: f32 = 0.105;

/// Total duration of the damped-cosine elastic rebound settle window (seconds).
pub const ELASTIC_SETTLE_TIME_S: f32 = 0.35;

/// Normalized impact intensity below which deformation is purely elastic (0 permanent dent).
pub const ELASTIC_YIELD_THRESHOLD: f32 = 0.12;

/// Fraction of plastic dent spilled over into each immediate neighbor zone.
pub const NEIGHBOR_SPILLOVER_FACTOR: f32 = 0.28;

/// Front crush threshold above which radiator smoke emits.
pub const RADIATOR_SMOKE_THRESHOLD: f32 = 0.65;

/// Front crush threshold above which engine fire emits.
pub const ENGINE_FIRE_THRESHOLD: f32 = 0.80;

/// Maximum distance (meters) to cooperatively flag down a moving traffic vehicle (`F` key).
pub const FLAG_DOWN_MAX_DIST_M: f32 = 35.0;

/// Duration (seconds) a flagged-down traffic vehicle remains stopped for handoff.
pub const FLAG_DOWN_STOP_DURATION_S: f32 = 24.0;

/// Gravitational acceleration (`m/s^2`).
pub const GRAVITY_MPS2: f32 = 9.81;

// ============================================================================
// Math Helpers (Pure std)
// ============================================================================

#[inline]
fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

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
fn v3_len_sq(a: [f32; 3]) -> f32 {
    v3_dot(a, a)
}

#[inline]
fn v3_len(a: [f32; 3]) -> f32 {
    v3_len_sq(a).sqrt()
}

#[inline]
fn det_hash_signed(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0
}

// ============================================================================
// 1. VehicleCrushRig: 8 Crush Zones, 10 Parts, Bumper Spring-Damper, VFX
// ============================================================================

/// 8 perimeter body-panel crush zones in clockwise order (`+Z` forward, `+X` right).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CrushZone {
    FrontLeft = 0,
    FrontCenter = 1,
    FrontRight = 2,
    SideRight = 3,
    RearRight = 4,
    RearCenter = 5,
    RearLeft = 6,
    SideLeft = 7,
}

impl CrushZone {
    pub const ALL: [Self; CRUSH_ZONE_COUNT] = [
        Self::FrontLeft,
        Self::FrontCenter,
        Self::FrontRight,
        Self::SideRight,
        Self::RearRight,
        Self::RearCenter,
        Self::RearLeft,
        Self::SideLeft,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx % CRUSH_ZONE_COUNT]
    }

    /// Immediate left/right perimeter neighbor zones.
    #[inline]
    pub fn neighbors(self) -> (Self, Self) {
        let i = self.index();
        (
            Self::from_index((i + CRUSH_ZONE_COUNT - 1) % CRUSH_ZONE_COUNT),
            Self::from_index((i + 1) % CRUSH_ZONE_COUNT),
        )
    }

    /// Classify a local-space horizontal impact direction `(local_x, local_z)`
    /// (`+Z` forward, `+X` right) into the closest perimeter [`CrushZone`].
    pub fn from_local_dir(local_x: f32, local_z: f32) -> Self {
        if local_z > 0.35 {
            if local_x < -0.32 {
                Self::FrontLeft
            } else if local_x > 0.32 {
                Self::FrontRight
            } else {
                Self::FrontCenter
            }
        } else if local_z < -0.35 {
            if local_x < -0.32 {
                Self::RearLeft
            } else if local_x > 0.32 {
                Self::RearRight
            } else {
                Self::RearCenter
            }
        } else if local_x >= 0.0 {
            Self::SideRight
        } else {
            Self::SideLeft
        }
    }
}

/// 10 detachable or hinged vehicle parts.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetachablePart {
    Hood = 0,
    Trunk = 1,
    BumperFront = 2,
    BumperRear = 3,
    DoorLeft = 4,
    DoorRight = 5,
    WheelFL = 6,
    WheelFR = 7,
    WheelRL = 8,
    WheelRR = 9,
}

impl DetachablePart {
    pub const ALL: [Self; DETACHABLE_PART_COUNT] = [
        Self::Hood,
        Self::Trunk,
        Self::BumperFront,
        Self::BumperRear,
        Self::DoorLeft,
        Self::DoorRight,
        Self::WheelFL,
        Self::WheelFR,
        Self::WheelRL,
        Self::WheelRR,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn is_wheel(self) -> bool {
        matches!(
            self,
            Self::WheelFL | Self::WheelFR | Self::WheelRL | Self::WheelRR
        )
    }

    /// Primary crush zone governing this part's latch integrity.
    #[inline]
    pub const fn primary_zone(self) -> CrushZone {
        match self {
            Self::Hood | Self::BumperFront => CrushZone::FrontCenter,
            Self::Trunk | Self::BumperRear => CrushZone::RearCenter,
            Self::DoorLeft => CrushZone::SideLeft,
            Self::DoorRight => CrushZone::SideRight,
            Self::WheelFL => CrushZone::FrontLeft,
            Self::WheelFR => CrushZone::FrontRight,
            Self::WheelRL => CrushZone::RearLeft,
            Self::WheelRR => CrushZone::RearRight,
        }
    }

    /// `(flapping_threshold, detach_threshold)` in normalized crush `[0.0, 1.0]`.
    #[inline]
    pub const fn thresholds(self) -> (f32, f32) {
        match self {
            Self::BumperFront | Self::BumperRear => (0.24, 0.55),
            Self::Hood | Self::Trunk => (0.34, 0.65),
            Self::DoorLeft | Self::DoorRight => (0.36, 0.68),
            Self::WheelFL | Self::WheelFR | Self::WheelRL | Self::WheelRR => (0.45, 0.78),
        }
    }

    /// Local-space mount offset `[x, y, z]` relative to vehicle center.
    #[inline]
    pub const fn local_mount_offset(self) -> [f32; 3] {
        match self {
            Self::Hood => [0.0, 0.92, 1.45],
            Self::Trunk => [0.0, 0.88, -1.65],
            Self::BumperFront => [0.0, 0.42, 2.22],
            Self::BumperRear => [0.0, 0.42, -2.22],
            Self::DoorLeft => [-0.88, 0.78, 0.10],
            Self::DoorRight => [0.88, 0.78, 0.10],
            Self::WheelFL => [-0.82, 0.34, 1.38],
            Self::WheelFR => [0.82, 0.34, 1.38],
            Self::WheelRL => [-0.82, 0.34, -1.38],
            Self::WheelRR => [0.82, 0.34, -1.38],
        }
    }
}

/// Latch state progression for each [`DetachablePart`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartState {
    #[default]
    Latched,
    Flapping,
    Detached,
}

/// Ballistic flying debris spawned when a [`DetachablePart`] detaches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetachedPartDebris {
    pub part: DetachablePart,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub rot: [f32; 3],
    pub angular_vel: [f32; 3],
    pub lifetime: f32,
}

/// Per-zone deformation & 105 ms damped-cosine elastic rebound state.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CrushZoneState {
    /// Permanent plastic dent in `[0.0, 1.0]`.
    pub plastic_dent: f32,
    /// Peak elastic amplitude of the active rebound pulse.
    pub elastic_amplitude: f32,
    /// Current instantaneous elastic displacement (decays to `0.0` after rebound).
    pub elastic_offset: f32,
    /// Elapsed time since the last impact on this zone (seconds).
    pub rebound_age_s: f32,
    /// Whether the 105 ms damped-cosine rebound is currently active.
    pub rebound_active: bool,
}

impl CrushZoneState {
    /// Total instantaneous crush (permanent plastic + transient elastic rebound).
    #[inline]
    pub fn effective_crush(&self) -> f32 {
        clamp01(self.plastic_dent + self.elastic_offset)
    }
}

/// Hanging/scraping bumper spring-damper state (`sag`, `angle`, `vel`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BumperHangState {
    /// Vertical drop of the bumper mount in meters (`[0.0, 0.28]`).
    pub sag: f32,
    /// Roll/twist angle in radians (`[-0.30, 0.30]`).
    pub angle: f32,
    /// Vertical sag velocity (`m/s`).
    pub vel: f32,
    /// Angular twist velocity (`rad/s`).
    pub angular_vel: f32,
    /// True when the hanging bumper is scraping against the road surface.
    pub scraping: bool,
}

/// Full per-vehicle demolition, part detachment, bumper physics, and drivability rig.
#[derive(Debug, Clone)]
pub struct VehicleCrushRig {
    pub zones: [CrushZoneState; CRUSH_ZONE_COUNT],
    pub parts: [PartState; DETACHABLE_PART_COUNT],
    pub flap_angles: [f32; DETACHABLE_PART_COUNT],
    pub front_bumper: BumperHangState,
    pub rear_bumper: BumperHangState,
    pub debris: Vec<DetachedPartDebris>,
    pub radiator_smoke: bool,
    pub engine_fire: bool,
    /// Signed steering pull (`< 0` pulls left, `> 0` pulls right).
    pub alignment_steer_pull: f32,
    /// Engine power multiplier in `[0.25, 1.0]`.
    pub engine_power_multiplier: f32,
    /// Total number of impacts received since last repair.
    pub impact_count: u32,
    /// Elastic yield threshold (`0.12` by default).
    pub yield_threshold: f32,
}

impl Default for VehicleCrushRig {
    fn default() -> Self {
        Self::new()
    }
}

impl VehicleCrushRig {
    pub fn new() -> Self {
        Self {
            zones: [CrushZoneState::default(); CRUSH_ZONE_COUNT],
            parts: [PartState::Latched; DETACHABLE_PART_COUNT],
            flap_angles: [0.0; DETACHABLE_PART_COUNT],
            front_bumper: BumperHangState::default(),
            rear_bumper: BumperHangState::default(),
            debris: Vec::new(),
            radiator_smoke: false,
            engine_fire: false,
            alignment_steer_pull: 0.0,
            engine_power_multiplier: 1.0,
            impact_count: 0,
            yield_threshold: ELASTIC_YIELD_THRESHOLD,
        }
    }

    /// Reset all crush zones, re-latch all 10 parts, clear bumper sag, smoke/fire, and debris (`B` key).
    pub fn repair(&mut self) {
        self.zones = [CrushZoneState::default(); CRUSH_ZONE_COUNT];
        self.parts = [PartState::Latched; DETACHABLE_PART_COUNT];
        self.flap_angles = [0.0; DETACHABLE_PART_COUNT];
        self.front_bumper = BumperHangState::default();
        self.rear_bumper = BumperHangState::default();
        self.debris.clear();
        self.radiator_smoke = false;
        self.engine_fire = false;
        self.alignment_steer_pull = 0.0;
        self.engine_power_multiplier = 1.0;
        self.impact_count = 0;
    }

    /// Convenience handler for the `B` repair key. Returns `true` if repair was triggered.
    pub fn handle_repair_key(&mut self, b_pressed: bool) -> bool {
        if b_pressed {
            self.repair();
            true
        } else {
            false
        }
    }

    /// Apply an impact of normalized `intensity` (`0.0..=1.5+`) to `zone`, updating elastic
    /// rebound, permanent plastic dent (only if `intensity > yield_threshold`), neighbor
    /// spillover, part latch states, spawned [`DetachedPartDebris`], and smoke/fire/drivability.
    ///
    /// Returns the list of parts that newly transitioned to [`PartState::Detached`] on this hit.
    pub fn apply_impact(
        &mut self,
        zone: CrushZone,
        intensity: f32,
        vehicle_pos: [f32; 3],
        vehicle_vel: [f32; 3],
        vehicle_yaw: f32,
    ) -> Vec<DetachablePart> {
        let intensity = intensity.max(0.0);
        if intensity <= 1e-4 {
            return Vec::new();
        }
        self.impact_count = self.impact_count.wrapping_add(1);

        let idx = zone.index();
        // Trigger 105 ms damped-cosine elastic rebound pulse on the struck zone.
        let z = &mut self.zones[idx];
        z.elastic_amplitude = (intensity * 0.45).min(0.45);
        z.rebound_age_s = 0.0;
        z.rebound_active = true;
        z.elastic_offset = 0.19 * z.elastic_amplitude;

        // Only impacts above yield_threshold produce permanent plastic dent.
        if intensity > self.yield_threshold {
            let plastic_delta = (intensity - self.yield_threshold) * 0.85;
            self.zones[idx].plastic_dent = clamp01(self.zones[idx].plastic_dent + plastic_delta);

            // Neighbor spillover to the two adjacent perimeter zones.
            let (left_n, right_n) = zone.neighbors();
            let spillover = plastic_delta * NEIGHBOR_SPILLOVER_FACTOR;
            for n_idx in [left_n.index(), right_n.index()] {
                self.zones[n_idx].plastic_dent =
                    clamp01(self.zones[n_idx].plastic_dent + spillover);
                self.zones[n_idx].elastic_amplitude =
                    self.zones[n_idx].elastic_amplitude.max(spillover * 0.5);
                self.zones[n_idx].rebound_age_s = 0.0;
                self.zones[n_idx].rebound_active = true;
            }
        }

        // Kick hanging bumper spring-damper if front or rear zone was struck.
        match zone {
            CrushZone::FrontLeft | CrushZone::FrontCenter | CrushZone::FrontRight => {
                self.front_bumper.vel += intensity * 1.4;
                let side = match zone {
                    CrushZone::FrontLeft => -1.0,
                    CrushZone::FrontRight => 1.0,
                    _ => 0.0,
                };
                self.front_bumper.angular_vel += side * intensity * 1.2;
            }
            CrushZone::RearLeft | CrushZone::RearCenter | CrushZone::RearRight => {
                self.rear_bumper.vel += intensity * 1.4;
                let side = match zone {
                    CrushZone::RearLeft => -1.0,
                    CrushZone::RearRight => 1.0,
                    _ => 0.0,
                };
                self.rear_bumper.angular_vel += side * intensity * 1.2;
            }
            _ => {}
        }

        let newly_detached =
            self.evaluate_parts_and_spawn_debris(vehicle_pos, vehicle_vel, vehicle_yaw, intensity);
        self.recompute_drivability_and_vfx();
        newly_detached
    }

    fn evaluate_parts_and_spawn_debris(
        &mut self,
        vehicle_pos: [f32; 3],
        vehicle_vel: [f32; 3],
        vehicle_yaw: f32,
        impact_intensity: f32,
    ) -> Vec<DetachablePart> {
        let mut detached_now = Vec::new();
        let (sy, cy) = vehicle_yaw.sin_cos();

        for part in DetachablePart::ALL {
            let p_idx = part.index();
            if self.parts[p_idx] == PartState::Detached {
                continue;
            }
            let primary = self.zones[part.primary_zone().index()].plastic_dent;
            let (n_l, n_r) = part.primary_zone().neighbors();
            let neighbor_max = self.zones[n_l.index()]
                .plastic_dent
                .max(self.zones[n_r.index()].plastic_dent);
            let combined = (primary * 0.8 + neighbor_max * 0.25).min(1.0);
            let (flap_th, detach_th) = part.thresholds();

            if combined >= detach_th {
                self.parts[p_idx] = PartState::Detached;
                detached_now.push(part);

                let local = part.local_mount_offset();
                // Rotate local mount into world space (`+Z` forward, `+X` right).
                let wx = vehicle_pos[0] + local[0] * cy + local[2] * sy;
                let wy = vehicle_pos[1] + local[1];
                let wz = vehicle_pos[2] - local[0] * sy + local[2] * cy;

                let seed = self
                    .impact_count
                    .wrapping_mul(31)
                    .wrapping_add(p_idx as u32 * 17 + 7);
                let pop_speed = 3.5 + impact_intensity * 4.5;
                let vx = vehicle_vel[0] * 0.75 + det_hash_signed(seed) * pop_speed;
                let vy = vehicle_vel[1].max(0.0) + 2.8 + impact_intensity * 2.5;
                let vz = vehicle_vel[2] * 0.75 + det_hash_signed(seed + 1) * pop_speed;

                self.debris.push(DetachedPartDebris {
                    part,
                    pos: [wx, wy, wz],
                    vel: [vx, vy, vz],
                    rot: [0.0; 3],
                    angular_vel: [
                        det_hash_signed(seed + 2) * 7.5,
                        det_hash_signed(seed + 3) * 7.5,
                        det_hash_signed(seed + 4) * 7.5,
                    ],
                    lifetime: 6.0,
                });
            } else if combined >= flap_th {
                self.parts[p_idx] = PartState::Flapping;
            }
        }
        detached_now
    }

    fn recompute_drivability_and_vfx(&mut self) {
        let fl = self.zones[CrushZone::FrontLeft.index()].plastic_dent;
        let fc = self.zones[CrushZone::FrontCenter.index()].plastic_dent;
        let fr = self.zones[CrushZone::FrontRight.index()].plastic_dent;
        let front_max = fl.max(fc).max(fr);

        self.radiator_smoke = front_max > RADIATOR_SMOKE_THRESHOLD;
        self.engine_fire = front_max > ENGINE_FIRE_THRESHOLD;

        let wheel_fl_gone = if self.parts[DetachablePart::WheelFL.index()] == PartState::Detached {
            0.22
        } else {
            0.0
        };
        let wheel_fr_gone = if self.parts[DetachablePart::WheelFR.index()] == PartState::Detached {
            0.22
        } else {
            0.0
        };
        // Positive pull steers right, negative steers left.
        self.alignment_steer_pull =
            ((fr - fl) * 0.35 + (wheel_fr_gone - wheel_fl_gone)).clamp(-0.55, 0.55);

        let missing_wheels = [
            DetachablePart::WheelFL,
            DetachablePart::WheelFR,
            DetachablePart::WheelRL,
            DetachablePart::WheelRR,
        ]
        .iter()
        .filter(|w| self.parts[w.index()] == PartState::Detached)
        .count() as f32;

        let fire_penalty = if self.engine_fire { 0.18 } else { 0.0 };
        self.engine_power_multiplier =
            (1.0 - 0.50 * front_max - 0.10 * missing_wheels - fire_penalty).clamp(0.20, 1.0);
    }

    /// Advance 105 ms damped-cosine elastic rebounds, flapping panel oscillation,
    /// hanging bumper spring-dampers, and ballistic [`DetachedPartDebris`].
    pub fn step<F>(&mut self, dt: f32, speed_mps: f32, susp_heave_vel: f32, mut ground_height: F)
    where
        F: FnMut(f32, f32) -> f32,
    {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        // 1. 105 ms damped-cosine elastic rebound per zone.
        for z in &mut self.zones {
            if !z.rebound_active {
                continue;
            }
            z.rebound_age_s += dt;
            if z.rebound_age_s >= ELASTIC_SETTLE_TIME_S {
                z.rebound_active = false;
                z.elastic_offset = 0.0;
                z.elastic_amplitude = 0.0;
            } else {
                let phase = z.rebound_age_s / ELASTIC_PEAK_TIME_S;
                let curve = if phase < 1.0 {
                    // Rapid rise to peak at 105 ms.
                    0.19 + 0.877 * (1.0 - (1.0 - phase) * (1.0 - phase))
                } else {
                    // Damped-cosine rebound decaying back to 0.
                    let decay_t = phase - 1.0;
                    ((1.0 - decay_t / ((ELASTIC_SETTLE_TIME_S / ELASTIC_PEAK_TIME_S) - 1.0))
                        .max(0.0))
                        * (decay_t * 4.2).cos()
                        * (-2.15 * decay_t).exp()
                };
                z.elastic_offset = (z.elastic_amplitude * curve).max(0.0);
            }
        }

        // 2. Flapping hinge oscillation for parts in PartState::Flapping.
        let wind = (speed_mps.abs() / 25.0).clamp(0.15, 1.5);
        for part in DetachablePart::ALL {
            let i = part.index();
            if self.parts[i] == PartState::Flapping {
                let target = 0.22 * wind + 0.08 * susp_heave_vel.clamp(-1.0, 1.0);
                self.flap_angles[i] += (target - self.flap_angles[i]) * (8.0 * dt).min(1.0);
            } else {
                self.flap_angles[i] = 0.0;
            }
        }

        // 3. Hanging/scraping front & rear bumper spring-damper.
        let fl = self.zones[CrushZone::FrontLeft.index()].plastic_dent;
        let fr = self.zones[CrushZone::FrontRight.index()].plastic_dent;
        let fc = self.zones[CrushZone::FrontCenter.index()].plastic_dent;
        let front_detached = self.parts[DetachablePart::BumperFront.index()] == PartState::Detached;
        step_bumper_spring(
            &mut self.front_bumper,
            fl.max(fc * 0.8),
            fr.max(fc * 0.8),
            front_detached,
            susp_heave_vel,
            dt,
        );

        let rl = self.zones[CrushZone::RearLeft.index()].plastic_dent;
        let rr = self.zones[CrushZone::RearRight.index()].plastic_dent;
        let rc = self.zones[CrushZone::RearCenter.index()].plastic_dent;
        let rear_detached = self.parts[DetachablePart::BumperRear.index()] == PartState::Detached;
        step_bumper_spring(
            &mut self.rear_bumper,
            rl.max(rc * 0.8),
            rr.max(rc * 0.8),
            rear_detached,
            susp_heave_vel,
            dt,
        );

        // 4. Ballistic detached-part debris integration with gravity and ground bounce.
        self.debris.retain_mut(|d| {
            d.lifetime -= dt;
            if d.lifetime <= 0.0 {
                return false;
            }
            d.vel[1] -= GRAVITY_MPS2 * dt;
            d.pos[0] += d.vel[0] * dt;
            d.pos[1] += d.vel[1] * dt;
            d.pos[2] += d.vel[2] * dt;
            d.rot[0] += d.angular_vel[0] * dt;
            d.rot[1] += d.angular_vel[1] * dt;
            d.rot[2] += d.angular_vel[2] * dt;

            let gy = ground_height(d.pos[0], d.pos[2]) + 0.12;
            if d.pos[1] < gy {
                d.pos[1] = gy;
                if d.vel[1] < -0.5 {
                    d.vel[1] = -0.35 * d.vel[1];
                } else {
                    d.vel[1] = 0.0;
                }
                d.vel[0] *= 0.82;
                d.vel[2] *= 0.82;
                d.angular_vel = v3_scale(d.angular_vel, 0.78);
            }
            true
        });
    }
}

fn step_bumper_spring(
    bumper: &mut BumperHangState,
    left_dent: f32,
    right_dent: f32,
    detached: bool,
    susp_heave_vel: f32,
    dt: f32,
) {
    if detached || left_dent.max(right_dent) <= 0.13 {
        bumper.sag = 0.0;
        bumper.angle = 0.0;
        bumper.vel = 0.0;
        bumper.angular_vel = 0.0;
        bumper.scraping = false;
        return;
    }

    let bend = ((left_dent.max(right_dent) - 0.13) / 0.87).clamp(0.0, 1.0);
    let target_sag = 0.11 * bend + 0.06 * left_dent.min(right_dent) * bend;
    let target_angle = 0.16 * (left_dent - right_dent) * bend;
    let road_kick = susp_heave_vel.clamp(-0.6, 0.6) * bend;

    bumper.vel += ((target_sag - bumper.sag) * 132.0 - bumper.vel * 6.0 + road_kick * 9.0) * dt;
    bumper.angular_vel += ((target_angle - bumper.angle) * 104.0 - bumper.angular_vel * 5.0
        + road_kick * (left_dent - right_dent) * 4.0)
        * dt;

    bumper.sag = (bumper.sag + bumper.vel * dt).clamp(0.0, 0.24);
    bumper.angle = (bumper.angle + bumper.angular_vel * dt).clamp(-0.24, 0.24);

    // Scraping threshold when bumper sags near road clearance.
    const ROAD_CLEARANCE_LIMIT: f32 = 0.21;
    if bumper.sag >= ROAD_CLEARANCE_LIMIT {
        bumper.sag = ROAD_CLEARANCE_LIMIT;
        if bumper.vel > 0.0 {
            bumper.vel = -0.23 * bumper.vel;
        }
        bumper.scraping = true;
    } else {
        bumper.scraping = false;
    }
}

// ============================================================================
// 2. WheelTerrainSuspension & NASA Horne Hydroplaning
// ============================================================================

/// 4 wheel corners (`FL`, `FR`, `RL`, `RR`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WheelIndex {
    FL = 0,
    FR = 1,
    RL = 2,
    RR = 3,
}

impl WheelIndex {
    pub const ALL: [Self; 4] = [Self::FL, Self::FR, Self::RL, Self::RR];

    /// Local `[x, z]` offset in meters (`+X` right, `+Z` forward).
    #[inline]
    pub const fn local_xz(self) -> [f32; 2] {
        match self {
            Self::FL => [-0.82, 1.38],
            Self::FR => [0.82, 1.38],
            Self::RL => [-0.82, -1.38],
            Self::RR => [0.82, -1.38],
        }
    }
}

/// Per-wheel terrain contact sample.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WheelContact {
    pub world_pos: [f32; 3],
    pub ground_height: f32,
    /// Normalized suspension compression `[0.0, 1.0]`.
    pub compression: f32,
    pub grounded: bool,
}

/// Procedural road bump, cobblestone, and curb micro-relief in meters (`[-0.035, +0.035]`).
#[inline]
pub fn road_bump_at(x: f32, z: f32) -> f32 {
    let cobble = 0.011 * (x * 4.3).sin() * (z * 4.1).cos();
    let undulation = 0.014 * (x * 0.37 + z * 0.21).sin();
    let expansion_joint = {
        let s = (z * 0.25).sin().abs();
        if s > 0.985 { -0.012 } else { 0.0 }
    };
    cobble + undulation + expansion_joint
}

/// NASA Horne dynamic hydroplaning traction modulation (`[0.10, 1.0]`).
///
/// Based on Horne's critical hydroplaning speed formula:
/// `V_crit (m/s) = 4.63 * sqrt(tire_pressure_psi)`.
/// Below critical speed or on dry/thin films (`water_film_mm <= 0.2`), traction stays near `1.0`.
/// Above `V_crit` in standing water, traction drops sharply toward `0.10..0.22`.
pub fn hydroplane_traction(speed_mps: f32, water_film_mm: f32, tire_pressure_psi: f32) -> f32 {
    let speed = speed_mps.abs();
    let film = water_film_mm.max(0.0);
    if film <= 0.2 || speed <= 1.0 {
        return 1.0;
    }

    let psi = tire_pressure_psi.clamp(12.0, 80.0);
    // NASA TN D-2056: V_p (mph) = 10.35 * sqrt(P_psi) => 4.627 * sqrt(P_psi) m/s.
    let v_crit = 4.627 * psi.sqrt();
    let film_factor = ((film - 0.2) / 3.0).clamp(0.0, 1.0);
    let ratio = speed / v_crit;

    if ratio < 0.75 {
        // Mild wet-grip reduction before dynamic hydroplaning onset.
        (1.0 - 0.12 * film_factor * (ratio / 0.75)).clamp(0.10, 1.0)
    } else {
        // Smooth transition across V_crit into full dynamic hydroplaning.
        let t = ((ratio - 0.75) / 0.55).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let wet_base = 1.0 - 0.12 * film_factor;
        let hydro_floor = 1.0 - 0.85 * film_factor;
        (wet_base + (hydro_floor - wet_base) * smooth).clamp(0.10, 1.0)
    }
}

/// 4-wheel terrain suspension solver with sprung chassis heave, pitch, roll,
/// airborne detection, and landing impact shock.
#[derive(Debug, Clone)]
pub struct WheelTerrainSuspension {
    pub contacts: [WheelContact; 4],
    pub rest_length_m: f32,
    pub max_travel_m: f32,
    pub heave: f32,
    pub heave_vel: f32,
    pub pitch: f32,
    pub pitch_vel: f32,
    pub roll: f32,
    pub roll_vel: f32,
    pub airborne: bool,
    pub airborne_time_s: f32,
    pub landing_shock: f32,
}

impl Default for WheelTerrainSuspension {
    fn default() -> Self {
        Self::new()
    }
}

impl WheelTerrainSuspension {
    pub fn new() -> Self {
        Self {
            contacts: [WheelContact::default(); 4],
            rest_length_m: 0.42,
            max_travel_m: 0.32,
            heave: 0.0,
            heave_vel: 0.0,
            pitch: 0.0,
            pitch_vel: 0.0,
            roll: 0.0,
            roll_vel: 0.0,
            airborne: false,
            airborne_time_s: 0.0,
            landing_shock: 0.0,
        }
    }

    /// Sample all 4 wheel corners against `terrain_height(x, z) + road_bump_at(x, z)`,
    /// update sprung chassis heave/pitch/roll, detect airborne state, and compute landing shock.
    pub fn step<F>(
        &mut self,
        dt: f32,
        vehicle_pos: [f32; 3],
        vehicle_vel_y: f32,
        vehicle_yaw: f32,
        mut terrain_height: F,
    ) where
        F: FnMut(f32, f32) -> f32,
    {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        let (sy, cy) = vehicle_yaw.sin_cos();
        let mut grounded_count = 0usize;

        for wheel in WheelIndex::ALL {
            let idx = wheel as usize;
            let [lx, lz] = wheel.local_xz();
            let wx = vehicle_pos[0] + lx * cy + lz * sy;
            let wz = vehicle_pos[2] - lx * sy + lz * cy;
            let ground_y = terrain_height(wx, wz) + road_bump_at(wx, wz);

            let clearance = vehicle_pos[1] - ground_y;
            let compression = if clearance <= self.rest_length_m {
                grounded_count += 1;
                ((self.rest_length_m - clearance) / self.max_travel_m).clamp(0.0, 1.0)
            } else {
                0.0
            };

            self.contacts[idx] = WheelContact {
                world_pos: [wx, ground_y, wz],
                ground_height: ground_y,
                compression,
                grounded: clearance <= self.rest_length_m,
            };
        }

        let now_airborne = grounded_count == 0;
        if now_airborne {
            self.airborne = true;
            self.airborne_time_s += dt;
            self.landing_shock = (self.landing_shock - 4.0 * dt).max(0.0);
        } else {
            if self.airborne {
                let impact_v = (-vehicle_vel_y).max(0.0) + self.airborne_time_s * 3.5;
                self.landing_shock = (impact_v / 12.0).clamp(0.0, 1.0);
                self.heave_vel -= self.landing_shock * 2.2;
            } else {
                self.landing_shock = (self.landing_shock - 3.5 * dt).max(0.0);
            }
            self.airborne = false;
            self.airborne_time_s = 0.0;
        }

        // Compute target heave, pitch, roll from the 4 wheel compressions / ground heights.
        let fl_c = self.contacts[WheelIndex::FL as usize].compression;
        let fr_c = self.contacts[WheelIndex::FR as usize].compression;
        let rl_c = self.contacts[WheelIndex::RL as usize].compression;
        let rr_c = self.contacts[WheelIndex::RR as usize].compression;

        let front_c = 0.5 * (fl_c + fr_c);
        let rear_c = 0.5 * (rl_c + rr_c);
        let left_c = 0.5 * (fl_c + rl_c);
        let right_c = 0.5 * (fr_c + rr_c);

        let target_heave = 0.5 * (front_c + rear_c) * self.max_travel_m * 0.45;
        // More front compression -> nose up (+pitch) relative to road bump.
        let target_pitch = (front_c - rear_c) * 0.14;
        // More right compression -> roll left (-roll) or right-side lift.
        let target_roll = (left_c - right_c) * 0.16;

        // Critically-damped spring-damper integration.
        let k_h = 95.0;
        let c_h = 16.0;
        self.heave_vel += ((target_heave - self.heave) * k_h - self.heave_vel * c_h) * dt;
        self.heave = (self.heave + self.heave_vel * dt).clamp(-0.25, 0.25);

        let k_p = 80.0;
        let c_p = 14.0;
        self.pitch_vel += ((target_pitch - self.pitch) * k_p - self.pitch_vel * c_p) * dt;
        self.pitch = (self.pitch + self.pitch_vel * dt).clamp(-0.35, 0.35);

        let k_r = 85.0;
        let c_r = 14.0;
        self.roll_vel += ((target_roll - self.roll) * k_r - self.roll_vel * c_r) * dt;
        self.roll = (self.roll + self.roll_vel * dt).clamp(-0.35, 0.35);
    }
}

// ============================================================================
// 3. VehicleHandoffAndCollision: F Flag-Down, E Swap, Impact Solvers
// ============================================================================

/// Lightweight vehicle body snapshot for handoff & collision queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleBody {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub mass_kg: f32,
    /// `[half_width_x, half_height_y, half_length_z]` in meters.
    pub half_extents: [f32; 3],
    pub is_traffic: bool,
    pub speed_mps: f32,
}

impl Default for VehicleBody {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            vel: [0.0; 3],
            yaw: 0.0,
            mass_kg: 1450.0,
            half_extents: [0.95, 0.72, 2.20],
            is_traffic: false,
            speed_mps: 0.0,
        }
    }
}

/// Static oriented building obstacle in XZ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildingObstacle {
    pub pos: [f32; 3],
    pub half_extents: [f32; 3],
    pub rot_y: f32,
}

/// Result of an `E`-key enter/exit/swap action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffSwapResult {
    NoOp,
    ExitedToFoot,
    EnteredVehicle(usize),
}

/// Result of a car-to-car or car-to-building momentum-conserving impact solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactEvent {
    pub impulse_ns: f32,
    pub delta_vel_a: [f32; 3],
    pub delta_vel_b: [f32; 3],
    pub separation_a: [f32; 3],
    pub separation_b: [f32; 3],
    pub crush_zone_a: CrushZone,
    pub crush_zone_b: Option<CrushZone>,
    pub crush_intensity_a: f32,
    pub crush_intensity_b: f32,
    pub contact_point: [f32; 3],
    pub contact_normal: [f32; 3],
    pub sparks_count: u32,
    pub debris_burst: bool,
}

/// Cooperative `F` flag-down + `E` swap state and momentum-conserving impact solvers.
#[derive(Debug, Clone, Default)]
pub struct VehicleHandoffAndCollision {
    pub flagged_vehicle_idx: Option<usize>,
    pub stop_timer_s: f32,
}

impl VehicleHandoffAndCollision {
    pub fn new() -> Self {
        Self::default()
    }

    /// `F` key: cooperatively flag down the nearest moving traffic vehicle within 35 m
    /// (`FLAG_DOWN_MAX_DIST_M`), starting a 24 s (`FLAG_DOWN_STOP_DURATION_S`) stop timer.
    pub fn flag_down_nearest(
        &mut self,
        player_pos: [f32; 3],
        vehicles: &[VehicleBody],
    ) -> Option<usize> {
        let mut best_idx = None;
        let mut best_dist_sq = FLAG_DOWN_MAX_DIST_M * FLAG_DOWN_MAX_DIST_M;

        for (idx, v) in vehicles.iter().enumerate() {
            if !v.is_traffic || v.speed_mps <= 0.5 {
                continue;
            }
            let d_sq = v3_len_sq(v3_sub(v.pos, player_pos));
            if d_sq <= best_dist_sq {
                best_dist_sq = d_sq;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            self.flagged_vehicle_idx = Some(idx);
            self.stop_timer_s = FLAG_DOWN_STOP_DURATION_S;
        }
        best_idx
    }

    /// Advance the 24 s cooperative flag-down stop timer.
    pub fn step_handoff(&mut self, dt: f32) {
        if self.flagged_vehicle_idx.is_some() {
            self.stop_timer_s -= dt.max(0.0);
            if self.stop_timer_s <= 0.0 {
                self.stop_timer_s = 0.0;
                self.flagged_vehicle_idx = None;
            }
        }
    }

    /// True if `vehicle_idx` is currently stopped waiting for player handoff.
    #[inline]
    pub fn is_vehicle_stopped_for_handoff(&self, vehicle_idx: usize) -> bool {
        self.flagged_vehicle_idx == Some(vehicle_idx) && self.stop_timer_s > 0.0
    }

    /// `E` key: if currently driving, exit to foot; otherwise enter nearest vehicle within
    /// `max_enter_dist_m` (prioritizing a flagged-down vehicle if in range).
    pub fn swap_vehicle(
        &mut self,
        player_pos: [f32; 3],
        current_driven: Option<usize>,
        vehicles: &[VehicleBody],
        max_enter_dist_m: f32,
    ) -> HandoffSwapResult {
        if current_driven.is_some() {
            return HandoffSwapResult::ExitedToFoot;
        }

        let max_sq = max_enter_dist_m * max_enter_dist_m;
        if let Some(f_idx) = self.flagged_vehicle_idx {
            if let Some(v) = vehicles.get(f_idx) {
                if v3_len_sq(v3_sub(v.pos, player_pos)) <= max_sq {
                    self.flagged_vehicle_idx = None;
                    self.stop_timer_s = 0.0;
                    return HandoffSwapResult::EnteredVehicle(f_idx);
                }
            }
        }

        let mut best_idx = None;
        let mut best_sq = max_sq;
        for (idx, v) in vehicles.iter().enumerate() {
            let d_sq = v3_len_sq(v3_sub(v.pos, player_pos));
            if d_sq <= best_sq {
                best_sq = d_sq;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            HandoffSwapResult::EnteredVehicle(idx)
        } else {
            HandoffSwapResult::NoOp
        }
    }

    /// Momentum-conserving car-to-car impact solver (`m_a * dv_a + m_b * dv_b == 0`).
    /// Returns `None` if the two vehicles do not overlap.
    pub fn solve_car_to_car_impact(
        a: &VehicleBody,
        b: &VehicleBody,
        restitution: f32,
    ) -> Option<ImpactEvent> {
        let r_a = a.half_extents[0].max(a.half_extents[2] * 0.72);
        let r_b = b.half_extents[0].max(b.half_extents[2] * 0.72);
        let delta = [b.pos[0] - a.pos[0], 0.0, b.pos[2] - a.pos[2]];
        let dist_sq = v3_len_sq(delta);
        let min_dist = r_a + r_b;

        if dist_sq >= min_dist * min_dist {
            return None;
        }
        let dist = dist_sq.sqrt();
        let normal = if dist > 1e-4 {
            [delta[0] / dist, 0.0, delta[2] / dist]
        } else {
            [0.0, 0.0, 1.0]
        };
        let penetration = min_dist - dist;

        let inv_m_a = 1.0 / a.mass_kg.max(100.0);
        let inv_m_b = 1.0 / b.mass_kg.max(100.0);
        let inv_m_sum = inv_m_a + inv_m_b;

        let sep_a = v3_scale(normal, -penetration * (inv_m_a / inv_m_sum));
        let sep_b = v3_scale(normal, penetration * (inv_m_b / inv_m_sum));

        let rel_vel = v3_sub(a.vel, b.vel);
        let approaching = v3_dot(rel_vel, normal);

        let e = restitution.clamp(0.0, 0.85);
        let j = if approaching > 0.0 {
            (1.0 + e) * approaching / inv_m_sum
        } else {
            0.0
        };

        let delta_vel_a = v3_scale(normal, -j * inv_m_a);
        let delta_vel_b = v3_scale(normal, j * inv_m_b);

        let crush_zone_a = world_dir_to_crush_zone(normal[0], normal[2], a.yaw);
        let crush_zone_b = world_dir_to_crush_zone(-normal[0], -normal[2], b.yaw);

        let norm_speed = (approaching.max(0.0) / 28.0).clamp(0.0, 1.4);
        let sparks_count = if norm_speed > 0.15 {
            ((norm_speed * 24.0) as u32).clamp(4, 36)
        } else {
            0
        };

        Some(ImpactEvent {
            impulse_ns: j,
            delta_vel_a,
            delta_vel_b,
            separation_a: sep_a,
            separation_b: sep_b,
            crush_zone_a,
            crush_zone_b: Some(crush_zone_b),
            crush_intensity_a: norm_speed,
            crush_intensity_b: norm_speed,
            contact_point: v3_add(a.pos, v3_scale(normal, r_a - penetration * 0.5)),
            contact_normal: normal,
            sparks_count,
            debris_burst: norm_speed > 0.45,
        })
    }

    /// Car-to-building impact solver against an oriented building OBB in XZ.
    pub fn solve_car_to_building_impact(
        car: &VehicleBody,
        building: &BuildingObstacle,
        restitution: f32,
    ) -> Option<ImpactEvent> {
        let car_radius = car.half_extents[0].max(car.half_extents[2] * 0.72);
        let dx = car.pos[0] - building.pos[0];
        let dz = car.pos[2] - building.pos[2];

        // Transform car center into building's local XZ frame.
        let (sb, cb) = building.rot_y.sin_cos();
        let local_x = dx * cb - dz * sb;
        let local_z = dx * sb + dz * cb;

        let clamped_x = local_x.clamp(-building.half_extents[0], building.half_extents[0]);
        let clamped_z = local_z.clamp(-building.half_extents[2], building.half_extents[2]);

        let diff_x = local_x - clamped_x;
        let diff_z = local_z - clamped_z;
        let dist_sq = diff_x * diff_x + diff_z * diff_z;

        if dist_sq >= car_radius * car_radius {
            return None;
        }

        let (local_nx, local_nz, penetration) = if dist_sq > 1e-6 {
            let d = dist_sq.sqrt();
            (diff_x / d, diff_z / d, car_radius - d)
        } else {
            // Center inside building box: push out along shallowest axis.
            let pen_x = building.half_extents[0] - local_x.abs();
            let pen_z = building.half_extents[2] - local_z.abs();
            if pen_x < pen_z {
                (local_x.signum().max(1.0), 0.0, pen_x + car_radius)
            } else {
                (0.0, local_z.signum().max(1.0), pen_z + car_radius)
            }
        };

        // Transform local normal (from building toward car) back to world space.
        let world_nx = local_nx * cb + local_nz * sb;
        let world_nz = -local_nx * sb + local_nz * cb;
        let normal_to_car = [world_nx, 0.0, world_nz];
        let normal_to_building = [-world_nx, 0.0, -world_nz];

        let mass = car.mass_kg.max(100.0);
        let approach_speed = -v3_dot(car.vel, normal_to_car);
        let e = restitution.clamp(0.0, 0.75);
        let j = if approach_speed > 0.0 {
            (1.0 + e) * approach_speed * mass
        } else {
            0.0
        };

        let delta_vel_a = v3_scale(normal_to_car, j / mass);
        let crush_zone_a =
            world_dir_to_crush_zone(normal_to_building[0], normal_to_building[2], car.yaw);
        let norm_speed = (approach_speed.max(0.0) / 24.0).clamp(0.0, 1.5);
        let sparks_count = if norm_speed > 0.12 {
            ((norm_speed * 28.0) as u32).clamp(4, 40)
        } else {
            0
        };

        Some(ImpactEvent {
            impulse_ns: j,
            delta_vel_a,
            delta_vel_b: [0.0; 3],
            separation_a: v3_scale(normal_to_car, penetration),
            separation_b: [0.0; 3],
            crush_zone_a,
            crush_zone_b: None,
            crush_intensity_a: norm_speed,
            crush_intensity_b: 0.0,
            contact_point: v3_sub(car.pos, v3_scale(normal_to_car, car_radius - penetration)),
            contact_normal: normal_to_car,
            sparks_count,
            debris_burst: norm_speed > 0.40,
        })
    }
}

#[inline]
fn world_dir_to_crush_zone(wx: f32, wz: f32, vehicle_yaw: f32) -> CrushZone {
    let (sy, cy) = vehicle_yaw.sin_cos();
    // Forward = [sy, 0, cy], Right = [cy, 0, -sy].
    let local_x = wx * cy - wz * sy;
    let local_z = wx * sy + wz * cy;
    CrushZone::from_local_dir(local_x, local_z)
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_yield_rebound_produces_zero_permanent_dent() {
        let mut rig = VehicleCrushRig::new();
        let detached = rig.apply_impact(
            CrushZone::FrontCenter,
            ELASTIC_YIELD_THRESHOLD * 0.75,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0],
            0.0,
        );
        assert!(detached.is_empty());
        assert_eq!(rig.zones[CrushZone::FrontCenter.index()].plastic_dent, 0.0);
        assert!(rig.zones[CrushZone::FrontCenter.index()].elastic_offset > 0.0);

        // Step past 105 ms peak and past 350 ms settle window.
        let mut peak_seen = 0.0_f32;
        for _ in 0..45 {
            rig.step(0.01, 5.0, 0.0, |_, _| 0.0);
            peak_seen = peak_seen.max(rig.zones[CrushZone::FrontCenter.index()].effective_crush());
        }
        assert!(peak_seen > 0.01, "expected transient elastic rebound");
        assert_eq!(rig.zones[CrushZone::FrontCenter.index()].plastic_dent, 0.0);
        assert_eq!(
            rig.zones[CrushZone::FrontCenter.index()].effective_crush(),
            0.0
        );
        assert!(!rig.radiator_smoke);
        assert!(!rig.engine_fire);
    }

    #[test]
    fn high_speed_front_crush_detaches_hood_bumper_and_triggers_smoke_fire() {
        let mut rig = VehicleCrushRig::new();
        let detached = rig.apply_impact(
            CrushZone::FrontCenter,
            1.15,
            [10.0, 1.0, 20.0],
            [0.0, 0.0, 22.0],
            0.0,
        );

        assert!(detached.contains(&DetachablePart::BumperFront));
        assert!(detached.contains(&DetachablePart::Hood));
        assert_eq!(
            rig.parts[DetachablePart::BumperFront.index()],
            PartState::Detached
        );
        assert_eq!(rig.parts[DetachablePart::Hood.index()], PartState::Detached);
        assert!(rig.radiator_smoke, "front crush > 0.65 should emit smoke");
        assert!(rig.engine_fire, "front crush > 0.80 should emit fire");
        assert!(rig.engine_power_multiplier < 0.65);
        assert!(!rig.debris.is_empty(), "detached parts should spawn debris");

        // Neighbor spillover to FrontLeft & FrontRight.
        assert!(rig.zones[CrushZone::FrontLeft.index()].plastic_dent > 0.15);
        assert!(rig.zones[CrushZone::FrontRight.index()].plastic_dent > 0.15);

        // Step debris ballistics with gravity & ground bounce.
        let initial_debris_count = rig.debris.len();
        for _ in 0..60 {
            rig.step(1.0 / 60.0, 12.0, 0.2, |_, _| 0.0);
        }
        assert_eq!(rig.debris.len(), initial_debris_count);
        for d in &rig.debris {
            assert!(d.pos[1] >= 0.119, "debris must bounce above ground");
        }
    }

    #[test]
    fn asymmetric_front_damage_causes_steering_pull_and_repair_resets_all() {
        let mut rig = VehicleCrushRig::new();
        rig.apply_impact(CrushZone::FrontRight, 0.85, [0.0; 3], [0.0; 3], 0.0);
        assert!(
            rig.alignment_steer_pull > 0.05,
            "right-side crush should pull steering right"
        );

        assert!(rig.handle_repair_key(true));
        for z in &rig.zones {
            assert_eq!(z.plastic_dent, 0.0);
            assert_eq!(z.effective_crush(), 0.0);
        }
        for p in &rig.parts {
            assert_eq!(*p, PartState::Latched);
        }
        assert!(rig.debris.is_empty());
        assert!(!rig.radiator_smoke);
        assert!(!rig.engine_fire);
        assert_eq!(rig.alignment_steer_pull, 0.0);
        assert_eq!(rig.engine_power_multiplier, 1.0);
    }

    #[test]
    fn four_wheel_bump_produces_pitch_roll_and_landing_shock() {
        let mut susp = WheelTerrainSuspension::new();

        // Front wheels hit a +0.18 m bump, rear wheels at 0.0 m -> nose-up pitch.
        for _ in 0..30 {
            susp.step(1.0 / 60.0, [0.0, 0.30, 0.0], 0.0, 0.0, |_, z| {
                if z > 0.5 { 0.18 } else { 0.0 }
            });
        }
        assert!(susp.pitch > 0.02, "front bump should pitch nose up");

        // Left wheels higher than right wheels -> positive roll.
        let mut susp_roll = WheelTerrainSuspension::new();
        for _ in 0..30 {
            susp_roll.step(1.0 / 60.0, [0.0, 0.30, 0.0], 0.0, 0.0, |x, _| {
                if x < 0.0 { 0.16 } else { 0.0 }
            });
        }
        assert!(susp_roll.roll > 0.02, "left bump should roll chassis");

        // Airborne then landing shock.
        let mut susp_air = WheelTerrainSuspension::new();
        for _ in 0..20 {
            susp_air.step(1.0 / 60.0, [0.0, 2.5, 0.0], -5.0, 0.0, |_, _| 0.0);
        }
        assert!(susp_air.airborne);
        susp_air.step(1.0 / 60.0, [0.0, 0.20, 0.0], -9.0, 0.0, |_, _| 0.0);
        assert!(!susp_air.airborne);
        assert!(susp_air.landing_shock > 0.4, "landing should trigger shock");
    }

    #[test]
    fn hydroplaning_traction_drops_above_horne_critical_speed() {
        // 32 psi -> V_crit = 4.627 * sqrt(32) ~= 26.17 m/s.
        let dry = hydroplane_traction(35.0, 0.0, 32.0);
        assert_eq!(dry, 1.0);

        let slow_wet = hydroplane_traction(12.0, 3.5, 32.0);
        let fast_hydro = hydroplane_traction(36.0, 3.5, 32.0);
        assert!(
            slow_wet > 0.85,
            "below critical speed traction remains high"
        );
        assert!(
            fast_hydro < 0.30,
            "above critical speed in standing water traction must drop sharply: {fast_hydro}"
        );
    }

    #[test]
    fn cooperative_flag_down_within_35m_and_swap() {
        let mut handoff = VehicleHandoffAndCollision::new();
        let fleet = vec![
            VehicleBody {
                pos: [0.0, 0.0, 42.0],
                is_traffic: true,
                speed_mps: 15.0,
                ..Default::default()
            },
            VehicleBody {
                pos: [0.0, 0.0, 22.0],
                is_traffic: true,
                speed_mps: 14.0,
                ..Default::default()
            },
        ];

        // Index 0 is 42 m away (> 35 m), index 1 is 22 m away (<= 35 m).
        let flagged = handoff.flag_down_nearest([0.0, 0.0, 0.0], &fleet);
        assert_eq!(flagged, Some(1));
        assert!(handoff.is_vehicle_stopped_for_handoff(1));

        // Walk close to vehicle 1 and press E to swap in.
        let swap = handoff.swap_vehicle([0.0, 0.0, 20.0], None, &fleet, 4.0);
        assert_eq!(swap, HandoffSwapResult::EnteredVehicle(1));
        assert!(!handoff.is_vehicle_stopped_for_handoff(1));

        // Timer expiration check (24 s).
        let flagged2 = handoff.flag_down_nearest([0.0, 0.0, 0.0], &fleet);
        assert_eq!(flagged2, Some(1));
        handoff.step_handoff(24.1);
        assert!(!handoff.is_vehicle_stopped_for_handoff(1));
    }

    #[test]
    fn car_to_car_and_car_to_building_impact_conserve_momentum() {
        let a = VehicleBody {
            pos: [0.0, 0.0, 0.0],
            vel: [0.0, 0.0, 20.0],
            yaw: 0.0,
            mass_kg: 1500.0,
            ..Default::default()
        };
        let b = VehicleBody {
            pos: [0.0, 0.0, 2.8],
            vel: [0.0, 0.0, -10.0],
            yaw: PI,
            mass_kg: 2000.0,
            ..Default::default()
        };

        let evt = VehicleHandoffAndCollision::solve_car_to_car_impact(&a, &b, 0.3)
            .expect("overlapping cars should collide");
        // Momentum conservation: m_a * dv_a + m_b * dv_b == 0.
        let p_err = v3_add(
            v3_scale(evt.delta_vel_a, a.mass_kg),
            v3_scale(evt.delta_vel_b, b.mass_kg),
        );
        assert!(
            v3_len(p_err) < 1e-2,
            "momentum must be conserved: {p_err:?}"
        );
        assert_eq!(evt.crush_zone_a, CrushZone::FrontCenter);
        assert_eq!(evt.crush_zone_b, Some(CrushZone::FrontCenter));
        assert!(evt.sparks_count > 0);
        assert!(evt.debris_burst);

        let bldg = BuildingObstacle {
            pos: [0.0, 0.0, 5.0],
            half_extents: [4.0, 6.0, 4.0],
            rot_y: 0.0,
        };
        let wall_evt = VehicleHandoffAndCollision::solve_car_to_building_impact(&a, &bldg, 0.25)
            .expect("car overlapping building should collide");
        assert!(wall_evt.impulse_ns > 0.0);
        assert_eq!(wall_evt.crush_zone_a, CrushZone::FrontCenter);
        assert!(wall_evt.delta_vel_a[2] < 0.0);
        assert!(wall_evt.sparks_count > 0);
    }
}
