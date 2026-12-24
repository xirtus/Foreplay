// SPDX-License-Identifier: MPL-2.0
//! Unified 6-Zone Fernbank Open World & 1:1 Voyager FPS Tactical Arena (`MPL-2.0`).
//!
//! Pure-`std`, zero-dependency gameplay & spatial showcase module that connects all six
//! Fernbank open-world zones via instant fast-travel and drives a live 1:1 Voyager FPS
//! tactical proving ground (1P & 3P weapons, `+1` chambered tactical reloads, 5 optics,
//! smooth `Z`/`C` peek lean, slide/vault boosts, gravity-affected ballistic tracers,
//! steel pop-up targets, patrolling armored drones, hit feedback, and 3D prop box export).

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Gravitational acceleration used for ballistic projectile drop (`m/s²`).
pub const BALLISTIC_GRAVITY_MPS2: f32 = 9.81;

/// Golden angle in radians (`~137.508 deg`) for deterministic shotgun pellet spread.
const GOLDEN_ANGLE_RAD: f32 = 2.399_963_1;

/// Cliff lip center matching `fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook()`.
pub const WATERFALL_CLIFF_LIP_POS: [f32; 3] = [142.0, 36.5, -88.0];

/// Plunge lagoon center matching `fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook()`.
pub const WATERFALL_PLUNGE_LAGOON_POS: [f32; 3] = [148.72, 2.5, -78.56];

/// Solid basalt overlook standing position matching
/// `fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook().overlook_stand_pos()`.
pub const WATERFALL_OVERLOOK_SPAWN_POS: [f32; 3] = [143.0, 36.0, -98.0];

/// Camera heading yaw in radians (`atan2(dx, -dz)` matching `Expedition::forward()`)
/// pointing from [`WATERFALL_OVERLOOK_SPAWN_POS`] straight at the waterfall cascade & plunge pool.
pub const WATERFALL_OVERLOOK_YAW_RAD: f32 = 3.000_497_8;

/// Downward overlook camera pitch in radians (`-0.22 rad`, ~`-12.6 deg`) framing both the
/// waterfall spillway lip and the turquoise plunge lagoon below.
pub const WATERFALL_OVERLOOK_PITCH_RAD: f32 = -0.22;

// ============================================================================
// 0. Internal Vec3 Math Helpers (Zero External Dependencies)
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
fn v3_len_sq(a: [f32; 3]) -> f32 {
    v3_dot(a, a)
}

#[inline]
fn v3_len(a: [f32; 3]) -> f32 {
    v3_len_sq(a).sqrt()
}

#[inline]
fn v3_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    v3_len(v3_sub(a, b))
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

/// Closest point parameter `t in [0, 1]` on segment `a -> b` to point `p`,
/// returning `(t, closest_point, dist_sq)`.
fn segment_point_closest(a: [f32; 3], b: [f32; 3], p: [f32; 3]) -> (f32, [f32; 3], f32) {
    let ab = v3_sub(b, a);
    let ab_len_sq = v3_len_sq(ab);
    if ab_len_sq <= 1e-8 {
        return (0.0, a, v3_len_sq(v3_sub(p, a)));
    }
    let t = (v3_dot(v3_sub(p, a), ab) / ab_len_sq).clamp(0.0, 1.0);
    let closest = v3_add(a, v3_scale(ab, t));
    (t, closest, v3_len_sq(v3_sub(p, closest)))
}

/// Swept segment-sphere intersection returning `Some((t, hit_pos))` on first hit.
fn segment_sphere_hit(
    a: [f32; 3],
    b: [f32; 3],
    center: [f32; 3],
    radius: f32,
) -> Option<(f32, [f32; 3])> {
    let (t, closest, dist_sq) = segment_point_closest(a, b, center);
    if dist_sq <= radius * radius {
        Some((t, closest))
    } else {
        None
    }
}

/// Swept segment-AABB intersection returning `Some((t, hit_pos))` on first hit.
fn segment_aabb_hit(
    a: [f32; 3],
    b: [f32; 3],
    center: [f32; 3],
    half_extents: [f32; 3],
) -> Option<(f32, [f32; 3])> {
    let d = v3_sub(b, a);
    let mut t_min = 0.0_f32;
    let mut t_max = 1.0_f32;

    for axis in 0..3 {
        let min_b = center[axis] - half_extents[axis];
        let max_b = center[axis] + half_extents[axis];
        if d[axis].abs() < 1e-7 {
            if a[axis] < min_b || a[axis] > max_b {
                return None;
            }
        } else {
            let inv_d = 1.0 / d[axis];
            let mut t1 = (min_b - a[axis]) * inv_d;
            let mut t2 = (max_b - a[axis]) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    let hit_pos = v3_add(a, v3_scale(d, t_min));
    Some((t_min, hit_pos))
}

// ============================================================================
// 1. Unified 6-Zone Fernbank Open World & Instant Fast-Travel
// ============================================================================

/// The 6 seamless open-world showcase zones of Fernbank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FernbankZone {
    /// FluidFlux coastal shoreline, wooden docks, starter enemy camp, wading splashes.
    #[default]
    CoastalBay,
    /// Mountain flood-to-waterfall cascade overlooking the coastal bay (`Y` flood, `U` wingsuit).
    WaterfallCliff,
    /// 1:1 Voyager FPS Tactical Proving Ground with steel pop-up targets, cover, and drones.
    VoyagerArena,
    /// Paved coastal driving & vehicle demolition circuit with crash barriers and stunt ramp.
    CitySampleHighway,
    /// High-altitude alpine snow mountain peak for X-Tricky snowboarding & UBER tricks.
    XTrickyPeak,
    /// Coastal Skate3 street plaza with grind rails, quarter-pipes, manuals & kickflips.
    SkatePlaza,
    /// 1950s Greek Island raingame district: winding alleys, storm drainage, props & rooftop relays.
    AegeanHarbor,
}

impl FernbankZone {
    /// All 7 Fernbank open-world zones in canonical fast-travel order.
    pub const ALL: [Self; 7] = [
        Self::CoastalBay,
        Self::WaterfallCliff,
        Self::VoyagerArena,
        Self::CitySampleHighway,
        Self::XTrickyPeak,
        Self::SkatePlaza,
        Self::AegeanHarbor,
    ];

    /// Zero-based index into [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::CoastalBay => 0,
            Self::WaterfallCliff => 1,
            Self::VoyagerArena => 2,
            Self::CitySampleHighway => 3,
            Self::XTrickyPeak => 4,
            Self::SkatePlaza => 5,
            Self::AegeanHarbor => 6,
        }
    }

    /// Resolve a zone from a zero-based index (wrapping modulo 7).
    #[must_use]
    pub const fn from_index(index: usize) -> Self {
        Self::ALL[index % Self::ALL.len()]
    }

    /// Resolve a zone from a 1-based hotkey digit (`1..=7`).
    #[must_use]
    pub const fn from_hotkey_digit(digit: u8) -> Option<Self> {
        match digit {
            1 => Some(Self::CoastalBay),
            2 => Some(Self::WaterfallCliff),
            3 => Some(Self::VoyagerArena),
            4 => Some(Self::CitySampleHighway),
            5 => Some(Self::XTrickyPeak),
            6 => Some(Self::SkatePlaza),
            7 => Some(Self::AegeanHarbor),
            _ => None,
        }
    }

    /// Next zone in circular fast-travel order.
    #[must_use]
    pub const fn next(self) -> Self {
        Self::from_index(self.index() + 1)
    }

    /// Previous zone in circular fast-travel order.
    #[must_use]
    pub const fn prev(self) -> Self {
        Self::from_index((self.index() + Self::ALL.len() - 1) % Self::ALL.len())
    }

    /// Canonical [`ZoneWaypoint`] metadata and spawn transform for this zone.
    #[must_use]
    pub const fn waypoint(self) -> ZoneWaypoint {
        match self {
            Self::CoastalBay => ZoneWaypoint {
                zone: Self::CoastalBay,
                spawn_pos: [0.0, 2.0, 0.0],
                spawn_yaw_rad: 0.0,
                spawn_pitch_rad: 0.0,
                secondary_anchor: Some([12.0, 0.5, 18.0]),
                radius_m: 65.0,
                name: "Coastal Bay",
                subtitle: "FluidFlux Shoreline, Timber Docks & Starter Camp",
                controls_hint: "WASD Move | Space Jump | Wade Shoreline for FluidFlux Ripples | [ / ] Switch Zone",
                recommended_mode: "Coastal Exploration",
                accent_rgba: [0.16, 0.78, 0.88, 1.0],
            },
            Self::WaterfallCliff => ZoneWaypoint {
                zone: Self::WaterfallCliff,
                spawn_pos: WATERFALL_OVERLOOK_SPAWN_POS,
                spawn_yaw_rad: WATERFALL_OVERLOOK_YAW_RAD,
                spawn_pitch_rad: WATERFALL_OVERLOOK_PITCH_RAD,
                secondary_anchor: Some(WATERFALL_PLUNGE_LAGOON_POS),
                radius_m: 45.0,
                name: "Waterfall Cliff",
                subtitle: "Mountain Flood-Surge Cascade & Wingsuit Overlook",
                controls_hint: "Y Trigger Flood Surge | U Launch Wingsuit Dive | Space Deploy Glider",
                recommended_mode: "Wingsuit & Flood Cascade",
                accent_rgba: [0.24, 0.86, 0.72, 1.0],
            },
            Self::VoyagerArena => ZoneWaypoint {
                zone: Self::VoyagerArena,
                spawn_pos: [140.0, 12.0, -90.0],
                spawn_yaw_rad: 0.0,
                spawn_pitch_rad: 0.0,
                secondary_anchor: Some([140.0, 12.0, -56.0]),
                radius_m: 55.0,
                name: "Sisko Tactical Arena",
                subtitle: "Steel Pop-Ups & Armored Drones",
                controls_hint: "LMB Fire | RMB ADS | R Reload (+1) | 1-5 Weapon | O Optic | Z/C Lean | V 1P/3P",
                recommended_mode: "Sisko Combat (1P / 3P)",
                accent_rgba: [0.96, 0.42, 0.24, 1.0],
            },
            Self::CitySampleHighway => ZoneWaypoint {
                zone: Self::CitySampleHighway,
                spawn_pos: [-160.0, 8.0, 110.0],
                spawn_yaw_rad: FRAC_PI_2,
                spawn_pitch_rad: 0.0,
                secondary_anchor: Some([-120.0, 8.0, 110.0]),
                radius_m: 80.0,
                name: "Coastal Highway",
                subtitle: "Paved Coastal Circuit, Crash Barriers & Stunt Launch Ramp",
                controls_hint: "F Enter Vehicle | WASD Drive | Space Handbrake Drift | Shift Nitro Boost",
                recommended_mode: "Demolition Drive",
                accent_rgba: [0.95, 0.74, 0.18, 1.0],
            },
            Self::XTrickyPeak => ZoneWaypoint {
                zone: Self::XTrickyPeak,
                spawn_pos: [220.0, 95.0, 180.0],
                spawn_yaw_rad: -3.0 * FRAC_PI_4,
                spawn_pitch_rad: -0.18,
                secondary_anchor: Some([195.0, 82.0, 155.0]),
                radius_m: 75.0,
                name: "Alpine Peak",
                subtitle: "High-Altitude Powder Run, Big-Air Kickers & UBER Tricks",
                controls_hint: "A/D Carve | Space Ollie | Q/E Spin | Shift Boost | F UBER Grab",
                recommended_mode: "Alpine Snowboarding",
                accent_rgba: [0.58, 0.84, 1.0, 1.0],
            },
            Self::SkatePlaza => ZoneWaypoint {
                zone: Self::SkatePlaza,
                spawn_pos: [-95.0, 6.0, -130.0],
                spawn_yaw_rad: FRAC_PI_4,
                spawn_pitch_rad: 0.0,
                secondary_anchor: Some([-82.0, 6.0, -118.0]),
                radius_m: 50.0,
                name: "Coastal Skate Plaza",
                subtitle: "Grind Rails, Quarter-Pipes, Manuals & Kickflips",
                controls_hint: "W/S Push & Manual | Space Ollie/Kickflip | E Grind Rail | A/D Carve",
                recommended_mode: "Street & Vert",
                accent_rgba: [0.76, 0.45, 0.98, 1.0],
            },
            Self::AegeanHarbor => ZoneWaypoint {
                zone: Self::AegeanHarbor,
                spawn_pos: [420.0, 4.6, -220.0],
                spawn_yaw_rad: 0.0,
                spawn_pitch_rad: 0.0,
                secondary_anchor: Some([442.0, 4.6, -236.0]),
                radius_m: 165.0,
                name: "Aegean Harbor (1950s)",
                subtitle: "Greek Island Winding Alleys, Storm Drainage, Props & Rooftop Relays",
                controls_hint: "F Enter Car | G Weather | H Flag Car | E Tune Relay | I/U Photo Casebook",
                recommended_mode: "Raingame Greek Island",
                accent_rgba: [0.22, 0.62, 0.96, 1.0],
            },
        }
    }
}

/// Spatial anchor and HUD metadata for one Fernbank open-world zone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoneWaypoint {
    /// Zone identifier.
    pub zone: FernbankZone,
    /// Player fast-travel spawn coordinates in world meters (Y-up).
    pub spawn_pos: [f32; 3],
    /// Initial heading yaw in radians.
    pub spawn_yaw_rad: f32,
    /// Initial camera pitch in radians.
    pub spawn_pitch_rad: f32,
    /// Secondary focal landmark (e.g., plunge lagoon, range center, stunt ramp).
    pub secondary_anchor: Option<[f32; 3]>,
    /// Approximate zone footprint radius in meters.
    pub radius_m: f32,
    /// Display title for HUD & fast-travel banner.
    pub name: &'static str,
    /// Descriptive subtitle shown beneath the zone title.
    pub subtitle: &'static str,
    /// Compact keybinding / gameplay hint for the active zone.
    pub controls_hint: &'static str,
    /// Suggested showcase gameplay mode label.
    pub recommended_mode: &'static str,
    /// Accent color `[r, g, b, a]` for HUD badges and waypoint beacons.
    pub accent_rgba: [f32; 4],
}

/// Analytical support deck heights (meters, Y-up) for the four elevated showcase zones
/// (`VoyagerArena`, `CitySampleHighway`, `XTrickyPeak`, `SkatePlaza`) so fast-traveling
/// or walking onto any zone pad never drops the player through thin air.
///
/// `CoastalBay` and `WaterfallCliff` rely on the underlying terrain heightfield and
/// return `None`.
#[must_use]
pub fn zone_floor_height_at(pos: [f32; 3]) -> Option<f32> {
    let [x, _y, z] = pos;
    if !x.is_finite() || !z.is_finite() {
        return None;
    }
    // 1. Voyager Tactical Arena concrete range pad: center [140, 11.75, -62], half [22, 0.25, 34].
    if (x - 140.0).abs() <= 22.0 && (z - (-62.0)).abs() <= 34.0 {
        return Some(12.0);
    }
    // 2. Coastal Highway asphalt straightaway & drift corner apron around [-160, 8, 110].
    let on_highway_straight = (x - (-160.0)).abs() <= 16.0 && (90.0..=295.0).contains(&z);
    let on_highway_drift_apron = (x - (-105.0)).hypot(z - 270.0) <= 68.0;
    if on_highway_straight || on_highway_drift_apron {
        return Some(8.0);
    }
    // 3. Alpine Peak summit deck around [220, 95, 180].
    if (x - 220.0).abs() <= 32.0 && (z - 180.0).abs() <= 32.0 {
        return Some(95.0);
    }
    // 4. Coastal Skate Plaza concrete deck around [-95, 6, -130].
    if (x - (-95.0)).abs() <= 40.0 && (z - (-130.0)).abs() <= 40.0 {
        return Some(6.0);
    }
    None
}

/// Instant zone fast-travel controller and proximity tracker for the 6-zone open world.
#[derive(Clone, Debug)]
pub struct ZoneFastTravel {
    active_zone: FernbankZone,
    last_teleport_pos: [f32; 3],
    teleport_count: u64,
    banner_timer_s: f32,
    visited_mask: u8,
}

impl Default for ZoneFastTravel {
    fn default() -> Self {
        Self::new()
    }
}

impl ZoneFastTravel {
    /// Duration in seconds that the zone arrival HUD banner remains visible.
    pub const BANNER_DURATION_S: f32 = 3.5;

    /// Construct a fast-travel controller starting at [`FernbankZone::CoastalBay`].
    #[must_use]
    pub fn new() -> Self {
        let start = FernbankZone::CoastalBay;
        let wp = start.waypoint();
        Self {
            active_zone: start,
            last_teleport_pos: wp.spawn_pos,
            teleport_count: 0,
            banner_timer_s: Self::BANNER_DURATION_S,
            visited_mask: 1 << start.index(),
        }
    }

    /// Return the static registry of all 7 zone waypoints.
    #[must_use]
    pub const fn all_waypoints() -> [ZoneWaypoint; 7] {
        [
            FernbankZone::CoastalBay.waypoint(),
            FernbankZone::WaterfallCliff.waypoint(),
            FernbankZone::VoyagerArena.waypoint(),
            FernbankZone::CitySampleHighway.waypoint(),
            FernbankZone::XTrickyPeak.waypoint(),
            FernbankZone::SkatePlaza.waypoint(),
            FernbankZone::AegeanHarbor.waypoint(),
        ]
    }

    /// Instantly fast-travel to `zone` and return its [`ZoneWaypoint`].
    pub fn jump_to(&mut self, zone: FernbankZone) -> ZoneWaypoint {
        let wp = zone.waypoint();
        self.active_zone = zone;
        self.last_teleport_pos = wp.spawn_pos;
        self.teleport_count = self.teleport_count.saturating_add(1);
        self.banner_timer_s = Self::BANNER_DURATION_S;
        self.visited_mask |= 1 << zone.index();
        wp
    }

    /// Fast-travel to the next zone in circular order.
    pub fn next_zone(&mut self) -> ZoneWaypoint {
        self.jump_to(self.active_zone.next())
    }

    /// Fast-travel to the previous zone in circular order.
    pub fn prev_zone(&mut self) -> ZoneWaypoint {
        self.jump_to(self.active_zone.prev())
    }

    /// Currently active zone.
    #[must_use]
    pub const fn current_zone(&self) -> FernbankZone {
        self.active_zone
    }

    /// Waypoint of the currently active zone.
    #[must_use]
    pub const fn current_waypoint(&self) -> ZoneWaypoint {
        self.active_zone.waypoint()
    }

    /// Display name of the current zone.
    #[must_use]
    pub const fn zone_name(&self) -> &'static str {
        self.active_zone.waypoint().name
    }

    /// Subtitle of the current zone.
    #[must_use]
    pub const fn zone_subtitle(&self) -> &'static str {
        self.active_zone.waypoint().subtitle
    }

    /// Controls hint string for the current zone.
    #[must_use]
    pub const fn zone_controls_hint(&self) -> &'static str {
        self.active_zone.waypoint().controls_hint
    }

    /// Last teleport destination position.
    #[must_use]
    pub const fn last_teleport_pos(&self) -> [f32; 3] {
        self.last_teleport_pos
    }

    /// Total number of fast-travel jumps performed in this session.
    #[must_use]
    pub const fn teleport_count(&self) -> u64 {
        self.teleport_count
    }

    /// Number of unique zones visited so far (`1..=6`).
    #[must_use]
    pub const fn visited_count(&self) -> u32 {
        self.visited_mask.count_ones()
    }

    /// Advance the arrival banner timer by `dt_s` seconds.
    pub fn tick(&mut self, dt_s: f32) {
        if dt_s.is_finite() && dt_s > 0.0 {
            self.banner_timer_s = (self.banner_timer_s - dt_s).max(0.0);
        }
    }

    /// Smooth fade-out alpha (`0.0..=1.0`) for the HUD arrival banner.
    #[must_use]
    pub fn banner_alpha(&self) -> f32 {
        if self.banner_timer_s <= 0.0 {
            0.0
        } else if self.banner_timer_s >= 0.6 {
            1.0
        } else {
            (self.banner_timer_s / 0.6).clamp(0.0, 1.0)
        }
    }

    /// Euclidean distance in meters from `pos` to `zone`'s spawn waypoint.
    #[must_use]
    pub fn distance_to_zone(pos: [f32; 3], zone: FernbankZone) -> f32 {
        v3_dist(pos, zone.waypoint().spawn_pos)
    }

    /// Return `(nearest_waypoint, distance_m)` for any world-space position.
    #[must_use]
    pub fn nearest_zone(pos: [f32; 3]) -> (ZoneWaypoint, f32) {
        let mut best_wp = FernbankZone::CoastalBay.waypoint();
        let mut best_dist = v3_dist(pos, best_wp.spawn_pos);
        for &zone in &FernbankZone::ALL[1..] {
            let wp = zone.waypoint();
            let dist = v3_dist(pos, wp.spawn_pos);
            if dist < best_dist {
                best_dist = dist;
                best_wp = wp;
            }
        }
        (best_wp, best_dist)
    }

    /// Sync active zone when the player travels overland into another zone's radius.
    /// Returns `Some(waypoint)` when crossing into a new zone.
    pub fn sync_player_position(&mut self, pos: [f32; 3]) -> Option<ZoneWaypoint> {
        let (nearest, dist) = Self::nearest_zone(pos);
        if nearest.zone != self.active_zone && dist <= nearest.radius_m * 0.75 {
            self.active_zone = nearest.zone;
            self.banner_timer_s = Self::BANNER_DURATION_S;
            self.visited_mask |= 1 << nearest.zone.index();
            Some(nearest)
        } else {
            None
        }
    }
}

// ============================================================================
// 2. 1:1 Voyager FPS Weapons, Optics, Tactical Lean & Ballistics
// ============================================================================

/// Camera perspective mode for the Voyager tactical showcase (supports both 1P and 3P).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VoyagerPerspective {
    /// True First-Person tactical view with optic alignment and weapon sway.
    #[default]
    FirstPerson,
    /// Over-the-shoulder Third-Person tactical view with peek shoulder shift.
    ThirdPerson,
}

impl VoyagerPerspective {
    /// Toggle between `FirstPerson` and `ThirdPerson`.
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::FirstPerson => Self::ThirdPerson,
            Self::ThirdPerson => Self::FirstPerson,
        }
    }
}

/// All 5 authentic Voyager FPS weapon archetypes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VoyagerWeaponKind {
    /// Balanced 5.56mm tactical carbine (30+1, 750 RPM).
    #[default]
    Carbine,
    /// Precision 7.62mm designated marksman rifle (10+1, 240 RPM).
    MarksmanDmr,
    /// 12-gauge combat shotgun firing 8 pellets per blast (8+1, 95 RPM).
    TacticalShotgun,
    /// High-cadence CQB submachine gun (35+1, 950 RPM).
    SubmachineGun,
    /// Fast-handling 9mm tactical sidearm (15+1, 420 RPM).
    Sidearm,
}

impl VoyagerWeaponKind {
    /// All 5 weapon archetypes in canonical loadout slot order.
    pub const ALL: [Self; 5] = [
        Self::Carbine,
        Self::MarksmanDmr,
        Self::TacticalShotgun,
        Self::SubmachineGun,
        Self::Sidearm,
    ];

    /// Zero-based slot index.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Carbine => 0,
            Self::MarksmanDmr => 1,
            Self::TacticalShotgun => 2,
            Self::SubmachineGun => 3,
            Self::Sidearm => 4,
        }
    }

    /// Cycle to the next weapon archetype.
    #[must_use]
    pub const fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    /// Authentic Voyager ballistics and handling specification for this archetype.
    #[must_use]
    pub const fn spec(self) -> VoyagerWeaponSpec {
        match self {
            Self::Carbine => VoyagerWeaponSpec {
                kind: Self::Carbine,
                display_name: "VX-4 Tactical Carbine",
                mag_size: 30,
                default_reserve: 180,
                fire_rate_rpm: 750.0,
                muzzle_velocity_mps: 880.0,
                recoil_vertical_deg: 1.35,
                recoil_horizontal_deg: 0.42,
                ads_fov_deg: 64.0,
                pellet_count: 1,
                spread_deg: 0.25,
                base_damage: 34.0,
                headshot_multiplier: 2.2,
                tactical_reload_s: 1.75,
                dry_reload_s: 2.25,
                full_auto: true,
                tracer_rgba: [1.0, 0.86, 0.35, 1.0],
            },
            Self::MarksmanDmr => VoyagerWeaponSpec {
                kind: Self::MarksmanDmr,
                display_name: "M110-V Marksman DMR",
                mag_size: 10,
                default_reserve: 70,
                fire_rate_rpm: 240.0,
                muzzle_velocity_mps: 940.0,
                recoil_vertical_deg: 2.85,
                recoil_horizontal_deg: 0.55,
                ads_fov_deg: 42.0,
                pellet_count: 1,
                spread_deg: 0.08,
                base_damage: 68.0,
                headshot_multiplier: 2.4,
                tactical_reload_s: 2.10,
                dry_reload_s: 2.65,
                full_auto: false,
                tracer_rgba: [1.0, 0.55, 0.20, 1.0],
            },
            Self::TacticalShotgun => VoyagerWeaponSpec {
                kind: Self::TacticalShotgun,
                display_name: "M4-V Breacher 12G",
                mag_size: 8,
                default_reserve: 48,
                fire_rate_rpm: 95.0,
                muzzle_velocity_mps: 420.0,
                recoil_vertical_deg: 4.60,
                recoil_horizontal_deg: 1.25,
                ads_fov_deg: 72.0,
                pellet_count: 8,
                spread_deg: 3.80,
                base_damage: 18.0,
                headshot_multiplier: 1.5,
                tactical_reload_s: 2.35,
                dry_reload_s: 2.95,
                full_auto: false,
                tracer_rgba: [1.0, 0.68, 0.26, 1.0],
            },
            Self::SubmachineGun => VoyagerWeaponSpec {
                kind: Self::SubmachineGun,
                display_name: "MP-V9 Compact SMG",
                mag_size: 35,
                default_reserve: 210,
                fire_rate_rpm: 950.0,
                muzzle_velocity_mps: 480.0,
                recoil_vertical_deg: 0.95,
                recoil_horizontal_deg: 0.65,
                ads_fov_deg: 68.0,
                pellet_count: 1,
                spread_deg: 0.55,
                base_damage: 24.0,
                headshot_multiplier: 1.9,
                tactical_reload_s: 1.50,
                dry_reload_s: 1.95,
                full_auto: true,
                tracer_rgba: [0.45, 0.92, 1.0, 1.0],
            },
            Self::Sidearm => VoyagerWeaponSpec {
                kind: Self::Sidearm,
                display_name: "VP-9 Tactical Sidearm",
                mag_size: 15,
                default_reserve: 90,
                fire_rate_rpm: 420.0,
                muzzle_velocity_mps: 380.0,
                recoil_vertical_deg: 1.55,
                recoil_horizontal_deg: 0.38,
                ads_fov_deg: 74.0,
                pellet_count: 1,
                spread_deg: 0.35,
                base_damage: 28.0,
                headshot_multiplier: 2.1,
                tactical_reload_s: 1.20,
                dry_reload_s: 1.55,
                full_auto: false,
                tracer_rgba: [1.0, 0.94, 0.62, 1.0],
            },
        }
    }
}

/// Immutable numeric handling & ballistics spec for a Voyager weapon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoyagerWeaponSpec {
    /// Weapon archetype enum.
    pub kind: VoyagerWeaponKind,
    /// HUD weapon name.
    pub display_name: &'static str,
    /// Detachable magazine (or tube) capacity excluding the `+1` chambered round.
    pub mag_size: u16,
    /// Starting reserve ammunition count.
    pub default_reserve: u16,
    /// Cyclic fire rate in rounds per minute.
    pub fire_rate_rpm: f32,
    /// Initial projectile muzzle speed in `m/s`.
    pub muzzle_velocity_mps: f32,
    /// Per-shot vertical recoil kick in degrees.
    pub recoil_vertical_deg: f32,
    /// Per-shot horizontal recoil jitter amplitude in degrees.
    pub recoil_horizontal_deg: f32,
    /// Base weapon ADS vertical FOV in degrees (before optic magnification override).
    pub ads_fov_deg: f32,
    /// Number of projectiles fired per trigger pull (`8` for `TacticalShotgun`).
    pub pellet_count: u8,
    /// Cone half-angle spread in degrees (tightened while ADS).
    pub spread_deg: f32,
    /// Base kinetic damage per projectile on body hit.
    pub base_damage: f32,
    /// Damage multiplier for head / drone-core critical hits.
    pub headshot_multiplier: f32,
    /// Reload duration when a round remains in the chamber (`+1` tactical reload).
    pub tactical_reload_s: f32,
    /// Reload duration from an empty chamber (dry reload + bolt/slide rack).
    pub dry_reload_s: f32,
    /// Whether holding trigger continues firing automatically.
    pub full_auto: bool,
    /// Ballistic tracer ribbon color `[r, g, b, a]`.
    pub tracer_rgba: [f32; 4],
}

impl VoyagerWeaponSpec {
    /// Minimum time interval between shots in seconds (`60.0 / fire_rate_rpm`).
    #[must_use]
    pub fn fire_interval_s(&self) -> f32 {
        60.0 / self.fire_rate_rpm.max(1.0)
    }
}

/// Live per-weapon ammunition, `+1` chamber, reload, and recoil runtime state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoyagerWeaponRuntime {
    /// Archetype of this weapon slot.
    pub kind: VoyagerWeaponKind,
    /// Rounds currently seated in the magazine (excluding the chamber).
    pub mag_ammo: u16,
    /// Whether a live round is currently seated in the chamber (`+1` capacity).
    pub chambered: bool,
    /// Reserve ammunition available for reloads.
    pub reserve_ammo: u16,
    /// Remaining cyclic cooldown before next shot can fire.
    pub fire_cooldown_s: f32,
    /// Remaining reload duration (`> 0.0` while reloading).
    pub reload_remaining_s: f32,
    /// True if the active reload preserves a chambered round (`+1` tactical reload).
    pub is_tactical_reload: bool,
    /// Accumulated vertical recoil pitch offset in degrees (decays smoothly).
    pub recoil_pitch_deg: f32,
    /// Accumulated horizontal recoil yaw offset in degrees (decays smoothly).
    pub recoil_yaw_deg: f32,
    /// Cumulative shots fired from this weapon.
    pub shots_fired: u32,
}

impl VoyagerWeaponRuntime {
    /// Initialize a weapon with a full magazine plus a chambered round (`mag_size + 1` ready).
    #[must_use]
    pub const fn new(kind: VoyagerWeaponKind) -> Self {
        let spec = kind.spec();
        Self {
            kind,
            mag_ammo: spec.mag_size,
            chambered: true,
            reserve_ammo: spec.default_reserve,
            fire_cooldown_s: 0.0,
            reload_remaining_s: 0.0,
            is_tactical_reload: false,
            recoil_pitch_deg: 0.0,
            recoil_yaw_deg: 0.0,
            shots_fired: 0,
        }
    }

    /// Static spec for this weapon.
    #[must_use]
    pub const fn spec(&self) -> VoyagerWeaponSpec {
        self.kind.spec()
    }

    /// Total ready rounds (`mag_ammo + 1` if chambered).
    #[must_use]
    pub const fn total_loaded(&self) -> u16 {
        self.mag_ammo + if self.chambered { 1 } else { 0 }
    }

    /// Maximum loaded capacity including `+1` chambered round.
    #[must_use]
    pub const fn max_loaded_with_chamber(&self) -> u16 {
        self.kind.spec().mag_size + 1
    }

    /// Whether a reload animation is currently in progress.
    #[must_use]
    pub fn is_reloading(&self) -> bool {
        self.reload_remaining_s > 0.0
    }

    /// Begin a tactical (`+1` preserved) or dry reload if needed and reserve ammo exists.
    /// Returns `true` if reload started.
    pub fn start_reload(&mut self) -> bool {
        let spec = self.spec();
        if self.is_reloading() || self.reserve_ammo == 0 {
            return false;
        }
        // Already at full mag + chambered?
        if self.chambered && self.mag_ammo >= spec.mag_size {
            return false;
        }
        if self.chambered {
            self.is_tactical_reload = true;
            self.reload_remaining_s = spec.tactical_reload_s;
        } else {
            self.is_tactical_reload = false;
            self.reload_remaining_s = spec.dry_reload_s;
        }
        true
    }

    /// Advance cyclic cooldown, reload completion, and spring recoil recovery.
    pub fn tick(&mut self, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        self.fire_cooldown_s = (self.fire_cooldown_s - dt_s).max(0.0);

        if self.reload_remaining_s > 0.0 {
            self.reload_remaining_s = (self.reload_remaining_s - dt_s).max(0.0);
            if self.reload_remaining_s <= 0.0 {
                self.finish_reload();
            }
        }

        // Smooth exponential recoil recovery.
        let decay = (-11.0 * dt_s).exp();
        self.recoil_pitch_deg *= decay;
        self.recoil_yaw_deg *= decay;
        if self.recoil_pitch_deg.abs() < 1e-4 {
            self.recoil_pitch_deg = 0.0;
        }
        if self.recoil_yaw_deg.abs() < 1e-4 {
            self.recoil_yaw_deg = 0.0;
        }
    }

    fn finish_reload(&mut self) {
        let spec = self.spec();
        if self.is_tactical_reload && self.chambered {
            // Chamber stays loaded; top up magazine to `mag_size` for `mag_size + 1` total.
            let needed = spec.mag_size.saturating_sub(self.mag_ammo);
            let taken = needed.min(self.reserve_ammo);
            self.mag_ammo += taken;
            self.reserve_ammo -= taken;
        } else {
            // Dry reload: seat fresh magazine, then rack one round into the chamber.
            let needed = spec.mag_size.saturating_sub(self.mag_ammo);
            let taken = needed.min(self.reserve_ammo);
            self.mag_ammo += taken;
            self.reserve_ammo -= taken;
            if !self.chambered && self.mag_ammo > 0 {
                self.mag_ammo -= 1;
                self.chambered = true;
            }
        }
        self.is_tactical_reload = false;
    }

    /// Attempt to fire one shot, consuming the chambered round and auto-chambering from mag.
    /// Applies recoil kick and returns `true` on discharge.
    pub fn try_consume_shot(&mut self, ads_blend: f32) -> bool {
        if self.is_reloading() || self.fire_cooldown_s > 0.0 || !self.chambered {
            return false;
        }
        let spec = self.spec();
        // Consume chambered round; strip next round from magazine if available.
        if self.mag_ammo > 0 {
            self.mag_ammo -= 1;
            self.chambered = true;
        } else {
            self.chambered = false;
        }
        self.fire_cooldown_s = spec.fire_interval_s();
        self.shots_fired = self.shots_fired.saturating_add(1);

        // ADS stabilizes recoil by ~28%.
        let ads_damp = 1.0 - 0.28 * ads_blend.clamp(0.0, 1.0);
        let horiz_sign = if self.shots_fired % 2 == 0 { 1.0 } else { -1.0 };
        self.recoil_pitch_deg =
            (self.recoil_pitch_deg + spec.recoil_vertical_deg * ads_damp).min(18.0);
        self.recoil_yaw_deg = (self.recoil_yaw_deg
            + horiz_sign * spec.recoil_horizontal_deg * ads_damp)
            .clamp(-8.0, 8.0);
        true
    }
}

/// Reticle rendering style for each Voyager optic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VoyagerReticleStyle {
    /// Classic front post & rear aperture notch.
    #[default]
    PostAndNotch,
    /// Crisp 2 MOA glowing crimson dot.
    Dot2Moa,
    /// EOTech-style 65 MOA segmented ring with 1 MOA center dot.
    CircleDot65Moa,
    /// Illuminated 4x BDC chevron with stadia drop ticks.
    ChevronBdc,
    /// Precision 8x mil-dot sniper crosshair with windage hashes.
    MilDotCrosshair,
}

/// All 5 Voyager tactical optics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VoyagerOpticKind {
    /// Backup mechanical iron sights (`1.0x`).
    #[default]
    IronSights,
    /// Reflex red-dot sight (`1.25x`).
    RedDot,
    /// Holographic CQB sight (`1.5x`).
    Holographic,
    /// 4x ACOG magnified combat optic (`4.0x`).
    Acog4x,
    /// 8x long-range precision sniper scope (`8.0x`).
    Sniper8x,
}

impl VoyagerOpticKind {
    /// All 5 optics in cycle order.
    pub const ALL: [Self; 5] = [
        Self::IronSights,
        Self::RedDot,
        Self::Holographic,
        Self::Acog4x,
        Self::Sniper8x,
    ];

    /// Zero-based index.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::IronSights => 0,
            Self::RedDot => 1,
            Self::Holographic => 2,
            Self::Acog4x => 3,
            Self::Sniper8x => 4,
        }
    }

    /// Cycle to the next optic.
    #[must_use]
    pub const fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    /// Numeric optic specification.
    #[must_use]
    pub const fn spec(self) -> VoyagerOpticSpec {
        match self {
            Self::IronSights => VoyagerOpticSpec {
                kind: Self::IronSights,
                display_name: "Iron Sights",
                reticle: VoyagerReticleStyle::PostAndNotch,
                magnification: 1.0,
                hip_fov_deg: 90.0,
                ads_fov_deg: 76.0,
                ads_transition_s: 0.15,
                dual_render_pip: false,
                sensitivity_scale: 0.85,
            },
            Self::RedDot => VoyagerOpticSpec {
                kind: Self::RedDot,
                display_name: "Red Dot 1.25x",
                reticle: VoyagerReticleStyle::Dot2Moa,
                magnification: 1.25,
                hip_fov_deg: 90.0,
                ads_fov_deg: 70.0,
                ads_transition_s: 0.17,
                dual_render_pip: false,
                sensitivity_scale: 0.78,
            },
            Self::Holographic => VoyagerOpticSpec {
                kind: Self::Holographic,
                display_name: "Holographic 1.5x",
                reticle: VoyagerReticleStyle::CircleDot65Moa,
                magnification: 1.5,
                hip_fov_deg: 90.0,
                ads_fov_deg: 64.0,
                ads_transition_s: 0.19,
                dual_render_pip: false,
                sensitivity_scale: 0.72,
            },
            Self::Acog4x => VoyagerOpticSpec {
                kind: Self::Acog4x,
                display_name: "ACOG 4x BDC",
                reticle: VoyagerReticleStyle::ChevronBdc,
                magnification: 4.0,
                hip_fov_deg: 90.0,
                ads_fov_deg: 28.0,
                ads_transition_s: 0.25,
                dual_render_pip: true,
                sensitivity_scale: 0.36,
            },
            Self::Sniper8x => VoyagerOpticSpec {
                kind: Self::Sniper8x,
                display_name: "Sniper 8x Mil-Dot",
                reticle: VoyagerReticleStyle::MilDotCrosshair,
                magnification: 8.0,
                hip_fov_deg: 90.0,
                ads_fov_deg: 14.0,
                ads_transition_s: 0.32,
                dual_render_pip: true,
                sensitivity_scale: 0.20,
            },
        }
    }
}

/// Immutable numeric profile of a Voyager optic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoyagerOpticSpec {
    /// Optic kind.
    pub kind: VoyagerOpticKind,
    /// HUD label.
    pub display_name: &'static str,
    /// Reticle geometry style.
    pub reticle: VoyagerReticleStyle,
    /// Optical magnification factor (`1.0`..=`8.0`).
    pub magnification: f32,
    /// Unaimed hipfire vertical FOV in degrees.
    pub hip_fov_deg: f32,
    /// Fully aimed vertical FOV in degrees.
    pub ads_fov_deg: f32,
    /// Full `0 -> 1` ADS transition time in seconds.
    pub ads_transition_s: f32,
    /// True for magnified scopes that use Picture-in-Picture / overlay vignette.
    pub dual_render_pip: bool,
    /// Mouse look sensitivity multiplier at full ADS.
    pub sensitivity_scale: f32,
}

/// Live optic & ADS transition state (`0.0 = hip`, `1.0 = full ADS`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoyagerOpticState {
    /// Equipped optic.
    pub kind: VoyagerOpticKind,
    /// Smooth ADS blend factor in `[0.0, 1.0]`.
    pub ads_blend: f32,
    /// Whether the player is currently holding ADS (`RMB`).
    pub ads_held: bool,
}

impl Default for VoyagerOpticState {
    fn default() -> Self {
        Self {
            kind: VoyagerOpticKind::RedDot,
            ads_blend: 0.0,
            ads_held: false,
        }
    }
}

impl VoyagerOpticState {
    /// Active optic spec.
    #[must_use]
    pub const fn spec(&self) -> VoyagerOpticSpec {
        self.kind.spec()
    }

    /// Advance smooth ADS blend toward `ads_held`.
    pub fn tick(&mut self, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let rate = 1.0 / self.spec().ads_transition_s.max(0.05);
        if self.ads_held {
            self.ads_blend = (self.ads_blend + rate * dt_s).min(1.0);
        } else {
            self.ads_blend = (self.ads_blend - rate * 1.2 * dt_s).max(0.0);
        }
    }

    /// Interpolated vertical FOV in degrees combining weapon ADS FOV and optic zoom.
    #[must_use]
    pub fn effective_fov_deg(&self, weapon_ads_fov_deg: f32) -> f32 {
        let spec = self.spec();
        // Use the tighter (more zoomed) FOV between the optic and the weapon's native ADS FOV.
        let target_ads_fov = spec.ads_fov_deg.min(weapon_ads_fov_deg);
        let smooth = self.ads_blend * self.ads_blend * (3.0 - 2.0 * self.ads_blend);
        spec.hip_fov_deg + (target_ads_fov - spec.hip_fov_deg) * smooth
    }

    /// Interpolated optical magnification (`1.0` at hip, `spec.magnification` at full ADS).
    #[must_use]
    pub fn effective_magnification(&self) -> f32 {
        let spec = self.spec();
        let smooth = self.ads_blend * self.ads_blend * (3.0 - 2.0 * self.ads_blend);
        1.0 + (spec.magnification - 1.0) * smooth
    }
}

/// Tactical lean (`Z` / `C`), combat slide, and vault boost state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VoyagerTacticalMove {
    /// Smoothed lean factor in `[-1.0, 1.0]` (`-1.0` = full left peek, `+1.0` = full right peek).
    pub lean_amount: f32,
    /// Target lean input in `[-1.0, 1.0]`.
    pub lean_target: f32,
    /// Remaining tactical slide duration in seconds (`> 0.0` while sliding).
    pub slide_timer_s: f32,
    /// Cooldown before next slide can be triggered.
    pub slide_cooldown_s: f32,
    /// Remaining vault boost duration in seconds (`> 0.0` while vaulting).
    pub vault_timer_s: f32,
}

impl VoyagerTacticalMove {
    /// Maximum camera roll angle when leaning (`11.5 deg`).
    pub const MAX_LEAN_ROLL_RAD: f32 = 11.5 * PI / 180.0;
    /// Maximum lateral camera peek offset in meters (`0.42 m`).
    pub const MAX_LEAN_LATERAL_M: f32 = 0.42;
    /// Duration of a tactical slide burst in seconds.
    pub const SLIDE_DURATION_S: f32 = 0.65;
    /// Duration of a tactical obstacle vault boost in seconds.
    pub const VAULT_DURATION_S: f32 = 0.45;

    /// Set desired peek lean (`left_held` = `Z`, `right_held` = `C`).
    pub fn set_lean_input(&mut self, left_held: bool, right_held: bool) {
        self.lean_target = match (left_held, right_held) {
            (true, false) => -1.0,
            (false, true) => 1.0,
            _ => 0.0,
        };
    }

    /// Trigger a tactical slide boost if off cooldown. Returns `true` if started.
    pub fn trigger_slide(&mut self) -> bool {
        if self.slide_timer_s > 0.0 || self.slide_cooldown_s > 0.0 {
            return false;
        }
        self.slide_timer_s = Self::SLIDE_DURATION_S;
        self.slide_cooldown_s = 1.15;
        true
    }

    /// Trigger a tactical vault boost over waist-high cover. Returns `true` if started.
    pub fn trigger_vault(&mut self) -> bool {
        if self.vault_timer_s > 0.0 {
            return false;
        }
        self.vault_timer_s = Self::VAULT_DURATION_S;
        self.slide_timer_s = 0.0;
        true
    }

    /// Advance lean interpolation, slide, and vault timers.
    pub fn tick(&mut self, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        // Smooth exponential lean interpolation (~12 rad/s response).
        let alpha = 1.0 - (-12.0 * dt_s).exp();
        self.lean_amount =
            (self.lean_amount + (self.lean_target - self.lean_amount) * alpha).clamp(-1.0, 1.0);
        if (self.lean_amount - self.lean_target).abs() < 1e-4 {
            self.lean_amount = self.lean_target;
        }

        self.slide_timer_s = (self.slide_timer_s - dt_s).max(0.0);
        self.slide_cooldown_s = (self.slide_cooldown_s - dt_s).max(0.0);
        self.vault_timer_s = (self.vault_timer_s - dt_s).max(0.0);
    }

    /// Current camera roll angle in radians from peek lean.
    #[must_use]
    pub fn lean_roll_rad(&self) -> f32 {
        self.lean_amount * Self::MAX_LEAN_ROLL_RAD
    }

    /// Current lateral camera peek offset in meters (`-0.42..=+0.42`).
    #[must_use]
    pub fn lean_lateral_offset_m(&self) -> f32 {
        self.lean_amount * Self::MAX_LEAN_LATERAL_M
    }

    /// World-space camera offset combining lateral peek lean, slide crouch drop, and vault lift.
    #[must_use]
    pub fn camera_offset_world(&self, right_vec: [f32; 3]) -> [f32; 3] {
        let right = v3_normalize(right_vec, [1.0, 0.0, 0.0]);
        let lat = self.lean_lateral_offset_m();
        let slide_drop = if self.slide_timer_s > 0.0 {
            let u = (self.slide_timer_s / Self::SLIDE_DURATION_S).clamp(0.0, 1.0);
            -0.68 * (u * PI).sin().max(0.25)
        } else {
            0.0
        };
        let vault_lift = if self.vault_timer_s > 0.0 {
            let u = 1.0 - (self.vault_timer_s / Self::VAULT_DURATION_S).clamp(0.0, 1.0);
            0.95 * (u * PI).sin()
        } else {
            0.0
        };
        [
            right[0] * lat,
            right[1] * lat + slide_drop + vault_lift,
            right[2] * lat,
        ]
    }

    /// Extra horizontal movement speed bonus in `m/s` during slide or vault.
    #[must_use]
    pub fn speed_boost_mps(&self) -> f32 {
        if self.slide_timer_s > 0.0 {
            let u = (self.slide_timer_s / Self::SLIDE_DURATION_S).clamp(0.0, 1.0);
            5.2 * u
        } else if self.vault_timer_s > 0.0 {
            3.6
        } else {
            0.0
        }
    }

    /// True while sliding.
    #[must_use]
    pub fn is_sliding(&self) -> bool {
        self.slide_timer_s > 0.0
    }

    /// True while vaulting.
    #[must_use]
    pub fn is_vaulting(&self) -> bool {
        self.vault_timer_s > 0.0
    }
}

// ============================================================================
// 3. Ballistic Projectiles, Tactical Targets, Drones & Hit Feedback
// ============================================================================

/// Live gravity-affected ballistic projectile & 3D tracer segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoyagerProjectile {
    /// Previous tick world position (tail of swept segment & tracer ribbon).
    pub prev_pos: [f32; 3],
    /// Current world position (head of swept segment).
    pub pos: [f32; 3],
    /// Current velocity vector in `m/s`.
    pub vel: [f32; 3],
    /// Base kinetic damage on body hit.
    pub damage: f32,
    /// Critical headshot / drone-core multiplier.
    pub headshot_multiplier: f32,
    /// Elapsed flight time in seconds.
    pub age_s: f32,
    /// Maximum lifetime before despawn in seconds.
    pub max_lifetime_s: f32,
    /// Source weapon archetype.
    pub weapon: VoyagerWeaponKind,
    /// Tracer ribbon color `[r, g, b, a]`.
    pub tracer_rgba: [f32; 4],
    /// Whether this projectile is still in flight.
    pub active: bool,
}

/// Kind of tactical proving-ground target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VoyagerTargetKind {
    /// Static steel silhouette pop-up target with head/body zones & 4s auto-reset.
    SteelPopup,
    /// Patrolling hovering armored drone orbiting above the arena.
    ArmoredDrone,
}

/// Live tactical target or hovering armored drone in `VoyagerLiveArena`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoyagerTarget {
    /// Unique target ID (`1..=6`).
    pub id: u32,
    /// Target archetype.
    pub kind: VoyagerTargetKind,
    /// Display callsign / range label.
    pub label: &'static str,
    /// Anchor position (base for steel pop-ups, orbit center for drones).
    pub anchor_pos: [f32; 3],
    /// Current world-space center of the target body.
    pub pos: [f32; 3],
    /// Body AABB half-extents in meters.
    pub body_half_extents: [f32; 3],
    /// Head / critical sensor core offset relative to `pos`.
    pub head_offset: [f32; 3],
    /// Head / critical sensor core sphere radius in meters.
    pub head_radius_m: f32,
    /// Current health points.
    pub hp: f32,
    /// Maximum health points.
    pub max_hp: f32,
    /// True when alive / upright and hittable.
    pub alive: bool,
    /// Remaining seconds until auto-reset (steel targets: 4.0s) or respawn (drones: 5.0s).
    pub respawn_timer_s: f32,
    /// Knockdown tilt angle in radians (`0.0` upright, `FRAC_PI_2` knocked flat).
    pub knockdown_angle_rad: f32,
    /// Orbit radius in meters (for `ArmoredDrone`; `0.0` for static targets).
    pub orbit_radius_m: f32,
    /// Orbit angular speed in `rad/s`.
    pub orbit_speed_rad_s: f32,
    /// Current orbit phase in radians.
    pub orbit_phase_rad: f32,
    /// Vertical bob amplitude in meters.
    pub bob_amplitude_m: f32,
    /// Short flash timer (`0.0..=0.25s`) when struck for emissive hit feedback.
    pub hit_flash_s: f32,
}

impl VoyagerTarget {
    /// World-space center of the headshot / drone core critical sphere.
    #[must_use]
    pub fn head_world_pos(&self) -> [f32; 3] {
        v3_add(self.pos, self.head_offset)
    }

    /// Advance drone patrol orbit, knockdown animation, hit flash, and auto-reset/respawn.
    pub fn tick(&mut self, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        self.hit_flash_s = (self.hit_flash_s - dt_s).max(0.0);

        if self.kind == VoyagerTargetKind::ArmoredDrone && self.alive {
            self.orbit_phase_rad = (self.orbit_phase_rad + self.orbit_speed_rad_s * dt_s) % TAU;
            let bob = (self.orbit_phase_rad * 2.0).sin() * self.bob_amplitude_m;
            self.pos = [
                self.anchor_pos[0] + self.orbit_radius_m * self.orbit_phase_rad.cos(),
                self.anchor_pos[1] + bob,
                self.anchor_pos[2] + self.orbit_radius_m * self.orbit_phase_rad.sin(),
            ];
        }

        if !self.alive {
            if self.kind == VoyagerTargetKind::SteelPopup {
                self.knockdown_angle_rad = (self.knockdown_angle_rad + 9.0 * dt_s).min(FRAC_PI_2);
            }
            self.respawn_timer_s = (self.respawn_timer_s - dt_s).max(0.0);
            if self.respawn_timer_s <= 0.0 {
                self.alive = true;
                self.hp = self.max_hp;
                self.knockdown_angle_rad = 0.0;
            }
        } else if self.kind == VoyagerTargetKind::SteelPopup && self.knockdown_angle_rad > 0.0 {
            self.knockdown_angle_rad = (self.knockdown_angle_rad - 7.5 * dt_s).max(0.0);
        }
    }
}

/// Crisp hit feedback event for HUD hitmarkers, audio pings, and kill-feed streaks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VoyagerHitFeedback {
    /// Standard body / armor plate hit.
    Hit {
        /// Struck target ID.
        target_id: u32,
        /// World-space impact coordinate.
        impact_pos: [f32; 3],
        /// Damage dealt.
        damage: f32,
    },
    /// Precision headshot or armored drone core critical hit.
    Headshot {
        /// Struck target ID.
        target_id: u32,
        /// World-space impact coordinate.
        impact_pos: [f32; 3],
        /// Critical damage dealt.
        damage: f32,
    },
    /// Target knocked down (steel pop-up) or destroyed (armored drone explosion).
    TargetDown {
        /// Defeated target ID.
        target_id: u32,
        /// Target kind (for steel clang vs. drone explosion audio/VFX).
        kind: VoyagerTargetKind,
        /// World-space explosion / knockdown coordinate.
        impact_pos: [f32; 3],
        /// Whether the finishing blow was a headshot / core crit.
        was_headshot: bool,
    },
    /// Consecutive takedown milestone (`streak >= 3`).
    KillStreak {
        /// Current consecutive takedown count.
        streak: u32,
        /// World-space coordinate of the milestone takedown.
        impact_pos: [f32; 3],
    },
}

/// Short-lived 3D impact spark / drone explosion burst for GPU particle rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoyagerImpactVfx {
    /// World-space burst origin.
    pub pos: [f32; 3],
    /// Burst color `[r, g, b, a]`.
    pub color_rgba: [f32; 4],
    /// Initial spark radius in meters.
    pub radius_m: f32,
    /// Remaining lifetime in seconds.
    pub remaining_s: f32,
    /// Total initial lifetime in seconds.
    pub duration_s: f32,
    /// True for a large drone destruction explosion, false for metallic bullet spark.
    pub is_explosion: bool,
}

/// Semantic category for exported 3D arena prop meshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArenaPropKind {
    /// Concrete shooting range floor pad.
    RangeFloorPad,
    /// Full-height armored tactical cover wall.
    CoverWall,
    /// Waist-high vaultable ballistic barrier.
    BarrierLow,
    /// Steel base pedestal for a pop-up target.
    TargetStand,
    /// Steel torso plate of a pop-up target.
    TargetPlate,
    /// Steel headshot gong plate of a pop-up target.
    TargetHeadPlate,
    /// Hovering armored tactical drone chassis.
    ArmoredDrone,
    /// Glowing critical sensor core on an armored drone.
    DroneCore,
}

/// World-space oriented box descriptor ready for `fernbank_world_props.rs` GPU mesh rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArenaPropBox {
    /// Human-readable prop label.
    pub label: &'static str,
    /// Semantic prop kind.
    pub kind: ArenaPropKind,
    /// World-space box center `[x, y, z]` in meters.
    pub center: [f32; 3],
    /// Local half-extents `[hx, hy, hz]` in meters.
    pub half_extents: [f32; 3],
    /// Heading rotation around Y in radians.
    pub yaw_rad: f32,
    /// Pitch tilt around X in radians (used for knocked-down steel targets).
    pub pitch_rad: f32,
    /// Base albedo color `[r, g, b, a]`.
    pub color_rgba: [f32; 4],
    /// PBR metallic factor `[0.0, 1.0]`.
    pub metallic: f32,
    /// PBR roughness factor `[0.0, 1.0]`.
    pub roughness: f32,
    /// Emissive intensity multiplier (`> 0.0` for drone cores & hit-flashed plates).
    pub emissive_strength: f32,
}

/// Complete live 1:1 Voyager FPS Tactical Arena simulation.
#[derive(Clone, Debug)]
pub struct VoyagerLiveArena {
    /// World-space origin of the proving ground (matches `FernbankZone::VoyagerArena`).
    pub origin: [f32; 3],
    /// Active camera perspective (`FirstPerson` or `ThirdPerson`).
    pub perspective: VoyagerPerspective,
    /// Equipped weapon slot index into `loadout` (`0..5`).
    pub active_weapon_idx: usize,
    /// All 5 Voyager weapons with independent magazine / `+1` chamber state.
    pub loadout: [VoyagerWeaponRuntime; 5],
    /// Active optic & ADS blend state.
    pub optic: VoyagerOpticState,
    /// Tactical peek lean, slide, and vault state.
    pub movement: VoyagerTacticalMove,
    /// Active ballistic projectiles in flight.
    pub projectiles: Vec<VoyagerProjectile>,
    /// 3 static steel pop-up targets + 3 patrolling armored drones.
    pub targets: [VoyagerTarget; 6],
    /// Hit feedback events emitted during the most recent `tick()`.
    pub recent_feedback: Vec<VoyagerHitFeedback>,
    /// Short-lived 3D impact sparks & drone explosions.
    pub impact_vfx: Vec<VoyagerImpactVfx>,
    /// Consecutive target takedowns within the streak window.
    pub kill_streak: u32,
    /// Remaining seconds before `kill_streak` resets if no new takedown occurs.
    pub streak_timer_s: f32,
    /// Total hits registered in this session.
    pub total_hits: u32,
    /// Total headshots / drone-core crits registered in this session.
    pub total_headshots: u32,
    /// Total targets downed / drones destroyed in this session.
    pub total_takedowns: u32,
}

impl Default for VoyagerLiveArena {
    fn default() -> Self {
        Self::new()
    }
}

impl VoyagerLiveArena {
    /// Steel pop-up target auto-reset delay in seconds.
    pub const STEEL_RESET_S: f32 = 4.0;
    /// Armored drone respawn delay in seconds.
    pub const DRONE_RESPAWN_S: f32 = 5.0;
    /// Kill-streak combo decay window in seconds.
    pub const STREAK_WINDOW_S: f32 = 8.0;

    /// Construct a live Voyager Tactical Arena anchored at `FernbankZone::VoyagerArena`.
    #[must_use]
    pub fn new() -> Self {
        Self::at_origin(FernbankZone::VoyagerArena.waypoint().spawn_pos)
    }

    /// Construct a live Voyager Tactical Arena anchored at an arbitrary world `origin`.
    #[must_use]
    pub fn at_origin(origin: [f32; 3]) -> Self {
        let loadout = [
            VoyagerWeaponRuntime::new(VoyagerWeaponKind::Carbine),
            VoyagerWeaponRuntime::new(VoyagerWeaponKind::MarksmanDmr),
            VoyagerWeaponRuntime::new(VoyagerWeaponKind::TacticalShotgun),
            VoyagerWeaponRuntime::new(VoyagerWeaponKind::SubmachineGun),
            VoyagerWeaponRuntime::new(VoyagerWeaponKind::Sidearm),
        ];

        let targets = [
            // 3 static steel pop-up targets at staggered tactical ranges (18m, 34m, 52m).
            Self::make_steel_target(1, "Steel Alpha (18m)", v3_add(origin, [-6.5, 1.05, 18.0])),
            Self::make_steel_target(2, "Steel Bravo (34m)", v3_add(origin, [2.0, 1.05, 34.0])),
            Self::make_steel_target(3, "Steel Charlie (52m)", v3_add(origin, [10.5, 1.05, 52.0])),
            // 3 patrolling hovering armored tactical drones above the proving ground.
            Self::make_drone_target(
                4,
                "Aegis Drone-01",
                v3_add(origin, [-8.0, 6.5, 24.0]),
                6.5,
                0.85,
                0.0,
                0.55,
            ),
            Self::make_drone_target(
                5,
                "Aegis Drone-02",
                v3_add(origin, [6.0, 8.2, 38.0]),
                8.5,
                -0.68,
                2.1,
                0.70,
            ),
            Self::make_drone_target(
                6,
                "Aegis Drone-03",
                v3_add(origin, [0.0, 10.5, 50.0]),
                11.0,
                0.52,
                4.2,
                0.85,
            ),
        ];

        Self {
            origin,
            perspective: VoyagerPerspective::FirstPerson,
            active_weapon_idx: 0,
            loadout,
            optic: VoyagerOpticState::default(),
            movement: VoyagerTacticalMove::default(),
            projectiles: Vec::with_capacity(64),
            targets,
            recent_feedback: Vec::with_capacity(16),
            impact_vfx: Vec::with_capacity(32),
            kill_streak: 0,
            streak_timer_s: 0.0,
            total_hits: 0,
            total_headshots: 0,
            total_takedowns: 0,
        }
    }

    fn make_steel_target(id: u32, label: &'static str, pos: [f32; 3]) -> VoyagerTarget {
        VoyagerTarget {
            id,
            kind: VoyagerTargetKind::SteelPopup,
            label,
            anchor_pos: pos,
            pos,
            body_half_extents: [0.36, 0.58, 0.14],
            head_offset: [0.0, 0.78, 0.0],
            head_radius_m: 0.22,
            hp: 100.0,
            max_hp: 100.0,
            alive: true,
            respawn_timer_s: 0.0,
            knockdown_angle_rad: 0.0,
            orbit_radius_m: 0.0,
            orbit_speed_rad_s: 0.0,
            orbit_phase_rad: 0.0,
            bob_amplitude_m: 0.0,
            hit_flash_s: 0.0,
        }
    }

    fn make_drone_target(
        id: u32,
        label: &'static str,
        anchor: [f32; 3],
        orbit_radius_m: f32,
        orbit_speed_rad_s: f32,
        initial_phase_rad: f32,
        bob_amplitude_m: f32,
    ) -> VoyagerTarget {
        let pos = [
            anchor[0] + orbit_radius_m * initial_phase_rad.cos(),
            anchor[1] + (initial_phase_rad * 2.0).sin() * bob_amplitude_m,
            anchor[2] + orbit_radius_m * initial_phase_rad.sin(),
        ];
        VoyagerTarget {
            id,
            kind: VoyagerTargetKind::ArmoredDrone,
            label,
            anchor_pos: anchor,
            pos,
            body_half_extents: [0.72, 0.36, 0.72],
            head_offset: [0.0, -0.22, 0.0],
            head_radius_m: 0.26,
            hp: 140.0,
            max_hp: 140.0,
            alive: true,
            respawn_timer_s: 0.0,
            knockdown_angle_rad: 0.0,
            orbit_radius_m,
            orbit_speed_rad_s,
            orbit_phase_rad: initial_phase_rad,
            bob_amplitude_m,
            hit_flash_s: 0.0,
        }
    }

    /// Currently equipped weapon runtime (read-only).
    #[must_use]
    pub fn active_weapon(&self) -> &VoyagerWeaponRuntime {
        &self.loadout[self.active_weapon_idx]
    }

    /// Currently equipped weapon runtime (mutable).
    pub fn active_weapon_mut(&mut self) -> &mut VoyagerWeaponRuntime {
        &mut self.loadout[self.active_weapon_idx]
    }

    /// Equip a specific weapon archetype.
    pub fn select_weapon(&mut self, kind: VoyagerWeaponKind) {
        self.active_weapon_idx = kind.index();
    }

    /// Cycle to the next weapon in the 5-slot Voyager loadout.
    pub fn cycle_weapon(&mut self) -> VoyagerWeaponKind {
        self.active_weapon_idx = (self.active_weapon_idx + 1) % self.loadout.len();
        self.active_weapon().kind
    }

    /// Equip a specific Voyager optic.
    pub fn select_optic(&mut self, kind: VoyagerOpticKind) {
        self.optic.kind = kind;
    }

    /// Cycle through all 5 Voyager optics.
    pub fn cycle_optic(&mut self) -> VoyagerOpticKind {
        self.optic.kind = self.optic.kind.next();
        self.optic.kind
    }

    /// Toggle between First-Person (`1P`) and Third-Person (`3P`) tactical camera.
    pub fn toggle_perspective(&mut self) -> VoyagerPerspective {
        self.perspective = self.perspective.toggled();
        self.perspective
    }

    /// Begin a `+1` tactical reload or dry reload on the active weapon.
    pub fn start_reload(&mut self) -> bool {
        self.active_weapon_mut().start_reload()
    }

    /// Current effective camera vertical FOV in degrees (accounts for active weapon + optic ADS).
    #[must_use]
    pub fn effective_fov_deg(&self) -> f32 {
        self.optic
            .effective_fov_deg(self.active_weapon().spec().ads_fov_deg)
    }

    /// Fire the active weapon from `muzzle_pos` along `aim_dir`, spawning gravity-affected
    /// ballistic projectiles (1 for rifles/SMG/sidearm, 8 golden-angle pellets for Shotgun).
    /// Returns the number of projectiles spawned (`0` if reloading, on cooldown, or empty).
    pub fn fire(&mut self, muzzle_pos: [f32; 3], aim_dir: [f32; 3]) -> usize {
        let ads_blend = self.optic.ads_blend;
        let shot_ok = self.active_weapon_mut().try_consume_shot(ads_blend);
        if !shot_ok {
            return 0;
        }

        let weapon = *self.active_weapon();
        let spec = weapon.spec();
        let fwd = v3_normalize(aim_dir, [0.0, 0.0, 1.0]);
        let world_up = if fwd[1].abs() > 0.96 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let right = v3_normalize(v3_cross(world_up, fwd), [1.0, 0.0, 0.0]);
        let up = v3_normalize(v3_cross(fwd, right), [0.0, 1.0, 0.0]);

        let pellet_count = spec.pellet_count.max(1) as usize;
        // ADS tightens spread significantly (by 65% on single-shot, 25% on shotgun buckshot).
        let spread_scale = if pellet_count > 1 {
            1.0 - 0.25 * ads_blend.clamp(0.0, 1.0)
        } else {
            1.0 - 0.65 * ads_blend.clamp(0.0, 1.0)
        };
        let max_spread_rad = (spec.spread_deg * spread_scale).to_radians();

        for i in 0..pellet_count {
            let dir = if pellet_count == 1 {
                // Single projectile: exact aim vector when fully ADS, tiny deterministic cone when hipfiring.
                if max_spread_rad > 1e-5 && ads_blend < 0.95 {
                    let angle = (weapon.shots_fired as f32) * GOLDEN_ANGLE_RAD;
                    let r = max_spread_rad * 0.35 * (1.0 - ads_blend);
                    let offset = v3_add(
                        v3_scale(right, angle.cos() * r),
                        v3_scale(up, angle.sin() * r),
                    );
                    v3_normalize(v3_add(fwd, offset), fwd)
                } else {
                    fwd
                }
            } else {
                // 8-pellet golden-angle phyllotaxis buckshot pattern.
                let frac = ((i as f32 + 0.5) / pellet_count as f32).sqrt();
                let theta = (i as f32) * GOLDEN_ANGLE_RAD + (weapon.shots_fired as f32) * 0.37;
                let r = max_spread_rad * frac;
                let offset = v3_add(
                    v3_scale(right, theta.cos() * r),
                    v3_scale(up, theta.sin() * r),
                );
                v3_normalize(v3_add(fwd, offset), fwd)
            };

            self.projectiles.push(VoyagerProjectile {
                prev_pos: muzzle_pos,
                pos: muzzle_pos,
                vel: v3_scale(dir, spec.muzzle_velocity_mps),
                damage: spec.base_damage,
                headshot_multiplier: spec.headshot_multiplier,
                age_s: 0.0,
                max_lifetime_s: 3.5,
                weapon: spec.kind,
                tracer_rgba: spec.tracer_rgba,
                active: true,
            });
        }

        pellet_count
    }

    /// Advance weapon timers, optic ADS blend, tactical movement, patrolling drones,
    /// ballistic projectile gravity integration, swept hit detection, and VFX lifetimes.
    /// Returns a slice of [`VoyagerHitFeedback`] emitted on this tick.
    pub fn tick(&mut self, dt_s: f32) -> &[VoyagerHitFeedback] {
        self.recent_feedback.clear();
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return &self.recent_feedback;
        }

        for w in &mut self.loadout {
            w.tick(dt_s);
        }
        self.optic.tick(dt_s);
        self.movement.tick(dt_s);

        if self.streak_timer_s > 0.0 {
            self.streak_timer_s = (self.streak_timer_s - dt_s).max(0.0);
            if self.streak_timer_s <= 0.0 {
                self.kill_streak = 0;
            }
        }

        for target in &mut self.targets {
            target.tick(dt_s);
        }

        // Integrate ballistic projectiles with `-9.81 m/s²` gravity and swept hit detection.
        let floor_y = self.origin[1] - 0.5;
        for proj in &mut self.projectiles {
            if !proj.active {
                continue;
            }
            proj.prev_pos = proj.pos;
            // Semi-implicit Euler with exact gravity midpoint displacement.
            let half_g_dt2 = 0.5 * BALLISTIC_GRAVITY_MPS2 * dt_s * dt_s;
            proj.pos = [
                proj.pos[0] + proj.vel[0] * dt_s,
                proj.pos[1] + proj.vel[1] * dt_s - half_g_dt2,
                proj.pos[2] + proj.vel[2] * dt_s,
            ];
            proj.vel[1] -= BALLISTIC_GRAVITY_MPS2 * dt_s;
            proj.age_s += dt_s;

            // Find closest hit along the swept segment `prev_pos -> pos`.
            let mut best_hit: Option<(f32, usize, bool, [f32; 3])> = None;
            for (idx, target) in self.targets.iter().enumerate() {
                if !target.alive {
                    continue;
                }
                // Check critical headshot / drone-core sphere first; if a shot pierces the
                // critical zone of a target, prioritize the critical hit over the outer hull.
                if let Some((t, hit_pos)) = segment_sphere_hit(
                    proj.prev_pos,
                    proj.pos,
                    target.head_world_pos(),
                    target.head_radius_m,
                ) {
                    if best_hit.is_none_or(|b| t < b.0) {
                        best_hit = Some((t, idx, true, hit_pos));
                    }
                } else if let Some((t, hit_pos)) = segment_aabb_hit(
                    proj.prev_pos,
                    proj.pos,
                    target.pos,
                    target.body_half_extents,
                ) {
                    if best_hit.is_none_or(|b| t < b.0) {
                        best_hit = Some((t, idx, false, hit_pos));
                    }
                }
            }

            if let Some((_, target_idx, is_headshot, hit_pos)) = best_hit {
                proj.active = false;
                proj.pos = hit_pos;
                let damage = if is_headshot {
                    proj.damage * proj.headshot_multiplier
                } else {
                    proj.damage
                };

                let target = &mut self.targets[target_idx];
                target.hp = (target.hp - damage).max(0.0);
                target.hit_flash_s = 0.22;
                let target_id = target.id;
                let target_kind = target.kind;

                self.total_hits = self.total_hits.saturating_add(1);
                if is_headshot {
                    self.total_headshots = self.total_headshots.saturating_add(1);
                    self.recent_feedback.push(VoyagerHitFeedback::Headshot {
                        target_id,
                        impact_pos: hit_pos,
                        damage,
                    });
                } else {
                    self.recent_feedback.push(VoyagerHitFeedback::Hit {
                        target_id,
                        impact_pos: hit_pos,
                        damage,
                    });
                }

                // Emit impact spark VFX.
                self.impact_vfx.push(VoyagerImpactVfx {
                    pos: hit_pos,
                    color_rgba: if is_headshot {
                        [1.0, 0.28, 0.16, 1.0]
                    } else {
                        [1.0, 0.85, 0.35, 1.0]
                    },
                    radius_m: if is_headshot { 0.45 } else { 0.28 },
                    remaining_s: 0.25,
                    duration_s: 0.25,
                    is_explosion: false,
                });

                if target.hp <= 0.0 {
                    target.alive = false;
                    target.respawn_timer_s = match target_kind {
                        VoyagerTargetKind::SteelPopup => Self::STEEL_RESET_S,
                        VoyagerTargetKind::ArmoredDrone => Self::DRONE_RESPAWN_S,
                    };
                    self.total_takedowns = self.total_takedowns.saturating_add(1);
                    self.kill_streak = self.kill_streak.saturating_add(1);
                    self.streak_timer_s = Self::STREAK_WINDOW_S;

                    self.recent_feedback.push(VoyagerHitFeedback::TargetDown {
                        target_id,
                        kind: target_kind,
                        impact_pos: hit_pos,
                        was_headshot: is_headshot,
                    });

                    if target_kind == VoyagerTargetKind::ArmoredDrone {
                        self.impact_vfx.push(VoyagerImpactVfx {
                            pos: hit_pos,
                            color_rgba: [1.0, 0.48, 0.12, 1.0],
                            radius_m: 2.4,
                            remaining_s: 0.65,
                            duration_s: 0.65,
                            is_explosion: true,
                        });
                    }

                    if self.kill_streak >= 3 {
                        self.recent_feedback.push(VoyagerHitFeedback::KillStreak {
                            streak: self.kill_streak,
                            impact_pos: hit_pos,
                        });
                    }
                }
            } else if proj.age_s >= proj.max_lifetime_s || proj.pos[1] < floor_y {
                proj.active = false;
            }
        }

        self.projectiles.retain(|p| p.active);

        for vfx in &mut self.impact_vfx {
            vfx.remaining_s = (vfx.remaining_s - dt_s).max(0.0);
        }
        self.impact_vfx.retain(|v| v.remaining_s > 0.0);

        &self.recent_feedback
    }

    /// Export world-space cover walls, range pad, target stands, live pop-up plates, and
    /// patrolling armored drone transforms for `fernbank_world_props.rs` 3D GPU mesh rendering.
    #[must_use]
    pub fn arena_prop_boxes(&self) -> Vec<ArenaPropBox> {
        let o = self.origin;
        let mut boxes = Vec::with_capacity(28);

        // 1. Tactical Proving Ground concrete pad.
        boxes.push(ArenaPropBox {
            label: "Sisko Range Floor Pad",
            kind: ArenaPropKind::RangeFloorPad,
            center: v3_add(o, [0.0, -0.25, 28.0]),
            half_extents: [22.0, 0.25, 34.0],
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            color_rgba: [0.22, 0.24, 0.27, 1.0],
            metallic: 0.08,
            roughness: 0.88,
            emissive_strength: 0.0,
        });

        // 2. Armored peek cover walls & vaultable waist-high ballistic barriers.
        let cover_defs: [(&'static str, ArenaPropKind, [f32; 3], [f32; 3], f32); 6] = [
            (
                "Left Peek Wall",
                ArenaPropKind::CoverWall,
                [-4.5, 1.15, 7.5],
                [1.8, 1.15, 0.35],
                0.08,
            ),
            (
                "Right Peek Wall",
                ArenaPropKind::CoverWall,
                [4.8, 1.15, 8.5],
                [1.8, 1.15, 0.35],
                -0.10,
            ),
            (
                "Center Vault Barrier",
                ArenaPropKind::BarrierLow,
                [0.2, 0.55, 6.2],
                [2.1, 0.55, 0.30],
                0.0,
            ),
            (
                "Midfield Left Cover",
                ArenaPropKind::CoverWall,
                [-9.5, 1.25, 22.0],
                [2.4, 1.25, 0.40],
                0.22,
            ),
            (
                "Midfield Right Barrier",
                ArenaPropKind::BarrierLow,
                [8.5, 0.58, 25.0],
                [2.6, 0.58, 0.35],
                -0.18,
            ),
            (
                "Backstop Berm Wall",
                ArenaPropKind::CoverWall,
                [0.0, 2.2, 60.0],
                [20.0, 2.2, 0.80],
                0.0,
            ),
        ];

        for (label, kind, rel_pos, half_extents, yaw_rad) in cover_defs {
            let is_low = kind == ArenaPropKind::BarrierLow;
            boxes.push(ArenaPropBox {
                label,
                kind,
                center: v3_add(o, rel_pos),
                half_extents,
                yaw_rad,
                pitch_rad: 0.0,
                color_rgba: if is_low {
                    [0.36, 0.38, 0.40, 1.0]
                } else {
                    [0.28, 0.30, 0.34, 1.0]
                },
                metallic: 0.25,
                roughness: 0.72,
                emissive_strength: 0.0,
            });
        }

        // 3. Live targets (3 steel pop-ups + 3 orbiting armored drones).
        for target in &self.targets {
            let flash = if target.hit_flash_s > 0.0 { 1.4 } else { 0.0 };
            match target.kind {
                VoyagerTargetKind::SteelPopup => {
                    // Heavy steel base stand.
                    boxes.push(ArenaPropBox {
                        label: target.label,
                        kind: ArenaPropKind::TargetStand,
                        center: [
                            target.anchor_pos[0],
                            target.anchor_pos[1] - 0.85,
                            target.anchor_pos[2],
                        ],
                        half_extents: [0.55, 0.20, 0.45],
                        yaw_rad: 0.0,
                        pitch_rad: 0.0,
                        color_rgba: [0.18, 0.20, 0.22, 1.0],
                        metallic: 0.82,
                        roughness: 0.42,
                        emissive_strength: 0.0,
                    });
                    // Torso plate (pitches flat to `FRAC_PI_2` when knocked down).
                    boxes.push(ArenaPropBox {
                        label: target.label,
                        kind: ArenaPropKind::TargetPlate,
                        center: target.pos,
                        half_extents: target.body_half_extents,
                        yaw_rad: 0.0,
                        pitch_rad: target.knockdown_angle_rad,
                        color_rgba: if target.hit_flash_s > 0.0 {
                            [1.0, 0.55, 0.18, 1.0]
                        } else if target.alive {
                            [0.86, 0.88, 0.90, 1.0]
                        } else {
                            [0.35, 0.36, 0.38, 1.0]
                        },
                        metallic: 0.88,
                        roughness: 0.32,
                        emissive_strength: flash,
                    });
                    // Headshot gong plate.
                    boxes.push(ArenaPropBox {
                        label: target.label,
                        kind: ArenaPropKind::TargetHeadPlate,
                        center: target.head_world_pos(),
                        half_extents: [target.head_radius_m, target.head_radius_m, 0.09],
                        yaw_rad: 0.0,
                        pitch_rad: target.knockdown_angle_rad,
                        color_rgba: if target.alive {
                            [0.95, 0.24, 0.18, 1.0]
                        } else {
                            [0.35, 0.22, 0.22, 1.0]
                        },
                        metallic: 0.85,
                        roughness: 0.30,
                        emissive_strength: if target.alive { 0.35 + flash } else { 0.0 },
                    });
                }
                VoyagerTargetKind::ArmoredDrone => {
                    if !target.alive {
                        continue;
                    }
                    // Hovering armored drone hull.
                    boxes.push(ArenaPropBox {
                        label: target.label,
                        kind: ArenaPropKind::ArmoredDrone,
                        center: target.pos,
                        half_extents: target.body_half_extents,
                        yaw_rad: target.orbit_phase_rad + FRAC_PI_2,
                        pitch_rad: 0.0,
                        color_rgba: if target.hit_flash_s > 0.0 {
                            [1.0, 0.65, 0.22, 1.0]
                        } else {
                            [0.20, 0.24, 0.30, 1.0]
                        },
                        metallic: 0.90,
                        roughness: 0.28,
                        emissive_strength: flash,
                    });
                    // Glowing sensor core (critical hitbox).
                    boxes.push(ArenaPropBox {
                        label: target.label,
                        kind: ArenaPropKind::DroneCore,
                        center: target.head_world_pos(),
                        half_extents: [0.22, 0.18, 0.22],
                        yaw_rad: target.orbit_phase_rad + FRAC_PI_2,
                        pitch_rad: 0.0,
                        color_rgba: [0.18, 0.92, 1.0, 1.0],
                        metallic: 0.20,
                        roughness: 0.15,
                        emissive_strength: 1.8 + flash,
                    });
                }
            }
        }

        boxes
    }
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zone_fast_travel_all_six_zones_and_wraparound() {
        let mut ft = ZoneFastTravel::new();
        assert_eq!(ft.current_zone(), FernbankZone::CoastalBay);
        assert_eq!(ft.current_waypoint().spawn_pos, [0.0, 2.0, 0.0]);
        assert_eq!(ft.visited_count(), 1);
        assert!(!ft.zone_name().is_empty());
        assert!(!ft.zone_subtitle().is_empty());
        assert!(!ft.zone_controls_hint().is_empty());

        // Forward cycle visits all 6 zones and wraps cleanly back to CoastalBay.
        let expected_order = [
            FernbankZone::WaterfallCliff,
            FernbankZone::VoyagerArena,
            FernbankZone::CitySampleHighway,
            FernbankZone::XTrickyPeak,
            FernbankZone::SkatePlaza,
            FernbankZone::AegeanHarbor,
            FernbankZone::CoastalBay,
        ];
        for expected in expected_order {
            let wp = ft.next_zone();
            assert_eq!(wp.zone, expected);
            assert_eq!(ft.current_zone(), expected);
        }
        assert_eq!(ft.visited_count(), 7);
        assert_eq!(ft.teleport_count(), 7);

        // Backward wraparound from CoastalBay goes to SkatePlaza.
        let prev = ft.prev_zone();
        assert_eq!(prev.zone, FernbankZone::AegeanHarbor);

        // Direct jump and nearest-zone query match exact coordinates.
        let voyager_wp = ft.jump_to(FernbankZone::VoyagerArena);
        assert_eq!(voyager_wp.spawn_pos, [140.0, 12.0, -90.0]);
        let (nearest, dist) = ZoneFastTravel::nearest_zone([219.0, 95.0, 181.0]);
        assert_eq!(nearest.zone, FernbankZone::XTrickyPeak);
        assert!(dist < 2.0, "expected < 2m from XTrickyPeak, got {dist}");

        // WaterfallCliff aligns with WaterfallCliffSite::fernbank_coastal_overlook().
        let wf = FernbankZone::WaterfallCliff.waypoint();
        assert_eq!(wf.spawn_pos, WATERFALL_OVERLOOK_SPAWN_POS);
        assert_eq!(wf.secondary_anchor, Some(WATERFALL_PLUNGE_LAGOON_POS));
    }

    #[test]
    fn voyager_all_five_weapons_and_plus_one_tactical_reload() {
        let mut arena = VoyagerLiveArena::new();

        // Verify all 5 archetypes have valid authentic specs and Shotgun fires 8 pellets.
        for kind in VoyagerWeaponKind::ALL {
            arena.select_weapon(kind);
            let spec = arena.active_weapon().spec();
            assert!(spec.mag_size >= 8);
            assert!(spec.fire_rate_rpm > 0.0);
            assert!(spec.muzzle_velocity_mps >= 380.0);
            assert_eq!(arena.active_weapon().total_loaded(), spec.mag_size + 1);
            let spawned = arena.fire(arena.origin, [0.0, 0.0, 1.0]);
            if kind == VoyagerWeaponKind::TacticalShotgun {
                assert_eq!(spawned, 8, "TacticalShotgun must fire 8 pellets");
            } else {
                assert_eq!(spawned, 1);
            }
            // After firing 1 round from full (mag+1), mag drops by 1 and chamber stays loaded.
            assert_eq!(arena.active_weapon().total_loaded(), spec.mag_size);
            assert!(arena.active_weapon().chambered);
        }

        // Tactical (+1) reload on Carbine: chambered round preserved => returns to 31 (30+1).
        arena.select_weapon(VoyagerWeaponKind::Carbine);
        assert!(arena.start_reload());
        assert!(arena.active_weapon().is_tactical_reload);
        let tac_time = VoyagerWeaponKind::Carbine.spec().tactical_reload_s;
        arena.tick(tac_time + 0.05);
        assert!(!arena.active_weapon().is_reloading());
        assert_eq!(arena.active_weapon().total_loaded(), 31);
        assert_eq!(arena.active_weapon().mag_ammo, 30);
        assert!(arena.active_weapon().chambered);

        // Dry reload on Sidearm: empty chamber => reload finishes at 15 (14 mag + 1 chambered).
        arena.select_weapon(VoyagerWeaponKind::Sidearm);
        {
            let w = arena.active_weapon_mut();
            w.mag_ammo = 0;
            w.chambered = false;
            w.fire_cooldown_s = 0.0;
        }
        assert!(arena.start_reload());
        assert!(!arena.active_weapon().is_tactical_reload);
        let dry_time = VoyagerWeaponKind::Sidearm.spec().dry_reload_s;
        arena.tick(dry_time + 0.05);
        assert_eq!(arena.active_weapon().total_loaded(), 15);
        assert!(arena.active_weapon().chambered);
        assert_eq!(arena.active_weapon().mag_ammo, 14);
    }

    #[test]
    fn voyager_all_five_optics_and_ads_zoom_transition() {
        let mut arena = VoyagerLiveArena::new();
        arena.select_weapon(VoyagerWeaponKind::MarksmanDmr);

        let mut prev_mag = 0.0_f32;
        let mut prev_fov = 180.0_f32;
        for kind in VoyagerOpticKind::ALL {
            arena.select_optic(kind);
            arena.optic.ads_blend = 0.0;
            arena.optic.ads_held = true;

            // Step through full ADS transition.
            for _ in 0..40 {
                arena.tick(0.02);
            }
            assert!((arena.optic.ads_blend - 1.0).abs() < 1e-4);

            let mag = arena.optic.effective_magnification();
            let fov = arena.effective_fov_deg();
            assert!(
                mag >= prev_mag,
                "magnification should increase across optics: {mag} vs {prev_mag}"
            );
            assert!(
                fov <= prev_fov,
                "ADS FOV should tighten with higher optics: {fov} vs {prev_fov}"
            );
            prev_mag = mag;
            prev_fov = fov;
        }
        assert!((prev_mag - 8.0).abs() < 1e-4, "Sniper8x must reach 8.0x");
        assert!(prev_fov <= 15.0, "Sniper8x FOV must tighten to ~14 deg");
    }

    #[test]
    fn voyager_ballistic_drop_headshot_knockdown_and_drone_destruction() {
        let mut arena = VoyagerLiveArena::new();
        arena.select_weapon(VoyagerWeaponKind::MarksmanDmr);
        arena.optic.ads_blend = 1.0;

        // 1. Verify gravity drop (-9.81 m/s²) on an open-sky shot.
        let launch_pos = v3_add(arena.origin, [0.0, 20.0, 0.0]);
        assert_eq!(arena.fire(launch_pos, [1.0, 0.0, 0.0]), 1);
        for _ in 0..20 {
            arena.tick(0.05);
        }
        assert_eq!(arena.projectiles.len(), 1);
        let expected_y = launch_pos[1] - 0.5 * BALLISTIC_GRAVITY_MPS2 * 1.0 * 1.0;
        let actual_y = arena.projectiles[0].pos[1];
        assert!(
            (actual_y - expected_y).abs() < 0.35,
            "ballistic drop mismatch: actual={actual_y}, expected={expected_y}"
        );
        arena.projectiles.clear();

        // 2. Precision headshot on Steel Alpha (18m): DMR headshot = 68 * 2.4 = 163.2 >= 100 HP.
        let target_head = arena.targets[0].head_world_pos();
        let shooter_pos = v3_sub(target_head, [0.0, 0.0, 4.0]);
        assert_eq!(arena.fire(shooter_pos, [0.0, 0.0, 1.0]), 1);
        let fb = arena.tick(0.01);
        assert!(
            fb.iter()
                .any(|e| matches!(e, VoyagerHitFeedback::Headshot { target_id: 1, .. })),
            "expected Headshot feedback on Steel Alpha, got {fb:?}"
        );
        assert!(
            fb.iter().any(|e| matches!(
                e,
                VoyagerHitFeedback::TargetDown {
                    target_id: 1,
                    was_headshot: true,
                    ..
                }
            )),
            "expected TargetDown feedback on Steel Alpha"
        );
        assert!(!arena.targets[0].alive);

        // Auto-reset after 4.0 seconds brings Steel Alpha back upright.
        for _ in 0..42 {
            arena.tick(0.1);
        }
        assert!(arena.targets[0].alive);
        assert_eq!(arena.targets[0].hp, arena.targets[0].max_hp);

        // 3. Destroy hovering Armored Drone-01 with a core crit (163.2 >= 140 HP) -> explosion VFX.
        let drone_core = arena.targets[3].head_world_pos();
        let drone_shooter = v3_sub(drone_core, [0.0, 0.0, 3.0]);
        arena.active_weapon_mut().fire_cooldown_s = 0.0;
        assert_eq!(arena.fire(drone_shooter, [0.0, 0.0, 1.0]), 1);
        let fb_drone = arena.tick(0.01);
        assert!(
            fb_drone.iter().any(|e| matches!(
                e,
                VoyagerHitFeedback::TargetDown {
                    target_id: 4,
                    kind: VoyagerTargetKind::ArmoredDrone,
                    ..
                }
            )),
            "expected ArmoredDrone TargetDown feedback, got {fb_drone:?}"
        );
        assert!(!arena.targets[3].alive);
        assert!(
            arena.impact_vfx.iter().any(|v| v.is_explosion),
            "destroying a drone must emit an explosion VFX burst"
        );
    }

    #[test]
    fn voyager_lean_interpolation_slide_and_vault_offsets() {
        let mut mv = VoyagerTacticalMove::default();
        assert_eq!(mv.lean_amount, 0.0);

        // Lean right (C held).
        mv.set_lean_input(false, true);
        for _ in 0..30 {
            mv.tick(0.02);
        }
        assert!(mv.lean_amount > 0.95);
        assert!(mv.lean_roll_rad() > 0.18);
        assert!(mv.lean_lateral_offset_m() > 0.38);

        // Lean left (Z held) smoothly reverses sign.
        mv.set_lean_input(true, false);
        for _ in 0..40 {
            mv.tick(0.02);
        }
        assert!(mv.lean_amount < -0.95);
        assert!(mv.lean_roll_rad() < -0.18);
        assert!(mv.lean_lateral_offset_m() < -0.38);

        // Tactical slide lowers camera and grants horizontal speed boost.
        assert!(mv.trigger_slide());
        assert!(mv.is_sliding());
        mv.tick(0.10);
        let slide_off = mv.camera_offset_world([1.0, 0.0, 0.0]);
        assert!(slide_off[1] < -0.2, "slide must lower camera height");
        assert!(mv.speed_boost_mps() > 2.0);

        // Vault boost overrides slide and lifts camera upward.
        assert!(mv.trigger_vault());
        assert!(mv.is_vaulting());
        assert!(!mv.is_sliding());
        mv.tick(0.15);
        let vault_off = mv.camera_offset_world([1.0, 0.0, 0.0]);
        assert!(vault_off[1] > 0.4, "vault must lift camera height");
    }

    #[test]
    fn voyager_arena_prop_boxes_valid_geometry_and_live_drone_motion() {
        let mut arena = VoyagerLiveArena::new();
        let initial_boxes = arena.arena_prop_boxes();
        assert!(
            initial_boxes.len() >= 20,
            "expected floor + 6 cover walls + 9 target parts + 6 drone parts, got {}",
            initial_boxes.len()
        );

        for b in &initial_boxes {
            for axis in 0..3 {
                assert!(b.center[axis].is_finite());
                assert!(b.half_extents[axis].is_finite() && b.half_extents[axis] > 0.0);
            }
            assert!(b.yaw_rad.is_finite() && b.pitch_rad.is_finite());
        }

        let drone_before = initial_boxes
            .iter()
            .find(|b| b.kind == ArenaPropKind::ArmoredDrone)
            .expect("missing ArmoredDrone prop box")
            .center;

        arena.tick(0.5);

        let drone_after = arena
            .arena_prop_boxes()
            .into_iter()
            .find(|b| b.kind == ArenaPropKind::ArmoredDrone)
            .expect("missing ArmoredDrone prop box after tick")
            .center;

        assert!(
            v3_dist(drone_before, drone_after) > 0.5,
            "hovering drones must patrol and update exported 3D box transforms"
        );
    }

    #[test]
    fn voyager_kill_streak_and_perspective_toggle() {
        let mut arena = VoyagerLiveArena::new();
        assert_eq!(arena.perspective, VoyagerPerspective::FirstPerson);
        assert_eq!(arena.toggle_perspective(), VoyagerPerspective::ThirdPerson);
        assert_eq!(arena.toggle_perspective(), VoyagerPerspective::FirstPerson);

        arena.select_weapon(VoyagerWeaponKind::MarksmanDmr);
        arena.optic.ads_blend = 1.0;

        // Down all 3 steel pop-up targets in sequence to trigger a 3x KillStreak event.
        let mut saw_kill_streak = false;
        for idx in 0..3 {
            let head = arena.targets[idx].head_world_pos();
            let shooter = v3_sub(head, [0.0, 0.0, 3.0]);
            arena.active_weapon_mut().fire_cooldown_s = 0.0;
            assert_eq!(arena.fire(shooter, [0.0, 0.0, 1.0]), 1);
            let fb = arena.tick(0.01);
            if fb
                .iter()
                .any(|e| matches!(e, VoyagerHitFeedback::KillStreak { streak: 3, .. }))
            {
                saw_kill_streak = true;
            }
        }
        assert!(
            saw_kill_streak,
            "expected KillStreak(3) after 3 rapid takedowns"
        );
        assert_eq!(arena.total_takedowns, 3);
        assert_eq!(arena.total_headshots, 3);
    }

    #[test]
    fn waterfall_cliff_waypoint_overlooks_cascade_and_plunge_lagoon() {
        let wp = FernbankZone::WaterfallCliff.waypoint();
        assert_eq!(wp.spawn_pos, [143.0, 36.0, -98.0]);
        assert!((wp.spawn_pitch_rad - (-0.22)).abs() < 1e-6);

        let (sp, cp) = wp.spawn_pitch_rad.sin_cos();
        let (sy, cy) = wp.spawn_yaw_rad.sin_cos();
        let view_dir = v3_normalize([sy * cp, sp, -cy * cp], [0.0, 0.0, 1.0]);
        let view_xz = v3_normalize([sy, 0.0, -cy], [0.0, 0.0, 1.0]);

        let to_lip = v3_normalize(
            v3_sub(WATERFALL_CLIFF_LIP_POS, wp.spawn_pos),
            [0.0, 0.0, 1.0],
        );
        let to_lip_xz = v3_normalize(
            [
                WATERFALL_CLIFF_LIP_POS[0] - wp.spawn_pos[0],
                0.0,
                WATERFALL_CLIFF_LIP_POS[2] - wp.spawn_pos[2],
            ],
            [0.0, 0.0, 1.0],
        );
        let to_plunge_xz = v3_normalize(
            [
                WATERFALL_PLUNGE_LAGOON_POS[0] - wp.spawn_pos[0],
                0.0,
                WATERFALL_PLUNGE_LAGOON_POS[2] - wp.spawn_pos[2],
            ],
            [0.0, 0.0, 1.0],
        );

        assert!(
            v3_dot(view_dir, to_lip) > 0.85,
            "WaterfallCliff view_dir must face cliff lip: dot={}",
            v3_dot(view_dir, to_lip)
        );
        assert!(
            v3_dot(view_xz, to_lip_xz) > 0.85 && v3_dot(view_xz, to_plunge_xz) > 0.85,
            "WaterfallCliff horizontal heading must point directly toward lip & plunge pool: lip_xz={}, plunge_xz={}",
            v3_dot(view_xz, to_lip_xz),
            v3_dot(view_xz, to_plunge_xz)
        );
    }

    #[test]
    fn zone_floor_height_supports_all_four_analytical_pads() {
        assert_eq!(
            zone_floor_height_at(FernbankZone::VoyagerArena.waypoint().spawn_pos),
            Some(12.0)
        );
        assert_eq!(
            zone_floor_height_at(FernbankZone::CitySampleHighway.waypoint().spawn_pos),
            Some(8.0)
        );
        assert_eq!(
            zone_floor_height_at(FernbankZone::XTrickyPeak.waypoint().spawn_pos),
            Some(95.0)
        );
        assert_eq!(
            zone_floor_height_at(FernbankZone::SkatePlaza.waypoint().spawn_pos),
            Some(6.0)
        );
        // CoastalBay and WaterfallCliff use terrain heightfield.
        assert_eq!(
            zone_floor_height_at(FernbankZone::CoastalBay.waypoint().spawn_pos),
            None
        );
        assert_eq!(
            zone_floor_height_at(FernbankZone::WaterfallCliff.waypoint().spawn_pos),
            None
        );
        assert_eq!(zone_floor_height_at([f32::NAN, 0.0, 0.0]), None);
    }
}
