// SPDX-License-Identifier: MPL-2.0
//! Fernbank RAGE (GTA VI / RDR2) & FluidFlux Micro-Realism and Physical
//! Surface-Reaction Engine (`MPL-2.0`).
//!
//! Strictly gated to `--fernbank` (`AssetProfile::Fernbank`) when wired into
//! `foreplay-player`, leaving Track H (`--hyper`) untouched.
//!
//! Zero heap allocations per tick and zero external crate dependencies (pure
//! `std` + `[f32; 3]` math, Y-up, `-Z` forward at `yaw = 0`) so it can be
//! verified standalone and plugged directly into the player tick loop,
//! `FluidFluxGpu` wake emitters, particle bursts, audio cues, and
//! `fernbank_grade.rs` lens wetness sheen.

use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Fixed-capacity ring buffer size for persistent footprints and slide-skids.
pub const MAX_TRACKS: usize = 64;
/// Maximum splash events emitted in a single simulation tick (zero-alloc).
pub const MAX_SPLASH_EVENTS_PER_TICK: usize = 8;
/// Maximum water drip events emitted in a single simulation tick (zero-alloc).
pub const MAX_DRIP_EVENTS_PER_TICK: usize = 8;
/// Maximum surface kick-up bursts emitted in a single tick (zero-alloc).
pub const MAX_SURFACE_BURSTS_PER_TICK: usize = 8;

/// Nominal standing character height used for wetness saturation (meters).
pub const CHARACTER_HEIGHT_M: f32 = 1.80;

/// Water depth anchors for wading drag and splash classification (meters).
pub const ANKLE_DEPTH_M: f32 = 0.15;
pub const KNEE_DEPTH_M: f32 = 0.45;
pub const WAIST_DEPTH_M: f32 = 0.95;
pub const SWIM_DEPTH_M: f32 = 1.35;

/// Wading horizontal movement speed multipliers at depth anchors.
pub const DRAG_DRY: f32 = 1.00;
pub const DRAG_ANKLE: f32 = 0.95;
pub const DRAG_KNEE: f32 = 0.78;
pub const DRAG_WAIST: f32 = 0.58;
pub const DRAG_DEEP: f32 = 0.48;

/// Full-height wetness evaporation duration in direct sun while standing (s).
pub const WETNESS_EVAP_DURATION_SUN_S: f32 = 25.0;
/// Default lifetime of a footprint or slide-skid track before full fade (s).
pub const TRACK_MAX_AGE_S: f32 = 18.0;

/// Critically damped spring natural frequency for RAGE landing settle (rad/s).
const LANDING_SPRING_OMEGA: f32 = 16.0;
/// Maximum step `dt` clamped for numerical stability on frame hitches (s).
const MAX_STEP_DT: f32 = 0.1;

// ---------------------------------------------------------------------------
// Fixed-Capacity Zero-Alloc Event Queue
// ---------------------------------------------------------------------------

/// Fixed-capacity, stack-allocated event queue with zero heap allocations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedQueue<T: Copy, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> Default for FixedQueue<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> FixedQueue<T, N> {
    /// Creates an empty fixed-capacity queue.
    pub fn new() -> Self {
        Self {
            items: [T::default(); N],
            len: 0,
        }
    }

    /// Pushes an item if capacity remains; returns `false` if full.
    pub fn push(&mut self, item: T) -> bool {
        if self.len < N {
            self.items[self.len] = item;
            self.len += 1;
            true
        } else {
            false
        }
    }

    /// Clears all queued items in O(1).
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns a slice of all currently queued items.
    pub fn as_slice(&self) -> &[T] {
        &self.items[..self.len]
    }

    /// Returns the number of queued items.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no items are queued.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

// ---------------------------------------------------------------------------
// Shared Enums & Frame Input
// ---------------------------------------------------------------------------

/// Underfoot physical surface classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceMaterial {
    #[default]
    DrySand,
    WetSand,
    ShallowWater,
    DeepWater,
    Grass,
    Rock,
    WoodDock,
    Puddle,
}

impl SurfaceMaterial {
    /// Classifies an effective surface given the base terrain material,
    /// water depth at the character's feet, and whether a shallow rain puddle
    /// is present.
    pub fn classify(base: Self, water_depth_m: f32, in_puddle: bool) -> Self {
        if water_depth_m >= WAIST_DEPTH_M {
            Self::DeepWater
        } else if water_depth_m > 0.03 {
            Self::ShallowWater
        } else if in_puddle {
            Self::Puddle
        } else {
            base
        }
    }

    /// Inherent surface moisture (`0.0..=1.0`) transferred to footprints.
    pub fn inherent_wetness(self) -> f32 {
        match self {
            Self::DeepWater | Self::ShallowWater | Self::Puddle => 1.0,
            Self::WetSand => 0.82,
            Self::Grass => 0.12,
            Self::DrySand | Self::Rock | Self::WoodDock => 0.0,
        }
    }

    /// Nominal footprint indentation depth in meters.
    pub fn imprint_depth_m(self) -> f32 {
        match self {
            Self::DrySand => 0.028,
            Self::WetSand => 0.022,
            Self::Grass => 0.012,
            Self::Puddle | Self::ShallowWater => 0.010,
            Self::Rock | Self::WoodDock => 0.001,
            Self::DeepWater => 0.0,
        }
    }

    /// Whether a dry boot still leaves a visible physical imprint on this surface.
    pub fn is_soft_imprintable(self) -> bool {
        matches!(
            self,
            Self::DrySand | Self::WetSand | Self::Grass | Self::Puddle | Self::ShallowWater
        )
    }
}

#[path = "fernbank_footsteps.rs"]
pub(crate) mod footsteps;

/// Contact sampled independently of the capsule, including water at the shoe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SoleSite {
    pub position: [f32; 3],
    pub surface: SurfaceMaterial,
    pub depth: f32,
}

impl SoleSite {
    pub fn wet_sound(self, rain: f32) -> bool {
        self.depth > 0.01 || self.surface.inherent_wetness() > 0.25 || rain > 0.25
    }
}

/// Which foot produced a footstep or footprint track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FootSide {
    #[default]
    Left,
    Right,
}

/// External or internal physical shock triggers for RAGE camera & body settle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpactImpulseKind {
    Landing,
    Gunshot,
    MeleeImpact,
    WaterfallPlunge,
}

/// Per-tick world & character telemetry fed into [`FernbankMicroRealism::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroRealismInput {
    /// Fixed or variable tick delta in seconds.
    pub dt: f32,
    /// Character feet position in world space (Y-up, meters).
    pub position: [f32; 3],
    /// Character linear velocity in world space (m/s).
    pub velocity: [f32; 3],
    /// Character facing yaw in radians (`0` = `-Z`, `+PI/2` = `+X`).
    pub yaw_rad: f32,
    /// Unit surface normal beneath the character's feet.
    pub ground_normal: [f32; 3],
    /// Water depth measured from feet up to the water surface (meters, `>= 0`).
    pub water_depth_m: f32,
    /// Classified underfoot material.
    pub surface: SurfaceMaterial,
    /// Whether the character is currently grounded.
    pub grounded: bool,
    /// Whether the character is sprinting.
    pub sprinting: bool,
    /// Whether the character is performing a sprint-slide.
    pub sliding: bool,
    /// Whether the character is gliding in wingsuit flight.
    pub wingsuiting: bool,
    /// Ambient rain intensity (`0.0..=1.0`).
    pub rain_intensity: f32,
    /// Direct sunlight exposure (`0.0` = deep shade, `1.0` = full sun).
    pub sun_exposure: f32,
    /// Proximity to waterfall plunge mist (`0.0..=1.0`).
    pub waterfall_proximity: f32,
    /// Foot-plant event emitted on this tick, if any.
    pub foot_plant: Option<FootSide>,
    /// Resolved ground under this foot, when available.
    pub(crate) sole: Option<SoleSite>,
    /// Sharp directional cut while sprinting on this tick.
    pub sprint_cut: bool,
    /// Whether the camera/head is currently submerged underwater.
    pub camera_submerged: bool,
}

impl MicroRealismInput {
    fn site(&self) -> SoleSite {
        if let Some(foot) = self.foot_plant {
            if let Some(site) = self.sole {
                return site;
            }
            let [x, y, z] = self.position;
            let right = right_from_yaw(self.yaw_rad);
            let d = footsteps::lateral(foot);
            return SoleSite {
                position: [x + d * right[0], y, z + d * right[2]],
                surface: self.surface,
                depth: self.water_depth_m,
            };
        }
        SoleSite {
            position: self.position,
            surface: self.surface,
            depth: self.water_depth_m,
        }
    }
}

impl Default for MicroRealismInput {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            yaw_rad: 0.0,
            ground_normal: [0.0, 1.0, 0.0],
            water_depth_m: 0.0,
            surface: SurfaceMaterial::DrySand,
            grounded: true,
            sprinting: false,
            sliding: false,
            wingsuiting: false,
            rain_intensity: 0.0,
            sun_exposure: 1.0,
            waterfall_proximity: 0.0,
            foot_plant: None,
            sole: None,
            sprint_cut: false,
            camera_submerged: false,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Water & Puddle Interaction Physics
// ---------------------------------------------------------------------------

/// Typed splash burst category for particles and spatial audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplashKind {
    #[default]
    AnkleRipple,
    ShinSplash,
    WadeWake,
    DivePlunge,
    PuddleStep,
}

/// Physically sized splash event emitted on water/puddle contact.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SplashEvent {
    /// Footstep source. Water entry and continuous wake have no foot.
    pub foot: Option<FootSide>,
    pub kind: SplashKind,
    pub position: [f32; 3],
    pub particle_count: u16,
    pub upward_speed_mps: f32,
    pub radial_speed_mps: f32,
    pub droplet_size_m: f32,
    pub audio_intensity: f32,
}

/// Continuous wake impulse fed back into `FluidFluxGpu` shallow-water ripples.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WakeImpulse {
    pub position: [f32; 3],
    pub velocity_xz: [f32; 2],
    pub radius_m: f32,
    pub strength: f32,
}

/// Tracks wading drag, buoyancy, FluidFlux wake impulses, and splash bursts.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WaterBodyInteraction {
    pub depth_m: f32,
    pub prev_depth_m: f32,
    pub entry_vertical_speed_mps: f32,
    pub horizontal_speed_mps: f32,
    pub wading_drag_multiplier: f32,
    pub buoyancy_lift_mps2: f32,
    pub wake_impulse: WakeImpulse,
    pub was_in_water: bool,
    wake_distance_accum_m: f32,
}

impl WaterBodyInteraction {
    /// Creates a dry initial water interaction state.
    pub fn new() -> Self {
        Self {
            wading_drag_multiplier: DRAG_DRY,
            ..Self::default()
        }
    }

    /// Computes realistic horizontal wading drag multiplier from water depth:
    /// - dry (`<= 0.0 m`): `1.00×`
    /// - ankle-deep (`0.15 m`): `0.95×`
    /// - knee-deep (`0.45 m`): `0.78×`
    /// - waist-deep (`0.95 m`): `0.58×`
    /// - deep/swim (`>= 1.35 m`): `0.48×`
    pub fn compute_wading_drag(depth_m: f32) -> f32 {
        let d = depth_m.max(0.0);
        if d <= 0.0 {
            DRAG_DRY
        } else if d <= ANKLE_DEPTH_M {
            lerp(DRAG_DRY, DRAG_ANKLE, d / ANKLE_DEPTH_M)
        } else if d <= KNEE_DEPTH_M {
            lerp(
                DRAG_ANKLE,
                DRAG_KNEE,
                (d - ANKLE_DEPTH_M) / (KNEE_DEPTH_M - ANKLE_DEPTH_M),
            )
        } else if d <= WAIST_DEPTH_M {
            lerp(
                DRAG_KNEE,
                DRAG_WAIST,
                (d - KNEE_DEPTH_M) / (WAIST_DEPTH_M - KNEE_DEPTH_M),
            )
        } else if d <= SWIM_DEPTH_M {
            lerp(
                DRAG_WAIST,
                DRAG_DEEP,
                (d - WAIST_DEPTH_M) / (SWIM_DEPTH_M - WAIST_DEPTH_M),
            )
        } else {
            DRAG_DEEP
        }
    }

    /// Computes upward buoyancy acceleration (m/s²) proportional to submerged
    /// body fraction, approaching neutral/slight positive float near swim depth.
    pub fn compute_buoyancy_lift(depth_m: f32) -> f32 {
        let submerged_frac = (depth_m.max(0.0) / SWIM_DEPTH_M).clamp(0.0, 1.0);
        // Smooth cubic ramp so ankle water feels grounded while chest-deep
        // water noticeably lightens footsteps and jumps (~10.4 m/s² at full depth).
        let smooth = submerged_frac * submerged_frac * (3.0 - 2.0 * submerged_frac);
        smooth * 10.4
    }

    /// Advances water interaction state and appends any splash bursts.
    pub fn update(
        &mut self,
        input: &MicroRealismInput,
        splashes: &mut FixedQueue<SplashEvent, MAX_SPLASH_EVENTS_PER_TICK>,
    ) {
        let depth = input.water_depth_m.max(0.0);
        let horiz_speed =
            (input.velocity[0] * input.velocity[0] + input.velocity[2] * input.velocity[2]).sqrt();
        let down_speed = (-input.velocity[1]).max(0.0);

        self.prev_depth_m = self.depth_m;
        self.depth_m = depth;
        self.horizontal_speed_mps = horiz_speed;
        self.wading_drag_multiplier = Self::compute_wading_drag(depth);
        self.buoyancy_lift_mps2 = Self::compute_buoyancy_lift(depth);

        let in_water = depth > 0.02;
        let surface_pos = [
            input.position[0],
            input.position[1] + depth,
            input.position[2],
        ];

        // 1) Water-entry impact splash (dry -> submerged).
        if in_water && !self.was_in_water {
            self.entry_vertical_speed_mps = down_speed;
            let splash = if down_speed >= 4.0 || depth >= 0.85 {
                let scale = ((down_speed / 8.0) + (depth / 1.2)).clamp(0.6, 2.0);
                SplashEvent {
                    foot: None,
                    kind: SplashKind::DivePlunge,
                    position: surface_pos,
                    particle_count: (48.0 * scale).round().clamp(32.0, 110.0) as u16,
                    upward_speed_mps: 3.4 + down_speed * 0.48,
                    radial_speed_mps: 2.6 + down_speed * 0.35,
                    droplet_size_m: 0.045,
                    audio_intensity: (0.55 + down_speed * 0.08).clamp(0.55, 1.0),
                }
            } else if depth >= 0.25 || down_speed >= 1.8 {
                SplashEvent {
                    foot: None,
                    kind: SplashKind::ShinSplash,
                    position: surface_pos,
                    particle_count: (20.0 + horiz_speed * 2.5 + down_speed * 4.0)
                        .round()
                        .clamp(16.0, 48.0) as u16,
                    upward_speed_mps: 1.8 + down_speed * 0.35 + horiz_speed * 0.15,
                    radial_speed_mps: 1.5 + horiz_speed * 0.25,
                    droplet_size_m: 0.028,
                    audio_intensity: (0.30 + down_speed * 0.12 + horiz_speed * 0.05)
                        .clamp(0.25, 0.9),
                }
            } else {
                SplashEvent {
                    foot: None,
                    kind: SplashKind::AnkleRipple,
                    position: surface_pos,
                    particle_count: (10.0 + horiz_speed * 2.0).round().clamp(8.0, 24.0) as u16,
                    upward_speed_mps: 0.75 + horiz_speed * 0.12,
                    radial_speed_mps: 0.9 + horiz_speed * 0.2,
                    droplet_size_m: 0.018,
                    audio_intensity: (0.16 + horiz_speed * 0.05).clamp(0.15, 0.55),
                }
            };
            splashes.push(splash);
        } else if !in_water {
            self.entry_vertical_speed_mps = 0.0;
        }

        // 2) Footstep splashes in puddles or shallow/knee water.
        if input.foot_plant.is_some() {
            let SoleSite {
                position,
                depth,
                surface,
            } = input.site();
            if surface == SurfaceMaterial::Puddle && depth <= 0.06 {
                let speed_f = (horiz_speed / 6.0).clamp(0.2, 1.5);
                splashes.push(SplashEvent {
                    foot: input.foot_plant,
                    kind: SplashKind::PuddleStep,
                    position,
                    particle_count: (12.0 + 14.0 * speed_f).round() as u16,
                    upward_speed_mps: 0.9 + 1.1 * speed_f,
                    radial_speed_mps: 1.1 + 1.2 * speed_f,
                    droplet_size_m: 0.016,
                    audio_intensity: (0.22 + 0.38 * speed_f).clamp(0.2, 0.75),
                });
            } else if depth > 0.02 {
                let kind = if depth >= 0.25 {
                    SplashKind::ShinSplash
                } else {
                    SplashKind::AnkleRipple
                };
                let speed_f = (horiz_speed / 5.5).clamp(0.25, 1.6);
                let (count, up, rad, size, audio) = match kind {
                    SplashKind::ShinSplash => (
                        (18.0 + 16.0 * speed_f).round() as u16,
                        1.4 + 1.1 * speed_f,
                        1.3 + 1.0 * speed_f,
                        0.026,
                        (0.32 + 0.35 * speed_f).clamp(0.28, 0.85),
                    ),
                    _ => (
                        (9.0 + 10.0 * speed_f).round() as u16,
                        0.65 + 0.75 * speed_f,
                        0.85 + 0.9 * speed_f,
                        0.017,
                        (0.16 + 0.25 * speed_f).clamp(0.15, 0.55),
                    ),
                };
                splashes.push(SplashEvent {
                    foot: input.foot_plant,
                    kind,
                    position: [position[0], position[1] + depth, position[2]],
                    particle_count: count,
                    upward_speed_mps: up,
                    radial_speed_mps: rad,
                    droplet_size_m: size,
                    audio_intensity: audio,
                });
            }
        }

        // 3) Continuous wading wake burst every ~0.9 m traveled through water.
        if depth >= 0.10 && horiz_speed > 0.6 {
            self.wake_distance_accum_m += horiz_speed * input.dt;
            if self.wake_distance_accum_m >= 0.9 {
                self.wake_distance_accum_m -= 0.9;
                let depth_f = (depth / WAIST_DEPTH_M).clamp(0.2, 1.2);
                let speed_f = (horiz_speed / 4.5).clamp(0.25, 1.5);
                splashes.push(SplashEvent {
                    foot: None,
                    kind: SplashKind::WadeWake,
                    position: surface_pos,
                    particle_count: (14.0 + 18.0 * depth_f * speed_f).round().clamp(12.0, 52.0)
                        as u16,
                    upward_speed_mps: 0.7 + 0.9 * speed_f,
                    radial_speed_mps: 1.2 + 1.3 * speed_f,
                    droplet_size_m: 0.022,
                    audio_intensity: (0.2 + 0.35 * depth_f * speed_f).clamp(0.18, 0.8),
                });
            }
        } else if !in_water {
            self.wake_distance_accum_m = 0.0;
        }

        // 4) FluidFluxGpu wake impulse (continuous ripple feedback).
        if in_water || input.surface == SurfaceMaterial::Puddle {
            let eff_depth = depth.max(0.03);
            let motion_energy = horiz_speed + down_speed * 1.6;
            let strength = (motion_energy * (0.28 + eff_depth * 0.75) * 0.18).clamp(0.0, 1.0);
            self.wake_impulse = WakeImpulse {
                position: surface_pos,
                velocity_xz: [input.velocity[0], input.velocity[2]],
                radius_m: (0.32 + eff_depth * 0.45 + horiz_speed * 0.04).clamp(0.32, 1.35),
                strength,
            };
        } else {
            self.wake_impulse = WakeImpulse::default();
        }

        self.was_in_water = in_water;
    }
}

// ---------------------------------------------------------------------------
// 2. Dynamic Wetness, Drips & Wet Footprints
// ---------------------------------------------------------------------------

/// Periodic water droplet falling off soaked boots or clothing on dry land.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WaterDripEvent {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub droplet_radius_m: f32,
    pub wetness_source: f32,
}

/// Persistent footprint or slide-skid decal entry stored in the ring buffer.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SurfaceTrack {
    pub position: [f32; 3],
    pub yaw_rad: f32,
    pub foot: FootSide,
    pub is_slide_skid: bool,
    pub surface: SurfaceMaterial,
    /// Current moisture darkness (`0.0..=1.0`); dries smoothly over time.
    pub wetness: f32,
    /// Sand/mud/wet-sand physical depression depth in meters.
    pub imprint_depth_m: f32,
    pub age_s: f32,
    pub max_age_s: f32,
    /// Combined visual opacity (`1.0` fresh -> `0.0` fully faded).
    pub fade_alpha: f32,
}

/// Tracks character wetness height, evaporation, drips, and the 64-slot
/// footprint / slide-skid ring buffer.
#[derive(Debug, Clone)]
pub struct WetnessAndTracks {
    /// Highest wet point on the character body (`0.0..=CHARACTER_HEIGHT_M`).
    pub character_wetness_height_m: f32,
    /// Normalized saturation (`0.0..=1.0`) combining submersion & rain.
    pub wetness_saturation: f32,
    drip_timer_s: f32,
    slide_track_timer_s: f32,
    tracks: [SurfaceTrack; MAX_TRACKS],
    track_head: usize,
    track_count: usize,
    total_tracks_emitted: u64,
}

impl Default for WetnessAndTracks {
    fn default() -> Self {
        Self::new()
    }
}

impl WetnessAndTracks {
    /// Creates a dry wetness tracker with an empty 64-slot track ring buffer.
    pub fn new() -> Self {
        Self {
            character_wetness_height_m: 0.0,
            wetness_saturation: 0.0,
            drip_timer_s: 0.0,
            slide_track_timer_s: 0.0,
            tracks: [SurfaceTrack::default(); MAX_TRACKS],
            track_head: 0,
            track_count: 0,
            total_tracks_emitted: 0,
        }
    }

    /// Number of currently stored tracks (`<= MAX_TRACKS`).
    pub fn track_count(&self) -> usize {
        self.track_count
    }

    /// Total tracks emitted over the lifetime of this state (monotonic).
    pub fn total_tracks_emitted(&self) -> u64 {
        self.total_tracks_emitted
    }

    /// Returns the track at logical age order `index` (`0` = oldest active,
    /// `track_count() - 1` = newest).
    pub fn get_track(&self, index: usize) -> Option<&SurfaceTrack> {
        if index >= self.track_count {
            return None;
        }
        let oldest = (self.track_head + MAX_TRACKS - self.track_count) % MAX_TRACKS;
        let slot = (oldest + index) % MAX_TRACKS;
        Some(&self.tracks[slot])
    }

    /// Returns the most recently emitted track, if any.
    pub fn newest_track(&self) -> Option<&SurfaceTrack> {
        if self.track_count == 0 {
            return None;
        }
        let slot = (self.track_head + MAX_TRACKS - 1) % MAX_TRACKS;
        Some(&self.tracks[slot])
    }

    /// Iterates over all active tracks from oldest to newest without allocating.
    pub fn iter_tracks(&self) -> impl Iterator<Item = &SurfaceTrack> {
        let oldest = (self.track_head + MAX_TRACKS - self.track_count) % MAX_TRACKS;
        (0..self.track_count).map(move |i| &self.tracks[(oldest + i) % MAX_TRACKS])
    }

    fn push_track(&mut self, track: SurfaceTrack) {
        self.tracks[self.track_head] = track;
        self.track_head = (self.track_head + 1) % MAX_TRACKS;
        if self.track_count < MAX_TRACKS {
            self.track_count += 1;
        }
        self.total_tracks_emitted += 1;
    }

    /// Advances wetness height, evaporation, drip emission, and footprint ring buffer.
    pub fn update(
        &mut self,
        input: &MicroRealismInput,
        drips: &mut FixedQueue<WaterDripEvent, MAX_DRIP_EVENTS_PER_TICK>,
        prng_state: &mut u32,
    ) {
        let dt = input.dt;
        let depth = input.water_depth_m.max(0.0);
        let rain = input.rain_intensity.clamp(0.0, 1.0);
        let sun = input.sun_exposure.clamp(0.0, 1.0);
        let waterfall = input.waterfall_proximity.clamp(0.0, 1.0);
        let horiz_speed =
            (input.velocity[0] * input.velocity[0] + input.velocity[2] * input.velocity[2]).sqrt();

        // 1) Wetness rise: instant to submerged height, gradual from rain/waterfall/puddle.
        let submerge_target = depth.min(CHARACTER_HEIGHT_M);
        if submerge_target > self.character_wetness_height_m {
            self.character_wetness_height_m = submerge_target;
        }
        if input.foot_plant.is_some() && input.site().surface == SurfaceMaterial::Puddle {
            self.character_wetness_height_m = self.character_wetness_height_m.max(0.18);
        }

        let ambient_moisture = rain.max(waterfall * 0.9);
        if ambient_moisture > 0.02 {
            let rain_target = ambient_moisture * CHARACTER_HEIGHT_M;
            if self.character_wetness_height_m < rain_target {
                let soak_rate = 0.28 * ambient_moisture;
                self.character_wetness_height_m =
                    (self.character_wetness_height_m + soak_rate * dt).min(rain_target);
            }
        } else if self.character_wetness_height_m > submerge_target {
            // Smooth evaporation over ~25 s in direct sun, faster while sprinting or wingsuiting.
            let base_evap_mps = CHARACTER_HEIGHT_M / WETNESS_EVAP_DURATION_SUN_S;
            let sun_factor = 0.55 + 0.45 * sun;
            let airflow_factor = if input.wingsuiting {
                2.40
            } else if input.sprinting {
                1.45
            } else {
                1.0 + (horiz_speed * 0.04).min(0.35)
            };
            let evap_rate = base_evap_mps * sun_factor * airflow_factor;
            self.character_wetness_height_m =
                (self.character_wetness_height_m - evap_rate * dt).max(submerge_target);
        }

        self.wetness_saturation = (self.character_wetness_height_m / CHARACTER_HEIGHT_M)
            .max(rain * 0.65)
            .clamp(0.0, 1.0);

        // 2) Periodic water drips off soaked boots/clothing while on dry land.
        if depth <= 0.02 && self.character_wetness_height_m > 0.08 {
            let sat = self.wetness_saturation;
            let drip_interval = lerp(0.55, 0.14, sat);
            self.drip_timer_s += dt * (1.0 + horiz_speed * 0.28);
            while self.drip_timer_s >= drip_interval {
                self.drip_timer_s -= drip_interval;
                let rx = (next_rand_f32(prng_state) - 0.5) * 0.36;
                let rz = (next_rand_f32(prng_state) - 0.5) * 0.36;
                let ry = (next_rand_f32(prng_state) * self.character_wetness_height_m)
                    .clamp(0.05, CHARACTER_HEIGHT_M * 0.85);
                if !drips.push(WaterDripEvent {
                    position: [
                        input.position[0] + rx,
                        input.position[1] + ry,
                        input.position[2] + rz,
                    ],
                    velocity: [
                        input.velocity[0] * 0.25,
                        -0.45 - 0.35 * next_rand_f32(prng_state),
                        input.velocity[2] * 0.25,
                    ],
                    droplet_radius_m: 0.004 + 0.005 * sat,
                    wetness_source: sat,
                }) {
                    break;
                }
            }
        } else {
            self.drip_timer_s = 0.0;
        }

        // 3) Age and dry existing footprints / slide-skids in the ring buffer.
        let dry_rate = (0.065 + 0.045 * sun) * (1.0 - rain * 0.85);
        for i in 0..self.track_count {
            let oldest = (self.track_head + MAX_TRACKS - self.track_count) % MAX_TRACKS;
            let slot = (oldest + i) % MAX_TRACKS;
            let track = &mut self.tracks[slot];
            track.age_s += dt;
            track.wetness = (track.wetness - dry_rate * dt).max(0.0);
            let life_frac = if track.max_age_s > 0.0 {
                (track.age_s / track.max_age_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            // Smooth quadratic fade-out near end of track life.
            track.fade_alpha = (1.0 - life_frac * life_frac).clamp(0.0, 1.0);
        }

        // 4) Emit wet/dry footprints on foot-plant (grounded, shallow or dry).
        let site = input.site();
        if input.grounded && site.depth < 0.25 {
            if let Some(foot) = input.foot_plant {
                let boot_wetness = (self.character_wetness_height_m / 0.35).clamp(0.0, 1.0);
                let surface_wetness = site.surface.inherent_wetness();
                let combined_wetness = boot_wetness.max(surface_wetness);

                if site.surface.is_soft_imprintable() || boot_wetness > 0.05 {
                    let track_pos = site.position;
                    let depth_scale = if input.sprinting { 1.25 } else { 1.0 };
                    self.push_track(SurfaceTrack {
                        position: track_pos,
                        yaw_rad: input.yaw_rad,
                        foot,
                        is_slide_skid: false,
                        surface: site.surface,
                        wetness: combined_wetness,
                        imprint_depth_m: site.surface.imprint_depth_m() * depth_scale,
                        age_s: 0.0,
                        max_age_s: TRACK_MAX_AGE_S,
                        fade_alpha: 1.0,
                    });
                }
            }
        }
        if input.grounded && depth < 0.25 {
            // Continuous slide-skid tracks while sprint-sliding.
            if input.sliding && horiz_speed > 1.5 {
                self.slide_track_timer_s += dt;
                if self.slide_track_timer_s >= 0.08 {
                    self.slide_track_timer_s -= 0.08;
                    let boot_wetness = (self.character_wetness_height_m / 0.35).clamp(0.0, 1.0);
                    self.push_track(SurfaceTrack {
                        position: input.position,
                        yaw_rad: input.yaw_rad,
                        foot: FootSide::Right,
                        is_slide_skid: true,
                        surface: input.surface,
                        wetness: boot_wetness.max(input.surface.inherent_wetness()),
                        imprint_depth_m: (input.surface.imprint_depth_m() * 1.45).max(0.004),
                        age_s: 0.0,
                        max_age_s: TRACK_MAX_AGE_S * 1.15,
                        fade_alpha: 1.0,
                    });
                }
            } else {
                self.slide_track_timer_s = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Surface Kick-Up & Foliage Parting
// ---------------------------------------------------------------------------

/// Micro-particle burst archetype emitted by physical surface reactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceBurstKind {
    #[default]
    SandSprayPuff,
    DustMoteCloud,
    GravelPebbleScatter,
    WetSandClump,
    WoodDustThud,
    GrassBladeFlick,
}

/// Micro-burst emitted on foot-plant, sprint-cut, slide, or landing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SurfaceReactionBurst {
    pub kind: SurfaceBurstKind,
    pub surface: SurfaceMaterial,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub particle_count: u16,
    pub speed_mps: f32,
    pub spread_rad: f32,
    pub scale_m: f32,
    pub audio_intensity: f32,
}

/// Radial grass-parting displacement vector around the player's feet.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GrassPartingState {
    pub grass_bend_origin: [f32; 3],
    pub grass_bend_radius: f32,
    pub grass_bend_dir: [f32; 3],
    pub bend_strength: f32,
}

impl GrassPartingState {
    /// Updates radial grass parting around the character's feet.
    pub fn update(&mut self, input: &MicroRealismInput) {
        let dt = input.dt;
        let horiz_speed =
            (input.velocity[0] * input.velocity[0] + input.velocity[2] * input.velocity[2]).sqrt();

        if input.grounded && input.surface == SurfaceMaterial::Grass {
            self.grass_bend_origin = input.position;
            let target_radius = if input.sliding {
                1.15
            } else if input.sprinting {
                0.95
            } else {
                0.58 + (horiz_speed * 0.05).min(0.28)
            };
            let blend = 1.0 - (-12.0 * dt).exp();
            self.grass_bend_radius = lerp(self.grass_bend_radius.max(0.5), target_radius, blend);

            let desired_dir = if horiz_speed > 0.25 {
                [
                    input.velocity[0] / horiz_speed,
                    0.0,
                    input.velocity[2] / horiz_speed,
                ]
            } else {
                forward_from_yaw(input.yaw_rad)
            };
            self.grass_bend_dir = normalize3([
                lerp(self.grass_bend_dir[0], desired_dir[0], blend),
                0.0,
                lerp(self.grass_bend_dir[2], desired_dir[2], blend),
            ]);
            self.bend_strength = (self.bend_strength + dt * 5.0).clamp(0.0, 1.0);
        } else {
            self.bend_strength = (self.bend_strength - dt * 3.5).clamp(0.0, 1.0);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. RAGE / GTA VI Micro-Locomotion & Camera Feel
// ---------------------------------------------------------------------------

/// RAGE-inspired momentum banking, slope posture, critically damped landing
/// camera compression, trauma micro-shake, and lens water droplets.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RageBodyAndCameraPolish {
    /// Lateral body/camera lean into turns (radians, clamped `±0.28`).
    pub turn_bank_rad: f32,
    /// Forward/backward pitch from acceleration & hard braking (radians, `±0.22`).
    pub accel_pitch_rad: f32,
    /// Uphill forward lean / downhill heel-brace from terrain slope (radians, `±0.26`).
    pub slope_lean_rad: f32,
    /// Critically damped vertical camera/body compression offset (meters, `<= 0` on dip).
    pub landing_dip_m: f32,
    /// Normalized camera trauma (`0.0..=1.0`); shake scales with `trauma^2`.
    pub camera_trauma: f32,
    /// Deterministic translational micro-shake offset (meters).
    pub camera_shake_offset: [f32; 3],
    /// Deterministic rotational micro-shake roll (radians).
    pub camera_shake_roll_rad: f32,
    /// Active water droplet intensity on the camera lens (`0.0..=1.0`) ready for `fernbank_grade.rs`.
    pub lens_droplet_intensity: f32,
    /// Softer mist/condensation film on the lens (`0.0..=1.0`).
    pub lens_mist_film: f32,

    landing_dip_vel_mps: f32,
    prev_yaw_rad: f32,
    prev_horiz_speed_mps: f32,
    prev_grounded: bool,
    prev_vel_y_mps: f32,
    prev_camera_submerged: bool,
    initialized: bool,
    time_s: f32,
}

impl RageBodyAndCameraPolish {
    /// Creates a neutral initial RAGE body/camera polish state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Injects a physical impact impulse into the critically damped landing
    /// spring and camera trauma accumulator.
    pub fn trigger_impact(&mut self, kind: ImpactImpulseKind, intensity: f32) {
        let strength = intensity.clamp(0.0, 1.5);
        if strength <= 0.0 {
            return;
        }
        match kind {
            ImpactImpulseKind::Landing => {
                // Downward spring impulse: critically damped oscillator dips smoothly
                // to ~-0.06..-0.24 m and settles back to 0.0 without overshoot.
                self.landing_dip_vel_mps -= (3.8 * strength).min(7.5);
                self.camera_trauma = (self.camera_trauma + 0.28 * strength).clamp(0.0, 1.0);
            }
            ImpactImpulseKind::Gunshot => {
                self.landing_dip_vel_mps -= 0.45 * strength;
                self.camera_trauma = (self.camera_trauma + 0.24 * strength).clamp(0.0, 1.0);
            }
            ImpactImpulseKind::MeleeImpact => {
                self.landing_dip_vel_mps -= 1.2 * strength;
                self.camera_trauma = (self.camera_trauma + 0.42 * strength).clamp(0.0, 1.0);
            }
            ImpactImpulseKind::WaterfallPlunge => {
                self.camera_trauma = (self.camera_trauma + 0.14 * strength).clamp(0.0, 1.0);
                self.lens_droplet_intensity =
                    (self.lens_droplet_intensity + 0.35 * strength).clamp(0.0, 1.0);
                self.lens_mist_film = (self.lens_mist_film + 0.25 * strength).clamp(0.0, 1.0);
            }
        }
    }

    /// Advances banking, acceleration pitch, slope lean, landing spring-damper,
    /// camera trauma settle, and lens water droplets.
    pub fn update(&mut self, input: &MicroRealismInput) {
        let dt = input.dt;
        self.time_s += dt;

        let horiz_speed =
            (input.velocity[0] * input.velocity[0] + input.velocity[2] * input.velocity[2]).sqrt();
        let total_speed =
            (horiz_speed * horiz_speed + input.velocity[1] * input.velocity[1]).sqrt();

        if !self.initialized {
            self.prev_yaw_rad = input.yaw_rad;
            self.prev_horiz_speed_mps = horiz_speed;
            self.prev_grounded = input.grounded;
            self.prev_vel_y_mps = input.velocity[1];
            self.prev_camera_submerged = input.camera_submerged;
            self.initialized = true;
        }

        // 1) Momentum & Turn Banking.
        let delta_yaw = wrap_angle_rad(input.yaw_rad - self.prev_yaw_rad);
        let yaw_rate = delta_yaw / dt;
        let target_bank = (horiz_speed * yaw_rate * 0.045).clamp(-0.28, 0.28);
        let bank_blend = 1.0 - (-10.0 * dt).exp();
        self.turn_bank_rad = lerp(self.turn_bank_rad, target_bank, bank_blend);

        let horiz_accel = (horiz_speed - self.prev_horiz_speed_mps) / dt;
        let target_pitch = (horiz_accel * 0.018).clamp(-0.22, 0.22);
        let pitch_blend = 1.0 - (-9.0 * dt).exp();
        self.accel_pitch_rad = lerp(self.accel_pitch_rad, target_pitch, pitch_blend);

        // Uphill forward lean (+), downhill heel-brace (-).
        let target_slope = if input.grounded {
            let fwd = forward_from_yaw(input.yaw_rad);
            let n = normalize3(input.ground_normal);
            let uphill_sin = -(fwd[0] * n[0] + fwd[2] * n[2]);
            (uphill_sin.clamp(-1.0, 1.0).asin() * 0.45).clamp(-0.26, 0.26)
        } else {
            0.0
        };
        let slope_blend = 1.0 - (-8.0 * dt).exp();
        self.slope_lean_rad = lerp(self.slope_lean_rad, target_slope, slope_blend);

        // 2) Landing detection -> critically damped spring impulse.
        if input.grounded && !self.prev_grounded {
            let impact_speed = (-self.prev_vel_y_mps).max(0.0);
            if impact_speed > 1.5 {
                let intensity = ((impact_speed - 1.5) / 8.5).clamp(0.15, 1.4);
                self.trigger_impact(ImpactImpulseKind::Landing, intensity);
            }
        }

        // Exact analytical critically damped spring update (zero overshoot, unconditionally stable).
        let x0 = self.landing_dip_m;
        let v0 = self.landing_dip_vel_mps;
        let w = LANDING_SPRING_OMEGA;
        let e = (-w * dt).exp();
        let c1 = x0;
        let c2 = v0 + w * x0;
        self.landing_dip_m = (c1 + c2 * dt) * e;
        self.landing_dip_vel_mps = (c2 - w * (c1 + c2 * dt)) * e;
        if self.landing_dip_m.abs() < 1.0e-5 && self.landing_dip_vel_mps.abs() < 1.0e-4 {
            self.landing_dip_m = 0.0;
            self.landing_dip_vel_mps = 0.0;
        }

        // Waterfall plunge rumble trauma when close to cascade impact zone.
        let waterfall = input.waterfall_proximity.clamp(0.0, 1.0);
        if waterfall > 0.35 {
            let rumble_floor = (waterfall - 0.35) * 0.28;
            self.camera_trauma = self.camera_trauma.max(rumble_floor);
        }

        // Camera trauma decay & deterministic micro-shake synthesis.
        self.camera_trauma = (self.camera_trauma - 1.45 * dt).max(0.0);
        let shake = self.camera_trauma * self.camera_trauma;
        if shake > 1.0e-5 {
            let t = self.time_s;
            self.camera_shake_offset = [
                (t * 37.3).sin() * 0.018 * shake,
                (t * 43.1 + 1.1).cos() * 0.016 * shake,
                (t * 29.7 + 2.3).sin() * 0.010 * shake,
            ];
            self.camera_shake_roll_rad = (t * 31.9 + 0.7).sin() * 0.024 * shake;
        } else {
            self.camera_shake_offset = [0.0, 0.0, 0.0];
            self.camera_shake_roll_rad = 0.0;
        }

        // 3) Lens water droplets & mist film.
        let rain = input.rain_intensity.clamp(0.0, 1.0);
        let emerging_from_water = self.prev_camera_submerged && !input.camera_submerged;
        if emerging_from_water {
            self.lens_droplet_intensity = self.lens_droplet_intensity.max(0.95);
            self.lens_mist_film = self.lens_mist_film.max(0.55);
        }

        let source_rate = rain * 0.38 + waterfall * 0.52;
        if source_rate > 0.01 {
            let droplet_target = (rain * 0.85 + waterfall * 0.95).clamp(0.0, 1.0);
            if self.lens_droplet_intensity < droplet_target {
                self.lens_droplet_intensity =
                    (self.lens_droplet_intensity + source_rate * dt).min(droplet_target);
            }
            let mist_target = (rain * 0.45 + waterfall * 0.85).clamp(0.0, 1.0);
            if self.lens_mist_film < mist_target {
                self.lens_mist_film =
                    (self.lens_mist_film + source_rate * 0.8 * dt).min(mist_target);
            }
        } else {
            // Droplets bead & clear smoothly; airspeed (sprinting/wingsuiting) blows them off faster.
            let droplet_clear =
                0.08 + total_speed * 0.018 + if input.wingsuiting { 0.14 } else { 0.0 };
            let mist_clear = 0.12 + total_speed * 0.022;
            self.lens_droplet_intensity =
                (self.lens_droplet_intensity - droplet_clear * dt).max(0.0);
            self.lens_mist_film = (self.lens_mist_film - mist_clear * dt).max(0.0);
        }

        self.prev_yaw_rad = input.yaw_rad;
        self.prev_horiz_speed_mps = horiz_speed;
        self.prev_grounded = input.grounded;
        self.prev_vel_y_mps = input.velocity[1];
        self.prev_camera_submerged = input.camera_submerged;
    }
}

// ---------------------------------------------------------------------------
// Top-Level Coordinator
// ---------------------------------------------------------------------------

/// Unified deterministic, zero-alloc-per-tick micro-realism & surface-reaction
/// engine for Fernbank.
#[derive(Debug, Clone)]
pub struct FernbankMicroRealism {
    pub water: WaterBodyInteraction,
    pub wetness: WetnessAndTracks,
    pub grass_parting: GrassPartingState,
    pub rage: RageBodyAndCameraPolish,
    splash_events: FixedQueue<SplashEvent, MAX_SPLASH_EVENTS_PER_TICK>,
    drip_events: FixedQueue<WaterDripEvent, MAX_DRIP_EVENTS_PER_TICK>,
    surface_bursts: FixedQueue<SurfaceReactionBurst, MAX_SURFACE_BURSTS_PER_TICK>,
    prev_grounded: bool,
    prev_vel_y_mps: f32,
    slide_burst_timer_s: f32,
    prng_state: u32,
    tick_count: u64,
}

impl Default for FernbankMicroRealism {
    fn default() -> Self {
        Self::new()
    }
}

impl FernbankMicroRealism {
    /// Creates a new deterministic micro-realism engine.
    pub fn new() -> Self {
        Self {
            water: WaterBodyInteraction::new(),
            wetness: WetnessAndTracks::new(),
            grass_parting: GrassPartingState::default(),
            rage: RageBodyAndCameraPolish::new(),
            splash_events: FixedQueue::new(),
            drip_events: FixedQueue::new(),
            surface_bursts: FixedQueue::new(),
            prev_grounded: true,
            prev_vel_y_mps: 0.0,
            slide_burst_timer_s: 0.0,
            prng_state: 0xF32B_A917,
            tick_count: 0,
        }
    }

    /// Advances all micro-realism subsystems for one simulation tick without
    /// heap allocations.
    pub fn step(&mut self, input: &MicroRealismInput) {
        self.splash_events.clear();
        self.drip_events.clear();
        self.surface_bursts.clear();

        if !input.dt.is_finite() || input.dt <= 0.0 {
            return;
        }
        let mut clamped = *input;
        clamped.dt = input.dt.min(MAX_STEP_DT);

        self.water.update(&clamped, &mut self.splash_events);
        self.wetness
            .update(&clamped, &mut self.drip_events, &mut self.prng_state);
        self.grass_parting.update(&clamped);
        self.emit_surface_bursts(&clamped);
        self.rage.update(&clamped);

        self.prev_grounded = clamped.grounded;
        self.prev_vel_y_mps = clamped.velocity[1];
        self.tick_count += 1;
    }

    /// Injects an external physical impact (gunshot, melee hit, landing,
    /// waterfall plunge) into the RAGE camera & lens subsystem.
    pub fn trigger_impact(&mut self, kind: ImpactImpulseKind, intensity: f32) {
        self.rage.trigger_impact(kind, intensity);
    }

    /// Splash events emitted during the most recent `step`.
    pub fn splash_events(&self) -> &[SplashEvent] {
        self.splash_events.as_slice()
    }

    /// Water drip events emitted during the most recent `step`.
    pub fn drip_events(&self) -> &[WaterDripEvent] {
        self.drip_events.as_slice()
    }

    /// Physical surface kick-up bursts emitted during the most recent `step`.
    pub fn surface_bursts(&self) -> &[SurfaceReactionBurst] {
        self.surface_bursts.as_slice()
    }

    /// Combined lens wetness (`0.0..=1.0`) ready to pass directly into
    /// `FernbankGradeParams::for_view(first_person, wetness)`.
    pub fn lens_wetness_for_grade(&self) -> f32 {
        (self.rage.lens_droplet_intensity * 0.8 + self.rage.lens_mist_film * 0.35).clamp(0.0, 1.0)
    }

    /// Current horizontal wading drag multiplier (`0.48..=1.0`).
    pub fn wading_drag_multiplier(&self) -> f32 {
        self.water.wading_drag_multiplier
    }

    /// Current wake impulse for feeding back into `FluidFluxGpu`.
    pub fn wake_impulse(&self) -> WakeImpulse {
        self.water.wake_impulse
    }

    /// Total number of completed simulation ticks.
    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    fn emit_surface_bursts(&mut self, input: &MicroRealismInput) {
        if !input.grounded {
            self.slide_burst_timer_s = 0.0;
            return;
        }

        let horiz_speed =
            (input.velocity[0] * input.velocity[0] + input.velocity[2] * input.velocity[2]).sqrt();
        let kick_dir = if horiz_speed > 0.25 {
            normalize3([-input.velocity[0], 0.55 * horiz_speed, -input.velocity[2]])
        } else {
            let fwd = forward_from_yaw(input.yaw_rad);
            normalize3([-fwd[0], 0.75, -fwd[2]])
        };

        let hard_landing = !self.prev_grounded && (-self.prev_vel_y_mps) >= 2.2;
        let slide_pulse = if input.sliding && horiz_speed > 1.5 {
            self.slide_burst_timer_s += input.dt;
            if self.slide_burst_timer_s >= 0.09 {
                self.slide_burst_timer_s -= 0.09;
                true
            } else {
                false
            }
        } else {
            self.slide_burst_timer_s = 0.0;
            false
        };

        let energetic_step = input.foot_plant.is_some() && (input.sprinting || horiz_speed >= 3.2);
        let trigger_strength = if hard_landing {
            ((-self.prev_vel_y_mps) / 6.0).clamp(0.5, 1.5)
        } else if input.sprint_cut {
            1.15
        } else if slide_pulse {
            0.95
        } else if energetic_step {
            0.65
        } else {
            0.0
        };

        if trigger_strength <= 0.0 {
            return;
        }

        let site = input.site();
        match site.surface {
            SurfaceMaterial::DrySand => {
                self.surface_bursts.push(SurfaceReactionBurst {
                    kind: SurfaceBurstKind::SandSprayPuff,
                    surface: SurfaceMaterial::DrySand,
                    position: site.position,
                    direction: kick_dir,
                    particle_count: (16.0 * trigger_strength).round().clamp(10.0, 36.0) as u16,
                    speed_mps: 1.6 + 1.4 * trigger_strength,
                    spread_rad: 0.65,
                    scale_m: 0.08 + 0.05 * trigger_strength,
                    audio_intensity: (0.35 * trigger_strength).clamp(0.2, 0.85),
                });
                if hard_landing || input.sprint_cut || slide_pulse {
                    self.surface_bursts.push(SurfaceReactionBurst {
                        kind: SurfaceBurstKind::DustMoteCloud,
                        surface: SurfaceMaterial::DrySand,
                        position: [site.position[0], site.position[1] + 0.12, site.position[2]],
                        direction: [0.0, 1.0, 0.0],
                        particle_count: (10.0 * trigger_strength).round().clamp(6.0, 24.0) as u16,
                        speed_mps: 0.55 + 0.4 * trigger_strength,
                        spread_rad: 1.1,
                        scale_m: 0.22,
                        audio_intensity: 0.12,
                    });
                }
            }
            SurfaceMaterial::Rock => {
                self.surface_bursts.push(SurfaceReactionBurst {
                    kind: SurfaceBurstKind::GravelPebbleScatter,
                    surface: SurfaceMaterial::Rock,
                    position: site.position,
                    direction: kick_dir,
                    particle_count: (12.0 * trigger_strength).round().clamp(6.0, 26.0) as u16,
                    speed_mps: 2.2 + 1.5 * trigger_strength,
                    spread_rad: 0.78,
                    scale_m: 0.024,
                    audio_intensity: (0.42 * trigger_strength).clamp(0.25, 0.9),
                });
            }
            SurfaceMaterial::WetSand => {
                self.surface_bursts.push(SurfaceReactionBurst {
                    kind: SurfaceBurstKind::WetSandClump,
                    surface: SurfaceMaterial::WetSand,
                    position: site.position,
                    direction: kick_dir,
                    particle_count: (10.0 * trigger_strength).round().clamp(6.0, 22.0) as u16,
                    speed_mps: 1.3 + 1.0 * trigger_strength,
                    spread_rad: 0.5,
                    scale_m: 0.032,
                    audio_intensity: (0.32 * trigger_strength).clamp(0.2, 0.75),
                });
            }
            SurfaceMaterial::Grass => {
                self.surface_bursts.push(SurfaceReactionBurst {
                    kind: SurfaceBurstKind::GrassBladeFlick,
                    surface: SurfaceMaterial::Grass,
                    position: site.position,
                    direction: kick_dir,
                    particle_count: (10.0 * trigger_strength).round().clamp(6.0, 20.0) as u16,
                    speed_mps: 1.2 + 0.9 * trigger_strength,
                    spread_rad: 0.85,
                    scale_m: 0.045,
                    audio_intensity: (0.25 * trigger_strength).clamp(0.15, 0.65),
                });
            }
            SurfaceMaterial::WoodDock => {
                if hard_landing || input.sprint_cut {
                    self.surface_bursts.push(SurfaceReactionBurst {
                        kind: SurfaceBurstKind::WoodDustThud,
                        surface: SurfaceMaterial::WoodDock,
                        position: site.position,
                        direction: [0.0, 1.0, 0.0],
                        particle_count: (8.0 * trigger_strength).round().clamp(5.0, 18.0) as u16,
                        speed_mps: 0.7 + 0.5 * trigger_strength,
                        spread_rad: 1.05,
                        scale_m: 0.14,
                        audio_intensity: (0.48 * trigger_strength).clamp(0.3, 0.9),
                    });
                }
            }
            SurfaceMaterial::ShallowWater
            | SurfaceMaterial::DeepWater
            | SurfaceMaterial::Puddle => {
                // Handled by `WaterBodyInteraction` splash events.
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic Math Helpers
// ---------------------------------------------------------------------------

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn forward_from_yaw(yaw_rad: f32) -> [f32; 3] {
    [yaw_rad.sin(), 0.0, -yaw_rad.cos()]
}

#[inline]
fn right_from_yaw(yaw_rad: f32) -> [f32; 3] {
    [yaw_rad.cos(), 0.0, yaw_rad.sin()]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq <= 1.0e-12 {
        [0.0, 1.0, 0.0]
    } else {
        let inv = len_sq.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    }
}

#[inline]
fn wrap_angle_rad(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= 2.0 * PI;
    }
    while angle <= -PI {
        angle += 2.0 * PI;
    }
    angle
}

/// Deterministic xorshift32 PRNG returning `[0.0, 1.0)`.
#[inline]
fn next_rand_f32(state: &mut u32) -> f32 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x >> 8) as f32 * (1.0 / 16_777_216.0)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn wading_drag_matches_depth_anchors_and_buoyancy_scales() {
        assert!(approx_eq(
            WaterBodyInteraction::compute_wading_drag(0.0),
            1.0,
            1e-5
        ));
        assert!(approx_eq(
            WaterBodyInteraction::compute_wading_drag(ANKLE_DEPTH_M),
            0.95,
            1e-5
        ));
        assert!(approx_eq(
            WaterBodyInteraction::compute_wading_drag(KNEE_DEPTH_M),
            0.78,
            1e-5
        ));
        assert!(approx_eq(
            WaterBodyInteraction::compute_wading_drag(WAIST_DEPTH_M),
            0.58,
            1e-5
        ));
        assert!(WaterBodyInteraction::compute_wading_drag(1.5) < 0.58);

        let b_ankle = WaterBodyInteraction::compute_buoyancy_lift(ANKLE_DEPTH_M);
        let b_waist = WaterBodyInteraction::compute_buoyancy_lift(WAIST_DEPTH_M);
        let b_swim = WaterBodyInteraction::compute_buoyancy_lift(SWIM_DEPTH_M);
        assert!(b_ankle > 0.0 && b_waist > b_ankle && b_swim > b_waist);
    }

    #[test]
    fn sound_print_and_splash_share_the_shoreline_contact() {
        let mut engine = FernbankMicroRealism::new();
        let shoe = SoleSite {
            position: [0.24, -0.08, 0.11],
            surface: SurfaceMaterial::ShallowWater,
            depth: 0.08,
        };
        let mut input = MicroRealismInput {
            velocity: [4., 0., 0.],
            surface: SurfaceMaterial::DrySand,
            foot_plant: Some(FootSide::Right),
            sole: Some(shoe),
            ..Default::default()
        };
        engine.step(&input);
        assert!(shoe.wet_sound(0.));
        assert_eq!(
            engine.wetness.newest_track().unwrap().position,
            shoe.position
        );
        assert_eq!(engine.splash_events().len(), 1);
        assert_eq!(engine.splash_events()[0].position, [0.24, 0., 0.11]);
        assert_eq!(engine.splash_events()[0].foot, Some(FootSide::Right));
        assert!(engine.surface_bursts().is_empty());
        // The capsule remains dry. One wet boot does not change body drag.
        assert_eq!(engine.wading_drag_multiplier(), 1.);
        let sand = SoleSite {
            position: [-0.17, 0.06, -0.11],
            surface: SurfaceMaterial::DrySand,
            depth: 0.,
        };
        input.foot_plant = Some(FootSide::Left);
        input.sole = Some(sand);
        engine.step(&input);
        assert!(!sand.wet_sound(0.));
        assert!(engine.splash_events().is_empty());
        assert_eq!(engine.surface_bursts()[0].position, sand.position);
        assert_eq!(
            engine.wetness.newest_track().unwrap().position,
            sand.position
        );
        assert_eq!(engine.wetness.total_tracks_emitted(), 2);
    }

    #[test]
    fn water_entry_and_footsteps_emit_typed_splashes_and_wake() {
        let mut engine = FernbankMicroRealism::new();

        // Dry tick first.
        engine.step(&MicroRealismInput::default());
        assert!(engine.splash_events().is_empty());

        // Jump plunge into waist-deep water.
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            velocity: [1.5, -5.5, 0.0],
            water_depth_m: 0.95,
            surface: SurfaceMaterial::DeepWater,
            grounded: false,
            ..Default::default()
        });
        assert_eq!(engine.splash_events().len(), 1);
        assert_eq!(engine.splash_events()[0].kind, SplashKind::DivePlunge);
        assert_eq!(engine.splash_events()[0].foot, None);
        assert!(engine.splash_events()[0].particle_count >= 40);
        assert!(engine.wake_impulse().strength > 0.2);

        // Footstep in a rain puddle on dry ground.
        let mut puddle_engine = FernbankMicroRealism::new();
        puddle_engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            velocity: [4.2, 0.0, 0.0],
            water_depth_m: 0.015,
            surface: SurfaceMaterial::Puddle,
            foot_plant: Some(FootSide::Left),
            ..Default::default()
        });
        assert!(
            puddle_engine
                .splash_events()
                .iter()
                .any(|e| e.kind == SplashKind::PuddleStep)
        );
    }

    #[test]
    fn wetness_rises_immediately_evaporates_in_sun_and_emits_drips() {
        let mut engine = FernbankMicroRealism::new();

        // Step into waist-deep water: wetness rises immediately.
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            water_depth_m: 0.95,
            surface: SurfaceMaterial::DeepWater,
            ..Default::default()
        });
        assert!(approx_eq(
            engine.wetness.character_wetness_height_m,
            0.95,
            1e-4
        ));

        // Walk out onto dry sunny sand for 5 seconds; expect drips and smooth evaporation.
        let mut total_drips = 0usize;
        for _ in 0..300 {
            engine.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                velocity: [2.0, 0.0, 0.0],
                water_depth_m: 0.0,
                surface: SurfaceMaterial::DrySand,
                sun_exposure: 1.0,
                ..Default::default()
            });
            total_drips += engine.drip_events().len();
        }
        assert!(
            total_drips > 5,
            "expected water drips off soaked boots, got {total_drips}"
        );
        assert!(
            engine.wetness.character_wetness_height_m < 0.95
                && engine.wetness.character_wetness_height_m > 0.3,
            "expected partial evaporation over 5s, got {}",
            engine.wetness.character_wetness_height_m
        );

        // Wingsuiting evaporates noticeably faster than standing still.
        let mut stand = engine.clone();
        let mut wingsuit = engine.clone();
        for _ in 0..180 {
            stand.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                sun_exposure: 1.0,
                ..Default::default()
            });
            wingsuit.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                velocity: [22.0, -2.0, 0.0],
                grounded: false,
                wingsuiting: true,
                sun_exposure: 1.0,
                ..Default::default()
            });
        }
        assert!(
            wingsuit.wetness.character_wetness_height_m < stand.wetness.character_wetness_height_m,
            "wingsuiting should dry faster than standing"
        );
    }

    #[test]
    fn footprint_ring_buffer_wraps_at_64_and_dries_and_fades() {
        let mut engine = FernbankMicroRealism::new();

        // Soak boots in shallow water first.
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            water_depth_m: 0.35,
            surface: SurfaceMaterial::ShallowWater,
            ..Default::default()
        });

        // Emit 80 footprints on dry sand -> ring buffer wraps cleanly at MAX_TRACKS = 64.
        for i in 0..80 {
            let foot = if i % 2 == 0 {
                FootSide::Left
            } else {
                FootSide::Right
            };
            engine.step(&MicroRealismInput {
                dt: 0.05,
                position: [i as f32 * 0.7, 0.0, 0.0],
                velocity: [3.5, 0.0, 0.0],
                water_depth_m: 0.0,
                surface: SurfaceMaterial::DrySand,
                grounded: true,
                sun_exposure: 1.0,
                foot_plant: Some(foot),
                ..Default::default()
            });
        }

        assert_eq!(engine.wetness.track_count(), MAX_TRACKS);
        assert_eq!(engine.wetness.total_tracks_emitted(), 80);

        let oldest = *engine.wetness.get_track(0).unwrap();
        let newest = *engine.wetness.newest_track().unwrap();
        assert!(oldest.age_s > newest.age_s);
        assert!(oldest.fade_alpha < newest.fade_alpha);
        assert!(
            newest.wetness > 0.0,
            "wet boots should leave dark wet tracks on dry sand"
        );

        // Advance time by 3 seconds and confirm the newest track visibly dries and fades.
        for _ in 0..30 {
            engine.step(&MicroRealismInput {
                dt: 0.1,
                surface: SurfaceMaterial::DrySand,
                sun_exposure: 1.0,
                ..Default::default()
            });
        }
        let newest_after_3s = *engine.wetness.newest_track().unwrap();
        assert!(
            newest_after_3s.wetness < newest.wetness,
            "track should dry over time ({} -> {})",
            newest.wetness,
            newest_after_3s.wetness
        );
        assert!(newest_after_3s.fade_alpha < newest.fade_alpha);

        // Advance time past TRACK_MAX_AGE_S -> fade_alpha reaches 0.0.
        for _ in 0..200 {
            engine.step(&MicroRealismInput {
                dt: 0.1,
                surface: SurfaceMaterial::DrySand,
                ..Default::default()
            });
        }
        assert!(approx_eq(
            engine.wetness.get_track(0).unwrap().fade_alpha,
            0.0,
            1e-4
        ));
    }

    #[test]
    fn surface_kickup_and_grass_parting_react_to_materials() {
        let mut engine = FernbankMicroRealism::new();

        // Dry sand sprint-cut emits sand spray puff + dust mote cloud.
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            velocity: [6.0, 0.0, 0.0],
            surface: SurfaceMaterial::DrySand,
            sprinting: true,
            sprint_cut: true,
            ..Default::default()
        });
        assert!(
            engine
                .surface_bursts()
                .iter()
                .any(|b| b.kind == SurfaceBurstKind::SandSprayPuff)
        );
        assert!(
            engine
                .surface_bursts()
                .iter()
                .any(|b| b.kind == SurfaceBurstKind::DustMoteCloud)
        );

        // Rock sprint footstep emits gravel/pebble scatter.
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            velocity: [5.5, 0.0, 0.0],
            surface: SurfaceMaterial::Rock,
            sprinting: true,
            foot_plant: Some(FootSide::Right),
            ..Default::default()
        });
        assert!(
            engine
                .surface_bursts()
                .iter()
                .any(|b| b.kind == SurfaceBurstKind::GravelPebbleScatter)
        );

        // Moving through grass activates radial grass parting vector.
        for _ in 0..15 {
            engine.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                position: [10.0, 0.0, -4.0],
                velocity: [0.0, 0.0, -4.5],
                surface: SurfaceMaterial::Grass,
                sprinting: true,
                ..Default::default()
            });
        }
        assert!(engine.grass_parting.bend_strength > 0.7);
        assert!(engine.grass_parting.grass_bend_radius > 0.75);
        assert!(engine.grass_parting.grass_bend_dir[2] < -0.5);
    }

    #[test]
    fn rage_turn_banking_and_critically_damped_landing_spring_settle() {
        let mut engine = FernbankMicroRealism::new();

        // Turn while sprinting -> turn_bank_rad builds smoothly.
        let mut yaw = 0.0_f32;
        for _ in 0..20 {
            yaw += 0.04;
            engine.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                velocity: [6.5 * yaw.sin(), 0.0, -6.5 * yaw.cos()],
                yaw_rad: yaw,
                sprinting: true,
                ..Default::default()
            });
        }
        assert!(
            engine.rage.turn_bank_rad.abs() > 0.05,
            "expected turn banking while turning at speed, got {}",
            engine.rage.turn_bank_rad
        );

        // Fall and land -> critically damped dip goes negative then settles cleanly to 0 without overshoot.
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            velocity: [0.0, -7.5, 0.0],
            grounded: false,
            ..Default::default()
        });
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            velocity: [0.0, 0.0, 0.0],
            grounded: true,
            ..Default::default()
        });

        let mut min_dip = 0.0_f32;
        let mut max_overshoot = 0.0_f32;
        for _ in 0..90 {
            engine.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                grounded: true,
                ..Default::default()
            });
            min_dip = min_dip.min(engine.rage.landing_dip_m);
            max_overshoot = max_overshoot.max(engine.rage.landing_dip_m);
        }
        assert!(
            min_dip < -0.04,
            "expected noticeable landing dip, got {min_dip}"
        );
        assert!(
            max_overshoot <= 1.0e-5,
            "critically damped spring must not overshoot above 0, got {max_overshoot}"
        );
        assert!(
            engine.rage.landing_dip_m.abs() < 1.0e-3,
            "landing dip should settle back to 0, got {}",
            engine.rage.landing_dip_m
        );
    }

    #[test]
    fn lens_droplets_spike_on_water_emergence_and_clear_faster_with_airspeed() {
        let mut engine = FernbankMicroRealism::new();

        // Camera submerged, then emerges.
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            camera_submerged: true,
            water_depth_m: 1.6,
            ..Default::default()
        });
        engine.step(&MicroRealismInput {
            dt: 1.0 / 60.0,
            camera_submerged: false,
            water_depth_m: 0.4,
            ..Default::default()
        });
        assert!(engine.rage.lens_droplet_intensity >= 0.90);
        assert!(engine.lens_wetness_for_grade() > 0.75);

        // Compare clearing speed: idle vs high-airspeed wingsuiting.
        let mut idle = engine.clone();
        let mut fast = engine.clone();
        for _ in 0..120 {
            idle.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                ..Default::default()
            });
            fast.step(&MicroRealismInput {
                dt: 1.0 / 60.0,
                velocity: [24.0, -1.5, 0.0],
                grounded: false,
                wingsuiting: true,
                ..Default::default()
            });
        }
        assert!(
            fast.rage.lens_droplet_intensity < idle.rage.lens_droplet_intensity,
            "high airspeed should clear lens droplets faster ({} vs {})",
            fast.rage.lens_droplet_intensity,
            idle.rage.lens_droplet_intensity
        );
    }
}
