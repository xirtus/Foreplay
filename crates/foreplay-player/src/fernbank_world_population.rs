// SPDX-License-Identifier: MPL-2.0
//! Deterministic GTA VI / Fernbank Island Cooked Prop, Foliage & Crowd Populator (`MPL-2.0`).
//!
//! Pure-`std`, zero-dependency placement generator populating all 6 Fernbank open-world zones
//! (plus island beaches, riverbanks, village paths, and coastal harbors) using all 41 real
//! cooked `FPSKIN01` `.fpa` assets under `port_mounts/fernbank/props/`:
//!
//! 1. **Coastal Bay & Beach Flora:** seeded botanical clusters of [`CookedPropKind::CoastalPachiraTree`],
//!    [`CookedPropKind::CoastalFern`], [`CookedPropKind::CoastalAnthurium`], and
//!    [`CookedPropKind::CoastalShrubSorrel`] across the East Beach dunes, NW harbor promenade,
//!    village riverbanks, Waterfall Cliff gorge rim & plunge pool shore, and Village paths
//!    (strictly above `water_surface_y`, never blocking roads, runways, or sports lines).
//! 2. **Harbor, Lagoon & Marine Life:** anchored [`CookedPropKind::CoastalYacht`],
//!    [`CookedPropKind::Buoy`] channel markers, and buoyant [`CookedPropKind::FlamingoFloatie`],
//!    [`CookedPropKind::DuckFloatie`], and [`CookedPropKind::SharkFloatie`] bobbing gently on the
//!    wave surface via [`FloatingPropSpec::bob_height`], plus cruising [`CookedPropKind::SeaTurtle`],
//!    [`CookedPropKind::GreatHammerheadShark`], [`CookedPropKind::HammerheadRigged`], and
//!    [`CookedPropKind::RealisticShark`] beneath the bay surface and beachside
//!    [`CookedPropKind::SimpleSurfboard`]s.
//! 3. **Ambient Aerial Traffic:** Coast Guard [`CookedPropKind::CoastalHeliGriffon`] bay/highway
//!    and alpine-gorge patrols, a supersonic two-ship [`CookedPropKind::CoastalJetF15`] high-altitude
//!    skyline flyby, and perimeter [`CookedPropKind::VoyagerNighthawkDrone`] recon orbits.
//! 4. **Zone Landmarks, Character Crowd, Vehicles & Armory:**
//!    - [`CookedPropKind::Skate3CarbonSkateboard`] & [`CookedPropKind::Skate3Longboard`] racks at
//!      `SkatePlaza` (`[-95, 6, -130]`) with street skaters (`AndreasXirtus`, `AndreasGraphene`,
//!      `IanCrossland`).
//!    - [`CookedPropKind::XTrickySnowboard`] start-gate racks at `XTrickyPeak` (`[220, 95, 180]`)
//!      with alpine riders (`DvaWaveracer`, `AthleticManRigged`, `RetroRunnerRigged`).
//!    - Beachgoers, swimmers, villagers, and coastal overlook watchers (`SwimmerRigged`,
//!      `HawaiianShirtManRig`, `CasualWomanRigged`, `TraditionalRobedRigged`).
//!    - Turnout-parked vehicles (`CityBmw1m`, `CityDodgeChallenger`, `CityFutureMotorbike`,
//!      `CityGuntruck`) and `VoyagerArena` tactical armory racks.
//!
//! ## Wave 34 GPU Integration
//! - Upload [`FernbankWorldPopulation::static_props`] once into the resident GPU static prop cache.
//! - Stream [`FernbankWorldPopulation::dynamic_props`] (or zero-alloc
//!   [`FernbankWorldPopulation::dynamic_props_into`]) each frame to `FernbankWorldPropsPass`.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Default deterministic world-population seed for `--fernbank`.
pub const DEFAULT_POPULATION_SEED: u64 = 0xFB4A_2026_CAFE_0033;

/// Default ocean mean sea level in meters (Y-up).
pub const DEFAULT_WATER_SURFACE_Y: f32 = 0.0;

/// Minimum vertical margin above `water_surface_y` required for dry-land placements (meters).
pub const WATER_CLEARANCE_MARGIN_M: f32 = 0.25;

/// Minimum water depth below `water_surface_y` required for anchored vessels and floaties (meters).
pub const DEEP_WATER_MIN_DEPTH_M: f32 = 0.35;

/// Canonical Fernbank open-world bounding box minimum `[x, y, z]` in meters.
pub const WORLD_BOUNDS_MIN: [f32; 3] = [-360.0, -8.0, -340.0];

/// Canonical Fernbank open-world bounding box maximum `[x, y, z]` in meters.
pub const WORLD_BOUNDS_MAX: [f32; 3] = [360.0, 260.0, 340.0];

/// Canonical zone waypoint centers (matching `fernbank_zones.rs`, Y-up meters).
const COASTAL_BAY_ORIGIN: [f32; 3] = [0.0, 2.0, 0.0];
const WATERFALL_CLIFF_ORIGIN: [f32; 3] = [142.0, 36.5, -88.0];
const WATERFALL_PLUNGE_ORIGIN: [f32; 3] = [148.72, 2.5, -78.56];
const VOYAGER_ARENA_ORIGIN: [f32; 3] = [140.0, 12.0, -90.0];
const CITY_HIGHWAY_ORIGIN: [f32; 3] = [-160.0, 8.0, 110.0];
const XTRICKY_PEAK_ORIGIN: [f32; 3] = [220.0, 95.0, 180.0];
const SKATE_PLAZA_ORIGIN: [f32; 3] = [-95.0, 6.0, -130.0];
const VILLAGE_ORIGIN: [f32; 3] = [-46.83, 4.72, 135.14];

// ============================================================================
// 1. Deterministic PRNG & Pure-Std Math Helpers
// ============================================================================

/// Fast deterministic SplitMix64 PRNG for repeatable seeded scatter across platforms.
#[derive(Debug, Clone)]
struct Rng64 {
    state: u64,
}

impl Rng64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }

    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    #[inline]
    fn yaw(&mut self) -> f32 {
        self.range(-PI, PI)
    }

    #[inline]
    fn choose_index(&mut self, len: usize) -> usize {
        if len <= 1 {
            0
        } else {
            (self.next_u64() as usize) % len
        }
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn dist_xz_sq(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[1] - b[1];
    dx * dx + dz * dz
}

#[inline]
fn wrap_angle_pi(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

#[inline]
fn mat4_from_trs_yxz(
    pos: [f32; 3],
    yaw_rad: f32,
    pitch_rad: f32,
    roll_rad: f32,
    scale: f32,
) -> [[f32; 4]; 4] {
    let s = sanitize_finite(scale, 1.0).max(1e-4);
    let (sy, cy) = sanitize_finite(yaw_rad, 0.0).sin_cos();
    let (sp, cp) = sanitize_finite(pitch_rad, 0.0).sin_cos();
    let (sr, cr) = sanitize_finite(roll_rad, 0.0).sin_cos();

    // Matches `Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll)`.
    let m00 = (cy * cr + sy * sp * sr) * s;
    let m10 = (cp * sr) * s;
    let m20 = (-sy * cr + cy * sp * sr) * s;

    let m01 = (-cy * sr + sy * sp * cr) * s;
    let m11 = (cp * cr) * s;
    let m21 = (sy * sr + cy * sp * cr) * s;

    let m02 = (sy * cp) * s;
    let m12 = (-sp) * s;
    let m22 = (cy * cp) * s;

    let px = sanitize_finite(pos[0], 0.0);
    let py = sanitize_finite(pos[1], 0.0);
    let pz = sanitize_finite(pos[2], 0.0);

    [
        [m00, m10, m20, 0.0],
        [m01, m11, m21, 0.0],
        [m02, m12, m22, 0.0],
        [px, py, pz, 1.0],
    ]
}

// ============================================================================
// 2. Public Zone, Prop Catalog & Placement Types
// ============================================================================

/// The 6 seamless open-world showcase zones of Fernbank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PopulationZone {
    /// Central bay headland, beach dunes, village paths, riverbanks, and coastal harbor.
    CoastalBay,
    /// Mountain waterfall cliff gorge rim, overlook terrace, and turquoise plunge pool shore.
    WaterfallCliff,
    /// 1:1 Voyager FPS tactical proving ground and armory staging perimeter.
    VoyagerArena,
    /// Paved coastal highway circuit, scenic turnouts, and SW bay overlook.
    CitySampleHighway,
    /// High-altitude alpine snow peak (`[220, 95, 180]`) and snowboarder summit gate.
    XTrickyPeak,
    /// Coastal Skate3 street plaza (`[-95, 6, -130]`) and adjacent NW harbor boardwalk.
    SkatePlaza,
}

impl PopulationZone {
    /// All 6 Fernbank open-world zones in canonical order.
    pub const ALL: [Self; 6] = [
        Self::CoastalBay,
        Self::WaterfallCliff,
        Self::VoyagerArena,
        Self::CitySampleHighway,
        Self::XTrickyPeak,
        Self::SkatePlaza,
    ];

    /// Zero-based index into [`Self::ALL`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::CoastalBay => 0,
            Self::WaterfallCliff => 1,
            Self::VoyagerArena => 2,
            Self::CitySampleHighway => 3,
            Self::XTrickyPeak => 4,
            Self::SkatePlaza => 5,
        }
    }

    /// Canonical display name for diagnostics & HUD telemetry.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CoastalBay => "Coastal Bay",
            Self::WaterfallCliff => "Waterfall Cliff",
            Self::VoyagerArena => "Sisko Tactical Arena",
            Self::CitySampleHighway => "Coastal Highway",
            Self::XTrickyPeak => "Alpine Peak",
            Self::SkatePlaza => "Coastal Skate Plaza",
        }
    }

    /// Representative `[x, y, z]` world anchor for this zone.
    #[inline]
    #[must_use]
    pub const fn anchor_pos(self) -> [f32; 3] {
        match self {
            Self::CoastalBay => COASTAL_BAY_ORIGIN,
            Self::WaterfallCliff => WATERFALL_CLIFF_ORIGIN,
            Self::VoyagerArena => VOYAGER_ARENA_ORIGIN,
            Self::CitySampleHighway => CITY_HIGHWAY_ORIGIN,
            Self::XTrickyPeak => XTRICKY_PEAK_ORIGIN,
            Self::SkatePlaza => SKATE_PLAZA_ORIGIN,
        }
    }

    /// Approximate zone radius in meters.
    #[inline]
    #[must_use]
    pub const fn radius_m(self) -> f32 {
        match self {
            Self::CoastalBay => 140.0,
            Self::WaterfallCliff => 55.0,
            Self::VoyagerArena => 65.0,
            Self::CitySampleHighway => 95.0,
            Self::XTrickyPeak => 95.0,
            Self::SkatePlaza => 65.0,
        }
    }

    /// Classify an arbitrary world position `[x, y, z]` to its nearest [`PopulationZone`].
    #[must_use]
    pub fn nearest(pos: [f32; 3]) -> Self {
        let mut best = Self::CoastalBay;
        let mut best_d2 = f32::INFINITY;
        for z in Self::ALL {
            let a = z.anchor_pos();
            let dx = pos[0] - a[0];
            let dy = (pos[1] - a[1]) * 0.45;
            let dz = pos[2] - a[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best = z;
            }
        }
        best
    }
}

/// High-level semantic category of a placed cooked world prop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PopulationCategory {
    /// Tropical coastal ferns, pachira palms, anthurium, and sorrel shrubs.
    CoastalFlora,
    /// Anchored yachts, channel buoys, inflatable floaties, surfboards, and sea life.
    HarborAndLagoon,
    /// Ambient patrolling helicopters, supersonic jet flybys, and perimeter drones.
    AerialTraffic,
    /// Zone signature action-sports landmarks (skateboards, longboards, snowboards).
    ZoneLandmark,
    /// Beachgoers, swimmers, skaters, snowboarders, villagers, and overlook visitors.
    CharacterCrowd,
    /// Roadside/turnout-parked coastal cruisers and tactical trucks.
    ParkedVehicle,
    /// Staged firearms & tactical ordnance at Voyager Arena benches.
    TacticalArmory,
}

/// All 41 cooked `FPSKIN01` `.fpa` models in `port_mounts/fernbank/props/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CookedPropKind {
    // Coastal Flora (4)
    CoastalFern,
    CoastalPachiraTree,
    CoastalAnthurium,
    CoastalShrubSorrel,
    // Harbor, Lagoon & Marine Life (10)
    CoastalYacht,
    Buoy,
    FlamingoFloatie,
    DuckFloatie,
    SharkFloatie,
    SimpleSurfboard,
    SeaTurtle,
    GreatHammerheadShark,
    HammerheadRigged,
    RealisticShark,
    // Ambient Aerial Traffic (3)
    CoastalHeliGriffon,
    CoastalJetF15,
    VoyagerNighthawkDrone,
    // Zone Sports Landmarks (3)
    Skate3CarbonSkateboard,
    Skate3Longboard,
    XTrickySnowboard,
    // Character Crowd (10)
    AndreasGraphene,
    AndreasXirtus,
    AthleticManRigged,
    CasualWomanRigged,
    DvaWaveracer,
    HawaiianShirtManRig,
    IanCrossland,
    RetroRunnerRigged,
    SwimmerRigged,
    TraditionalRobedRigged,
    // Vehicles (4)
    CityBmw1m,
    CityDodgeChallenger,
    CityFutureMotorbike,
    CityGuntruck,
    // Voyager Tactical Armory (7)
    VoyagerBenelliShotgun,
    VoyagerMp7Smg,
    VoyagerPaintballCarbine,
    VoyagerProximityMine,
    VoyagerRpg7Launcher,
    VoyagerSniperRifle,
    VoyagerUrgiCarbine,
}

impl CookedPropKind {
    /// Complete list of all 41 cooked `FPSKIN01` `.fpa` models available in Fernbank.
    pub const ALL: [Self; 41] = [
        Self::CoastalFern,
        Self::CoastalPachiraTree,
        Self::CoastalAnthurium,
        Self::CoastalShrubSorrel,
        Self::CoastalYacht,
        Self::Buoy,
        Self::FlamingoFloatie,
        Self::DuckFloatie,
        Self::SharkFloatie,
        Self::SimpleSurfboard,
        Self::SeaTurtle,
        Self::GreatHammerheadShark,
        Self::HammerheadRigged,
        Self::RealisticShark,
        Self::CoastalHeliGriffon,
        Self::CoastalJetF15,
        Self::VoyagerNighthawkDrone,
        Self::Skate3CarbonSkateboard,
        Self::Skate3Longboard,
        Self::XTrickySnowboard,
        Self::AndreasGraphene,
        Self::AndreasXirtus,
        Self::AthleticManRigged,
        Self::CasualWomanRigged,
        Self::DvaWaveracer,
        Self::HawaiianShirtManRig,
        Self::IanCrossland,
        Self::RetroRunnerRigged,
        Self::SwimmerRigged,
        Self::TraditionalRobedRigged,
        Self::CityBmw1m,
        Self::CityDodgeChallenger,
        Self::CityFutureMotorbike,
        Self::CityGuntruck,
        Self::VoyagerBenelliShotgun,
        Self::VoyagerMp7Smg,
        Self::VoyagerPaintballCarbine,
        Self::VoyagerProximityMine,
        Self::VoyagerRpg7Launcher,
        Self::VoyagerSniperRifle,
        Self::VoyagerUrgiCarbine,
    ];

    /// Exact `.fpa` filename inside `port_mounts/fernbank/props/`.
    #[inline]
    #[must_use]
    pub const fn filename(self) -> &'static str {
        match self {
            Self::CoastalFern => "coastal_fern.fpa",
            Self::CoastalPachiraTree => "coastal_pachira_tree.fpa",
            Self::CoastalAnthurium => "coastal_anthurium.fpa",
            Self::CoastalShrubSorrel => "coastal_shrub_sorrel.fpa",
            Self::CoastalYacht => "coastal_yacht.fpa",
            Self::Buoy => "buoy.fpa",
            Self::FlamingoFloatie => "flamingo_floatie.fpa",
            Self::DuckFloatie => "duck_floatie.fpa",
            Self::SharkFloatie => "shark_floatie.fpa",
            Self::SimpleSurfboard => "simple_surfboard.fpa",
            Self::SeaTurtle => "seaturtle.fpa",
            Self::GreatHammerheadShark => "great_hammerhead_shark.fpa",
            Self::HammerheadRigged => "hammerhead_rigged.fpa",
            Self::RealisticShark => "realistic_shark.fpa",
            Self::CoastalHeliGriffon => "coastal_heli_griffon.fpa",
            Self::CoastalJetF15 => "coastal_jet_f15.fpa",
            Self::VoyagerNighthawkDrone => "voyager_nighthawk_drone.fpa",
            Self::Skate3CarbonSkateboard => "skate3_carbon_skateboard.fpa",
            Self::Skate3Longboard => "skate3_longboard.fpa",
            Self::XTrickySnowboard => "xtricky_snowboard.fpa",
            Self::AndreasGraphene => "andreas_graphene.fpa",
            Self::AndreasXirtus => "andreas_xirtus.fpa",
            Self::AthleticManRigged => "athletic_man_rigged.fpa",
            Self::CasualWomanRigged => "casual_woman_rigged.fpa",
            Self::DvaWaveracer => "dva_waveracer.fpa",
            Self::HawaiianShirtManRig => "hawaiian_shirt_man_rig.fpa",
            Self::IanCrossland => "ian_crossland.fpa",
            Self::RetroRunnerRigged => "retro_runner_rigged.fpa",
            Self::SwimmerRigged => "swimmer_rigged.fpa",
            Self::TraditionalRobedRigged => "traditional_robed_rigged.fpa",
            Self::CityBmw1m => "city_bmw1m.fpa",
            Self::CityDodgeChallenger => "city_dodge_challenger.fpa",
            Self::CityFutureMotorbike => "city_future_motorbike.fpa",
            Self::CityGuntruck => "city_guntruck.fpa",
            Self::VoyagerBenelliShotgun => "voyager_benelli_shotgun.fpa",
            Self::VoyagerMp7Smg => "voyager_mp7_smg.fpa",
            Self::VoyagerPaintballCarbine => "voyager_paintball_carbine.fpa",
            Self::VoyagerProximityMine => "voyager_proximity_mine.fpa",
            Self::VoyagerRpg7Launcher => "voyager_rpg7_launcher.fpa",
            Self::VoyagerSniperRifle => "voyager_sniper_rifle.fpa",
            Self::VoyagerUrgiCarbine => "voyager_urgi_carbine.fpa",
        }
    }

    /// Semantic placement category for this cooked model.
    #[inline]
    #[must_use]
    pub const fn category(self) -> PopulationCategory {
        match self {
            Self::CoastalFern
            | Self::CoastalPachiraTree
            | Self::CoastalAnthurium
            | Self::CoastalShrubSorrel => PopulationCategory::CoastalFlora,
            Self::CoastalYacht
            | Self::Buoy
            | Self::FlamingoFloatie
            | Self::DuckFloatie
            | Self::SharkFloatie
            | Self::SimpleSurfboard
            | Self::SeaTurtle
            | Self::GreatHammerheadShark
            | Self::HammerheadRigged
            | Self::RealisticShark => PopulationCategory::HarborAndLagoon,
            Self::CoastalHeliGriffon | Self::CoastalJetF15 | Self::VoyagerNighthawkDrone => {
                PopulationCategory::AerialTraffic
            }
            Self::Skate3CarbonSkateboard | Self::Skate3Longboard | Self::XTrickySnowboard => {
                PopulationCategory::ZoneLandmark
            }
            Self::AndreasGraphene
            | Self::AndreasXirtus
            | Self::AthleticManRigged
            | Self::CasualWomanRigged
            | Self::DvaWaveracer
            | Self::HawaiianShirtManRig
            | Self::IanCrossland
            | Self::RetroRunnerRigged
            | Self::SwimmerRigged
            | Self::TraditionalRobedRigged => PopulationCategory::CharacterCrowd,
            Self::CityBmw1m
            | Self::CityDodgeChallenger
            | Self::CityFutureMotorbike
            | Self::CityGuntruck => PopulationCategory::ParkedVehicle,
            Self::VoyagerBenelliShotgun
            | Self::VoyagerMp7Smg
            | Self::VoyagerPaintballCarbine
            | Self::VoyagerProximityMine
            | Self::VoyagerRpg7Launcher
            | Self::VoyagerSniperRifle
            | Self::VoyagerUrgiCarbine => PopulationCategory::TacticalArmory,
        }
    }

    /// Target normalized real-world bounding span (height for upright flora/characters, length for
    /// vehicles/craft/boards) in meters for Wave 34 normalization tables.
    #[inline]
    #[must_use]
    pub const fn target_extent_m(self) -> f32 {
        match self {
            Self::CoastalFern => 1.15,
            Self::CoastalPachiraTree => 6.40,
            Self::CoastalAnthurium => 0.90,
            Self::CoastalShrubSorrel => 0.95,
            Self::CoastalYacht => 18.00,
            Self::Buoy => 2.60,
            Self::FlamingoFloatie => 1.65,
            Self::DuckFloatie => 1.45,
            Self::SharkFloatie => 1.85,
            Self::SimpleSurfboard => 2.15,
            Self::SeaTurtle => 1.55,
            Self::GreatHammerheadShark => 3.75,
            Self::HammerheadRigged => 2.65,
            Self::RealisticShark => 3.90,
            Self::CoastalHeliGriffon => 14.50,
            Self::CoastalJetF15 => 19.40,
            Self::VoyagerNighthawkDrone => 1.65,
            Self::Skate3CarbonSkateboard => 0.80,
            Self::Skate3Longboard => 1.08,
            Self::XTrickySnowboard => 1.58,
            Self::AndreasGraphene
            | Self::AndreasXirtus
            | Self::AthleticManRigged
            | Self::CasualWomanRigged
            | Self::DvaWaveracer
            | Self::HawaiianShirtManRig
            | Self::IanCrossland
            | Self::RetroRunnerRigged
            | Self::SwimmerRigged
            | Self::TraditionalRobedRigged => 1.74,
            Self::CityBmw1m => 4.92,
            Self::CityDodgeChallenger => 4.52,
            Self::CityFutureMotorbike => 2.25,
            Self::CityGuntruck => 5.00,
            Self::VoyagerBenelliShotgun => 0.78,
            Self::VoyagerMp7Smg => 0.52,
            Self::VoyagerPaintballCarbine => 0.48,
            Self::VoyagerProximityMine => 0.34,
            Self::VoyagerRpg7Launcher => 0.96,
            Self::VoyagerSniperRifle => 0.88,
            Self::VoyagerUrgiCarbine => 0.72,
        }
    }
}

/// A single placed cooked `.fpa` instance ready for `FernbankWorldPropsPass::push_cooked_instance`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacedCookedProp {
    /// Cooked `.fpa` model kind.
    pub kind: CookedPropKind,
    /// Owning Fernbank showcase zone.
    pub zone: PopulationZone,
    /// Semantic population category.
    pub category: PopulationCategory,
    /// World-space placement position `[x, y, z]` in meters (Y-up).
    pub position: [f32; 3],
    /// Heading rotation around `+Y` in radians.
    pub yaw_rad: f32,
    /// Pitch rotation around local `+X` in radians.
    pub pitch_rad: f32,
    /// Roll rotation around local `+Z` in radians.
    pub roll_rad: f32,
    /// Uniform multiplier relative to normalized mesh scale (`1.0` = canonical).
    pub scale: f32,
    /// Optional linear RGB albedo tint override for subtle botanical/crowd variety.
    pub tint_rgb: Option<[f32; 3]>,
    /// `true` when emitted dynamically per frame; `false` when cached once on GPU.
    pub is_dynamic: bool,
}

impl PlacedCookedProp {
    /// Convert this placement into a column-major 4x4 TRS transform (`RotY * RotX * RotZ`)
    /// matching `Mat4::from_cols_array_2d(...)`.
    #[inline]
    #[must_use]
    pub fn to_col_major_mat4(&self) -> [[f32; 4]; 4] {
        mat4_from_trs_yxz(
            self.position,
            self.yaw_rad,
            self.pitch_rad,
            self.roll_rad,
            self.scale,
        )
    }

    /// Returns `true` when position, Euler angles, scale, and optional tint are all finite
    /// and scale is strictly positive.
    #[inline]
    #[must_use]
    pub fn is_finite(&self) -> bool {
        let p_ok = self.position.iter().all(|v| v.is_finite());
        let r_ok = self.yaw_rad.is_finite()
            && self.pitch_rad.is_finite()
            && self.roll_rad.is_finite()
            && self.scale.is_finite()
            && self.scale > 0.0;
        let t_ok = self
            .tint_rgb
            .is_none_or(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0));
        p_ok && r_ok && t_ok
    }
}

/// Anchored buoyant harbor/lagoon vessel, buoy, or floatie specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatingPropSpec {
    /// Cooked `.fpa` kind (`CoastalYacht`, `Buoy`, `FlamingoFloatie`, `DuckFloatie`, `SharkFloatie`).
    pub kind: CookedPropKind,
    /// Nearest coastal zone.
    pub zone: PopulationZone,
    /// Anchor `[x, z]` coordinate in meters.
    pub anchor_xz: [f32; 2],
    /// Mean ocean surface elevation in meters.
    pub water_surface_y: f32,
    /// Base anchor heading in radians.
    pub base_yaw_rad: f32,
    /// Uniform scale multiplier.
    pub scale: f32,
    /// Wave phase offset in radians.
    pub phase_rad: f32,
    /// Primary vertical wave heave amplitude in meters.
    pub bob_amplitude_m: f32,
    /// Primary wave angular frequency in rad/s.
    pub bob_freq_rad_s: f32,
    /// Roll/pitch wave tilt amplitude in radians.
    pub tilt_amplitude_rad: f32,
    /// Gentle mooring tether drift radius in meters.
    pub drift_radius_m: f32,
    /// Optional tint override.
    pub tint_rgb: Option<[f32; 3]>,
}

impl FloatingPropSpec {
    /// Evaluate vertical wave heave offset `dy(t)` in meters for this floating prop.
    ///
    /// Combines primary ocean swell with secondary cross-chop harmonics.
    #[inline]
    #[must_use]
    pub fn bob_height(&self, time_s: f32) -> f32 {
        let t = sanitize_finite(time_s, 0.0);
        let primary = (t * self.bob_freq_rad_s + self.phase_rad).sin() * self.bob_amplitude_m;
        let chop = (t * self.bob_freq_rad_s * 1.73 + self.phase_rad * 1.37).cos()
            * self.bob_amplitude_m
            * 0.28;
        primary + chop
    }

    /// Evaluate the animated world-space [`PlacedCookedProp`] on the wave surface at `time_s`.
    #[must_use]
    pub fn sample_at(&self, time_s: f32) -> PlacedCookedProp {
        let t = sanitize_finite(time_s, 0.0);
        let heave = self.bob_height(t);
        let w = self.bob_freq_rad_s;
        let p = self.phase_rad;

        let drift_ang = t * (w * 0.24) + p * 0.7;
        let dx = drift_ang.cos() * self.drift_radius_m;
        let dz = (drift_ang * 0.85).sin() * self.drift_radius_m;

        let roll_rad = (t * w * 0.82 + p * 0.9).cos() * self.tilt_amplitude_rad;
        let pitch_rad = (t * w * 0.95 + p * 1.5).sin() * (self.tilt_amplitude_rad * 0.78);
        let yaw_sway = (t * w * 0.31 + p).sin() * (self.tilt_amplitude_rad * 0.85);

        PlacedCookedProp {
            kind: self.kind,
            zone: self.zone,
            category: PopulationCategory::HarborAndLagoon,
            position: [
                self.anchor_xz[0] + dx,
                self.water_surface_y + heave,
                self.anchor_xz[1] + dz,
            ],
            yaw_rad: wrap_angle_pi(self.base_yaw_rad + yaw_sway),
            pitch_rad,
            roll_rad,
            scale: self.scale,
            tint_rgb: self.tint_rgb,
            is_dynamic: true,
        }
    }
}

/// Flight trajectory family for ambient aerial traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AerialFlightPattern {
    /// Elliptical/figure-8 Coast Guard helicopter patrol with bank-to-turn roll.
    HeliPatrol,
    /// Sweeping high-altitude supersonic jet corridor flyby repeating cleanly over the island.
    JetFlyby,
    /// Perimeter tactical drone patrol.
    DroneOrbit,
}

/// Ambient aerial traffic trajectory descriptor (`CoastalHeliGriffon`, `CoastalJetF15`, `VoyagerNighthawkDrone`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AerialFlightSpec {
    /// Aircraft cooked model kind.
    pub kind: CookedPropKind,
    /// Flight trajectory pattern.
    pub pattern: AerialFlightPattern,
    /// Primary zone coverage tag.
    pub zone: PopulationZone,
    /// Orbit center (or flyby corridor midpoint) `[x, y, z]`.
    pub center: [f32; 3],
    /// Semi-major X radius (or flyby corridor half-length) in meters.
    pub radius_x_m: f32,
    /// Semi-minor Z radius (or flyby lateral weave amplitude) in meters.
    pub radius_z_m: f32,
    /// Vertical altitude undulation amplitude in meters.
    pub altitude_wave_m: f32,
    /// Angular speed (rad/s for orbits) or linear cruise speed (m/s for flyby).
    pub speed_param: f32,
    /// Initial phase offset in radians (or normalized corridor offset for flyby).
    pub phase_rad: f32,
    /// Uniform scale multiplier.
    pub scale: f32,
    /// Optional tint override.
    pub tint_rgb: Option<[f32; 3]>,
}

impl AerialFlightSpec {
    /// Evaluate the airborne world transform at `time_s`.
    #[must_use]
    pub fn sample_at(&self, time_s: f32) -> PlacedCookedProp {
        let t = sanitize_finite(time_s, 0.0);
        match self.pattern {
            AerialFlightPattern::HeliPatrol | AerialFlightPattern::DroneOrbit => {
                let w = self.speed_param;
                let theta = t * w + self.phase_rad;
                let (s, c) = theta.sin_cos();
                let x = self.center[0] + self.radius_x_m * c;
                let z = self.center[2] + self.radius_z_m * s;
                let y = self.center[1] + (theta * 2.0).sin() * self.altitude_wave_m;

                let vx = -self.radius_x_m * w * s;
                let vz = self.radius_z_m * w * c;
                let vy = 2.0 * w * self.altitude_wave_m * (theta * 2.0).cos();

                let yaw_rad = vx.atan2(-vz);
                let horiz_speed = (vx * vx + vz * vz).sqrt().max(0.1);
                let climb_pitch = (vy / horiz_speed).atan().clamp(-0.28, 0.28);
                let nose_pitch = if self.pattern == AerialFlightPattern::HeliPatrol {
                    -0.09 + climb_pitch * 0.55
                } else {
                    -0.04 + climb_pitch * 0.65
                };
                // Turn inward into the orbit ellipse.
                let turn_sign = if w >= 0.0 { 1.0 } else { -1.0 };
                let bank_roll = if self.pattern == AerialFlightPattern::HeliPatrol {
                    0.22 * turn_sign + 0.04 * (theta * 3.0).sin()
                } else {
                    0.18 * turn_sign
                };

                PlacedCookedProp {
                    kind: self.kind,
                    zone: self.zone,
                    category: PopulationCategory::AerialTraffic,
                    position: [x, y, z],
                    yaw_rad: wrap_angle_pi(yaw_rad),
                    pitch_rad: nose_pitch,
                    roll_rad: bank_roll,
                    scale: self.scale,
                    tint_rgb: self.tint_rgb,
                    is_dynamic: true,
                }
            }
            AerialFlightPattern::JetFlyby => {
                // Smooth figure-8 / wide racetrack sky circuit so the F-15 never teleports,
                // sweeping fast at 180-215m across CitySampleHighway -> CoastalBay -> East Bay!
                let path_half = self.radius_x_m.max(250.0);
                let omega = (self.speed_param / path_half).clamp(0.05, 0.45);
                let theta = t * omega + self.phase_rad;
                let (s, c) = theta.sin_cos();
                let (s2, c2) = (theta * 2.0).sin_cos();

                // Rotated coastal flyby vector from SW Highway (-220, +160) across Bay to NE (+240, -140).
                let dir_x = 0.80_f32;
                let dir_z = -0.60_f32;
                let perp_x = 0.60_f32;
                let perp_z = 0.80_f32;

                let along = path_half * s;
                let lat = self.radius_z_m * s2;
                let x = self.center[0] + dir_x * along + perp_x * lat;
                let z = self.center[2] + dir_z * along + perp_z * lat;
                let y = self.center[1] + self.altitude_wave_m * c;

                let d_along = path_half * omega * c;
                let d_lat = 2.0 * self.radius_z_m * omega * c2;
                let vx = dir_x * d_along + perp_x * d_lat;
                let vz = dir_z * d_along + perp_z * d_lat;
                let vy = -self.altitude_wave_m * omega * s;

                let yaw_rad = vx.atan2(-vz);
                let horiz = (vx * vx + vz * vz).sqrt().max(1.0);
                let pitch_rad = (vy / horiz).atan().clamp(-0.35, 0.35);
                // Dramatic fighter bank proportional to lateral acceleration.
                let roll_rad = (-0.52 * s2 + 0.25 * c).clamp(-0.68, 0.68);

                PlacedCookedProp {
                    kind: self.kind,
                    zone: self.zone,
                    category: PopulationCategory::AerialTraffic,
                    position: [x, y, z],
                    yaw_rad: wrap_angle_pi(yaw_rad),
                    pitch_rad,
                    roll_rad,
                    scale: self.scale,
                    tint_rgb: self.tint_rgb,
                    is_dynamic: true,
                }
            }
        }
    }
}

/// Elliptical bay patrol path for cruising marine wildlife (sea turtles & coastal sharks).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarineSwimSpec {
    /// Marine species cooked model kind.
    pub kind: CookedPropKind,
    /// Nearest coastal zone.
    pub zone: PopulationZone,
    /// Bay center `[x, z]` in meters.
    pub center_xz: [f32; 2],
    /// Mean water surface elevation in meters.
    pub water_surface_y: f32,
    /// Cruise depth below `water_surface_y` in meters (`> 0.0`).
    pub cruise_depth_m: f32,
    /// Semi-axes `[rx, rz]` in meters.
    pub radii_xz: [f32; 2],
    /// Angular speed in rad/s.
    pub angular_speed_rad_s: f32,
    /// Phase offset in radians.
    pub phase_rad: f32,
    /// Uniform scale multiplier.
    pub scale: f32,
}

impl MarineSwimSpec {
    /// Evaluate marine swimmer transform at `time_s`.
    #[must_use]
    pub fn sample_at(&self, time_s: f32) -> PlacedCookedProp {
        let t = sanitize_finite(time_s, 0.0);
        let theta = t * self.angular_speed_rad_s + self.phase_rad;
        let (s, c) = theta.sin_cos();
        let x = self.center_xz[0] + self.radii_xz[0] * c;
        let z = self.center_xz[1] + self.radii_xz[1] * s;
        let depth_wave = (t * 0.9 + self.phase_rad).sin() * 0.22;
        let y = self.water_surface_y - self.cruise_depth_m + depth_wave;

        let vx = -self.radii_xz[0] * self.angular_speed_rad_s * s;
        let vz = self.radii_xz[1] * self.angular_speed_rad_s * c;
        let tail_sway = (t * 3.2 + self.phase_rad).sin() * 0.075;
        let yaw_rad = vx.atan2(-vz) + tail_sway;

        PlacedCookedProp {
            kind: self.kind,
            zone: self.zone,
            category: PopulationCategory::HarborAndLagoon,
            position: [x, y, z],
            yaw_rad: wrap_angle_pi(yaw_rad),
            pitch_rad: (t * 0.9 + self.phase_rad).cos() * 0.05,
            roll_rad: -0.06 * self.angular_speed_rad_s.signum(),
            scale: self.scale,
            tint_rgb: None,
            is_dynamic: true,
        }
    }
}

/// Summary placement statistics across zones and categories.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PopulationSummary {
    /// Total cached static prop count.
    pub total_static: usize,
    /// Total per-frame animated prop count.
    pub total_dynamic: usize,
    /// Count of static flora placements.
    pub flora_count: usize,
    /// Count of floating harbor vessels, buoys, and floaties.
    pub floating_count: usize,
    /// Count of cruising marine wildlife instances.
    pub marine_swimmer_count: usize,
    /// Count of ambient aerial aircraft & drones.
    pub aerial_count: usize,
    /// Count of zone landmark sports boards & racks.
    pub landmark_count: usize,
    /// Count of GTA-style crowd characters.
    pub crowd_count: usize,
    /// Count of parked turnout vehicles.
    pub vehicle_count: usize,
    /// Count of Voyager armory rack props.
    pub armory_count: usize,
    /// Distinct cooked `.fpa` kinds placed across the island (out of 41).
    pub distinct_kinds_used: usize,
    /// Total props (static + dynamic) per zone indexed by [`PopulationZone::index`].
    pub by_zone: [usize; 6],
}

// ============================================================================
// 3. Analytical Island Height & Road / Track Exclusion Geometry
// ============================================================================

/// Standalone wave bobbing helper (`y_offset` in meters) matching [`FloatingPropSpec::bob_height`].
#[inline]
#[must_use]
pub fn wave_bob_height(time_s: f32, phase_rad: f32, amplitude_m: f32, freq_rad_s: f32) -> f32 {
    let t = sanitize_finite(time_s, 0.0);
    let primary = (t * freq_rad_s + phase_rad).sin() * amplitude_m;
    let chop = (t * freq_rad_s * 1.73 + phase_rad * 1.37).cos() * amplitude_m * 0.28;
    primary + chop
}

#[inline]
fn dot2(ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    ax * bx + az * bz
}

/// Returns `true` when `(x, z)` lies inside any road carriageway, village walkway centerline,
/// CitySample highway asphalt lane, SkatePlaza concrete deck/rail runway, X-Tricky ski chute,
/// Voyager firing lane, Waterfall spillway/overlook stand, or CoastalBay initial spawn clearing.
#[must_use]
pub fn is_road_or_track_corridor(x: f32, z: f32) -> bool {
    if !x.is_finite() || !z.is_finite() {
        return true;
    }

    // 1. CoastalBay initial spawn clearing & starter enemy arc ahead (-Z).
    if dist_xz_sq([x, z], [0.0, 0.0]) <= 12.0 * 12.0 {
        return true;
    }
    if (-11.0..=11.0).contains(&x) && (-28.0..=-6.0).contains(&z) {
        return true;
    }

    // 2. Village river channel (flowing east along z = 40 from x = -120..20).
    if (-124.0..=24.0).contains(&x) && (z - 40.0).abs() <= 12.0 {
        return true;
    }
    // Showcase FluxFluid shallow pool (x in [58..85], z in [-14..13]).
    if (58.0..=85.0).contains(&x) && (-14.0..=13.0).contains(&z) {
        return true;
    }

    // 3. CitySampleHighway asphalt straightaway, stunt ramp, drift loop, and spawn apron.
    let hwy_x = CITY_HIGHWAY_ORIGIN[0];
    let hwy_z = CITY_HIGHWAY_ORIGIN[2];
    if (x - hwy_x).abs() <= 14.0 && z >= hwy_z - 28.0 && z <= hwy_z + 186.0 {
        return true;
    }
    let drift_dx = x - (hwy_x + 55.0);
    let drift_dz = z - (hwy_z + 160.0);
    let drift_r = (drift_dx * drift_dx + drift_dz * drift_dz).sqrt();
    if (drift_r - 55.0).abs() <= 15.5 && drift_dz >= -20.0 {
        return true;
    }
    if dist_xz_sq([x, z], [hwy_x, hwy_z]) <= 16.5 * 16.5 {
        return true;
    }

    // 4. Island main showcase roads & bridges (`Road Central`, `CoreCentralStation`, `Village` courtyard).
    // Village courtyard & main E-W promenade along z = 174.
    if dist_xz_sq([x, z], [VILLAGE_ORIGIN[0], VILLAGE_ORIGIN[2]]) <= 10.5 * 10.5 {
        return true;
    }
    if (-62.0..=30.0).contains(&x) && (z - 174.0).abs() <= 4.8 {
        return true;
    }
    // CoreCentralStation visitor terrace (`[84.4, -198.6]`).
    if (74.0..=99.0).contains(&x) && (-214.0..=-188.0).contains(&z) {
        return true;
    }
    // `Road Central` corridor (`[173.5, -47.6]`, N-S connector along East headland).
    if (x - 173.5).abs() <= 6.0 && (-68.0..=15.0).contains(&z) {
        return true;
    }
    // Bridge approaches (`[-30.1, -181.4]`, `[157.5, -145.4]`, `[61.6, 189.5]`).
    if dist_xz_sq([x, z], [-30.1, -181.4]) <= 10.0 * 10.0
        || dist_xz_sq([x, z], [157.5, -145.4]) <= 10.0 * 10.0
        || dist_xz_sq([x, z], [61.6, 189.5]) <= 10.0 * 10.0
    {
        return true;
    }

    // 5. WaterfallCliff spillway channel, basalt overlook stand & plunge lagoon impact pool.
    let wf_dx = x - WATERFALL_CLIFF_ORIGIN[0];
    let wf_dz = z - WATERFALL_CLIFF_ORIGIN[2];
    // Outward vector [0.58, 0.8146] normalized, lateral right [-0.8146, 0.58].
    let out_len = (0.58_f32 * 0.58 + 0.8146 * 0.8146).sqrt();
    let ox = 0.58 / out_len;
    let oz = 0.8146 / out_len;
    let rx = -oz;
    let rz = ox;
    let u = dot2(wf_dx, wf_dz, rx, rz);
    let w = dot2(wf_dx, wf_dz, ox, oz);
    if u.abs() <= 5.8 && (-27.0..=3.5).contains(&w) {
        return true;
    }
    if (3.8..=11.0).contains(&u) && (-23.0..=0.5).contains(&w) {
        return true;
    }
    if dist_xz_sq(
        [x, z],
        [WATERFALL_PLUNGE_ORIGIN[0], WATERFALL_PLUNGE_ORIGIN[2]],
    ) <= 10.0 * 10.0
    {
        return true;
    }

    // 6. Voyager Tactical Arena firing range & drone corridor (`[140, 12, -90]` to `z = -34`).
    if (129.0..=153.5).contains(&x) && (-96.5..=-32.0).contains(&z) {
        return true;
    }

    // 7. SkatePlaza concrete deck, steel grind rails & quarter-pipes (`[-95, 6, -130]`).
    if (-108.5..=-81.5).contains(&x) && (-162.0..=-114.0).contains(&z) {
        return true;
    }

    // 8. Alpine Peak downhill ski run & kicker chute.
    let xtr_dx = x - XTRICKY_PEAK_ORIGIN[0];
    let xtr_dz = z - XTRICKY_PEAK_ORIGIN[2];
    let dn_len = (0.24_f32 * 0.24 + 0.97 * 0.97).sqrt();
    let dnx = -0.24 / dn_len;
    let dnz = -0.97 / dn_len;
    let ltx = -dnz;
    let ltz = dnx;
    let run = dot2(xtr_dx, xtr_dz, dnx, dnz);
    let lat = dot2(xtr_dx, xtr_dz, ltx, ltz);
    if (-8.0..=172.0).contains(&run) && lat.abs() <= 13.0 {
        return true;
    }

    false
}

/// Analytical Fernbank island elevation model in meters (Y-up), calibrated against `terrain.fpl`
/// and all 6 Fernbank showcase zone surfaces.
///
/// Used directly by [`FernbankWorldPopulation::generate`] when no live `Heightfield` callback is
/// supplied, and as zone-platform guidance for elevated structures (`WaterfallCliff`, `XTrickyPeak`,
/// `SkatePlaza`).
#[must_use]
pub fn default_island_height(x: f32, z: f32) -> f32 {
    if !x.is_finite() || !z.is_finite() {
        return 0.0;
    }

    // NW diagonal coastline boundary running from (-130, -135) through (-40, -175) to (20, -215).
    let nw_coast_z = -205.0 - x * 0.50;
    let nw_margin = z - nw_coast_z;

    // Core island elliptical distance (centered slightly south-west of (0,0)).
    let ex = (x - 5.0) / 236.0;
    let ez = (z + 5.0) / 220.0;
    let radial = (ex * ex + ez * ez).sqrt();

    let shore_blend = 1.0 - smoothstep(0.86, 1.04, radial);
    let nw_blend = smoothstep(-8.0, 26.0, nw_margin);
    let land_mask = (shore_blend * nw_blend).clamp(0.0, 1.0);

    // Base sea floor (-3.5 m) rising smoothly across sandy dunes to ~5.0 m plateau + 13.5 m central ridge.
    let sea_y = -3.5;
    let plateau_y = 5.0;
    let central_ridge = 8.4 * (-(x * x + (z + 10.0) * (z + 10.0)) / (65.0 * 65.0)).exp();
    let dune_wave = 0.35 * (x * 0.06).sin() * (z * 0.07).cos();

    let mut base_y = sea_y + (plateau_y + central_ridge + dune_wave - sea_y) * land_mask;

    // Carve village river channel near (x in [-120..20], z = 40).
    if (-120.0..=20.0).contains(&x) && (z - 40.0).abs() < 11.0 {
        let bank_t = 1.0 - smoothstep(5.5, 11.0, (z - 40.0).abs());
        base_y -= 4.8 * bank_t;
    }

    // Elevated zone landmarks matching `fernbank_vehicles.rs`, `fernbank_sports.rs`, `fernbank_waterfall.rs`.
    // 1. WaterfallCliff upper gorge rim plateau (~36.0 m) around [142, -88].
    let wf_dx = x - WATERFALL_CLIFF_ORIGIN[0];
    let wf_dz = z - WATERFALL_CLIFF_ORIGIN[2];
    let wf_d = (wf_dx * wf_dx + wf_dz * wf_dz).sqrt();
    if wf_d < 22.0 && z <= -86.0 {
        let rim_t = 1.0 - smoothstep(14.0, 22.0, wf_d);
        base_y = base_y.max(5.0 + 31.0 * rim_t);
    }

    // 2. CitySampleHighway asphalt deck (~8.0 m).
    let hwy_d =
        ((x - CITY_HIGHWAY_ORIGIN[0]).powi(2) + (z - CITY_HIGHWAY_ORIGIN[2]).powi(2)).sqrt();
    if hwy_d < 78.0 {
        let t = 1.0 - smoothstep(58.0, 78.0, hwy_d);
        base_y = base_y + (8.0 - base_y) * t;
    }

    // 3. SkatePlaza deck (~6.0 m).
    if (-122.0..=-74.0).contains(&x) && (-144.0..=-108.0).contains(&z) {
        base_y = base_y.max(5.8);
    }

    // 4. XTrickyPeak alpine slope descending from [220, 95, 180].
    let xtr_dx = x - XTRICKY_PEAK_ORIGIN[0];
    let xtr_dz = z - XTRICKY_PEAK_ORIGIN[2];
    let dn_len = (0.24_f32 * 0.24 + 0.97 * 0.97).sqrt();
    let run = dot2(xtr_dx, xtr_dz, -0.24 / dn_len, -0.97 / dn_len);
    let lat = dot2(xtr_dx, xtr_dz, 0.97 / dn_len, -0.24 / dn_len);
    if (-20.0..=145.0).contains(&run) && lat.abs() <= 34.0 {
        let snow_y = XTRICKY_PEAK_ORIGIN[1] - run.max(-20.0) * 0.36
            + (run * 0.045).sin() * 1.4
            + (lat / 36.0).powi(2) * 3.8;
        let blend = 1.0 - smoothstep(22.0, 34.0, lat.abs());
        base_y = base_y + (snow_y - base_y) * blend;
    }

    base_y
}

#[inline]
fn xtricky_slope_height(x: f32, z: f32) -> f32 {
    let xtr_dx = x - XTRICKY_PEAK_ORIGIN[0];
    let xtr_dz = z - XTRICKY_PEAK_ORIGIN[2];
    let dn_len = (0.24_f32 * 0.24 + 0.97 * 0.97).sqrt();
    let run = dot2(xtr_dx, xtr_dz, -0.24 / dn_len, -0.97 / dn_len);
    let lat = dot2(xtr_dx, xtr_dz, 0.97 / dn_len, -0.24 / dn_len);
    XTRICKY_PEAK_ORIGIN[1] - run.max(-20.0) * 0.36
        + (run * 0.045).sin() * 1.4
        + (lat / 36.0).powi(2) * 3.8
}

#[inline]
fn clamp_into_world(pos: [f32; 3]) -> [f32; 3] {
    [
        pos[0].clamp(WORLD_BOUNDS_MIN[0] + 1.0, WORLD_BOUNDS_MAX[0] - 1.0),
        pos[1].clamp(WORLD_BOUNDS_MIN[1] + 0.5, WORLD_BOUNDS_MAX[1] - 1.0),
        pos[2].clamp(WORLD_BOUNDS_MIN[2] + 1.0, WORLD_BOUNDS_MAX[2] - 1.0),
    ]
}

// ============================================================================
// 4. Main Populator: FernbankWorldPopulation
// ============================================================================

struct PlacementCtx<F> {
    water_y: f32,
    rng: Rng64,
    terrain_fn: F,
    static_props: Vec<PlacedCookedProp>,
    occupied_land: Vec<([f32; 2], f32)>,
}

impl<F> PlacementCtx<F>
where
    F: FnMut(f32, f32) -> Option<f32>,
{
    fn sample_land(&mut self, x: f32, z: f32, override_y: Option<f32>) -> Option<f32> {
        if is_road_or_track_corridor(x, z) {
            return None;
        }
        if let Some(y_fixed) = override_y {
            return (y_fixed >= self.water_y + WATER_CLEARANCE_MARGIN_M).then_some(y_fixed);
        }
        let h = (self.terrain_fn)(x, z).filter(|v| v.is_finite())?;
        if h < self.water_y + WATER_CLEARANCE_MARGIN_M {
            return None;
        }
        let eps = 1.4;
        let hx = (self.terrain_fn)(x + eps, z)
            .filter(|v| v.is_finite())
            .unwrap_or(h);
        let hz = (self.terrain_fn)(x, z + eps)
            .filter(|v| v.is_finite())
            .unwrap_or(h);
        let slope = (((hx - h) / eps).powi(2) + ((hz - h) / eps).powi(2)).sqrt();
        if slope > 0.85 {
            return None;
        }
        Some(h)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_push_static(
        &mut self,
        x: f32,
        z: f32,
        min_sep_m: f32,
        override_y: Option<f32>,
        kind: CookedPropKind,
        zone: PopulationZone,
        yaw_rad: f32,
        pitch_rad: f32,
        roll_rad: f32,
        scale: f32,
        tint_rgb: Option<[f32; 3]>,
    ) -> bool {
        let Some(y) = self.sample_land(x, z, override_y) else {
            return false;
        };
        for &(prev_xz, prev_r) in &self.occupied_land {
            let req = min_sep_m.max(prev_r);
            if dist_xz_sq([x, z], prev_xz) < req * req {
                return false;
            }
        }
        self.occupied_land.push(([x, z], min_sep_m));
        self.static_props.push(PlacedCookedProp {
            kind,
            zone,
            category: kind.category(),
            position: clamp_into_world([x, y, z]),
            yaw_rad: wrap_angle_pi(yaw_rad),
            pitch_rad,
            roll_rad,
            scale: scale.clamp(0.35, 2.5),
            tint_rgb,
            is_dynamic: false,
        });
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_grove_patch(
        &mut self,
        zone: PopulationZone,
        x_min: f32,
        x_max: f32,
        z_min: f32,
        z_max: f32,
        tree_target: usize,
        understory_per_tree: usize,
        loose_flora_target: usize,
        override_y: Option<f32>,
    ) {
        const UNDERSTORY: [CookedPropKind; 3] = [
            CookedPropKind::CoastalFern,
            CookedPropKind::CoastalAnthurium,
            CookedPropKind::CoastalShrubSorrel,
        ];

        let mut placed_trees = 0usize;
        let mut attempts = 0usize;
        while placed_trees < tree_target && attempts < tree_target * 14 {
            attempts += 1;
            let tx = self.rng.range(x_min, x_max);
            let tz = self.rng.range(z_min, z_max);
            let tree_scale = self.rng.range(0.78, 1.32);
            let tree_tint = Some([
                self.rng.range(0.88, 1.06),
                self.rng.range(0.92, 1.08),
                self.rng.range(0.84, 1.02),
            ]);
            let tree_yaw = self.rng.yaw();
            let tree_pitch = self.rng.range(-0.04, 0.04);
            let tree_roll = self.rng.range(-0.04, 0.04);
            if self.try_push_static(
                tx,
                tz,
                3.4,
                override_y,
                CookedPropKind::CoastalPachiraTree,
                zone,
                tree_yaw,
                tree_pitch,
                tree_roll,
                tree_scale,
                tree_tint,
            ) {
                placed_trees += 1;
                for _ in 0..understory_per_tree {
                    let ang = self.rng.range(0.0, TAU);
                    let rad = self.rng.range(1.6, 4.4);
                    let fx = tx + ang.cos() * rad;
                    let fz = tz + ang.sin() * rad;
                    let kind = UNDERSTORY[self.rng.choose_index(UNDERSTORY.len())];
                    let f_scale = self.rng.range(0.72, 1.36);
                    let f_tint = Some([
                        self.rng.range(0.86, 1.08),
                        self.rng.range(0.90, 1.10),
                        self.rng.range(0.82, 1.04),
                    ]);
                    let fyaw = self.rng.yaw();
                    let fpitch = self.rng.range(-0.06, 0.06);
                    let froll = self.rng.range(-0.06, 0.06);
                    self.try_push_static(
                        fx, fz, 1.15, override_y, kind, zone, fyaw, fpitch, froll, f_scale, f_tint,
                    );
                }
            }
        }

        let mut placed_loose = 0usize;
        let mut loose_attempts = 0usize;
        while placed_loose < loose_flora_target && loose_attempts < loose_flora_target * 10 {
            loose_attempts += 1;
            let fx = self.rng.range(x_min, x_max);
            let fz = self.rng.range(z_min, z_max);
            let kind = UNDERSTORY[self.rng.choose_index(UNDERSTORY.len())];
            let f_scale = self.rng.range(0.70, 1.35);
            let fyaw = self.rng.yaw();
            let fpitch = self.rng.range(-0.05, 0.05);
            let froll = self.rng.range(-0.05, 0.05);
            if self.try_push_static(
                fx, fz, 1.25, override_y, kind, zone, fyaw, fpitch, froll, f_scale, None,
            ) {
                placed_loose += 1;
            }
        }
    }

    fn verify_deep_water(&mut self, x: f32, z: f32) -> bool {
        match (self.terrain_fn)(x, z) {
            Some(h) if h.is_finite() => h <= self.water_y - DEEP_WATER_MIN_DEPTH_M,
            _ => false,
        }
    }
}

/// Seeded GTA VI / Fernbank Island cooked prop, coastal flora, harbor life, aerial traffic,
/// zone landmark, and character crowd placement generator.
#[derive(Debug, Clone)]
pub struct FernbankWorldPopulation {
    seed: u64,
    water_surface_y: f32,
    static_props: Vec<PlacedCookedProp>,
    floating_anchors: Vec<FloatingPropSpec>,
    aerial_routes: Vec<AerialFlightSpec>,
    marine_swimmers: Vec<MarineSwimSpec>,
}

impl Default for FernbankWorldPopulation {
    fn default() -> Self {
        Self::generate(DEFAULT_POPULATION_SEED, DEFAULT_WATER_SURFACE_Y)
    }
}

impl FernbankWorldPopulation {
    /// Generate the complete Fernbank world population deterministically using the built-in
    /// analytical island topography (`default_island_height`).
    #[must_use]
    pub fn generate(seed: u64, water_surface_y: f32) -> Self {
        Self::generate_with_terrain(seed, water_surface_y, |x, z| {
            Some(default_island_height(x, z))
        })
    }

    /// Generate the complete Fernbank world population snapped to a live terrain height sampler
    /// (e.g. `Heightfield::sample` or `Ground::floor` in Wave 34).
    ///
    /// - Dry-land flora, landmarks, vehicles, and crowd characters are rejected if
    ///   `terrain < water_surface_y + WATER_CLEARANCE_MARGIN_M` or inside road/track corridors.
    /// - Anchored vessels, buoys, and floaties are placed only where seabed depth is at least
    ///   `DEEP_WATER_MIN_DEPTH_M` below `water_surface_y`.
    pub fn generate_with_terrain<F>(seed: u64, water_surface_y: f32, terrain_height_at: F) -> Self
    where
        F: FnMut(f32, f32) -> Option<f32>,
    {
        let water_y = sanitize_finite(water_surface_y, DEFAULT_WATER_SURFACE_Y);
        let mut ctx = PlacementCtx {
            water_y,
            rng: Rng64::new(seed),
            terrain_fn: terrain_height_at,
            static_props: Vec::with_capacity(384),
            occupied_land: Vec::with_capacity(384),
        };

        // --------------------------------------------------------------------
        // A. Zone Landmarks, Character Crowd, Parked Vehicles & Armory First
        //    (placed before tree scatter so foliage frames paths & people cleanly)
        // --------------------------------------------------------------------
        let out_len = (0.58_f32 * 0.58 + 0.8146 * 0.8146).sqrt();
        let ox = 0.58 / out_len;
        let oz = 0.8146 / out_len;
        let rx = -oz;
        let rz = ox;

        let dn_len = (0.24_f32 * 0.24 + 0.97 * 0.97).sqrt();
        let dnx = -0.24 / dn_len;
        let dnz = -0.97 / dn_len;
        let ltx = -dnz;
        let ltz = dnx;

        let skate_spots = [
            (
                [-109.6, 6.0, -128.0],
                CookedPropKind::Skate3CarbonSkateboard,
                0.42,
                0.0,
                0.0,
            ),
            (
                [-110.2, 6.0, -126.2],
                CookedPropKind::Skate3Longboard,
                -0.25,
                0.18,
                0.0,
            ),
            (
                [-80.2, 6.0, -129.5],
                CookedPropKind::Skate3CarbonSkateboard,
                1.10,
                0.0,
                0.0,
            ),
            (
                [-79.8, 6.0, -124.0],
                CookedPropKind::Skate3Longboard,
                -0.85,
                0.0,
                0.0,
            ),
            (
                [-109.5, 6.0, -135.5],
                CookedPropKind::Skate3CarbonSkateboard,
                2.05,
                0.0,
                0.15,
            ),
            (
                [-80.4, 6.0, -136.0],
                CookedPropKind::Skate3Longboard,
                -2.10,
                0.0,
                0.0,
            ),
        ];
        for (pos, kind, yaw, pitch, roll) in skate_spots {
            ctx.try_push_static(
                pos[0],
                pos[2],
                0.9,
                Some(pos[1]),
                kind,
                PopulationZone::SkatePlaza,
                yaw,
                pitch,
                roll,
                1.0,
                None,
            );
        }

        for (idx, (run, lat, yaw)) in [
            (3.5_f32, -14.2_f32, 0.30_f32),
            (5.2, -14.8, 0.25),
            (4.0, 14.2, -0.30),
            (5.8, 15.0, -0.22),
            (12.0, -15.5, 0.45),
        ]
        .iter()
        .enumerate()
        {
            let px = XTRICKY_PEAK_ORIGIN[0] + dnx * run + ltx * lat;
            let pz = XTRICKY_PEAK_ORIGIN[2] + dnz * run + ltz * lat;
            let py = xtricky_slope_height(px, pz) + 0.06;
            let tint = match idx % 3 {
                0 => Some([0.96, 0.34, 0.22]),
                1 => Some([0.20, 0.78, 0.96]),
                _ => Some([0.98, 0.80, 0.20]),
            };
            ctx.try_push_static(
                px,
                pz,
                0.9,
                Some(py),
                CookedPropKind::XTrickySnowboard,
                PopulationZone::XTrickyPeak,
                *yaw,
                FRAC_PI_2 - 0.14,
                0.0,
                1.0,
                tint,
            );
        }

        for &(sx, sz, yaw) in &[
            (226.0_f32, -32.0_f32, -0.4_f32),
            (226.8, -29.8, -0.2),
            (224.5, 24.0, 0.5),
            (225.2, 26.2, 0.3),
            (-16.0, -178.0, 0.8),
            (-13.8, -179.2, 0.65),
            (42.0, -206.0, -0.9),
            (44.2, -205.5, -0.7),
        ] {
            ctx.try_push_static(
                sx,
                sz,
                1.0,
                None,
                CookedPropKind::SimpleSurfboard,
                PopulationZone::CoastalBay,
                yaw,
                0.16,
                0.0,
                1.0,
                None,
            );
        }

        let crowd_placements: &[(CookedPropKind, PopulationZone, f32, f32, f32, Option<f32>)] = &[
            (
                CookedPropKind::SwimmerRigged,
                PopulationZone::CoastalBay,
                224.0,
                -30.5,
                -1.4,
                None,
            ),
            (
                CookedPropKind::SwimmerRigged,
                PopulationZone::CoastalBay,
                222.5,
                25.0,
                -1.6,
                None,
            ),
            (
                CookedPropKind::HawaiianShirtManRig,
                PopulationZone::CoastalBay,
                219.0,
                -22.0,
                1.2,
                None,
            ),
            (
                CookedPropKind::CasualWomanRigged,
                PopulationZone::CoastalBay,
                218.2,
                -20.5,
                -1.8,
                None,
            ),
            (
                CookedPropKind::DvaWaveracer,
                PopulationZone::CoastalBay,
                218.5,
                -16.0,
                -0.6,
                None,
            ),
            (
                CookedPropKind::SwimmerRigged,
                PopulationZone::CoastalBay,
                -14.5,
                -177.0,
                2.8,
                None,
            ),
            (
                CookedPropKind::SwimmerRigged,
                PopulationZone::CoastalBay,
                43.0,
                -204.5,
                3.0,
                None,
            ),
            (
                CookedPropKind::HawaiianShirtManRig,
                PopulationZone::CoastalBay,
                32.0,
                -196.0,
                0.4,
                None,
            ),
            (
                CookedPropKind::RetroRunnerRigged,
                PopulationZone::CoastalBay,
                10.0,
                -175.0,
                -1.1,
                None,
            ),
            (
                CookedPropKind::HawaiianShirtManRig,
                PopulationZone::CoastalBay,
                -16.0,
                8.0,
                0.8,
                None,
            ),
            (
                CookedPropKind::CasualWomanRigged,
                PopulationZone::CoastalBay,
                18.0,
                -8.0,
                -0.5,
                None,
            ),
            (
                CookedPropKind::AthleticManRigged,
                PopulationZone::CoastalBay,
                -32.0,
                24.0,
                1.5,
                None,
            ),
            (
                CookedPropKind::TraditionalRobedRigged,
                PopulationZone::CoastalBay,
                -59.5,
                134.0,
                1.4,
                None,
            ),
            (
                CookedPropKind::CasualWomanRigged,
                PopulationZone::CoastalBay,
                -34.0,
                146.0,
                -1.2,
                None,
            ),
            (
                CookedPropKind::HawaiianShirtManRig,
                PopulationZone::CoastalBay,
                -42.0,
                162.0,
                0.2,
                None,
            ),
            (
                CookedPropKind::TraditionalRobedRigged,
                PopulationZone::WaterfallCliff,
                WATERFALL_CLIFF_ORIGIN[0] + rx * 12.2 + ox * (-9.5),
                WATERFALL_CLIFF_ORIGIN[2] + rz * 12.2 + oz * (-9.5),
                2.8,
                Some(36.0),
            ),
            (
                CookedPropKind::CasualWomanRigged,
                PopulationZone::WaterfallCliff,
                WATERFALL_CLIFF_ORIGIN[0] + rx * (-7.2) + ox * (-12.0),
                WATERFALL_CLIFF_ORIGIN[2] + rz * (-7.2) + oz * (-12.0),
                -2.6,
                Some(36.0),
            ),
            (
                CookedPropKind::AndreasXirtus,
                PopulationZone::SkatePlaza,
                -109.8,
                -124.0,
                1.5,
                Some(6.0),
            ),
            (
                CookedPropKind::AndreasGraphene,
                PopulationZone::SkatePlaza,
                -80.2,
                -127.0,
                -1.5,
                Some(6.0),
            ),
            (
                CookedPropKind::IanCrossland,
                PopulationZone::SkatePlaza,
                -109.5,
                -132.5,
                1.3,
                Some(6.0),
            ),
            (
                CookedPropKind::RetroRunnerRigged,
                PopulationZone::SkatePlaza,
                -80.4,
                -121.5,
                -1.7,
                Some(6.0),
            ),
            (
                CookedPropKind::AndreasXirtus,
                PopulationZone::CitySampleHighway,
                -143.5,
                102.0,
                -1.5,
                None,
            ),
            (
                CookedPropKind::AthleticManRigged,
                PopulationZone::CitySampleHighway,
                -176.5,
                104.0,
                1.5,
                None,
            ),
            (
                CookedPropKind::DvaWaveracer,
                PopulationZone::XTrickyPeak,
                XTRICKY_PEAK_ORIGIN[0] + dnx * 4.5 + ltx * (-17.2),
                XTRICKY_PEAK_ORIGIN[2] + dnz * 4.5 + ltz * (-17.2),
                -2.2,
                Some(xtricky_slope_height(
                    XTRICKY_PEAK_ORIGIN[0] + dnx * 4.5 + ltx * (-17.2),
                    XTRICKY_PEAK_ORIGIN[2] + dnz * 4.5 + ltz * (-17.2),
                )),
            ),
            (
                CookedPropKind::AthleticManRigged,
                PopulationZone::XTrickyPeak,
                XTRICKY_PEAK_ORIGIN[0] + dnx * 6.5 + ltx * 15.8,
                XTRICKY_PEAK_ORIGIN[2] + dnz * 6.5 + ltz * 15.8,
                2.4,
                Some(xtricky_slope_height(
                    XTRICKY_PEAK_ORIGIN[0] + dnx * 6.5 + ltx * 15.8,
                    XTRICKY_PEAK_ORIGIN[2] + dnz * 6.5 + ltz * 15.8,
                )),
            ),
            (
                CookedPropKind::RetroRunnerRigged,
                PopulationZone::XTrickyPeak,
                XTRICKY_PEAK_ORIGIN[0] + dnx * 9.0 + ltx * 16.5,
                XTRICKY_PEAK_ORIGIN[2] + dnz * 9.0 + ltz * 16.5,
                2.1,
                Some(xtricky_slope_height(
                    XTRICKY_PEAK_ORIGIN[0] + dnx * 9.0 + ltx * 16.5,
                    XTRICKY_PEAK_ORIGIN[2] + dnz * 9.0 + ltz * 16.5,
                )),
            ),
        ];

        for &(kind, zone, cx, cz, yaw, ov_y) in crowd_placements {
            ctx.try_push_static(cx, cz, 1.0, ov_y, kind, zone, yaw, 0.0, 0.0, 1.0, None);
        }

        let parked_vehicles: &[(CookedPropKind, PopulationZone, f32, f32, f32)] = &[
            (
                CookedPropKind::CityDodgeChallenger,
                PopulationZone::CitySampleHighway,
                -142.0,
                96.0,
                0.08,
            ),
            (
                CookedPropKind::CityBmw1m,
                PopulationZone::CitySampleHighway,
                -142.0,
                118.0,
                -0.05,
            ),
            (
                CookedPropKind::CityFutureMotorbike,
                PopulationZone::CitySampleHighway,
                -177.5,
                96.0,
                0.25,
            ),
            (
                CookedPropKind::CityFutureMotorbike,
                PopulationZone::CitySampleHighway,
                -177.5,
                100.0,
                0.15,
            ),
            (
                CookedPropKind::CityGuntruck,
                PopulationZone::VoyagerArena,
                123.5,
                -62.0,
                FRAC_PI_4,
            ),
            (
                CookedPropKind::CityGuntruck,
                PopulationZone::VoyagerArena,
                158.5,
                -54.0,
                -FRAC_PI_4,
            ),
            (
                CookedPropKind::CityBmw1m,
                PopulationZone::SkatePlaza,
                -114.0,
                -112.0,
                0.65,
            ),
            (
                CookedPropKind::CityFutureMotorbike,
                PopulationZone::SkatePlaza,
                -75.5,
                -124.0,
                -0.55,
            ),
        ];
        for &(kind, zone, vx, vz, yaw) in parked_vehicles {
            ctx.try_push_static(vx, vz, 3.2, None, kind, zone, yaw, 0.0, 0.0, 1.0, None);
        }

        // Voyager Arena side armory racks (south of Waterfall gorge, flanking the proving ground!).
        let armory_props: &[(CookedPropKind, f32, f32, f32)] = &[
            (CookedPropKind::VoyagerUrgiCarbine, 126.5, -74.0, FRAC_PI_2),
            (CookedPropKind::VoyagerSniperRifle, 126.5, -71.5, FRAC_PI_2),
            (
                CookedPropKind::VoyagerBenelliShotgun,
                126.5,
                -69.0,
                FRAC_PI_2,
            ),
            (CookedPropKind::VoyagerMp7Smg, 126.5, -66.5, FRAC_PI_2),
            (
                CookedPropKind::VoyagerPaintballCarbine,
                155.5,
                -62.0,
                -FRAC_PI_2,
            ),
            (
                CookedPropKind::VoyagerRpg7Launcher,
                155.5,
                -59.5,
                -FRAC_PI_2,
            ),
            (CookedPropKind::VoyagerProximityMine, 155.5, -57.0, 0.0),
        ];
        for &(kind, ax, az, yaw) in armory_props {
            ctx.try_push_static(
                ax,
                az,
                0.8,
                Some(VOYAGER_ARENA_ORIGIN[1] + 0.85),
                kind,
                PopulationZone::VoyagerArena,
                yaw,
                0.0,
                0.0,
                1.0,
                None,
            );
        }

        // --------------------------------------------------------------------
        // B. Coastal Bay & Beach Dunes + Riverbanks + Village + Gorge Rim Flora
        // --------------------------------------------------------------------
        let flora_understory = [
            CookedPropKind::CoastalFern,
            CookedPropKind::CoastalAnthurium,
            CookedPropKind::CoastalShrubSorrel,
        ];

        // 1. East Beach Dunes & Coastal Bay Headland.
        ctx.scatter_grove_patch(
            PopulationZone::CoastalBay,
            198.0,
            228.0,
            -95.0,
            85.0,
            18,
            3,
            24,
            None,
        );
        // 2. North-West Shoreline Dunes & Harbor Promenade.
        ctx.scatter_grove_patch(
            PopulationZone::CoastalBay,
            -65.0,
            70.0,
            -188.0,
            -140.0,
            14,
            3,
            22,
            None,
        );
        // 3. Central Bay Headland & Village River North/South Banks.
        ctx.scatter_grove_patch(
            PopulationZone::CoastalBay,
            -105.0,
            35.0,
            15.0,
            27.5,
            10,
            3,
            20,
            None,
        );
        ctx.scatter_grove_patch(
            PopulationZone::CoastalBay,
            -105.0,
            35.0,
            52.5,
            68.0,
            10,
            3,
            20,
            None,
        );
        // Framing around CoastalBay overlook ridge (strictly outside 12m spawn clear zone).
        ctx.scatter_grove_patch(
            PopulationZone::CoastalBay,
            -48.0,
            48.0,
            -56.0,
            -12.0,
            8,
            3,
            16,
            None,
        );
        // 4. Village Sanctuary & Path Borders (`LI_HyperVillage_Example` at [-46.8, 135.1]).
        ctx.scatter_grove_patch(
            PopulationZone::CoastalBay,
            -84.0,
            24.0,
            106.0,
            167.0,
            10,
            3,
            22,
            None,
        );

        // 5. Waterfall Cliff Gorge Rim (upper basalt flanks at y ~36.0m + lower plunge pool shore).
        for side in [-1.0_f32, 1.0_f32] {
            for i in 0..16 {
                let u = if side < 0.0 {
                    ctx.rng.range(-13.5, -6.5)
                } else {
                    ctx.rng.range(11.6, 17.5)
                };
                let w = ctx.rng.range(-23.0, -2.5);
                let gx = WATERFALL_CLIFF_ORIGIN[0] + rx * u + ox * w;
                let gz = WATERFALL_CLIFF_ORIGIN[2] + rz * u + oz * w;
                let kind = if i % 5 == 0 {
                    CookedPropKind::CoastalPachiraTree
                } else {
                    flora_understory[ctx.rng.choose_index(flora_understory.len())]
                };
                let rim_y = 35.75 + ctx.rng.range(-0.25, 0.45);
                let gyaw = ctx.rng.yaw();
                let gscale = ctx.rng.range(0.75, 1.20);
                let sep = if kind == CookedPropKind::CoastalPachiraTree {
                    3.2
                } else {
                    1.1
                };
                ctx.try_push_static(
                    gx,
                    gz,
                    sep,
                    Some(rim_y),
                    kind,
                    PopulationZone::WaterfallCliff,
                    gyaw,
                    0.0,
                    0.0,
                    gscale,
                    None,
                );
            }
        }
        // Lower plunge pool volcanic boulder shore (`158..182, -98..-58`).
        ctx.scatter_grove_patch(
            PopulationZone::WaterfallCliff,
            158.0,
            182.0,
            -98.0,
            -58.0,
            5,
            3,
            14,
            None,
        );

        // 6. Voyager Arena Perimeter Scrub (outside firing lane `[129..153.5, -96.5..-32]`).
        ctx.scatter_grove_patch(
            PopulationZone::VoyagerArena,
            116.0,
            128.0,
            -94.0,
            -38.0,
            4,
            2,
            10,
            None,
        );
        ctx.scatter_grove_patch(
            PopulationZone::VoyagerArena,
            154.5,
            168.0,
            -94.0,
            -38.0,
            4,
            2,
            10,
            None,
        );

        // 7. CitySampleHighway Roadside Palm Avenue & Coastal Scrub (strictly off asphalt!).
        ctx.scatter_grove_patch(
            PopulationZone::CitySampleHighway,
            -194.0,
            -176.0,
            78.0,
            165.0,
            8,
            2,
            12,
            None,
        );
        ctx.scatter_grove_patch(
            PopulationZone::CitySampleHighway,
            -143.0,
            -126.0,
            78.0,
            165.0,
            8,
            2,
            12,
            None,
        );

        // 8. SkatePlaza Boardwalk Palms & Shrubs (around concrete plaza edges).
        ctx.scatter_grove_patch(
            PopulationZone::SkatePlaza,
            -120.0,
            -110.0,
            -136.0,
            -108.0,
            4,
            2,
            8,
            None,
        );
        ctx.scatter_grove_patch(
            PopulationZone::SkatePlaza,
            -80.0,
            -68.0,
            -148.0,
            -112.0,
            4,
            2,
            8,
            None,
        );

        // 9. XTrickyPeak Lower Alpine Timberline Flanks (outside main downhill ski lane).
        for _ in 0..16 {
            let run = ctx.rng.range(18.0, 145.0);
            let side = if ctx.rng.next_f32() < 0.5 { -1.0 } else { 1.0 };
            let lat = side * ctx.rng.range(15.5, 32.0);
            let px = XTRICKY_PEAK_ORIGIN[0] + dnx * run + ltx * lat;
            let pz = XTRICKY_PEAK_ORIGIN[2] + dnz * run + ltz * lat;
            let py = xtricky_slope_height(px, pz);
            let kind = if ctx.rng.next_f32() < 0.55 {
                CookedPropKind::CoastalPachiraTree
            } else {
                CookedPropKind::CoastalShrubSorrel
            };
            let yaw = ctx.rng.yaw();
            let scale = ctx.rng.range(0.75, 1.15);
            ctx.try_push_static(
                px,
                pz,
                3.2,
                Some(py),
                kind,
                PopulationZone::XTrickyPeak,
                yaw,
                0.0,
                0.0,
                scale,
                Some([0.82, 0.92, 1.00]),
            );
        }

        // --------------------------------------------------------------------
        // E. Harbor, Lagoon & Marine Life (Dynamic Buoyant + Cruising Marine)
        // --------------------------------------------------------------------
        let mut floating_anchors: Vec<FloatingPropSpec> = Vec::with_capacity(32);

        let water_candidates: &[(
            CookedPropKind,
            PopulationZone,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        )] = &[
            (
                CookedPropKind::CoastalYacht,
                PopulationZone::SkatePlaza,
                -118.0,
                -184.0,
                0.65,
                1.0,
                0.18,
                0.82,
                0.028,
                0.35,
            ),
            (
                CookedPropKind::CoastalYacht,
                PopulationZone::CoastalBay,
                -82.0,
                -206.0,
                -0.45,
                0.92,
                0.16,
                0.88,
                0.026,
                0.30,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::SkatePlaza,
                -135.0,
                -175.0,
                0.0,
                1.0,
                0.11,
                1.42,
                0.085,
                0.18,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::SkatePlaza,
                -105.0,
                -172.0,
                0.4,
                1.0,
                0.12,
                1.48,
                0.085,
                0.18,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::CoastalBay,
                -76.0,
                -188.0,
                0.9,
                1.0,
                0.11,
                1.38,
                0.080,
                0.18,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::CoastalBay,
                -96.0,
                -212.0,
                1.2,
                1.0,
                0.12,
                1.45,
                0.085,
                0.18,
            ),
            (
                CookedPropKind::FlamingoFloatie,
                PopulationZone::SkatePlaza,
                -124.0,
                -168.0,
                0.7,
                1.0,
                0.09,
                1.85,
                0.10,
                0.55,
            ),
            (
                CookedPropKind::DuckFloatie,
                PopulationZone::SkatePlaza,
                -116.0,
                -166.0,
                -1.1,
                1.0,
                0.09,
                1.95,
                0.11,
                0.60,
            ),
            (
                CookedPropKind::SharkFloatie,
                PopulationZone::CoastalBay,
                -72.0,
                -174.0,
                2.2,
                1.0,
                0.10,
                1.78,
                0.10,
                0.65,
            ),
            (
                CookedPropKind::CoastalYacht,
                PopulationZone::CoastalBay,
                256.0,
                -24.0,
                -1.35,
                1.05,
                0.19,
                0.80,
                0.030,
                0.40,
            ),
            (
                CookedPropKind::CoastalYacht,
                PopulationZone::CoastalBay,
                262.0,
                48.0,
                1.15,
                0.96,
                0.18,
                0.84,
                0.028,
                0.35,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::CoastalBay,
                248.0,
                -64.0,
                0.2,
                1.0,
                0.12,
                1.40,
                0.085,
                0.20,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::CoastalBay,
                248.0,
                -10.0,
                0.7,
                1.0,
                0.12,
                1.44,
                0.085,
                0.20,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::CoastalBay,
                250.0,
                32.0,
                1.4,
                1.0,
                0.12,
                1.50,
                0.090,
                0.20,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::CoastalBay,
                252.0,
                78.0,
                2.1,
                1.0,
                0.12,
                1.36,
                0.085,
                0.20,
            ),
            (
                CookedPropKind::FlamingoFloatie,
                PopulationZone::CoastalBay,
                244.0,
                -34.0,
                -0.6,
                1.0,
                0.09,
                1.88,
                0.11,
                0.55,
            ),
            (
                CookedPropKind::FlamingoFloatie,
                PopulationZone::CoastalBay,
                246.0,
                22.0,
                1.2,
                1.0,
                0.09,
                1.82,
                0.10,
                0.60,
            ),
            (
                CookedPropKind::DuckFloatie,
                PopulationZone::CoastalBay,
                245.0,
                -26.0,
                0.9,
                1.0,
                0.09,
                1.92,
                0.11,
                0.55,
            ),
            (
                CookedPropKind::DuckFloatie,
                PopulationZone::CoastalBay,
                245.0,
                29.0,
                -2.1,
                1.0,
                0.09,
                1.90,
                0.11,
                0.55,
            ),
            (
                CookedPropKind::SharkFloatie,
                PopulationZone::CoastalBay,
                248.0,
                5.0,
                0.3,
                1.0,
                0.10,
                1.75,
                0.10,
                0.65,
            ),
            (
                CookedPropKind::CoastalYacht,
                PopulationZone::WaterfallCliff,
                212.0,
                -214.0,
                2.35,
                1.0,
                0.18,
                0.83,
                0.028,
                0.35,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::WaterfallCliff,
                192.0,
                -218.0,
                0.5,
                1.0,
                0.11,
                1.44,
                0.085,
                0.18,
            ),
            (
                CookedPropKind::FlamingoFloatie,
                PopulationZone::WaterfallCliff,
                224.0,
                -196.0,
                -1.4,
                1.0,
                0.09,
                1.86,
                0.10,
                0.50,
            ),
            (
                CookedPropKind::CoastalYacht,
                PopulationZone::CitySampleHighway,
                -184.0,
                214.0,
                -0.75,
                0.98,
                0.18,
                0.85,
                0.028,
                0.35,
            ),
            (
                CookedPropKind::Buoy,
                PopulationZone::CitySampleHighway,
                -162.0,
                206.0,
                1.1,
                1.0,
                0.12,
                1.42,
                0.085,
                0.18,
            ),
            (
                CookedPropKind::DuckFloatie,
                PopulationZone::CitySampleHighway,
                -152.0,
                202.0,
                0.4,
                1.0,
                0.09,
                1.92,
                0.10,
                0.50,
            ),
            (
                CookedPropKind::SharkFloatie,
                PopulationZone::CitySampleHighway,
                -172.0,
                204.0,
                -0.8,
                1.0,
                0.10,
                1.76,
                0.10,
                0.60,
            ),
        ];

        for (idx, &(kind, zone, wx, wz, yaw, scale, amp, freq, tilt, drift)) in
            water_candidates.iter().enumerate()
        {
            let jx = wx + ctx.rng.range(-1.4, 1.4);
            let jz = wz + ctx.rng.range(-1.4, 1.4);
            let (fx, fz) = if ctx.verify_deep_water(jx, jz) {
                (jx, jz)
            } else if ctx.verify_deep_water(wx, wz) {
                (wx, wz)
            } else {
                continue;
            };
            floating_anchors.push(FloatingPropSpec {
                kind,
                zone,
                anchor_xz: [fx, fz],
                water_surface_y: water_y,
                base_yaw_rad: yaw + ctx.rng.range(-0.12, 0.12),
                scale,
                phase_rad: idx as f32 * 0.93 + ctx.rng.range(0.0, 0.8),
                bob_amplitude_m: amp,
                bob_freq_rad_s: freq,
                tilt_amplitude_rad: tilt,
                drift_radius_m: drift,
                tint_rgb: None,
            });
        }

        let marine_candidates: &[(
            CookedPropKind,
            PopulationZone,
            [f32; 2],
            f32,
            [f32; 2],
            f32,
            f32,
        )] = &[
            (
                CookedPropKind::SeaTurtle,
                PopulationZone::SkatePlaza,
                [-120.0, -190.0],
                0.85,
                [22.0, 14.0],
                0.14,
                1.0,
            ),
            (
                CookedPropKind::SeaTurtle,
                PopulationZone::CoastalBay,
                [252.0, 18.0],
                0.90,
                [10.0, 24.0],
                -0.12,
                1.0,
            ),
            (
                CookedPropKind::GreatHammerheadShark,
                PopulationZone::CoastalBay,
                [256.0, -52.0],
                1.75,
                [12.0, 28.0],
                0.16,
                1.0,
            ),
            (
                CookedPropKind::HammerheadRigged,
                PopulationZone::SkatePlaza,
                [-102.0, -208.0],
                1.60,
                [26.0, 16.0],
                -0.15,
                1.0,
            ),
            (
                CookedPropKind::RealisticShark,
                PopulationZone::CitySampleHighway,
                [-182.0, 222.0],
                2.10,
                [22.0, 14.0],
                0.14,
                1.0,
            ),
        ];
        let mut marine_swimmers = Vec::with_capacity(marine_candidates.len());
        for (idx, &(kind, zone, center, depth, radii, speed, scale)) in
            marine_candidates.iter().enumerate()
        {
            if ctx.verify_deep_water(center[0], center[1]) {
                marine_swimmers.push(MarineSwimSpec {
                    kind,
                    zone,
                    center_xz: center,
                    water_surface_y: water_y,
                    cruise_depth_m: depth,
                    radii_xz: radii,
                    angular_speed_rad_s: speed,
                    phase_rad: idx as f32 * 1.25 + ctx.rng.range(0.0, 0.5),
                    scale,
                });
            }
        }

        // --------------------------------------------------------------------
        // F. Ambient Aerial Traffic (Heli Patrols, F-15 Flyby & Nighthawk Drones)
        // --------------------------------------------------------------------
        let aerial_routes = vec![
            AerialFlightSpec {
                kind: CookedPropKind::CoastalHeliGriffon,
                pattern: AerialFlightPattern::HeliPatrol,
                zone: PopulationZone::CoastalBay,
                center: [-45.0, 62.0, -15.0],
                radius_x_m: 165.0,
                radius_z_m: 145.0,
                altitude_wave_m: 7.5,
                speed_param: 0.165,
                phase_rad: 0.35 + ctx.rng.range(-0.1, 0.1),
                scale: 1.0,
                tint_rgb: None,
            },
            AerialFlightSpec {
                kind: CookedPropKind::CoastalHeliGriffon,
                pattern: AerialFlightPattern::HeliPatrol,
                zone: PopulationZone::XTrickyPeak,
                center: [165.0, 124.0, 45.0],
                radius_x_m: 95.0,
                radius_z_m: 135.0,
                altitude_wave_m: 6.0,
                speed_param: -0.145,
                phase_rad: 2.20 + ctx.rng.range(-0.1, 0.1),
                scale: 1.0,
                tint_rgb: Some([0.85, 0.92, 0.98]),
            },
            AerialFlightSpec {
                kind: CookedPropKind::CoastalJetF15,
                pattern: AerialFlightPattern::JetFlyby,
                zone: PopulationZone::CitySampleHighway,
                center: [10.0, 198.0, 5.0],
                radius_x_m: 310.0,
                radius_z_m: 85.0,
                altitude_wave_m: 14.0,
                speed_param: 108.0,
                phase_rad: 0.15,
                scale: 1.0,
                tint_rgb: None,
            },
            AerialFlightSpec {
                kind: CookedPropKind::CoastalJetF15,
                pattern: AerialFlightPattern::JetFlyby,
                zone: PopulationZone::CoastalBay,
                center: [24.0, 204.0, 19.0],
                radius_x_m: 310.0,
                radius_z_m: 85.0,
                altitude_wave_m: 14.0,
                speed_param: 108.0,
                phase_rad: 0.04,
                scale: 1.0,
                tint_rgb: Some([0.86, 0.90, 0.95]),
            },
            AerialFlightSpec {
                kind: CookedPropKind::VoyagerNighthawkDrone,
                pattern: AerialFlightPattern::DroneOrbit,
                zone: PopulationZone::VoyagerArena,
                center: [142.0, 34.0, -64.0],
                radius_x_m: 26.0,
                radius_z_m: 22.0,
                altitude_wave_m: 2.5,
                speed_param: 0.42,
                phase_rad: 1.1,
                scale: 1.0,
                tint_rgb: None,
            },
        ];

        Self {
            seed,
            water_surface_y: water_y,
            static_props: ctx.static_props,
            floating_anchors,
            aerial_routes,
            marine_swimmers,
        }
    }

    /// Deterministic seed used to generate this population.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Configured ocean surface altitude in meters.
    #[inline]
    #[must_use]
    pub const fn water_surface_y(&self) -> f32 {
        self.water_surface_y
    }

    /// Cache-friendly slice of all static world placements (upload once to GPU cache).
    #[inline]
    #[must_use]
    pub fn static_props(&self) -> &[PlacedCookedProp] {
        &self.static_props
    }

    /// Evaluate all animated dynamic placements (bobbing vessels/buoys/floaties, circling
    /// helicopters, supersonic jet flyby, marine wildlife) at simulation time `time_s`.
    #[must_use]
    pub fn dynamic_props(&self, time_s: f32) -> Vec<PlacedCookedProp> {
        let total =
            self.floating_anchors.len() + self.aerial_routes.len() + self.marine_swimmers.len();
        let mut out = Vec::with_capacity(total);
        self.dynamic_props_into(time_s, &mut out);
        out
    }

    /// Zero-reallocation variant of [`Self::dynamic_props`] that clears `out` and appends all
    /// animated placements at `time_s`.
    pub fn dynamic_props_into(&self, time_s: f32, out: &mut Vec<PlacedCookedProp>) {
        out.clear();
        let t = sanitize_finite(time_s, 0.0);
        for f in &self.floating_anchors {
            out.push(f.sample_at(t));
        }
        for a in &self.aerial_routes {
            out.push(a.sample_at(t));
        }
        for m in &self.marine_swimmers {
            out.push(m.sample_at(t));
        }
    }

    /// Read-only access to floating anchor specs (`CoastalYacht`, `Buoy`, `Floaties`).
    #[inline]
    #[must_use]
    pub fn floating_anchors(&self) -> &[FloatingPropSpec] {
        &self.floating_anchors
    }

    /// Read-only access to ambient aerial flight routes (`CoastalHeliGriffon`, `CoastalJetF15`).
    #[inline]
    #[must_use]
    pub fn aerial_routes(&self) -> &[AerialFlightSpec] {
        &self.aerial_routes
    }

    /// Read-only access to cruising marine wildlife patrol routes.
    #[inline]
    #[must_use]
    pub fn marine_swimmers(&self) -> &[MarineSwimSpec] {
        &self.marine_swimmers
    }

    /// Iterate over all static placements belonging to `zone`.
    pub fn static_props_in_zone(
        &self,
        zone: PopulationZone,
    ) -> impl Iterator<Item = &PlacedCookedProp> {
        self.static_props.iter().filter(move |p| p.zone == zone)
    }

    /// Iterate over all static placements matching `category`.
    pub fn static_props_in_category(
        &self,
        category: PopulationCategory,
    ) -> impl Iterator<Item = &PlacedCookedProp> {
        self.static_props
            .iter()
            .filter(move |p| p.category == category)
    }

    /// Compute detailed placement counts across categories, zones, and unique `.fpa` kinds.
    #[must_use]
    pub fn counts(&self) -> PopulationSummary {
        let mut summary = PopulationSummary {
            total_static: self.static_props.len(),
            total_dynamic: self.floating_anchors.len()
                + self.aerial_routes.len()
                + self.marine_swimmers.len(),
            floating_count: self.floating_anchors.len(),
            marine_swimmer_count: self.marine_swimmers.len(),
            aerial_count: self.aerial_routes.len(),
            ..PopulationSummary::default()
        };

        let mut seen = [false; CookedPropKind::ALL.len()];
        let mut mark_kind = |k: CookedPropKind| {
            for (idx, &candidate) in CookedPropKind::ALL.iter().enumerate() {
                if candidate == k {
                    seen[idx] = true;
                    break;
                }
            }
        };

        for p in &self.static_props {
            mark_kind(p.kind);
            summary.by_zone[p.zone.index()] += 1;
            match p.category {
                PopulationCategory::CoastalFlora => summary.flora_count += 1,
                PopulationCategory::ZoneLandmark => summary.landmark_count += 1,
                PopulationCategory::CharacterCrowd => summary.crowd_count += 1,
                PopulationCategory::ParkedVehicle => summary.vehicle_count += 1,
                PopulationCategory::TacticalArmory => summary.armory_count += 1,
                PopulationCategory::HarborAndLagoon | PopulationCategory::AerialTraffic => {}
            }
        }
        for f in &self.floating_anchors {
            mark_kind(f.kind);
            summary.by_zone[f.zone.index()] += 1;
        }
        for a in &self.aerial_routes {
            mark_kind(a.kind);
            summary.by_zone[a.zone.index()] += 1;
        }
        for m in &self.marine_swimmers {
            mark_kind(m.kind);
            summary.by_zone[m.zone.index()] += 1;
        }

        summary.distinct_kinds_used = seen.iter().filter(|&&b| b).count();
        summary
    }
}

// ============================================================================
// 5. Comprehensive Pure-Std Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_generation_matches_same_seed_and_varies_across_seeds() {
        let a = FernbankWorldPopulation::generate(DEFAULT_POPULATION_SEED, 0.0);
        let b = FernbankWorldPopulation::generate(DEFAULT_POPULATION_SEED, 0.0);
        let c = FernbankWorldPopulation::generate(DEFAULT_POPULATION_SEED ^ 0x1234_5678, 0.0);

        assert_eq!(a.static_props().len(), b.static_props().len());
        assert_eq!(a.static_props(), b.static_props());
        assert_eq!(a.dynamic_props(12.5), b.dynamic_props(12.5));

        assert!(a.static_props().len() >= 150);
        assert_ne!(a.static_props(), c.static_props());
    }

    #[test]
    fn zero_nans_and_valid_world_bounds_across_all_six_zones() {
        let pop = FernbankWorldPopulation::generate(DEFAULT_POPULATION_SEED, -0.08);
        let summary = pop.counts();

        for (zone_idx, &count) in summary.by_zone.iter().enumerate() {
            assert!(
                count > 0,
                "zone {} ({}) must contain placed props",
                zone_idx,
                PopulationZone::ALL[zone_idx].name()
            );
        }

        let check_prop = |p: &PlacedCookedProp, label: &str| {
            assert!(p.is_finite(), "{label} has non-finite transform: {p:?}");
            assert!(
                p.position[0] >= WORLD_BOUNDS_MIN[0] && p.position[0] <= WORLD_BOUNDS_MAX[0],
                "{label} X out of bounds: {}",
                p.position[0]
            );
            assert!(
                p.position[1] >= WORLD_BOUNDS_MIN[1] && p.position[1] <= WORLD_BOUNDS_MAX[1],
                "{label} Y out of bounds: {}",
                p.position[1]
            );
            assert!(
                p.position[2] >= WORLD_BOUNDS_MIN[2] && p.position[2] <= WORLD_BOUNDS_MAX[2],
                "{label} Z out of bounds: {}",
                p.position[2]
            );
            let mat = p.to_col_major_mat4();
            for col in &mat {
                for &v in col {
                    assert!(v.is_finite(), "{label} matrix element non-finite: {v}");
                }
            }
        };

        for p in pop.static_props() {
            check_prop(p, "static");
            assert!(!p.is_dynamic);
        }

        for &t in &[
            0.0_f32,
            0.5,
            4.25,
            19.7,
            120.0,
            -3.5,
            f32::NAN,
            f32::INFINITY,
        ] {
            let dyn_props = pop.dynamic_props(t);
            assert_eq!(dyn_props.len(), summary.total_dynamic);
            for p in &dyn_props {
                check_prop(p, "dynamic");
                assert!(p.is_dynamic);
            }
        }
    }

    #[test]
    fn land_props_never_underwater_and_never_block_roads_or_lanes() {
        let water_y = -0.08;
        let pop = FernbankWorldPopulation::generate(DEFAULT_POPULATION_SEED, water_y);

        for p in pop.static_props() {
            assert!(
                p.position[1] >= water_y + WATER_CLEARANCE_MARGIN_M,
                "static land prop {:?} at {:?} is underwater (water_y={water_y})",
                p.kind,
                p.position
            );
            assert!(
                !is_road_or_track_corridor(p.position[0], p.position[2]),
                "static prop {:?} at [{:.2}, {:.2}] blocks a road/track/lane",
                p.kind,
                p.position[0],
                p.position[2]
            );
        }

        for f in pop.floating_anchors() {
            let seabed = default_island_height(f.anchor_xz[0], f.anchor_xz[1]);
            assert!(
                seabed <= water_y - DEEP_WATER_MIN_DEPTH_M,
                "floating prop {:?} at {:?} is over shallow/dry terrain (seabed={seabed:.2})",
                f.kind,
                f.anchor_xz
            );
        }
    }

    #[test]
    fn harbor_bobbing_heli_patrol_and_jet_flyby_animate_cleanly() {
        let water_y = 0.0;
        let pop = FernbankWorldPopulation::generate(DEFAULT_POPULATION_SEED, water_y);

        // Verify wave_bob_height helper and FloatingPropSpec::bob_height.
        assert!(wave_bob_height(f32::NAN, 0.0, 0.15, 1.2).is_finite());
        let first_float = &pop.floating_anchors()[0];
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for step in 0..80 {
            let t = step as f32 * 0.1;
            let bob = first_float.bob_height(t);
            min_y = min_y.min(bob);
            max_y = max_y.max(bob);
            assert!(bob.abs() <= first_float.bob_amplitude_m * 1.35);
        }
        assert!(max_y - min_y > first_float.bob_amplitude_m * 1.5);

        // Verify dynamic props at t=0 vs t=2.0 vs t=12.0 move smoothly.
        let d0 = pop.dynamic_props(0.0);
        let d2 = pop.dynamic_props(2.0);
        let d12 = pop.dynamic_props(12.0);

        let find_first = |list: &[PlacedCookedProp], k: CookedPropKind| -> PlacedCookedProp {
            *list
                .iter()
                .find(|p| p.kind == k)
                .expect("expected dynamic kind present")
        };

        // Floaties, buoys, and yachts bob smoothly around water_y across a wave cycle.
        for float_kind in [
            CookedPropKind::CoastalYacht,
            CookedPropKind::Buoy,
            CookedPropKind::FlamingoFloatie,
            CookedPropKind::DuckFloatie,
            CookedPropKind::SharkFloatie,
        ] {
            let mut k_min = f32::INFINITY;
            let mut k_max = f32::NEG_INFINITY;
            for step in 0..40 {
                let t = step as f32 * 0.15;
                let list = pop.dynamic_props(t);
                let p = find_first(&list, float_kind);
                assert!((p.position[1] - water_y).abs() < 0.35);
                k_min = k_min.min(p.position[1]);
                k_max = k_max.max(p.position[1]);
            }
            assert!(
                k_max - k_min > 0.12,
                "{float_kind:?} must heave smoothly on wave surface (excursion={})",
                k_max - k_min
            );
        }

        // Helicopter circles cleanly well above terrain.
        let h0 = find_first(&d0, CookedPropKind::CoastalHeliGriffon);
        let h2 = find_first(&d2, CookedPropKind::CoastalHeliGriffon);
        let h12 = find_first(&d12, CookedPropKind::CoastalHeliGriffon);
        assert!(h0.position[1] >= 48.0 && h2.position[1] >= 48.0);
        let heli_disp = ((h2.position[0] - h0.position[0]).powi(2)
            + (h2.position[2] - h0.position[2]).powi(2))
        .sqrt();
        assert!(
            heli_disp > 10.0,
            "helicopter patrol must traverse orbit: {heli_disp}"
        );
        assert!((h12.yaw_rad - h0.yaw_rad).abs() > 0.1);

        // F-15 jet traverses broad high-altitude flyby corridor.
        let j0 = find_first(&d0, CookedPropKind::CoastalJetF15);
        let j2 = find_first(&d2, CookedPropKind::CoastalJetF15);
        assert!(j0.position[1] >= 165.0 && j2.position[1] >= 165.0);
        let jet_disp = ((j2.position[0] - j0.position[0]).powi(2)
            + (j2.position[2] - j0.position[2]).powi(2))
        .sqrt();
        assert!(
            jet_disp > 80.0,
            "F-15 flyby must cover rapid sky distance: {jet_disp}"
        );
    }

    #[test]
    fn zone_landmarks_and_all_41_cooked_models_are_covered() {
        let pop = FernbankWorldPopulation::generate(DEFAULT_POPULATION_SEED, 0.0);
        let summary = pop.counts();

        assert_eq!(CookedPropKind::ALL.len(), 41);
        let missing: Vec<_> = CookedPropKind::ALL
            .iter()
            .copied()
            .filter(|&k| {
                !pop.static_props().iter().any(|p| p.kind == k)
                    && !pop.dynamic_props(0.0).iter().any(|p| p.kind == k)
            })
            .collect();
        assert_eq!(
            summary.distinct_kinds_used, 41,
            "all 41 cooked .fpa assets must be placed in Fernbank world population; missing={missing:?}"
        );
        for &kind in &CookedPropKind::ALL {
            assert!(kind.filename().ends_with(".fpa"));
            assert!(kind.target_extent_m() > 0.0);
        }

        // Skateboards near SkatePlaza [-95, 6, -130].
        let skate_boards: Vec<_> = pop
            .static_props_in_zone(PopulationZone::SkatePlaza)
            .filter(|p| {
                matches!(
                    p.kind,
                    CookedPropKind::Skate3CarbonSkateboard | CookedPropKind::Skate3Longboard
                )
            })
            .collect();
        assert!(skate_boards.len() >= 4);
        for sb in skate_boards {
            let d = ((sb.position[0] - SKATE_PLAZA_ORIGIN[0]).powi(2)
                + (sb.position[2] - SKATE_PLAZA_ORIGIN[2]).powi(2))
            .sqrt();
            assert!(d < 25.0, "skateboard too far from SkatePlaza: {d}");
        }

        // Snowboards at XTrickyPeak [220, 95, 180].
        let snowboards: Vec<_> = pop
            .static_props_in_zone(PopulationZone::XTrickyPeak)
            .filter(|p| p.kind == CookedPropKind::XTrickySnowboard)
            .collect();
        assert!(snowboards.len() >= 4);
        for sb in snowboards {
            assert!(
                sb.position[1] > 80.0,
                "snowboard must sit high on XTrickyPeak"
            );
        }
    }

    #[test]
    fn custom_terrain_callback_snaps_heights_and_filters_submerged_points() {
        // Synthetic terrain: flat shelf at y = 11.25 except north half z < -100 is deep water (-4.0).
        let pop = FernbankWorldPopulation::generate_with_terrain(
            DEFAULT_POPULATION_SEED,
            0.0,
            |_x, z| {
                if z < -100.0 { Some(-4.0) } else { Some(11.25) }
            },
        );

        let shelf_flora: Vec<_> = pop
            .static_props_in_category(PopulationCategory::CoastalFlora)
            .filter(|p| p.zone == PopulationZone::CoastalBay && p.position[2] >= -95.0)
            .collect();
        assert!(!shelf_flora.is_empty());
        for p in shelf_flora {
            assert!((p.position[1] - 11.25).abs() < 1e-4);
        }

        // No terrain-snapped CoastalBay flora should exist in the flooded z < -100 region.
        let flooded_flora = pop
            .static_props_in_category(PopulationCategory::CoastalFlora)
            .filter(|p| p.zone == PopulationZone::CoastalBay && p.position[2] < -100.0)
            .count();
        assert_eq!(flooded_flora, 0);
    }

    #[test]
    fn dynamic_props_into_reuses_buffer_cleanly() {
        let pop = FernbankWorldPopulation::default();
        assert_eq!(pop.seed(), DEFAULT_POPULATION_SEED);
        assert_eq!(pop.water_surface_y(), DEFAULT_WATER_SURFACE_Y);
        assert_eq!(pop.aerial_routes().len(), 5);
        assert_eq!(pop.marine_swimmers().len(), 5);

        let expected = pop.dynamic_props(7.25);
        let mut buf = vec![expected[0]; 100];
        pop.dynamic_props_into(7.25, &mut buf);
        assert_eq!(buf, expected);
    }

    #[test]
    fn cooked_filenames_match_mounted_fernbank_props_when_present() {
        let pop = FernbankWorldPopulation::default();
        let summary = pop.counts();
        assert!(summary.flora_count >= 250);
        assert!(summary.floating_count >= 24);
        assert!(summary.crowd_count >= 20);
        assert!(summary.landmark_count >= 10);
        assert!(summary.vehicle_count >= 6);
        assert!(summary.armory_count >= 7);
        assert_eq!(
            summary.total_static + summary.total_dynamic,
            summary.by_zone.iter().sum::<usize>()
        );
        for zone in PopulationZone::ALL {
            assert_eq!(PopulationZone::nearest(zone.anchor_pos()), zone);
            assert!(zone.radius_m() > 0.0);
        }

        let props_dir = std::path::Path::new("port_mounts/fernbank/props");
        if props_dir.is_dir() {
            for &kind in &CookedPropKind::ALL {
                let path = props_dir.join(kind.filename());
                assert!(
                    path.is_file(),
                    "missing cooked prop on disk: {}",
                    path.display()
                );
            }
        }
    }
}
