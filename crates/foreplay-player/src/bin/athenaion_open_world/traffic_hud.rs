// SPDX-License-Identifier: MPL-2.0
//! CitySample-inspired ZoneGraph traffic controller, diverse cross-project asset roster,
//! and diegetic HUD / Street Atlas snapshot builder for the Athenaion Open World.
//!
//! Pure-std module (`#![forbid(unsafe_code)]`) with zero external crate dependencies so it
//! compiles cleanly in both `foreplay-player` and standalone headless verification harnesses.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

// ============================================================================
// 1. ZoneGraphTraffic — Signalized Intersections, Crosswalks & Headway Control
// ============================================================================

/// Signal phase for a ZoneGraph intersection axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalPhase {
    Green,
    Yellow,
    Red,
}

impl SignalPhase {
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            SignalPhase::Green => "GREEN",
            SignalPhase::Yellow => "YELLOW",
            SignalPhase::Red => "RED",
        }
    }

    /// Returns `true` when vehicles must stop before the stop line.
    #[inline]
    pub fn must_stop(self) -> bool {
        matches!(self, SignalPhase::Red | SignalPhase::Yellow)
    }
}

/// Cardinal movement axis at a 4-way signalized intersection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntersectionAxis {
    NorthSouth,
    EastWest,
}

/// Signal timing configuration (seconds) for a ZoneGraph intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalTiming {
    pub green_sec: f32,
    pub yellow_sec: f32,
    pub all_red_sec: f32,
}

impl Default for SignalTiming {
    fn default() -> Self {
        Self {
            green_sec: 14.0,
            yellow_sec: 3.0,
            all_red_sec: 1.0,
        }
    }
}

impl SignalTiming {
    #[inline]
    pub fn half_cycle_sec(self) -> f32 {
        self.green_sec + self.yellow_sec + self.all_red_sec
    }

    #[inline]
    pub fn full_cycle_sec(self) -> f32 {
        self.half_cycle_sec() * 2.0
    }
}

/// A signalized ZoneGraph intersection with North-South and East-West phases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalizedIntersection {
    pub id: u32,
    pub position: [f32; 2],
    pub stop_line_offset_m: f32,
    pub timing: SignalTiming,
    pub clock_sec: f32,
}

impl SignalizedIntersection {
    pub fn new(id: u32, x: f32, z: f32, phase_offset_sec: f32, timing: SignalTiming) -> Self {
        let cycle = timing.full_cycle_sec().max(1.0);
        let clock_sec = phase_offset_sec.rem_euclid(cycle);
        Self {
            id,
            position: [x, z],
            stop_line_offset_m: 12.0,
            timing,
            clock_sec,
        }
    }

    /// Advance the signal controller by `dt` seconds.
    pub fn advance(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let cycle = self.timing.full_cycle_sec().max(1.0);
        self.clock_sec = (self.clock_sec + dt).rem_euclid(cycle);
    }

    /// Query the active signal phase for `axis`.
    pub fn phase_for(&self, axis: IntersectionAxis) -> SignalPhase {
        let half = self.timing.half_cycle_sec();
        let t = self.clock_sec;
        let local = match axis {
            IntersectionAxis::NorthSouth => {
                if t >= half {
                    return SignalPhase::Red;
                }
                t
            }
            IntersectionAxis::EastWest => {
                if t < half {
                    return SignalPhase::Red;
                }
                t - half
            }
        };

        if local < self.timing.green_sec {
            SignalPhase::Green
        } else if local < self.timing.green_sec + self.timing.yellow_sec {
            SignalPhase::Yellow
        } else {
            SignalPhase::Red
        }
    }

    /// Returns `true` when pedestrian crosswalks perpendicular to the stopped axis are active.
    pub fn crosswalk_walk_active(&self, axis: IntersectionAxis) -> bool {
        matches!(self.phase_for(axis), SignalPhase::Red)
    }
}

/// Pedestrian crosswalk yield zone along a ZoneGraph lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosswalkYieldZone {
    pub id: u32,
    pub lane_id: u32,
    pub s_start_m: f32,
    pub s_end_m: f32,
    pub pedestrian_present: bool,
    pub yield_clearance_m: f32,
}

impl CrosswalkYieldZone {
    pub fn new(id: u32, lane_id: u32, s_start_m: f32, s_end_m: f32) -> Self {
        Self {
            id,
            lane_id,
            s_start_m: s_start_m.min(s_end_m),
            s_end_m: s_start_m.max(s_end_m),
            pedestrian_present: false,
            yield_clearance_m: 4.5,
        }
    }

    /// Distance from vehicle front `s_m` to the yield stop point if a pedestrian is present.
    pub fn yield_distance_m(&self, s_m: f32) -> Option<f32> {
        if !self.pedestrian_present {
            return None;
        }
        let stop_s = self.s_start_m - self.yield_clearance_m;
        let dist = stop_s - s_m;
        if dist >= -1.0 {
            Some(dist.max(0.0))
        } else {
            None
        }
    }
}

/// Emissive state for vehicle headlights, taillights/brake lights, and turn indicators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightEmissiveState {
    /// Headlight emissive intensity `[0.0..=1.0]` (0.25 DRL by day, 1.0 at dusk/night/storm).
    pub headlight_intensity: f32,
    /// Taillight / brake light emissive intensity `[0.0..=1.0]` (0.35 running, 1.0 braking).
    pub taillight_intensity: f32,
    /// `true` when vehicle is actively braking or held at a red signal/crosswalk.
    pub brake_lights_on: bool,
    /// `-1` = left turn, `0` = off, `1` = right turn.
    pub turn_signal: i8,
}

impl Default for LightEmissiveState {
    fn default() -> Self {
        Self {
            headlight_intensity: 0.25,
            taillight_intensity: 0.35,
            brake_lights_on: false,
            turn_signal: 0,
        }
    }
}

/// Multi-lane vehicle tracked by `ZoneGraphTraffic`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrafficVehicle {
    pub id: u32,
    pub lane_id: u32,
    pub axis: IntersectionAxis,
    /// Longitudinal progress along the lane (meters).
    pub s_m: f32,
    /// Current forward speed (m/s).
    pub speed_mps: f32,
    /// Desired cruise speed (m/s).
    pub target_speed_mps: f32,
    /// Bumper-to-bumper vehicle length (meters).
    pub length_m: f32,
    /// Current acceleration (m/s^2); negative means braking.
    pub accel_mps2: f32,
    pub lights: LightEmissiveState,
}

impl TrafficVehicle {
    pub fn new(
        id: u32,
        lane_id: u32,
        axis: IntersectionAxis,
        s_m: f32,
        target_speed_mps: f32,
    ) -> Self {
        Self {
            id,
            lane_id,
            axis,
            s_m,
            speed_mps: target_speed_mps,
            target_speed_mps,
            length_m: 4.5,
            accel_mps2: 0.0,
            lights: LightEmissiveState::default(),
        }
    }
}

/// Reference to a signal stop line on a specific lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaneSignalStop {
    pub lane_id: u32,
    pub intersection_id: u32,
    pub axis: IntersectionAxis,
    pub stop_s_m: f32,
}

/// Tunable IDM-inspired headway & braking parameters for multi-lane traffic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadwayConfig {
    /// Minimum bumper-to-bumper gap at standstill (meters).
    pub min_gap_m: f32,
    /// Desired time headway (seconds).
    pub time_headway_sec: f32,
    /// Comfortable acceleration (m/s^2).
    pub max_accel_mps2: f32,
    /// Comfortable braking deceleration (m/s^2).
    pub comfort_decel_mps2: f32,
    /// Emergency braking deceleration (m/s^2).
    pub max_decel_mps2: f32,
    /// Lookahead distance for red lights and crosswalks (meters).
    pub signal_lookahead_m: f32,
}

impl Default for HeadwayConfig {
    fn default() -> Self {
        Self {
            min_gap_m: 3.0,
            time_headway_sec: 1.4,
            max_accel_mps2: 2.8,
            comfort_decel_mps2: 4.5,
            max_decel_mps2: 8.5,
            signal_lookahead_m: 45.0,
        }
    }
}

/// CitySample-inspired ZoneGraph traffic simulation controller.
#[derive(Debug, Clone)]
pub struct ZoneGraphTraffic {
    pub intersections: Vec<SignalizedIntersection>,
    pub lane_stops: Vec<LaneSignalStop>,
    pub crosswalks: Vec<CrosswalkYieldZone>,
    pub vehicles: Vec<TrafficVehicle>,
    pub headway: HeadwayConfig,
    /// Normalized ambient darkness `[0.0 = bright noon .. 1.0 = midnight/storm]`.
    pub ambient_darkness: f32,
    /// Lane wrap-around length (meters) for continuous ring/corridor routes.
    pub lane_length_m: f32,
}

impl Default for ZoneGraphTraffic {
    fn default() -> Self {
        Self {
            intersections: Vec::new(),
            lane_stops: Vec::new(),
            crosswalks: Vec::new(),
            vehicles: Vec::new(),
            headway: HeadwayConfig::default(),
            ambient_darkness: 0.15,
            lane_length_m: 600.0,
        }
    }
}

impl ZoneGraphTraffic {
    pub fn new(lane_length_m: f32) -> Self {
        Self {
            lane_length_m: lane_length_m.max(50.0),
            ..Default::default()
        }
    }

    pub fn add_intersection(&mut self, intersection: SignalizedIntersection) {
        self.intersections.push(intersection);
    }

    pub fn add_lane_stop(&mut self, stop: LaneSignalStop) {
        self.lane_stops.push(stop);
    }

    pub fn add_crosswalk(&mut self, crosswalk: CrosswalkYieldZone) {
        self.crosswalks.push(crosswalk);
    }

    pub fn add_vehicle(&mut self, vehicle: TrafficVehicle) {
        self.vehicles.push(vehicle);
    }

    /// Look up an intersection by ID.
    pub fn intersection(&self, id: u32) -> Option<&SignalizedIntersection> {
        self.intersections.iter().find(|i| i.id == id)
    }

    /// Step all signal phases, crosswalk yields, multi-lane headway/braking, and light emissives.
    pub fn step(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.25);

        for inter in &mut self.intersections {
            inter.advance(dt);
        }

        // Snapshot positions & speeds by lane so headway computation is order-independent.
        let snapshot: Vec<(u32, u32, f32, f32, f32)> = self
            .vehicles
            .iter()
            .map(|v| (v.id, v.lane_id, v.s_m, v.speed_mps, v.length_m))
            .collect();

        let headlight_base = (0.25 + 0.75 * self.ambient_darkness.clamp(0.0, 1.0)).clamp(0.0, 1.0);

        for idx in 0..self.vehicles.len() {
            let v = self.vehicles[idx];
            let mut desired_speed = v.target_speed_mps;
            let mut stop_distance: Option<f32> = None;

            // 1. Check signalized stop lines on this lane.
            for stop in &self.lane_stops {
                if stop.lane_id != v.lane_id {
                    continue;
                }
                let Some(inter) = self
                    .intersections
                    .iter()
                    .find(|i| i.id == stop.intersection_id)
                else {
                    continue;
                };
                let phase = inter.phase_for(stop.axis);
                if phase.must_stop() {
                    let dist = stop.stop_s_m - v.s_m;
                    if dist >= -0.5 && dist <= self.headway.signal_lookahead_m {
                        let d = dist.max(0.0);
                        stop_distance = Some(stop_distance.map_or(d, |cur| cur.min(d)));
                    }
                }
            }

            // 2. Check active crosswalk yield zones on this lane.
            for cw in &self.crosswalks {
                if cw.lane_id != v.lane_id {
                    continue;
                }
                if let Some(d) = cw.yield_distance_m(v.s_m) {
                    if d <= self.headway.signal_lookahead_m {
                        stop_distance = Some(stop_distance.map_or(d, |cur| cur.min(d)));
                    }
                }
            }

            // 3. Check nearest lead vehicle in the same lane.
            let mut lead_gap: Option<(f32, f32)> = None;
            for &(other_id, other_lane, other_s, other_speed, other_len) in &snapshot {
                if other_id == v.id || other_lane != v.lane_id {
                    continue;
                }
                let mut raw_delta = other_s - v.s_m;
                if raw_delta < 0.0 {
                    raw_delta += self.lane_length_m;
                }
                let bumper_gap = (raw_delta - other_len).max(0.0);
                if bumper_gap <= self.headway.signal_lookahead_m * 1.5 {
                    match lead_gap {
                        Some((best_gap, _)) if bumper_gap >= best_gap => {}
                        _ => lead_gap = Some((bumper_gap, other_speed)),
                    }
                }
            }

            // Compute headway-limited desired speed.
            if let Some(d_stop) = stop_distance {
                let safe_v =
                    (2.0 * self.headway.comfort_decel_mps2 * (d_stop - 0.5).max(0.0)).sqrt();
                desired_speed = desired_speed.min(safe_v);
                if d_stop <= 0.75 {
                    desired_speed = 0.0;
                }
            }

            if let Some((gap, lead_speed)) = lead_gap {
                let desired_gap =
                    self.headway.min_gap_m + v.speed_mps * self.headway.time_headway_sec;
                if gap <= self.headway.min_gap_m {
                    desired_speed = 0.0;
                } else if gap < desired_gap {
                    let ratio = ((gap - self.headway.min_gap_m)
                        / (desired_gap - self.headway.min_gap_m))
                        .clamp(0.0, 1.0);
                    let follow_v = lead_speed + (v.target_speed_mps - lead_speed) * ratio;
                    desired_speed = desired_speed.min(follow_v.max(0.0));
                }
            }

            let speed_err = desired_speed - v.speed_mps;
            let accel = if speed_err >= 0.0 {
                (speed_err / dt).min(self.headway.max_accel_mps2)
            } else {
                let decel = (-speed_err / dt).min(self.headway.max_decel_mps2);
                -decel
            };

            let new_speed = (v.speed_mps + accel * dt).max(0.0);
            let new_s = (v.s_m + new_speed * dt).rem_euclid(self.lane_length_m);
            let braking = accel < -0.4 || (new_speed < 0.25 && stop_distance.is_some());

            let vehicle = &mut self.vehicles[idx];
            vehicle.speed_mps = new_speed;
            vehicle.s_m = new_s;
            vehicle.accel_mps2 = accel;
            vehicle.lights.headlight_intensity = headlight_base;
            vehicle.lights.brake_lights_on = braking;
            vehicle.lights.taillight_intensity = if braking {
                1.0
            } else {
                0.35 + 0.25 * self.ambient_darkness
            };
        }
    }
}

// ============================================================================
// 2. DiverseAssetRoster — Cross-Project Asset Catalog & Header Inspector
// ============================================================================

/// Source repository/project for a cataloged asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssetSource {
    Raingame,
    Fernbank,
    Suprasurfer,
}

impl AssetSource {
    pub fn label(self) -> &'static str {
        match self {
            AssetSource::Raingame => "raingame",
            AssetSource::Fernbank => "fernbank",
            AssetSource::Suprasurfer => "suprasurfer",
        }
    }
}

/// Logical asset category in the Athenaion world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssetCategory {
    Vehicle,
    Character,
    Watercraft,
    Foliage,
    Prop,
}

/// On-disk container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetFormat {
    Glb,
    FpaSkin01,
    ResidentBin,
}

/// Procedural fallback descriptor when an external asset file is absent on disk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallbackDescriptor {
    pub archetype: &'static str,
    pub target_height_m: f32,
    pub default_tint: [f32; 3],
}

/// Catalog entry for a single asset across `raingame`, `fernbank`, and `suprasurfer`.
#[derive(Debug, Clone, PartialEq)]
pub struct AssetEntry {
    pub id: &'static str,
    pub source: AssetSource,
    pub category: AssetCategory,
    pub format: AssetFormat,
    pub relative_path: &'static str,
    pub fallback: FallbackDescriptor,
}

/// Parsed binary header metadata for `.fpa` (`FPSKIN01`) or `.glb` (`glTF`) assets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetMetadata {
    FpaSkin01 {
        version: u32,
        vertex_count: u32,
        index_count: u32,
        bone_count: u32,
        byte_len: usize,
    },
    Glb {
        version: u32,
        total_length: u32,
        json_chunk_len: u32,
        byte_len: usize,
    },
    ResidentBin {
        byte_len: usize,
    },
}

/// Resolution result for a cataloged asset.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAsset {
    pub id: &'static str,
    pub source: AssetSource,
    pub category: AssetCategory,
    pub format: AssetFormat,
    pub resolved_path: PathBuf,
    pub exists_on_disk: bool,
    pub metadata: Option<AssetMetadata>,
    pub fallback: FallbackDescriptor,
}

/// Default root directories for the three asset pools.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RosterRoots {
    pub raingame_public: PathBuf,
    pub fernbank_props: PathBuf,
    pub suprasurfer_assets: PathBuf,
}

impl Default for RosterRoots {
    fn default() -> Self {
        Self {
            raingame_public: PathBuf::from("/Users/xmacbookm5/Projects/j3games/raingame/public"),
            fernbank_props: PathBuf::from(
                "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/fernbank/props",
            ),
            suprasurfer_assets: PathBuf::from("/Users/xmacbookm5/Projects/suprasurfer/assets"),
        }
    }
}

/// Catalog & path resolver for all available `raingame`, `fernbank`, and `suprasurfer` assets.
#[derive(Debug, Clone)]
pub struct DiverseAssetRoster {
    pub roots: RosterRoots,
    entries: Vec<AssetEntry>,
    index_by_id: HashMap<&'static str, usize>,
}

impl Default for DiverseAssetRoster {
    fn default() -> Self {
        Self::new(RosterRoots::default())
    }
}

impl DiverseAssetRoster {
    /// Build the full cross-project asset roster with deterministic entries & fallbacks.
    pub fn new(roots: RosterRoots) -> Self {
        let entries = vec![
            // --- Raingame Vehicles, Props & Residents (0..6) ---
            AssetEntry {
                id: "raingame/bus",
                source: AssetSource::Raingame,
                category: AssetCategory::Vehicle,
                format: AssetFormat::Glb,
                relative_path: "bus.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_bus",
                    target_height_m: 3.1,
                    default_tint: [0.85, 0.58, 0.16],
                },
            },
            AssetEntry {
                id: "raingame/guagua",
                source: AssetSource::Raingame,
                category: AssetCategory::Vehicle,
                format: AssetFormat::Glb,
                relative_path: "guagua.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_shuttle",
                    target_height_m: 2.6,
                    default_tint: [0.18, 0.54, 0.78],
                },
            },
            AssetEntry {
                id: "raingame/costa",
                source: AssetSource::Raingame,
                category: AssetCategory::Prop,
                format: AssetFormat::Glb,
                relative_path: "costa.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_coastal_kiosk",
                    target_height_m: 3.5,
                    default_tint: [0.92, 0.90, 0.84],
                },
            },
            AssetEntry {
                id: "raingame/farol",
                source: AssetSource::Raingame,
                category: AssetCategory::Prop,
                format: AssetFormat::Glb,
                relative_path: "farol.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_streetlamp",
                    target_height_m: 4.8,
                    default_tint: [0.22, 0.24, 0.28],
                },
            },
            AssetEntry {
                id: "raingame/sedan",
                source: AssetSource::Raingame,
                category: AssetCategory::Vehicle,
                format: AssetFormat::Glb,
                relative_path: "sedan.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_sedan",
                    target_height_m: 1.45,
                    default_tint: [0.76, 0.22, 0.18],
                },
            },
            AssetEntry {
                id: "raingame/coupe",
                source: AssetSource::Raingame,
                category: AssetCategory::Vehicle,
                format: AssetFormat::Glb,
                relative_path: "coupe.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_coupe",
                    target_height_m: 1.35,
                    default_tint: [0.16, 0.34, 0.68],
                },
            },
            AssetEntry {
                id: "raingame/resident_0",
                source: AssetSource::Raingame,
                category: AssetCategory::Character,
                format: AssetFormat::ResidentBin,
                relative_path: "residents/0-0.bin",
                fallback: FallbackDescriptor {
                    archetype: "procedural_resident_0",
                    target_height_m: 1.67,
                    default_tint: [0.84, 0.72, 0.62],
                },
            },
            AssetEntry {
                id: "raingame/resident_1",
                source: AssetSource::Raingame,
                category: AssetCategory::Character,
                format: AssetFormat::ResidentBin,
                relative_path: "residents/1-0.bin",
                fallback: FallbackDescriptor {
                    archetype: "procedural_resident_1",
                    target_height_m: 1.72,
                    default_tint: [0.78, 0.64, 0.54],
                },
            },
            AssetEntry {
                id: "raingame/resident_2",
                source: AssetSource::Raingame,
                category: AssetCategory::Character,
                format: AssetFormat::ResidentBin,
                relative_path: "residents/2-0.bin",
                fallback: FallbackDescriptor {
                    archetype: "procedural_resident_2",
                    target_height_m: 1.78,
                    default_tint: [0.72, 0.58, 0.48],
                },
            },
            AssetEntry {
                id: "raingame/resident_3",
                source: AssetSource::Raingame,
                category: AssetCategory::Character,
                format: AssetFormat::ResidentBin,
                relative_path: "residents/3-0.bin",
                fallback: FallbackDescriptor {
                    archetype: "procedural_resident_3",
                    target_height_m: 1.70,
                    default_tint: [0.80, 0.68, 0.58],
                },
            },
            AssetEntry {
                id: "raingame/resident_4",
                source: AssetSource::Raingame,
                category: AssetCategory::Character,
                format: AssetFormat::ResidentBin,
                relative_path: "residents/4-0.bin",
                fallback: FallbackDescriptor {
                    archetype: "procedural_resident_4",
                    target_height_m: 1.76,
                    default_tint: [0.68, 0.54, 0.44],
                },
            },
            AssetEntry {
                id: "raingame/resident_5",
                source: AssetSource::Raingame,
                category: AssetCategory::Character,
                format: AssetFormat::ResidentBin,
                relative_path: "residents/5-0.bin",
                fallback: FallbackDescriptor {
                    archetype: "procedural_resident_5",
                    target_height_m: 1.65,
                    default_tint: [0.82, 0.70, 0.60],
                },
            },
            AssetEntry {
                id: "raingame/resident_6",
                source: AssetSource::Raingame,
                category: AssetCategory::Character,
                format: AssetFormat::ResidentBin,
                relative_path: "residents/6-0.bin",
                fallback: FallbackDescriptor {
                    archetype: "procedural_resident_6",
                    target_height_m: 1.80,
                    default_tint: [0.74, 0.60, 0.50],
                },
            },
            // --- Fernbank Rigged Characters, Vehicles & Yacht (.fpa FPSKIN01) ---
            AssetEntry {
                id: "fernbank/andreas_graphene",
                source: AssetSource::Fernbank,
                category: AssetCategory::Character,
                format: AssetFormat::FpaSkin01,
                relative_path: "andreas_graphene.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_hero_graphene",
                    target_height_m: 1.80,
                    default_tint: [0.18, 0.20, 0.24],
                },
            },
            AssetEntry {
                id: "fernbank/andreas_xirtus",
                source: AssetSource::Fernbank,
                category: AssetCategory::Character,
                format: AssetFormat::FpaSkin01,
                relative_path: "andreas_xirtus.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_hero_xirtus",
                    target_height_m: 1.80,
                    default_tint: [0.22, 0.36, 0.42],
                },
            },
            AssetEntry {
                id: "fernbank/athletic_man_rigged",
                source: AssetSource::Fernbank,
                category: AssetCategory::Character,
                format: AssetFormat::FpaSkin01,
                relative_path: "athletic_man_rigged.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_athletic_man",
                    target_height_m: 1.82,
                    default_tint: [0.28, 0.52, 0.72],
                },
            },
            AssetEntry {
                id: "fernbank/casual_woman_rigged",
                source: AssetSource::Fernbank,
                category: AssetCategory::Character,
                format: AssetFormat::FpaSkin01,
                relative_path: "casual_woman_rigged.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_casual_woman",
                    target_height_m: 1.68,
                    default_tint: [0.82, 0.44, 0.38],
                },
            },
            AssetEntry {
                id: "fernbank/traditional_robed_rigged",
                source: AssetSource::Fernbank,
                category: AssetCategory::Character,
                format: AssetFormat::FpaSkin01,
                relative_path: "traditional_robed_rigged.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_robed_citizen",
                    target_height_m: 1.75,
                    default_tint: [0.88, 0.85, 0.76],
                },
            },
            AssetEntry {
                id: "fernbank/hawaiian_shirt_man_rig",
                source: AssetSource::Fernbank,
                category: AssetCategory::Character,
                format: AssetFormat::FpaSkin01,
                relative_path: "hawaiian_shirt_man_rig.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_tourist",
                    target_height_m: 1.77,
                    default_tint: [0.92, 0.48, 0.24],
                },
            },
            AssetEntry {
                id: "fernbank/retro_runner_rigged",
                source: AssetSource::Fernbank,
                category: AssetCategory::Character,
                format: AssetFormat::FpaSkin01,
                relative_path: "retro_runner_rigged.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_runner",
                    target_height_m: 1.76,
                    default_tint: [0.24, 0.74, 0.56],
                },
            },
            AssetEntry {
                id: "fernbank/city_dodge_challenger",
                source: AssetSource::Fernbank,
                category: AssetCategory::Vehicle,
                format: AssetFormat::FpaSkin01,
                relative_path: "city_dodge_challenger.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_muscle_coupe",
                    target_height_m: 1.44,
                    default_tint: [0.78, 0.16, 0.14],
                },
            },
            AssetEntry {
                id: "fernbank/city_bmw1m",
                source: AssetSource::Fernbank,
                category: AssetCategory::Vehicle,
                format: AssetFormat::FpaSkin01,
                relative_path: "city_bmw1m.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_sport_coupe",
                    target_height_m: 1.42,
                    default_tint: [0.90, 0.36, 0.10],
                },
            },
            AssetEntry {
                id: "fernbank/coastal_yacht",
                source: AssetSource::Fernbank,
                category: AssetCategory::Watercraft,
                format: AssetFormat::FpaSkin01,
                relative_path: "coastal_yacht.fpa",
                fallback: FallbackDescriptor {
                    archetype: "procedural_yacht",
                    target_height_m: 6.2,
                    default_tint: [0.94, 0.94, 0.92],
                },
            },
            // --- Suprasurfer Characters & Polyhaven Foliage (.glb) ---
            AssetEntry {
                id: "suprasurfer/crew-jett",
                source: AssetSource::Suprasurfer,
                category: AssetCategory::Character,
                format: AssetFormat::Glb,
                relative_path: "fleet/crew-jett.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_crew_jett",
                    target_height_m: 1.75,
                    default_tint: [0.22, 0.46, 0.64],
                },
            },
            AssetEntry {
                id: "suprasurfer/island_tree_01",
                source: AssetSource::Suprasurfer,
                category: AssetCategory::Foliage,
                format: AssetFormat::Glb,
                relative_path: "vegetation/polyhaven/island_tree_01.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_olive_tree",
                    target_height_m: 12.5,
                    default_tint: [0.28, 0.42, 0.24],
                },
            },
            AssetEntry {
                id: "suprasurfer/island_tree_02",
                source: AssetSource::Suprasurfer,
                category: AssetCategory::Foliage,
                format: AssetFormat::Glb,
                relative_path: "vegetation/polyhaven/island_tree_02.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_cypress_tree",
                    target_height_m: 11.5,
                    default_tint: [0.18, 0.34, 0.18],
                },
            },
            AssetEntry {
                id: "suprasurfer/island_tree_03",
                source: AssetSource::Suprasurfer,
                category: AssetCategory::Foliage,
                format: AssetFormat::Glb,
                relative_path: "vegetation/polyhaven/island_tree_03.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_pine_tree",
                    target_height_m: 13.0,
                    default_tint: [0.20, 0.38, 0.22],
                },
            },
            AssetEntry {
                id: "suprasurfer/shrub_sorrel_01",
                source: AssetSource::Suprasurfer,
                category: AssetCategory::Foliage,
                format: AssetFormat::Glb,
                relative_path: "vegetation/polyhaven/shrub_sorrel_01.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_shrub",
                    target_height_m: 1.4,
                    default_tint: [0.30, 0.46, 0.24],
                },
            },
            AssetEntry {
                id: "suprasurfer/fern_02",
                source: AssetSource::Suprasurfer,
                category: AssetCategory::Foliage,
                format: AssetFormat::Glb,
                relative_path: "vegetation/polyhaven/fern_02.glb",
                fallback: FallbackDescriptor {
                    archetype: "procedural_fern",
                    target_height_m: 0.9,
                    default_tint: [0.22, 0.48, 0.20],
                },
            },
        ];

        let mut index_by_id = HashMap::with_capacity(entries.len());
        for (i, entry) in entries.iter().enumerate() {
            index_by_id.insert(entry.id, i);
        }

        Self {
            roots,
            entries,
            index_by_id,
        }
    }

    /// All cataloged entries.
    pub fn entries(&self) -> &[AssetEntry] {
        &self.entries
    }

    /// Look up a catalog entry by its canonical ID (e.g. `"fernbank/city_bmw1m"`).
    pub fn get(&self, id: &str) -> Option<&AssetEntry> {
        self.index_by_id.get(id).map(|&idx| &self.entries[idx])
    }

    /// Resolve the full filesystem path for an asset entry.
    pub fn resolve_path(&self, entry: &AssetEntry) -> PathBuf {
        let base = match entry.source {
            AssetSource::Raingame => &self.roots.raingame_public,
            AssetSource::Fernbank => &self.roots.fernbank_props,
            AssetSource::Suprasurfer => &self.roots.suprasurfer_assets,
        };
        base.join(entry.relative_path)
    }

    /// Resolve an entry by ID, check disk presence, and inspect its binary header if present.
    pub fn resolve_and_inspect(&self, id: &str) -> Option<ResolvedAsset> {
        let entry = self.get(id)?;
        let path = self.resolve_path(entry);
        let exists = path.is_file();
        let metadata = if exists {
            inspect_asset_file(&path, entry.format)
        } else {
            None
        };
        Some(ResolvedAsset {
            id: entry.id,
            source: entry.source,
            category: entry.category,
            format: entry.format,
            resolved_path: path,
            exists_on_disk: exists,
            metadata,
            fallback: entry.fallback,
        })
    }

    /// Resolve all entries in the roster and return `(found_count, total_count, results)`.
    pub fn inspect_all(&self) -> (usize, usize, Vec<ResolvedAsset>) {
        let mut results = Vec::with_capacity(self.entries.len());
        let mut found = 0usize;
        for entry in &self.entries {
            if let Some(res) = self.resolve_and_inspect(entry.id) {
                if res.exists_on_disk {
                    found += 1;
                }
                results.push(res);
            }
        }
        (found, self.entries.len(), results)
    }
}

/// Inspect `.fpa` (`FPSKIN01`) or `.glb` (`glTF`) header bytes in memory.
pub fn parse_asset_header(bytes: &[u8], expected: AssetFormat) -> Option<AssetMetadata> {
    match expected {
        AssetFormat::FpaSkin01 => {
            if bytes.len() < 24 || &bytes[0..8] != b"FPSKIN01" {
                return None;
            }
            let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
            let vertex_count = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
            let index_count = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
            let bone_count = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
            Some(AssetMetadata::FpaSkin01 {
                version,
                vertex_count,
                index_count,
                bone_count,
                byte_len: bytes.len(),
            })
        }
        AssetFormat::Glb => {
            if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
                return None;
            }
            let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
            let total_length = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
            let json_chunk_len = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
            if &bytes[16..20] != b"JSON" {
                return None;
            }
            Some(AssetMetadata::Glb {
                version,
                total_length,
                json_chunk_len,
                byte_len: bytes.len(),
            })
        }
        AssetFormat::ResidentBin => {
            if bytes.is_empty() {
                return None;
            }
            Some(AssetMetadata::ResidentBin {
                byte_len: bytes.len(),
            })
        }
    }
}

/// Read up to 64 header bytes + file length from disk and parse metadata.
pub fn inspect_asset_file(path: &Path, expected: AssetFormat) -> Option<AssetMetadata> {
    let mut file = File::open(path).ok()?;
    let byte_len = file.metadata().ok()?.len() as usize;
    let mut header = [0u8; 32];
    let n = file.read(&mut header).ok()?;
    let mut meta = parse_asset_header(&header[..n], expected)?;
    match &mut meta {
        AssetMetadata::FpaSkin01 { byte_len: len, .. }
        | AssetMetadata::Glb { byte_len: len, .. }
        | AssetMetadata::ResidentBin { byte_len: len } => {
            *len = byte_len;
        }
    }
    Some(meta)
}

// ============================================================================
// 3. DiegeticHudState — Telemetry, 8-Zone Crush, Atlas & 2D Overlay Quads
// ============================================================================

/// 8-zone vehicle crush health (`1.0` = intact, `0.0` = destroyed).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrushZones {
    pub front_left: f32,
    pub front_center: f32,
    pub front_right: f32,
    pub left_side: f32,
    pub right_side: f32,
    pub rear_left: f32,
    pub rear_center: f32,
    pub rear_right: f32,
}

impl Default for CrushZones {
    fn default() -> Self {
        Self {
            front_left: 1.0,
            front_center: 1.0,
            front_right: 1.0,
            left_side: 1.0,
            right_side: 1.0,
            rear_left: 1.0,
            rear_center: 1.0,
            rear_right: 1.0,
        }
    }
}

impl CrushZones {
    /// Return all 8 zones clamped to `[0.0, 1.0]` with labels.
    pub fn clamped_zones(self) -> [(&'static str, f32); 8] {
        [
            ("FL", self.front_left.clamp(0.0, 1.0)),
            ("FC", self.front_center.clamp(0.0, 1.0)),
            ("FR", self.front_right.clamp(0.0, 1.0)),
            ("LS", self.left_side.clamp(0.0, 1.0)),
            ("RS", self.right_side.clamp(0.0, 1.0)),
            ("RL", self.rear_left.clamp(0.0, 1.0)),
            ("RC", self.rear_center.clamp(0.0, 1.0)),
            ("RR", self.rear_right.clamp(0.0, 1.0)),
        ]
    }

    /// Average structural integrity `[0.0, 1.0]`.
    pub fn average_health(self) -> f32 {
        let sum: f32 = self.clamped_zones().iter().map(|(_, v)| *v).sum();
        sum / 8.0
    }
}

/// Interactive context prompt shown near vehicles, relays, drivers, or cameras.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextPrompt {
    EnterCar,
    FlagDriver,
    TuneRelay,
    FieldCamera,
}

impl ContextPrompt {
    pub fn label(self) -> &'static str {
        match self {
            ContextPrompt::EnterCar => "[E] Enter Car",
            ContextPrompt::FlagDriver => "[F] Flag Driver",
            ContextPrompt::TuneRelay => "[E] Tune Relay",
            ContextPrompt::FieldCamera => "[I] Field Camera",
        }
    }
}

/// Photo viewfinder reticle state (`[I] Field Camera`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotoViewfinder {
    pub active: bool,
    pub zoom_x: f32,
    pub exposure_ev: f32,
    pub subject_locked: bool,
}

impl Default for PhotoViewfinder {
    fn default() -> Self {
        Self {
            active: false,
            zoom_x: 1.0,
            exposure_ev: 0.0,
            subject_locked: false,
        }
    }
}

/// Street Atlas / Minimap state (`M` / `Tab`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreetAtlasState {
    pub expanded_atlas: bool,
    pub player_world_xz: [f32; 2],
    pub player_heading_deg: f32,
    pub zoom_level: f32,
}

impl Default for StreetAtlasState {
    fn default() -> Self {
        Self {
            expanded_atlas: false,
            player_world_xz: [0.0, 0.0],
            player_heading_deg: 0.0,
            zoom_level: 1.0,
        }
    }
}

/// Lightweight 2D HUD quad in normalized screen-space (`[0.0..=1.0]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudQuad {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub rgba: [f32; 4],
    pub tag: &'static str,
}

/// Pure-std Diegetic HUD & Minimap/Street Atlas snapshot builder.
#[derive(Debug, Clone, PartialEq)]
pub struct DiegeticHudState {
    pub speed_kmh: f32,
    pub gear: i8, // -1 = R, 0 = N, 1..=6 = forward gears
    pub in_vehicle: bool,
    pub crush: CrushZones,
    pub weather_label: String,
    pub time_of_day_label: String,
    pub wanted_stars: u8,
    /// Bearing to active alert/pursuit source in degrees `[0.0..360.0)`.
    pub compass_alert_bearing_deg: f32,
    /// Alert arc intensity `[0.0..=1.0]`.
    pub compass_alert_intensity: f32,
    pub relays_tuned: u8,
    pub relays_total: u8,
    pub casebook_clues: u8,
    pub casebook_total: u8,
    pub context_prompt: Option<ContextPrompt>,
    pub viewfinder: PhotoViewfinder,
    pub atlas: StreetAtlasState,
}

impl Default for DiegeticHudState {
    fn default() -> Self {
        Self {
            speed_kmh: 0.0,
            gear: 0,
            in_vehicle: false,
            crush: CrushZones::default(),
            weather_label: "Aegean Clear".to_string(),
            time_of_day_label: "16:30 Golden Hour".to_string(),
            wanted_stars: 0,
            compass_alert_bearing_deg: 0.0,
            compass_alert_intensity: 0.0,
            relays_tuned: 0,
            relays_total: 5,
            casebook_clues: 0,
            casebook_total: 5,
            context_prompt: None,
            viewfinder: PhotoViewfinder::default(),
            atlas: StreetAtlasState::default(),
        }
    }
}

impl DiegeticHudState {
    /// Clamp numeric telemetry fields to valid display ranges.
    pub fn sanitized(&self) -> Self {
        let mut out = self.clone();
        out.speed_kmh = out.speed_kmh.clamp(0.0, 420.0);
        out.gear = out.gear.clamp(-1, 6);
        out.wanted_stars = out.wanted_stars.min(5);
        out.compass_alert_bearing_deg = out.compass_alert_bearing_deg.rem_euclid(360.0);
        out.compass_alert_intensity = out.compass_alert_intensity.clamp(0.0, 1.0);
        out.relays_total = out.relays_total.max(1);
        out.relays_tuned = out.relays_tuned.min(out.relays_total);
        out.casebook_total = out.casebook_total.max(1);
        out.casebook_clues = out.casebook_clues.min(out.casebook_total);
        out.viewfinder.zoom_x = out.viewfinder.zoom_x.clamp(1.0, 12.0);
        out.atlas.player_heading_deg = out.atlas.player_heading_deg.rem_euclid(360.0);
        out.atlas.zoom_level = out.atlas.zoom_level.clamp(0.25, 4.0);
        out
    }

    /// Format gear indicator (`R`, `N`, `1`..`6`).
    pub fn gear_label(&self) -> &'static str {
        match self.gear.clamp(-1, 6) {
            -1 => "R",
            0 => "N",
            1 => "1",
            2 => "2",
            3 => "3",
            4 => "4",
            5 => "5",
            _ => "6",
        }
    }

    /// Toggle the Street Atlas overlay (`M` / `Tab`).
    pub fn toggle_atlas(&mut self) {
        self.atlas.expanded_atlas = !self.atlas.expanded_atlas;
    }

    /// Build a lightweight normalized `[0..1]` 2D quad list for GPU overlay rendering.
    pub fn build_overlay_quads(&self) -> Vec<HudQuad> {
        let s = self.sanitized();
        let mut quads = Vec::with_capacity(28);

        // Top-center compass bar & alert arc.
        quads.push(HudQuad {
            x: 0.34,
            y: 0.02,
            w: 0.32,
            h: 0.035,
            rgba: [0.05, 0.07, 0.10, 0.72],
            tag: "compass_bg",
        });
        if s.compass_alert_intensity > 0.01 {
            let delta = ((s.compass_alert_bearing_deg - s.atlas.player_heading_deg + 540.0)
                % 360.0)
                - 180.0;
            let norm = (delta / 180.0).clamp(-1.0, 1.0);
            let arc_x = (0.50 + norm * 0.13 - 0.025).clamp(0.35, 0.61);
            quads.push(HudQuad {
                x: arc_x,
                y: 0.024,
                w: 0.05,
                h: 0.026,
                rgba: [0.95, 0.24, 0.18, 0.45 + 0.55 * s.compass_alert_intensity],
                tag: "compass_alert_arc",
            });
        }

        // Top-right wanted stars (up to 5).
        for star in 0..5u8 {
            let active = star < s.wanted_stars;
            quads.push(HudQuad {
                x: 0.84 + f32::from(star) * 0.026,
                y: 0.03,
                w: 0.020,
                h: 0.026,
                rgba: if active {
                    [0.98, 0.78, 0.18, 0.96]
                } else {
                    [0.25, 0.28, 0.34, 0.40]
                },
                tag: "wanted_star",
            });
        }

        // Bottom-left minimap or expanded Street Atlas (`M` / `Tab`).
        if s.atlas.expanded_atlas {
            quads.push(HudQuad {
                x: 0.18,
                y: 0.14,
                w: 0.64,
                h: 0.72,
                rgba: [0.04, 0.06, 0.09, 0.88],
                tag: "street_atlas_panel",
            });
        } else {
            quads.push(HudQuad {
                x: 0.025,
                y: 0.74,
                w: 0.16,
                h: 0.22,
                rgba: [0.05, 0.07, 0.10, 0.76],
                tag: "minimap_bg",
            });
        }

        // Bottom-right speedometer + 8-zone car crush health bars.
        if s.in_vehicle {
            quads.push(HudQuad {
                x: 0.78,
                y: 0.76,
                w: 0.195,
                h: 0.20,
                rgba: [0.05, 0.07, 0.10, 0.78],
                tag: "vehicle_cluster_bg",
            });
            for (idx, (_, hp)) in s.crush.clamped_zones().iter().enumerate() {
                let col = (idx % 4) as f32;
                let row = (idx / 4) as f32;
                quads.push(HudQuad {
                    x: 0.80 + col * 0.042,
                    y: 0.87 + row * 0.035,
                    w: 0.036 * hp.max(0.12),
                    h: 0.020,
                    rgba: [1.0 - hp, *hp, 0.18, 0.92],
                    tag: "crush_zone_bar",
                });
            }
        }

        // Context prompt pill.
        if s.context_prompt.is_some() {
            quads.push(HudQuad {
                x: 0.41,
                y: 0.72,
                w: 0.18,
                h: 0.045,
                rgba: [0.08, 0.12, 0.16, 0.86],
                tag: "context_prompt_pill",
            });
        }

        // Photo viewfinder reticle brackets.
        if s.viewfinder.active {
            let color = if s.viewfinder.subject_locked {
                [0.20, 0.95, 0.55, 0.95]
            } else {
                [0.95, 0.96, 0.98, 0.85]
            };
            quads.push(HudQuad {
                x: 0.46,
                y: 0.498,
                w: 0.08,
                h: 0.004,
                rgba: color,
                tag: "viewfinder_h",
            });
            quads.push(HudQuad {
                x: 0.499,
                y: 0.44,
                w: 0.002,
                h: 0.12,
                rgba: color,
                tag: "viewfinder_v",
            });
        }

        quads
    }

    /// Format a single-line or multi-line ASCII telemetry summary for headless `--verify` logs.
    pub fn format_ascii_summary(&self) -> String {
        let s = self.sanitized();
        let mut out = String::with_capacity(256);
        let stars: String = (0..5)
            .map(|i| if i < s.wanted_stars { '*' } else { '.' })
            .collect();
        let _ = writeln!(
            out,
            "[HUD] {:.0} km/h | GEAR {} | {} | {} | WANTED [{}] | ALERT {:.0}° ({:.0}%)",
            s.speed_kmh,
            s.gear_label(),
            s.weather_label,
            s.time_of_day_label,
            stars,
            s.compass_alert_bearing_deg,
            s.compass_alert_intensity * 100.0
        );
        let _ = writeln!(
            out,
            "[OBJ] RELAY {}/{} | CASEBOOK {}/{} | ATLAS: {} ({:.0}m, {:.0}m)",
            s.relays_tuned,
            s.relays_total,
            s.casebook_clues,
            s.casebook_total,
            if s.atlas.expanded_atlas {
                "OPEN"
            } else {
                "MINIMAP"
            },
            s.atlas.player_world_xz[0],
            s.atlas.player_world_xz[1],
        );
        if s.in_vehicle {
            let mut zones_str = String::new();
            for (idx, (lbl, hp)) in s.crush.clamped_zones().iter().enumerate() {
                if idx > 0 {
                    zones_str.push(' ');
                }
                let _ = write!(zones_str, "{lbl}:{:.0}%", hp * 100.0);
            }
            let _ = writeln!(out, "[CRUSH] {zones_str}");
        }
        if let Some(prompt) = s.context_prompt {
            let _ = writeln!(out, "[PROMPT] {}", prompt.label());
        }
        if s.viewfinder.active {
            let _ = writeln!(
                out,
                "[CAM] VIEWFINDER {:.1}x EV {:+.1} {}",
                s.viewfinder.zoom_x,
                s.viewfinder.exposure_ev,
                if s.viewfinder.subject_locked {
                    "LOCKED"
                } else {
                    "SEEK"
                }
            );
        }
        out
    }
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_signal_phase_cycling_and_crosswalk_activation() {
        let timing = SignalTiming {
            green_sec: 10.0,
            yellow_sec: 3.0,
            all_red_sec: 2.0,
        };
        let mut inter = SignalizedIntersection::new(1, 0.0, 0.0, 0.0, timing);

        assert_eq!(
            inter.phase_for(IntersectionAxis::NorthSouth),
            SignalPhase::Green
        );
        assert_eq!(
            inter.phase_for(IntersectionAxis::EastWest),
            SignalPhase::Red
        );
        assert!(inter.crosswalk_walk_active(IntersectionAxis::EastWest));
        assert!(!inter.crosswalk_walk_active(IntersectionAxis::NorthSouth));

        inter.advance(10.5);
        assert_eq!(
            inter.phase_for(IntersectionAxis::NorthSouth),
            SignalPhase::Yellow
        );
        assert!(inter.phase_for(IntersectionAxis::NorthSouth).must_stop());

        inter.advance(3.0);
        // Now at 13.5s -> all-red window before EW turns green at 15.0s
        assert_eq!(
            inter.phase_for(IntersectionAxis::NorthSouth),
            SignalPhase::Red
        );
        assert_eq!(
            inter.phase_for(IntersectionAxis::EastWest),
            SignalPhase::Red
        );

        inter.advance(2.0);
        // Now at 15.5s -> EW is green, NS is red
        assert_eq!(
            inter.phase_for(IntersectionAxis::EastWest),
            SignalPhase::Green
        );
        assert_eq!(
            inter.phase_for(IntersectionAxis::NorthSouth),
            SignalPhase::Red
        );
    }

    #[test]
    fn test_red_light_stopping_crosswalk_yield_and_brake_lights() {
        let mut traffic = ZoneGraphTraffic::new(400.0);
        traffic.ambient_darkness = 0.8;
        let timing = SignalTiming {
            green_sec: 5.0,
            yellow_sec: 2.0,
            all_red_sec: 1.0,
        };
        // Start EW in Red (clock = 0.0)
        traffic.add_intersection(SignalizedIntersection::new(10, 100.0, 0.0, 0.0, timing));
        traffic.add_lane_stop(LaneSignalStop {
            lane_id: 1,
            intersection_id: 10,
            axis: IntersectionAxis::EastWest,
            stop_s_m: 60.0,
        });
        traffic.add_vehicle(TrafficVehicle::new(
            1,
            1,
            IntersectionAxis::EastWest,
            35.0,
            14.0,
        ));

        for _ in 0..80 {
            traffic.step(0.05);
        }
        let v = &traffic.vehicles[0];
        assert!(
            v.s_m <= 60.5,
            "vehicle should stop before red stop line at 60m, got s={}",
            v.s_m
        );
        assert!(
            v.speed_mps < 0.5,
            "vehicle should be stopped at red light, speed={}",
            v.speed_mps
        );
        assert!(v.lights.brake_lights_on);
        assert!((v.lights.taillight_intensity - 1.0).abs() < 1e-4);
        assert!(v.lights.headlight_intensity > 0.8);

        // Now test crosswalk yield on lane 2
        let mut cw = CrosswalkYieldZone::new(1, 2, 50.0, 56.0);
        cw.pedestrian_present = true;
        traffic.add_crosswalk(cw);
        traffic.add_vehicle(TrafficVehicle::new(
            2,
            2,
            IntersectionAxis::NorthSouth,
            25.0,
            12.0,
        ));
        for _ in 0..60 {
            traffic.step(0.05);
        }
        let v2 = traffic.vehicles.iter().find(|v| v.id == 2).unwrap();
        assert!(
            v2.s_m <= 46.5,
            "vehicle should yield before crosswalk, got s={}",
            v2.s_m
        );
        assert!(v2.speed_mps < 0.6);
    }

    #[test]
    fn test_diverse_asset_roster_paths_and_header_inspection() {
        let roster = DiverseAssetRoster::default();
        assert!(roster.entries().len() >= 25);

        let required_ids = [
            "raingame/bus",
            "raingame/guagua",
            "raingame/costa",
            "raingame/farol",
            "raingame/resident_0",
            "raingame/resident_6",
            "fernbank/andreas_graphene",
            "fernbank/andreas_xirtus",
            "fernbank/athletic_man_rigged",
            "fernbank/casual_woman_rigged",
            "fernbank/traditional_robed_rigged",
            "fernbank/hawaiian_shirt_man_rig",
            "fernbank/retro_runner_rigged",
            "fernbank/city_dodge_challenger",
            "fernbank/city_bmw1m",
            "fernbank/coastal_yacht",
            "suprasurfer/crew-jett",
            "suprasurfer/island_tree_01",
        ];
        for id in required_ids {
            let entry = roster
                .get(id)
                .unwrap_or_else(|| panic!("missing roster id {id}"));
            let path = roster.resolve_path(entry);
            assert!(
                path.to_string_lossy().ends_with(entry.relative_path),
                "unexpected path {:?} for {id}",
                path
            );
        }

        // Synthetic FPSKIN01 header test
        let mut fpa = Vec::from(*b"FPSKIN01");
        fpa.extend_from_slice(&1u32.to_le_bytes());
        fpa.extend_from_slice(&1234u32.to_le_bytes());
        fpa.extend_from_slice(&5678u32.to_le_bytes());
        fpa.extend_from_slice(&40u32.to_le_bytes());
        assert_eq!(
            parse_asset_header(&fpa, AssetFormat::FpaSkin01),
            Some(AssetMetadata::FpaSkin01 {
                version: 1,
                vertex_count: 1234,
                index_count: 5678,
                bone_count: 40,
                byte_len: 24,
            })
        );

        // Synthetic GLB header test
        let mut glb = Vec::from(*b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&1024u32.to_le_bytes());
        glb.extend_from_slice(&256u32.to_le_bytes());
        glb.extend_from_slice(b"JSON");
        assert_eq!(
            parse_asset_header(&glb, AssetFormat::Glb),
            Some(AssetMetadata::Glb {
                version: 2,
                total_length: 1024,
                json_chunk_len: 256,
                byte_len: 20,
            })
        );
    }

    #[test]
    fn test_diegetic_hud_bounds_quads_and_formatting() {
        let mut hud = DiegeticHudState {
            speed_kmh: 999.0,
            gear: 9,
            in_vehicle: true,
            crush: CrushZones {
                front_left: -0.5,
                front_center: 0.75,
                front_right: 1.5,
                ..Default::default()
            },
            weather_label: "Aegean Squall".to_string(),
            time_of_day_label: "21:15 Dusk".to_string(),
            wanted_stars: 9,
            compass_alert_bearing_deg: 405.0,
            compass_alert_intensity: 1.8,
            relays_tuned: 3,
            relays_total: 5,
            casebook_clues: 4,
            casebook_total: 5,
            context_prompt: Some(ContextPrompt::TuneRelay),
            viewfinder: PhotoViewfinder {
                active: true,
                zoom_x: 4.5,
                exposure_ev: -0.5,
                subject_locked: true,
            },
            atlas: StreetAtlasState {
                expanded_atlas: false,
                player_world_xz: [120.0, -340.0],
                player_heading_deg: 90.0,
                zoom_level: 1.5,
            },
        };

        let s = hud.sanitized();
        assert!((s.speed_kmh - 420.0).abs() < 1e-4);
        assert_eq!(s.gear, 6);
        assert_eq!(s.wanted_stars, 5);
        assert!((s.compass_alert_bearing_deg - 45.0).abs() < 1e-4);
        assert!((s.compass_alert_intensity - 1.0).abs() < 1e-4);

        let zones = s.crush.clamped_zones();
        assert_eq!(zones[0], ("FL", 0.0));
        assert_eq!(zones[1], ("FC", 0.75));
        assert_eq!(zones[2], ("FR", 1.0));

        hud.toggle_atlas();
        assert!(hud.atlas.expanded_atlas);

        let quads = hud.build_overlay_quads();
        assert!(quads.iter().any(|q| q.tag == "street_atlas_panel"));
        assert!(quads.iter().any(|q| q.tag == "compass_alert_arc"));
        assert_eq!(
            quads.iter().filter(|q| q.tag == "crush_zone_bar").count(),
            8
        );
        assert_eq!(quads.iter().filter(|q| q.tag == "wanted_star").count(), 5);
        for q in &quads {
            assert!(q.x >= 0.0 && q.x <= 1.0);
            assert!(q.y >= 0.0 && q.y <= 1.0);
            assert!(q.w > 0.0 && q.h > 0.0);
        }

        let summary = hud.format_ascii_summary();
        assert!(summary.contains("420 km/h"));
        assert!(summary.contains("GEAR 6"));
        assert!(summary.contains("RELAY 3/5"));
        assert!(summary.contains("CASEBOOK 4/5"));
        assert!(summary.contains("[E] Tune Relay"));
        assert!(summary.contains("VIEWFINDER 4.5x"));
        assert!(summary.contains("OPEN"));
    }
}
