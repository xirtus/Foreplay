// SPDX-License-Identifier: MPL-2.0
//! Fernbank `raingame` District (`fernbank_raingame`): Classical-1950s Greek Island Remake.
//!
//! Built directly on Fernbank's native `MPL-2.0` systems (`fernbank_vehicles`, `fernbank_zones`,
//! `fernbank_world_props`, `fernbank_vfx_pass`, `fernbank_hud`, and `hyper_actor`/`hyper_residents`
//! skeletal animation).
//!
//! Learns directly from `j3games/raingame` (Havana & East Berlin) with minimal Athenaion
//! coastal ruin inspiration:
//! - Greek island coastal headland & hillside topography centered at `[420.0, 4.0, -280.0]`
//! - Winding 1950s cobblestone alleys, coastal seawall road & hillside switchback
//! - Street-crown & cloggable storm-grate `StormDrainageField` -> NASA Horne tire hydroplaning
//! - 4-wheel road-bump/cobble/curb micro-relief feeding `fernbank_vehicles` suspension & crush
//! - 5 enterable 1950s Greek venues with exterior stone stairways & 5 rooftop radio relays
//! - Destructible street props (amphorae, café tables, olive crates, streetlamps, bollards)
//! - Cooperative AI traffic (`H` flag-down, `F` swap) & field camera/casebook (`I`/`U`/`K`)

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use crate::fernbank_sports::{SportPropMesh, SportPropVertex};

/// World-space center of the Fernbank Aegean `raingame` district (`[x, y, z]` meters).
pub const RAINGAME_ISLAND_ORIGIN: [f32; 3] = [420.0, 4.0, -280.0];

/// Radius of the playable island headland district (meters).
pub const RAINGAME_ISLAND_RADIUS_M: f32 = 165.0;

/// Fast floor height hint for `hyper::session` when the player is inside the island district.
#[must_use]
pub fn island_floor_hint(x: f32, z: f32) -> Option<f32> {
    let dist = (x - RAINGAME_ISLAND_ORIGIN[0]).hypot(z - RAINGAME_ISLAND_ORIGIN[2]);
    if dist <= RAINGAME_ISLAND_RADIUS_M {
        Some(FernbankRaingameMode::island_ground_height(x, z))
    } else {
        None
    }
}

#[inline]
fn hash2(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut n = (ix.wrapping_mul(374_761_393))
        .wrapping_add(iz.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041) as i32);
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    let u = ((n ^ (n >> 16)) as u32) & 0x00ff_ffff;
    u as f32 / 16_777_215.0
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn v3_norm(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Mediterranean weather presets cycled with `KeyG`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AegeanWeatherPreset {
    #[default]
    AegeanSun,
    GoldenHaze,
    AegeanStorm,
    PostRainSunset,
}

impl AegeanWeatherPreset {
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::AegeanSun => Self::GoldenHaze,
            Self::GoldenHaze => Self::AegeanStorm,
            Self::AegeanStorm => Self::PostRainSunset,
            Self::PostRainSunset => Self::AegeanSun,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AegeanSun => "AEGEAN SUN",
            Self::GoldenHaze => "GOLDEN HAZE",
            Self::AegeanStorm => "AEGEAN STORM",
            Self::PostRainSunset => "POST-RAIN SUNSET",
        }
    }

    #[must_use]
    pub const fn target_rain(self) -> f32 {
        match self {
            Self::AegeanSun => 0.0,
            Self::GoldenHaze => 0.12,
            Self::AegeanStorm => 1.0,
            Self::PostRainSunset => 0.18,
        }
    }

    #[must_use]
    pub const fn target_wetness(self) -> f32 {
        match self {
            Self::AegeanSun => 0.08,
            Self::GoldenHaze => 0.30,
            Self::AegeanStorm => 1.0,
            Self::PostRainSunset => 0.82,
        }
    }
}

/// A connected winding street segment on the Greek island headland.
#[derive(Clone, Debug)]
pub struct IslandStreetSegment {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub half_width_m: f32,
    pub is_cobble: bool,
}

/// A 1950s Greek Old Town building lot (with optional enterable venue & rooftop relay).
#[derive(Clone, Debug)]
pub struct IslandBuilding {
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub yaw_rad: f32,
    pub wall_color: [f32; 3],
    pub roof_color: [f32; 3],
    pub is_ruin_colonnade: bool,
}

/// Enterable 1950s Greek shop/venue with exterior stone stairs & rooftop radio relay.
#[derive(Clone, Debug)]
pub struct IslandVenueRelay {
    pub name: &'static str,
    pub door_pos: [f32; 3],
    pub stair_start: [f32; 3],
    pub stair_end: [f32; 3],
    pub roof_center: [f32; 3],
    pub roof_half_xz: [f32; 2],
    pub relay_pos: [f32; 3],
    pub tuned: bool,
    pub photographed: bool,
}

/// Destructible 1950s Greek street prop (amphora, café table, crate, streetlamp, bollard).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslandPropKind {
    TerracottaAmphora,
    TavernaTable,
    OliveCrate,
    WroughtStreetLamp,
    StoneBollard,
}

#[derive(Clone, Debug)]
pub struct IslandReactiveProp {
    pub kind: IslandPropKind,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw_rad: f32,
    pub tilt_rad: f32,
    pub radius_m: f32,
    pub height_m: f32,
    pub intact: bool,
}

#[derive(Clone, Debug)]
pub struct IslandDebrisShard {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub size: f32,
    pub color: [f32; 3],
    pub life_s: f32,
}

/// AI traffic vehicle cruising the winding island roads (can be flagged down with `H`).
#[derive(Clone, Debug)]
pub struct IslandTrafficCar {
    pub pos: [f32; 3],
    pub yaw_rad: f32,
    pub speed_mps: f32,
    pub seg_idx: usize,
    pub seg_t: f32,
    pub dir: f32,
    pub color: [f32; 3],
    pub flagged_timer_s: f32,
}

/// VFX event emitted by `FernbankRaingameMode` for `fernbank_vfx_pass`.
#[derive(Clone, Debug)]
pub struct RaingameVfxEvent {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub color: [f32; 3],
    pub lifetime_s: f32,
}

/// Complete Fernbank-native `raingame` Greek island district simulation & geometry exporter.
#[derive(Clone, Debug)]
pub struct FernbankRaingameMode {
    pub weather: AegeanWeatherPreset,
    pub rain_intensity: f32,
    pub surface_wetness: f32,
    pub grate_clog_factor: f32,
    pub time_s: f32,
    pub streets: Vec<IslandStreetSegment>,
    pub buildings: Vec<IslandBuilding>,
    pub venues: Vec<IslandVenueRelay>,
    pub props: Vec<IslandReactiveProp>,
    pub shards: Vec<IslandDebrisShard>,
    pub traffic: Vec<IslandTrafficCar>,
    pub vfx_queue: Vec<RaingameVfxEvent>,
    pub field_camera_open: bool,
    pub casebook_open: bool,
    pub last_status_banner: String,
    static_meshes: Vec<SportPropMesh>,
}

impl Default for FernbankRaingameMode {
    fn default() -> Self {
        Self::new()
    }
}

impl FernbankRaingameMode {
    /// Build the 1950s Greek Island `raingame` district at [`RAINGAME_ISLAND_ORIGIN`].
    #[must_use]
    pub fn new() -> Self {
        let ox = RAINGAME_ISLAND_ORIGIN[0];
        let oz = RAINGAME_ISLAND_ORIGIN[2];

        // 1. Connected winding street loop + Old Town alleys + hillside switchback.
        let waypoints: &[[f32; 2]] = &[
            [ox - 92.0, oz + 54.0], // 0: West Seawall
            [ox - 46.0, oz + 64.0], // 1: Harbor Quay West
            [ox + 6.0, oz + 60.0],  // 2: Agora Harbor Plaza
            [ox + 58.0, oz + 50.0], // 3: Kafeneio Corner
            [ox + 92.0, oz + 18.0], // 4: East Coastal Bend
            [ox + 84.0, oz - 34.0], // 5: Hillside Switchback Low
            [ox + 36.0, oz - 68.0], // 6: Acropolis Colonnade Spur
            [ox - 24.0, oz - 62.0], // 7: Old Town Upper Alley
            [ox - 74.0, oz - 28.0], // 8: West Terrace
            [ox - 94.0, oz + 14.0], // 9: West Descent
        ];
        let mut streets = Vec::new();
        for i in 0..waypoints.len() {
            let a = waypoints[i];
            let b = waypoints[(i + 1) % waypoints.len()];
            streets.push(IslandStreetSegment {
                a,
                b,
                half_width_m: if i <= 4 { 5.4 } else { 4.2 },
                is_cobble: i >= 5,
            });
        }
        // Cross alleys through the Old Town.
        streets.push(IslandStreetSegment {
            a: waypoints[2],
            b: [ox + 4.0, oz - 2.0],
            half_width_m: 3.8,
            is_cobble: true,
        });
        streets.push(IslandStreetSegment {
            a: [ox + 4.0, oz - 2.0],
            b: waypoints[7],
            half_width_m: 3.8,
            is_cobble: true,
        });
        streets.push(IslandStreetSegment {
            a: waypoints[8],
            b: [ox + 4.0, oz - 2.0],
            half_width_m: 3.6,
            is_cobble: true,
        });
        streets.push(IslandStreetSegment {
            a: [ox + 4.0, oz - 2.0],
            b: waypoints[4],
            half_width_m: 3.8,
            is_cobble: true,
        });

        // 2. 5 Enterable 1950s Greek Venues + Exterior Stone Stairs + Rooftop Radio Relays.
        let venue_specs: &[(&str, f32, f32, f32, [f32; 3])] = &[
            (
                "Kafeneio Mariposa",
                ox + 22.0,
                oz + 44.0,
                0.15,
                [0.93, 0.88, 0.78],
            ),
            (
                "Radio Atelier",
                ox - 28.0,
                oz + 46.0,
                -0.10,
                [0.86, 0.72, 0.56],
            ),
            (
                "Photo Studio Helios",
                ox + 4.0,
                oz - 18.0,
                0.05,
                [0.89, 0.85, 0.76],
            ),
            (
                "Harbor Taverna",
                ox + 66.0,
                oz + 28.0,
                -0.55,
                [0.78, 0.52, 0.40],
            ),
            (
                "Agora Archive",
                ox - 44.0,
                oz - 24.0,
                0.40,
                [0.92, 0.90, 0.84],
            ),
        ];

        let mut buildings = Vec::new();
        let mut venues = Vec::new();
        for &(name, vx, vz, yaw, wall_color) in venue_specs {
            let base_y = Self::island_ground_height(vx, vz);
            let h = 5.6;
            let hw = 6.2;
            let hd = 5.2;
            buildings.push(IslandBuilding {
                center: [vx, base_y + h * 0.5, vz],
                half_extents: [hw, h * 0.5, hd],
                yaw_rad: yaw,
                wall_color,
                roof_color: [0.68, 0.31, 0.20],
                is_ruin_colonnade: false,
            });
            let roof_y = base_y + h;
            venues.push(IslandVenueRelay {
                name,
                door_pos: [vx, base_y, vz + hd + 1.4],
                stair_start: [vx + hw + 1.1, base_y, vz + hd],
                stair_end: [vx + hw + 1.1, roof_y, vz - hd + 1.2],
                roof_center: [vx, roof_y, vz],
                roof_half_xz: [hw, hd],
                relay_pos: [vx - 2.0, roof_y + 1.2, vz - 1.5],
                tuned: false,
                photographed: false,
            });
        }

        // Additional 1950s Greek Old Town houses & minimal hilltop Doric colonnade.
        let extra_lots: &[(f32, f32, f32, f32, f32, [f32; 3], bool)] = &[
            (
                ox - 64.0,
                oz + 44.0,
                5.2,
                4.8,
                5.0,
                [0.94, 0.91, 0.84],
                false,
            ),
            (
                ox - 54.0,
                oz + 8.0,
                5.5,
                4.6,
                6.2,
                [0.87, 0.78, 0.64],
                false,
            ),
            (
                ox + 38.0,
                oz + 10.0,
                5.4,
                4.4,
                5.4,
                [0.92, 0.86, 0.75],
                false,
            ),
            (
                ox + 56.0,
                oz - 16.0,
                5.0,
                4.6,
                5.8,
                [0.84, 0.66, 0.52],
                false,
            ),
            (
                ox - 18.0,
                oz - 44.0,
                5.6,
                4.4,
                5.2,
                [0.95, 0.92, 0.86],
                false,
            ),
            (
                ox + 16.0,
                oz - 48.0,
                5.2,
                4.4,
                5.2,
                [0.88, 0.82, 0.72],
                false,
            ),
            // Minimal Athenaion inspiration: weathered limestone Doric colonnade on the upper ridge.
            (
                ox + 36.0,
                oz - 92.0,
                10.5,
                6.5,
                6.4,
                [0.86, 0.83, 0.77],
                true,
            ),
        ];
        for &(bx, bz, hw, hd, h, wall_color, is_ruin) in extra_lots {
            let y = Self::island_ground_height(bx, bz);
            buildings.push(IslandBuilding {
                center: [bx, y + h * 0.5, bz],
                half_extents: [hw, h * 0.5, hd],
                yaw_rad: hash2(bx as i32, bz as i32, 7) * 0.35 - 0.17,
                wall_color,
                roof_color: [0.64, 0.29, 0.19],
                is_ruin_colonnade: is_ruin,
            });
        }

        // 3. Spawn 180+ destructible street props along street edges.
        let mut props = Vec::new();
        for (si, seg) in streets.iter().enumerate() {
            let dx = seg.b[0] - seg.a[0];
            let dz = seg.b[1] - seg.a[1];
            let len = dx.hypot(dz).max(1.0);
            let nx = -dz / len;
            let nz = dx / len;
            let steps = (len / 5.5).floor() as usize;
            for k in 1..steps {
                let t = k as f32 / steps as f32;
                for side in [-1.0_f32, 1.0_f32] {
                    if side < 0.0 && (si + k) % 2 == 1 {
                        continue;
                    }
                    let px = seg.a[0] + dx * t + nx * (seg.half_width_m + 0.85) * side;
                    let pz = seg.a[1] + dz * t + nz * (seg.half_width_m + 0.85) * side;
                    let py = Self::island_ground_height(px, pz);
                    let kind = match (si + k + usize::from(side > 0.0)) % 5 {
                        0 => IslandPropKind::TerracottaAmphora,
                        1 => IslandPropKind::TavernaTable,
                        2 => IslandPropKind::OliveCrate,
                        3 => IslandPropKind::WroughtStreetLamp,
                        _ => IslandPropKind::StoneBollard,
                    };
                    let (radius_m, height_m) = match kind {
                        IslandPropKind::TerracottaAmphora => (0.42, 0.95),
                        IslandPropKind::TavernaTable => (0.72, 0.78),
                        IslandPropKind::OliveCrate => (0.52, 0.65),
                        IslandPropKind::WroughtStreetLamp => (0.28, 3.6),
                        IslandPropKind::StoneBollard => (0.32, 0.85),
                    };
                    props.push(IslandReactiveProp {
                        kind,
                        pos: [px, py, pz],
                        vel: [0.0; 3],
                        yaw_rad: hash2(si as i32, k as i32, 19) * TAU,
                        tilt_rad: 0.0,
                        radius_m,
                        height_m,
                        intact: true,
                    });
                }
            }
        }

        // 4. Spawn 8 AI traffic cars cruising the island street loop.
        let car_palette: &[[f32; 3]] = &[
            [0.82, 0.24, 0.18], // 1950s Aegean crimson
            [0.18, 0.42, 0.68], // Mediterranean cobalt
            [0.88, 0.84, 0.72], // Ivory cream
            [0.24, 0.52, 0.36], // Olive green
            [0.84, 0.64, 0.22], // Taxi saffron
        ];
        let mut traffic = Vec::new();
        for i in 0..8usize {
            let seg_idx = i % 10;
            let seg = &streets[seg_idx];
            let seg_t = 0.25 + (i % 2) as f32 * 0.45;
            let x = seg.a[0] + (seg.b[0] - seg.a[0]) * seg_t;
            let z = seg.a[1] + (seg.b[1] - seg.a[1]) * seg_t;
            let yaw_rad = (seg.b[0] - seg.a[0]).atan2(seg.b[1] - seg.a[1]);
            traffic.push(IslandTrafficCar {
                pos: [x, Self::island_ground_height(x, z), z],
                yaw_rad,
                speed_mps: 9.5 + (i % 3) as f32 * 1.8,
                seg_idx,
                seg_t,
                dir: 1.0,
                color: car_palette[i % car_palette.len()],
                flagged_timer_s: 0.0,
            });
        }

        let mut mode = Self {
            weather: AegeanWeatherPreset::AegeanSun,
            rain_intensity: 0.0,
            surface_wetness: 0.08,
            grate_clog_factor: 0.22,
            time_s: 0.0,
            streets,
            buildings,
            venues,
            props,
            shards: Vec::new(),
            traffic,
            vfx_queue: Vec::new(),
            field_camera_open: false,
            casebook_open: false,
            last_status_banner:
                "Aegean Harbor — Press [F] to drive, [G] weather, [H] flag car, [E] tune relay"
                    .into(),
            static_meshes: Vec::new(),
        };
        mode.rebuild_static_meshes();
        mode
    }

    /// Raw Greek island hillside + coastal seawall elevation at `(x, z)` before street crown.
    #[must_use]
    pub fn island_ground_height(x: f32, z: f32) -> f32 {
        let ox = RAINGAME_ISLAND_ORIGIN[0];
        let oz = RAINGAME_ISLAND_ORIGIN[2];
        let dx = x - ox;
        let dz = z - oz;
        let dist = dx.hypot(dz);
        // Gentle coastal seawall at z > oz + 72, rising northward toward the Old Town & colonnade ridge.
        let north_rise = smoothstep(oz + 70.0, oz - 95.0, z) * 10.5;
        let ridge_mound = (-(dx * dx + (dz + 92.0) * (dz + 92.0)) / 4200.0).exp() * 4.5;
        let edge_fade = 1.0 - smoothstep(130.0, 170.0, dist);
        RAINGAME_ISLAND_ORIGIN[1] + (north_rise + ridge_mound) * edge_fade
    }

    /// Distance to nearest street segment + local transverse ratio (`0` = centerline, `1` = curb).
    #[must_use]
    pub fn nearest_street_info(&self, x: f32, z: f32) -> Option<(usize, f32, f32)> {
        let mut best: Option<(usize, f32, f32)> = None;
        for (idx, s) in self.streets.iter().enumerate() {
            let abx = s.b[0] - s.a[0];
            let abz = s.b[1] - s.a[1];
            let len2 = (abx * abx + abz * abz).max(1e-4);
            let t = (((x - s.a[0]) * abx + (z - s.a[1]) * abz) / len2).clamp(0.0, 1.0);
            let px = s.a[0] + abx * t;
            let pz = s.a[1] + abz * t;
            let d = (x - px).hypot(z - pz);
            let ratio = d / s.half_width_m.max(0.5);
            if best.is_none_or(|(_, bd, _)| d < bd) {
                best = Some((idx, d, ratio));
            }
        }
        best
    }

    /// Walkable floor height inside the Greek Island district (streets + exterior stairs + rooftops).
    #[must_use]
    pub fn walkable_floor_at(&self, pos: [f32; 3]) -> Option<f32> {
        let [x, y, z] = pos;
        let dist = (x - RAINGAME_ISLAND_ORIGIN[0]).hypot(z - RAINGAME_ISLAND_ORIGIN[2]);
        if dist > RAINGAME_ISLAND_RADIUS_M {
            return None;
        }
        let mut h = Self::island_ground_height(x, z);

        // Street crown & sunken roadside gutter.
        if let Some((idx, d, ratio)) = self.nearest_street_info(x, z) {
            if ratio <= 1.25 {
                let crown = if ratio <= 1.0 {
                    0.045 * (1.0 - ratio * ratio)
                } else {
                    -0.06 * (1.0 - ((ratio - 1.0) / 0.25))
                };
                h += crown;
                // Cobblestone & pothole micro-relief for 4-wheel suspension reaction.
                if self.streets[idx].is_cobble {
                    h += ((x * 2.4).sin() * (z * 2.4).cos()) * 0.025;
                } else if (d * 0.7).sin() > 0.92 {
                    h -= 0.035;
                }
            }
        }

        // Exterior stone stairs & walkable rooftops when player is elevated.
        for v in &self.venues {
            let sx = v.stair_end[0] - v.stair_start[0];
            let sz = v.stair_end[2] - v.stair_start[2];
            let slen2 = (sx * sx + sz * sz).max(1e-4);
            let t = (((x - v.stair_start[0]) * sx + (z - v.stair_start[2]) * sz) / slen2)
                .clamp(0.0, 1.0);
            let px = v.stair_start[0] + sx * t;
            let pz = v.stair_start[2] + sz * t;
            if (x - px).hypot(z - pz) <= 1.35 {
                let stair_y = v.stair_start[1] + (v.stair_end[1] - v.stair_start[1]) * t;
                if y + 1.2 >= stair_y {
                    h = h.max(stair_y);
                }
            }
            if (x - v.roof_center[0]).abs() <= v.roof_half_xz[0] + 0.3
                && (z - v.roof_center[2]).abs() <= v.roof_half_xz[1] + 0.3
                && y + 0.9 >= v.roof_center[1]
            {
                h = h.max(v.roof_center[1]);
            }
        }
        Some(h)
    }

    /// Water film depth in millimetres from rainfall + street-crown gutter runoff + storm-grate clog.
    #[must_use]
    pub fn water_film_mm_at(&self, x: f32, z: f32) -> f32 {
        let base = self.surface_wetness * 1.4 + self.rain_intensity * 4.2;
        if let Some((_, _, ratio)) = self.nearest_street_info(x, z) {
            let gutter = smoothstep(0.55, 1.0, ratio.min(1.0));
            let grate_pond = 1.0 + self.grate_clog_factor * 2.2;
            (base * (0.45 + 1.15 * gutter) * grate_pond).clamp(0.0, 14.0)
        } else {
            (base * 0.35).clamp(0.0, 6.0)
        }
    }

    /// NASA Horne hydroplaning traction factor (`1.0` = dry/full grip, `0.28` = severe hydroplaning).
    #[must_use]
    pub fn hydroplane_traction_factor(&self, x: f32, z: f32, speed_mps: f32) -> f32 {
        let film_mm = self.water_film_mm_at(x, z);
        if film_mm < 1.5 {
            return 1.0 - (self.surface_wetness * 0.14);
        }
        let horne_crit_mps = 4.627 * 32.0_f32.sqrt(); // ~26.2 m/s at 32 psi
        let ratio = (speed_mps.abs() / horne_crit_mps).clamp(0.0, 1.5);
        let film_weight = ((film_mm - 1.5) / 8.5).clamp(0.0, 1.0);
        (1.0 - 0.72 * film_weight * ratio * ratio).clamp(0.28, 1.0)
    }

    /// Cycle Mediterranean weather (`KeyG`).
    pub fn cycle_weather(&mut self) -> AegeanWeatherPreset {
        self.weather = self.weather.next();
        self.last_status_banner = format!("Weather: {}", self.weather.label());
        self.weather
    }

    /// Flag down the closest moving AI traffic car within 35 m (`KeyH`).
    pub fn flag_down_nearest_traffic(&mut self, player_pos: [f32; 3]) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (i, c) in self.traffic.iter().enumerate() {
            let d = (c.pos[0] - player_pos[0]).hypot(c.pos[2] - player_pos[2]);
            if d <= 35.0 && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        if let Some((idx, _)) = best {
            self.traffic[idx].flagged_timer_s = 24.0;
            self.last_status_banner =
                "Flagged down island car — press [F] to take the wheel!".into();
        }
        best.map(|(i, _)| i)
    }

    /// Take the wheel of a nearby flagged-down AI traffic car (`KeyF` cooperative handoff).
    pub fn take_flagged_traffic_car(&mut self, player_pos: [f32; 3]) -> Option<([f32; 3], f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, c) in self.traffic.iter().enumerate() {
            if c.flagged_timer_s <= 0.0 {
                continue;
            }
            let d = (c.pos[0] - player_pos[0]).hypot(c.pos[2] - player_pos[2]);
            if d <= 8.0 && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(idx, _)| {
            let c = &mut self.traffic[idx];
            let res = (c.pos, c.yaw_rad);
            c.flagged_timer_s = 0.0;
            // Respawn the swapped traffic car further down the loop.
            c.seg_idx = (c.seg_idx + 5) % 10;
            c.seg_t = 0.1;
            self.last_status_banner = "Took the wheel of island car!".into();
            res
        })
    }

    /// Interact (`KeyE`): tune nearby rooftop radio relay or inspect nearby venue.
    pub fn interact_near(&mut self, player_pos: [f32; 3]) -> Option<&'static str> {
        for v in &mut self.venues {
            let d_relay = (v.relay_pos[0] - player_pos[0]).hypot(v.relay_pos[2] - player_pos[2]);
            if d_relay <= 4.5 && (v.relay_pos[1] - player_pos[1]).abs() <= 3.0 {
                v.tuned = true;
                self.last_status_banner = format!("Tuned Rooftop Relay: {}", v.name);
                return Some(v.name);
            }
            let d_door = (v.door_pos[0] - player_pos[0]).hypot(v.door_pos[2] - player_pos[2]);
            if d_door <= 4.0 {
                self.last_status_banner =
                    format!("{} — Climb exterior stone stairs to the roof", v.name);
                return Some(v.name);
            }
        }
        None
    }

    /// Snap field camera evidence photo (`KeyU`).
    pub fn capture_evidence_photo(&mut self, player_pos: [f32; 3]) -> usize {
        for v in &mut self.venues {
            let d = (v.relay_pos[0] - player_pos[0]).hypot(v.relay_pos[2] - player_pos[2]);
            if d <= 38.0 {
                v.photographed = true;
            }
        }
        let count = self.venues.iter().filter(|v| v.photographed).count();
        self.last_status_banner = format!("Evidence Photo Saved ({count}/5 venues documented)");
        count
    }

    /// Fixed 120 Hz step: weather interpolation, AI traffic, prop shatter/shards, and rain/splash VFX.
    pub fn step_fixed_120hz(
        &mut self,
        dt: f32,
        player_pos: [f32; 3],
        vehicle_pos: Option<[f32; 3]>,
        vehicle_vel: Option<[f32; 3]>,
    ) -> f32 {
        self.time_s += dt;
        self.vfx_queue.clear();

        // Smooth weather transitions.
        let alpha = (dt * 1.2).min(1.0);
        self.rain_intensity += (self.weather.target_rain() - self.rain_intensity) * alpha;
        self.surface_wetness += (self.weather.target_wetness() - self.surface_wetness) * alpha;

        // Step AI traffic along street loop.
        for car in &mut self.traffic {
            if car.flagged_timer_s > 0.0 {
                car.flagged_timer_s = (car.flagged_timer_s - dt).max(0.0);
            } else {
                let seg = &self.streets[car.seg_idx];
                let dx = seg.b[0] - seg.a[0];
                let dz = seg.b[1] - seg.a[1];
                let len = dx.hypot(dz).max(1.0);
                car.seg_t += (car.speed_mps * dt * car.dir) / len;
                if car.seg_t >= 1.0 {
                    car.seg_t -= 1.0;
                    car.seg_idx = (car.seg_idx + 1) % 10;
                }
                let seg = &self.streets[car.seg_idx];
                car.pos[0] = seg.a[0] + (seg.b[0] - seg.a[0]) * car.seg_t;
                car.pos[2] = seg.a[1] + (seg.b[1] - seg.a[1]) * car.seg_t;
                car.pos[1] = Self::island_ground_height(car.pos[0], car.pos[2]);
                car.yaw_rad = (seg.b[0] - seg.a[0]).atan2(seg.b[1] - seg.a[1]);
            }
        }

        // Check vehicle collisions against destructible street props.
        let mut impact_impulse = 0.0_f32;
        if let (Some(vpos), Some(vvel)) = (vehicle_pos, vehicle_vel) {
            let speed = (vvel[0] * vvel[0] + vvel[2] * vvel[2]).sqrt();
            if speed > 1.2 {
                for p in &mut self.props {
                    if !p.intact {
                        continue;
                    }
                    let d = (p.pos[0] - vpos[0]).hypot(p.pos[2] - vpos[2]);
                    if d <= p.radius_m + 1.55 {
                        p.intact = false;
                        impact_impulse += speed * 0.25;
                        let shard_color = match p.kind {
                            IslandPropKind::TerracottaAmphora => [0.76, 0.36, 0.22],
                            IslandPropKind::TavernaTable => [0.58, 0.38, 0.22],
                            IslandPropKind::OliveCrate => [0.64, 0.48, 0.28],
                            IslandPropKind::WroughtStreetLamp => [0.22, 0.24, 0.26],
                            IslandPropKind::StoneBollard => [0.78, 0.76, 0.72],
                        };
                        for k in 0..5 {
                            let ang = (k as f32 / 5.0) * TAU + p.yaw_rad;
                            self.shards.push(IslandDebrisShard {
                                pos: [p.pos[0], p.pos[1] + 0.4, p.pos[2]],
                                vel: [
                                    vvel[0] * 0.45 + ang.cos() * 4.5,
                                    3.2 + (k as f32) * 0.8,
                                    vvel[2] * 0.45 + ang.sin() * 4.5,
                                ],
                                size: 0.14,
                                color: shard_color,
                                life_s: 4.0,
                            });
                        }
                        self.vfx_queue.push(RaingameVfxEvent {
                            position: [p.pos[0], p.pos[1] + 0.5, p.pos[2]],
                            velocity: [vvel[0] * 0.4, 3.5, vvel[2] * 0.4],
                            color: [2.8, 1.9, 0.8],
                            lifetime_s: 0.22,
                        });
                    }
                }
            }
        }

        // Step ballistic debris shards.
        for s in &mut self.shards {
            s.life_s -= dt;
            s.vel[1] -= 9.81 * dt;
            s.pos[0] += s.vel[0] * dt;
            s.pos[1] += s.vel[1] * dt;
            s.pos[2] += s.vel[2] * dt;
            let ground = Self::island_ground_height(s.pos[0], s.pos[2]);
            if s.pos[1] < ground + s.size {
                s.pos[1] = ground + s.size;
                if s.vel[1] < -0.5 {
                    s.vel[1] = -s.vel[1] * 0.35;
                    s.vel[0] *= 0.65;
                    s.vel[2] *= 0.65;
                } else {
                    s.vel = [0.0; 3];
                }
            }
        }
        self.shards.retain(|s| s.life_s > 0.0);

        // Emit rain streak VFX around player when storming.
        if self.rain_intensity > 0.15 {
            let count = (self.rain_intensity * 4.0) as usize;
            for i in 0..count {
                let h1 = hash2((self.time_s * 120.0) as i32 + i as i32, 11, 31) - 0.5;
                let h2 = hash2((self.time_s * 120.0) as i32, i as i32 + 29, 47) - 0.5;
                self.vfx_queue.push(RaingameVfxEvent {
                    position: [
                        player_pos[0] + h1 * 26.0,
                        player_pos[1] + 9.0,
                        player_pos[2] + h2 * 26.0,
                    ],
                    velocity: [-1.4, -18.0, 0.8],
                    color: [0.75, 0.88, 1.05],
                    lifetime_s: 0.28,
                });
            }
        }

        impact_impulse
    }

    /// Export static island ground, winding streets, buildings, colonnade, stairs & relays for `hyper_draw`.
    #[must_use]
    pub fn static_prop_meshes(&self) -> &[SportPropMesh] {
        &self.static_meshes
    }

    /// Export dynamic AI traffic cars, intact street props, and flying debris shards for `hyper_draw`.
    #[must_use]
    pub fn build_dynamic_meshes(&self) -> Vec<SportPropMesh> {
        let mut out = Vec::new();
        // Intact props (filter within 140m of district center; cheap & crisp).
        let mut prop_verts = Vec::new();
        let mut prop_indices = Vec::new();
        for p in &self.props {
            if !p.intact {
                continue;
            }
            let c = match p.kind {
                IslandPropKind::TerracottaAmphora => [0.76, 0.36, 0.22],
                IslandPropKind::TavernaTable => [0.56, 0.38, 0.22],
                IslandPropKind::OliveCrate => [0.64, 0.48, 0.28],
                IslandPropKind::WroughtStreetLamp => [0.18, 0.20, 0.22],
                IslandPropKind::StoneBollard => [0.78, 0.76, 0.72],
            };
            push_box_mesh(
                &mut prop_verts,
                &mut prop_indices,
                [p.pos[0], p.pos[1] + p.height_m * 0.5, p.pos[2]],
                [p.radius_m, p.height_m * 0.5, p.radius_m],
                p.yaw_rad,
                c,
                0.55,
                if p.kind == IslandPropKind::WroughtStreetLamp {
                    0.75
                } else {
                    0.05
                },
            );
        }
        for s in &self.shards {
            push_box_mesh(
                &mut prop_verts,
                &mut prop_indices,
                s.pos,
                [s.size, s.size * 0.6, s.size],
                s.life_s * 3.0,
                s.color,
                0.65,
                0.05,
            );
        }
        if !prop_indices.is_empty() {
            out.push(SportPropMesh {
                label: "raingame_props",
                vertices: prop_verts,
                indices: prop_indices,
            });
        }

        // AI traffic cars (1950s boxy Mediterranean coachwork).
        let mut car_verts = Vec::new();
        let mut car_indices = Vec::new();
        for c in &self.traffic {
            push_box_mesh(
                &mut car_verts,
                &mut car_indices,
                [c.pos[0], c.pos[1] + 0.62, c.pos[2]],
                [0.92, 0.38, 2.05],
                c.yaw_rad,
                c.color,
                0.18,
                0.35,
            );
            push_box_mesh(
                &mut car_verts,
                &mut car_indices,
                [c.pos[0], c.pos[1] + 1.15, c.pos[2]],
                [0.78, 0.28, 1.05],
                c.yaw_rad,
                [0.86, 0.88, 0.90],
                0.15,
                0.1,
            );
        }
        if !car_indices.is_empty() {
            out.push(SportPropMesh {
                label: "raingame_traffic",
                vertices: car_verts,
                indices: car_indices,
            });
        }
        out
    }

    fn rebuild_static_meshes(&mut self) {
        let mut ground_v = Vec::new();
        let mut ground_i = Vec::new();
        let ox = RAINGAME_ISLAND_ORIGIN[0];
        let oz = RAINGAME_ISLAND_ORIGIN[2];

        // 1. Island limestone & olive hillside mesh (36x36 grid).
        let n = 36usize;
        let span = 300.0;
        let step = span / n as f32;
        let x0 = ox - span * 0.5;
        let z0 = oz - span * 0.5;
        for iz in 0..=n {
            for ix in 0..=n {
                let x = x0 + ix as f32 * step;
                let z = z0 + iz as f32 * step;
                let y = Self::island_ground_height(x, z);
                let h_x = Self::island_ground_height(x + 1.0, z) - y;
                let h_z = Self::island_ground_height(x, z + 1.0) - y;
                let norm = v3_norm([-h_x, 1.0, -h_z]);
                let is_road = self
                    .nearest_street_info(x, z)
                    .is_some_and(|(_, _, r)| r <= 1.1);
                let col = if is_road {
                    [0.24, 0.24, 0.26]
                } else {
                    [0.62, 0.58, 0.46]
                };
                ground_v.push(SportPropVertex {
                    position: [x, y, z],
                    normal: norm,
                    uv: [x * 0.25, z * 0.25],
                    color: [col[0], col[1], col[2], 1.0],
                });
            }
        }
        for iz in 0..n {
            for ix in 0..n {
                let a = (iz * (n + 1) + ix) as u32;
                let b = a + 1;
                let c = a + (n + 1) as u32;
                let d = c + 1;
                ground_i.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        // 2. Winding road ribbons (crisp asphalt/cobble surface).
        for seg in &self.streets {
            let dx = seg.b[0] - seg.a[0];
            let dz = seg.b[1] - seg.a[1];
            let len = dx.hypot(dz).max(1.0);
            let nx = -dz / len;
            let nz = dx / len;
            let steps = (len / 4.0).ceil().max(2.0) as usize;
            let road_col = if seg.is_cobble {
                [0.44, 0.41, 0.37]
            } else {
                [0.18, 0.19, 0.21]
            };
            let base = ground_v.len() as u32;
            for k in 0..=steps {
                let t = k as f32 / steps as f32;
                let cx = seg.a[0] + dx * t;
                let cz = seg.a[1] + dz * t;
                let y = Self::island_ground_height(cx, cz) + 0.08;
                for side in [-1.0_f32, 1.0_f32] {
                    ground_v.push(SportPropVertex {
                        position: [
                            cx + nx * seg.half_width_m * side,
                            y,
                            cz + nz * seg.half_width_m * side,
                        ],
                        normal: [0.0, 1.0, 0.0],
                        uv: [t * 4.0, side * 0.5 + 0.5],
                        color: [road_col[0], road_col[1], road_col[2], 1.0],
                    });
                }
            }
            for k in 0..steps {
                let a = base + (k * 2) as u32;
                ground_i.extend_from_slice(&[a, a + 2, a + 1, a + 1, a + 2, a + 3]);
            }
        }

        // 3. 1950s Greek buildings, terracotta roofs, exterior stairs, relays & Doric colonnade.
        let mut bldg_v = Vec::new();
        let mut bldg_i = Vec::new();
        for b in &self.buildings {
            if b.is_ruin_colonnade {
                // Minimal Athenaion inspiration: 6 fluted-style limestone columns + architrave.
                for col_i in 0..6 {
                    let cx = b.center[0] - 8.0 + col_i as f32 * 3.2;
                    let cz = b.center[2] - 2.5;
                    let cy = Self::island_ground_height(cx, cz);
                    push_box_mesh(
                        &mut bldg_v,
                        &mut bldg_i,
                        [cx, cy + 3.0, cz],
                        [0.42, 3.0, 0.42],
                        0.0,
                        b.wall_color,
                        0.72,
                        0.0,
                    );
                }
                push_box_mesh(
                    &mut bldg_v,
                    &mut bldg_i,
                    [b.center[0], b.center[1] + 3.0, b.center[2] - 2.5],
                    [9.8, 0.55, 0.85],
                    0.0,
                    b.wall_color,
                    0.72,
                    0.0,
                );
            } else {
                push_box_mesh(
                    &mut bldg_v,
                    &mut bldg_i,
                    b.center,
                    b.half_extents,
                    b.yaw_rad,
                    b.wall_color,
                    0.78,
                    0.0,
                );
                // Terracotta roof cornice.
                push_box_mesh(
                    &mut bldg_v,
                    &mut bldg_i,
                    [
                        b.center[0],
                        b.center[1] + b.half_extents[1] + 0.35,
                        b.center[2],
                    ],
                    [b.half_extents[0] + 0.35, 0.35, b.half_extents[2] + 0.35],
                    b.yaw_rad,
                    b.roof_color,
                    0.75,
                    0.0,
                );
                // 1950s Greek shuttered windows, warm interior glow & wrought-iron balconies.
                let (sy, cy) = b.yaw_rad.sin_cos();
                for &side_x in &[-2.2_f32, 2.2_f32] {
                    let wx = b.center[0] + side_x * cy + (b.half_extents[2] + 0.08) * sy;
                    let wz = b.center[2] - side_x * sy + (b.half_extents[2] + 0.08) * cy;
                    // Warm lit window pane
                    push_box_mesh(
                        &mut bldg_v,
                        &mut bldg_i,
                        [wx, b.center[1] + 0.6, wz],
                        [0.55, 0.72, 0.06],
                        b.yaw_rad,
                        [0.95, 0.82, 0.48],
                        0.15,
                        0.0,
                    );
                    // Louvered wooden shutters (Aegean olive-green / cobalt)
                    for &sh_off in &[-0.74_f32, 0.74_f32] {
                        let sx = wx + sh_off * cy;
                        let sz = wz - sh_off * sy;
                        push_box_mesh(
                            &mut bldg_v,
                            &mut bldg_i,
                            [sx, b.center[1] + 0.6, sz],
                            [0.20, 0.74, 0.08],
                            b.yaw_rad,
                            [0.18, 0.36, 0.28],
                            0.68,
                            0.0,
                        );
                    }
                }
                // Striped shop awning on ground floor front
                let ax = b.center[0] + (b.half_extents[2] + 1.0) * sy;
                let az = b.center[2] + (b.half_extents[2] + 1.0) * cy;
                push_box_mesh(
                    &mut bldg_v,
                    &mut bldg_i,
                    [ax, b.center[1] - b.half_extents[1] + 2.5, az],
                    [b.half_extents[0] * 0.75, 0.14, 1.1],
                    b.yaw_rad,
                    [0.16, 0.42, 0.74],
                    0.75,
                    0.0,
                );
            }
        }

        // 4. Harbor Seawall, Stone Pier, Marble Agora Fountain & Cypress/Olive Trees.
        // Southern Harbor Seawall
        let seawall_y = Self::island_ground_height(ox, oz + 74.0);
        push_box_mesh(
            &mut bldg_v,
            &mut bldg_i,
            [ox, seawall_y + 0.45, oz + 74.0],
            [98.0, 0.75, 1.4],
            0.0,
            [0.76, 0.73, 0.66],
            0.78,
            0.0,
        );
        // Stone Harbor Pier jutting into the Aegean Sea
        push_box_mesh(
            &mut bldg_v,
            &mut bldg_i,
            [ox + 6.0, seawall_y + 0.15, oz + 90.0],
            [4.5, 0.45, 16.0],
            0.0,
            [0.70, 0.66, 0.58],
            0.80,
            0.0,
        );
        // Marble Agora Fountain Plaza centerpiece
        let fy = Self::island_ground_height(ox + 6.0, oz + 34.0);
        push_box_mesh(
            &mut bldg_v,
            &mut bldg_i,
            [ox + 6.0, fy + 0.35, oz + 34.0],
            [4.2, 0.35, 4.2],
            0.0,
            [0.92, 0.90, 0.86],
            0.28,
            0.0,
        );
        push_box_mesh(
            &mut bldg_v,
            &mut bldg_i,
            [ox + 6.0, fy + 0.55, oz + 34.0],
            [3.4, 0.18, 3.4],
            0.0,
            [0.14, 0.66, 0.78],
            0.08,
            0.0,
        );
        push_box_mesh(
            &mut bldg_v,
            &mut bldg_i,
            [ox + 6.0, fy + 1.5, oz + 34.0],
            [0.55, 1.1, 0.55],
            0.0,
            [0.94, 0.92, 0.88],
            0.25,
            0.0,
        );
        // Mediterranean Cypress & Olive Trees along hillside & plaza
        let tree_spots: &[(f32, f32, bool)] = &[
            (ox - 12.0, oz + 32.0, true),
            (ox + 24.0, oz + 30.0, false),
            (ox - 38.0, oz + 22.0, true),
            (ox + 48.0, oz - 4.0, false),
            (ox + 22.0, oz - 74.0, true),
            (ox + 50.0, oz - 74.0, true),
            (ox - 6.0, oz - 70.0, false),
            (ox - 66.0, oz - 12.0, true),
            (ox + 78.0, oz + 4.0, false),
            (ox - 82.0, oz + 34.0, true),
        ];
        for &(tx, tz, is_cypress) in tree_spots {
            let ty = Self::island_ground_height(tx, tz);
            // Trunk
            push_box_mesh(
                &mut bldg_v,
                &mut bldg_i,
                [tx, ty + 1.4, tz],
                [0.22, 1.4, 0.22],
                0.0,
                [0.36, 0.25, 0.16],
                0.88,
                0.0,
            );
            if is_cypress {
                push_box_mesh(
                    &mut bldg_v,
                    &mut bldg_i,
                    [tx, ty + 4.6, tz],
                    [0.75, 2.8, 0.75],
                    0.0,
                    [0.12, 0.28, 0.16],
                    0.82,
                    0.0,
                );
            } else {
                push_box_mesh(
                    &mut bldg_v,
                    &mut bldg_i,
                    [tx, ty + 3.2, tz],
                    [1.9, 1.2, 1.9],
                    0.4,
                    [0.34, 0.44, 0.28],
                    0.85,
                    0.0,
                );
            }
        }
        // Exterior stairs & rooftop relay masts.
        for v in &self.venues {
            let steps = 8usize;
            for s in 0..steps {
                let t = (s as f32 + 0.5) / steps as f32;
                let sx = v.stair_start[0] + (v.stair_end[0] - v.stair_start[0]) * t;
                let sy = v.stair_start[1] + (v.stair_end[1] - v.stair_start[1]) * t;
                let sz = v.stair_start[2] + (v.stair_end[2] - v.stair_start[2]) * t;
                push_box_mesh(
                    &mut bldg_v,
                    &mut bldg_i,
                    [sx, sy - 0.18, sz],
                    [0.95, 0.18, 0.55],
                    0.0,
                    [0.78, 0.75, 0.70],
                    0.80,
                    0.0,
                );
            }
            push_box_mesh(
                &mut bldg_v,
                &mut bldg_i,
                v.relay_pos,
                [0.25, 1.2, 0.25],
                0.0,
                [0.85, 0.22, 0.16],
                0.35,
                0.70,
            );
        }

        self.static_meshes = vec![
            SportPropMesh {
                label: "raingame_island_terrain",
                vertices: ground_v,
                indices: ground_i,
            },
            SportPropMesh {
                label: "raingame_buildings",
                vertices: bldg_v,
                indices: bldg_i,
            },
        ];
    }
}

#[allow(clippy::too_many_arguments)]
fn push_box_mesh(
    verts: &mut Vec<SportPropVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    half: [f32; 3],
    yaw_rad: f32,
    color: [f32; 3],
    _roughness: f32,
    _metallic: f32,
) {
    let (sy, cy) = yaw_rad.sin_cos();
    let xf = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        [
            center[0] + lx * cy + lz * sy,
            center[1] + ly,
            center[2] - lx * sy + lz * cy,
        ]
    };
    let nf =
        |nx: f32, ny: f32, nz: f32| -> [f32; 3] { [nx * cy + nz * sy, ny, -nx * sy + nz * cy] };
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 1.0, 0.0],
            [
                [-half[0], half[1], -half[2]],
                [half[0], half[1], -half[2]],
                [half[0], half[1], half[2]],
                [-half[0], half[1], half[2]],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-half[0], -half[1], half[2]],
                [half[0], -half[1], half[2]],
                [half[0], -half[1], -half[2]],
                [-half[0], -half[1], -half[2]],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [-half[0], -half[1], half[2]],
                [-half[0], half[1], half[2]],
                [half[0], half[1], half[2]],
                [half[0], -half[1], half[2]],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [half[0], -half[1], -half[2]],
                [half[0], half[1], -half[2]],
                [-half[0], half[1], -half[2]],
                [-half[0], -half[1], -half[2]],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [half[0], -half[1], half[2]],
                [half[0], half[1], half[2]],
                [half[0], half[1], -half[2]],
                [half[0], -half[1], -half[2]],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-half[0], -half[1], -half[2]],
                [-half[0], half[1], -half[2]],
                [-half[0], half[1], half[2]],
                [-half[0], -half[1], half[2]],
            ],
        ),
    ];
    for (n, corners) in faces {
        let base = verts.len() as u32;
        let wn = nf(n[0], n[1], n[2]);
        for (ui, c) in corners.iter().enumerate() {
            let p = xf(c[0], c[1], c[2]);
            verts.push(SportPropVertex {
                position: p,
                normal: wn,
                uv: [(ui & 1) as f32, ((ui >> 1) & 1) as f32],
                color: [color[0], color[1], color[2], 1.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn island_district_spawns_streets_venues_props_and_traffic() {
        let mode = FernbankRaingameMode::new();
        assert!(mode.streets.len() >= 14);
        assert_eq!(mode.venues.len(), 5);
        assert!(mode.props.len() >= 100);
        assert_eq!(mode.traffic.len(), 8);
        assert!(!mode.static_prop_meshes().is_empty());
    }

    #[test]
    fn storm_weather_increases_water_film_and_reduces_hydroplane_traction() {
        let mut mode = FernbankRaingameMode::new();
        let dry_grip = mode.hydroplane_traction_factor(
            RAINGAME_ISLAND_ORIGIN[0],
            RAINGAME_ISLAND_ORIGIN[2] + 60.0,
            28.0,
        );
        mode.weather = AegeanWeatherPreset::AegeanStorm;
        for _ in 0..240 {
            mode.step_fixed_120hz(1.0 / 60.0, RAINGAME_ISLAND_ORIGIN, None, None);
        }
        let wet_grip = mode.hydroplane_traction_factor(
            RAINGAME_ISLAND_ORIGIN[0],
            RAINGAME_ISLAND_ORIGIN[2] + 60.0,
            28.0,
        );
        assert!(wet_grip < dry_grip);
    }

    #[test]
    fn vehicle_impact_shatters_props_into_shards() {
        let mut mode = FernbankRaingameMode::new();
        let p0 = mode.props[0].pos;
        let initial_intact = mode.props.iter().filter(|p| p.intact).count();
        let imp = mode.step_fixed_120hz(1.0 / 60.0, p0, Some(p0), Some([18.0, 0.0, 0.0]));
        let after_intact = mode.props.iter().filter(|p| p.intact).count();
        assert!(imp > 0.0);
        assert!(after_intact < initial_intact);
        assert!(!mode.shards.is_empty());
    }
}
