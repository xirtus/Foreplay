// SPDX-License-Identifier: MPL-2.0
//! Playable Interactive 3D Game Binary (`starlight-play`) for **The Vibe (Project Starlight — KOTOR 3)**.
//!
//! Powered natively by Foreplay's promoted AAA engines + Apple Metal / `wgpu 30` + `winit 0.30`:
//! - **Waldaria (Forest Waterfall Canyon):** Real promoted `foreplay_player::rainline::{World, Graphics, View, Mesh, Vertex}`
//!   with dappled Hornbeam/beech/fern botanical forest, 1K PBR mossy RockForge boulders, Causeway road/bridge,
//!   2048² soft shadows, and **real GPU Neptune waterfall** (`ShallowWaterGrid` + `FluidWaterfallStreaksGpu` +
//!   `FluidParticlesGpu::plunge_pool_boil` + `FluidSprayVolume` billowing mist + `JerlovWaterOptics` refractive creek).
//! - **Ahto Pacific / Earth Coastal Pier:** Real promoted `foreplay_player::fernbank_island::{IslandState, renderer::IslandRenderer}`
//!   with all-in-one built-in coastal mechanics (`step_mechanics`: walking, swimming/diving, SupraSurfer barrel surfing,
//!   wingsuit flight, driving, boating) + custom-uploaded **Platinum Dove Exterior** (slot 0), **Star Light** (slot 1),
//!   and **Bramble** (slot 2).
//! - **Platinum Dove Interior & Helios Dust Canyons:** `starlight_kotor::renderer_pbr::PbrRenderer`.
//! - **All 6 Live KOTOR 3 Systems:**
//!   1. `StarlightAnimRigSet::canonical()` (`15` actors, `8` `FPCLIPS1` clips + ARKit-52 facial weights)
//!   2. Live 120 Hz `StarlightBallisticCombatBridge` + real world `SiskoObstacle`s + `SiskoHitDeliveryGate`
//!   3. Live 18-planet `GalaxyDialogueCatalog` + 3-phase `DobraiBossState` + `foreplay-ai` `StarlightEnemyAi`
//!   4. All `7/7` `TekkaJemActionState` action pillars
//!   5. Live 48 kHz CPAL Harmonix `StarlightAudioEngine` (5-stem conductor + acoustic portal LPF)
//!   6. Live `foreplay-net` 2–4P UDP Drop-In Co-Op (`--coop-host`, `--coop-join`, `--coop-loopback-smoke`)
//! - **Pixel-Crisp Pure-Rust 5×7 RGBA KOTOR 3 HUD Compositor** overlaid cleanly onto Rainline, Fernbank,
//!   and Platinum Dove frames with zero bilinear blur.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::f32::consts::{PI, TAU};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};
use foreplay_core::rock_forge::{RockArchetype, RockForgeConfig, RockForgeGenerator, RockForgeMesh};
use foreplay_core::shared_anim::{AnimActionState, SharedAnimOutput};
use foreplay_fps::sisko_bridge::{SiskoHitZone, SiskoObstacle, SiskoSurfaceMaterial};
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_net::{CompactReplayFrame, InviteRelayDirectory};
use foreplay_player::fernbank_island::{
    self,
    gameplay::InputState as FernbankInputState,
    renderer::IslandRenderer,
    types::{
        CameraFrame as FernbankCameraFrame, DynamicInstance as FernbankDynamicInstance,
        IslandVertex, MAT_MOUNTED_VEHICLE, MAT_VEHICLE_PAINT, PLUNGE_POOL_POS, PlayMode,
        SURF_COVE_POS,
    },
};
use foreplay_player::rainline::{
    Graphics as RainlineGraphics, Mesh as RainlineMesh, Vertex as RainlineVertex,
    View as RainlineView, World as RainlineWorld,
};
use foreplay_rpg::kotor_immersive::{D20CombatantStats, SavingThrowBonuses};
use foreplay_rpg::kotor_modules::{
    DisplayNameMode, FmodAreaPackage, WalkmeshSurfaceKind, WalkmeshTriangle,
};
use image::RgbaImage;
use serde::Serialize;
use starlight_kotor::audio_harmonix::{
    AcousticEnvironmentPreset, ConcertSetPiece, StarlightAudioEngine, StarlightSfxKind,
};
use starlight_kotor::campaign_quests::{StarlightCampaign, StarlightSaveV3};
use starlight_kotor::combat::{
    DobraiBossPhase, DobraiBossState, EnemyTacticalIntent, StarlightEnemyAi, TekkaJemActionCommand,
    TekkaJemActionState,
};
use starlight_kotor::coop_net::{
    CoopControlPacket, STARLIGHT_MAX_COOP_PLAYERS, StarlightCoopSession,
    run_loopback_coop_session_verified,
};
use starlight_kotor::galaxy_worlds_tier2::all_17_galaxy_planet_scenes;
use starlight_kotor::persona_cast::CookedMeshCache;
use starlight_kotor::platinum_dove_interior::{
    MAT_CANOPY_GLASS, MAT_CHROME_ACCENT, MAT_DECK_PLATE, MAT_EMISSIVE_AMBER, MAT_HOLO_CYAN,
    MAT_LOUNGE_CARPET, MAT_PLATINUM_HULL, MAT_WARM_WOOD, build_enclosed_cabin_shell,
    build_platinum_dove_ebon_hawk_package, build_platinum_dove_procedural_geometry,
};
use starlight_kotor::procedural_worlds::{ProceduralPlanetCook, cook_helios_dust_canyons};
use starlight_kotor::renderer_pbr::{
    DecodedRgbaImage, DialogueChoiceHud, DialogueHudState, GalaxyPlanetHud, GpuMeshBatch,
    GpuVertex, MAT_ID_DESERT_SAND, MAT_ID_EMISSIVE_FX, MAT_ID_STARSHIP_METAL,
    MAT_ID_TERRAIN_ROCK_MOSS, MAT_ID_TEXTURED_GLB, MaterialTextures, MeshBatch, MinimapBlip,
    MinimapRoomRect, PartyMemberHud, PbrRenderer, SceneUniforms, StarlightHudState,
    append_beam_segment, compute_directional_light_vp, make_camera_uniforms,
    measure_frame_stats, stitch_contact_sheet_4x2, water_uniforms_from_state,
};
use starlight_kotor::runtime_bridge::{
    CombatantSpatialProxy, StarlightAnimRigSet, StarlightBallisticCombatBridge,
    StarlightWeaponPreset,
};
use starlight_kotor::universe::jump_planet;
use starlight_kotor::vibe::{
    GalaxyDialogueCatalog, GalaxyDialogueEntry, apply_dialogue_reply_consequences,
    build_galaxy_dialogue_catalog, vibe_polarity,
};
use starlight_kotor::world_water::WaterBiomeKind;
use starlight_kotor::{SIM_DT, StarlightGameState};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const DEFAULT_WIDTH: u32 = 1280;
const DEFAULT_HEIGHT: u32 = 720;
const QUICKSAVE_PATH: &str = "/tmp/starlight_quicksave_v3.json";
const DOBRAI_ACTOR_ID: &str = "dobrai_boss";

// Rainline shader surface IDs (`crates/foreplay-player/src/bin/rainline/environment.wgsl`):
// - `74`: exact vertex-colored PBR (`Material(v.color, face, 0.79)`), supports HDR glow (>1.0) + 2048² shadows
// - `36`: vertex-colored smooth component with per-vertex roughness in `uv.x` + 2048² shadows
const RAINLINE_SURFACE_PURE_COLOR: u32 = 74;
const RAINLINE_SURFACE_GLOSS_METAL: u32 = 36;

// Fernbank Island custom prop slots (`fernbank_state.upload_custom_prop`):
const FERNBANK_SLOT_PLATINUM_DOVE: usize = 0;
const FERNBANK_SLOT_TEKKAJEM: usize = 1;
const FERNBANK_SLOT_BRAMBLE: usize = 2;
const FERNBANK_SLOT_MUTAN: usize = 3;

// ============================================================================
// Playable World Kinds & `.fscn` Metadata Hydration
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlayableWorldKind {
    PlatinumDoveInterior,
    WaldariaRainlineFalls,
    AhtoFernbankCoast,
    HeliosDustCanyons,
}

impl PlayableWorldKind {
    fn from_planet_id(planet_id: &str) -> Self {
        match planet_id {
            "waldaria" | "sanno_falls" | "gabor_ridge" => Self::WaldariaRainlineFalls,
            "ahto_pacific" | "earth" | "coral_crown" => Self::AhtoFernbankCoast,
            "helios_dust" | "obsidian_choir" | "duel_spire" => Self::HeliosDustCanyons,
            _ => Self::PlatinumDoveInterior,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::PlatinumDoveInterior => "THE PLATINUM DOVE // INTERIOR",
            Self::WaldariaRainlineFalls => "WALDARIA // RAINLINE NEPTUNE FALLS",
            Self::AhtoFernbankCoast => "AHTO PACIFIC // FERNBANK COAST",
            Self::HeliosDustCanyons => "HELIOS DUST // TWIN-SUN CANYONS",
        }
    }

    fn water_biome(self) -> WaterBiomeKind {
        match self {
            Self::PlatinumDoveInterior => WaterBiomeKind::CoastalPierOcean,
            Self::WaldariaRainlineFalls => WaterBiomeKind::WaldariaRiverRapids,
            Self::AhtoFernbankCoast => WaterBiomeKind::AhtoDeepOcean,
            Self::HeliosDustCanyons => WaterBiomeKind::CoastalPierOcean,
        }
    }

    fn audio_config(self) -> (ConcertSetPiece, AcousticEnvironmentPreset) {
        match self {
            Self::PlatinumDoveInterior => (
                ConcertSetPiece::CoastalPierBenefit,
                AcousticEnvironmentPreset::PlatinumDove,
            ),
            Self::WaldariaRainlineFalls => (
                ConcertSetPiece::WaldariaSasquatchDrums,
                AcousticEnvironmentPreset::WaldariaWaterfallCavity,
            ),
            Self::AhtoFernbankCoast => (
                ConcertSetPiece::CoastalPierBenefit,
                AcousticEnvironmentPreset::AhtoPacificOcean,
            ),
            Self::HeliosDustCanyons => (
                ConcertSetPiece::ColiseumAnthem,
                AcousticEnvironmentPreset::LaMemorialColiseum,
            ),
        }
    }
}

struct LoadedFscnMetadata {
    scene_rel_path: String,
    module_id: String,
    sky_preset: String,
    walkmesh: Vec<WalkmeshTriangle>,
}

fn scene_rel_path_for_planet(planet_id: &str, kind: PlayableWorldKind) -> &'static str {
    if planet_id == "platinum_dove"
        || (planet_id == "station_zero" && kind == PlayableWorldKind::PlatinumDoveInterior)
    {
        if planet_id == "station_zero" {
            return "scenes/station_zero.fscn";
        }
        return "scenes/platinum_dove.fscn";
    }
    for entry in all_17_galaxy_planet_scenes() {
        if entry.planet_id == planet_id {
            return entry.scene_rel_path;
        }
    }
    "scenes/platinum_dove.fscn"
}

fn load_planet_fscn(planet_id: &str, kind: PlayableWorldKind) -> Result<LoadedFscnMetadata, String> {
    let rel = scene_rel_path_for_planet(planet_id, kind);
    let full = resolve_project_path(rel);
    let raw = fs::read_to_string(&full)
        .map_err(|e| format!("failed reading `{}`: {e}", full.display()))?;
    let ir = IrScene::from_fscn_str(&raw)
        .map_err(|e| format!("IrScene::from_fscn_str(`{rel}`) failed: {e}"))?;
    let walkmesh = FmodAreaPackage::walkmesh_from_ir_scene(&ir);

    let mut module_id = planet_id.to_string();
    let mut sky_preset = String::new();

    for node in ir.nodes.values() {
        if node.groups.iter().any(|g| g == "kotor_module_root") {
            if let Some(IrValue::String(mid)) = node.properties.get("module_id") {
                module_id = mid.clone();
            }
            if let Some(IrValue::String(sky)) = node.properties.get("sky_preset") {
                sky_preset = sky.clone();
            }
        }
    }

    Ok(LoadedFscnMetadata {
        scene_rel_path: rel.to_string(),
        module_id,
        sky_preset,
        walkmesh,
    })
}

fn sky_mode_from_fscn_preset(sky_preset: &str, default_mode: f32) -> f32 {
    if sky_preset.contains("space")
        || sky_preset.contains("orbit")
        || sky_preset.contains("void")
        || sky_preset.contains("dread")
    {
        0.0
    } else if sky_preset.contains("waldaria")
        || sky_preset.contains("emerald")
        || sky_preset.contains("forest")
        || sky_preset.contains("sanno")
    {
        2.0
    } else if sky_preset.contains("ahto")
        || sky_preset.contains("pacific")
        || sky_preset.contains("coral")
        || sky_preset.contains("coastal")
    {
        3.0
    } else if sky_preset.contains("helios")
        || sky_preset.contains("desert")
        || sky_preset.contains("obsidian")
        || sky_preset.contains("crimson")
    {
        4.0
    } else {
        default_mode
    }
}

// ============================================================================
// Pure-Rust 5×7 Pixel-Crisp RGBA KOTOR 3 HUD Compositor (Zero Blur!)
// ============================================================================

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '?' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100],
        '%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '>' => [0b10000, 0b01000, 0b00100, 0b00010, 0b00100, 0b01000, 0b10000],
        '<' => [0b00001, 0b00010, 0b00100, 0b01000, 0b00100, 0b00010, 0b00001],
        '\'' => [0b00100, 0b00100, 0b01000, 0b00000, 0b00000, 0b00000, 0b00000],
        '"' => [0b01010, 0b01010, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000],
        '*' => [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '#' => [0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0b00000],
        _ => [0b00000; 7],
    }
}

struct RgbaHudPainter<'a> {
    img: &'a mut RgbaImage,
    w: i32,
    h: i32,
}

impl<'a> RgbaHudPainter<'a> {
    fn new(img: &'a mut RgbaImage) -> Self {
        let w = img.width() as i32;
        let h = img.height() as i32;
        Self { img, w, h }
    }

    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, rgba: [u8; 4]) {
        if w <= 0 || h <= 0 || rgba[3] == 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.w);
        let y1 = (y + h).min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let a = u32::from(rgba[3]);
        let inv = 255 - a;
        let raw = self.img.as_mut();
        let stride = self.w as usize;
        for py in y0..y1 {
            let row = py as usize * stride;
            for px in x0..x1 {
                let idx = (row + px as usize) * 4;
                if a == 255 {
                    raw[idx] = rgba[0];
                    raw[idx + 1] = rgba[1];
                    raw[idx + 2] = rgba[2];
                    raw[idx + 3] = 255;
                } else {
                    raw[idx] = ((u32::from(rgba[0]) * a + u32::from(raw[idx]) * inv) / 255) as u8;
                    raw[idx + 1] =
                        ((u32::from(rgba[1]) * a + u32::from(raw[idx + 1]) * inv) / 255) as u8;
                    raw[idx + 2] =
                        ((u32::from(rgba[2]) * a + u32::from(raw[idx + 2]) * inv) / 255) as u8;
                    raw[idx + 3] = 255;
                }
            }
        }
    }

    fn panel(&mut self, x: i32, y: i32, w: i32, h: i32, bg: [u8; 4], border: [u8; 4], top: [u8; 4]) {
        self.rect(x, y, w, h, bg);
        self.rect(x, y, w, 3, top);
        self.rect(x, y + h - 2, w, 2, border);
        self.rect(x, y, 2, h, border);
        self.rect(x + w - 2, y, 2, h, border);
    }

    fn bar(&mut self, x: i32, y: i32, w: i32, h: i32, frac: f32, fill: [u8; 4], bg: [u8; 4]) {
        self.rect(x, y, w, h, bg);
        let fw = ((w - 2) as f32 * frac.clamp(0.0, 1.0)).round() as i32;
        if fw > 0 {
            self.rect(x + 1, y + 1, fw, (h - 2).max(1), fill);
        }
    }

    fn text(&mut self, x: i32, y: i32, scale: i32, color: [u8; 4], s: &str) {
        let sc = scale.max(1);
        let adv = 6 * sc;
        let shadow = [6, 10, 18, ((u32::from(color[3]) * 220) / 255) as u8];
        let mut cx = x;
        for ch in s.chars() {
            if ch == ' ' {
                cx += adv;
                continue;
            }
            let rows = glyph_5x7(ch);
            for (ry, &bits) in rows.iter().enumerate() {
                for rx in 0..5 {
                    if (bits & (1 << (4 - rx))) != 0 {
                        let px = cx + rx * sc;
                        let py = y + ry as i32 * sc;
                        self.rect(px + 1, py + 1, sc, sc, shadow);
                        self.rect(px, py, sc, sc, color);
                    }
                }
            }
            cx += adv;
        }
    }

    fn text_wrapped(&mut self, x: i32, y: i32, max_chars: usize, scale: i32, color: [u8; 4], s: &str) {
        let line_h = 10 * scale.max(1);
        let mut cur_y = y;
        let mut line = String::new();
        for word in s.split_whitespace() {
            if !line.is_empty() && line.len() + 1 + word.len() > max_chars {
                self.text(x, cur_y, scale, color, &line);
                cur_y += line_h;
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if !line.is_empty() {
            self.text(x, cur_y, scale, color, &line);
        }
    }
}

fn rgba_f(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn composite_starlight_hud_rgba(
    img: &mut RgbaImage,
    hud: &StarlightHudState,
    engine_mode_badge: &str,
) {
    let mut p = RgbaHudPainter::new(img);
    let w = p.w;
    let h = p.h;

    let bg_dark = [10, 15, 26, 214];
    let border_cyan = [42, 186, 236, 198];
    let accent_cyan = [46, 240, 255, 245];
    let accent_gold = [255, 196, 62, 245];
    let accent_mag = [245, 70, 194, 245];
    let text_white = [242, 248, 255, 255];
    let text_dim = [168, 200, 226, 255];

    // 1. TOP-LEFT: Active World + Engine/Zone + Boss/Quest Objective + TekkaJem/Fernbank badges
    p.panel(16, 14, 468, 72, bg_dark, border_cyan, accent_cyan);
    p.text(28, 23, 2, accent_cyan, &hud.world_name);
    p.text(28, 43, 1, accent_gold, &format!("ZONE: {}", hud.room_name));
    p.text(28, 59, 1, text_white, &format!("OBJ: {}", hud.quest_objective));

    // TOP-RIGHT: Real FPS / MS + Active Engine / Combat / Traversal Mode
    let tr_w = 276;
    p.panel(
        w - tr_w - 16,
        14,
        tr_w,
        48,
        bg_dark,
        border_cyan,
        if hud.tactical_paused { accent_gold } else { accent_cyan },
    );
    p.text(
        w - tr_w - 4,
        22,
        2,
        text_white,
        &format!("{:4.0} FPS | {:4.1} MS", hud.fps, hud.frame_ms),
    );
    p.text(
        w - tr_w - 4,
        43,
        1,
        if hud.tactical_paused { accent_gold } else { accent_cyan },
        engine_mode_badge,
    );

    // TOP-CENTER TOAST (strictly below headers — zero overlap)
    if let Some(toast) = &hud.status_toast {
        let tw = ((toast.len() as i32) * 6 + 28).clamp(280, 620);
        let tx = (w - tw) / 2;
        let ty = 94;
        p.panel(tx, ty, tw, 24, [14, 22, 38, 228], accent_gold, accent_gold);
        p.text(tx + 14, ty + 9, 1, accent_gold, toast);
    }

    // 2. BOTTOM-LEFT: Star Light / Bramble / Chime-01 Party Bars + Vibe & Voltekka
    let party_h = 166;
    let party_y = h - party_h - 14;
    p.panel(16, party_y, 286, party_h, bg_dark, border_cyan, accent_cyan);
    for (i, m) in hud.party.iter().take(3).enumerate() {
        let ry = party_y + 10 + i as i32 * 38;
        let badge_col = [
            (m.accent_rgb[0] * 255.0) as u8,
            (m.accent_rgb[1] * 255.0) as u8,
            (m.accent_rgb[2] * 255.0) as u8,
            245,
        ];
        p.rect(26, ry, 28, 30, [20, 28, 46, 245]);
        p.rect(28, ry + 2, 24, 26, badge_col);
        let init = m.name.chars().next().unwrap_or('S').to_string();
        p.text(35, ry + 8, 2, [10, 14, 22, 255], &init);

        p.text(62, ry + 2, 1, text_white, &m.name);
        p.text(178, ry + 2, 1, text_dim, &format!("{}/{}", m.hp, m.max_hp));
        let hp_frac = (m.hp as f32 / m.max_hp.max(1) as f32).clamp(0.0, 1.0);
        p.bar(62, ry + 14, 160, 7, hp_frac, [42, 226, 114, 245], [20, 36, 42, 230]);
        p.bar(62, ry + 23, 160, 5, m.vibe_pct, accent_cyan, [20, 26, 46, 230]);
        p.text(228, ry + 15, 1, text_dim, &m.role);
    }

    let vy = party_y + 128;
    let vibe_norm = ((hud.harmony_ego as f32 + 100.0) / 200.0).clamp(0.0, 1.0);
    let vibe_col = if hud.harmony_ego >= 20 {
        accent_cyan
    } else if hud.harmony_ego <= -20 {
        accent_mag
    } else {
        accent_gold
    };
    p.text(
        26,
        vy,
        1,
        vibe_col,
        &format!("VIBE {} ({:+})", hud.vibe_label, hud.harmony_ego),
    );
    p.bar(26, vy + 12, 126, 6, vibe_norm, vibe_col, [26, 20, 42, 240]);
    p.text(
        166,
        vy,
        1,
        accent_gold,
        &format!("VOLTEKKA {:3.0}%", hud.voltekka_charge_pct * 100.0),
    );
    p.bar(
        166,
        vy + 12,
        122,
        6,
        hud.voltekka_charge_pct,
        accent_gold,
        [36, 26, 20, 240],
    );

    // 3. BOTTOM-CENTER: KOTOR 3 Action Hotbar (hidden when dialogue modal is open)
    if hud.dialogue.is_none() {
        let slots: [(u8, &str, &str, [u8; 4]); 8] = [
            (1, "1", "VIBE", accent_cyan),
            (2, "2", "VOLTEK", accent_gold),
            (3, "3", "DECOY", [118, 200, 255, 245]),
            (4, "4", "BLSTR", accent_mag),
            (5, "5", "CRYSTL", [240, 120, 255, 245]),
            (6, "6", "PEGAS", [80, 242, 178, 245]),
            (7, "F", "TALK", [110, 245, 165, 245]),
            (8, "M", "MAP", [194, 146, 255, 245]),
        ];
        let slot_w = 72;
        let gap = 5;
        let bar_w = slots.len() as i32 * slot_w + (slots.len() as i32 - 1) * gap + 16;
        let bar_x = (w - bar_w) / 2;
        let bar_y = h - 66;
        p.panel(bar_x, bar_y, bar_w, 52, bg_dark, border_cyan, accent_cyan);
        for (idx, &(id, key, label, col)) in slots.iter().enumerate() {
            let sx = bar_x + 8 + idx as i32 * (slot_w + gap);
            let sy = bar_y + 7;
            let active = hud.active_slot == Some(id);
            let slot_bg = if active {
                [col[0] / 3, col[1] / 3, col[2] / 3, 242]
            } else {
                [16, 24, 40, 232]
            };
            p.panel(sx, sy, slot_w, 38, slot_bg, col, col);
            p.text(sx + 6, sy + 7, 1, col, &format!("[{key}]"));
            p.text(sx + 6, sy + 21, 1, text_white, label);
        }
    }

    // 4. BOTTOM-RIGHT: 48 kHz CPAL Harmonix 5-Stem EQ + Walkmesh Radar
    let br_w = 276;
    let br_h = 166;
    let br_x = w - br_w - 16;
    let br_y = h - br_h - 14;
    p.panel(br_x, br_y, br_w, br_h, bg_dark, border_cyan, accent_cyan);

    let eq_x = br_x + 10;
    p.text(eq_x, br_y + 10, 1, accent_cyan, &format!("HARMONIX {:3.0} BPM", hud.bpm));
    p.text(eq_x, br_y + 23, 1, accent_gold, &hud.bar_beat);
    let pulse = (1.0 - hud.beat_phase).powf(2.4);
    p.rect(
        eq_x + 102,
        br_y + 21,
        14,
        10,
        [
            ((0.16 + 0.84 * pulse) * 255.0) as u8,
            ((0.12 + 0.88 * pulse) * 255.0) as u8,
            255,
            245,
        ],
    );
    let stem_labels = ["B", "D", "K", "G", "V"];
    let stem_colors: [[u8; 4]; 5] = [
        [46, 220, 255, 245],
        [62, 242, 158, 245],
        [250, 198, 56, 245],
        [250, 108, 66, 245],
        [235, 72, 245, 245],
    ];
    for i in 0..5 {
        let bx = eq_x + i as i32 * 22;
        let by = br_y + 40;
        let bh = 96;
        p.rect(bx, by, 16, bh, [15, 20, 36, 236]);
        let lvl = (hud.stem_levels[i] * (0.72 + 0.28 * pulse)).clamp(0.08, 1.0);
        let fill_h = ((bh - 4) as f32 * lvl).round() as i32;
        p.rect(bx + 2, by + bh - 2 - fill_h, 12, fill_h, stem_colors[i]);
        p.text(bx + 5, by + bh + 6, 1, text_dim, stem_labels[i]);
    }

    // 4b. Walkmesh Radar
    let mm_size = 128;
    let mm_x = br_x + br_w - mm_size - 10;
    let mm_y = br_y + 24;
    p.text(mm_x, br_y + 10, 1, text_white, "WALKMESH RADAR");
    p.panel(mm_x, mm_y, mm_size, mm_size, [6, 12, 20, 240], border_cyan, border_cyan);
    let ext = hud.minimap_extent.max(10.0);
    let to_mm = |wx: f32, wz: f32| -> (i32, i32) {
        let nx = ((wx / ext) * 0.5 + 0.5).clamp(0.04, 0.96);
        let nz = ((wz / ext) * 0.5 + 0.5).clamp(0.04, 0.96);
        (
            mm_x + (nx * mm_size as f32).round() as i32,
            mm_y + (nz * mm_size as f32).round() as i32,
        )
    };
    for rm in &hud.minimap_rooms {
        let (x0, y0) = to_mm(rm.min_x, rm.min_z);
        let (x1, y1) = to_mm(rm.max_x, rm.max_z);
        let rw = (x1 - x0).max(2);
        let rh = (y1 - y0).max(2);
        let col = if rm.is_water {
            [20, 114, 166, 180]
        } else {
            [42, 72, 102, 185]
        };
        p.rect(x0, y0, rw, rh, col);
    }
    for blip in &hud.minimap_blips {
        let (bx, by) = to_mm(blip.x, blip.z);
        let s = (blip.size.round() as i32).max(4);
        p.rect(bx - s / 2, by - s / 2, s, s, rgba_f(blip.color));
    }
    let (px, py) = to_mm(hud.player_xz[0], hud.player_xz[1]);
    p.rect(px - 3, py - 3, 7, 7, accent_gold);
    let fx = px + (hud.player_yaw_rad.sin() * 7.0).round() as i32;
    let fy = py - (hud.player_yaw_rad.cos() * 7.0).round() as i32;
    p.rect(fx - 2, fy - 2, 4, 4, [255, 255, 255, 255]);

    // 5. CONTEXT MODAL: Branching KOTOR Dialogue Box
    if let Some(dlg) = &hud.dialogue {
        let dw = (w - 640).clamp(520, 660);
        let dh = 186;
        let dx = (w - dw) / 2;
        let dy = h - dh - 14;
        p.panel(dx, dy, dw, dh, [8, 12, 24, 242], accent_gold, accent_gold);
        p.text(dx + 16, dy + 12, 2, accent_gold, &dlg.speaker);
        p.text_wrapped(dx + 16, dy + 34, 84, 1, text_white, &dlg.line);

        let mut cy = dy + 82;
        for ch in &dlg.choices {
            let tag_col = if ch.polarity > 0 {
                accent_cyan
            } else if ch.polarity < 0 {
                accent_mag
            } else {
                accent_gold
            };
            p.rect(dx + 14, cy - 3, dw - 28, 26, [18, 26, 44, 228]);
            p.text(dx + 22, cy + 5, 1, tag_col, &format!("[{}] [{}]", ch.key, ch.tag));
            p.text(dx + 144, cy + 5, 1, text_white, &ch.text);
            cy += 30;
        }
    }

    // 6. CONTEXT MODAL: 17-Planet Galaxy Map
    if hud.galaxy_map_open {
        let gw = 780.min(w - 80);
        let gh = 450.min(h - 110);
        let gx = (w - gw) / 2;
        let gy = (h - gh) / 2 - 16;
        p.panel(gx, gy, gw, gh, [6, 10, 22, 242], accent_cyan, accent_cyan);
        p.text(gx + 18, gy + 14, 2, accent_cyan, "PLATINUM DOVE // 17-PLANET GALAXY MAP");
        p.text(
            gx + gw - 196,
            gy + 18,
            1,
            accent_gold,
            &format!("FUEL: {} | [ENTER] JUMP", hud.galaxy_fuel),
        );

        let chart_x = gx + 18;
        let chart_y = gy + 46;
        let chart_w = (gw as f32 * 0.48) as i32;
        let chart_h = gh - 68;
        p.panel(chart_x, chart_y, chart_w, chart_h, [4, 7, 16, 244], border_cyan, border_cyan);
        for (i, pl) in hud.galaxy_planets.iter().enumerate() {
            let px = chart_x + (pl.map_x.clamp(0.05, 0.95) * chart_w as f32) as i32;
            let py = chart_y + (pl.map_y.clamp(0.08, 0.92) * chart_h as f32) as i32;
            let selected = i == hud.galaxy_selected_idx;
            let col = if pl.current {
                accent_gold
            } else if selected {
                accent_cyan
            } else if pl.has_relay && !pl.relay_collected {
                accent_mag
            } else {
                [132, 184, 236, 235]
            };
            let s = if selected || pl.current { 9 } else { 6 };
            p.rect(px - s / 2, py - s / 2, s, s, col);
            if selected || pl.current {
                p.text(px + 8, py - 3, 1, col, &pl.name);
            }
        }

        let list_x = chart_x + chart_w + 16;
        let list_w = gx + gw - list_x - 18;
        p.panel(list_x, chart_y, list_w, chart_h, [8, 12, 26, 240], border_cyan, border_cyan);
        for (i, pl) in hud.galaxy_planets.iter().enumerate() {
            let ry = chart_y + 10 + i as i32 * 21;
            if ry + 16 > chart_y + chart_h {
                break;
            }
            let selected = i == hud.galaxy_selected_idx;
            if selected {
                p.rect(list_x + 6, ry - 2, list_w - 12, 18, [26, 62, 92, 225]);
            }
            let col = if pl.current {
                accent_gold
            } else if selected {
                accent_cyan
            } else {
                text_white
            };
            let tag = if pl.current {
                "HERE"
            } else if pl.has_relay && !pl.relay_collected {
                "RELAY"
            } else {
                ""
            };
            p.text(
                list_x + 12,
                ry + 3,
                1,
                col,
                &format!("{:02}. {:<18} {:>2}F {}", i + 1, pl.name, pl.fuel_cost, tag),
            );
        }
    }
}

// ============================================================================
// Pre-Baked Rainline & Fernbank Actor Converters (True-to-Color PBR!)
// ============================================================================

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = f32::from(v) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn sample_cache_albedo_srgb(cache: &CookedMeshCache, uv: [f32; 2]) -> [u8; 4] {
    if cache.albedo_width == 0
        || cache.albedo_height == 0
        || cache.albedo_rgba.len() != (cache.albedo_width as usize * cache.albedo_height as usize * 4)
    {
        return [210, 214, 224, 255];
    }
    let u = uv[0].rem_euclid(1.0);
    let v = uv[1].rem_euclid(1.0);
    let px = ((u * (cache.albedo_width - 1) as f32).round() as u32).min(cache.albedo_width - 1);
    let py = ((v * (cache.albedo_height - 1) as f32).round() as u32).min(cache.albedo_height - 1);
    let idx = ((py * cache.albedo_width + px) * 4) as usize;
    [
        cache.albedo_rgba[idx],
        cache.albedo_rgba[idx + 1],
        cache.albedo_rgba[idx + 2],
        cache.albedo_rgba[idx + 3],
    ]
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Debug)]
struct ArmRelaxConfig {
    shoulder_x_frac: f32,
    shoulder_y_frac: f32,
    x_inner_frac: f32,
    x_outer_frac: f32,
    y_lo_start: f32,
    y_lo_end: f32,
    y_hi_start: f32,
    y_hi_end: f32,
    drop_rad: f32,
    forward_rad: f32,
}

impl ArmRelaxConfig {
    const STANDARD_HUMANOID: Self = Self {
        shoulder_x_frac: 0.165,
        shoulder_y_frac: 0.74,
        x_inner_frac: 0.122,
        x_outer_frac: 0.195,
        y_lo_start: 0.54,
        y_lo_end: 0.65,
        y_hi_start: 0.92,
        y_hi_end: 0.82,
        drop_rad: 0.96,
        forward_rad: 0.18,
    };

    /// Anatomically measured for `chime01_mutan.glb` (`0.8225 m` tall; arms at 30%–52% height, big head 53%–100%).
    const MUTAN_CHIBI: Self = Self {
        shoulder_x_frac: 0.145,
        shoulder_y_frac: 0.44,
        x_inner_frac: 0.115,
        x_outer_frac: 0.175,
        y_lo_start: 0.25,
        y_lo_end: 0.31,
        y_hi_start: 0.53,
        y_hi_end: 0.48,
        drop_rad: 0.96,
        forward_rad: 0.18,
    };

    /// Anatomically measured for `tekkajem_armor.glb` (`1.6300 m` tall; arms at 70%–89% height).
    const TEKKAJEM_ARMOR: Self = Self {
        shoulder_x_frac: 0.125,
        shoulder_y_frac: 0.80,
        x_inner_frac: 0.105,
        x_outer_frac: 0.155,
        y_lo_start: 0.65,
        y_lo_end: 0.71,
        y_hi_start: 0.92,
        y_hi_end: 0.86,
        drop_rad: 0.96,
        forward_rad: 0.18,
    };

    /// Anatomically measured for `star_light_jem.glb` (`1.7000 m` tall; arms at 70%–81% height, hair untouched).
    const STAR_LIGHT_JEM: Self = Self {
        shoulder_x_frac: 0.120,
        shoulder_y_frac: 0.76,
        x_inner_frac: 0.105,
        x_outer_frac: 0.155,
        y_lo_start: 0.65,
        y_lo_end: 0.71,
        y_hi_start: 0.84,
        y_hi_end: 0.79,
        drop_rad: 0.96,
        forward_rad: 0.16,
    };

    /// Anatomically measured for `pegas_mech.glb` (`2.0742 m` tall; broad mech arms at 60%–82% height).
    const PEGAS_MECH: Self = Self {
        shoulder_x_frac: 0.185,
        shoulder_y_frac: 0.74,
        x_inner_frac: 0.155,
        x_outer_frac: 0.220,
        y_lo_start: 0.56,
        y_lo_end: 0.62,
        y_hi_start: 0.86,
        y_hi_end: 0.80,
        drop_rad: 0.88,
        forward_rad: 0.22,
    };

    #[inline]
    fn apply(&self, local: Vec3, normal: Vec3, height_m: f32) -> (Vec3, Vec3) {
        let arm_w = smoothstep(self.x_inner_frac * height_m, self.x_outer_frac * height_m, local.x.abs())
            * smoothstep(self.y_lo_start * height_m, self.y_lo_end * height_m, local.y)
            * smoothstep(self.y_hi_start * height_m, self.y_hi_end * height_m, local.y);
        if arm_w <= 1e-4 {
            return (local, normal);
        }
        let sx = local.x.signum();
        let pivot = Vec3::new(sx * self.shoulder_x_frac * height_m, self.shoulder_y_frac * height_m, 0.0);
        let arm_q = Quat::from_rotation_y(-sx * self.forward_rad * arm_w)
            * Quat::from_rotation_z(-sx * self.drop_rad * arm_w);
        (pivot + arm_q * (local - pivot), (arm_q * normal).normalize_or(Vec3::Y))
    }
}

/// Pre-posed local-space actor template for fast per-frame Rainline `walk_body` uploads.
struct RainlineBakedActor {
    local_positions: Vec<Vec3>,
    local_normals: Vec<Vec3>,
    linear_colors: Vec<[f32; 3]>,
    indices: Vec<u32>,
    surface: u32,
    roughness_uv: [f32; 2],
}

impl RainlineBakedActor {
    fn from_cooked(
        cache: &CookedMeshCache,
        target_height_m: f32,
        tint_mul: [f32; 3],
        surface: u32,
        roughness: f32,
        arm_relax: Option<ArmRelaxConfig>,
    ) -> Self {
        Self::build_from_cooked(cache, target_height_m, false, tint_mul, surface, roughness, arm_relax)
    }

    fn from_cooked_prop(
        cache: &CookedMeshCache,
        target_max_extent_m: f32,
        tint_mul: [f32; 3],
        surface: u32,
        roughness: f32,
    ) -> Self {
        Self::build_from_cooked(cache, target_max_extent_m, true, tint_mul, surface, roughness, None)
    }

    fn build_from_cooked(
        cache: &CookedMeshCache,
        target_extent_m: f32,
        center_all_axes: bool,
        tint_mul: [f32; 3],
        surface: u32,
        roughness: f32,
        arm_relax: Option<ArmRelaxConfig>,
    ) -> Self {
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for &p in &cache.positions {
            let v = Vec3::from_array(p);
            min_p = min_p.min(v);
            max_p = max_p.max(v);
        }
        let span = (max_p - min_p).max(Vec3::splat(1e-4));
        let denom = if center_all_axes {
            span.x.max(span.y).max(span.z)
        } else {
            span.y
        };
        let scale = target_extent_m / denom.max(1e-4);
        let cx = 0.5 * (min_p.x + max_p.x);
        let cy = if center_all_axes { 0.5 * (min_p.y + max_p.y) } else { min_p.y };
        let cz = 0.5 * (min_p.z + max_p.z);

        let n = cache.positions.len();
        let mut local_positions = Vec::with_capacity(n);
        let mut local_normals = Vec::with_capacity(n);
        let mut linear_colors = Vec::with_capacity(n);

        for i in 0..n {
            let p = cache.positions[i];
            let mut local = Vec3::new(
                (p[0] - cx) * scale,
                (p[1] - cy) * scale,
                (p[2] - cz) * scale,
            );
            let mut posed_n = Vec3::from_array(
                cache.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
            )
            .normalize_or(Vec3::Y);

            if let Some(cfg) = arm_relax {
                (local, posed_n) = cfg.apply(local, posed_n, target_extent_m);
            }

            let uv = cache.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let srgb = sample_cache_albedo_srgb(cache, uv);
            let lin = [
                (srgb_u8_to_linear(srgb[0]) * tint_mul[0]).clamp(0.01, 4.0),
                (srgb_u8_to_linear(srgb[1]) * tint_mul[1]).clamp(0.01, 4.0),
                (srgb_u8_to_linear(srgb[2]) * tint_mul[2]).clamp(0.01, 4.0),
            ];
            local_positions.push(local);
            local_normals.push(posed_n);
            linear_colors.push(lin);
        }

        Self {
            local_positions,
            local_normals,
            linear_colors,
            indices: cache.indices.clone(),
            surface,
            roughness_uv: [roughness.clamp(0.08, 0.96), 0.2],
        }
    }

    fn append_into(&self, dst: &mut RainlineMesh, xform: DynamicActorTransform) {
        self.append_into_with_color(dst, xform, None);
    }

    fn append_into_with_color(
        &self,
        dst: &mut RainlineMesh,
        xform: DynamicActorTransform,
        color_override: Option<[f32; 3]>,
    ) {
        let rot = Quat::from_rotation_y(xform.yaw)
            * Quat::from_rotation_x(xform.pitch)
            * Quat::from_rotation_z(xform.roll);
        let pos = xform.pos;
        let base = dst.vertices.len() as u32;
        dst.vertices.reserve(self.local_positions.len());
        let surface = if color_override.is_some() {
            RAINLINE_SURFACE_PURE_COLOR
        } else {
            self.surface
        };
        for i in 0..self.local_positions.len() {
            let wp = rot * self.local_positions[i] + pos;
            let wn = (rot * self.local_normals[i]).normalize_or(Vec3::Y);
            let col = color_override.unwrap_or(self.linear_colors[i]);
            let mut v = RainlineVertex::new(wp, wn, col, surface);
            v.uv = self.roughness_uv;
            dst.vertices.push(v);
        }
        dst.indices.reserve(self.indices.len());
        for &idx in &self.indices {
            dst.indices.push(base + idx);
        }
    }

    fn append_into_pbr_batch(
        &self,
        dst: &mut MeshBatch,
        xform: DynamicActorTransform,
        metallic: f32,
    ) {
        let rot = Quat::from_rotation_y(xform.yaw)
            * Quat::from_rotation_x(xform.pitch)
            * Quat::from_rotation_z(xform.roll);
        let pos = xform.pos;
        let base = dst.vertices.len() as u32;
        dst.vertices.reserve(self.local_positions.len());
        for i in 0..self.local_positions.len() {
            let wp = rot * self.local_positions[i] + pos;
            let wn = (rot * self.local_normals[i]).normalize_or(Vec3::Y);
            let c = self.linear_colors[i];
            dst.vertices.push(GpuVertex::new(
                wp.to_array(),
                wn.to_array(),
                [0.0, 0.0],
                [c[0], c[1], c[2], 1.0],
                self.roughness_uv[0],
                metallic,
                0.0,
                MAT_ID_TEXTURED_GLB,
            ));
        }
        dst.indices.reserve(self.indices.len());
        for &idx in &self.indices {
            dst.indices.push(base + idx);
        }
    }
}

fn append_rainline_beam(
    dst: &mut RainlineMesh,
    start: Vec3,
    end: Vec3,
    radius: f32,
    segs: u32,
    hdr_color: [f32; 3],
) {
    let delta = end - start;
    let len = delta.length();
    if len < 1e-4 {
        return;
    }
    let ax = delta / len;
    let ref_up = if ax.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t1 = ax.cross(ref_up).normalize_or(Vec3::X);
    let t2 = ax.cross(t1).normalize_or(Vec3::Z);
    let n_segs = segs.max(6);
    let base = dst.vertices.len() as u32;
    for i in 0..=n_segs {
        let a = (i as f32 / n_segs as f32) * TAU;
        let radial = t1 * a.cos() + t2 * a.sin();
        dst.vertices.push(RainlineVertex::new(
            start + radial * radius,
            radial,
            hdr_color,
            RAINLINE_SURFACE_PURE_COLOR,
        ));
        dst.vertices.push(RainlineVertex::new(
            end + radial * radius,
            radial,
            hdr_color,
            RAINLINE_SURFACE_PURE_COLOR,
        ));
    }
    for i in 0..n_segs {
        let p0 = base + i * 2;
        let p1 = p0 + 1;
        let p2 = p0 + 2;
        let p3 = p0 + 3;
        dst.indices.extend_from_slice(&[p0, p2, p3, p0, p3, p1]);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_rainline_oriented_ring(
    dst: &mut RainlineMesh,
    center: Vec3,
    axis: Vec3,
    major_r: f32,
    tube_r: f32,
    maj_segs: u32,
    min_segs: u32,
    hdr_color: [f32; 3],
) {
    let ax = axis.normalize_or(Vec3::Y);
    let ref_up = if ax.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t1 = ax.cross(ref_up).normalize_or(Vec3::X);
    let t2 = ax.cross(t1).normalize_or(Vec3::Z);
    let base = dst.vertices.len() as u32;
    for i in 0..=maj_segs {
        let u = (i as f32 / maj_segs as f32) * TAU;
        let radial = t1 * u.cos() + t2 * u.sin();
        let rc = center + radial * major_r;
        for j in 0..=min_segs {
            let v = (j as f32 / min_segs as f32) * TAU;
            let n = (radial * v.cos() + ax * v.sin()).normalize_or(Vec3::Y);
            dst.vertices.push(RainlineVertex::new(
                rc + n * tube_r,
                n,
                hdr_color,
                RAINLINE_SURFACE_PURE_COLOR,
            ));
        }
    }
    let stride = min_segs + 1;
    for i in 0..maj_segs {
        for j in 0..min_segs {
            let a = base + i * stride + j;
            let b = a + stride;
            dst.indices.extend_from_slice(&[a, b, b + 1, a, b + 1, a + 1]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_rainline_grounded_ring<F>(
    dst: &mut RainlineMesh,
    center_xz: Vec2,
    radius: f32,
    half_width: f32,
    y_lift: f32,
    segments: u32,
    hdr_color: [f32; 3],
    sample_y: F,
) where
    F: Fn(f32, f32) -> f32,
{
    let segs = segments.max(12);
    let r_in = (radius - half_width).max(0.05);
    let r_out = radius + half_width;
    let base = dst.vertices.len() as u32;
    for i in 0..=segs {
        let a = (i as f32 / segs as f32) * TAU;
        let (sa, ca) = a.sin_cos();
        let ix = center_xz.x + ca * r_in;
        let iz = center_xz.y + sa * r_in;
        let ox = center_xz.x + ca * r_out;
        let oz = center_xz.y + sa * r_out;
        dst.vertices.push(RainlineVertex::new(
            Vec3::new(ix, sample_y(ix, iz) + y_lift, iz),
            Vec3::Y,
            hdr_color,
            RAINLINE_SURFACE_PURE_COLOR,
        ));
        dst.vertices.push(RainlineVertex::new(
            Vec3::new(ox, sample_y(ox, oz) + y_lift, oz),
            Vec3::Y,
            hdr_color,
            RAINLINE_SURFACE_PURE_COLOR,
        ));
    }
    for i in 0..segs {
        let p0 = base + i * 2;
        let p1 = p0 + 1;
        let p2 = p0 + 2;
        let p3 = p0 + 3;
        dst.indices.extend_from_slice(&[p0, p2, p3, p0, p3, p1]);
    }
}

/// Converts a cooked `.fpcache` GLB mesh into Fernbank `IslandVertex` format for `upload_custom_prop`.
fn cooked_cache_to_fernbank_prop(
    cache: &CookedMeshCache,
    target_extent_m: f32,
    center_y: bool,
    mat_id: u32,
    roughness_wetness: f32,
    tint_boost: [f32; 3],
    arm_relax: Option<ArmRelaxConfig>,
) -> (Vec<IslandVertex>, Vec<u32>) {
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &p in &cache.positions {
        let v = Vec3::from_array(p);
        min_p = min_p.min(v);
        max_p = max_p.max(v);
    }
    let size = (max_p - min_p).max(Vec3::splat(0.1));
    let denom = if center_y {
        size.x.max(size.z).max(size.y)
    } else {
        size.y
    };
    let scale = target_extent_m / denom;
    let cx = 0.5 * (min_p.x + max_p.x);
    let cy = if center_y { 0.5 * (min_p.y + max_p.y) } else { min_p.y };
    let cz = 0.5 * (min_p.z + max_p.z);

    let mut verts = Vec::with_capacity(cache.positions.len());
    for i in 0..cache.positions.len() {
        let p = cache.positions[i];
        let mut local = Vec3::new((p[0] - cx) * scale, (p[1] - cy) * scale, (p[2] - cz) * scale);
        let mut n = Vec3::from_array(cache.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]))
            .normalize_or(Vec3::Y);
        if let Some(cfg) = arm_relax {
            (local, n) = cfg.apply(local, n, target_extent_m);
        }
        let uv = cache.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let srgb = sample_cache_albedo_srgb(cache, uv);
        let rgba = [
            ((f32::from(srgb[0]) * tint_boost[0]).clamp(0.0, 255.0)) as u8,
            ((f32::from(srgb[1]) * tint_boost[1]).clamp(0.0, 255.0)) as u8,
            ((f32::from(srgb[2]) * tint_boost[2]).clamp(0.0, 255.0)) as u8,
            255,
        ];
        verts.push(IslandVertex::new(
            local,
            n,
            mat_id,
            Vec2::from_array(uv),
            roughness_wetness,
            1.0,
            rgba,
        ));
    }
    (verts, cache.indices.clone())
}

#[allow(clippy::too_many_arguments)]
fn make_fernbank_custom_instance(
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    roll: f32,
    scale: Vec3,
    color: [f32; 4],
    material_id: u32,
    custom_slot: usize,
) -> FernbankDynamicInstance {
    let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll);
    let m = Mat4::from_scale_rotation_translation(scale, rot, pos);
    FernbankDynamicInstance {
        model_col0: m.x_axis.to_array(),
        model_col1: m.y_axis.to_array(),
        model_col2: m.z_axis.to_array(),
        model_col3: m.w_axis.to_array(),
        color,
        material_id,
        _pad: [0; 3],
    }
    .with_custom_slot(custom_slot)
}

// ============================================================================
// Dynamic PBR Actor (Used for Platinum Dove Interior & Helios Dust Canyons)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
struct DynamicActorTransform {
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    roll: f32,
}

impl DynamicActorTransform {
    fn differs_from(&self, other: &Self, pos_eps: f32, ang_eps: f32) -> bool {
        self.pos.distance_squared(other.pos) > pos_eps * pos_eps
            || (self.yaw - other.yaw).abs() > ang_eps
            || (self.pitch - other.pitch).abs() > ang_eps
            || (self.roll - other.roll).abs() > ang_eps
    }
}

struct DynamicCookedActor {
    local_positions: Vec<Vec3>,
    local_normals: Vec<Vec3>,
    scratch: MeshBatch,
    last_xform: DynamicActorTransform,
    gpu_slot: usize,
    gpu_updates: u64,
}

impl DynamicCookedActor {
    fn new(
        cache: &CookedMeshCache,
        target_height_m: f32,
        color_tint: [f32; 4],
        roughness: f32,
        metallic: f32,
        initial_xform: DynamicActorTransform,
        gpu_slot: usize,
    ) -> Self {
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for &p in &cache.positions {
            let v = Vec3::from_array(p);
            min_p = min_p.min(v);
            max_p = max_p.max(v);
        }
        let raw_h = (max_p.y - min_p.y).max(0.1);
        let scale = target_height_m / raw_h;
        let cx = 0.5 * (min_p.x + max_p.x);
        let cz = 0.5 * (min_p.z + max_p.z);

        let shoulder_x = 0.165 * target_height_m;
        let shoulder_y = 0.74 * target_height_m;

        let has_tex = cache.albedo_width > 0
            && cache.albedo_height > 0
            && cache.albedo_rgba.len()
                == (cache.albedo_width as usize * cache.albedo_height as usize * 4);
        let tex_flags = if has_tex { 1.0 } else { 0.0 };

        let n_verts = cache.positions.len();
        let mut local_positions = Vec::with_capacity(n_verts);
        let mut local_normals = Vec::with_capacity(n_verts);
        let mut vertices = Vec::with_capacity(n_verts);

        for i in 0..n_verts {
            let p = cache.positions[i];
            let mut local = Vec3::new(
                (p[0] - cx) * scale,
                (p[1] - min_p.y) * scale,
                (p[2] - cz) * scale,
            );
            let mut posed_n = Vec3::from_array(
                cache.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
            )
            .normalize_or(Vec3::Y);

            let arm_w = smoothstep(shoulder_x * 0.74, shoulder_x * 1.18, local.x.abs())
                * smoothstep(0.54 * target_height_m, 0.65 * target_height_m, local.y)
                * smoothstep(0.92 * target_height_m, 0.82 * target_height_m, local.y);
            if arm_w > 1e-4 {
                let sx = local.x.signum();
                let pivot = Vec3::new(sx * shoulder_x, shoulder_y, 0.0);
                let arm_q = Quat::from_rotation_y(-sx * 0.18 * arm_w)
                    * Quat::from_rotation_z(-sx * 0.96 * arm_w);
                local = pivot + arm_q * (local - pivot);
                posed_n = (arm_q * posed_n).normalize_or(Vec3::Y);
            }

            local_positions.push(local);
            local_normals.push(posed_n);

            let uv = cache.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            vertices.push(GpuVertex {
                position: local.to_array(),
                normal: posed_n.to_array(),
                uv,
                color: color_tint,
                mat_params: [roughness, metallic, 0.0, 0.0],
                extra: [MAT_ID_TEXTURED_GLB, tex_flags, 1.0, 1.0],
            });
        }

        let textures = if has_tex {
            MaterialTextures {
                albedo: Some(DecodedRgbaImage {
                    width: cache.albedo_width,
                    height: cache.albedo_height,
                    pixels: cache.albedo_rgba.clone(),
                }),
                metallic_roughness: None,
                normal: None,
            }
        } else {
            MaterialTextures::default()
        };

        let scratch = MeshBatch {
            vertices,
            indices: cache.indices.clone(),
            textures,
            translucent: false,
            casts_shadow: true,
        };

        let mut actor = Self {
            local_positions,
            local_normals,
            scratch,
            last_xform: initial_xform,
            gpu_slot,
            gpu_updates: 0,
        };
        actor.apply_transform_to_scratch(initial_xform);
        actor
    }

    fn apply_transform_to_scratch(&mut self, xform: DynamicActorTransform) {
        let rot = Quat::from_rotation_y(xform.yaw)
            * Quat::from_rotation_x(xform.pitch)
            * Quat::from_rotation_z(xform.roll);
        let pos = xform.pos;
        for ((v, &lp), &ln) in self
            .scratch
            .vertices
            .iter_mut()
            .zip(&self.local_positions)
            .zip(&self.local_normals)
        {
            v.position = (rot * lp + pos).to_array();
            v.normal = (rot * ln).normalize_or(Vec3::Y).to_array();
        }
        self.last_xform = xform;
    }

    fn sync_gpu_if_changed(
        &mut self,
        renderer: &PbrRenderer,
        gpu_batches: &mut [GpuMeshBatch],
        xform: DynamicActorTransform,
        pos_eps: f32,
        ang_eps: f32,
    ) {
        if !xform.differs_from(&self.last_xform, pos_eps, ang_eps) {
            return;
        }
        self.apply_transform_to_scratch(xform);
        if let Some(uploaded) = renderer.upload_batch(&self.scratch)
            && let Some(slot) = gpu_batches.get_mut(self.gpu_slot)
        {
            *slot = uploaded;
            self.gpu_updates += 1;
        }
    }
}

// ============================================================================
// World Metadata & Fallback Geometry (Platinum Dove & Helios Dust)
// ============================================================================

struct LoadedWorld {
    kind: PlayableWorldKind,
    planet_id: String,
    fscn: LoadedFscnMetadata,
    static_gpu: Vec<GpuMeshBatch>,
    bramble_pbr: Option<DynamicCookedActor>,
    dobrai_pbr: Option<DynamicCookedActor>,
    dove_pkg: Option<FmodAreaPackage>,
    planet_cook: Option<ProceduralPlanetCook>,
    sisko_obstacles: Vec<SiskoObstacle>,
    minimap_rooms: Vec<MinimapRoomRect>,
    minimap_extent: f32,
    npc_pos: Vec3,
    enemy_pos: Vec3,
    spawn_pos: Vec3,
    spawn_yaw: f32,
    sky_mode: f32,
    water_level_y: f32,
}

impl LoadedWorld {
    fn sample_walk_height(&self, x: f32, z: f32) -> Option<(f32, String)> {
        match self.kind {
            PlayableWorldKind::WaldariaRainlineFalls => {
                if !(-38.0..=38.0).contains(&x) || !(-38.0..=38.0).contains(&z) {
                    return None;
                }
                let y = RainlineWorld::sample_terrain_height(x, z);
                let river_y = RainlineWorld::sample_river_surface(x, z);
                if y < river_y - 0.12 {
                    return None;
                }
                let zone = if z < -15.0 {
                    "NEPTUNE FALLS PLUNGE BANK"
                } else if z > 6.0 {
                    "CAUSEWAY BRIDGE OVERLOOK"
                } else {
                    "RAINLINE MOSSY CREEK BANK"
                };
                Some((y, zone.into()))
            }
            PlayableWorldKind::AhtoFernbankCoast => {
                Some((2.0, "FERNBANK COASTAL BAY".into()))
            }
            PlayableWorldKind::PlatinumDoveInterior => {
                let pkg = self.dove_pkg.as_ref()?;
                let (surf, y, room) = pkg.query_walkmesh(x, z)?;
                if surf.is_walkable() {
                    Some((y, room.to_string()))
                } else {
                    None
                }
            }
            PlayableWorldKind::HeliosDustCanyons => {
                let cook = self.planet_cook.as_ref()?;
                let g = &cook.ground;
                if x < g.bounds_min_xz[0] + 2.0
                    || x > g.bounds_max_xz[0] - 2.0
                    || z < g.bounds_min_xz[1] + 2.0
                    || z > g.bounds_max_xz[1] - 2.0
                {
                    return None;
                }
                Some((g.sample_height(x, z), "SKIMMER CANYON TRACK".into()))
            }
        }
    }

    fn sample_ground_y_clamped(&self, x: f32, z: f32, fallback_y: f32) -> f32 {
        if self.kind == PlayableWorldKind::WaldariaRainlineFalls {
            return RainlineWorld::sample_terrain_height(x.clamp(-42.0, 42.0), z.clamp(-42.0, 42.0));
        }
        if let Some((y, _)) = self.sample_walk_height(x, z) {
            return y;
        }
        if let Some(cook) = &self.planet_cook {
            let g = &cook.ground;
            let cx = x.clamp(g.bounds_min_xz[0] + 0.5, g.bounds_max_xz[0] - 0.5);
            let cz = z.clamp(g.bounds_min_xz[1] + 0.5, g.bounds_max_xz[1] - 0.5);
            return g.sample_height(cx, cz);
        }
        fallback_y
    }

    fn sample_surface_normal(&self, x: f32, z: f32) -> Vec3 {
        if self.kind == PlayableWorldKind::WaldariaRainlineFalls {
            let eps = 0.25;
            let hx = RainlineWorld::sample_terrain_height(x - eps, z)
                - RainlineWorld::sample_terrain_height(x + eps, z);
            let hz = RainlineWorld::sample_terrain_height(x, z - eps)
                - RainlineWorld::sample_terrain_height(x, z + eps);
            return Vec3::new(hx, 2.0 * eps, hz).normalize_or(Vec3::Y);
        }
        if let Some(cook) = &self.planet_cook {
            return cook.ground.sample_normal(x, z).normalize_or(Vec3::Y);
        }
        Vec3::Y
    }
}

fn find_dry_rainline_bank_point(preferred_x: f32, z: f32, min_clearance: f32) -> Vec3 {
    let river_y = RainlineWorld::sample_river_surface(preferred_x, z);
    let mut x = preferred_x;
    for _ in 0..24 {
        let h = RainlineWorld::sample_terrain_height(x, z);
        if h >= river_y + min_clearance {
            return Vec3::new(x, h, z);
        }
        x += 0.45;
    }
    let h = RainlineWorld::sample_terrain_height(x, z);
    Vec3::new(x, h.max(river_y + 0.1), z)
}

fn build_rainline_sisko_obstacles(spawn_pos: Vec3, enemy_pos: Vec3) -> Vec<SiskoObstacle> {
    let lane_dir = (enemy_pos - spawn_pos).normalize_or(Vec3::NEG_Z);
    let lane_len = spawn_pos.distance(enemy_pos);
    let blocks_corridor = |p: Vec3, rad: f32| -> bool {
        let rel = p - spawn_pos;
        let proj = rel.dot(lane_dir);
        if proj > -1.0 && proj < lane_len + 1.0 {
            let perp = (rel - lane_dir * proj).length();
            if perp < rad + 1.25 {
                return true;
            }
        }
        false
    };

    // Real mossy canyon boulders & gorge cliffs flanking Rainline's creek bank
    let candidates: [([f32; 2], f32); 10] = [
        ([-6.8, -14.0], 2.2),
        ([-7.2, -19.5], 2.6),
        ([9.5, -15.5], 2.0),
        ([10.2, -9.0], 2.1),
        ([8.6, -21.0], 2.4),
        ([-5.4, -8.5], 1.8),
        ([6.8, -3.5], 1.9),
        ([-7.5, -24.5], 2.8),
        ([11.5, -12.5], 2.2),
        ([4.0, -24.0], 2.5),
    ];
    let lane_mid = (spawn_pos + enemy_pos) * 0.5;
    let mut out = Vec::new();
    for ([rx, rz], rad) in candidates {
        let ry = RainlineWorld::sample_terrain_height(rx, rz) + rad * 0.4;
        let pos = Vec3::new(rx, ry, rz);
        if blocks_corridor(pos, rad) {
            continue;
        }
        let normal = (lane_mid - pos).with_y(0.0).normalize_or(Vec3::Z);
        out.push(SiskoObstacle {
            center: pos,
            normal,
            face_radius: rad * 0.9,
            thickness: rad,
            material: SiskoSurfaceMaterial::Concrete,
        });
    }
    out
}

fn append_rock_instance(
    batch: &mut MeshBatch,
    rock: &RockForgeMesh,
    pos: Vec3,
    yaw_deg: f32,
    scale_xz: f32,
    scale_y: f32,
    base_rgb: Vec3,
    moss_rgb: Vec3,
    wetness: f32,
) {
    let rot = Quat::from_rotation_y(yaw_deg.to_radians());
    let base_idx = batch.vertices.len() as u32;
    let rough = (0.86 - wetness * 0.42).clamp(0.24, 0.94);
    for v in &rock.vertices {
        let local = Vec3::new(v.position.x * scale_xz, v.position.y * scale_y, v.position.z * scale_xz);
        let wp = pos + rot * local;
        let wn = (rot
            * Vec3::new(
                v.normal.x / scale_xz.max(0.1),
                v.normal.y / scale_y.max(0.1),
                v.normal.z / scale_xz.max(0.1),
            ))
        .normalize_or(Vec3::Y);
        let ao = 0.52 + 0.48 * v.crevice_ao.clamp(0.0, 1.0);
        let moss_w = (v.deposition * 0.65 + wn.y.max(0.0) * 0.35 * wetness).clamp(0.0, 0.80);
        let col = (base_rgb * (0.86 + 0.28 * v.mineral)).lerp(moss_rgb, moss_w) * ao;
        batch.vertices.push(GpuVertex {
            position: wp.to_array(),
            normal: wn.to_array(),
            uv: [v.mineral, v.deposition],
            color: [col.x, col.y, col.z, 1.0],
            mat_params: [rough, 0.04, 0.0, 0.0],
            extra: [MAT_ID_TERRAIN_ROCK_MOSS, 0.0, 1.25, ao],
        });
    }
    for &idx in &rock.indices {
        batch.indices.push(base_idx + idx);
    }
}

fn build_platinum_dove_pbr_batches() -> (Vec<MeshBatch>, FmodAreaPackage, Vec<MinimapRoomRect>) {
    let geo = build_platinum_dove_procedural_geometry();
    let shell = build_enclosed_cabin_shell();
    let pkg = build_platinum_dove_ebon_hawk_package();
    let mut opaque = MeshBatch::new_vertex_colored(false);
    let mut translucent = MeshBatch::new_vertex_colored(true);

    let push_poly = |tri: &foreplay_polyamour::TriangulatedMesh,
                     opaque: &mut MeshBatch,
                     translucent: &mut MeshBatch| {
        for chunk in tri.indices.chunks_exact(3) {
            let slot = tri
                .material_slots
                .get(chunk[0] as usize)
                .copied()
                .unwrap_or(MAT_PLATINUM_HULL);
            let (color, rough, metal, emissive, mat_id, is_trans) = match slot {
                MAT_PLATINUM_HULL => ([0.54, 0.59, 0.68, 1.0], 0.34, 0.72, 0.0, MAT_ID_STARSHIP_METAL, false),
                MAT_DECK_PLATE => ([0.18, 0.21, 0.27, 1.0], 0.48, 0.55, 0.0, MAT_ID_STARSHIP_METAL, false),
                MAT_LOUNGE_CARPET => ([0.44, 0.14, 0.20, 1.0], 0.88, 0.02, 0.0, MAT_ID_TEXTURED_GLB, false),
                MAT_HOLO_CYAN => ([0.14, 0.94, 1.0, 1.0], 0.14, 0.10, 3.2, MAT_ID_EMISSIVE_FX, false),
                MAT_WARM_WOOD => ([0.52, 0.30, 0.14, 1.0], 0.56, 0.04, 0.0, MAT_ID_TEXTURED_GLB, false),
                MAT_CANOPY_GLASS => ([0.18, 0.78, 1.0, 0.26], 0.08, 0.18, 0.55, MAT_ID_EMISSIVE_FX, true),
                MAT_CHROME_ACCENT => ([0.82, 0.86, 0.92, 1.0], 0.18, 0.92, 0.0, MAT_ID_STARSHIP_METAL, false),
                MAT_EMISSIVE_AMBER => ([1.0, 0.68, 0.22, 1.0], 0.15, 0.10, 3.0, MAT_ID_EMISSIVE_FX, false),
                _ => ([0.50, 0.54, 0.60, 1.0], 0.48, 0.40, 0.0, MAT_ID_STARSHIP_METAL, false),
            };
            let target: &mut MeshBatch = if is_trans { &mut *translucent } else { &mut *opaque };
            let v = |idx: u32| -> GpuVertex {
                let i = idx as usize;
                GpuVertex {
                    position: tri.positions[i].to_array(),
                    normal: tri.normals[i].normalize_or(Vec3::Y).to_array(),
                    uv: tri.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    color,
                    mat_params: [rough, metal, emissive, 0.0],
                    extra: [mat_id, 0.0, 1.0, 0.0],
                }
            };
            target.push_tri(v(chunk[0]), v(chunk[1]), v(chunk[2]));
        }
    };
    push_poly(&geo.triangulated, &mut opaque, &mut translucent);
    push_poly(&shell.triangulate(), &mut opaque, &mut translucent);

    for wtri in &pkg.walkmesh {
        let a = Vec3::from_array(wtri.vertices[0]) - Vec3::Y * 0.02;
        let b = Vec3::from_array(wtri.vertices[1]) - Vec3::Y * 0.02;
        let c = Vec3::from_array(wtri.vertices[2]) - Vec3::Y * 0.02;
        let mut n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if n.y < 0.0 {
            n = -n;
        }
        let (col, rough, metal, mat_id) = match wtri.surface {
            WalkmeshSurfaceKind::Carpet => ([0.36, 0.12, 0.18, 1.0], 0.90, 0.0, MAT_ID_TEXTURED_GLB),
            WalkmeshSurfaceKind::Wood => ([0.44, 0.25, 0.12, 1.0], 0.68, 0.04, MAT_ID_TEXTURED_GLB),
            WalkmeshSurfaceKind::NeonGlass => ([0.10, 0.30, 0.46, 1.0], 0.20, 0.45, MAT_ID_STARSHIP_METAL),
            _ => ([0.14, 0.18, 0.24, 1.0], 0.46, 0.52, MAT_ID_STARSHIP_METAL),
        };
        opaque.push_tri(
            GpuVertex::new(a.to_array(), n.to_array(), [0.0, 0.0], col, rough, metal, 0.0, mat_id),
            GpuVertex::new(b.to_array(), n.to_array(), [1.0, 0.0], col, rough, metal, 0.0, mat_id),
            GpuVertex::new(c.to_array(), n.to_array(), [0.5, 1.0], col, rough, metal, 0.0, mat_id),
        );
    }

    let rooms = pkg
        .rooms
        .iter()
        .map(|r| MinimapRoomRect {
            min_x: r.position[0] - r.bounds_half_extents[0],
            max_x: r.position[0] + r.bounds_half_extents[0],
            min_z: r.position[2] - r.bounds_half_extents[2],
            max_z: r.position[2] + r.bounds_half_extents[2],
            is_water: false,
        })
        .collect();
    (vec![opaque, translucent], pkg, rooms)
}

fn build_helios_batches(cook: &ProceduralPlanetCook) -> Result<(Vec<MeshBatch>, Vec<MinimapRoomRect>), String> {
    let ground = &cook.ground;
    let mut opaque = MeshBatch::new_vertex_colored(false);
    let mut translucent = MeshBatch::new_vertex_colored(true);
    translucent.casts_shadow = false;

    let gw = ground.grid_w;
    let gh = ground.grid_h;
    let base_v = opaque.vertices.len() as u32;
    for gz in 0..gh {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..gw {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.heights[gz * gw + gx];
            let n = ground.sample_normal(x, z);
            let slope = 1.0 - n.y.clamp(0.0, 1.0);
            let col = Vec3::new(0.46, 0.24, 0.085)
                .lerp(Vec3::new(0.24, 0.085, 0.032), (slope * 3.0).clamp(0.0, 0.9));
            let mat_id = if slope > 0.30 { MAT_ID_TERRAIN_ROCK_MOSS } else { MAT_ID_DESERT_SAND };
            opaque.vertices.push(GpuVertex::new(
                [x, h, z],
                n.to_array(),
                [gx as f32 / gw as f32, gz as f32 / gh as f32],
                [col.x, col.y, col.z, 1.0],
                0.86,
                0.02,
                0.0,
                mat_id,
            ));
        }
    }
    for gz in 0..gh - 1 {
        for gx in 0..gw - 1 {
            let i00 = base_v + (gz * gw + gx) as u32;
            opaque.indices.extend_from_slice(&[
                i00,
                i00 + gw as u32,
                i00 + gw as u32 + 1,
                i00,
                i00 + gw as u32 + 1,
                i00 + 1,
            ]);
        }
    }

    let mut cfg = RockForgeConfig::preset(RockArchetype::LayeredSandstone, 1.0, 1.45, 0x4845_5A1D);
    cfg.subdivisions = 10;
    let mesa = RockForgeGenerator::build(&cfg).map_err(|e| format!("mesa: {e}"))?;
    for rock in &cook.rocks {
        let mut rpos = Vec3::from_array(rock.position);
        rpos.y = ground.sample_height(rpos.x, rpos.z) - rock.height_m * 0.28;
        append_rock_instance(
            &mut opaque,
            &mesa,
            rpos,
            rock.rotation_yaw_deg,
            rock.radius_m * 1.15,
            rock.height_m * 0.90,
            Vec3::new(0.28, 0.095, 0.038),
            Vec3::new(0.56, 0.28, 0.10),
            0.05,
        );
    }

    let rooms = vec![MinimapRoomRect {
        min_x: -60.0,
        max_x: 60.0,
        min_z: -60.0,
        max_z: 60.0,
        is_water: false,
    }];
    Ok((vec![opaque, translucent], rooms))
}

fn resolve_project_path(rel: &str) -> PathBuf {
    let manifest_candidate = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    if manifest_candidate.exists() {
        return manifest_candidate;
    }
    PathBuf::from(rel)
}

fn load_or_cook_actor_cache(rel_glb: &str, rel_cache: &str) -> Result<CookedMeshCache, String> {
    let cache_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_cache);
    if cache_path.is_file()
        && let Ok(cached) = CookedMeshCache::load_fast(&cache_path)
        && !cached.indices.is_empty()
    {
        return Ok(cached);
    }
    let glb_path = resolve_project_path(rel_glb);
    CookedMeshCache::cook_from_glb_path(&glb_path, &cache_path)
}

fn start_audio_engine(
    kind: PlayableWorldKind,
    use_hardware: bool,
) -> Result<StarlightAudioEngine, String> {
    let (set_piece, preset) = kind.audio_config();
    if use_hardware {
        match StarlightAudioEngine::try_start_hardware(set_piece, preset) {
            Ok(engine) => Ok(engine),
            Err(_) => StarlightAudioEngine::new_virtual(set_piece, preset)
                .map_err(|e| format!("StarlightAudioEngine::new_virtual: {e}")),
        }
    } else {
        StarlightAudioEngine::new_virtual(set_piece, preset)
            .map_err(|e| format!("StarlightAudioEngine::new_virtual: {e}"))
    }
}

fn register_dobrai_combatant(game: &mut StarlightGameState, boss: &DobraiBossState) {
    game.combat.rtwp.register_combatant(D20CombatantStats {
        id: DOBRAI_ACTOR_ID.to_string(),
        hp: boss.hp,
        max_hp: boss.max_hp,
        attack_bonus: 15,
        defense_ac: 20,
        damage_dice_count: 3,
        damage_die_sides: 8,
        damage_bonus: 10,
        crit_threat_min: 18,
        crit_multiplier: 2,
        saves: SavingThrowBonuses {
            fortitude: 13,
            reflex: 11,
            will: 12,
        },
    });
}

fn sync_dobrai_rtwp_hp(game: &mut StarlightGameState, boss: &DobraiBossState) {
    if let Some(stats) = game.combat.rtwp.combatants.get_mut(DOBRAI_ACTOR_ID) {
        stats.hp = boss.hp.clamp(0, boss.max_hp);
        stats.max_hp = boss.max_hp;
    }
}

fn extract_pelvis_bob(output: Option<&SharedAnimOutput>, rest_y: f32) -> f32 {
    output
        .and_then(|o| o.canonical_component_space.first())
        .map(|j| (j.translation.y - rest_y).clamp(-0.14, 0.14))
        .unwrap_or(0.0)
}

// ============================================================================
// Live Interactive Game Session State (Rainline + Fernbank + All 6 KOTOR Systems)
// ============================================================================

#[derive(Default)]
struct InputFlags {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    sprint: bool,
    jump: bool,
    orbit_left: bool,
    orbit_right: bool,
}

#[derive(Clone, Debug)]
enum CoopCliMode {
    None,
    Host,
    Join(SocketAddr),
}

struct InteractiveSession {
    game: StarlightGameState,
    campaign: StarlightCampaign,
    audio: StarlightAudioEngine,
    use_hardware_audio: bool,
    viewport_w: u32,
    viewport_h: u32,
    // Promoted Foreplay AAA Engine #1: Rainline (Waldaria Forest Waterfall Canyon + Neptune GPU Waterfalls)
    rainline_world: Option<RainlineWorld>,
    rainline_gfx: Option<RainlineGraphics>,
    rainline_actors_scratch: RainlineMesh,
    rainline_star_light: RainlineBakedActor,
    rainline_tekkajem: RainlineBakedActor,
    rainline_mutan: RainlineBakedActor,
    rainline_pegas: RainlineBakedActor,
    rainline_twin_blades: RainlineBakedActor,
    rainline_bramble: RainlineBakedActor,
    rainline_dobrai: RainlineBakedActor,
    rainline_bramble_updates: u64,
    rainline_dobrai_updates: u64,
    rainline_last_bramble_xform: Option<DynamicActorTransform>,
    rainline_last_dobrai_xform: Option<DynamicActorTransform>,
    rainline_engine_active: bool,
    // Promoted Foreplay AAA Engine #2: Fernbank Island (Ahto Pacific / Earth Coastal Pier + Built-In Mechanics)
    fernbank_state: Option<fernbank_island::IslandState>,
    fernbank_renderer: Option<IslandRenderer>,
    fernbank_engine_active: bool,
    fernbank_camera_override: Option<FernbankCameraFrame>,
    // Fallback PBR Renderer for Platinum Dove Interior & Helios Dust Canyons
    pbr_renderer: Option<PbrRenderer>,
    // 1. Live `SharedAnimRuntime` + Canonical `FPCLIPS1` `starlight_core.fipack` (15 actors, 8 clips)
    anim_rigs: StarlightAnimRigSet,
    jem_anim: Option<SharedAnimOutput>,
    mutan_anim: Option<SharedAnimOutput>,
    bramble_anim: Option<SharedAnimOutput>,
    dobrai_anim: Option<SharedAnimOutput>,
    // 2. Live 120 Hz `StarlightBallisticCombatBridge` + real `SiskoObstacle`s + delivery counter
    ballistics: StarlightBallisticCombatBridge,
    sisko_hits_delivered: u64,
    // 3. Live 18-planet `GalaxyDialogueCatalog`, 3-phase `DobraiBossState`, `foreplay-ai` `StarlightEnemyAi`
    dialogue_catalog: GalaxyDialogueCatalog,
    active_dialogue: Option<GalaxyDialogueEntry>,
    dobrai_boss: DobraiBossState,
    dobrai_ai: StarlightEnemyAi,
    dobrai_pos: Vec3,
    dobrai_start_pos: Vec3,
    dobrai_yaw: f32,
    dobrai_hit_react_timer: f32,
    dobrai_collapse_t: f32,
    dobrai_last_intent: EnemyTacticalIntent,
    dobrai_distracted_by_decoy: bool,
    bramble_yaw: f32,
    // 4. All 7 TekkaJem Action Pillars
    tekka: TekkaJemActionState,
    tekka_pillars_exercised: BTreeSet<&'static str>,
    grapple_timer: f32,
    grapple_start: Vec3,
    grapple_end: Vec3,
    lance_timer: f32,
    lance_origin: Vec3,
    lance_target: Vec3,
    lance_returning: bool,
    // 5. Optional Live `foreplay-net` UDP Co-Op Session
    coop_session: Option<StarlightCoopSession>,
    // Real Authored Character, Mech, Weapon & Ship GLB Caches (`.fpcache`)
    star_light_cache: CookedMeshCache,
    tekkajem_cache: CookedMeshCache,
    mutan_cache: CookedMeshCache,
    pegas_cache: CookedMeshCache,
    twin_blades_cache: CookedMeshCache,
    bramble_cache: CookedMeshCache,
    dobrai_cache: CookedMeshCache,
    dove_exterior_cache: CookedMeshCache,
    world: LoadedWorld,
    // Player / Camera / HUD State
    player_pos: Vec3,
    player_yaw: f32,
    cam_yaw: f32,
    cam_pitch: f32,
    cam_dist: f32,
    rainline_cam_override: Option<RainlineView>,
    current_room_label: String,
    tactical_paused: bool,
    sim_time: f32,
    footstep_timer: f32,
    active_slot: Option<u8>,
    active_slot_timer: f32,
    // Active ability VFX timers & world anchors
    voltekka_timer: f32,
    voltekka_origin: Vec3,
    voltekka_end: Vec3,
    cymatic_timer: f32,
    cymatic_origin: Vec3,
    blaster_timer: f32,
    blaster_start: Vec3,
    blaster_end: Vec3,
    // Modals & Telemetry
    galaxy_map_open: bool,
    galaxy_selected_idx: usize,
    toast: Option<(String, f32)>,
    audio_sum_sq_l: f64,
    audio_sum_sq_r: f64,
    audio_sample_count: u64,
    start_pos: Vec3,
    voltekka_fired: bool,
    dialogue_opened: bool,
    vibe_pulse_fired: bool,
    blaster_fired: bool,
}

impl InteractiveSession {
    fn new(
        initial_world: PlayableWorldKind,
        viewport_w: u32,
        viewport_h: u32,
        use_hardware_audio: bool,
        coop_mode: CoopCliMode,
    ) -> Result<Self, String> {
        let mut game = StarlightGameState::new(DisplayNameMode::PublicAlias, 42)
            .map_err(|e| format!("StarlightGameState::new: {e}"))?;
        let _ = game.recruit("bramble");
        game.water.set_biome(initial_world.water_biome());

        let campaign = StarlightCampaign::new(&game.catalog)
            .map_err(|e| format!("StarlightCampaign::new: {e}"))?;
        let audio = start_audio_engine(initial_world, use_hardware_audio)?;
        let anim_rigs = StarlightAnimRigSet::canonical()
            .map_err(|e| format!("StarlightAnimRigSet::canonical: {e}"))?;
        let dialogue_catalog = build_galaxy_dialogue_catalog()
            .map_err(|e| format!("build_galaxy_dialogue_catalog: {e}"))?;

        let star_light_cache = load_or_cook_actor_cache(
            "assets/characters/star_light_jem.glb",
            "assets/cache/star_light_jem.fpcache",
        )?;
        let tekkajem_cache = load_or_cook_actor_cache(
            "assets/characters/tekkajem_armor.glb",
            "assets/cache/tekkajem_armor.fpcache",
        )?;
        let mutan_cache = load_or_cook_actor_cache(
            "assets/characters/chime01_mutan.glb",
            "assets/cache/chime01_mutan.fpcache",
        )?;
        let pegas_cache = load_or_cook_actor_cache(
            "assets/characters/pegas_mech.glb",
            "assets/cache/pegas_mech.fpcache",
        )?;
        let twin_blades_cache = load_or_cook_actor_cache(
            "assets/weapons/twin_blades_of_the_moon.glb",
            "assets/cache/twin_blades_of_the_moon.fpcache",
        )?;
        let bramble_cache = load_or_cook_actor_cache(
            "assets/characters/bramble_sasquatch.glb",
            "assets/cache/bramble_sasquatch.fpcache",
        )?;
        let dobrai_cache = load_or_cook_actor_cache(
            "assets/characters/dobrai_boss_ue5.glb",
            "assets/cache/dobrai_boss_ue5.fpcache",
        )?;
        let dove_exterior_cache = load_or_cook_actor_cache(
            "assets/ships/platinum_dove_exterior.glb",
            "assets/cache/platinum_dove_exterior.fpcache",
        )?;

        let rainline_star_light = RainlineBakedActor::from_cooked(
            &star_light_cache,
            1.7000,
            [1.06, 1.04, 1.06],
            RAINLINE_SURFACE_PURE_COLOR,
            0.52,
            Some(ArmRelaxConfig::STAR_LIGHT_JEM),
        );
        let rainline_tekkajem = RainlineBakedActor::from_cooked(
            &tekkajem_cache,
            1.6300,
            [1.10, 1.08, 1.12],
            RAINLINE_SURFACE_GLOSS_METAL,
            0.28,
            Some(ArmRelaxConfig::TEKKAJEM_ARMOR),
        );
        let rainline_mutan = RainlineBakedActor::from_cooked(
            &mutan_cache,
            0.8225,
            [1.12, 1.12, 1.14],
            RAINLINE_SURFACE_GLOSS_METAL,
            0.26,
            Some(ArmRelaxConfig::MUTAN_CHIBI),
        );
        let rainline_pegas = RainlineBakedActor::from_cooked(
            &pegas_cache,
            2.0742,
            [1.12, 1.12, 1.15],
            RAINLINE_SURFACE_GLOSS_METAL,
            0.24,
            Some(ArmRelaxConfig::PEGAS_MECH),
        );
        let rainline_twin_blades = RainlineBakedActor::from_cooked_prop(
            &twin_blades_cache,
            2.1300,
            [1.22, 1.24, 1.32],
            RAINLINE_SURFACE_GLOSS_METAL,
            0.16,
        );
        let rainline_bramble = RainlineBakedActor::from_cooked(
            &bramble_cache,
            2.35,
            [1.15, 1.05, 0.98],
            RAINLINE_SURFACE_PURE_COLOR,
            0.80,
            Some(ArmRelaxConfig::STANDARD_HUMANOID),
        );
        let rainline_dobrai = RainlineBakedActor::from_cooked(
            &dobrai_cache,
            2.68,
            [1.08, 0.96, 1.22],
            RAINLINE_SURFACE_GLOSS_METAL,
            0.24,
            Some(ArmRelaxConfig::STANDARD_HUMANOID),
        );

        let planet_id = match initial_world {
            PlayableWorldKind::PlatinumDoveInterior => "platinum_dove",
            PlayableWorldKind::WaldariaRainlineFalls => "waldaria",
            PlayableWorldKind::AhtoFernbankCoast => "ahto_pacific",
            PlayableWorldKind::HeliosDustCanyons => "helios_dust",
        };
        game.dove.current_planet = if planet_id == "platinum_dove" {
            "station_zero".to_string()
        } else {
            planet_id.to_string()
        };

        let mut pbr_renderer = None;
        let world = Self::load_world(
            &mut pbr_renderer,
            viewport_w,
            viewport_h,
            initial_world,
            planet_id,
            &bramble_cache,
            &dobrai_cache,
        )?;
        let spawn = world.spawn_pos;
        let yaw = world.spawn_yaw;
        let room_label = world
            .sample_walk_height(spawn.x, spawn.z)
            .map(|(_, r)| r)
            .unwrap_or_else(|| "RAINLINE MOSSY CREEK BANK".into());

        let dobrai_boss = DobraiBossState::new();
        register_dobrai_combatant(&mut game, &dobrai_boss);

        let dobrai_pos = world.enemy_pos;
        let dobrai_to_player = (spawn - dobrai_pos).with_y(0.0);
        let dobrai_yaw = dobrai_to_player.x.atan2(dobrai_to_player.z);
        let dobrai_ai = StarlightEnemyAi::new(
            DOBRAI_ACTOR_ID,
            dobrai_pos,
            dobrai_to_player.normalize_or(Vec3::NEG_Z),
        );

        let bramble_to_player = (spawn - world.npc_pos).with_y(0.0);
        let bramble_yaw = bramble_to_player.x.atan2(bramble_to_player.z);

        let mut ballistics = StarlightBallisticCombatBridge::new();
        let _ = ballistics.upsert_spatial_proxy(CombatantSpatialProxy {
            actor_id: DOBRAI_ACTOR_ID.to_string(),
            center: dobrai_pos + Vec3::Y * 1.35,
            radius: 1.55,
            hit_zone: SiskoHitZone::Torso,
            surface: SiskoSurfaceMaterial::Metal,
        });

        let tekka = TekkaJemActionState::new(spawn);
        let coop_session = Self::init_coop_session(coop_mode)?;

        let mut session = Self {
            game,
            campaign,
            audio,
            use_hardware_audio,
            viewport_w,
            viewport_h,
            rainline_world: None,
            rainline_gfx: None,
            rainline_actors_scratch: RainlineMesh::default(),
            rainline_star_light,
            rainline_tekkajem,
            rainline_mutan,
            rainline_pegas,
            rainline_twin_blades,
            rainline_bramble,
            rainline_dobrai,
            rainline_bramble_updates: 0,
            rainline_dobrai_updates: 0,
            rainline_last_bramble_xform: None,
            rainline_last_dobrai_xform: None,
            rainline_engine_active: false,
            fernbank_state: None,
            fernbank_renderer: None,
            fernbank_engine_active: false,
            fernbank_camera_override: None,
            pbr_renderer,
            anim_rigs,
            jem_anim: None,
            mutan_anim: None,
            bramble_anim: None,
            dobrai_anim: None,
            ballistics,
            sisko_hits_delivered: 0,
            dialogue_catalog,
            active_dialogue: None,
            dobrai_boss,
            dobrai_ai,
            dobrai_pos,
            dobrai_start_pos: dobrai_pos,
            dobrai_yaw,
            dobrai_hit_react_timer: 0.0,
            dobrai_collapse_t: 0.0,
            dobrai_last_intent: EnemyTacticalIntent::FlankTarget,
            dobrai_distracted_by_decoy: false,
            bramble_yaw,
            tekka,
            tekka_pillars_exercised: BTreeSet::new(),
            grapple_timer: 0.0,
            grapple_start: Vec3::ZERO,
            grapple_end: Vec3::ZERO,
            lance_timer: 0.0,
            lance_origin: Vec3::ZERO,
            lance_target: Vec3::ZERO,
            lance_returning: false,
            coop_session,
            star_light_cache,
            tekkajem_cache,
            mutan_cache,
            pegas_cache,
            twin_blades_cache,
            bramble_cache,
            dobrai_cache,
            dove_exterior_cache,
            world,
            player_pos: spawn,
            player_yaw: yaw,
            cam_yaw: yaw,
            cam_pitch: 0.14,
            cam_dist: 6.4,
            rainline_cam_override: None,
            current_room_label: room_label,
            tactical_paused: false,
            sim_time: 2.8,
            footstep_timer: 0.0,
            active_slot: None,
            active_slot_timer: 0.0,
            voltekka_timer: 0.0,
            voltekka_origin: Vec3::ZERO,
            voltekka_end: Vec3::ZERO,
            cymatic_timer: 0.0,
            cymatic_origin: Vec3::ZERO,
            blaster_timer: 0.0,
            blaster_start: Vec3::ZERO,
            blaster_end: Vec3::ZERO,
            galaxy_map_open: false,
            galaxy_selected_idx: 0,
            toast: Some(("STARLIGHT KOTOR 3 // RAINLINE + FERNBANK AAA ONLINE".into(), 3.2)),
            audio_sum_sq_l: 0.0,
            audio_sum_sq_r: 0.0,
            audio_sample_count: 0,
            start_pos: spawn,
            voltekka_fired: false,
            dialogue_opened: false,
            vibe_pulse_fired: false,
            blaster_fired: false,
        };

        if initial_world == PlayableWorldKind::WaldariaRainlineFalls {
            session.ensure_rainline_ready()?;
        } else if initial_world == PlayableWorldKind::AhtoFernbankCoast {
            session.ensure_fernbank_ready()?;
        }
        Ok(session)
    }

    fn ensure_rainline_ready(&mut self) -> Result<(), String> {
        if self.rainline_world.is_none() {
            let world = RainlineWorld::build_default()?;
            let gfx = RainlineGraphics::offscreen(&world, self.viewport_w, self.viewport_h)?;
            let adapter = gfx.adapter();
            println!(
                "[starlight-play] Promoted Rainline Engine ONLINE: {} ({:?}) | solid_verts={} water_verts={}",
                adapter.name,
                adapter.backend,
                world.solid_vertex_count(),
                world.water_vertex_count(),
            );
            self.rainline_world = Some(world);
            self.rainline_gfx = Some(gfx);
        }
        self.rainline_engine_active = true;
        Ok(())
    }

    fn ensure_fernbank_ready(&mut self) -> Result<(), String> {
        if self.fernbank_state.is_none() {
            let state = fernbank_island::IslandState::new_default();
            let mut renderer = IslandRenderer::new_headless(self.viewport_w, self.viewport_h)?;
            state.upload_to_renderer(&mut renderer);

            // Upload Slot 0: The Platinum Dove Exterior (sleek metallic silver-platinum corvette, 26m span!)
            let (dove_v, dove_i) = cooked_cache_to_fernbank_prop(
                &self.dove_exterior_cache,
                26.0,
                true,
                MAT_VEHICLE_PAINT,
                0.16,
                [1.18, 1.20, 1.24],
                None,
            );
            state.upload_custom_prop(&mut renderer, FERNBANK_SLOT_PLATINUM_DOVE, &dove_v, &dove_i);

            // Upload Slot 1: Real TekkaJem Armored Star Light (`tekkajem_armor.glb`, 1.63m tall!)
            let (tekka_v, tekka_i) = cooked_cache_to_fernbank_prop(
                &self.tekkajem_cache,
                1.6300,
                false,
                MAT_MOUNTED_VEHICLE,
                0.28,
                [1.10, 1.08, 1.12],
                Some(ArmRelaxConfig::TEKKAJEM_ARMOR),
            );
            state.upload_custom_prop(&mut renderer, FERNBANK_SLOT_TEKKAJEM, &tekka_v, &tekka_i);

            // Upload Slot 2: Bramble Sasquatch (true UV-sampled fur PBR!)
            let (bramble_v, bramble_i) = cooked_cache_to_fernbank_prop(
                &self.bramble_cache,
                2.40,
                false,
                MAT_MOUNTED_VEHICLE,
                0.78,
                [1.12, 1.05, 1.00],
                Some(ArmRelaxConfig::STANDARD_HUMANOID),
            );
            state.upload_custom_prop(&mut renderer, FERNBANK_SLOT_BRAMBLE, &bramble_v, &bramble_i);

            // Upload Slot 3: Real Mutan (`chime01_mutan.glb`, 0.8225m tall!)
            let (mutan_v, mutan_i) = cooked_cache_to_fernbank_prop(
                &self.mutan_cache,
                0.8225,
                false,
                MAT_MOUNTED_VEHICLE,
                0.26,
                [1.12, 1.12, 1.14],
                Some(ArmRelaxConfig::MUTAN_CHIBI),
            );
            state.upload_custom_prop(&mut renderer, FERNBANK_SLOT_MUTAN, &mutan_v, &mutan_i);

            println!(
                "[starlight-play] Promoted Fernbank Island Engine ONLINE | custom props uploaded: Platinum Dove ({} tris), TekkaJem ({} tris), Bramble ({} tris), Mutan ({} tris)",
                dove_i.len() / 3,
                tekka_i.len() / 3,
                bramble_i.len() / 3,
                mutan_i.len() / 3,
            );

            self.fernbank_state = Some(state);
            self.fernbank_renderer = Some(renderer);
        }
        self.fernbank_engine_active = true;
        Ok(())
    }

    fn active_adapter_name(&self) -> String {
        if let Some(gfx) = &self.rainline_gfx {
            return format!("{} ({:?})", gfx.adapter().name, gfx.adapter().backend);
        }
        if let Some(pbr) = &self.pbr_renderer {
            return pbr.adapter_name.clone();
        }
        "Apple Metal (wgpu)".to_string()
    }

    fn fernbank_play_mode_label(&self) -> String {
        self.fernbank_state
            .as_ref()
            .map(|s| s.gameplay().mode().label().to_string())
            .unwrap_or_else(|| "NONE".to_string())
    }

    fn init_coop_session(mode: CoopCliMode) -> Result<Option<StarlightCoopSession>, String> {
        match mode {
            CoopCliMode::None => Ok(None),
            CoopCliMode::Host => {
                let mut relay = InviteRelayDirectory::new("udp://127.0.0.1", 300_000);
                let bind: SocketAddr = "127.0.0.1:0".parse().expect("valid loopback addr");
                let host = StarlightCoopSession::create_host(
                    &mut relay,
                    "player1",
                    0x57A2_1001,
                    STARLIGHT_MAX_COOP_PLAYERS,
                    bind,
                    1_000,
                )
                .map_err(|e| format!("coop host failed: {e}"))?;
                let addr = host
                    .local_addr()
                    .map_err(|e| format!("coop local_addr failed: {e}"))?;
                println!(
                    "[starlight-play] CO-OP HOST LIVE | addr={} invite_code={} max_players={}",
                    addr,
                    host.invite_code(),
                    host.max_players()
                );
                Ok(Some(host))
            }
            CoopCliMode::Join(host_addr) => {
                let mut relay = InviteRelayDirectory::new("udp://127.0.0.1", 300_000);
                let seed = relay
                    .create_session("player1", 0x57A2_1001, STARLIGHT_MAX_COOP_PLAYERS, 1_000)
                    .map_err(|e| format!("coop relay seed failed: {e}"))?;
                let client = StarlightCoopSession::join_client(
                    &mut relay,
                    &seed.invite_code,
                    1,
                    "player2",
                    host_addr,
                    1_050,
                )
                .map_err(|e| format!("coop join {host_addr} failed: {e}"))?;
                println!(
                    "[starlight-play] CO-OP CLIENT CONNECTING -> {} (invite_code={})",
                    host_addr,
                    client.invite_code()
                );
                Ok(Some(client))
            }
        }
    }

    fn load_world(
        pbr_renderer: &mut Option<PbrRenderer>,
        viewport_w: u32,
        viewport_h: u32,
        kind: PlayableWorldKind,
        planet_id: &str,
        bramble_cache: &CookedMeshCache,
        dobrai_cache: &CookedMeshCache,
    ) -> Result<LoadedWorld, String> {
        let fscn = load_planet_fscn(planet_id, kind)?;

        match kind {
            PlayableWorldKind::WaldariaRainlineFalls => {
                // Stage Star Light, Bramble, Chime-01, and Dobrai Boss along Rainline's mossy right
                // creek bank with generous 7m combat standoff framing the roaring Neptune GPU waterfall!
                let spawn_pos = find_dry_rainline_bank_point(3.6, -9.2, 0.25);
                let npc_pos = find_dry_rainline_bank_point(5.8, -12.6, 0.30);
                let enemy_pos = find_dry_rainline_bank_point(0.9, -17.4, 0.16);
                let to_enemy = (enemy_pos - spawn_pos).with_y(0.0);
                let spawn_yaw = to_enemy.x.atan2(to_enemy.z);
                let sisko_obstacles = build_rainline_sisko_obstacles(spawn_pos, enemy_pos);
                let minimap_rooms = vec![
                    MinimapRoomRect { min_x: -28.0, max_x: 28.0, min_z: -30.0, max_z: 24.0, is_water: false },
                    MinimapRoomRect { min_x: -6.5, max_x: 1.5, min_z: -28.0, max_z: 22.0, is_water: true },
                ];
                let water_level_y = RainlineWorld::sample_river_surface(spawn_pos.x, spawn_pos.z);

                Ok(LoadedWorld {
                    kind,
                    planet_id: planet_id.to_string(),
                    fscn,
                    static_gpu: Vec::new(),
                    bramble_pbr: None,
                    dobrai_pbr: None,
                    dove_pkg: None,
                    planet_cook: None,
                    sisko_obstacles,
                    minimap_rooms,
                    minimap_extent: 34.0,
                    npc_pos,
                    enemy_pos,
                    spawn_pos,
                    spawn_yaw,
                    sky_mode: 2.0,
                    water_level_y,
                })
            }
            PlayableWorldKind::AhtoFernbankCoast => {
                let spawn_pos = Vec3::new(0.0, 2.5, -52.0);
                let npc_pos = Vec3::new(5.5, 2.5, -48.0);
                let enemy_pos = Vec3::new(-9.0, 2.5, -46.0);
                let minimap_rooms = vec![
                    MinimapRoomRect { min_x: -220.0, max_x: 220.0, min_z: -220.0, max_z: 220.0, is_water: true },
                    MinimapRoomRect { min_x: -140.0, max_x: 140.0, min_z: -130.0, max_z: 130.0, is_water: false },
                ];
                Ok(LoadedWorld {
                    kind,
                    planet_id: planet_id.to_string(),
                    fscn,
                    static_gpu: Vec::new(),
                    bramble_pbr: None,
                    dobrai_pbr: None,
                    dove_pkg: None,
                    planet_cook: None,
                    sisko_obstacles: vec![SiskoObstacle {
                        center: Vec3::new(14.0, 3.0, -40.0),
                        normal: Vec3::NEG_X,
                        face_radius: 2.2,
                        thickness: 1.0,
                        material: SiskoSurfaceMaterial::Concrete,
                    }],
                    minimap_rooms,
                    minimap_extent: 220.0,
                    npc_pos,
                    enemy_pos,
                    spawn_pos,
                    spawn_yaw: 0.0,
                    sky_mode: 3.0,
                    water_level_y: 0.0,
                })
            }
            PlayableWorldKind::PlatinumDoveInterior | PlayableWorldKind::HeliosDustCanyons => {
                if pbr_renderer.is_none() {
                    *pbr_renderer = Some(PbrRenderer::new_headless(viewport_w, viewport_h)?);
                }
                let renderer = pbr_renderer.as_ref().expect("pbr_renderer initialized");

                let (batches, dove_pkg, planet_cook, minimap_rooms, minimap_extent, npc_pos, enemy_pos, spawn_pos, spawn_yaw, default_sky) =
                    if kind == PlayableWorldKind::PlatinumDoveInterior {
                        let (batches, pkg, rooms) = build_platinum_dove_pbr_batches();
                        (
                            batches,
                            Some(pkg),
                            None,
                            rooms,
                            26.0,
                            Vec3::new(3.2, 0.0, -3.2),
                            Vec3::new(0.0, 0.0, -11.5),
                            Vec3::new(0.0, 0.0, 4.8),
                            0.0,
                            0.0,
                        )
                    } else {
                        let cook = cook_helios_dust_canyons().map_err(|e| format!("helios cook: {e}"))?;
                        let (batches, rooms) = build_helios_batches(&cook)?;
                        let sx = 4.0_f32;
                        let sz = -32.0_f32;
                        let sy = cook.ground.sample_height(sx, sz);
                        let nx = -6.0_f32;
                        let nz = -22.0_f32;
                        let ny = cook.ground.sample_height(nx, nz);
                        let ex = 10.0_f32;
                        let ez = -10.0_f32;
                        let ey = cook.ground.sample_height(ex, ez);
                        (
                            batches,
                            None,
                            Some(cook),
                            rooms,
                            72.0,
                            Vec3::new(nx, ny, nz),
                            Vec3::new(ex, ey, ez),
                            Vec3::new(sx, sy, sz),
                            0.15,
                            4.0,
                        )
                    };

                let sky_mode = sky_mode_from_fscn_preset(&fscn.sky_preset, default_sky);
                let mut static_gpu: Vec<GpuMeshBatch> =
                    batches.iter().filter_map(|b| renderer.upload_batch(b)).collect();

                let bramble_yaw = (spawn_pos - npc_pos).x.atan2((spawn_pos - npc_pos).z);
                let bramble_h = if kind == PlayableWorldKind::PlatinumDoveInterior { 2.08 } else { 2.40 };
                let bramble_slot = static_gpu.len();
                let bramble_pbr = DynamicCookedActor::new(
                    bramble_cache,
                    bramble_h,
                    [1.0, 1.0, 1.0, 1.0],
                    0.78,
                    0.05,
                    DynamicActorTransform { pos: npc_pos, yaw: bramble_yaw, pitch: 0.0, roll: 0.0 },
                    bramble_slot,
                );
                if let Some(gpu_b) = renderer.upload_batch(&bramble_pbr.scratch) {
                    static_gpu.push(gpu_b);
                }

                let dobrai_yaw = (spawn_pos - enemy_pos).x.atan2((spawn_pos - enemy_pos).z);
                let dobrai_h = if kind == PlayableWorldKind::PlatinumDoveInterior { 2.30 } else { 2.75 };
                let dobrai_slot = static_gpu.len();
                let dobrai_pbr = DynamicCookedActor::new(
                    dobrai_cache,
                    dobrai_h,
                    [0.92, 0.85, 1.0, 1.0],
                    0.28,
                    0.62,
                    DynamicActorTransform { pos: enemy_pos, yaw: dobrai_yaw, pitch: 0.0, roll: 0.0 },
                    dobrai_slot,
                );
                if let Some(gpu_d) = renderer.upload_batch(&dobrai_pbr.scratch) {
                    static_gpu.push(gpu_d);
                }

                let sisko_obstacles = vec![SiskoObstacle {
                    center: Vec3::new(6.0, 1.6, -4.0),
                    normal: Vec3::NEG_X,
                    face_radius: 2.0,
                    thickness: 0.5,
                    material: SiskoSurfaceMaterial::Metal,
                }];

                Ok(LoadedWorld {
                    kind,
                    planet_id: planet_id.to_string(),
                    fscn,
                    static_gpu,
                    bramble_pbr: Some(bramble_pbr),
                    dobrai_pbr: Some(dobrai_pbr),
                    dove_pkg,
                    planet_cook,
                    sisko_obstacles,
                    minimap_rooms,
                    minimap_extent,
                    npc_pos,
                    enemy_pos,
                    spawn_pos,
                    spawn_yaw,
                    sky_mode,
                    water_level_y: 0.0,
                })
            }
        }
    }

    fn switch_world(&mut self, planet_id: &str) {
        let kind = PlayableWorldKind::from_planet_id(planet_id);
        match Self::load_world(
            &mut self.pbr_renderer,
            self.viewport_w,
            self.viewport_h,
            kind,
            planet_id,
            &self.bramble_cache,
            &self.dobrai_cache,
        ) {
            Ok(w) => {
                if kind == PlayableWorldKind::WaldariaRainlineFalls
                    && let Err(e) = self.ensure_rainline_ready()
                {
                    self.set_toast(format!("RAINLINE INIT ERR: {e}"));
                    return;
                }
                if kind == PlayableWorldKind::AhtoFernbankCoast
                    && let Err(e) = self.ensure_fernbank_ready()
                {
                    self.set_toast(format!("FERNBANK INIT ERR: {e}"));
                    return;
                }

                self.player_pos = w.spawn_pos;
                self.player_yaw = w.spawn_yaw;
                self.cam_yaw = w.spawn_yaw;
                self.rainline_cam_override = None;
                self.fernbank_camera_override = None;
                self.current_room_label = w
                    .sample_walk_height(w.spawn_pos.x, w.spawn_pos.z)
                    .map(|(_, r)| r)
                    .unwrap_or_else(|| w.fscn.module_id.to_ascii_uppercase());
                self.game.water.set_biome(kind.water_biome());

                self.dobrai_boss = DobraiBossState::new();
                register_dobrai_combatant(&mut self.game, &self.dobrai_boss);
                self.dobrai_pos = w.enemy_pos;
                self.dobrai_start_pos = w.enemy_pos;
                let to_p = (w.spawn_pos - w.enemy_pos).with_y(0.0);
                self.dobrai_yaw = to_p.x.atan2(to_p.z);
                self.dobrai_ai = StarlightEnemyAi::new(
                    DOBRAI_ACTOR_ID,
                    w.enemy_pos,
                    to_p.normalize_or(Vec3::NEG_Z),
                );
                self.dobrai_collapse_t = 0.0;
                self.dobrai_hit_react_timer = 0.0;
                self.bramble_yaw = (w.spawn_pos - w.npc_pos).x.atan2((w.spawn_pos - w.npc_pos).z);

                self.ballistics = StarlightBallisticCombatBridge::new();
                let _ = self.ballistics.upsert_spatial_proxy(CombatantSpatialProxy {
                    actor_id: DOBRAI_ACTOR_ID.to_string(),
                    center: self.dobrai_pos + Vec3::Y * 1.35,
                    radius: 1.55,
                    hit_zone: SiskoHitZone::Torso,
                    surface: SiskoSurfaceMaterial::Metal,
                });
                self.tekka = TekkaJemActionState::new(w.spawn_pos);
                self.active_dialogue = None;
                self.world = w;
                if let Ok(new_audio) = start_audio_engine(kind, self.use_hardware_audio) {
                    self.audio = new_audio;
                }
                self.set_toast(format!("HYPERSPACE JUMP -> {}", self.world.kind.label()));
            }
            Err(e) => self.set_toast(format!("JUMP FAILED: {e}")),
        }
    }

    fn cycle_fernbank_play_mode(&mut self) {
        if let Some(fb) = &mut self.fernbank_state {
            let next = match fb.gameplay().mode() {
                PlayMode::OnFoot3P => PlayMode::Surfing,
                PlayMode::Surfing => PlayMode::Wingsuit,
                PlayMode::Wingsuit => PlayMode::Driving,
                PlayMode::Driving => PlayMode::Boating,
                PlayMode::Boating => PlayMode::VoyagerFPS1P,
                PlayMode::VoyagerFPS1P => PlayMode::OnFoot3P,
            };
            let world_clone = fb.world().clone();
            fb.gameplay_mut().switch_mode(next, &world_clone);
            self.set_toast(format!("FERNBANK COASTAL MECHANICS -> {}", next.label()));
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), 3.2));
    }

    // ------------------------------------------------------------------------
    // Ability & All 7 TekkaJem Action Pillar Triggers
    // ------------------------------------------------------------------------

    fn trigger_vibe_pulse(&mut self) {
        self.vibe_pulse_fired = true;
        self.active_slot = Some(1);
        self.active_slot_timer = 0.7;
        self.cymatic_timer = 3.2;
        self.cymatic_origin = self.player_pos;
        self.game.water.emit_cymatic_calming_pulse(self.player_pos, 1.45);
        self.audio.conductor_mut().judge_and_dispatch_beat(
            0.0,
            0.0,
            &mut self.game.combat,
            Some((&mut self.game.water, self.player_pos)),
        );
        self.audio
            .trigger_sfx(StarlightSfxKind::VibeResonanceChime, 0.0, 0.95);
        self.game.vibe_energy = (self.game.vibe_energy - 12.0).max(0.0);
        self.set_toast("VIBE RESONANCE PULSE // NEPTUNE CYMATIC CALMING ACTIVE!");
    }

    fn trigger_voltekka(&mut self) {
        self.voltekka_fired = true;
        self.tekka_pillars_exercised.insert("VoltekkaBeam");
        self.active_slot = Some(2);
        self.active_slot_timer = 1.2;
        let origin_base = self.player_pos + Vec3::Y * 1.32;
        let to_enemy = (self.dobrai_pos + Vec3::Y * 1.45) - origin_base;
        let (dir, beam_len) =
            if !self.dobrai_boss.is_defeated() && to_enemy.length() < 42.0 && to_enemy.length() > 1.0
            {
                let d = to_enemy.normalize();
                self.player_yaw = d.x.atan2(d.z);
                (d, to_enemy.length())
            } else {
                (
                    Vec3::new(self.player_yaw.sin(), -0.02, self.player_yaw.cos()).normalize(),
                    22.0,
                )
            };
        let origin = origin_base + dir * 0.45;
        let end = origin + dir * beam_len;
        self.voltekka_origin = origin;
        self.voltekka_end = end;
        self.voltekka_timer = 1.45;

        let receipt = self.tekka.execute_command(
            TekkaJemActionCommand::VoltekkaBeam {
                origin: origin.to_array(),
                direction: dir.to_array(),
                range_m: beam_len,
            },
            Some(&mut self.game.water),
            if !self.dobrai_boss.is_defeated() && to_enemy.length() < 42.0 {
                Some(&mut self.dobrai_boss)
            } else {
                None
            },
        );
        sync_dobrai_rtwp_hp(&mut self.game, &self.dobrai_boss);
        if receipt.damage_dealt > 0 {
            self.dobrai_hit_react_timer = 0.45;
        }
        self.audio
            .trigger_sfx(StarlightSfxKind::VoltekkaCharge, 0.0, 0.72);
        self.audio
            .trigger_sfx(StarlightSfxKind::VoltekkaDischarge, 0.0, 1.0);
        self.game.vibe_energy = (self.game.vibe_energy - 28.0).max(0.0);
        self.broadcast_coop_action("VoltekkaBeam");
        self.set_toast(format!(
            "VOLTEKKA BEAM -{} HP // DOBRAI {:?} {}/{}",
            receipt.damage_dealt, self.dobrai_boss.phase, self.dobrai_boss.hp, self.dobrai_boss.max_hp
        ));
    }

    fn trigger_synergy_decoy(&mut self) {
        self.tekka_pillars_exercised.insert("SynergyHologramDecoy");
        self.active_slot = Some(3);
        self.active_slot_timer = 0.8;
        let fwd = Vec3::new(self.player_yaw.sin(), 0.0, self.player_yaw.cos());
        let right = Vec3::new(-self.player_yaw.cos(), 0.0, self.player_yaw.sin());
        let cand = self.player_pos + fwd * 1.6 + right * 2.6;
        let dpos = if self.world.kind == PlayableWorldKind::WaldariaRainlineFalls {
            find_dry_rainline_bank_point(cand.x.max(1.0), cand.z, 0.14)
        } else {
            let y = self.world.sample_ground_y_clamped(cand.x, cand.z, self.player_pos.y);
            Vec3::new(cand.x, y, cand.z)
        };
        self.tekka.execute_command(
            TekkaJemActionCommand::SynergyHologramDecoy {
                position: dpos.to_array(),
                duration_ticks: 480,
            },
            None,
            None,
        );
        self.audio
            .trigger_sfx(StarlightSfxKind::VibeResonanceChime, 0.25, 0.75);
        self.broadcast_coop_action("SynergyHologramDecoy");
        self.set_toast("SYNERGY HOLOGRAM DECOY // DRAWING FOREPLAY-AI AGGRO!");
    }

    fn trigger_sisko_blaster(&mut self) {
        self.blaster_fired = true;
        self.active_slot = Some(4);
        self.active_slot_timer = 0.45;
        let muzzle = self.player_pos + Vec3::Y * 1.35;
        let target_center = self.dobrai_pos + Vec3::Y * 1.35;
        let to_enemy = target_center - muzzle;
        let aim_dir =
            if !self.dobrai_boss.is_defeated() && to_enemy.length() < 48.0 && to_enemy.length() > 0.5
            {
                let d = to_enemy.normalize();
                self.player_yaw = d.x.atan2(d.z);
                d
            } else {
                Vec3::new(self.player_yaw.sin(), 0.0, self.player_yaw.cos()).normalize()
            };

        let _ = self.ballistics.upsert_spatial_proxy(CombatantSpatialProxy {
            actor_id: DOBRAI_ACTOR_ID.to_string(),
            center: target_center,
            radius: 1.55,
            hit_zone: SiskoHitZone::Torso,
            surface: SiskoSurfaceMaterial::Metal,
        });
        match self.ballistics.fire_weapon(
            "jem",
            StarlightWeaponPreset::PulseAmp,
            muzzle,
            aim_dir,
        ) {
            Ok(_proj_id) => {
                self.blaster_start = muzzle;
                self.blaster_end = muzzle + aim_dir * to_enemy.length().min(28.0);
                self.blaster_timer = 0.35;
                self.audio
                    .trigger_sfx(StarlightSfxKind::SiskoBlasterShot, 0.15, 0.92);
                self.set_toast("SISKO PULSE-AMP FIRED (120 HZ BALLISTICS LIVE)");
            }
            Err(e) => self.set_toast(format!("SISKO FIRE ERR: {e}")),
        }
    }

    fn trigger_crystal_transform(&mut self) {
        self.tekka_pillars_exercised.insert("CrystalTransform");
        self.active_slot = Some(5);
        self.active_slot_timer = 0.8;
        self.tekka
            .execute_command(TekkaJemActionCommand::CrystalTransform, None, None);
        self.audio
            .trigger_sfx(StarlightSfxKind::VibeResonanceChime, 0.45, 0.95);
        self.broadcast_coop_action("CrystalTransform");
        self.set_toast("TEKKAMAN CRYSTAL TRANSFORM // +6 AC & 3X VIBE REGEN!");
    }

    fn trigger_pegas_surf_mount(&mut self) {
        if self.world.kind == PlayableWorldKind::AhtoFernbankCoast {
            self.cycle_fernbank_play_mode();
            return;
        }
        self.tekka_pillars_exercised.insert("PegasSurfMount");
        self.active_slot = Some(6);
        self.active_slot_timer = 0.8;
        let next = !self.tekka.pegas_surf_mounted;
        self.tekka.execute_command(
            TekkaJemActionCommand::PegasSurfMount { engage: next },
            None,
            None,
        );
        self.audio
            .trigger_sfx(StarlightSfxKind::VibeResonanceChime, -0.25, 0.72);
        self.broadcast_coop_action("PegasSurfMount");
        self.set_toast(if next {
            "PEGAS SURF MOUNT ENGAGED // 2.4X HOVER TRAVERSAL!"
        } else {
            "PEGAS SURF MOUNT DISMOUNTED"
        });
    }

    fn trigger_mag_boots(&mut self) {
        self.tekka_pillars_exercised.insert("MagBootsToggle");
        let next = !self.tekka.mag_boots_locked;
        let surf_n = self.world.sample_surface_normal(self.player_pos.x, self.player_pos.z);
        self.tekka.execute_command(
            TekkaJemActionCommand::MagBootsToggle {
                enabled: next,
                surface_normal: surf_n.to_array(),
            },
            None,
            None,
        );
        self.audio
            .trigger_sfx(StarlightSfxKind::FootstepSplash, 0.0, 0.65);
        self.broadcast_coop_action("MagBootsToggle");
        self.set_toast(if next {
            "MAG-BOOTS LOCKED // SURFACE-NORMAL GRAVITY ACTIVE!"
        } else {
            "MAG-BOOTS RELEASED"
        });
    }

    fn trigger_tek_wire_grapple(&mut self) {
        self.tekka_pillars_exercised.insert("TekWireGrapple");
        self.tekka.actor_position = self.player_pos.to_array();
        let fwd = Vec3::new(self.player_yaw.sin(), 0.0, self.player_yaw.cos());
        let anchor_cand = self.player_pos + fwd * 3.6 + Vec3::Y * 1.1;
        let anchor_y = self
            .world
            .sample_ground_y_clamped(anchor_cand.x, anchor_cand.z, self.player_pos.y)
            + 1.0;
        let anchor = Vec3::new(anchor_cand.x, anchor_y, anchor_cand.z);

        let start = self.player_pos + Vec3::Y * 1.25;
        let _receipt = self.tekka.execute_command(
            TekkaJemActionCommand::TekWireGrapple {
                anchor: anchor.to_array(),
            },
            None,
            None,
        );
        let pulled = Vec3::from_array(self.tekka.actor_position);
        if let Some((hy, room)) = self.world.sample_walk_height(pulled.x, pulled.z) {
            self.player_pos = Vec3::new(pulled.x, hy, pulled.z);
            self.current_room_label = room;
        }
        self.grapple_start = start;
        self.grapple_end = anchor;
        self.grapple_timer = 0.65;
        self.audio
            .trigger_sfx(StarlightSfxKind::VoltekkaCharge, 0.20, 0.58);
        self.broadcast_coop_action("TekWireGrapple");
        self.set_toast("TEK-WIRE GRAPPLE ZIP EXECUTED!");
    }

    fn trigger_twin_lance(&mut self) {
        self.tekka_pillars_exercised.insert("TwinLanceThrowAndRecall");
        self.tekka.actor_position = self.player_pos.to_array();
        let recall = self.tekka.twin_lance_flight.is_some();
        let target = if !self.dobrai_boss.is_defeated() {
            self.dobrai_pos + Vec3::Y * 1.35
        } else {
            self.player_pos
                + Vec3::new(self.player_yaw.sin(), 0.0, self.player_yaw.cos()) * 9.0
                + Vec3::Y * 1.35
        };
        let receipt = self.tekka.execute_command(
            TekkaJemActionCommand::TwinLanceThrowAndRecall {
                target: target.to_array(),
                recall,
            },
            None,
            if !self.dobrai_boss.is_defeated() {
                Some(&mut self.dobrai_boss)
            } else {
                None
            },
        );
        sync_dobrai_rtwp_hp(&mut self.game, &self.dobrai_boss);
        if receipt.damage_dealt > 0 {
            self.dobrai_hit_react_timer = 0.35;
        }
        self.lance_origin = self.player_pos + Vec3::Y * 1.35;
        self.lance_target = target;
        self.lance_returning = recall;
        self.lance_timer = 0.75;
        self.audio
            .trigger_sfx(StarlightSfxKind::SiskoBlasterShot, -0.25, 0.85);
        self.broadcast_coop_action(if recall { "TwinLanceRecall" } else { "TwinLanceThrow" });
        self.set_toast(if recall {
            format!(
                "TWIN LANCE RECALL SLASH -{} HP // DOBRAI {:?}",
                receipt.lance_recall_damage, self.dobrai_boss.phase
            )
        } else {
            format!(
                "TWIN LANCE THROWN -{} HP // PRESS [9] TO RECALL!",
                receipt.damage_dealt
            )
        });
    }

    fn broadcast_coop_action(&mut self, action_name: &str) {
        if let Some(coop) = &mut self.coop_session {
            let pid = coop.local_player_id().to_string();
            let _ = coop.send_control(&CoopControlPacket::TekkaActionEvent {
                player_id: pid,
                action_name: action_name.to_string(),
            });
        }
    }

    fn open_dialogue(&mut self) {
        self.dialogue_opened = true;
        self.active_slot = Some(7);
        self.active_slot_timer = 0.6;
        let lookup_key = if self.world.planet_id == "platinum_dove" {
            "platinum_dove_crew"
        } else {
            self.world.planet_id.as_str()
        };
        let entry = self
            .dialogue_catalog
            .for_planet(lookup_key)
            .or_else(|| self.dialogue_catalog.for_planet("platinum_dove_crew"))
            .cloned();
        if let Some(dlg_entry) = entry {
            let title = dlg_entry.title.to_ascii_uppercase();
            self.active_dialogue = Some(dlg_entry);
            self.audio
                .trigger_sfx(StarlightSfxKind::VibeResonanceChime, -0.15, 0.65);
            self.set_toast(format!("KOTOR DIALOGUE: {title} // [1] [2] [3]"));
        }
    }

    fn pick_dialogue_choice(&mut self, index: usize) {
        let Some(entry) = &mut self.active_dialogue else {
            return;
        };
        let reply = entry
            .session
            .current_entry()
            .and_then(|e| e.replies.get(index))
            .cloned();
        if let Some(opt) = reply {
            let ranks = self.game.party_skills.composite_party_ranks();
            let _ = entry.session.cast_vote("player1", &opt.id, &ranks);
            let _ = entry.session.cast_vote("player2", &opt.id, &ranks);
            let _ = entry.session.resolve_votes(false);
            let (harm, grounded, infl) = apply_dialogue_reply_consequences(
                entry,
                &opt.id,
                &mut self.game.alignment,
                &mut self.game.companions,
            );
            if let Some(cons) = entry.consequence_for(&opt.id) {
                let _ = self
                    .game
                    .grant_companion_influence(&cons.target_companion, infl);
            }
            if let Some(coop) = &mut self.coop_session {
                let pid = coop.local_player_id().to_string();
                let _ = coop.send_control(&CoopControlPacket::CastDialogueVote {
                    player_id: pid,
                    reply_id: opt.id.clone(),
                    choice_index: index,
                });
            }
            let finished = entry
                .session
                .current_entry()
                .is_none_or(|e| e.replies.is_empty());
            self.set_toast(format!(
                "VIBE {:+} | GROUNDED {:+} | INFLUENCE {:+}",
                harm, grounded, infl
            ));
            if finished {
                self.active_dialogue = None;
            }
        } else {
            self.active_dialogue = None;
        }
    }

    fn quick_save(&mut self) {
        match StarlightSaveV3::capture(&self.game, &self.campaign).and_then(|s| s.to_json_verified())
        {
            Ok(json) => match fs::write(QUICKSAVE_PATH, json) {
                Ok(()) => self.set_toast("QUICKSAVE V3 WRITTEN (FNV-1A VERIFIED)"),
                Err(e) => self.set_toast(format!("SAVE WRITE ERR: {e}")),
            },
            Err(e) => self.set_toast(format!("SAVE ERR: {e}")),
        }
    }

    fn quick_load(&mut self) {
        match fs::read_to_string(QUICKSAVE_PATH)
            .map_err(|e| e.to_string())
            .and_then(|raw| StarlightSaveV3::from_json_verified(&raw).map_err(|e| e.to_string()))
            .and_then(|save| save.restore(42).map_err(|e| e.to_string()))
        {
            Ok((g, c)) => {
                let target_planet = g.dove.current_planet.clone();
                self.game = g;
                self.campaign = c;
                self.switch_world(&target_planet);
                self.set_toast("QUICKLOAD V3 RESTORED CLEANLY!");
            }
            Err(e) => self.set_toast(format!("LOAD ERR: {e}")),
        }
    }

    // ------------------------------------------------------------------------
    // Fixed 120 Hz Simulation, Fernbank Mechanics, AI, Ballistics & Animations
    // ------------------------------------------------------------------------

    fn step(&mut self, dt: f32, input: &InputFlags) {
        let clamped_dt = dt.clamp(0.0, 0.05);
        self.sim_time += clamped_dt;

        if let Some((_, t)) = &mut self.toast {
            *t -= clamped_dt;
            if *t <= 0.0 {
                self.toast = None;
            }
        }
        if self.active_slot_timer > 0.0 {
            self.active_slot_timer = (self.active_slot_timer - clamped_dt).max(0.0);
            if self.active_slot_timer == 0.0 {
                self.active_slot = None;
            }
        }
        if self.voltekka_timer > 0.0 {
            self.voltekka_timer = (self.voltekka_timer - clamped_dt).max(0.0);
        }
        if self.cymatic_timer > 0.0 {
            self.cymatic_timer = (self.cymatic_timer - clamped_dt).max(0.0);
        }
        if self.blaster_timer > 0.0 {
            self.blaster_timer = (self.blaster_timer - clamped_dt).max(0.0);
        }
        if self.grapple_timer > 0.0 {
            self.grapple_timer = (self.grapple_timer - clamped_dt).max(0.0);
        }
        if self.lance_timer > 0.0 {
            self.lance_timer = (self.lance_timer - clamped_dt).max(0.0);
        }
        if self.dobrai_hit_react_timer > 0.0 {
            self.dobrai_hit_react_timer = (self.dobrai_hit_react_timer - clamped_dt).max(0.0);
        }

        if input.orbit_left {
            self.cam_yaw -= 1.8 * clamped_dt;
        }
        if input.orbit_right {
            self.cam_yaw += 1.8 * clamped_dt;
        }

        let mut player_moving = false;

        if !self.tactical_paused && !self.galaxy_map_open {
            // If in Ahto Pacific / Earth Coastal Pier, step Fernbank's ALL-IN-ONE built-in mechanics!
            if self.world.kind == PlayableWorldKind::AhtoFernbankCoast
                && let Some(fb) = &mut self.fernbank_state
            {
                let fb_input = FernbankInputState {
                    forward: (input.forward as i32 - input.backward as i32) as f32,
                    right: (input.right as i32 - input.left as i32) as f32,
                    jump: input.jump,
                    sprint: input.sprint,
                    crouch: false,
                    interact: false,
                    fire: self.blaster_timer > 0.0,
                    aim: false,
                    switch_mode: None,
                    cycle_weather: false,
                    yaw_delta: if input.orbit_right {
                        0.03
                    } else if input.orbit_left {
                        -0.03
                    } else {
                        0.0
                    },
                    pitch_delta: 0.0,
                };
                fb.step_mechanics(&fb_input, clamped_dt);
                let fb_hud = fb.gameplay().hud_snapshot(fb.world());
                self.player_pos = fb.gameplay().player_position();
                self.player_yaw = fb_hud.player_yaw;
                self.current_room_label = format!(
                    "{} | FB:{}",
                    fb_hud.zone_name.to_ascii_uppercase(),
                    fb_hud.mode.label()
                );
                player_moving = fb_hud.speed_mps > 0.4;
            } else {
                // 1. Player locomotion on Rainline / Platinum Dove / Helios Dust
                let move_f = (input.forward as i32 - input.backward as i32) as f32;
                let move_r = (input.right as i32 - input.left as i32) as f32;
                if move_f.abs() > 0.01 || move_r.abs() > 0.01 {
                    player_moving = true;
                    let fwd = Vec3::new(self.cam_yaw.sin(), 0.0, self.cam_yaw.cos());
                    let right = Vec3::new(-self.cam_yaw.cos(), 0.0, self.cam_yaw.sin());
                    let dir = (fwd * move_f + right * move_r).normalize_or_zero();
                    let base_speed = if input.sprint { 7.5 } else { 4.8 };
                    let speed = base_speed * self.tekka.traversal_speed_scale;
                    let cand = self.player_pos + dir * speed * clamped_dt;

                    if let Some((hy, room)) = self.world.sample_walk_height(cand.x, cand.z) {
                        self.player_pos = Vec3::new(cand.x, hy, cand.z);
                        self.current_room_label = room;
                    } else if let Some((hy, room)) =
                        self.world.sample_walk_height(cand.x, self.player_pos.z)
                    {
                        self.player_pos = Vec3::new(cand.x, hy, self.player_pos.z);
                        self.current_room_label = room;
                    } else if let Some((hy, room)) =
                        self.world.sample_walk_height(self.player_pos.x, cand.z)
                    {
                        self.player_pos = Vec3::new(self.player_pos.x, hy, cand.z);
                        self.current_room_label = room;
                    }
                    self.player_yaw = dir.x.atan2(dir.z);
                    self.footstep_timer += clamped_dt * if input.sprint { 1.45 } else { 1.0 };
                    if self.footstep_timer >= 0.36 {
                        self.footstep_timer = 0.0;
                        self.audio
                            .trigger_sfx(StarlightSfxKind::FootstepSplash, 0.0, 0.30);
                    }
                }
            }
            self.tekka.actor_position = self.player_pos.to_array();

            // 2. Live `foreplay-ai` (`StarlightEnemyAi`) + 3-Phase `DobraiBossState`
            if self.world.kind != PlayableWorldKind::AhtoFernbankCoast {
                if self.dobrai_boss.is_defeated() {
                    self.dobrai_collapse_t = (self.dobrai_collapse_t + clamped_dt * 2.2).min(1.0);
                } else {
                    let cover_pos = self.world.enemy_pos + Vec3::new(2.5, 0.0, 1.5);
                    let under_fire = self.blaster_timer > 0.0 || self.voltekka_timer > 0.0;
                    self.dobrai_ai.agent.position = self.dobrai_pos;
                    let decision = self.dobrai_ai.decide_tactical_action(
                        self.dobrai_boss.hp_ratio(),
                        under_fire,
                        self.dobrai_boss.overdrive_charge,
                        self.player_pos,
                        cover_pos,
                        Some(&self.tekka),
                    );
                    self.dobrai_last_intent = decision.intent;
                    if decision.distracted_by_decoy {
                        self.dobrai_distracted_by_decoy = true;
                    }

                    let phase_speed = match self.dobrai_boss.phase {
                        DobraiBossPhase::ShieldedOverlord => 0.38,
                        DobraiBossPhase::RiftDash => 0.85,
                        DobraiBossPhase::VoltekkaOverdrive => 0.60,
                    };
                    let vel = decision.steering_velocity * phase_speed;
                    let cand = self.dobrai_pos + Vec3::new(vel.x, 0.0, vel.z) * clamped_dt;
                    let anchor_dist = Vec2::new(
                        cand.x - self.world.enemy_pos.x,
                        cand.z - self.world.enemy_pos.z,
                    )
                    .length();
                    let player_dist = Vec2::new(
                        cand.x - self.player_pos.x,
                        cand.z - self.player_pos.z,
                    )
                    .length();
                    if anchor_dist < 5.5
                        && player_dist > 3.2
                        && let Some((hy, _)) = self.world.sample_walk_height(cand.x, cand.z)
                    {
                        self.dobrai_pos = Vec3::new(cand.x, hy, cand.z);
                    }

                    let look = (decision.target_position - self.dobrai_pos).with_y(0.0);
                    if look.length_squared() > 1e-4 {
                        let target_yaw = look.x.atan2(look.z);
                        let diff = (target_yaw - self.dobrai_yaw + PI).rem_euclid(TAU) - PI;
                        self.dobrai_yaw += diff * (clamped_dt * 6.0).min(1.0);
                    }
                }

                let b_look = (self.player_pos - self.world.npc_pos).with_y(0.0);
                if b_look.length_squared() > 1e-4 {
                    let target_yaw = b_look.x.atan2(b_look.z);
                    let diff = (target_yaw - self.bramble_yaw + PI).rem_euclid(TAU) - PI;
                    self.bramble_yaw += diff * (clamped_dt * 4.0).min(1.0);
                }
            }

            // 3. Fixed 120 Hz Headless Sim + TekkaJem + Live Sisko Ballistics + HitDeliveryGate
            let substeps = ((clamped_dt / SIM_DT).round() as u32).clamp(1, 6);
            for _ in 0..substeps {
                self.game.step_120hz();
                if self.tekka.crystal_armor_active {
                    self.game.vibe_energy = (self.game.vibe_energy
                        + (self.tekka.vibe_regen_per_sec - 4.0) * SIM_DT)
                        .min(100.0);
                }
                self.tekka.step_tick(SIM_DT);

                let _ = self.ballistics.upsert_spatial_proxy(CombatantSpatialProxy {
                    actor_id: DOBRAI_ACTOR_ID.to_string(),
                    center: self.dobrai_pos + Vec3::Y * 1.35,
                    radius: 1.55,
                    hit_zone: SiskoHitZone::Torso,
                    surface: SiskoSurfaceMaterial::Metal,
                });

                if let Ok(report) = self
                    .ballistics
                    .step_fixed_120hz(&mut self.game, &self.world.sisko_obstacles)
                {
                    for hit in report.applied_hits {
                        if hit.target_id == DOBRAI_ACTOR_ID {
                            self.sisko_hits_delivered += 1;
                            let boss_rcpt = self.dobrai_boss.apply_damage(hit.damage_applied_hp);
                            sync_dobrai_rtwp_hp(&mut self.game, &self.dobrai_boss);
                            self.dobrai_hit_react_timer = 0.35;
                            let phase_tag = if boss_rcpt.phase_shifted {
                                format!("PHASE SHIFT -> {:?}!", boss_rcpt.phase_after)
                            } else {
                                format!("{:?}", boss_rcpt.phase_after)
                            };
                            self.set_toast(format!(
                                "SISKO HIT -{} HP // DOBRAI {} ({}/{})",
                                boss_rcpt.mitigated_damage,
                                phase_tag,
                                self.dobrai_boss.hp,
                                self.dobrai_boss.max_hp
                            ));
                        }
                    }
                }
            }

            // 4. Live `SharedAnimRuntime` (`FPCLIPS1` `starlight_core.fipack`) stepping all 4 active actors!
            let jem_action = if self.active_dialogue.is_some() {
                AnimActionState::CinematicTalk
            } else if self.voltekka_timer > 0.0 || self.lance_timer > 0.0 {
                AnimActionState::TwoHandLance
            } else if self.tekka.pegas_surf_mounted {
                AnimActionState::HoverFlight
            } else if player_moving && input.sprint {
                AnimActionState::Sprint
            } else if player_moving {
                AnimActionState::Run
            } else {
                AnimActionState::Idle
            };
            self.jem_anim = self
                .anim_rigs
                .step_actor_action("jem", jem_action, clamped_dt)
                .ok();

            let mutan_action = if player_moving {
                AnimActionState::HoverFlight
            } else {
                AnimActionState::Idle
            };
            self.mutan_anim = self
                .anim_rigs
                .step_actor_action("mutan", mutan_action, clamped_dt)
                .ok();

            let bramble_action = if self.active_dialogue.is_some() {
                AnimActionState::CinematicTalk
            } else if self.cymatic_timer > 0.0 {
                AnimActionState::PlayInstrument
            } else {
                AnimActionState::Idle
            };
            self.bramble_anim = self
                .anim_rigs
                .step_actor_action("bramble", bramble_action, clamped_dt)
                .ok();

            let dobrai_action = if self.dobrai_hit_react_timer > 0.0 {
                AnimActionState::HitReact
            } else if self.dobrai_last_intent == EnemyTacticalIntent::TelegraphHeavyAttack
                || self.dobrai_boss.phase == DobraiBossPhase::VoltekkaOverdrive
            {
                AnimActionState::TwoHandLance
            } else if self.dobrai_boss.phase == DobraiBossPhase::RiftDash {
                AnimActionState::Sprint
            } else if !self.dobrai_boss.is_defeated() {
                AnimActionState::Run
            } else {
                AnimActionState::Idle
            };
            self.dobrai_anim = self
                .anim_rigs
                .step_actor_action(DOBRAI_ACTOR_ID, dobrai_action, clamped_dt)
                .ok();
        }

        // 5. Optional Live `foreplay-net` Co-Op UDP Frame Stream + Poll
        if let Some(coop) = &mut self.coop_session {
            if let Some(entity) = NodeId::new(101, 1) {
                let q = Quat::from_rotation_y(self.player_yaw);
                let frame = CompactReplayFrame {
                    tick: self.game.tick,
                    entity,
                    position: self.player_pos.to_array(),
                    rotation_quat: q.to_array(),
                    linear_velocity: [0.0, 0.0, 0.0],
                };
                let _ = coop.send_replay_frame(&frame);
            }
            let _ = coop.poll();
        }

        // 6. Live 48 kHz CPAL Harmonix polyphonic synth + spatial portal LPF + SFX DSP block
        let combat_drive =
            if self.voltekka_timer > 0.0 || self.blaster_timer > 0.0 || self.lance_timer > 0.0 {
                1.0
            } else if self.cymatic_timer > 0.0 || self.tekka.crystal_armor_active {
                0.68
            } else {
                0.35
            };
        let _ = self.audio.update_listener_acoustics(self.player_pos, clamped_dt);
        self.audio.sync_stems_from_conductor(combat_drive);
        let pcm_block = self.audio.render_block(StarlightAudioEngine::CALLBACK_BLOCK_FRAMES);
        if self.audio.driver().is_virtual() {
            let _ = self
                .audio
                .driver()
                .pump_virtual(StarlightAudioEngine::CALLBACK_BLOCK_FRAMES);
        }
        for [l, r] in pcm_block {
            self.audio_sum_sq_l += f64::from(l) * f64::from(l);
            self.audio_sum_sq_r += f64::from(r) * f64::from(r);
            self.audio_sample_count += 1;
        }
    }

    // ------------------------------------------------------------------------
    // Rainline Dynamic Actors + VFX Upload (`rainline_gfx.set_walk_body`)
    // ------------------------------------------------------------------------

    fn current_bramble_xform(&self) -> DynamicActorTransform {
        let bramble_bob = extract_pelvis_bob(self.bramble_anim.as_ref(), 1.05) * 0.45
            + (self.sim_time * 2.2).sin() * 0.025;
        let bramble_sway = if self.cymatic_timer > 0.0 {
            (self.sim_time * 7.5).sin() * 0.08
        } else {
            (self.sim_time * 1.4).sin() * 0.02
        };
        DynamicActorTransform {
            pos: self.world.npc_pos + Vec3::Y * bramble_bob.max(-0.02),
            yaw: self.bramble_yaw,
            pitch: 0.0,
            roll: bramble_sway,
        }
    }

    fn current_dobrai_xform(&self) -> DynamicActorTransform {
        let dobrai_bob = if self.dobrai_boss.is_defeated() {
            0.0
        } else {
            extract_pelvis_bob(self.dobrai_anim.as_ref(), 1.15) * 0.50
                + (self.sim_time * 4.0).sin() * 0.03
        };
        let dobrai_pitch = if self.dobrai_boss.is_defeated() {
            self.dobrai_collapse_t * 1.42
        } else if self.dobrai_hit_react_timer > 0.0 {
            -0.22 * (self.dobrai_hit_react_timer / 0.45)
        } else if self.dobrai_boss.phase == DobraiBossPhase::RiftDash {
            0.16
        } else {
            0.04
        };
        let dobrai_roll = if self.dobrai_boss.is_defeated() {
            self.dobrai_collapse_t * 0.25
        } else {
            (self.sim_time * 3.1).sin() * 0.04
        };
        DynamicActorTransform {
            pos: self.dobrai_pos + Vec3::Y * dobrai_bob.max(-0.02),
            yaw: self.dobrai_yaw,
            pitch: dobrai_pitch,
            roll: dobrai_roll,
        }
    }

    fn upload_rainline_actors_and_vfx(&mut self) {
        let bramble_xform = self.current_bramble_xform();
        let dobrai_xform = self.current_dobrai_xform();
        if self
            .rainline_last_bramble_xform
            .is_none_or(|prev| bramble_xform.differs_from(&prev, 0.008, 0.008))
        {
            self.rainline_bramble_updates += 1;
            self.rainline_last_bramble_xform = Some(bramble_xform);
        }
        if self
            .rainline_last_dobrai_xform
            .is_none_or(|prev| dobrai_xform.differs_from(&prev, 0.008, 0.008))
        {
            self.rainline_dobrai_updates += 1;
            self.rainline_last_dobrai_xform = Some(dobrai_xform);
        }

        let mesh = &mut self.rainline_actors_scratch;
        mesh.vertices.clear();
        mesh.indices.clear();

        let sample_y = |x: f32, z: f32| RainlineWorld::sample_terrain_height(x, z);
        let fwd = Vec3::new(self.player_yaw.sin(), 0.0, self.player_yaw.cos());
        let right = Vec3::new(-self.player_yaw.cos(), 0.0, self.player_yaw.sin());
        let left = -right;

        // 1. Real Hero GLB: Star Light (`star_light_jem.glb`, 1.70m) in exploration, seamlessly
        //    transforming into TekkaJem (`tekkajem_armor.glb`, 1.63m) during Crystal Transform / Voltekka!
        let surf_lift = if self.tekka.pegas_surf_mounted {
            0.22 + (self.sim_time * 5.2).sin() * 0.04
        } else {
            0.0
        };
        let jem_bob = extract_pelvis_bob(self.jem_anim.as_ref(), 0.96) * 0.28;
        let use_tekkajem = self.tekka.crystal_armor_active || self.voltekka_timer > 0.0;
        let hero_xform = DynamicActorTransform {
            pos: self.player_pos + Vec3::Y * (surf_lift + jem_bob.max(0.0)),
            yaw: self.player_yaw,
            pitch: 0.0,
            roll: (self.sim_time * 2.1).sin() * 0.015,
        };
        if use_tekkajem {
            self.rainline_tekkajem.append_into(mesh, hero_xform);
        } else {
            self.rainline_star_light.append_into(mesh, hero_xform);
        }

        // 2. Real Mutan Robot (`chime01_mutan.glb`, 0.8225m tall, arms relaxed down ~55°) hovering
        //    cleanly beside Star Light on the camera-left flank facing 3/4 toward Star Light & camera!
        let chime_bob = (self.sim_time * 3.2).sin() * 0.05
            + extract_pelvis_bob(self.mutan_anim.as_ref(), 0.45) * 0.18;
        let mutan_anchor = self.player_pos + left * 1.38 + fwd * 0.42;
        let mutan_ground_y = sample_y(mutan_anchor.x, mutan_anchor.z).max(self.player_pos.y - 0.08);
        let mutan_pos = Vec3::new(mutan_anchor.x, mutan_ground_y + 0.18 + chime_bob.max(-0.04), mutan_anchor.z);
        let mutan_look = (-fwd * 0.84 + right * 0.54).normalize_or(Vec3::Z);
        let mutan_yaw = mutan_look.x.atan2(mutan_look.z);
        self.rainline_mutan.append_into(
            mesh,
            DynamicActorTransform {
                pos: mutan_pos,
                yaw: mutan_yaw,
                pitch: 0.0,
                roll: (self.sim_time * 2.6).sin() * 0.03,
            },
        );
        append_rainline_oriented_ring(
            mesh,
            Vec3::new(mutan_pos.x, mutan_pos.y - 0.04, mutan_pos.z),
            Vec3::Y,
            0.24,
            0.018,
            20,
            6,
            [0.6, 5.2, 6.8],
        );

        // 3. Bramble Sasquatch (`54k` tris) & 3-Phase Dobrai Boss (`30k` tris)
        self.rainline_bramble.append_into(mesh, bramble_xform);
        self.rainline_dobrai.append_into(mesh, dobrai_xform);

        // 4. TekkaJem Pillar VFX (glowing HDR linear colors -> brilliant bloom through Rainline ACES!)
        if self.tekka.crystal_armor_active {
            append_rainline_grounded_ring(
                mesh,
                Vec2::new(self.player_pos.x, self.player_pos.z),
                0.86,
                0.055,
                0.07,
                28,
                [4.6, 1.1, 4.2],
                sample_y,
            );
            append_rainline_oriented_ring(
                mesh,
                self.player_pos + Vec3::Y * (1.30 + surf_lift),
                Vec3::Y,
                0.58,
                0.024,
                24,
                6,
                [1.0, 5.2, 6.2],
            );
        }

        // 5. Real Pegas Mech (`pegas_mech.glb`, 10.3k tris, 2.0742m tall) standing/hovering beside
        //    Star Light whenever `[6]` Pegas is called/mounted!
        if self.tekka.pegas_surf_mounted {
            let pegas_anchor = self.player_pos + right * 1.72 + fwd * 0.45;
            let pegas_ground_y = sample_y(pegas_anchor.x, pegas_anchor.z).max(self.player_pos.y - 0.15);
            let pegas_pos = Vec3::new(
                pegas_anchor.x,
                pegas_ground_y + 0.08 + (self.sim_time * 4.4).sin() * 0.04,
                pegas_anchor.z,
            );
            let pegas_look = (-fwd * 0.62 + left * 0.78).normalize_or(Vec3::Z);
            let pegas_yaw = pegas_look.x.atan2(pegas_look.z);
            self.rainline_pegas.append_into(
                mesh,
                DynamicActorTransform {
                    pos: pegas_pos,
                    yaw: pegas_yaw,
                    pitch: 0.0,
                    roll: (self.sim_time * 2.4).sin() * 0.02,
                },
            );
            append_rainline_oriented_ring(
                mesh,
                Vec3::new(pegas_pos.x, pegas_pos.y - 0.03, pegas_pos.z),
                Vec3::Y,
                0.68,
                0.034,
                24,
                6,
                [0.8, 6.4, 7.6],
            );
            append_rainline_oriented_ring(
                mesh,
                self.player_pos + Vec3::Y * (surf_lift - 0.05),
                Vec3::Y,
                0.52,
                0.028,
                24,
                6,
                [0.8, 5.8, 7.2],
            );
        }

        if self.tekka.mag_boots_locked {
            append_rainline_grounded_ring(
                mesh,
                Vec2::new(self.player_pos.x, self.player_pos.z),
                0.44,
                0.042,
                0.05,
                20,
                [0.9, 5.8, 6.8],
                sample_y,
            );
        }

        if self.grapple_timer > 0.0 {
            let fade = (self.grapple_timer / 0.65).clamp(0.0, 1.0);
            append_rainline_beam(
                mesh,
                self.grapple_start,
                self.grapple_end,
                0.035 * fade + 0.015,
                8,
                [1.0, 6.8 * fade + 1.5, 8.2 * fade + 2.0],
            );
        }

        // 6. Real Twin Blades of the Moon (`twin_blades_of_the_moon.glb`, 4.6k tris, 2.13m long):
        //    thrown/spinning when `[9]` Twin Lance is active, and heroically wielded at TekkaJem's
        //    side while Crystal Armor is active!
        if self.lance_timer > 0.0 {
            let prog = 1.0 - (self.lance_timer / 0.75).clamp(0.0, 1.0);
            let t = if self.lance_returning { 1.0 - prog } else { prog };
            let lance_c =
                self.lance_origin.lerp(self.lance_target, t) + Vec3::Y * ((t * PI).sin() * 0.55);
            let spin = self.sim_time * 16.0;
            self.rainline_twin_blades.append_into(
                mesh,
                DynamicActorTransform {
                    pos: lance_c,
                    yaw: self.player_yaw + spin,
                    pitch: 0.14,
                    roll: 0.22,
                },
            );
            append_rainline_oriented_ring(
                mesh,
                lance_c,
                Vec3::Y,
                0.96,
                0.030,
                22,
                6,
                [1.2, 6.4, 8.0],
            );
        } else if self.tekka.crystal_armor_active && self.voltekka_timer <= 0.0 {
            let hand_pos = self.player_pos + right * 0.54 + fwd * 0.25 + Vec3::Y * (1.22 + surf_lift);
            self.rainline_twin_blades.append_into(
                mesh,
                DynamicActorTransform {
                    pos: hand_pos,
                    yaw: self.player_yaw + 0.72,
                    pitch: -0.68,
                    roll: 0.28,
                },
            );
        }

        // Grounded Dobrai Boss phase ring
        let aura_col = if self.dobrai_boss.is_defeated() {
            [0.6, 0.18, 0.22]
        } else {
            match self.dobrai_boss.phase {
                DobraiBossPhase::ShieldedOverlord => [3.6, 1.0, 5.2],
                DobraiBossPhase::RiftDash => [6.2, 2.2, 0.6],
                DobraiBossPhase::VoltekkaOverdrive => [6.5, 0.6, 2.8],
            }
        };
        append_rainline_grounded_ring(
            mesh,
            Vec2::new(self.dobrai_pos.x, self.dobrai_pos.z),
            1.15,
            0.06,
            0.07,
            32,
            aura_col,
            sample_y,
        );

        // Synergy Hologram Decoy (glowing cyan hologram of real TekkaJem!)
        if let Some(dpos) = self.tekka.active_decoy_position() {
            self.rainline_tekkajem.append_into_with_color(
                mesh,
                DynamicActorTransform {
                    pos: dpos,
                    yaw: self.player_yaw,
                    pitch: 0.0,
                    roll: 0.0,
                },
                Some([0.55, 3.8, 4.8]),
            );
            append_rainline_grounded_ring(
                mesh,
                Vec2::new(dpos.x, dpos.z),
                0.76,
                0.048,
                0.07,
                26,
                [0.9, 6.2, 7.6],
                sample_y,
            );
        }

        // Glowing Voltekka Beam + concentric cyan-white energy shock rings!
        if self.voltekka_timer > 0.0 {
            let fade = (self.voltekka_timer / 1.45).clamp(0.0, 1.0);
            let axis = (self.voltekka_end - self.voltekka_origin).normalize_or(Vec3::Z);
            append_rainline_beam(
                mesh,
                self.voltekka_origin,
                self.voltekka_end,
                0.15 * fade + 0.06,
                14,
                [12.0, 10.5, 5.5],
            );
            // Outer cyan plasma rings spaced along the full Voltekka beam length
            let expand = 1.0 - fade;
            for i in 0..5usize {
                let frac = 0.18 + i as f32 * 0.18;
                let ring_pos = self.voltekka_origin.lerp(self.voltekka_end, frac);
                let maj_r = 0.28 + (i as f32 * 0.12) + expand * 0.22;
                let tube_r = 0.036 * (0.65 + 0.35 * fade);
                let col = if i % 2 == 0 {
                    [0.35, 3.8, 5.6]
                } else {
                    [3.2, 5.4, 6.2]
                };
                append_rainline_oriented_ring(mesh, ring_pos, axis, maj_r, tube_r, 24, 6, col);
            }
        }

        // Grounded Cymatic Vibe Pulse ring (sleek holographic cyan ripple on moss)
        if self.cymatic_timer > 0.0 {
            let progress = 1.0 - (self.cymatic_timer / 3.2);
            let rad = 1.0 + progress * 4.8;
            let glow = (1.0 - progress).clamp(0.20, 1.0) * 2.2;
            append_rainline_grounded_ring(
                mesh,
                Vec2::new(self.cymatic_origin.x, self.cymatic_origin.z),
                rad,
                0.048,
                0.06,
                40,
                [0.12 * glow, 1.15 * glow, 1.85 * glow],
                sample_y,
            );
        }

        // Live 120 Hz Sisko Ballistic Bolts + Recent Muzzle Tracer
        for active in self.ballistics.world().active_projectiles() {
            let p = active.projectile.position;
            let vdir = active.projectile.velocity.normalize_or(Vec3::Z);
            append_rainline_beam(
                mesh,
                p - vdir * 1.1,
                p + vdir * 0.35,
                0.06,
                8,
                [9.8, 1.6, 6.2],
            );
        }
        if self.blaster_timer > 0.0 {
            let fade = (self.blaster_timer / 0.35).clamp(0.0, 1.0);
            append_rainline_beam(
                mesh,
                self.blaster_start,
                self.blaster_end,
                0.048 * fade + 0.018,
                8,
                [8.8 * fade + 1.5, 1.6, 5.8 * fade + 1.0],
            );
        }

        if let Some(gfx) = &mut self.rainline_gfx {
            gfx.set_walk_body(&self.rainline_actors_scratch);
        }
    }

    fn compute_rainline_view(&self) -> RainlineView {
        if let Some(ov) = self.rainline_cam_override {
            return ov;
        }
        let cam_back = Vec3::new(
            self.cam_yaw.sin() * self.cam_pitch.cos(),
            -self.cam_pitch.sin(),
            self.cam_yaw.cos() * self.cam_pitch.cos(),
        );
        let focus = self.player_pos + Vec3::Y * 1.45;
        let mut eye = focus - cam_back * self.cam_dist + Vec3::Y * 0.72;
        let ground_y = RainlineWorld::sample_terrain_height(eye.x, eye.z);
        if eye.y < ground_y + 1.25 {
            eye.y = ground_y + 1.25;
        }
        // Subtle look-ahead toward Dobrai & the Neptune waterfall behind him
        let target = focus.lerp(self.dobrai_pos + Vec3::Y * 1.55, 0.42);
        RainlineView {
            eye,
            target,
            fov: 52.0,
        }
    }

    // ------------------------------------------------------------------------
    // Fernbank Island Custom Instances (Platinum Dove Soaring + Star Light + Bramble)
    // ------------------------------------------------------------------------

    fn build_fernbank_extra_instances(&self) -> Vec<FernbankDynamicInstance> {
        let Some(fb) = &self.fernbank_state else {
            return Vec::new();
        };
        let world = fb.world();
        let mode = fb.gameplay().mode();
        let mut out = Vec::with_capacity(4);

        // Slot 0: The Platinum Dove Exterior soaring gracefully over the sunlit bay & waterfalls!
        let (dove_pos, dove_yaw, dove_roll) = if mode == PlayMode::Surfing {
            (
                SURF_COVE_POS + Vec3::new(16.0, 22.0, 32.0),
                -0.85,
                0.26,
            )
        } else {
            let orbit = (self.sim_time * 0.32).sin() * 10.0;
            (
                PLUNGE_POOL_POS + Vec3::new(10.0 + orbit, 28.0, 22.0),
                -0.55,
                -0.22,
            )
        };
        out.push(make_fernbank_custom_instance(
            dove_pos,
            dove_yaw,
            -0.06,
            dove_roll,
            Vec3::splat(1.0),
            [1.0, 1.0, 1.0, 1.0],
            MAT_VEHICLE_PAINT,
            FERNBANK_SLOT_PLATINUM_DOVE,
        ));

        // Slot 1, Slot 2, Slot 3: Real TekkaJem, Bramble, & Mutan grounded on Fernbank's coastal terrain!
        let (star_xz, bramble_xz, mutan_xz, face_yaw) = if mode == PlayMode::Surfing {
            let p = fb.gameplay().player_position();
            (
                Vec2::new(p.x + 12.0, p.z + 18.0),
                Vec2::new(p.x + 15.0, p.z + 17.0),
                Vec2::new(p.x + 10.2, p.z + 18.4),
                -2.4,
            )
        } else {
            (
                Vec2::new(PLUNGE_POOL_POS.x + 14.5, PLUNGE_POOL_POS.z - 42.0),
                Vec2::new(PLUNGE_POOL_POS.x + 18.0, PLUNGE_POOL_POS.z - 43.5),
                Vec2::new(PLUNGE_POOL_POS.x + 12.4, PLUNGE_POOL_POS.z - 41.2),
                -0.25,
            )
        };
        let sy = world.terrain_height(star_xz.x, star_xz.y).max(0.4);
        let by = world.terrain_height(bramble_xz.x, bramble_xz.y).max(0.4);
        let my = world.terrain_height(mutan_xz.x, mutan_xz.y).max(0.4);
        out.push(make_fernbank_custom_instance(
            Vec3::new(star_xz.x, sy, star_xz.y),
            face_yaw,
            0.0,
            0.0,
            Vec3::splat(1.25),
            [1.0, 1.0, 1.0, 1.0],
            MAT_MOUNTED_VEHICLE,
            FERNBANK_SLOT_TEKKAJEM,
        ));
        out.push(make_fernbank_custom_instance(
            Vec3::new(bramble_xz.x, by, bramble_xz.y),
            face_yaw - 0.3,
            0.0,
            0.0,
            Vec3::splat(1.15),
            [1.0, 1.0, 1.0, 1.0],
            MAT_MOUNTED_VEHICLE,
            FERNBANK_SLOT_BRAMBLE,
        ));
        out.push(make_fernbank_custom_instance(
            Vec3::new(mutan_xz.x, my + 0.08, mutan_xz.y),
            face_yaw + 0.35,
            0.0,
            0.0,
            Vec3::splat(1.30),
            [1.0, 1.0, 1.0, 1.0],
            MAT_MOUNTED_VEHICLE,
            FERNBANK_SLOT_MUTAN,
        ));
        out
    }

    // ------------------------------------------------------------------------
    // Unified Frame Capture (Rainline / Fernbank / PbrRenderer + Pixel-Crisp RGBA HUD)
    // ------------------------------------------------------------------------

    fn render_frame_with_hud(&mut self, fps: f32, frame_ms: f32) -> Result<(RgbaImage, f64), String> {
        let t0 = Instant::now();
        let mut img = match self.world.kind {
            PlayableWorldKind::WaldariaRainlineFalls => {
                self.ensure_rainline_ready()?;
                self.upload_rainline_actors_and_vfx();
                let view = self.compute_rainline_view();
                let gfx = self
                    .rainline_gfx
                    .as_mut()
                    .ok_or("Rainline graphics unavailable")?;
                gfx.capture(view, self.sim_time)?
            }
            PlayableWorldKind::AhtoFernbankCoast => {
                self.ensure_fernbank_ready()?;
                let extras = self.build_fernbank_extra_instances();
                let fb = self
                    .fernbank_state
                    .as_ref()
                    .ok_or("Fernbank state unavailable")?;
                let cam = self
                    .fernbank_camera_override
                    .unwrap_or_else(|| fb.gameplay().camera_frame(fb.world()));
                let fb_ren = self
                    .fernbank_renderer
                    .as_mut()
                    .ok_or("Fernbank renderer unavailable")?;
                fb.render_capture_rgba(fb_ren, &cam, &extras, self.sim_time)?
            }
            PlayableWorldKind::PlatinumDoveInterior | PlayableWorldKind::HeliosDustCanyons => {
                let bramble_xform = self.current_bramble_xform();
                let dobrai_xform = self.current_dobrai_xform();
                if let Some(renderer) = &self.pbr_renderer {
                    if let Some(b) = &mut self.world.bramble_pbr {
                        b.sync_gpu_if_changed(renderer, &mut self.world.static_gpu, bramble_xform, 0.015, 0.015);
                    }
                    if let Some(d) = &mut self.world.dobrai_pbr {
                        d.sync_gpu_if_changed(renderer, &mut self.world.static_gpu, dobrai_xform, 0.015, 0.015);
                    }
                }
                let uniforms = self.build_pbr_uniforms(self.viewport_w, self.viewport_h);
                let dyn_batches = self.build_pbr_dynamic_batches();
                let renderer = self
                    .pbr_renderer
                    .as_ref()
                    .ok_or("PbrRenderer unavailable")?;
                let (rgba, _ms) = renderer.render_offscreen_rgba(
                    &uniforms,
                    &self.world.static_gpu,
                    &dyn_batches,
                    None,
                )?;
                rgba
            }
        };

        let hud_state = self.build_hud_state(fps, frame_ms);
        let mode_badge = self.engine_mode_badge();
        composite_starlight_hud_rgba(&mut img, &hud_state, &mode_badge);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((img, elapsed_ms))
    }

    fn engine_mode_badge(&self) -> String {
        if self.tactical_paused {
            return "MODE: TACTICAL PAUSE".to_string();
        }
        match self.world.kind {
            PlayableWorldKind::WaldariaRainlineFalls => "RAINLINE // NEPTUNE GPU".to_string(),
            PlayableWorldKind::AhtoFernbankCoast => {
                format!("FERNBANK // {}", self.fernbank_play_mode_label())
            }
            PlayableWorldKind::PlatinumDoveInterior => "PLATINUM DOVE // PBR".to_string(),
            PlayableWorldKind::HeliosDustCanyons => "HELIOS DUST // PBR".to_string(),
        }
    }

    fn build_pbr_uniforms(&self, width: u32, height: u32) -> SceneUniforms {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let cam_back = Vec3::new(
            self.cam_yaw.sin() * self.cam_pitch.cos(),
            -self.cam_pitch.sin(),
            self.cam_yaw.cos() * self.cam_pitch.cos(),
        );
        let focus = self.player_pos + Vec3::Y * 1.45;
        let mut eye = focus - cam_back * self.cam_dist + Vec3::Y * 0.65;
        if self.world.planet_cook.is_some() {
            let gy = self.world.sample_ground_y_clamped(eye.x, eye.z, self.player_pos.y);
            if eye.y < gy + 1.35 {
                eye.y = gy + 1.35;
            }
        }
        let mut u = make_camera_uniforms(eye, focus, 48.0, aspect, 0.25, 420.0, self.world.sky_mode);
        u.fog_height_params[3] = self.sim_time;
        u.water_params = water_uniforms_from_state(&self.game.water, self.world.water_level_y);
        let kdir = Vec3::new(0.28, 0.88, -0.38).normalize();
        u.key_light_dir = Vec4::from((kdir, 2.4)).to_array();
        u.key_light_color = [1.0, 0.90, 0.78, 1.15];
        u.fill_light_color = [0.42, 0.54, 0.78, 0.62];
        u.light_view_proj = compute_directional_light_vp(self.player_pos, 32.0, kdir).to_cols_array_2d();
        u
    }

    fn build_pbr_dynamic_batches(&self) -> Vec<MeshBatch> {
        let mut opaque = MeshBatch::new_vertex_colored(false);
        let mut fx = MeshBatch::new_vertex_colored(true);
        fx.casts_shadow = false;
        let fwd = Vec3::new(self.player_yaw.sin(), 0.0, self.player_yaw.cos());
        let right = Vec3::new(-self.player_yaw.cos(), 0.0, self.player_yaw.sin());
        let left = -right;

        let hero_xform = DynamicActorTransform {
            pos: self.player_pos,
            yaw: self.player_yaw,
            pitch: 0.0,
            roll: 0.0,
        };
        if self.tekka.crystal_armor_active || self.voltekka_timer > 0.0 {
            self.rainline_tekkajem
                .append_into_pbr_batch(&mut opaque, hero_xform, 0.45);
        } else {
            self.rainline_star_light
                .append_into_pbr_batch(&mut opaque, hero_xform, 0.12);
        }

        let mutan_pos = self.player_pos
            + left * 1.38
            + fwd * 0.42
            + Vec3::Y * (0.10 + (self.sim_time * 3.0).sin() * 0.05);
        let mutan_look = (-fwd * 0.84 + right * 0.54).normalize_or(Vec3::Z);
        self.rainline_mutan.append_into_pbr_batch(
            &mut opaque,
            DynamicActorTransform {
                pos: mutan_pos,
                yaw: mutan_look.x.atan2(mutan_look.z),
                pitch: 0.0,
                roll: 0.0,
            },
            0.38,
        );

        if self.tekka.pegas_surf_mounted {
            let pegas_pos = self.player_pos + right * 1.72 + fwd * 0.45 + Vec3::Y * 0.08;
            let pegas_look = (-fwd * 0.62 + left * 0.78).normalize_or(Vec3::Z);
            self.rainline_pegas.append_into_pbr_batch(
                &mut opaque,
                DynamicActorTransform {
                    pos: pegas_pos,
                    yaw: pegas_look.x.atan2(pegas_look.z),
                    pitch: 0.0,
                    roll: 0.0,
                },
                0.55,
            );
        }
        if self.lance_timer > 0.0 {
            let prog = 1.0 - (self.lance_timer / 0.75).clamp(0.0, 1.0);
            let t = if self.lance_returning { 1.0 - prog } else { prog };
            let lance_c =
                self.lance_origin.lerp(self.lance_target, t) + Vec3::Y * ((t * PI).sin() * 0.55);
            self.rainline_twin_blades.append_into_pbr_batch(
                &mut opaque,
                DynamicActorTransform {
                    pos: lance_c,
                    yaw: self.player_yaw + self.sim_time * 16.0,
                    pitch: 0.14,
                    roll: 0.22,
                },
                0.72,
            );
        }
        if self.voltekka_timer > 0.0 {
            append_beam_segment(
                &mut fx,
                self.voltekka_origin,
                self.voltekka_end,
                0.14,
                10,
                [1.0, 0.97, 0.86, 0.95],
                6.8,
            );
        }
        vec![opaque, fx]
    }

    fn build_hud_state(&self, fps: f32, frame_ms: f32) -> StarlightHudState {
        let pos_bbt = self.audio.conductor().current_position();
        let beat_phase = (pos_bbt.tick as f32 / 960.0).clamp(0.0, 1.0);
        let stem_gains = self.audio.conductor().stem_state().all_layer_gains();
        let vibe_str = match vibe_polarity(self.game.alignment) {
            starlight_kotor::VibePolarity::GoodVibe => "GOOD VIBE",
            starlight_kotor::VibePolarity::Balanced => "BALANCED",
            starlight_kotor::VibePolarity::BadVibe => "BAD VIBE",
        };

        let dialogue_hud = self.active_dialogue.as_ref().and_then(|entry| {
            let node = entry.session.current_entry()?;
            Some(DialogueHudState {
                speaker: format!(
                    "{} ({})",
                    node.speaker_tag.to_ascii_uppercase(),
                    entry.title.to_ascii_uppercase()
                ),
                line: node.text.clone(),
                choices: node
                    .replies
                    .iter()
                    .enumerate()
                    .map(|(i, r)| DialogueChoiceHud {
                        key: (i + 1) as u8,
                        tag: if r.alignment_shift > 0 {
                            "GOOD VIBE".into()
                        } else if r.alignment_shift < 0 {
                            "BAD VIBE".into()
                        } else {
                            "SKILL CHECK".into()
                        },
                        text: r.text.clone(),
                        polarity: r.alignment_shift,
                    })
                    .collect(),
            })
        });

        let galaxy_planets = self
            .game
            .catalog
            .planets
            .iter()
            .map(|p| GalaxyPlanetHud {
                id: p.id.clone(),
                name: self.game.catalog.resolve(&p.name_id).to_string(),
                biome: p.biome.clone(),
                map_x: p.map_x,
                map_y: p.map_y,
                fuel_cost: p.fuel_cost,
                has_relay: p.has_echo_relay,
                relay_collected: self.game.dove.relays_collected.contains(&p.id),
                current: self.game.dove.current_planet == p.id,
            })
            .collect();

        let mut blips = vec![
            MinimapBlip {
                x: self.world.npc_pos.x,
                z: self.world.npc_pos.z,
                color: [0.22, 0.94, 0.56, 1.0],
                size: 6.0,
            },
            MinimapBlip {
                x: self.dobrai_pos.x,
                z: self.dobrai_pos.z,
                color: [1.0, 0.24, 0.36, 1.0],
                size: 6.0,
            },
        ];
        if let Some(dpos) = self.tekka.active_decoy_position() {
            blips.push(MinimapBlip {
                x: dpos.x,
                z: dpos.z,
                color: [0.18, 0.94, 1.0, 1.0],
                size: 5.0,
            });
        }

        let mut badges = Vec::new();
        if self.tekka.crystal_armor_active {
            badges.push("CRYSTAL");
        }
        if self.tekka.pegas_surf_mounted {
            badges.push("PEGAS");
        }
        if self.tekka.mag_boots_locked {
            badges.push("MAG");
        }
        if self.tekka.active_decoy_position().is_some() {
            badges.push("DECOY");
        }
        let objective = if self.world.kind == PlayableWorldKind::AhtoFernbankCoast {
            format!(
                "PLATINUM DOVE AIRBORNE | FERNBANK {} | [6] MODE",
                self.fernbank_play_mode_label()
            )
        } else {
            let phase_short = match self.dobrai_boss.phase {
                DobraiBossPhase::ShieldedOverlord => "SHIELD",
                DobraiBossPhase::RiftDash => "RIFT",
                DobraiBossPhase::VoltekkaOverdrive => "OVRDRV",
            };
            if badges.is_empty() {
                format!(
                    "DOBRAI [{}] {}/{} HP | TEKKA 7/7",
                    phase_short, self.dobrai_boss.hp, self.dobrai_boss.max_hp
                )
            } else {
                format!(
                    "DOBRAI [{}] {}/{} | {}",
                    phase_short,
                    self.dobrai_boss.hp,
                    self.dobrai_boss.max_hp,
                    badges.join("+")
                )
            }
        };

        StarlightHudState {
            world_name: self.world.kind.label().to_string(),
            room_name: self.current_room_label.clone(),
            quest_objective: objective,
            status_toast: self.toast.as_ref().map(|(s, _)| s.clone()),
            fps,
            frame_ms,
            harmony_ego: self.game.alignment.harmony_ego,
            vibe_label: vibe_str.into(),
            voltekka_charge_pct: (self.game.vibe_energy / 100.0).clamp(0.0, 1.0),
            tactical_paused: self.tactical_paused,
            active_slot: self.active_slot,
            party: vec![
                PartyMemberHud {
                    name: "STAR LIGHT".into(),
                    role: "ICON".into(),
                    hp: 120,
                    max_hp: 120,
                    vibe_pct: self.game.vibe_energy / 100.0,
                    accent_rgb: [0.96, 0.36, 0.78],
                },
                PartyMemberHud {
                    name: "BRAMBLE".into(),
                    role: "DRUM".into(),
                    hp: 165,
                    max_hp: 165,
                    vibe_pct: 0.84,
                    accent_rgb: [0.82, 0.26, 0.18],
                },
                PartyMemberHud {
                    name: "CHIME-01".into(),
                    role: "BOT".into(),
                    hp: 90,
                    max_hp: 90,
                    vibe_pct: 0.95,
                    accent_rgb: [0.18, 0.92, 1.0],
                },
            ],
            bpm: self.audio.conductor().current_bpm() as f32,
            bar_beat: format!("BAR {:02} BEAT {}", pos_bbt.bar, pos_bbt.beat),
            beat_phase,
            stem_levels: [
                stem_gains[0].max(0.42),
                stem_gains[1].max(0.32),
                stem_gains[2].max(0.26),
                stem_gains[3].max(0.20),
                stem_gains[4].max(0.18),
            ],
            player_xz: [self.player_pos.x, self.player_pos.z],
            player_yaw_rad: self.player_yaw,
            minimap_extent: self.world.minimap_extent,
            minimap_rooms: self.world.minimap_rooms.clone(),
            minimap_blips: blips,
            dialogue: dialogue_hud,
            galaxy_map_open: self.galaxy_map_open,
            galaxy_selected_idx: self.galaxy_selected_idx,
            galaxy_fuel: self.game.dove.fuel,
            galaxy_planets,
        }
    }
}

// ============================================================================
// Headless Playthrough Capture & GPU Benchmark Modes
// ============================================================================

#[derive(Debug, Serialize)]
struct PlaythroughTelemetry {
    adapter: String,
    resolution: [u32; 2],
    frames_captured: usize,
    rainline_engine_active: bool,
    fernbank_engine_active: bool,
    fernbank_play_mode: String,
    player_displacement_m: f32,
    dobrai_displacement_m: f32,
    bramble_gpu_updates: u64,
    dobrai_gpu_updates: u64,
    anim_actors_total: usize,
    anim_fipack_clips_loaded: usize,
    fscn_scene_loaded: String,
    fscn_walkmesh_tris: usize,
    dialogue_catalog_count: usize,
    vibe_pulse_fired: bool,
    voltekka_fired: bool,
    blaster_fired: bool,
    sisko_obstacle_count: usize,
    sisko_hits_delivered: u64,
    dobrai_phase: String,
    dobrai_hp_remaining: i32,
    dobrai_distracted_by_decoy: bool,
    tekka_pillars_exercised: usize,
    tekka_pillar_names: Vec<String>,
    dialogue_opened: bool,
    hud_rendered: bool,
    min_non_blank_pixels_pct: f64,
    star_light_tris: usize,
    tekkajem_tris: usize,
    chime01_tris: usize,
    pegas_tris: usize,
    twin_blades_tris: usize,
    bramble_tris: usize,
    dobrai_tris: usize,
    audio_rms_left: f64,
    audio_rms_right: f64,
    audio_lpf_hz: f32,
    hero_frame_path: String,
    contact_sheet_path: String,
}

#[derive(Debug, Serialize)]
struct GpuBenchmarkSummary {
    adapter: String,
    engine: String,
    resolution: [u32; 2],
    frames: usize,
    min_ms: f64,
    p50_ms: f64,
    p99_ms: f64,
    mean_ms: f64,
    fps_p50: f64,
}

fn run_capture_playthrough(out_dir: &Path) -> Result<PlaythroughTelemetry, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", out_dir.display()))?;

    let mut session = InteractiveSession::new(
        PlayableWorldKind::WaldariaRainlineFalls,
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        false,
        CoopCliMode::None,
    )?;

    let mut frames = Vec::with_capacity(8);
    let mut min_non_blank = 100.0_f64;

    // Preserved Waldaria combat & movement receipts before jumping to Fernbank Island on Frame 7-8
    let mut waldaria_player_disp = 0.0_f32;
    let mut waldaria_dobrai_disp = 0.0_f32;
    let mut waldaria_dobrai_phase = String::new();
    let mut waldaria_dobrai_hp = 0_i32;
    let mut waldaria_sisko_obstacles = session.world.sisko_obstacles.len();
    let waldaria_fscn_scene = session.world.fscn.scene_rel_path.clone();
    let waldaria_fscn_tris = session.world.fscn.walkmesh.len();

    // Scripted 8-frame playthrough:
    // - Frames 0..=5 (1..=6): Live combat & traversal in REAL Rainline Waldaria (Neptune GPU waterfall!)
    // - Frames 6..=7 (7..=8): Live Galaxy-Map jump into REAL Fernbank Island Ahto Pacific
    //   (Triple waterfalls, sunlit bay, Platinum Dove soaring overhead + SupraSurfer Surfing mechanics!)
    let mut hud_ms = 29.0_f32;
    for step_idx in 0..8usize {
        let mut inp = InputFlags::default();
        match step_idx {
            0 => {
                // Frame 1: Rainline Waldaria arrival on the mossy creek bank facing Neptune Falls!
                let eye = Vec3::new(5.8, RainlineWorld::sample_terrain_height(5.8, -5.2) + 2.35, -5.2);
                session.rainline_cam_override = Some(RainlineView {
                    eye,
                    target: Vec3::new(-0.8, 2.75, -19.5),
                    fov: 52.0,
                });
                session.set_toast("WALDARIA // RAINLINE NEPTUNE FALLS — RALLY BRAMBLE!");
            }
            1 => {
                // Frame 2: WASD movement along mossy creek bank + Pegas Surfboard + Crystal Transform
                inp.forward = true;
                session.trigger_crystal_transform();
                session.trigger_pegas_surf_mount();
                let eye = Vec3::new(6.1, RainlineWorld::sample_terrain_height(6.1, -5.4) + 2.50, -5.4);
                session.rainline_cam_override = Some(RainlineView {
                    eye,
                    target: Vec3::new(-0.6, 2.75, -19.2),
                    fov: 52.0,
                });
            }
            2 => {
                // Frame 3: Vibe Cymatic Pulse + Mag-Boots + Synergy Decoy off-flank pulling Dobrai aggro!
                session.trigger_pegas_surf_mount(); // dismount
                session.trigger_vibe_pulse();
                session.trigger_mag_boots();
                session.trigger_synergy_decoy();
                let eye = Vec3::new(6.0, RainlineWorld::sample_terrain_height(6.0, -5.6) + 2.45, -5.6);
                session.rainline_cam_override = Some(RainlineView {
                    eye,
                    target: Vec3::new(-0.7, 2.65, -19.2),
                    fov: 51.0,
                });
            }
            3 => {
                // Frame 4 (HERO FRAME 09!): Lateral Tek-Wire Grapple to open bank angle + MASSIVE
                // 6-meter glowing Voltekka Beam firing straight into 3-Phase Dobrai beside Bramble & Chime-01
                // with Rainline's roaring Neptune GPU waterfall + mist directly behind!
                session.trigger_mag_boots(); // release
                // Grapple laterally right-forward along the mossy bank so Star Light keeps a crisp 6m firing lane!
                session.player_yaw = 1.15;
                session.trigger_tek_wire_grapple();
                session.trigger_voltekka();
                let eye = Vec3::new(6.2, RainlineWorld::sample_terrain_height(6.2, -6.2) + 2.45, -6.2);
                session.rainline_cam_override = Some(RainlineView {
                    eye,
                    target: Vec3::new(-0.6, 2.65, -19.5),
                    fov: 51.0,
                });
            }
            4 => {
                // Frame 5: Real 120 Hz Sisko Blaster (2+ hits delivered!) + Twin Lance Throw & Recall!
                session.voltekka_timer = 0.0;
                session.trigger_sisko_blaster();
                session.trigger_twin_lance();
                for _ in 0..14 {
                    session.step(1.0 / 60.0, &inp);
                }
                session.trigger_sisko_blaster();
                session.trigger_twin_lance(); // Recall boomerang slash!
                for _ in 0..14 {
                    session.step(1.0 / 60.0, &inp);
                }
                session.trigger_sisko_blaster();
                let eye = Vec3::new(6.0, RainlineWorld::sample_terrain_height(6.0, -6.5) + 2.40, -6.5);
                session.rainline_cam_override = Some(RainlineView {
                    eye,
                    target: Vec3::new(-0.6, 2.65, -19.5),
                    fov: 52.0,
                });
            }
            5 => {
                // Frame 6: Live KOTOR branching dialogue modal (`GalaxyDialogueCatalog` for Waldaria)
                session.open_dialogue();
                let eye = Vec3::new(5.8, RainlineWorld::sample_terrain_height(5.8, -6.8) + 2.30, -6.8);
                session.rainline_cam_override = Some(RainlineView {
                    eye,
                    target: Vec3::new(-0.5, 2.55, -18.5),
                    fov: 50.0,
                });
            }
            6 => {
                // Pick dialogue choice #1, snapshot Waldaria telemetry, then Galaxy-Map jump to Ahto Pacific!
                session.pick_dialogue_choice(0);
                waldaria_player_disp = (session.player_pos - session.start_pos).length();
                waldaria_dobrai_disp = (session.dobrai_pos - session.dobrai_start_pos).length();
                waldaria_dobrai_phase = format!("{:?}", session.dobrai_boss.phase);
                waldaria_dobrai_hp = session.dobrai_boss.hp;
                waldaria_sisko_obstacles = session.world.sisko_obstacles.len();

                let _ = jump_planet(&session.game.catalog, &mut session.game.dove, "ahto_pacific");
                session.switch_world("ahto_pacific");
                // Frame 7: Fernbank Island Ahto Pacific — Sunlit ocean bay, lush grass cliffs,
                // Triple Waterfalls, Platinum Dove soaring overhead, Star Light & Bramble on the ridge!
                session.fernbank_camera_override = Some(FernbankCameraFrame {
                    eye: PLUNGE_POOL_POS + Vec3::new(26.0, 14.5, -66.0),
                    target: Vec3::new(6.0, 18.0, 4.0),
                    up: Vec3::Y,
                    fov_deg: 54.0,
                    near: 0.3,
                    far: 1400.0,
                    underwater: false,
                    inside_tunnel: false,
                    inside_bunker: false,
                });
                session.set_toast("AHTO PACIFIC // FERNBANK ISLAND — PLATINUM DOVE OVERHEAD!");
            }
            7 => {
                // Frame 8: Live Fernbank built-in coastal mechanics (`PlayMode::Surfing` — SupraSurfer barrel cove
                // with sparkling turquoise ocean bay, rolling barrel wave, palm coast & Platinum Dove soaring overhead!)
                if let Some(fb) = &mut session.fernbank_state {
                    let w = fb.world().clone();
                    fb.gameplay_mut().switch_mode(PlayMode::Surfing, &w);
                }
                inp.forward = true;
                inp.right = true;
                for _ in 0..35 {
                    session.step(1.0 / 60.0, &inp);
                }
                session.fernbank_camera_override = Some(FernbankCameraFrame {
                    eye: SURF_COVE_POS + Vec3::new(-32.0, 8.5, -30.0),
                    target: SURF_COVE_POS + Vec3::new(6.0, 4.2, 8.0),
                    up: Vec3::Y,
                    fov_deg: 58.0,
                    near: 0.3,
                    far: 1400.0,
                    underwater: false,
                    inside_tunnel: false,
                    inside_bunker: false,
                });
                session.set_toast("FERNBANK MECHANICS ACTIVE // SUPRASURFER BARREL SURFING!");
            }
            _ => {}
        }

        let ticks = if step_idx == 1 {
            14
        } else if step_idx >= 6 {
            18
        } else {
            14
        };
        for _ in 0..ticks {
            session.step(1.0 / 60.0, &inp);
        }

        let hud_fps = (1000.0 / hud_ms.max(1.0)).clamp(1.0, 240.0);
        let (img, gpu_ms) = session.render_frame_with_hud(hud_fps, hud_ms)?;
        if step_idx > 0 {
            hud_ms = gpu_ms as f32;
        }
        let stats = measure_frame_stats(&img);
        min_non_blank = min_non_blank.min(stats.non_blank_pct);
        println!(
            "  [PLAYTHROUGH frame {step_idx}/7] world={:?} pos=({:.2},{:.2},{:.2}) dobrai_hp={}/{} phase={:?} sisko_hits={} gpu={gpu_ms:.2}ms non_blank={:.2}%",
            session.world.kind,
            session.player_pos.x,
            session.player_pos.y,
            session.player_pos.z,
            session.dobrai_boss.hp,
            session.dobrai_boss.max_hp,
            session.dobrai_boss.phase,
            session.sisko_hits_delivered,
            stats.non_blank_pct,
        );
        frames.push(img);
    }

    // Hero Frame 09 = Frame 3 (Voltekka Beam firing at 3-Phase Dobrai beside Bramble & Chime-01 in Rainline!)
    let hero_path = out_dir.join("09_interactive_gameplay_hud.png");
    frames[3]
        .save(&hero_path)
        .map_err(|e| format!("failed saving `{}`: {e}", hero_path.display()))?;

    let strip = stitch_contact_sheet_4x2(&frames);
    let strip_path = out_dir.join("10_moving_playthrough_strip.png");
    strip
        .save(&strip_path)
        .map_err(|e| format!("failed saving `{}`: {e}", strip_path.display()))?;

    let sample_n = session.audio_sample_count.max(1) as f64;
    let audio_rms_left = (session.audio_sum_sq_l / sample_n).sqrt();
    let audio_rms_right = (session.audio_sum_sq_r / sample_n).sqrt();
    let anim_fipack_clips_loaded = session
        .anim_rigs
        .controller("jem")
        .map(|c| c.runtime.clip_bank().len())
        .unwrap_or(0);

    let telemetry = PlaythroughTelemetry {
        adapter: session.active_adapter_name(),
        resolution: [DEFAULT_WIDTH, DEFAULT_HEIGHT],
        frames_captured: frames.len(),
        rainline_engine_active: session.rainline_engine_active,
        fernbank_engine_active: session.fernbank_engine_active,
        fernbank_play_mode: session.fernbank_play_mode_label(),
        player_displacement_m: (waldaria_player_disp * 100.0).round() / 100.0,
        dobrai_displacement_m: (waldaria_dobrai_disp * 100.0).round() / 100.0,
        bramble_gpu_updates: session.rainline_bramble_updates,
        dobrai_gpu_updates: session.rainline_dobrai_updates,
        anim_actors_total: session.anim_rigs.actor_ids().len(),
        anim_fipack_clips_loaded,
        fscn_scene_loaded: waldaria_fscn_scene,
        fscn_walkmesh_tris: waldaria_fscn_tris,
        dialogue_catalog_count: session.dialogue_catalog.len(),
        vibe_pulse_fired: session.vibe_pulse_fired,
        voltekka_fired: session.voltekka_fired,
        blaster_fired: session.blaster_fired,
        sisko_obstacle_count: waldaria_sisko_obstacles,
        sisko_hits_delivered: session.sisko_hits_delivered,
        dobrai_phase: waldaria_dobrai_phase,
        dobrai_hp_remaining: waldaria_dobrai_hp,
        dobrai_distracted_by_decoy: session.dobrai_distracted_by_decoy,
        tekka_pillars_exercised: session.tekka_pillars_exercised.len(),
        tekka_pillar_names: session
            .tekka_pillars_exercised
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        dialogue_opened: session.dialogue_opened,
        hud_rendered: true,
        min_non_blank_pixels_pct: (min_non_blank * 100.0).round() / 100.0,
        star_light_tris: session.star_light_cache.indices.len() / 3,
        tekkajem_tris: session.tekkajem_cache.indices.len() / 3,
        chime01_tris: session.mutan_cache.indices.len() / 3,
        pegas_tris: session.pegas_cache.indices.len() / 3,
        twin_blades_tris: session.twin_blades_cache.indices.len() / 3,
        bramble_tris: session.bramble_cache.indices.len() / 3,
        dobrai_tris: session.dobrai_cache.indices.len() / 3,
        audio_rms_left: (audio_rms_left * 10000.0).round() / 10000.0,
        audio_rms_right: (audio_rms_right * 10000.0).round() / 10000.0,
        audio_lpf_hz: (session.audio.lpf_cutoff_hz() * 10.0).round() / 10.0,
        hero_frame_path: hero_path.display().to_string(),
        contact_sheet_path: strip_path.display().to_string(),
    };
    println!(
        "PLAYTHROUGH_TELEMETRY_JSON: {}",
        serde_json::to_string(&telemetry).unwrap_or_default()
    );

    if !telemetry.rainline_engine_active {
        return Err("rainline_engine_active must be true".into());
    }
    if !telemetry.fernbank_engine_active {
        return Err("fernbank_engine_active must be true".into());
    }
    if telemetry.player_displacement_m <= 2.0 {
        return Err(format!(
            "playthrough displacement {:.2}m did not exceed 2.0m gate",
            telemetry.player_displacement_m
        ));
    }
    if telemetry.min_non_blank_pixels_pct <= 95.0 {
        return Err(format!(
            "playthrough non_blank {:.2}% did not exceed 95% gate",
            telemetry.min_non_blank_pixels_pct
        ));
    }
    if telemetry.sisko_hits_delivered < 2 {
        return Err(format!(
            "expected >= 2 real SiskoHitDeliveryGate ballistic hits, got {}",
            telemetry.sisko_hits_delivered
        ));
    }
    if telemetry.sisko_obstacle_count == 0 {
        return Err("expected sisko_obstacle_count > 0".into());
    }
    if !telemetry.dobrai_distracted_by_decoy {
        return Err("expected dobrai_distracted_by_decoy == true".into());
    }
    if telemetry.tekka_pillars_exercised < 7 {
        return Err(format!(
            "expected all 7 TekkaJem pillars exercised, got {}",
            telemetry.tekka_pillars_exercised
        ));
    }
    Ok(telemetry)
}

fn run_benchmark_gpu(frame_count: usize) -> Result<GpuBenchmarkSummary, String> {
    let n = frame_count.max(10);
    let mut session = InteractiveSession::new(
        PlayableWorldKind::WaldariaRainlineFalls,
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        false,
        CoopCliMode::None,
    )?;
    session.trigger_crystal_transform();
    session.trigger_vibe_pulse();
    session.trigger_voltekka();

    let eye = Vec3::new(4.9, RainlineWorld::sample_terrain_height(4.9, -6.4) + 2.40, -6.4);
    session.rainline_cam_override = Some(RainlineView {
        eye,
        target: Vec3::new(-1.1, 2.75, -20.5),
        fov: 51.0,
    });

    let inp = InputFlags {
        forward: true,
        ..Default::default()
    };
    // Warmup 3 frames
    for _ in 0..3 {
        session.step(1.0 / 60.0, &inp);
        let _ = session.render_frame_with_hud(60.0, 16.0)?;
    }

    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        session.step(1.0 / 60.0, &inp);
        let (_img, ms) = session.render_frame_with_hud(60.0, 16.0)?;
        samples.push(ms);
    }

    samples.sort_by(|a, b| a.total_cmp(b));
    let min_ms = samples[0];
    let p50_ms = samples[samples.len() / 2];
    let p99_idx = ((samples.len() as f64) * 0.99).floor() as usize;
    let p99_ms = samples[p99_idx.min(samples.len() - 1)];
    let mean_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    let fps_p50 = if p50_ms > 1e-4 { 1000.0 / p50_ms } else { 0.0 };

    let summary = GpuBenchmarkSummary {
        adapter: session.active_adapter_name(),
        engine: "foreplay_player::rainline (capture + actor upload + HUD)".to_string(),
        resolution: [DEFAULT_WIDTH, DEFAULT_HEIGHT],
        frames: n,
        min_ms: (min_ms * 100.0).round() / 100.0,
        p50_ms: (p50_ms * 100.0).round() / 100.0,
        p99_ms: (p99_ms * 100.0).round() / 100.0,
        mean_ms: (mean_ms * 100.0).round() / 100.0,
        fps_p50: (fps_p50 * 10.0).round() / 10.0,
    };
    println!(
        "GPU_BENCHMARK_JSON: {}",
        serde_json::to_string(&summary).unwrap_or_default()
    );
    Ok(summary)
}

// ============================================================================
// Live Windowed winit 0.30 + wgpu 30 Fullscreen RGBA Swapchain Blitter
// ============================================================================

const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> Out {
    let p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    )[idx];
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return Out(vec4<f32>(p, 0.0, 1.0), uv);
}

@fragment fn fs_main(in: Out) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_samp, in.uv);
}
"#;

struct RgbaSwapchainBlitter {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    tex_size: (u32, u32),
}

impl RgbaSwapchainBlitter {
    fn new(device: wgpu::Device, queue: wgpu::Queue, surface_format: wgpu::TextureFormat, w: u32, h: u32) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Starlight RGBA Blit Shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Starlight Blit BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Starlight Blit Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Starlight Blit Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Starlight Blit Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (texture, bind_group) = Self::create_upload_tex(&device, &bind_group_layout, &sampler, w.max(1), h.max(1));
        Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            sampler,
            texture,
            bind_group,
            tex_size: (w.max(1), h.max(1)),
        }
    }

    fn create_upload_tex(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        w: u32,
        h: u32,
    ) -> (wgpu::Texture, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Starlight Live Frame RGBA"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Starlight Blit BG"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        (texture, bind_group)
    }

    fn blit_rgba_to_surface(&mut self, img: &RgbaImage, surface_view: &wgpu::TextureView) {
        let (w, h) = (img.width().max(1), img.height().max(1));
        if self.tex_size != (w, h) {
            let (tex, bg) = Self::create_upload_tex(&self.device, &self.bind_group_layout, &self.sampler, w, h);
            self.texture = tex;
            self.bind_group = bg;
            self.tex_size = (w, h);
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            img.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Starlight Blit Encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Starlight Blit Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: surface_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
    }
}

struct LiveWindowState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    blitter: RgbaSwapchainBlitter,
    session: InteractiveSession,
    last_frame: Instant,
    fps_ema: f32,
    ms_ema: f32,
}

struct StarlightApp {
    coop_mode: CoopCliMode,
    state: Option<LiveWindowState>,
    input: InputFlags,
    dragging_mouse: bool,
    last_cursor: Option<(f64, f64)>,
    startup_error: Option<String>,
}

impl StarlightApp {
    fn new(coop_mode: CoopCliMode) -> Self {
        Self {
            coop_mode,
            state: None,
            input: InputFlags::default(),
            dragging_mouse: false,
            last_cursor: None,
            startup_error: None,
        }
    }
}

impl ApplicationHandler for StarlightApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("The Vibe: Project Starlight (KOTOR 3) — Rainline + Fernbank AAA")
            .with_inner_size(LogicalSize::new(DEFAULT_WIDTH, DEFAULT_HEIGHT));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.startup_error = Some(format!("create_window failed: {e}"));
                event_loop.exit();
                return;
            }
        };

        let instance = wgpu::Instance::default();
        let surface = match instance.create_surface(Arc::clone(&window)) {
            Ok(s) => s,
            Err(e) => {
                self.startup_error = Some(format!("create_surface failed: {e}"));
                event_loop.exit();
                return;
            }
        };
        let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        })) {
            Ok(a) => a,
            Err(e) => {
                self.startup_error = Some(format!("request_adapter failed: {e}"));
                event_loop.exit();
                return;
            }
        };
        let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Starlight Blit Device"),
            ..Default::default()
        })) {
            Ok(pair) => pair,
            Err(e) => {
                self.startup_error = Some(format!("request_device failed: {e}"));
                event_loop.exit();
                return;
            }
        };

        let size = window.inner_size();
        let w = size.width.max(1);
        let h = size.height.max(1);
        let Some(mut config) = surface.get_default_config(&adapter, w, h) else {
            self.startup_error = Some("surface.get_default_config returned None".into());
            event_loop.exit();
            return;
        };
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let blitter = RgbaSwapchainBlitter::new(device, queue, config.format, DEFAULT_WIDTH, DEFAULT_HEIGHT);
        let session = match InteractiveSession::new(
            PlayableWorldKind::WaldariaRainlineFalls,
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            true,
            self.coop_mode.clone(),
        ) {
            Ok(s) => s,
            Err(e) => {
                self.startup_error = Some(e);
                event_loop.exit();
                return;
            }
        };

        window.request_redraw();
        self.state = Some(LiveWindowState {
            window,
            surface,
            config,
            blitter,
            session,
            last_frame: Instant::now(),
            fps_ema: 60.0,
            ms_ema: 16.6,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(st) = &mut self.state else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                let w = new_size.width.max(1);
                let h = new_size.height.max(1);
                st.config.width = w;
                st.config.height = h;
                st.surface.configure(&st.blitter.device, &st.config);
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left | MouseButton::Right,
                ..
            } => {
                self.dragging_mouse = state == ElementState::Pressed;
                if !self.dragging_mouse {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging_mouse {
                    if let Some((lx, ly)) = self.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        st.session.cam_yaw -= dx * 0.0065;
                        st.session.cam_pitch = (st.session.cam_pitch + dy * 0.0045).clamp(-0.25, 1.15);
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW => self.input.forward = pressed,
                        KeyCode::KeyS => self.input.backward = pressed,
                        KeyCode::KeyA => self.input.left = pressed,
                        KeyCode::KeyD => self.input.right = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.sprint = pressed,
                        KeyCode::KeyQ | KeyCode::ArrowLeft => self.input.orbit_left = pressed,
                        KeyCode::KeyE | KeyCode::ArrowRight => self.input.orbit_right = pressed,
                        KeyCode::Space if st.session.world.kind == PlayableWorldKind::AhtoFernbankCoast => {
                            self.input.jump = pressed;
                        }
                        _ if !pressed || event.repeat => {}
                        KeyCode::Escape => {
                            if st.session.active_dialogue.is_some() {
                                st.session.active_dialogue = None;
                            } else if st.session.galaxy_map_open {
                                st.session.galaxy_map_open = false;
                            } else {
                                event_loop.exit();
                            }
                        }
                        KeyCode::Space => {
                            st.session.tactical_paused = !st.session.tactical_paused;
                            st.session.set_toast(if st.session.tactical_paused {
                                "TACTICAL PAUSE ENGAGED"
                            } else {
                                "REAL-TIME ACTION RESUMED"
                            });
                        }
                        KeyCode::KeyM => {
                            st.session.galaxy_map_open = !st.session.galaxy_map_open;
                            if st.session.galaxy_map_open {
                                st.session.active_dialogue = None;
                            }
                        }
                        KeyCode::ArrowUp if st.session.galaxy_map_open => {
                            let len = st.session.game.catalog.planets.len();
                            if len > 0 {
                                st.session.galaxy_selected_idx =
                                    (st.session.galaxy_selected_idx + len - 1) % len;
                            }
                        }
                        KeyCode::ArrowDown if st.session.galaxy_map_open => {
                            let len = st.session.game.catalog.planets.len();
                            if len > 0 {
                                st.session.galaxy_selected_idx =
                                    (st.session.galaxy_selected_idx + 1) % len;
                            }
                        }
                        KeyCode::Enter if st.session.galaxy_map_open => {
                            if let Some(p) = st
                                .session
                                .game
                                .catalog
                                .planets
                                .get(st.session.galaxy_selected_idx)
                                .cloned()
                            {
                                let _ = jump_planet(
                                    &st.session.game.catalog,
                                    &mut st.session.game.dove,
                                    &p.id,
                                );
                                st.session.galaxy_map_open = false;
                                st.session.switch_world(&p.id);
                            }
                        }
                        KeyCode::Digit1 => {
                            if st.session.active_dialogue.is_some() {
                                st.session.pick_dialogue_choice(0);
                            } else {
                                st.session.trigger_vibe_pulse();
                            }
                        }
                        KeyCode::Digit2 => {
                            if st.session.active_dialogue.is_some() {
                                st.session.pick_dialogue_choice(1);
                            } else {
                                st.session.trigger_voltekka();
                            }
                        }
                        KeyCode::Digit3 => {
                            if st.session.active_dialogue.is_some() {
                                st.session.pick_dialogue_choice(2);
                            } else {
                                st.session.trigger_synergy_decoy();
                            }
                        }
                        KeyCode::Digit4 => st.session.trigger_sisko_blaster(),
                        KeyCode::Digit5 => st.session.trigger_crystal_transform(),
                        KeyCode::Digit6 => st.session.trigger_pegas_surf_mount(),
                        KeyCode::Digit7 => st.session.trigger_mag_boots(),
                        KeyCode::Digit8 => st.session.trigger_tek_wire_grapple(),
                        KeyCode::Digit9 => st.session.trigger_twin_lance(),
                        KeyCode::KeyF => {
                            if st.session.active_dialogue.is_some() {
                                st.session.active_dialogue = None;
                            } else {
                                st.session.open_dialogue();
                            }
                        }
                        KeyCode::F5 => st.session.quick_save(),
                        KeyCode::F9 => st.session.quick_load(),
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let dt = st.last_frame.elapsed().as_secs_f32();
                st.last_frame = Instant::now();
                if dt > 1e-5 {
                    st.ms_ema = st.ms_ema * 0.90 + (dt * 1000.0) * 0.10;
                    st.fps_ema = 1000.0 / st.ms_ema.max(0.1);
                }

                st.session.step(dt, &self.input);
                let Ok((rgba, _ms)) = st.session.render_frame_with_hud(st.fps_ema, st.ms_ema) else {
                    st.window.request_redraw();
                    return;
                };

                use wgpu::CurrentSurfaceTexture as C;
                let frame = match st.surface.get_current_texture() {
                    C::Success(t) | C::Suboptimal(t) => t,
                    C::Outdated | C::Lost => {
                        st.surface.configure(&st.blitter.device, &st.config);
                        st.window.request_redraw();
                        return;
                    }
                    _ => {
                        st.window.request_redraw();
                        return;
                    }
                };
                let view = frame.texture.create_view(&Default::default());
                st.blitter.blit_rgba_to_surface(&rgba, &view);
                st.blitter.queue.present(frame);
                st.window.request_redraw();
            }
            _ => {}
        }
    }
}

// ============================================================================
// CLI Entrypoint
// ============================================================================

fn main() -> ExitCode {
    let mut capture_dir: Option<PathBuf> = None;
    let mut benchmark_frames: Option<usize> = None;
    let mut coop_loopback_smoke = false;
    let mut coop_mode = CoopCliMode::None;
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--capture-playthrough" => {
                let Some(dir) = args.next() else {
                    eprintln!("ERROR: --capture-playthrough requires <output_dir>");
                    return ExitCode::FAILURE;
                };
                capture_dir = Some(PathBuf::from(dir));
            }
            "--benchmark-gpu" => {
                let n = args
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(60);
                benchmark_frames = Some(n);
            }
            "--coop-loopback-smoke" => {
                coop_loopback_smoke = true;
            }
            "--coop-host" => {
                coop_mode = CoopCliMode::Host;
            }
            "--coop-join" => {
                let Some(raw) = args.next() else {
                    eprintln!("ERROR: --coop-join requires <host_ip:port>");
                    return ExitCode::FAILURE;
                };
                match raw.parse::<SocketAddr>() {
                    Ok(addr) => coop_mode = CoopCliMode::Join(addr),
                    Err(e) => {
                        eprintln!("ERROR: invalid --coop-join socket address `{raw}`: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "-h" | "--help" => {
                println!(
                    "starlight-play — Interactive KOTOR 3 on Promoted Rainline + Fernbank AAA Engines\n\
                     Flags:\n\
                       --capture-playthrough <dir>   Run 8-frame Rainline + Fernbank playthrough + HUD\n\
                       --benchmark-gpu <frames>      Benchmark 1280x720 Rainline capture + actor + HUD\n\
                       --coop-host                   Host a live 2-4P foreplay-net UDP co-op session\n\
                       --coop-join <ip:port>         Join a live foreplay-net UDP co-op host\n\
                       --coop-loopback-smoke         Run 2-peer UDP loopback sync + dialogue vote smoke"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("ERROR: unknown flag `{other}`");
                return ExitCode::FAILURE;
            }
        }
    }

    if coop_loopback_smoke {
        match run_loopback_coop_session_verified() {
            Ok(receipt) => {
                println!(
                    "COOP_LOOPBACK_SMOKE_JSON: {}",
                    serde_json::to_string(&receipt).unwrap_or_default()
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("ERROR: --coop-loopback-smoke failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if capture_dir.is_some() || benchmark_frames.is_some() {
        if let Some(dir) = capture_dir
            && let Err(e) = run_capture_playthrough(&dir)
        {
            eprintln!("ERROR: --capture-playthrough failed: {e}");
            return ExitCode::FAILURE;
        }
        if let Some(frames) = benchmark_frames
            && let Err(e) = run_benchmark_gpu(frames)
        {
            eprintln!("ERROR: --benchmark-gpu failed: {e}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    let event_loop = match EventLoop::new() {
        Ok(el) => el,
        Err(e) => {
            eprintln!("ERROR: winit EventLoop::new failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut app = StarlightApp::new(coop_mode);
    if let Err(e) = event_loop.run_app(&mut app) {
        eprintln!("ERROR: event_loop.run_app failed: {e}");
        return ExitCode::FAILURE;
    }
    if let Some(err) = app.startup_error {
        eprintln!("ERROR: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
