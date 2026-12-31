// SPDX-License-Identifier: MPL-2.0
//! Headless pure-Rust simulation core for **The Vibe** (Project Starlight / TekkaJem) —
//! a multi-day KOTOR 3 spiritual successor built cleanly on `foreplay-rpg` (`MPL-2.0`).

pub mod audio_harmonix;
pub mod campaign_quests;
pub mod combat;
pub mod coop_net;
pub mod galaxy_worlds_tier2;
pub mod persona_cast;
pub mod platinum_dove_interior;
pub mod procedural_worlds;
#[cfg(feature = "interactive")]
pub mod renderer_pbr;
pub mod runtime_bridge;
pub mod scenes;
pub mod universe;
pub mod vibe;
pub mod world_water;

use std::collections::BTreeSet;

use foreplay_rpg::kotor_modules::{
    CombatPlayMode, CompanionInfluenceMatrix, DisplayNameMode, DualAxisAlignment,
    DualCombatController, ModdedGearInstance, PartySkillResolver, WorkbenchBreakdownTable,
};
use serde::{Deserialize, Serialize};

pub use combat::{EchoCard, EchoDeckMatch, EchoWinner, build_dual_combat, build_station_zero_ice_grid};
pub use universe::{
    DoveRoom, GalaxyCatalog, GalaxyError, JumpReceipt, PlanetRecord, PlatinumDove, jump_planet,
    refuel_dove,
};
pub use vibe::{
    VibeArchetype, VibePolarity, build_companion_matrix, build_default_workbench, build_party_skills,
    build_waldaria_sasquatch_dialogue, vibe_archetype, vibe_polarity,
};
pub use world_water::{CymaticPulse, SteamFlashWall, WaterBiomeKind, WaterGameplayState};

/// Canonical fixed simulation timestep (120 Hz, matching `foreplay-gameplay::SIM_DT`).
pub const SIM_DT: f32 = 1.0 / 120.0;

/// Authoritative headless game state for **The Vibe (KOTOR 3)**.
#[derive(Debug)]
pub struct StarlightGameState {
    pub catalog: GalaxyCatalog,
    pub dove: PlatinumDove,
    pub alignment: DualAxisAlignment,
    pub companions: CompanionInfluenceMatrix,
    pub recruited: BTreeSet<String>,
    pub trained_star_knights: BTreeSet<String>,
    pub party_skills: PartySkillResolver,
    pub workbench: WorkbenchBreakdownTable,
    pub hero_blade: ModdedGearInstance,
    pub combat: DualCombatController,
    pub water: WaterGameplayState,
    pub royalties: u64,
    pub vibe_energy: f32,
    pub tick: u64,
    pub sim_time_secs: f64,
}

impl StarlightGameState {
    pub fn new(mode: DisplayNameMode, seed: u64) -> Result<Self, GalaxyError> {
        let catalog = GalaxyCatalog::load_embedded(mode)?;
        let companions = build_companion_matrix(&catalog);
        let mut recruited = BTreeSet::new();
        for starter in ["jem", "mutan", "pegas", "synergy"] {
            recruited.insert(starter.to_string());
        }
        let party_skills = build_party_skills(&recruited);
        let (workbench, hero_blade) = build_default_workbench();
        let combat = build_dual_combat(seed, CombatPlayMode::ActionDuel);

        Ok(Self {
            catalog,
            dove: PlatinumDove::default(),
            alignment: DualAxisAlignment {
                harmony_ego: 0,
                grounded_spectacle: 10,
            },
            companions,
            recruited,
            trained_star_knights: BTreeSet::new(),
            party_skills,
            workbench,
            hero_blade,
            combat,
            water: WaterGameplayState::new(),
            royalties: 250,
            vibe_energy: 100.0,
            tick: 0,
            sim_time_secs: 0.0,
        })
    }

    pub fn recruit(&mut self, companion_id: &str) -> Result<(), GalaxyError> {
        if !self.recruited.insert(companion_id.to_string()) {
            return Err(GalaxyError::AlreadyRecruited(companion_id.to_string()));
        }
        self.party_skills = build_party_skills(&self.recruited);
        Ok(())
    }

    /// Shifts **The Vibe** (`harmony_delta` = Good/Bad Vibe, `grounded_delta` = Real/Spectacle).
    pub fn shift_vibe(&mut self, harmony_delta: i32, grounded_delta: i32) {
        self.alignment.shift(harmony_delta, grounded_delta);
    }

    /// Records a collected **Echo Relay** on the current world (unlocks endgame & Leviathan twist!).
    pub fn collect_echo_relay(&mut self, planet_id: &str) -> bool {
        if let Some(p) = self.catalog.planet(planet_id)
            && p.has_echo_relay
            && self.dove.relays_collected.insert(planet_id.to_string())
        {
            self.dove
                .fabricator_dioramas
                .insert(format!("relay_{planet_id}"));
            return true;
        }
        false
    }

    /// Grants companion influence and automatically unlocks Starlight-Knight training when threshold is met.
    pub fn grant_companion_influence(&mut self, companion_id: &str, delta: i32) -> bool {
        if let Ok(rec) = self.companions.apply_influence(companion_id, delta)
            && rec.meets_training_threshold()
        {
            self.trained_star_knights.insert(companion_id.to_string());
            return true;
        }
        false
    }

    /// One deterministic 120 Hz fixed simulation tick (zero allocations on steady state).
    pub fn step_120hz(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        self.sim_time_secs += SIM_DT as f64;
        self.vibe_energy = (self.vibe_energy + 4.0 * SIM_DT).min(100.0);
        self.water.step(SIM_DT);
    }

    /// Deterministic FNV-1a 64-bit digest of key progression state for save/replay proofs.
    pub fn digest_fnv1a64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        feed(&self.tick.to_le_bytes());
        feed(self.dove.current_planet.as_bytes());
        feed(&self.dove.fuel.to_le_bytes());
        feed(&self.dove.jump_count.to_le_bytes());
        feed(&self.alignment.harmony_ego.to_le_bytes());
        feed(&self.alignment.grounded_spectacle.to_le_bytes());
        feed(&self.royalties.to_le_bytes());
        feed(&(self.dove.relays_collected.len() as u64).to_le_bytes());
        feed(&(self.recruited.len() as u64).to_le_bytes());
        feed(&(self.trained_star_knights.len() as u64).to_le_bytes());
        feed(&((self.water.waldaria_dam_broken as u8).to_le_bytes()));
        h
    }

    /// Serializable compact summary snapshot.
    pub fn summary(&self) -> CampaignSummary {
        CampaignSummary {
            mode: self.catalog.names.mode,
            current_planet: self.catalog.resolve(
                &self
                    .catalog
                    .planet(&self.dove.current_planet)
                    .map(|p| p.name_id.clone())
                    .unwrap_or_default(),
            ).to_string(),
            planet_count: self.catalog.planets.len(),
            total_zones: self.catalog.total_zones(),
            water_world_count: self.catalog.water_worlds().len(),
            relays_collected: self.dove.relays_collected.len(),
            recruited_count: self.recruited.len(),
            trained_knights: self.trained_star_knights.len(),
            harmony_ego: self.alignment.harmony_ego,
            grounded_spectacle: self.alignment.grounded_spectacle,
            royalties: self.royalties,
            digest_hex: format!("{:016x}", self.digest_fnv1a64()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignSummary {
    pub mode: DisplayNameMode,
    pub current_planet: String,
    pub planet_count: usize,
    pub total_zones: u32,
    pub water_world_count: usize,
    pub relays_collected: usize,
    pub recruited_count: usize,
    pub trained_knights: usize,
    pub harmony_ego: i32,
    pub grounded_spectacle: i32,
    pub royalties: u64,
    pub digest_hex: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;
    use foreplay_rpg::kotor_immersive::{IceOutcome, KotorSkill};

    #[test]
    fn galaxy_loads_all_17_worlds_and_rename_safe_aliases() {
        let codename = StarlightGameState::new(DisplayNameMode::Codename, 7).unwrap();
        let public = StarlightGameState::new(DisplayNameMode::PublicAlias, 7).unwrap();

        assert_eq!(codename.catalog.planets.len(), 17);
        assert!(codename.catalog.total_zones() >= 75);
        assert_eq!(codename.catalog.resolve("force_name"), "The Vibe");
        assert_eq!(codename.catalog.resolve("ship_home"), "The Platinum Dove");
        assert_eq!(codename.catalog.resolve("species_wookiee"), "Sasquatch");
        assert_eq!(public.catalog.resolve("species_wookiee"), "Mossback");
        assert_eq!(codename.catalog.resolve("hero_stage"), "Jem");
        assert_eq!(public.catalog.resolve("hero_stage"), "Star Light");
        assert_eq!(codename.catalog.resolve("bot_mutan"), "Mutan");
        assert_eq!(public.catalog.resolve("bot_mutan"), "Chime-01");
    }

    #[test]
    fn platinum_dove_galaxy_jumps_and_oracle_capture_twist() {
        let mut g = StarlightGameState::new(DisplayNameMode::Codename, 11).unwrap();
        // Shattered Echo is locked behind 4 Echo Relays.
        assert!(matches!(
            jump_planet(&g.catalog, &mut g.dove, "shattered_echo"),
            Err(GalaxyError::LockedByRelays { needed: 4, .. })
        ));

        let r1 = jump_planet(&g.catalog, &mut g.dove, "earth").unwrap();
        assert_eq!(r1.to, "earth");
        assert!(!r1.triggered_oracle_capture);

        assert!(g.collect_echo_relay("ahto_pacific"));
        assert!(g.collect_echo_relay("helios_dust"));
        assert!(g.collect_echo_relay("waldaria"));

        // Jumping after 3 relays triggers the mid-game Waldarian Oracle Dreadnought capture!
        let cap = jump_planet(&g.catalog, &mut g.dove, "obsidian_choir").unwrap();
        assert!(cap.triggered_oracle_capture);
        assert_eq!(cap.to, "oracle_dread");

        // Final relay unlocks Shattered Echo!
        assert!(g.collect_echo_relay("obsidian_choir"));
        refuel_dove(&mut g.dove, 20);
        let fin = jump_planet(&g.catalog, &mut g.dove, "shattered_echo").unwrap();
        assert_eq!(fin.to, "shattered_echo");
    }

    #[test]
    fn vibe_alignment_sasquatch_dialogue_and_training() {
        let mut g = StarlightGameState::new(DisplayNameMode::Codename, 3).unwrap();
        g.shift_vibe(65, 25);
        assert_eq!(vibe_polarity(g.alignment), VibePolarity::GoodVibe);
        assert_eq!(vibe_archetype(g.alignment), VibeArchetype::GoodVibeIndieSaint);

        // Recruit Bramble the Sasquatch via persuasive Good Vibe dialogue!
        let mut dlg = build_waldaria_sasquatch_dialogue().unwrap();
        let best_persuade = g.party_skills.best_for_skill(KotorSkill::Persuade).unwrap();
        assert!(best_persuade.best_rank >= 8);
        let ranks = g.party_skills.composite_party_ranks();
        dlg.cast_vote("player1", "good_vibe_calm", &ranks).unwrap();
        dlg.cast_vote("player2", "good_vibe_calm", &ranks).unwrap();
        let tally = dlg.resolve_votes(false).unwrap().unwrap();
        assert_eq!(tally.winning_reply_id, "good_vibe_calm");
        assert_eq!(dlg.current_entry().unwrap().speaker_tag, "bramble");
        g.recruit("bramble").unwrap();
        assert!(g.grant_companion_influence("bramble", 65));
        assert!(g.trained_star_knights.contains("bramble"));

        // Twin Blades of the Moon starts modded across 3 slots.
        let totals = g.hero_blade.totals();
        assert_eq!(totals.attack_bonus, 6);
        assert_eq!(totals.damage_bonus, 12);
    }

    #[test]
    fn echo_deck_ice_hacking_and_water_mechanics_work() {
        let mut deck = EchoDeckMatch::new(42, 100);
        for _ in 0..8 {
            if deck.winner.is_some() {
                break;
            }
            deck.player_turn(None, false, deck.player_score >= 17);
        }
        assert!(deck.winner.is_some());

        let mut grid = build_station_zero_ice_grid().unwrap();
        let step = grid.probe_capture("relay_a", 1.5).unwrap();
        assert_eq!(step.node_id, "relay_a");
        assert_ne!(grid.outcome, IceOutcome::DetectedLockout);

        let mut g = StarlightGameState::new(DisplayNameMode::Codename, 9).unwrap();
        let p = Vec3::new(10.0, 0.0, 0.0);
        assert!((g.water.wave_energy_scale_at(p) - 1.0).abs() < 1e-4);
        g.water.emit_cymatic_calming_pulse(p, 1.0);
        assert!(g.water.wave_energy_scale_at(p) < 0.4);
        g.water.trigger_voltekka_steam_flash(Vec3::ZERO, Vec3::new(40.0, 0.0, 0.0));
        assert!(g.water.is_obscured_by_steam(Vec3::new(20.0, 0.0, 2.0)));
        g.water.break_waldaria_log_jam();
        for _ in 0..240 {
            g.step_120hz();
        }
        assert!(g.water.waldaria_surge_progress > 0.1);
    }

    #[test]
    fn deterministic_replay_produces_identical_digest() {
        let run = || {
            let mut g = StarlightGameState::new(DisplayNameMode::Codename, 99).unwrap();
            let jump = jump_planet(&g.catalog, &mut g.dove, "earth")
                .expect("jump from station_zero to earth succeeds");
            assert_eq!(jump.to, "earth");
            g.collect_echo_relay("waldaria");
            g.shift_vibe(25, -10);
            g.water.break_waldaria_log_jam();
            for _ in 0..600 {
                g.step_120hz();
            }
            g.digest_fnv1a64()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn all_four_vertical_slice_fmod_packages_validate_and_roundtrip_fscn() {
        use crate::scenes::{build_all_vertical_slice_zones, export_playable_ir_scene};
        use foreplay_ir::IrScene;

        let zones = build_all_vertical_slice_zones();
        assert_eq!(zones.len(), 4);

        let expected_rooms = [
            ("station_zero", 5usize),
            ("platinum_dove", 12usize),
            ("earth_coastal_pier", 6usize),
            ("waldaria_sasquatch_canopy", 5usize),
        ];

        for (zone, (exp_id, exp_rooms)) in zones.iter().zip(expected_rooms.iter()) {
            assert_eq!(zone.id, *exp_id);
            zone.package.validate().expect("FmodAreaPackage must validate");
            assert_eq!(zone.package.rooms.len(), *exp_rooms);

            let ir = export_playable_ir_scene(&zone.package).expect("export playable IrScene");
            let fscn = ir.to_fscn_string();
            let parsed = IrScene::from_fscn_str(&fscn).expect("round-trip parse .fscn");
            assert_eq!(parsed, ir, "lossless .fscn round-trip for {}", zone.id);
        }
    }

    #[test]
    fn vertical_slice_room_visibility_bfs_and_walkmesh_queries() {
        use crate::scenes::{
            build_earth_coastal_pier, build_platinum_dove, build_station_zero,
            build_waldaria_sasquatch_canopy,
        };
        use foreplay_rpg::kotor_modules::WalkmeshSurfaceKind;

        // 1. Station Zero: BFS + sloped reactor ramp + hazard trench + Chime-01 vent
        let sz = build_station_zero();
        let sz_hop1 = sz.visible_rooms("cryo_bay", 1).unwrap();
        assert!(sz_hop1.contains("chime_vent_duct"));
        assert!(sz_hop1.contains("reactor_deck"));
        assert!(!sz_hop1.contains("hangar_bay"));
        assert_eq!(sz.visible_rooms("cryo_bay", 3).unwrap().len(), 5);

        let (surf_ramp, y_ramp, room_ramp) = sz.query_walkmesh(0.0, -24.0).unwrap();
        assert_eq!(surf_ramp, WalkmeshSurfaceKind::Metal);
        assert_eq!(room_ramp, "reactor_deck");
        assert!((y_ramp - 1.2).abs() < 0.05);

        let (surf_haz, _, _) = sz.query_walkmesh(-10.0, -24.0).unwrap();
        assert_eq!(surf_haz, WalkmeshSurfaceKind::Hazard);
        assert!(!surf_haz.is_walkable());

        let (_, y_vent, room_vent) = sz.query_walkmesh(14.0, -12.0).unwrap();
        assert_eq!(room_vent, "chime_vent_duct");
        assert!((y_vent - 1.5).abs() < 0.05);

        // 2. Platinum Dove: 12-room Ebon-Hawk-inspired ship BFS + sunken Vibe-Map pit + Roof Turret Pods
        let dove = build_platinum_dove();
        assert_eq!(dove.rooms.len(), 12);
        let dove_hop1 = dove.visible_rooms("main_hold", 1).unwrap();
        assert_eq!(dove_hop1.len(), 5);
        assert_eq!(dove.visible_rooms("main_hold", 2).unwrap().len(), 12);
        assert_eq!(dove.visible_rooms("cockpit_bridge", 4).unwrap().len(), 12);

        let (surf_pit, y_pit, room_pit) = dove.query_walkmesh(0.0, 0.0).unwrap();
        assert_eq!(surf_pit, WalkmeshSurfaceKind::Carpet);
        assert_eq!(room_pit, "main_hold");
        assert!((y_pit - (-0.35)).abs() < 0.05);

        let (surf_turret, y_turret, room_turret) = dove.query_walkmesh(0.0, 11.5).unwrap();
        assert_eq!(surf_turret, WalkmeshSurfaceKind::Metal);
        assert_eq!(room_turret, "roof_turret_pods");
        assert!((y_turret - 4.2).abs() < 0.05);

        // 3. Earth Coastal Pier: Neptune ocean basin + sloped evacuation lane + Jib Crane berth
        let pier = build_earth_coastal_pier();
        assert_eq!(pier.visible_rooms("evacuation_lane", 1).unwrap().len(), 2);
        assert_eq!(pier.visible_rooms("evacuation_lane", 3).unwrap().len(), 6);

        let (surf_evac, y_evac, room_evac) = pier.query_walkmesh(0.0, 34.0).unwrap();
        assert_eq!(surf_evac, WalkmeshSurfaceKind::Wood);
        assert_eq!(room_evac, "evacuation_lane");
        assert!((y_evac - 3.2).abs() < 0.05);

        let (surf_stage, y_stage, _) = pier.query_walkmesh(0.0, -14.0).unwrap();
        assert_eq!(surf_stage, WalkmeshSurfaceKind::NeonGlass);
        assert!((y_stage - 3.0).abs() < 0.05);

        let (surf_crane, y_crane, _) = pier.query_walkmesh(19.0, -14.0).unwrap();
        assert_eq!(surf_crane, WalkmeshSurfaceKind::Metal);
        assert!((y_crane - 4.2).abs() < 0.05);

        let (surf_buoy, y_buoy, room_buoy) = pier.query_walkmesh(-24.0, -14.0).unwrap();
        assert_eq!(surf_buoy, WalkmeshSurfaceKind::Water);
        assert_eq!(room_buoy, "cymatic_buoy_basin");
        assert!((y_buoy - 0.2).abs() < 0.05);

        // 4. Waldaria Sasquatch Canopy: giant canopy height + waterfall lip + plunge pool
        let wald = build_waldaria_sasquatch_canopy();
        assert_eq!(
            wald.visible_rooms("canopy_landing_walkway", 1)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            wald.visible_rooms("canopy_landing_walkway", 3)
                .unwrap()
                .len(),
            5
        );

        let (surf_canopy, y_canopy, _) = wald.query_walkmesh(0.0, 26.0).unwrap();
        assert_eq!(surf_canopy, WalkmeshSurfaceKind::Wood);
        assert!((y_canopy - 18.0).abs() < 0.05);

        let (_, y_drums, room_drums) = wald.query_walkmesh(-24.0, -4.0).unwrap();
        assert_eq!(room_drums, "signal_drum_bough");
        assert!((y_drums - 20.5).abs() < 0.05);

        let (surf_lip, y_lip, room_lip) = wald.query_walkmesh(26.0, -14.0).unwrap();
        assert_eq!(surf_lip, WalkmeshSurfaceKind::Water);
        assert_eq!(room_lip, "waterfall_lip_dam");
        assert!((y_lip - 14.0).abs() < 0.05);

        let (surf_pool, y_pool, room_pool) = wald.query_walkmesh(26.0, -44.0).unwrap();
        assert_eq!(surf_pool, WalkmeshSurfaceKind::Water);
        assert_eq!(room_pool, "plunge_pool_gorge");
        assert!((y_pool - 2.0).abs() < 0.05);
    }

    #[test]
    fn project_foreplay_toml_parses_and_resolves_platinum_dove_main_scene() {
        use crate::scenes::{build_project_foreplay_toml, indexed_starlight_scene_entries};
        use foreplay_ir::ProjectSettingsIr;
        use std::path::Path;

        let entries = indexed_starlight_scene_entries();
        assert_eq!(
            entries.len(),
            19,
            "project.foreplay must index all 19 Starlight .fscn scenes"
        );

        let toml = build_project_foreplay_toml();
        let parsed = ProjectSettingsIr::from_toml_str(&toml).expect("valid project.foreplay TOML");
        assert_eq!(parsed.physics_ticks_per_second, 120);
        assert_eq!(parsed.main_scene, "res://scenes/platinum_dove.fscn");
        let resolved = parsed
            .main_scene_path(Path::new("project.foreplay"))
            .expect("resolve main_scene");
        assert_eq!(resolved, Path::new("scenes/platinum_dove.fscn"));
        assert!(!parsed.input_map.bindings_for("vibe_pulse").is_empty());
        assert!(!parsed.input_map.bindings_for("galaxy_map").is_empty());
        for (id, rel) in &entries {
            let scene_key = format!("{id} = \"res://{rel}\"");
            assert!(
                toml.contains(&scene_key),
                "missing scene index entry `{scene_key}`"
            );
        }
    }

    #[test]
    fn all_19_project_foreplay_scenes_exist_on_disk_and_parse_losslessly() {
        use crate::scenes::build_project_foreplay_toml;
        use foreplay_ir::IrScene;
        use std::path::Path;

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let project_path = manifest_dir.join("project.foreplay");
        let disk_toml = std::fs::read_to_string(&project_path)
            .expect("project.foreplay must exist on disk");
        assert_eq!(
            disk_toml,
            build_project_foreplay_toml(),
            "project.foreplay on disk must match build_project_foreplay_toml() — re-run `cargo run --example build_scenes`"
        );

        let mut in_scenes_section = false;
        let mut indexed = Vec::new();
        for raw_line in disk_toml.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') {
                in_scenes_section = line == "[starlight_scenes]";
                continue;
            }
            if in_scenes_section {
                let (key, val) = line
                    .split_once('=')
                    .expect("valid key = value entry in [starlight_scenes]");
                let res_path = val.trim().trim_matches('"');
                let rel_path = res_path
                    .strip_prefix("res://")
                    .expect("scene entry must start with res://");
                indexed.push((key.trim().to_string(), rel_path.to_string()));
            }
        }

        assert_eq!(
            indexed.len(),
            19,
            "project.foreplay [starlight_scenes] must list all 19 .fscn scenes"
        );

        for (id, rel_path) in &indexed {
            let full_path = manifest_dir.join(rel_path);
            assert!(
                full_path.is_file(),
                "indexed scene `{id}` missing on disk: {}",
                full_path.display()
            );
            let fscn_text = std::fs::read_to_string(&full_path)
                .unwrap_or_else(|e| panic!("failed reading {}: {e}", full_path.display()));
            let parsed = IrScene::from_fscn_str(&fscn_text)
                .unwrap_or_else(|e| panic!("failed parsing `{id}` ({rel_path}): {e}"));
            let reserialized = parsed.to_fscn_string();
            let reparsed = IrScene::from_fscn_str(&reserialized)
                .unwrap_or_else(|e| panic!("failed re-parsing `{id}` ({rel_path}): {e}"));
            assert_eq!(
                reparsed, parsed,
                "lossless .fscn round-trip failed for `{id}` ({rel_path})"
            );
        }
    }
}
