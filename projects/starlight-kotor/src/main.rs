// SPDX-License-Identifier: MPL-2.0
//! Headless showcase, full-campaign playthrough, and anti-theater benchmark CLI for
//! **The Vibe (Project Starlight / TekkaJem — KOTOR 3)**.
//!
//! Usage:
//!   cargo run --release -- --mode codename --tour
//!   cargo run --release -- --mode public --playthrough
//!   cargo run --release -- --mode public --playthrough --bench 10000

use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use bevy_math::Vec3;
use foreplay_core::shared_anim::AnimActionState;
use foreplay_fps::sisko_bridge::{
    SiskoHitZone, SiskoObstacle, SiskoSurfaceEvent, SiskoSurfaceMaterial,
};
use foreplay_rpg::kotor_modules::{CombatPlayMode, DisplayNameMode};
use starlight_kotor::audio_harmonix::{
    AcousticEnvironmentPreset, ConcertSetPiece, StarlightAcousticWorld, StarlightAudioEngine,
    StarlightConcertConductor, StarlightSfxKind, StarlightStingerKind,
};
use starlight_kotor::campaign_quests::{
    CampaignEnding, EchoChampionId, OracleRescuer, PlanetMoralResolution, RaceControlInput,
    RaceTrackId, StarlightCampaign, StarlightSaveV3, TripleArenaStage, VibePrestigeClass,
    refuel_and_travel,
};
use starlight_kotor::coop_net::run_loopback_coop_session_verified;
use starlight_kotor::galaxy_worlds_tier2::{all_17_galaxy_planet_scenes, cook_all_tier2_worlds};
use starlight_kotor::persona_cast::CookedMeshCache;
use starlight_kotor::platinum_dove_interior::{
    build_platinum_dove_ebon_hawk_package, build_platinum_dove_procedural_geometry,
};
use starlight_kotor::procedural_worlds::cook_all_flagship_worlds;
use starlight_kotor::runtime_bridge::{
    CombatantSpatialProxy, InstinctPackLicenseTier, STARLIGHT_BALLISTIC_DT, StarlightAnimRigSet,
    StarlightBallisticCombatBridge, StarlightCharacterRoster, StarlightWeaponPreset,
    build_starlight_core_fipack_bytes, has_active_arkit52_lipsync,
};
use starlight_kotor::scenes::{build_all_vertical_slice_zones, export_playable_ir_scene};
use starlight_kotor::{
    EchoDeckMatch, EchoWinner, SIM_DT, StarlightGameState, build_waldaria_sasquatch_dialogue,
    jump_planet, refuel_dove, vibe_archetype, vibe_polarity,
};

#[derive(Debug)]
struct CliArgs {
    mode: DisplayNameMode,
    tour: bool,
    playthrough: bool,
    bench_iters: u64,
}

fn parse_args() -> Result<CliArgs, Box<dyn std::error::Error>> {
    let mut mode = DisplayNameMode::PublicAlias;
    let mut tour = false;
    let mut playthrough = false;
    let mut bench_iters: u64 = 0;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => {
                let val = args
                    .next()
                    .ok_or("--mode requires a value (`public` or `codename`)")?;
                mode = match val.as_str() {
                    "codename" | "dev" => DisplayNameMode::Codename,
                    "public" => DisplayNameMode::PublicAlias,
                    other => {
                        return Err(format!(
                            "unknown --mode `{other}` (expected `public` or `codename`)"
                        )
                        .into());
                    }
                };
            }
            "--tour" => tour = true,
            "--playthrough" => playthrough = true,
            "--bench" => {
                let val = args
                    .next()
                    .ok_or("--bench requires a positive iteration count")?;
                bench_iters = val
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --bench count `{val}`: {e}"))?;
                if bench_iters == 0 {
                    return Err("--bench iteration count must be > 0".into());
                }
            }
            other => {
                return Err(format!(
                    "unknown CLI argument `{other}` (supported: --mode, --tour, --playthrough, --bench <iters>)"
                )
                .into());
            }
        }
    }

    Ok(CliArgs {
        mode,
        tour,
        playthrough,
        bench_iters,
    })
}

#[derive(Debug)]
struct PlaythroughSnapshot {
    game: StarlightGameState,
    campaign: StarlightCampaign,
    ending: CampaignEnding,
}

/// Derives real Titanium/Steel cabin bulkhead obstacles (`SiskoObstacle`) directly from
/// **The Platinum Dove**'s 12-room [`build_platinum_dove_ebon_hawk_package`] floorplan.
///
/// The `main_hold` <-> `boarding_airlock` south partition (`z = +7.5 m`) features port &
/// starboard titanium doorway jambs (`x = ±3.2 m`, `face_radius = 2.0 m`, `thickness = 0.65 m`)
/// leaving a clean central doorway sightline (`x in [-1.2, +1.2]`) while blocking shots fired
/// directly into the armored cabin bulkheads.
fn build_dove_bulkhead_obstacles() -> Vec<SiskoObstacle> {
    let dove_pkg = build_platinum_dove_ebon_hawk_package();
    let mut obstacles = Vec::with_capacity(12);

    let room_bounds = |id: &str| -> ([f32; 3], [f32; 3]) {
        dove_pkg
            .rooms
            .iter()
            .find(|r| r.room_id == id)
            .map(|r| (r.position, r.bounds_half_extents))
            .unwrap_or(([0.0, 0.0, 0.0], [7.5, 4.2, 7.5]))
    };

    // 1. Main Hold <-> Boarding Airlock south Titanium doorway jambs (z = +7.5 m).
    let (hold_pos, hold_ext) = room_bounds("main_hold");
    let south_bulkhead_z = hold_pos[2] + hold_ext[2];
    let north_bulkhead_z = hold_pos[2] - hold_ext[2];
    for &sign in &[1.0_f32, -1.0_f32] {
        obstacles.push(SiskoObstacle {
            center: Vec3::new(sign * 3.2, 1.4, south_bulkhead_z),
            normal: Vec3::NEG_Z,
            face_radius: 2.0,
            thickness: 0.65,
            material: SiskoSurfaceMaterial::Metal,
        });
    }

    // 2. Main Hold <-> Bow Security Corridor north Titanium doorway jambs (z = -7.5 m).
    let (bow_pos, bow_ext) = room_bounds("bow_security_corridor");
    for &sign in &[1.0_f32, -1.0_f32] {
        obstacles.push(SiskoObstacle {
            center: Vec3::new(bow_pos[0] + sign * (bow_ext[0] + 0.4), 1.4, north_bulkhead_z),
            normal: Vec3::Z,
            face_radius: 1.8,
            thickness: 0.65,
            material: SiskoSurfaceMaterial::Metal,
        });
    }

    // 3. Port & Starboard ring corridor inner Steel cabin bulkheads (x = ±7.5 m).
    for (room_id, normal) in [
        ("port_corridor", Vec3::X),
        ("starboard_corridor", Vec3::NEG_X),
    ] {
        let (pos, ext) = room_bounds(room_id);
        let wall_x = if pos[0] < 0.0 {
            -hold_ext[0]
        } else {
            hold_ext[0]
        };
        obstacles.push(SiskoObstacle {
            center: Vec3::new(wall_x, 1.5, pos[2] - ext[2] * 0.35),
            normal,
            face_radius: 2.6,
            thickness: 0.55,
            material: SiskoSurfaceMaterial::Metal,
        });
    }

    // 4. Engine Hyperdrive Room stern Titanium blast bulkheads (z = +15.5 m, flanking doorway).
    let (eng_pos, eng_ext) = room_bounds("engine_hyperdrive_room");
    let eng_bulkhead_z = eng_pos[2] - eng_ext[2];
    for &sign in &[1.0_f32, -1.0_f32] {
        obstacles.push(SiskoObstacle {
            center: Vec3::new(sign * 3.6, 1.6, eng_bulkhead_z),
            normal: Vec3::NEG_Z,
            face_radius: 2.2,
            thickness: 0.85,
            material: SiskoSurfaceMaterial::Metal,
        });
    }

    // 5. Medical Bay & Starboard Lounge Workbench transverse Steel cabin bulkheads.
    for room_id in ["medical_bay", "starboard_lounge_workbench"] {
        let (pos, ext) = room_bounds(room_id);
        obstacles.push(SiskoObstacle {
            center: Vec3::new(pos[0], 1.5, pos[2] + ext[2]),
            normal: Vec3::Z,
            face_radius: 2.4,
            thickness: 0.55,
            material: SiskoSurfaceMaterial::Metal,
        });
    }

    // 6. Outer armored Titanium hull ribs bounding Port Dormitory & Cargo Hold.
    for (room_id, normal) in [("port_dormitory", Vec3::X), ("cargo_hold", Vec3::NEG_X)] {
        let (pos, ext) = room_bounds(room_id);
        let hull_x = if pos[0] < 0.0 {
            pos[0] - ext[0]
        } else {
            pos[0] + ext[0]
        };
        obstacles.push(SiskoObstacle {
            center: Vec3::new(hull_x, 1.6, pos[2]),
            normal,
            face_radius: 3.5,
            thickness: 0.90,
            material: SiskoSurfaceMaterial::Metal,
        });
    }

    obstacles
}

/// Live bulkhead cover proof receipt emitted during `--playthrough` and unit tests.
#[derive(Debug)]
struct BulkheadCoverProof {
    obstacle_count: usize,
    blocked_target_hits: usize,
    blocked_metal_stops: usize,
    doorway_target_hits: usize,
    initial_hp: i32,
    hp_after_blocked_shot: i32,
    final_hp: i32,
    claimed_gate_hits: usize,
}

fn run_bulkhead_cover_and_doorway_proof(
    game: &mut StarlightGameState,
    target_actor_id: &str,
    bulkhead_obstacles: &[SiskoObstacle],
) -> Result<BulkheadCoverProof, Box<dyn std::error::Error>> {
    let mut ballistics = StarlightBallisticCombatBridge::new();
    let initial_hp = game
        .combat
        .rtwp
        .combatants
        .get(target_actor_id)
        .ok_or_else(|| format!("missing `{target_actor_id}` combatant"))?
        .hp;
    if initial_hp <= 0 {
        return Err(format!(
            "bulkhead cover proof requires a living combatant (`{target_actor_id}` has hp={initial_hp})"
        )
        .into());
    }

    // 1. Cover Proof: target sits behind Starboard Titanium Bulkhead (z = +7.5 m, x = +3.2 m).
    //    Shot fired straight into the titanium bulkhead must stop with 0 target hits!
    ballistics.upsert_spatial_proxy(CombatantSpatialProxy {
        actor_id: target_actor_id.to_string(),
        center: Vec3::new(3.2, 1.2, 11.0),
        radius: 0.55,
        hit_zone: SiskoHitZone::Torso,
        surface: SiskoSurfaceMaterial::Flesh,
    })?;
    ballistics.fire_weapon(
        "jem",
        StarlightWeaponPreset::PulseAmp,
        Vec3::new(3.2, 1.2, 2.0),
        Vec3::Z,
    )?;
    let mut blocked_target_hits = 0usize;
    let mut blocked_metal_stops = 0usize;
    for _ in 0..40 {
        let step = ballistics.step_fixed_120hz(game, bulkhead_obstacles)?;
        blocked_target_hits += step.applied_hits.len();
        blocked_metal_stops += step
            .surface_events
            .iter()
            .filter(|ev| {
                matches!(
                    ev,
                    SiskoSurfaceEvent::Stopped {
                        material: SiskoSurfaceMaterial::Metal,
                        ..
                    }
                )
            })
            .count();
        if blocked_metal_stops > 0 && ballistics.world().active_projectiles().is_empty() {
            break;
        }
    }
    let hp_after_blocked_shot = game
        .combat
        .rtwp
        .combatants
        .get(target_actor_id)
        .ok_or_else(|| format!("missing `{target_actor_id}` combatant"))?
        .hp;
    if blocked_target_hits != 0 || hp_after_blocked_shot != initial_hp || blocked_metal_stops == 0 {
        return Err(format!(
            "bulkhead cover proof failed: blocked_hits={blocked_target_hits}, metal_stops={blocked_metal_stops}, hp {initial_hp} -> {hp_after_blocked_shot}"
        )
        .into());
    }

    // 2. Open Doorway Sightline Proof: target steps into the central doorway corridor (x = 0.0).
    //    PulseAmp + ThrownResonanceBlade thread cleanly through the doorway and deliver via SiskoHitDeliveryGate!
    ballistics.upsert_spatial_proxy(CombatantSpatialProxy {
        actor_id: target_actor_id.to_string(),
        center: Vec3::new(0.0, 1.2, 11.0),
        radius: 0.55,
        hit_zone: SiskoHitZone::Torso,
        surface: SiskoSurfaceMaterial::Flesh,
    })?;
    let mut doorway_target_hits = 0usize;
    ballistics.fire_weapon(
        "jem",
        StarlightWeaponPreset::PulseAmp,
        Vec3::new(0.0, 1.2, 0.0),
        Vec3::Z,
    )?;
    for _ in 0..40 {
        let step = ballistics.step_fixed_120hz(game, bulkhead_obstacles)?;
        if !step.applied_hits.is_empty() {
            doorway_target_hits += step.applied_hits.len();
            break;
        }
    }
    ballistics.fire_weapon(
        "jem",
        StarlightWeaponPreset::ThrownResonanceBlade,
        Vec3::new(0.0, 1.35, 0.0),
        Vec3::Z,
    )?;
    for _ in 0..60 {
        let step = ballistics.step_fixed_120hz(game, bulkhead_obstacles)?;
        if !step.applied_hits.is_empty() {
            doorway_target_hits += step.applied_hits.len();
            break;
        }
    }
    let final_hp = game
        .combat
        .rtwp
        .combatants
        .get(target_actor_id)
        .ok_or_else(|| format!("missing `{target_actor_id}` combatant"))?
        .hp;
    let claimed_gate_hits = ballistics.delivery_gate().claimed_count();
    if doorway_target_hits < 2 || claimed_gate_hits < 2 || final_hp >= initial_hp {
        return Err(format!(
            "open doorway sightline proof failed: doorway_hits={doorway_target_hits}, gate={claimed_gate_hits}, hp {initial_hp} -> {final_hp}"
        )
        .into());
    }

    Ok(BulkheadCoverProof {
        obstacle_count: bulkhead_obstacles.len(),
        blocked_target_hits,
        blocked_metal_stops,
        doorway_target_hits,
        initial_hp,
        hp_after_blocked_shot,
        final_hp,
        claimed_gate_hits,
    })
}

fn run_quick_tour(game: &mut StarlightGameState) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Galactic Map ---");
    for p in &game.catalog.planets {
        println!(
            "  [T{}] {:<34} ({:<18}) {:>2} zones | water: {:<22} | relay: {}",
            p.tier,
            game.catalog.resolve(&p.name_id),
            p.kotor_parity,
            p.zones,
            p.water_biome,
            if p.has_echo_relay { "YES" } else { "-" },
        );
    }

    let earth_jump = jump_planet(&game.catalog, &mut game.dove, "earth")?;
    game.shift_vibe(55, 20);
    game.water
        .emit_cymatic_calming_pulse(Vec3::new(5.0, 0.0, -35.0), 1.3);
    game.water
        .trigger_voltekka_steam_flash(Vec3::new(0.0, 0.0, -20.0), Vec3::new(60.0, 0.0, -20.0));

    let waldaria_jump = jump_planet(&game.catalog, &mut game.dove, "waldaria")?;
    let mut dlg = build_waldaria_sasquatch_dialogue()?;
    let ranks = game.party_skills.composite_party_ranks();
    dlg.cast_vote("player1", "good_vibe_calm", &ranks)?;
    dlg.cast_vote("player2", "repair_drums", &ranks)?;
    let tally = dlg.resolve_votes(false)?;
    let winner_reply = tally
        .map(|t| t.winning_reply_id)
        .unwrap_or_else(|| "none".to_string());
    let speaker = dlg
        .current_entry()
        .map(|e| e.speaker_tag.as_str())
        .unwrap_or("none");
    game.recruit("bramble")?;
    let trained = game.grant_companion_influence("bramble", 65);
    game.water.break_waldaria_log_jam();
    game.collect_echo_relay("waldaria");

    game.combat.switch_mode(CombatPlayMode::EncoreShowdown);
    let beat = game.combat.register_encore_beat(8.0);

    let mut deck = EchoDeckMatch::new(2026, 150);
    while deck.winner.is_none() {
        deck.player_turn(None, false, deck.player_score >= 17);
    }

    game.collect_echo_relay("ahto_pacific");
    game.collect_echo_relay("helios_dust");
    refuel_dove(&mut game.dove, 20);
    let twist = jump_planet(&game.catalog, &mut game.dove, "obsidian_choir")?;

    println!("\n--- Sample Tour Receipt ---");
    println!(
        "  Jumps: {} -> {} -> {} -> {}",
        earth_jump.from, earth_jump.to, waldaria_jump.to, twist.to
    );
    println!(
        "  Vibe: {:?} ({:?}) | harmony={} grounded={}",
        vibe_polarity(game.alignment),
        vibe_archetype(game.alignment),
        game.alignment.harmony_ego,
        game.alignment.grounded_spectacle,
    );
    println!(
        "  Waldaria co-op vote winner: {winner_reply} (speaker: {speaker}) | Bramble trained: {trained}"
    );
    println!(
        "  Encore beat: perfect={} combo={} hype={} | Echo Deck winner: {:?}",
        beat.perfect, beat.combo, beat.hype_score, deck.winner
    );
    println!(
        "  Mid-game Oracle capture twist fired: {} -> landed at {}",
        twist.triggered_oracle_capture, twist.to
    );
    println!(
        "  Blade mods total: +{} ATK / +{} DMG / +{} AC",
        game.hero_blade.totals().attack_bonus,
        game.hero_blade.totals().damage_bonus,
        game.hero_blade.totals().defense_ac_bonus,
    );
    println!("  Save digest: {}", game.summary().digest_hex);
    Ok(())
}

/// Executes the LIVE integrated KOTOR 3 vertical-to-finale playthrough across all 17 worlds,
/// 12-room Platinum Dove interior, Genny/Instinct rig stack, Harmonix audio + acoustics,
/// Sisko 120 Hz ballistics, Racing League, Echo Deck Championship, and SaveLedger v3 round-trip.
fn run_integrated_playthrough(
    mode: DisplayNameMode,
) -> Result<PlaythroughSnapshot, Box<dyn std::error::Error>> {
    println!("\n=== LIVE INTEGRATED KOTOR 3 VERTICAL-TO-FINALE PLAYTHROUGH ===");

    // 1. Validate 12-room Platinum Dove interior & procedural foreplay-polyamour shell
    let dove_pkg = build_platinum_dove_ebon_hawk_package();
    dove_pkg.validate()?;
    let dove_bfs = dove_pkg.visible_rooms("main_hold", dove_pkg.rooms.len())?;
    let dove_geo = build_platinum_dove_procedural_geometry();
    if dove_pkg.rooms.len() != 12 || dove_bfs.len() != 12 || !dove_geo.report.is_manifold {
        return Err(format!(
            "Platinum Dove interior validation failed: rooms={} bfs={} manifold={}",
            dove_pkg.rooms.len(),
            dove_bfs.len(),
            dove_geo.report.is_manifold
        )
        .into());
    }
    println!(
        "  [1/9] Platinum Dove Interior: {}/12 rooms BFS-connected | Polyamour shell: {} parts, {} tris, manifold={}",
        dove_bfs.len(),
        dove_geo.report.part_count,
        dove_geo.report.triangle_count,
        dove_geo.report.is_manifold
    );

    // 2. Validate 17/17 worlds procedural cookers (flagship + Tier-2/3/4 + vertical slice)
    let galaxy_index = all_17_galaxy_planet_scenes();
    let flagship_cooks = cook_all_flagship_worlds()?;
    let tier2_cooks = cook_all_tier2_worlds()?;
    let total_cooked_rooms: usize = flagship_cooks
        .iter()
        .chain(tier2_cooks.iter())
        .map(|c| c.area_package.rooms.len())
        .sum();
    let total_cooked_walk_tris: usize = flagship_cooks
        .iter()
        .chain(tier2_cooks.iter())
        .map(|c| c.area_package.walkmesh.len())
        .sum();
    println!(
        "  [2/9] 17-World Procedural Stack: {} registry worlds | {} flagship + {} tier2-4 cooked ({} rooms, {} walkmesh tris)",
        galaxy_index.len(),
        flagship_cooks.len(),
        tier2_cooks.len(),
        total_cooked_rooms,
        total_cooked_walk_tris
    );

    // 3. Validate Genny/Persona Roster + SharedAnimRuntime (< 2mm 2-hand IK + ARKit-52 lip-sync)
    let roster = StarlightCharacterRoster::canonical();
    roster.validate()?;
    let dove_ext = StarlightCharacterRoster::platinum_dove_exterior();
    let mut anim_rigs = StarlightAnimRigSet::canonical()?;
    let mut max_ik_err_m = 0.0_f32;
    let mut jem_lipsync_active = false;
    for actor in ["jem", "bramble", "mutan", "dobrai_boss"] {
        for &(state, ticks) in &[
            (AnimActionState::Run, 12usize),
            (AnimActionState::TwoHandLance, 18usize),
            (AnimActionState::PlayInstrument, 18usize),
            (AnimActionState::CinematicTalk, 18usize),
        ] {
            let mut last = None;
            for _ in 0..ticks {
                last = Some(anim_rigs.step_actor_action(actor, state, STARLIGHT_BALLISTIC_DT)?);
            }
            let out = last.ok_or("animation step produced no output")?;
            if matches!(
                state,
                AnimActionState::TwoHandLance | AnimActionState::PlayInstrument
            ) {
                let constraint = anim_rigs
                    .controller(actor)
                    .and_then(|c| c.last_ik_constraint)
                    .ok_or("missing two-hand IK constraint")?;
                let (l_err, r_err) = anim_rigs.measure_two_hand_ik_error_m(actor, &out, &constraint)?;
                max_ik_err_m = max_ik_err_m.max(l_err).max(r_err);
                if l_err >= 0.002 || r_err >= 0.002 {
                    return Err(format!(
                        "2-hand IK error exceeded 2 mm on `{actor}` ({state:?}): L={l_err:.5}m R={r_err:.5}m"
                    )
                    .into());
                }
            }
            if actor == "jem" && state == AnimActionState::CinematicTalk {
                let weights = out
                    .facial_weights
                    .ok_or("Star Light missing ARKit-52 facial weights in CinematicTalk")?;
                jem_lipsync_active = has_active_arkit52_lipsync(&weights);
            }
        }
    }
    if !jem_lipsync_active {
        return Err("Star Light ARKit-52 dialogue lip-sync was inactive".into());
    }
    println!(
        "  [3/9] Genny Roster + SharedAnimRuntime: {}/15 actors ({} Genny @ {} Meshy cr) | Dove hull={} | max 2-hand IK={:.3} mm | ARKit-52={}",
        roster.actors().len(),
        roster.human_leads().count(),
        roster.total_human_meshy_credits(),
        dove_ext.res_path,
        max_ik_err_m * 1_000.0,
        jem_lipsync_active
    );

    // 4. Live 5-Act StarlightCampaign across all 17 worlds + 14 companions
    let mut game = StarlightGameState::new(mode, 0x5741_524c_4947_4854)?;
    let mut camp = StarlightCampaign::new(&game.catalog)?;
    let res = PlanetMoralResolution::GoodVibeSaved;

    // Act 0: Station Zero -> Orbital Ring -> Earth Star-Blade
    camp.complete_act0_station_zero_escape(&mut game)?;
    let (comps, circuits) = camp.breakdown_workbench_junk(&game, "broken_static_amp")?;

    refuel_and_travel(&mut camp, &mut game, "orbital_ring")?;
    camp.recruit_companion(&mut game, "andro")?;
    camp.complete_act0_orbital_ring(&mut game, res)?;

    refuel_and_travel(&mut camp, &mut game, "earth")?;
    for earth_comp in ["kimber", "aja", "shana", "rio"] {
        camp.recruit_companion(&mut game, earth_comp)?;
    }
    camp.complete_act0_earth_star_blade(&mut game, res)?;

    // 5. Live Harmonix 960-PPQ Concert Conductor + Portal Acoustic World on Earth Coastal Pier & Platinum Dove
    game.combat.switch_mode(CombatPlayMode::EncoreShowdown);
    let mut conductor = StarlightConcertConductor::coastal_pier_benefit(0.0)?;
    let scheduled_stinger = conductor.schedule_stinger(StarlightStingerKind::VoltekkaChargeRelease);
    let mut beat_hits = 0usize;
    for beat_idx in 0..6u32 {
        let chart_ms = 500.0 * f64::from(beat_idx + 1);
        let outcome = conductor.judge_and_dispatch_beat(
            chart_ms + 3.5,
            chart_ms,
            &mut game.combat,
            Some((&mut game.water, Vec3::new(0.0, 0.2, -14.0))),
        );
        if outcome.judgment.is_hit() {
            beat_hits += 1;
        }
    }
    let fired_stingers = conductor.advance_seconds(2.5);
    let mut dove_acoustics = StarlightAcousticWorld::platinum_dove();
    let hold_acoustics = dove_acoustics.evaluate(Vec3::new(0.0, 1.5, 0.0));
    dove_acoustics.set_platinum_dove_airlock_openness(1.0);
    let exterior_acoustics = dove_acoustics.evaluate(Vec3::new(-25.0, 1.5, 11.5));
    println!(
        "  [4/9] Harmonix 960-PPQ + Acoustics: {beat_hits}/6 concert beats | stems={}/5 | stinger {:?} fired={} | Dove hold LPF={:.0} Hz -> open-air={}",
        conductor.stem_state().active_layer_count(),
        scheduled_stinger.kind,
        !fired_stingers.is_empty(),
        hold_acoustics.exterior_lpf_hz,
        StarlightAcousticWorld::is_open_air(exterior_acoustics)
    );

    // 6. Live Sisko 120 Hz Ballistic Combat Bridge with real Platinum Dove Titanium/Steel Bulkheads
    let bulkhead_obstacles = build_dove_bulkhead_obstacles();
    let cover_proof = run_bulkhead_cover_and_doorway_proof(
        &mut game,
        "syndicate_trooper_02",
        &bulkhead_obstacles,
    )?;
    println!(
        "  [5/9] Sisko 120 Hz Ballistics ({} Titanium/Steel bulkheads): bulkhead cover blocked ({} hits, {} Metal stops, HP {} -> {}) | open doorway sightline delivered {}/{} hits via SiskoHitDeliveryGate (HP {} -> {}) | workbench salvage=+{comps}c/+{circuits}s",
        cover_proof.obstacle_count,
        cover_proof.blocked_target_hits,
        cover_proof.blocked_metal_stops,
        cover_proof.initial_hp,
        cover_proof.hp_after_blocked_shot,
        cover_proof.doorway_target_hits,
        cover_proof.claimed_gate_hits,
        cover_proof.hp_after_blocked_shot,
        cover_proof.final_hp,
    );

    // 6b. Live 2-Peer UDP Loopback Co-Op Session + Networked Dialogue Vote Proof
    let coop_receipt = run_loopback_coop_session_verified()?;
    if coop_receipt.peers_connected != 2
        || coop_receipt.frames_synced < 12
        || coop_receipt.dialogue_votes_resolved < 1
    {
        return Err(format!("live 2-peer UDP co-op verification failed: {coop_receipt:?}").into());
    }
    println!(
        "  [6/9] Live 2-Peer UDP Co-Op: invite={} | peers={} | synced_frames={} | dialogue_votes_resolved={} (winning_choice={})",
        coop_receipt.invite_code,
        coop_receipt.peers_connected,
        coop_receipt.frames_synced,
        coop_receipt.dialogue_votes_resolved,
        coop_receipt.winning_choice_index,
    );

    // Act I: Side worlds + Racing League + Echo Deck Championship + 3 Echo Relays
    refuel_and_travel(&mut camp, &mut game, "neon_angeles")?;
    for rival in ["pizzazz", "roxy", "stormer"] {
        camp.recruit_companion(&mut game, rival)?;
    }
    camp.complete_optional_side_world(&mut game, "neon_angeles", res)?;

    let race_input = RaceControlInput {
        throttle: 1.0,
        line_skill: 0.95,
        boost_aggression: 0.90,
        upgrade_tier: 3,
    };
    let race_neon = camp.racing.run_time_trial(
        RaceTrackId::NeonAngelesHighway,
        race_input,
        &game.water,
        &mut camp.ledger,
        &mut game.royalties,
    )?;

    // Echo Deck Championship sweep across all 3 champions
    let mut echo_wins = 0usize;
    for &champ in &EchoChampionId::ALL {
        let mut won = false;
        for attempt in 0..24_u64 {
            let series = camp.echo_tournament.play_series_auto(
                champ,
                champ.base_seed() + attempt * 31,
                &mut camp.ledger,
                &mut game.royalties,
            )?;
            if series.winner == EchoWinner::Player {
                won = true;
                echo_wins += 1;
                break;
            }
        }
        if !won {
            return Err(format!("failed to win Echo Deck series against {champ:?}").into());
        }
    }

    // Echo Relay #1: Ahto Pacific + Hydro-Board Racing with Harmonic Cymatics pulse
    refuel_and_travel(&mut camp, &mut game, "ahto_pacific")?;
    game.water.emit_cymatic_calming_pulse(Vec3::ZERO, 1.5);
    let race_ahto = camp.racing.run_time_trial(
        RaceTrackId::AhtoPacificWaves,
        race_input,
        &game.water,
        &mut camp.ledger,
        &mut game.royalties,
    )?;
    camp.complete_echo_relay_world(&mut game, "ahto_pacific", res)?;

    // Remaining Act I optional side worlds
    for side in ["shadow_arcade", "mutan_foundry", "duel_spire"] {
        refuel_and_travel(&mut camp, &mut game, side)?;
        camp.complete_optional_side_world(&mut game, side, res)?;
    }

    // Echo Relay #2: Helios Dust + Canyon Skimmer Grand Prix Sweep
    refuel_and_travel(&mut camp, &mut game, "helios_dust")?;
    camp.recruit_companion(&mut game, "static9")?;
    let race_helios = camp.racing.run_time_trial(
        RaceTrackId::HeliosDustCanyon,
        race_input,
        &game.water,
        &mut camp.ledger,
        &mut game.royalties,
    )?;
    camp.complete_echo_relay_world(&mut game, "helios_dust", res)?;

    // Echo Relay #3: Waldaria + recruit & train Bramble + break Slaver Log-Jam
    refuel_and_travel(&mut camp, &mut game, "waldaria")?;
    camp.recruit_companion(&mut game, "bramble")?;
    game.water.break_waldaria_log_jam();
    for _ in 0..120 {
        game.step_120hz();
    }
    camp.complete_echo_relay_world(&mut game, "waldaria", res)?;

    // Grant influence & train/upgrade companions across all 14 roster members
    let all_companion_ids: Vec<String> = camp.companion_arcs.keys().cloned().collect();
    for comp_id in &all_companion_ids {
        camp.grant_influence_idempotent(&mut game, comp_id, 65, "playthrough_bond")?;
        camp.train_or_upgrade_companion(&mut game, comp_id)?;
    }

    println!(
        "  [7/9] Racing League & Echo Deck: Racing Grand Champ={} (Neon {:.2}s / Ahto {:.2}s / Helios {:.2}s) | Echo Deck Grand Champ={} ({echo_wins}/3, {} rare cards)",
        camp.racing.is_grand_champion(),
        race_neon.finish_time_secs,
        race_ahto.finish_time_secs,
        race_helios.finish_time_secs,
        camp.echo_tournament.is_grand_champion(),
        camp.echo_tournament.unlocked_rare_cards.len()
    );

    // Act II: Mid-Game Twist (Waldarian Oracle Dreadnought Capture -> Escape -> Relay #4)
    let capture = refuel_and_travel(&mut camp, &mut game, "obsidian_choir")?;
    if !capture.triggered_oracle_capture || capture.to != "oracle_dread" {
        return Err("expected Waldarian Oracle Dreadnought capture twist after 3 Echo Relays".into());
    }
    camp.resolve_oracle_dreadnought_escape(&mut game, OracleRescuer::BrambleSasquatch, res)?;

    refuel_and_travel(&mut camp, &mut game, "obsidian_choir")?;
    camp.complete_echo_relay_world(&mut game, "obsidian_choir", res)?;

    // Act II-B: Disjoint Two-Front War (`gabor_ridge` + `citadel_city`) & `mainframe` Prestige
    camp.assign_two_front_squads(
        &game,
        vec!["bramble".into(), "mutan".into(), "rio".into()],
        vec!["jem".into(), "kimber".into(), "andro".into()],
    )?;
    refuel_and_travel(&mut camp, &mut game, "gabor_ridge")?;
    camp.resolve_gabor_ridge_front(&mut game, res)?;
    refuel_and_travel(&mut camp, &mut game, "citadel_city")?;
    camp.resolve_citadel_city_front(&mut game, res)?;

    refuel_and_travel(&mut camp, &mut game, "mainframe")?;
    let prestige_stats = camp.awaken_vibe_prestige_in_mainframe(&mut game, VibePrestigeClass::StarlightIcon)?;

    // Act III: Coral Crown low-tide salvage -> Shattered Echo Triple-Arena -> Sanno Falls Epilogue
    refuel_and_travel(&mut camp, &mut game, "coral_crown")?;
    game.water.coral_crown_tide = 0.20;
    camp.complete_coral_crown_crash(&mut game, res)?;

    refuel_and_travel(&mut camp, &mut game, "shattered_echo")?;
    let mut finale_conductor = StarlightConcertConductor::shattered_echo_finale(0.0)?;
    let finale_beat = finale_conductor.judge_and_dispatch_beat(
        502.0,
        500.0,
        &mut game.combat,
        None,
    );
    if !finale_beat.judgment.is_hit() {
        return Err("Shattered Echo finale beat failed to register a hit".into());
    }
    let mut ending = None;
    for stage in TripleArenaStage::ALL {
        ending = camp.complete_shattered_echo_arena(&mut game, stage)?;
    }
    let ending = ending.ok_or("Shattered Echo Triple-Arena did not yield a CampaignEnding")?;

    refuel_and_travel(&mut camp, &mut game, "earth")?;
    let epilogue_ending = camp.complete_sanno_falls_epilogue(&mut game)?;
    if epilogue_ending != ending {
        return Err("Sanno Falls epilogue ending mismatch".into());
    }

    println!(
        "  [8/9] 5-Act Campaign Finale: {}/17 worlds visited | {}/14 companions trained | Prestige={:?} | Vibe={:?}/{:?} | Ending=\"{}\"",
        game.dove.visited_planets.len(),
        game.trained_star_knights.len(),
        prestige_stats.class,
        vibe_polarity(game.alignment),
        vibe_archetype(game.alignment),
        ending.title(),
    );

    // 8. StarlightSaveV3 lossless save/reload integrity round-trip
    let save = StarlightSaveV3::capture(&game, &camp)?;
    let save_json = save.to_json_verified()?;
    let loaded = StarlightSaveV3::from_json_verified(&save_json)?;
    let (restored_game, restored_camp) = loaded.restore(77)?;
    if restored_game.digest_fnv1a64() != game.digest_fnv1a64() || restored_camp.ending != camp.ending {
        return Err("StarlightSaveV3 round-trip digest/ending mismatch".into());
    }
    println!(
        "  [9/9] StarlightSaveV3 Round-Trip: {} bytes verified FNV-1a={:016x} | restored ending={:?} | royalties={}",
        save_json.len(),
        restored_game.digest_fnv1a64(),
        restored_camp.ending,
        restored_game.royalties,
    );

    Ok(PlaythroughSnapshot {
        game,
        campaign: camp,
        ending,
    })
}

#[derive(Clone, Copy, Debug)]
struct LatencyStats {
    min_ns: u128,
    p50_ns: u128,
    p99_ns: u128,
    total_secs: f64,
}

fn summarize_latencies(mut samples_ns: Vec<u128>, total: Duration) -> LatencyStats {
    samples_ns.sort_unstable();
    let len = samples_ns.len().max(1);
    let min_ns = samples_ns.first().copied().unwrap_or(0);
    let p50_ns = samples_ns[len / 2];
    let p99_idx = ((len.saturating_mul(99)) / 100).min(len - 1);
    let p99_ns = samples_ns[p99_idx];
    LatencyStats {
        min_ns,
        p50_ns,
        p99_ns,
        total_secs: total.as_secs_f64().max(1e-9),
    }
}

/// Runs the complete 7-benchmark anti-theater suite (`BENCH-A`..`BENCH-G`) with warmup,
/// `std::hint::black_box`, and `min/p50/p99` latency enforcement:
/// - `BENCH-A`: Integrated 120 Hz step (with real Platinum Dove Titanium/Steel bulkheads)
/// - `BENCH-B`: Full 17-world procedural cook (+ 4 vertical-slice `IrScene` exports)
/// - `BENCH-C`: `StarlightSaveV3` capture -> verify JSON -> parse -> restore round-trip
/// - `BENCH-D`: 15-actor `SharedAnimRuntime` + decoded CC0 `.fipack` step (`< 2 ms` gate)
/// - `BENCH-E`: 100-projectile Sisko + bulkhead obstacles 120 Hz tick (`< 0.5 ms` gate)
/// - `BENCH-F`: 48 kHz CPAL Harmonix 480-frame DSP callback (`< 10 ms` gate)
/// - `BENCH-G`: `.fpcache` warm reload on `assets/ships/platinum_dove_exterior.glb` (`< 50 ms` gate)
fn run_anti_theater_benchmarks(
    mode: DisplayNameMode,
    step_iters: u64,
    snapshot: Option<&PlaythroughSnapshot>,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== ANTI-THEATER 7-BENCHMARK SUITE (std::hint::black_box, warmup + min/p50/p99) ===");

    let bulkhead_obstacles = build_dove_bulkhead_obstacles();

    // --- BENCH-A: Integrated 120 Hz Step (Game + Water + Sisko w/ Bulkheads + Harmonix + Acoustics + SharedAnimRuntime) ---
    let mut game = StarlightGameState::new(mode, 0xB34C_4001)?;
    game.water.emit_cymatic_calming_pulse(Vec3::new(0.0, 0.2, -14.0), 1.4);
    game.water.break_waldaria_log_jam();

    let mut ballistics = StarlightBallisticCombatBridge::new();
    ballistics.upsert_spatial_proxy(CombatantSpatialProxy {
        actor_id: "red_soldier_01".to_string(),
        center: Vec3::new(0.0, 1.2, 24.0),
        radius: 0.55,
        hit_zone: SiskoHitZone::Torso,
        surface: SiskoSurfaceMaterial::Flesh,
    })?;
    let mut conductor = StarlightConcertConductor::coastal_pier_benefit(0.0)?;
    let acoustics = StarlightAcousticWorld::platinum_dove();
    let mut anim_rigs = StarlightAnimRigSet::canonical()?;

    let warmup_steps = (step_iters / 10).clamp(100, 1_000);
    let mut sink: u64 = 0;

    let mut run_one_integrated_step = |i: u64| -> Result<u64, Box<dyn std::error::Error>> {
        let idx = black_box(i);
        game.step_120hz();
        if idx % 120 == 0 {
            // Keep Sisko ballistic simulation actively stepping live projectiles against real bulkheads.
            ballistics.fire_weapon(
                "jem",
                StarlightWeaponPreset::PulseAmp,
                Vec3::new(0.0, 1.2, 0.0),
                Vec3::new(0.15, 0.0, 1.0).normalize(),
            )?;
        }
        let sisko_rep = ballistics.step_fixed_120hz(&mut game, black_box(&bulkhead_obstacles))?;
        let stingers = conductor.advance_seconds(f64::from(SIM_DT));
        let listener_pos = Vec3::new(((idx % 40) as f32 - 20.0) * 0.25, 1.5, 0.0);
        let acoustic_eval = acoustics.evaluate(black_box(listener_pos));
        let anim_state = match (idx / 60) % 4 {
            0 => AnimActionState::Run,
            1 => AnimActionState::TwoHandLance,
            2 => AnimActionState::PlayInstrument,
            _ => AnimActionState::CinematicTalk,
        };
        let anim_out = anim_rigs.step_actor_action("jem", anim_state, SIM_DT)?;
        let bone_bits = anim_out
            .canonical_local_pose
            .joints
            .first()
            .map(|j| j.translation.y.to_bits() as u64)
            .unwrap_or(0);
        Ok(sisko_rep
            .tick
            .wrapping_add(stingers.len() as u64)
            .wrapping_add(acoustic_eval.exterior_lpf_hz.to_bits() as u64)
            .wrapping_add(bone_bits)
            .wrapping_add(game.vibe_energy.to_bits() as u64))
    };

    for i in 0..warmup_steps {
        sink ^= black_box(run_one_integrated_step(i)?);
    }

    let mut step_samples = Vec::with_capacity(step_iters as usize);
    let total_start = Instant::now();
    for i in 0..step_iters {
        let t0 = Instant::now();
        let val = run_one_integrated_step(i + warmup_steps)?;
        let dt = t0.elapsed().as_nanos();
        sink = sink.wrapping_add(black_box(val));
        step_samples.push(dt);
    }
    let total_step_dur = total_start.elapsed();
    let step_stats = summarize_latencies(step_samples, total_step_dur);
    let tps = step_iters as f64 / step_stats.total_secs;
    println!(
        "  [BENCH-A] Integrated 120 Hz Step ({step_iters} iters, {warmup_steps} warmup): {:.0} ticks/sec | min={:.2} us | p50={:.2} us | p99={:.2} us | digest={:016x} | sink={:016x}",
        tps,
        step_stats.min_ns as f64 / 1_000.0,
        step_stats.p50_ns as f64 / 1_000.0,
        step_stats.p99_ns as f64 / 1_000.0,
        game.digest_fnv1a64(),
        black_box(sink),
    );

    // --- (b) 17-World Procedural Cook (+ 4 Vertical Slice IrScene Exports) ---
    let cook_warmup = 1usize;
    let cook_iters = 5usize;
    let mut cook_sink: usize = 0;

    let run_17_world_cook = || -> Result<usize, Box<dyn std::error::Error>> {
        let zones = build_all_vertical_slice_zones();
        let mut ir_nodes = 0usize;
        for z in &zones {
            let ir = export_playable_ir_scene(&z.package)?;
            ir_nodes += ir.nodes.len();
        }
        let flagship = cook_all_flagship_worlds()?;
        let tier2 = cook_all_tier2_worlds()?;
        let walk_tris: usize = flagship
            .iter()
            .chain(tier2.iter())
            .map(|c| c.area_package.walkmesh.len())
            .sum();
        Ok(ir_nodes + walk_tris + flagship.len() + tier2.len())
    };

    for _ in 0..cook_warmup {
        cook_sink ^= black_box(run_17_world_cook()?);
    }
    let mut cook_samples = Vec::with_capacity(cook_iters);
    let cook_total_start = Instant::now();
    for _ in 0..cook_iters {
        let t0 = Instant::now();
        let count = run_17_world_cook()?;
        let dt = t0.elapsed().as_nanos();
        cook_sink = cook_sink.wrapping_add(black_box(count));
        cook_samples.push(dt);
    }
    let cook_stats = summarize_latencies(cook_samples, cook_total_start.elapsed());
    println!(
        "  [BENCH-B] 17-World Procedural Cook ({cook_iters} iters, {cook_warmup} warmup): min={:.2} ms | p50={:.2} ms | p99={:.2} ms | total={:.2} ms | sink={}",
        cook_stats.min_ns as f64 / 1_000_000.0,
        cook_stats.p50_ns as f64 / 1_000_000.0,
        cook_stats.p99_ns as f64 / 1_000_000.0,
        cook_stats.total_secs * 1_000.0,
        black_box(cook_sink),
    );

    // --- (c) StarlightSaveV3 Round-Trip (Capture -> Verified JSON -> Parse -> Restore) ---
    let owned_fallback;
    let (save_game, save_camp): (&StarlightGameState, &StarlightCampaign) = match snapshot {
        Some(snap) => (&snap.game, &snap.campaign),
        None => {
            let g = StarlightGameState::new(mode, 0x5A7E_0003)?;
            let c = StarlightCampaign::new(&g.catalog)?;
            owned_fallback = (g, c);
            (&owned_fallback.0, &owned_fallback.1)
        }
    };

    let save_warmup = 20usize;
    let save_iters = 200usize;
    let mut save_sink: u64 = 0;
    let mut last_json_bytes = 0usize;

    let run_save_roundtrip = || -> Result<(u64, usize), Box<dyn std::error::Error>> {
        let captured = StarlightSaveV3::capture(black_box(save_game), black_box(save_camp))?;
        let json = captured.to_json_verified()?;
        let bytes = json.len();
        let parsed = StarlightSaveV3::from_json_verified(black_box(&json))?;
        let (restored_g, restored_c) = parsed.restore(77)?;
        let hash = restored_g
            .digest_fnv1a64()
            .wrapping_add(restored_c.quests.completed_ids.len() as u64);
        Ok((hash, bytes))
    };

    for _ in 0..save_warmup {
        let (h, b) = run_save_roundtrip()?;
        save_sink ^= black_box(h);
        last_json_bytes = b;
    }
    let mut save_samples = Vec::with_capacity(save_iters);
    let save_total_start = Instant::now();
    for _ in 0..save_iters {
        let t0 = Instant::now();
        let (h, b) = run_save_roundtrip()?;
        let dt = t0.elapsed().as_nanos();
        save_sink = save_sink.wrapping_add(black_box(h));
        last_json_bytes = b;
        save_samples.push(dt);
    }
    let save_stats = summarize_latencies(save_samples, save_total_start.elapsed());
    println!(
        "  [BENCH-C] StarlightSaveV3 Round-Trip ({save_iters} iters, {save_warmup} warmup, {last_json_bytes} B JSON): min={:.2} us | p50={:.2} us | p99={:.2} us | sink={:016x}",
        save_stats.min_ns as f64 / 1_000.0,
        save_stats.p50_ns as f64 / 1_000.0,
        save_stats.p99_ns as f64 / 1_000.0,
        black_box(save_sink),
    );

    // --- BENCH-D: 15-Actor SharedAnimRuntime + Decoded CC0 FPCLIPS1 .fipack Step (< 2 ms gate) ---
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fipack_path = manifest_dir.join("assets/animations/starlight_core.fipack");
    let mut bench_d_rigs = StarlightAnimRigSet::canonical()?;
    let decoded_clip_count = if fipack_path.is_file() {
        let reports = bench_d_rigs.attach_fipack_to_all_actors(&fipack_path)?;
        if reports.len() != 15
            || !reports
                .iter()
                .all(|r| r.license_tier == InstinctPackLicenseTier::ShippableOpenLicense)
        {
            return Err("BENCH-D failed: starlight_core.fipack did not attach as CC0 open license to all 15 actors".into());
        }
        bench_d_rigs
            .controller("jem")
            .map(|c| c.runtime.clip_bank().len())
            .unwrap_or(0)
    } else {
        let bytes = build_starlight_core_fipack_bytes();
        let ids: Vec<String> = bench_d_rigs.actor_ids().into_iter().map(str::to_string).collect();
        for id in &ids {
            bench_d_rigs.inspect_and_attach_fipack_bytes(id, &bytes)?;
        }
        bench_d_rigs
            .controller("jem")
            .map(|c| c.runtime.clip_bank().len())
            .unwrap_or(0)
    };
    if decoded_clip_count < 8 {
        return Err(format!(
            "BENCH-D expected >= 8 decoded FPCLIPS1 clips in SharedAnimRuntime, got {decoded_clip_count}"
        )
        .into());
    }
    let actor_ids: Vec<String> = bench_d_rigs
        .actor_ids()
        .into_iter()
        .map(str::to_string)
        .collect();
    if actor_ids.len() != 15 {
        return Err(format!("BENCH-D expected 15 actors, got {}", actor_ids.len()).into());
    }

    let anim_warmup = 20usize;
    let anim_iters = 200usize;
    let mut anim_sink: u64 = 0;

    let mut run_15_actor_anim_step = |frame_idx: usize| -> Result<u64, Box<dyn std::error::Error>> {
        let f_idx = black_box(frame_idx);
        let mut acc: u64 = 0;
        for (actor_i, actor_id) in actor_ids.iter().enumerate() {
            let state = match (actor_i + f_idx / 30) % 4 {
                0 => AnimActionState::Run,
                1 => AnimActionState::TwoHandLance,
                2 => AnimActionState::PlayInstrument,
                _ => AnimActionState::CinematicTalk,
            };
            let out = bench_d_rigs.step_actor_action(actor_id, state, SIM_DT)?;
            let joint_bits = out
                .canonical_component_space
                .first()
                .map(|j| j.translation.y.to_bits() as u64)
                .unwrap_or(0);
            acc = acc.wrapping_add(joint_bits);
        }
        Ok(acc)
    };

    for i in 0..anim_warmup {
        anim_sink ^= black_box(run_15_actor_anim_step(i)?);
    }
    let mut anim_samples = Vec::with_capacity(anim_iters);
    let anim_total_start = Instant::now();
    for i in 0..anim_iters {
        let t0 = Instant::now();
        let val = run_15_actor_anim_step(i + anim_warmup)?;
        let dt = t0.elapsed().as_nanos();
        anim_sink = anim_sink.wrapping_add(black_box(val));
        anim_samples.push(dt);
    }
    let anim_stats = summarize_latencies(anim_samples, anim_total_start.elapsed());
    let anim_p99_ms = anim_stats.p99_ns as f64 / 1_000_000.0;
    println!(
        "  [BENCH-D] 15-Actor SharedAnimRuntime + CC0 FPCLIPS1 .fipack ({decoded_clip_count} clips, {anim_iters} iters, {anim_warmup} warmup): min={:.2} us | p50={:.2} us | p99={:.2} us ({:.3} ms, gate < 2.0 ms) | sink={:016x}",
        anim_stats.min_ns as f64 / 1_000.0,
        anim_stats.p50_ns as f64 / 1_000.0,
        anim_stats.p99_ns as f64 / 1_000.0,
        anim_p99_ms,
        black_box(anim_sink),
    );
    if anim_p99_ms >= 2.0 {
        return Err(format!("BENCH-D p99 {anim_p99_ms:.3} ms exceeded < 2.0 ms gate").into());
    }

    // --- BENCH-E: 100-Projectile Sisko + Bulkhead Obstacles 120 Hz Tick (< 0.5 ms gate) ---
    let mut bench_e_game = StarlightGameState::new(mode, 0xB34C_4E00)?;
    let mut bench_e_sisko = StarlightBallisticCombatBridge::new();
    bench_e_sisko.upsert_spatial_proxy(CombatantSpatialProxy {
        actor_id: "red_soldier_01".to_string(),
        center: Vec3::new(0.0, 1.2, 60.0),
        radius: 0.55,
        hit_zone: SiskoHitZone::Torso,
        surface: SiskoSurfaceMaterial::Flesh,
    })?;
    let mut spawn_seq: u64 = 0;
    let top_up_to_100 = |bridge: &mut StarlightBallisticCombatBridge,
                         seq: &mut u64|
     -> Result<(), Box<dyn std::error::Error>> {
        while bridge.world().active_projectiles().len() < 100 {
            let k = *seq;
            *seq = seq.wrapping_add(1);
            let angle = ((k % 36) as f32 - 18.0) * 0.08;
            let weapon = match k % 3 {
                0 => StarlightWeaponPreset::PulseAmp,
                1 => StarlightWeaponPreset::SonicPistol,
                _ => StarlightWeaponPreset::ThrownResonanceBlade,
            };
            let origin = Vec3::new((angle.sin() * 2.5).clamp(-4.0, 4.0), 1.3, -2.0);
            let dir = Vec3::new(angle.sin() * 0.45, 0.02, angle.cos()).normalize();
            bridge.fire_weapon("jem", weapon, origin, dir)?;
        }
        Ok(())
    };

    let sisko_warmup = 20usize;
    let sisko_iters = 200usize;
    let mut sisko_sink: u64 = 0;

    for _ in 0..sisko_warmup {
        top_up_to_100(&mut bench_e_sisko, &mut spawn_seq)?;
        let rep = bench_e_sisko
            .step_fixed_120hz(&mut bench_e_game, black_box(&bulkhead_obstacles))?;
        sisko_sink ^= black_box(
            rep.tick
                .wrapping_add(rep.surface_events.len() as u64)
                .wrapping_add(rep.raw_report.active_projectiles_after_step as u64),
        );
    }

    let mut sisko_samples = Vec::with_capacity(sisko_iters);
    let sisko_total_start = Instant::now();
    for _ in 0..sisko_iters {
        top_up_to_100(&mut bench_e_sisko, &mut spawn_seq)?;
        let t0 = Instant::now();
        let rep = bench_e_sisko
            .step_fixed_120hz(&mut bench_e_game, black_box(&bulkhead_obstacles))?;
        let dt = t0.elapsed().as_nanos();
        sisko_sink = sisko_sink.wrapping_add(black_box(
            rep.tick
                .wrapping_add(rep.surface_events.len() as u64)
                .wrapping_add(rep.raw_report.active_projectiles_after_step as u64),
        ));
        sisko_samples.push(dt);
    }
    let sisko_stats = summarize_latencies(sisko_samples, sisko_total_start.elapsed());
    let sisko_p99_ms = sisko_stats.p99_ns as f64 / 1_000_000.0;
    println!(
        "  [BENCH-E] 100-Projectile Sisko + {} Bulkheads 120 Hz Tick ({sisko_iters} iters, {sisko_warmup} warmup): min={:.2} us | p50={:.2} us | p99={:.2} us ({:.3} ms, gate < 0.5 ms) | sink={:016x}",
        bulkhead_obstacles.len(),
        sisko_stats.min_ns as f64 / 1_000.0,
        sisko_stats.p50_ns as f64 / 1_000.0,
        sisko_stats.p99_ns as f64 / 1_000.0,
        sisko_p99_ms,
        black_box(sisko_sink),
    );
    if sisko_p99_ms >= 0.5 {
        return Err(format!("BENCH-E p99 {sisko_p99_ms:.3} ms exceeded < 0.5 ms gate").into());
    }

    // --- BENCH-F: 48 kHz CPAL Harmonix 480-Frame DSP Callback (< 10 ms gate) ---
    let mut audio_engine = StarlightAudioEngine::new_virtual(
        ConcertSetPiece::CoastalPierBenefit,
        AcousticEnvironmentPreset::PlatinumDove,
    )?;
    audio_engine.sync_stems_from_conductor(0.85);
    audio_engine.update_listener_acoustics(Vec3::new(0.0, 1.5, 0.0), 0.1);
    audio_engine.trigger_sfx(StarlightSfxKind::VoltekkaCharge, -0.3, 0.9);
    audio_engine.trigger_sfx(StarlightSfxKind::SiskoBlasterShot, 0.4, 0.8);

    let audio_warmup = 20usize;
    let audio_iters = 200usize;
    let _ = black_box(audio_engine.bench_audio_callback_us(audio_warmup));

    let mut audio_samples = Vec::with_capacity(audio_iters);
    let mut audio_sink: f64 = 0.0;
    let mut last_rms_l = 0.0_f32;
    let mut last_rms_r = 0.0_f32;
    let audio_total_start = Instant::now();
    for i in 0..audio_iters {
        if i % 25 == 0 {
            audio_engine.trigger_sfx(StarlightSfxKind::SiskoBlasterShot, 0.25, 0.75);
        }
        let rep = black_box(audio_engine.bench_audio_callback_us(1));
        audio_samples.push((rep.avg_block_us * 1_000.0).round() as u128);
        audio_sink += f64::from(rep.rms_left + rep.rms_right);
        last_rms_l = rep.rms_left;
        last_rms_r = rep.rms_right;
    }
    let audio_stats = summarize_latencies(audio_samples, audio_total_start.elapsed());
    let audio_p99_ms = audio_stats.p99_ns as f64 / 1_000_000.0;
    println!(
        "  [BENCH-F] 48 kHz CPAL Harmonix 480-Frame DSP Callback ({audio_iters} blocks, {audio_warmup} warmup): min={:.2} us | p50={:.2} us | p99={:.2} us ({:.3} ms, gate < 10.0 ms) | rms=({:.3},{:.3}) | sink={:.3}",
        audio_stats.min_ns as f64 / 1_000.0,
        audio_stats.p50_ns as f64 / 1_000.0,
        audio_stats.p99_ns as f64 / 1_000.0,
        audio_p99_ms,
        last_rms_l,
        last_rms_r,
        black_box(audio_sink),
    );
    if audio_p99_ms >= 10.0 {
        return Err(format!("BENCH-F p99 {audio_p99_ms:.3} ms exceeded < 10.0 ms gate").into());
    }

    // --- BENCH-G: .fpcache Warm Reload on assets/ships/platinum_dove_exterior.glb (< 50 ms gate) ---
    let dove_glb = manifest_dir.join("assets/ships/platinum_dove_exterior.glb");
    if !dove_glb.is_file() {
        return Err(format!("BENCH-G missing asset: {}", dove_glb.display()).into());
    }
    let cache_path = std::env::temp_dir().join("starlight_kotor_bench_g_dove.fpcache");
    let cooked_cold = CookedMeshCache::cook_from_glb_path(&dove_glb, &cache_path)?;

    let cache_warmup = 2usize;
    let cache_iters = 20usize;
    let mut cache_sink: usize = 0;
    for _ in 0..cache_warmup {
        let warm = CookedMeshCache::load_fast(black_box(&cache_path))?;
        cache_sink ^= black_box(warm.positions.len() + warm.indices.len() + warm.albedo_rgba.len());
    }

    let mut cache_samples = Vec::with_capacity(cache_iters);
    let cache_total_start = Instant::now();
    for _ in 0..cache_iters {
        let t0 = Instant::now();
        let warm = CookedMeshCache::load_fast(black_box(&cache_path))?;
        let dt = t0.elapsed().as_nanos();
        cache_sink = cache_sink.wrapping_add(black_box(
            warm.positions.len() + warm.indices.len() + warm.albedo_rgba.len(),
        ));
        cache_samples.push(dt);
    }
    let _ = std::fs::remove_file(&cache_path);
    let cache_stats = summarize_latencies(cache_samples, cache_total_start.elapsed());
    let cache_p99_ms = cache_stats.p99_ns as f64 / 1_000_000.0;
    println!(
        "  [BENCH-G] .fpcache Warm Reload platinum_dove_exterior.glb ({} verts, {} tris, {}x{} RGBA8, {cache_iters} iters, {cache_warmup} warmup): min={:.2} ms | p50={:.2} ms | p99={:.2} ms (gate < 50.0 ms) | sink={}",
        cooked_cold.positions.len(),
        cooked_cold.indices.len() / 3,
        cooked_cold.albedo_width,
        cooked_cold.albedo_height,
        cache_stats.min_ns as f64 / 1_000_000.0,
        cache_stats.p50_ns as f64 / 1_000_000.0,
        cache_p99_ms,
        black_box(cache_sink),
    );
    if cache_p99_ms >= 50.0 {
        return Err(format!("BENCH-G p99 {cache_p99_ms:.2} ms exceeded < 50.0 ms gate").into());
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let mut game = StarlightGameState::new(args.mode, 0x5741_524c_4947_4854)?;

    println!(
        "=== {} ({:?}) — {} Worlds · {} Zones · {} Water Biomes ===",
        game.catalog.resolve("force_name"),
        args.mode,
        game.catalog.planets.len(),
        game.catalog.total_zones(),
        game.catalog.water_worlds().len(),
    );
    println!(
        "Home Ship: {} | Hero: {} | Bot: {} | Sasquatch: {} | Assassin Bot: {}",
        game.catalog.resolve("ship_home"),
        game.catalog.resolve("hero_stage"),
        game.catalog.resolve("bot_mutan"),
        game.catalog.resolve("sasquatch_ally"),
        game.catalog.resolve("bot_hk"),
    );

    if args.tour {
        run_quick_tour(&mut game)?;
    }

    let playthrough_snapshot = if args.playthrough {
        let snap = run_integrated_playthrough(args.mode)?;
        println!(
            "=== PLAYTHROUGH PASSED: Ending = {:?} ({}) ===",
            snap.ending,
            snap.ending.title()
        );
        Some(snap)
    } else {
        None
    };

    if args.bench_iters > 0 {
        run_anti_theater_benchmarks(args.mode, args.bench_iters, playthrough_snapshot.as_ref())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dove_bulkheads_block_direct_cover_fire_and_allow_open_doorway_sightline() {
        let bulkheads = build_dove_bulkhead_obstacles();
        assert!(
            bulkheads.len() >= 10,
            "expected >= 10 Titanium/Steel cabin bulkheads from Platinum Dove floorplan, got {}",
            bulkheads.len()
        );
        assert!(
            bulkheads
                .iter()
                .all(|b| b.material == SiskoSurfaceMaterial::Metal && b.thickness >= 0.5)
        );

        let mut game = StarlightGameState::new(DisplayNameMode::PublicAlias, 0x57A2_B001)
            .expect("init game state");
        let proof =
            run_bulkhead_cover_and_doorway_proof(&mut game, "syndicate_trooper_02", &bulkheads)
                .expect("bulkhead cover & doorway sightline proof must pass");
        assert_eq!(proof.blocked_target_hits, 0);
        assert!(proof.blocked_metal_stops >= 1);
        assert_eq!(proof.hp_after_blocked_shot, proof.initial_hp);
        assert_eq!(proof.doorway_target_hits, 2);
        assert_eq!(proof.claimed_gate_hits, 2);
        assert!(proof.final_hp < proof.initial_hp);
    }

    #[test]
    fn starlight_core_fipack_decodes_8_cc0_biomechanical_clips() {
        let fipack_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/animations/starlight_core.fipack");
        let bytes = std::fs::read(&fipack_path).expect("read on-disk starlight_core.fipack");
        assert!(bytes.windows(8).any(|w| w == b"FPCLIPS1"));
        let mut rigs = StarlightAnimRigSet::canonical().expect("init canonical 15-actor rigs");
        let reports = rigs
            .attach_fipack_to_all_actors(&fipack_path)
            .expect("attach canonical FPCLIPS1 pack");
        assert_eq!(reports.len(), 15);
        assert_eq!(
            rigs.controller("jem")
                .expect("jem controller")
                .runtime
                .clip_bank()
                .len(),
            8
        );
        let out = rigs
            .step_actor_action("jem", AnimActionState::Run, SIM_DT)
            .expect("step jem from decoded FPCLIPS1 clip");
        assert!(out.canonical_component_space[0].translation.y.is_finite());
    }
}
