// SPDX-License-Identifier: MPL-2.0
//! Catalog of the eleven pre-showcase scenes. The showcase trials have their
//! own input controllers. These tests exercise the ordinary IR hydration path.
use foreplay_ir::IrScene;
use foreplay_physics::skate::SkateInput;
use foreplay_player::{FIXED_DT_120HZ, HydratedGameSession as Session, SessionTelemetryReceipt};

macro_rules! scene {
    ($path:literal) => {
        include_str!(concat!("../../../templates/", $path, ".fscn"))
    };
}

/// Compare independent parses from IR and text at multiple points. A clock
/// alone changes the hash, so each scene must also demonstrate actual state.
fn replay(text: &str, ticks: u32, required: &[&str]) -> (Session, SessionTelemetryReceipt) {
    let mut a = Session::from_ir_scene(IrScene::from_fscn_str(text).unwrap());
    let mut b = Session::from_fscn_str(text).unwrap();
    let start = a.telemetry_receipt();
    assert_eq!(start, b.telemetry_receipt());
    for name in required {
        assert!(
            start.active_subsystems.iter().any(|s| s == name),
            "{} failed to hydrate {name}",
            start.scene_name
        );
    }
    for step in [1, ticks / 2 - 1, ticks - ticks / 2] {
        let report = a.run_headless_ticks(step);
        for _ in 0..step {
            b.step_120hz();
        }
        assert_eq!(report, b.telemetry_receipt(), "{}", start.scene_name);
        assert_eq!(report.dt_seconds, FIXED_DT_120HZ);
        assert!(report.camera_pos.iter().all(|x| x.is_finite()));
        assert!(report.water_height_at_origin.is_none_or(f32::is_finite));
        assert!(
            report
                .sky_daylight_factor
                .is_none_or(|x| (0.0..=1.0).contains(&x))
        );
    }
    let end = a.telemetry_receipt();
    assert_eq!(end.frame_count, u64::from(ticks));
    if required.contains(&"OceanWaveField") {
        assert!(a.water_feel_spec.is_some());
        assert_ne!(
            start.water_height_at_origin.unwrap(),
            end.water_height_at_origin.unwrap()
        );
    }
    if required.contains(&"CelestialClock") {
        assert!(a.sky_atmosphere.is_some() && end.sky_daylight_factor.is_some());
    }
    for actor in a.combatants.values() {
        assert_eq!(actor.duel.tick, end.frame_count);
        assert_eq!(actor.abilities.tick, end.frame_count);
    }
    println!(
        "{} {ticks} ticks {:016x}",
        start.scene_name, end.state_hash_u64
    );
    (a, start)
}

#[test]
fn skate_districts_land_and_accept_push_input() {
    for (text, rails, speed, daylight) in [
        (scene!("skate-sandbox/ancient_athens_hills"), 6, 16.5, true),
        (
            scene!("skate-sandbox/atlantis_egypt_saucers"),
            8,
            12.6,
            true,
        ),
        (scene!("skate-sandbox/havana_1960s"), 2, 11.5, true),
        (scene!("skate-sandbox/krakatoa_eruption"), 6, 12.2, false),
    ] {
        let (s, start) = replay(
            text,
            360,
            &[
                "SkateWorld",
                "CameraRig",
                "OceanWaveField",
                "CelestialClock",
            ],
        );
        let end = s.telemetry_receipt();
        assert!(end.camera_pos[1] < start.camera_pos[1]);
        assert_eq!(end.sky_daylight_factor.unwrap() > 0.9, daylight);
        let mut skate = s.skate_world.unwrap();
        assert_eq!(skate.rails.len(), rails);
        assert_eq!(skate.tuning.max_speed, speed);
        assert_eq!(skate.tick, 360);
        // The session steps with neutral input. Exercise the hydrated board directly.
        let rest = skate.board.position;
        for tick in 0..60 {
            skate.step_fixed(SkateInput {
                push: tick < 4,
                ..Default::default()
            });
        }
        assert!(
            rest.distance(skate.board.position) > 0.1,
            "{}",
            end.scene_name
        );
    }
}

#[test]
fn flight_rigs_and_generated_ravine() {
    let (city, start) = replay(
        scene!("dystopia-noir/code_null_city"),
        360,
        &[
            "SableSpinnerRig",
            "KiteDroneController",
            "NoirDetailRangeCuller",
            "NoirAtmosphereConfig",
            "CelestialClock",
            "CameraRig",
        ],
    );
    assert!(city.telemetry_receipt().camera_pos[1] < start.camera_pos[1] - 1.0);
    assert!(city.noir_culler.unwrap().tracked_count() > 0);
    assert!(city.noir_time_s > 2.9);
    assert_eq!(city.sable_spinner.unwrap().tick, 360);
    assert_eq!(city.kite_drone.unwrap().tick, 360);

    let (forest, _) = replay(
        scene!("electric-dreams-pcg/electric_dreams_forest_ravine"),
        360,
        &[
            "Ravine",
            "BiomePcgGraph",
            "KiteDroneController",
            "OceanWaveField",
            "CelestialClock",
            "CameraRig",
        ],
    );
    let graphs = forest
        .scene
        .nodes
        .values()
        .filter(|n| n.groups.iter().any(|g| g == "pcg_graph"));
    assert_eq!(graphs.count(), 5);
    assert!(forest.sable_spinner.is_none());
    let ravine = forest.ravine.as_ref().unwrap();
    assert_eq!(ravine.biome().total_points, 1172);
    assert_eq!(ravine.cliffs().total_instances, 161);
    assert_eq!(ravine.mist().len(), 15);
    assert_eq!(ravine.puddles().len(), 38);
    assert_eq!(forest.kite_drone.as_ref().unwrap().tick, 360);
    assert_eq!(forest.telemetry_receipt().sky_daylight_factor, Some(1.0));
}

#[test]
fn arena_and_orbit_abilities_run_and_recover() {
    for (text, id, actors, director_count, cost, ticks) in [
        (
            scene!("hyper-rpg/combat_arena"),
            "ga_skill_ground_pound",
            6,
            Some(5),
            20.0,
            60,
        ),
        (
            scene!("tekkajem-orbital-mecha/orbital_combat"),
            "ga_synergy_hologram_decoy",
            4,
            None,
            25.0,
            1020,
        ),
    ] {
        let (mut s, _) = replay(
            text,
            360,
            &["AbilitySystemComponent", "DuelState", "CameraRig"],
        );
        assert_eq!(s.combatants.len(), actors);
        if let Some(count) = director_count {
            let director = s.world_director.as_ref().unwrap();
            assert_eq!((director.tick(), director.actor_count()), (360, count));
        } else {
            assert!(s.sky_atmosphere.is_some() && s.celestial_clock.is_some());
            assert_eq!(s.telemetry_receipt().sky_daylight_factor, Some(0.0));
        }

        let arena = director_count.is_some();
        let find = |group: &str| {
            *s.scene
                .nodes
                .iter()
                .find(|(_, n)| n.groups.iter().any(|g| g == group))
                .unwrap()
                .0
        };
        let key = find("players");
        let target = find(if arena { "boss" } else { "turret" });
        let mut other = s.clone();
        for game in [&mut s, &mut other] {
            let current = |g: &Session, node, attr: &str| {
                g.combatants[&node]
                    .abilities
                    .attributes
                    .current(attr)
                    .unwrap()
            };
            let power = current(game, target, "AttackPower");
            assert!(power > 0.0);
            for remaining in (0..4).rev() {
                game.use_encounter_ability(id).unwrap();
                assert_eq!(current(game, key, "Mana"), cost * f64::from(remaining));
                let after = game.combatants.clone();
                assert!(
                    game.use_encounter_ability(id)
                        .unwrap_err()
                        .contains("cooldown")
                );
                assert_eq!(game.combatants, after);
                game.run_headless_ticks(6);
                let asc = &game.combatants[&key].abilities;
                let elapsed = asc.running_ability.as_ref().unwrap().elapsed_ticks;
                assert!(
                    asc.granted_abilities[id]
                        .frame_data
                        .is_active_window(elapsed)
                );
                game.run_headless_ticks(ticks - 7);
                assert_eq!(game.combatants[&key].abilities.cooldowns[id], 1);
                if arena {
                    let hp = 2100.0 - 38.0 * f64::from(4 - remaining);
                    assert_eq!(current(game, target, "Health"), hp);
                    assert_eq!(game.combatants[&target].duel.hp, hp);
                } else {
                    assert_eq!(current(game, target, "AttackPower"), 0.0);
                }
                game.step_120hz();
                assert_eq!(current(game, target, "AttackPower"), power);
                let asc = &game.combatants[&key].abilities;
                assert!(asc.running_ability.is_none() && !asc.cooldowns.contains_key(id));
            }
            let empty = game.combatants.clone();
            assert!(
                game.use_encounter_ability(id)
                    .unwrap_err()
                    .contains("cannot afford attribute cost `Mana`")
            );
            assert_eq!(game.combatants, empty);
        }
        assert_eq!(s.telemetry_receipt(), other.telemetry_receipt());
    }
}

#[test]
fn mannequin_locomotion_retargets_live_poses() {
    let (s, _) = replay(
        scene!("standard-heroes/mannequin_locomotion_showcase"),
        360,
        &[
            "CameraRig",
            "AbilitySystemComponent",
            "DuelState",
            "Locomotion",
            "OwnSkinRetargeter",
        ],
    );
    assert_eq!(s.combatants.len(), 2);
    for actor in s.combatants.values() {
        assert!(actor.duel.atb.current > 0.0);
    }
    let locomotion = s.locomotion.as_ref().unwrap();
    assert_eq!(locomotion.mannequins().len(), 2);
    assert!(locomotion.heel_strikes.iter().all(|&hits| hits > 0));
    for actor in locomotion.mannequins() {
        assert_eq!(actor.positions.len(), 54);
        assert!(actor.positions.iter().all(|p| p.is_finite()));
    }
    for class in ["AnimationTree", "Skeleton3D"] {
        assert!(s.scene.nodes.values().any(|n| n.class_name == class));
    }
}

#[test]
fn crossing_completes_a_walk_phase() {
    let (s, _) = replay(
        scene!("lantern-crossing/lantern_crossing"),
        3600,
        &[
            "TrafficIntersectionController",
            "TrafficVehicleFollower",
            "VatCrowdBatcher",
        ],
    );
    let crossing = s.crossing.unwrap();
    assert_eq!(crossing.vehicles_cleared, 4);
    assert_eq!(crossing.pedestrian_crossings, 16);
    assert_eq!(crossing.crowd().to_gpu_bytes().len(), 16 * 64);
}

#[test]
fn temple_route_changes_surface_and_camera() {
    let (s, start) = replay(
        scene!("coastal-temple-island/coastal_temple_island"),
        1440,
        &[
            "TempleWalk",
            "ModalResonatorBank",
            "OceanWaveField",
            "CelestialClock",
            "NoirDetailRangeCuller",
            "CameraRig",
        ],
    );
    assert!(s.telemetry_receipt().camera_pos[2] < start.camera_pos[2] - 30.0);
    let walk = s.temple_walk.as_ref().unwrap();
    assert_eq!((walk.wood_steps, walk.stone_steps), (16, 26));
    assert_eq!(walk.position.to_array(), s.combatants[&walk.hero].position);
}
