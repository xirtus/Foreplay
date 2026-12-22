//! Integration tests verifying all 6 flagship `.fscn` slices and companion JSON schemas.

use foreplay_ir::{IrNode, IrScene, IrValue, builtin_node_catalog};
use serde_json::Value;
use std::collections::BTreeSet;

const HAVANA_1960S_FSCN: &str = include_str!("../../../templates/skate-sandbox/havana_1960s.fscn");
const KRAKATOA_ERUPTION_FSCN: &str =
    include_str!("../../../templates/skate-sandbox/krakatoa_eruption.fscn");
const ATLANTIS_EGYPT_SAUCERS_FSCN: &str =
    include_str!("../../../templates/skate-sandbox/atlantis_egypt_saucers.fscn");
const ANCIENT_ATHENS_HILLS_FSCN: &str =
    include_str!("../../../templates/skate-sandbox/ancient_athens_hills.fscn");
const COMBAT_ARENA_FSCN: &str = include_str!("../../../templates/hyper-rpg/combat_arena.fscn");
const ORBITAL_COMBAT_FSCN: &str =
    include_str!("../../../templates/tekkajem-orbital-mecha/orbital_combat.fscn");

const CITY_THEMES_JSON: &str = include_str!("../../../templates/skate-sandbox/city_themes.json");
const TEKKAJEM_TUNING_JSON: &str =
    include_str!("../../../templates/tekkajem-orbital-mecha/tekkajem_6dof_tuning.json");

fn find_node<'a>(scene: &'a IrScene, name: &str) -> &'a IrNode {
    scene
        .nodes
        .values()
        .find(|n| n.name == name)
        .unwrap_or_else(|| panic!("scene '{}' missing required node '{name}'", scene.name))
}

fn prop_f64(node: &IrNode, key: &str) -> f64 {
    match node.properties.get(key) {
        Some(IrValue::F64(v)) => *v,
        other => panic!(
            "node '{}' property '{key}' expected F64, got {other:?}",
            node.name
        ),
    }
}

fn prop_str<'a>(node: &'a IrNode, key: &str) -> &'a str {
    match node.properties.get(key) {
        Some(IrValue::String(s)) => s.as_str(),
        other => panic!(
            "node '{}' property '{key}' expected String, got {other:?}",
            node.name
        ),
    }
}

fn prop_bool(node: &IrNode, key: &str) -> bool {
    match node.properties.get(key) {
        Some(IrValue::Bool(b)) => *b,
        other => panic!(
            "node '{}' property '{key}' expected Bool, got {other:?}",
            node.name
        ),
    }
}

fn prop_i64(node: &IrNode, key: &str) -> i64 {
    match node.properties.get(key) {
        Some(IrValue::I64(n)) => *n,
        other => panic!(
            "node '{}' property '{key}' expected I64, got {other:?}",
            node.name
        ),
    }
}

fn assert_common_scene_invariants(raw: &str, expected_name: &str, label: &str) -> IrScene {
    let scene =
        IrScene::from_fscn_str(raw).unwrap_or_else(|e| panic!("{label} must parse cleanly: {e}"));
    assert_eq!(scene.name, expected_name, "{label} scene name mismatch");

    let canonical = scene.to_fscn_string();
    assert_eq!(
        canonical, raw,
        "{label} must match canonical IrScene::to_fscn_string() byte-for-byte"
    );

    let reparsed = IrScene::from_fscn_str(&canonical)
        .unwrap_or_else(|e| panic!("{label} reparsed output must parse cleanly: {e}"));
    assert_eq!(reparsed, scene, "{label} roundtrip must be lossless");

    // Hierarchy integrity: single root, valid parent links, acyclic tree.
    let roots: Vec<_> = scene
        .nodes
        .values()
        .filter(|n| n.parent.is_none())
        .collect();
    assert_eq!(roots.len(), 1, "{label} must have exactly one root node");

    let catalog = builtin_node_catalog();
    let extension_classes = ["SpringArm3D", "OceanWater3D"];
    for (&node_id, node) in &scene.nodes {
        assert!(
            !node.name.is_empty(),
            "{label} node {node_id:?} must have non-empty name"
        );
        assert!(
            catalog.contains_key(&node.class_name)
                || extension_classes.contains(&node.class_name.as_str()),
            "{label} node '{}' uses unknown class '{}'",
            node.name,
            node.class_name
        );
        if let Some(parent_id) = node.parent {
            assert!(
                scene.nodes.contains_key(&parent_id),
                "{label} node '{}' references missing parent {parent_id:?}",
                node.name
            );
            assert!(
                !scene.would_create_cycle(node_id, Some(parent_id)),
                "{label} node '{}' has cyclic parent chain",
                node.name
            );
            let ancestors = scene.ancestors_of(node_id);
            assert!(
                ancestors.contains(&roots[0].id),
                "{label} node '{}' does not descend from root",
                node.name
            );
        }
    }

    // Signal integrity: non-empty connections targeting valid scene nodes.
    assert!(
        !scene.connections.is_empty(),
        "{label} must declare signal connections"
    );
    for conn in &scene.connections {
        assert!(
            scene.nodes.contains_key(&conn.from_node),
            "{label} signal '{}' missing from_node {:?}",
            conn.signal_name,
            conn.from_node
        );
        assert!(
            scene.nodes.contains_key(&conn.to_node),
            "{label} signal '{}' missing to_node {:?}",
            conn.signal_name,
            conn.to_node
        );
        assert!(
            !conn.signal_name.trim().is_empty() && !conn.method_name.trim().is_empty(),
            "{label} signal connection has empty signal or method name"
        );
    }

    // FeelSpec overrides must all be finite numbers.
    assert!(
        !scene.feel_overrides.is_empty(),
        "{label} must define feel_spec overrides"
    );
    for (k, v) in &scene.feel_overrides {
        assert!(
            v.is_finite(),
            "{label} feel_spec key '{k}' has non-finite value {v}"
        );
    }

    scene
}

#[test]
fn all_six_flagship_fscn_scenes_parse_and_roundtrip_byte_for_byte() {
    let cases = [
        (HAVANA_1960S_FSCN, "Havana1960sMalecon", "havana_1960s.fscn"),
        (
            KRAKATOA_ERUPTION_FSCN,
            "AncientMidEruptingKrakatoa",
            "krakatoa_eruption.fscn",
        ),
        (
            ATLANTIS_EGYPT_SAUCERS_FSCN,
            "AncientAliensAtlantisEgypt",
            "atlantis_egypt_saucers.fscn",
        ),
        (
            ANCIENT_ATHENS_HILLS_FSCN,
            "AncientAthensSanFranciscoHills",
            "ancient_athens_hills.fscn",
        ),
        (COMBAT_ARENA_FSCN, "HyperCombatArena", "combat_arena.fscn"),
        (
            ORBITAL_COMBAT_FSCN,
            "TekkaJemOrbitalArena",
            "orbital_combat.fscn",
        ),
    ];

    for (raw, expected_name, label) in cases {
        let scene = assert_common_scene_invariants(raw, expected_name, label);
        assert!(
            scene.nodes.len() >= 10,
            "{label} expected rich node hierarchy (>= 10 nodes), got {}",
            scene.nodes.len()
        );
    }
}

#[test]
fn all_four_skate_worlds_match_city_themes_and_gameplay_invariants() {
    let themes: Value =
        serde_json::from_str(CITY_THEMES_JSON).expect("city_themes.json must be valid JSON");
    let worlds = themes["worlds"]
        .as_array()
        .expect("city_themes.json must contain worlds array");
    assert_eq!(worlds.len(), 4);

    struct SkateSliceExpectation<'a> {
        raw: &'a str,
        label: &'a str,
        scene_name: &'a str,
        preset_id: &'a str,
        preset_index: f64,
        skater_name: &'a str,
        water_name: &'a str,
        required_spots: &'a [&'a str],
    }

    let slices = [
        SkateSliceExpectation {
            raw: HAVANA_1960S_FSCN,
            label: "havana_1960s.fscn",
            scene_name: "Havana1960sMalecon",
            preset_id: "havana_1960s",
            preset_index: 0.0,
            skater_name: "AndreasSkater",
            water_name: "OceanWater",
            required_spots: &[
                "MaleconBoulevardGround",
                "MaleconSeawallLedge",
                "VintageCarGap",
                "CaribbeanSunLight",
            ],
        },
        SkateSliceExpectation {
            raw: KRAKATOA_ERUPTION_FSCN,
            label: "krakatoa_eruption.fscn",
            scene_name: "AncientMidEruptingKrakatoa",
            preset_id: "ancient_krakatoa",
            preset_index: 1.0,
            skater_name: "IanSkater",
            water_name: "VolcanicOceanWater",
            required_spots: &[
                "BlackSandVolcanicBowl",
                "ObsidianBasaltQuarterpipe",
                "CalderaRimSpineTransfer",
                "LavaChannelGrindRail",
                "VolcanicEruptionPlume",
                "VolcanicSunsetLight",
                "CalderaMagmaGlow",
            ],
        },
        SkateSliceExpectation {
            raw: ATLANTIS_EGYPT_SAUCERS_FSCN,
            label: "atlantis_egypt_saucers.fscn",
            scene_name: "AncientAliensAtlantisEgypt",
            preset_id: "atlantis_aliens_egypt",
            preset_index: 2.0,
            skater_name: "SuprasurferSkater",
            water_name: "NileRiverWater",
            required_spots: &[
                "GoldenObeliskPlaza",
                "HoveringFlyingSaucer",
                "TractorBeamPyramidBank",
                "NileCrystalAqueductRail",
                "HangingPalmSkyGardenBowl",
                "GoldenNoonSunLight",
                "TractorBeamOmniLight",
            ],
        },
        SkateSliceExpectation {
            raw: ANCIENT_ATHENS_HILLS_FSCN,
            label: "ancient_athens_hills.fscn",
            scene_name: "AncientAthensSanFranciscoHills",
            preset_id: "ancient_athens_hills",
            preset_index: 3.0,
            skater_name: "AndreasSkater",
            water_name: "AegeanOceanWater",
            required_spots: &[
                "AcropolisLombardHillSlope",
                "ParthenonColonnadeHandrail",
                "DionysusAmphitheaterMegaBowl",
                "AgoraOliveTerraceLedge",
                "AegeanSunLight",
            ],
        },
    ];

    let required_feel_keys = [
        "celestial.day_of_year",
        "celestial.latitude_deg",
        "celestial.mie_anisotropy",
        "celestial.rayleigh_scale",
        "celestial.solar_time_hours",
        "celestial.star_brightness",
        "celestial.turbidity",
        "skate.carve_turn_rate",
        "skate.flickit.anticipation_gate",
        "skate.flickit.radial_deadzone",
        "skate.flickit.stick_multiplier",
        "skate.flip_angular_speed",
        "skate.gravity",
        "skate.grind_lock_radius",
        "skate.hero_rig_index",
        "skate.manual_pid_kd",
        "skate.manual_pid_kp",
        "skate.max_speed",
        "skate.pop_impulse",
        "skate.powerslide_grip_scale",
        "skate.push_impulse",
        "skate.shuv_angular_speed",
        "skate.stance_goofy",
        "skate.wipeout_impact_threshold",
        "water.buoyancy_damping",
        "water.choppiness",
        "water.foam_threshold",
        "water.jerlov_turbidity",
        "water.swell_height",
        "water.wind_speed",
        "world.preset_index",
    ];

    for spec in slices {
        let scene = assert_common_scene_invariants(spec.raw, spec.scene_name, spec.label);
        let theme = worlds
            .iter()
            .find(|w| w["id"].as_str() == Some(spec.preset_id))
            .unwrap_or_else(|| panic!("city_themes.json missing world '{}'", spec.preset_id));

        // Root node metadata matches city_themes.json
        let root = find_node(&scene, spec.scene_name);
        assert_eq!(prop_str(root, "world_preset"), spec.preset_id);
        assert_eq!(
            prop_str(root, "world_archetype"),
            theme["archetype"].as_str().unwrap()
        );
        assert!((scene.feel_overrides["world.preset_index"] - spec.preset_index).abs() < 1e-9);

        // Required feel_spec keys
        for key in required_feel_keys {
            assert!(
                scene.feel_overrides.contains_key(key),
                "{} missing feel_spec key '{key}'",
                spec.label
            );
        }

        // Skater, SpringArm3D, Camera3D, OceanWater3D, CelestialSky
        let skater = find_node(&scene, spec.skater_name);
        assert_eq!(skater.class_name, "CharacterBody3D");
        assert!(skater.groups.iter().any(|g| g == "skaters"));
        assert_eq!(prop_i64(skater, "skeleton_joints"), 24);
        assert!(matches!(
            skater.properties.get("rig_path"),
            Some(IrValue::ResourcePath(_))
        ));

        let spring_arm = find_node(&scene, "ZTargetSpringArm");
        assert_eq!(spring_arm.class_name, "SpringArm3D");
        assert_eq!(spring_arm.parent, Some(skater.id));
        assert!(prop_bool(spring_arm, "z_target_enabled"));

        let camera = find_node(&scene, "SkateCamera3D");
        assert_eq!(camera.class_name, "Camera3D");
        assert_eq!(camera.parent, Some(spring_arm.id));
        assert!(prop_bool(camera, "current"));

        let water = find_node(&scene, spec.water_name);
        assert_eq!(water.class_name, "OceanWater3D");
        assert_eq!(prop_str(water, "shader_backend"), "tsl");
        assert_eq!(prop_str(water, "material_kind"), "water");

        let sky = find_node(&scene, "CelestialSky");
        assert_eq!(sky.class_name, "WorldEnvironment");
        let expected_haze = theme["sky_preset"]["haze"].as_f64().unwrap();
        let expected_sun_elev = theme["sky_preset"]["sun_elevation_deg"].as_f64().unwrap();
        assert!(
            (prop_f64(sky, "haze") - expected_haze).abs() < 1e-6,
            "{} sky haze mismatch",
            spec.label
        );
        assert!(
            (prop_f64(sky, "sun_elevation_deg") - expected_sun_elev).abs() < 1e-6,
            "{} sky sun_elevation_deg mismatch",
            spec.label
        );
        let expected_turbidity = (1.0 + expected_haze * 8.0).clamp(1.0, 10.0);
        assert!(
            (scene.feel_overrides["celestial.turbidity"] - expected_turbidity).abs() < 1e-6,
            "{} celestial.turbidity mismatch",
            spec.label
        );

        for spot in spec.required_spots {
            let _ = find_node(&scene, spot);
        }

        // At least one grindable spline with >= 3 Vec3 points
        let has_valid_spline = scene.nodes.values().any(|n| {
            matches!(
                n.properties.get("grind_spline"),
                Some(IrValue::Array(pts)) if pts.len() >= 3 && pts.iter().all(|p| matches!(p, IrValue::Vec3(_)))
            )
        });
        assert!(
            has_valid_spline,
            "{} missing valid grind_spline",
            spec.label
        );

        // Skater trick_landed signal wired to spring arm trauma and a gap obstacle
        assert!(scene.connections.iter().any(|c| {
            c.from_node == skater.id
                && c.to_node == spring_arm.id
                && c.signal_name == "trick_landed"
                && c.method_name == "_on_trick_landed_trauma"
        }));
    }
}

#[test]
fn hyper_rpg_combat_arena_invariants_hold() {
    let scene =
        assert_common_scene_invariants(COMBAT_ARENA_FSCN, "HyperCombatArena", "combat_arena.fscn");

    for required in [
        "HyperCombatArena",
        "PlayerHero",
        "ArenaSpringArm",
        "ArenaCamera3D",
        "GiantBoss",
        "BossPartLeftLeg",
        "BossPartRightLeg",
        "BossPartCoreTorso",
        "CrowdRaiderMelee1",
        "CrowdRaiderMelee2",
        "CrowdArcherRanged1",
        "CrowdSentinelRanged2",
        "WorldDirector",
        "ArenaFloor",
        "ArenaKeyLight",
        "ArenaRimLight",
    ] {
        let _ = find_node(&scene, required);
    }

    let hero = find_node(&scene, "PlayerHero");
    assert_eq!(prop_str(hero, "combat_stance"), "Operator");
    assert!(matches!(
        hero.properties.get("gas_abilities"),
        Some(IrValue::Array(items)) if items.len() >= 5
    ));

    // WorldDirector LOD hysteresis ordering invariant: t0p < t0d < t1p < t1d < t2p < t2d
    let t0p = scene.feel_overrides["world_director.tier0_promote_radius"];
    let t0d = scene.feel_overrides["world_director.tier0_demote_radius"];
    let t1p = scene.feel_overrides["world_director.tier1_promote_radius"];
    let t1d = scene.feel_overrides["world_director.tier1_demote_radius"];
    let t2p = scene.feel_overrides["world_director.tier2_promote_radius"];
    let t2d = scene.feel_overrides["world_director.tier2_demote_radius"];
    assert!(t0p < t0d && t0d < t1p && t1p < t1d && t1d < t2p && t2p < t2d);
}

#[test]
fn tekkajem_orbital_combat_and_tuning_json_satisfy_flagship_invariants() {
    let scene = assert_common_scene_invariants(
        ORBITAL_COMBAT_FSCN,
        "TekkaJemOrbitalArena",
        "orbital_combat.fscn",
    );
    let tuning: Value = serde_json::from_str(TEKKAJEM_TUNING_JSON)
        .expect("tekkajem_6dof_tuning.json must be valid JSON");
    assert_eq!(
        tuning["template_id"].as_str(),
        Some("tekkajem-orbital-mecha")
    );
    assert_eq!(tuning["license"].as_str(), Some("MPL-2.0"));

    for required in [
        "TekkaJemOrbitalArena",
        "TekkamanMechaHero",
        "OrbitalSpringArm",
        "OrbitalCombatCamera3D",
        "PegasSupportUnit",
        "SynergyHologramCompanion",
        "GoldenArmadaFlagshipHull",
        "AndroStealthGoldVault",
        "DobraiGuardianBoss",
        "OrbitalFlightRingAlpha",
        "ArmadaTurretBattery1",
        "ProceduralEarthSphere",
        "OrbitalStarfieldParticles",
        "OrbitalCelestialSky",
        "OrbitalSolarRimLight",
        "MutanProgressionDirector",
    ] {
        let _ = find_node(&scene, required);
    }

    // 6-DOF Hero & GAS abilities
    let hero = find_node(&scene, "TekkamanMechaHero");
    assert_eq!(prop_str(hero, "combat_stance"), "Orbital6DOF");
    assert_eq!(prop_str(hero, "flight_mode"), "ZeroGThruster");
    assert_eq!(prop_i64(hero, "mutan_abilities_unlocked"), 44);
    assert!(!prop_bool(hero, "floor_stop_on_slope"));

    // Magnetic-boot attachable Armada hull
    let hull = find_node(&scene, "GoldenArmadaFlagshipHull");
    assert!(prop_bool(hull, "magboot_attachable"));
    assert!((prop_f64(hull, "surface_gravity_mps2") - 9.81).abs() < 1e-6);

    // Synergy hologram decoy & 6-knight projection
    let synergy = find_node(&scene, "SynergyHologramCompanion");
    assert!(prop_bool(synergy, "non_solid_decoy"));
    assert_eq!(prop_i64(synergy, "showtime_projection_count"), 6);

    // Andro planar-reflection gold stealth vault & 38 s extraction
    let vault = find_node(&scene, "AndroStealthGoldVault");
    assert!(prop_bool(vault, "planar_reflection_enabled"));
    assert!((prop_f64(vault, "planar_reflection_scale") - 0.5).abs() < 1e-6);
    assert_eq!(prop_i64(vault, "planar_reflection_blur_mips"), 4);
    assert!((prop_f64(vault, "extraction_timer_s") - 38.0).abs() < 1e-6);

    // 12,500 procedural starfield
    let stars = find_node(&scene, "OrbitalStarfieldParticles");
    assert_eq!(prop_i64(stars, "amount"), 12500);

    // Mutan 44-ability progression & idempotent ledger parity with JSON
    let prog = find_node(&scene, "MutanProgressionDirector");
    assert!(prop_bool(prog, "idempotent_grant_ledger"));
    assert!(prop_bool(prog, "link_gate_fusion"));
    assert_eq!(prop_i64(prog, "mutan_ability_count"), 44);

    let json_overrides = tuning["feel_spec_overrides"]
        .as_object()
        .expect("tekkajem_6dof_tuning.json must contain feel_spec_overrides object");
    assert_eq!(
        json_overrides.len(),
        scene.feel_overrides.len(),
        "orbital_combat.fscn and tekkajem_6dof_tuning.json feel_spec counts must match"
    );
    for (k, v) in json_overrides {
        let json_val = v.as_f64().expect("feel_spec override value must be float");
        let scene_val = scene
            .feel_overrides
            .get(k)
            .unwrap_or_else(|| panic!("orbital_combat.fscn missing feel_spec key '{k}'"));
        assert!(
            (scene_val - json_val).abs() < 1e-9,
            "feel_spec mismatch for '{k}': scene={scene_val}, json={json_val}"
        );
    }

    // Mutan 44-ability branches sum exactly to 44
    assert_eq!(
        tuning["mutan_progression"]["total_abilities"].as_i64(),
        Some(44)
    );
    let branches = tuning["mutan_progression"]["ability_branches"]
        .as_array()
        .expect("ability_branches array");
    let total_branch_abilities: i64 = branches
        .iter()
        .map(|b| b["count"].as_i64().unwrap_or(0))
        .sum();
    assert_eq!(total_branch_abilities, 44);

    // GAS ability definitions cover every hero & synergy ability in orbital_combat.fscn
    let gas_defs = tuning["gas_abilities"]
        .as_array()
        .expect("gas_abilities array");
    let defined_ids: BTreeSet<&str> = gas_defs.iter().filter_map(|a| a["id"].as_str()).collect();
    for actor in [hero, synergy] {
        if let Some(IrValue::Array(abilities)) = actor.properties.get("gas_abilities") {
            for ab in abilities {
                if let IrValue::String(id) = ab {
                    assert!(
                        defined_ids.contains(id.as_str()),
                        "tekkajem_6dof_tuning.json missing GAS definition for '{id}'"
                    );
                }
            }
        }
    }

    // Verify key orbital signals
    assert!(scene.connections.iter().any(|c| {
        c.from_node == hero.id && c.to_node == hull.id && c.signal_name == "magboot_attached"
    }));
    assert!(
        scene
            .connections
            .iter()
            .any(|c| { c.from_node == synergy.id && c.signal_name == "decoy_deployed" })
    );
}
