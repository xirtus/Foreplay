//! G7-2 Player capture harness (round 58).
//!
//! Captures the actual Player `unified_scene_input` / unified GPU renderer
//! at 1280x720, vertical FOV 60, using the scene `Camera3D` after `look_at`
//! at distances on both sides of the canonical LOD thresholds. The groom
//! budget ladder is the conservative round-57 ladder:
//! Hero 68,005 / Near 60,000 / Crowd 50,000 / Impostor 40,000 curves.
//!
//! Run from the repository root:
//!   cargo run -p foreplay-player --example g7_2_player_lod_capture
//! Optional env: FOREPLAY_G7_2_OUT=<dir> FOREPLAY_G7_2_SCENE=<Scene.fscn>

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::portable_persona::PortablePersonaScene;
use foreplay_player::runtime::{PlayerRuntime, create_ir_node};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const FOV_Y_DEG: f64 = 60.0;
const DEFAULT_LADDER: [usize; 4] = [68_005, 66_005, 64_005, 62_005];

fn parse_ladder(spec: &str) -> [usize; 4] {
    let values: Vec<usize> = spec
        .split(',')
        .map(|value| value.trim().parse::<usize>().expect("ladder values must be integers"))
        .collect();
    assert_eq!(values.len(), 4, "FOREPLAY_G7_2_LADDER needs four comma-separated values");
    [values[0], values[1], values[2], values[3]]
}
const DISTANCES: [f32; 13] = [
    5.9, 6.0, 6.1, 17.9, 18.0, 18.1, 44.9, 45.0, 45.1, 3.0, 12.0, 30.0, 60.0,
];
const BOUNDARY_DISTANCES: [f32; 3] = [6.0, 18.0, 45.0];

fn tier_name(tier: foreplay_persona::PersonaLodTier) -> &'static str {
    use foreplay_persona::PersonaLodTier::*;
    match tier {
        HeroLod0 => "HeroLod0",
        NearLod1 => "NearLod1",
        CrowdLod2 => "CrowdLod2",
        ImpostorLod3 => "ImpostorLod3",
    }
}

fn tier_expected(distance: f32) -> &'static str {
    if distance < 6.0 {
        "HeroLod0"
    } else if distance < 18.0 {
        "NearLod1"
    } else if distance < 45.0 {
        "CrowdLod2"
    } else {
        "ImpostorLod3"
    }
}

fn set_camera(runtime: &mut PlayerRuntime, camera: NodeId, position: [f32; 3], target: [f32; 3]) {
    let node = runtime
        .scene_tree
        .active_scene
        .nodes
        .get_mut(&camera)
        .expect("player camera node must exist");
    node.properties
        .insert("position".into(), IrValue::Vec3(position));
    node.properties
        .insert("target".into(), IrValue::Vec3(target));
}

fn capture(
    runtime: &mut PlayerRuntime,
    persona: NodeId,
    camera: NodeId,
    origin: [f32; 3],
    distance: f32,
    name: &str,
    out: &Path,
) -> serde_json::Value {
    let position = [
        origin[0],
        origin[1],
        origin[2] + distance,
    ];
    set_camera(runtime, camera, position, origin);
    let frame = runtime
        .render_offscreen_unified_hdr(WIDTH, HEIGHT)
        .unwrap_or_else(|error| panic!("capture {name} failed: {error:?}"));
    assert!(
        frame.used_hardware_gpu,
        "capture {name}: software fallback is not valid G7-2 evidence (backend={})",
        frame.telemetry.backend
    );
    assert_ne!(
        frame.telemetry.backend, "SoftwareFallback",
        "capture {name}: software fallback is not valid G7-2 evidence"
    );
    assert_eq!(frame.width, WIDTH);
    assert_eq!(frame.height, HEIGHT);
    assert_eq!(frame.rgba8.len(), (WIDTH * HEIGHT * 4) as usize);

    let image = image::RgbaImage::from_raw(WIDTH, HEIGHT, frame.rgba8.clone())
        .expect("frame RGBA8 size must match the declared viewport");
    let png = out.join(format!("{name}.png"));
    image.save(&png).expect("capture PNG must save");
    fs::write(out.join(format!("{name}.rgba")), &frame.rgba8)
        .expect("capture raw RGBA8 must save");

    let ps = runtime.portable_personas();
    let instance = &ps.instances()[&persona];
    let tier = ps.lod_tiers()[&persona];
    let budget = instance.authored_groom_rendered_curves();

    // Measured tier distance: camera position after look_at to the instance
    // placement origin (the camera looks at that same origin).
    let node = &runtime.scene_tree.active_scene.nodes[&persona];
    let measured_distance = instance.placement_origin(node).distance(
        bevy_math::Vec3::new(position[0], position[1], position[2]),
    );

    serde_json::json!({
        "name": name,
        "png": png.to_string_lossy(),
        "distance_m": distance,
        "measured_origin_distance_m": measured_distance,
        "camera_position": position,
        "camera_target": origin,
        "fov_y_deg": FOV_Y_DEG,
        "width": WIDTH,
        "height": HEIGHT,
        "tier": tier_name(tier),
        "groom_rendered_curves": budget,
        "groom_counts": instance.authored_groom_counts(),
        "revision": instance.revision,
        "source_skins": instance.source_skins,
        "source_clips": instance.source_clips,
        "controls": instance.controls,
        "has_body_controls": instance.body_controls.is_some(),
        "used_hardware_gpu": frame.used_hardware_gpu,
        "telemetry_backend": frame.telemetry.backend,
        "telemetry_adapter": frame.telemetry.adapter_name,
        "draw_calls": frame.telemetry.draw_calls,
        "triangles": frame.telemetry.triangles,
        "total_frame_ms": frame.total_frame_ms,
    })
}

fn main() {
    let ladder = match std::env::var("FOREPLAY_G7_2_LADDER") {
        Ok(spec) => parse_ladder(&spec),
        Err(_) => DEFAULT_LADDER,
    };
    let out = PathBuf::from(
        std::env::var("FOREPLAY_G7_2_OUT")
            .unwrap_or_else(|_| "port_mounts/persona-g7-2-player-round58".to_string()),
    );
    let scene_path = PathBuf::from(
        std::env::var("FOREPLAY_G7_2_SCENE")
            .unwrap_or_else(|_| "port_mounts/persona-tina-g1-runtime/Scene.fscn".to_string()),
    );
    let scene_path = fs::canonicalize(&scene_path)
        .unwrap_or_else(|error| panic!("G7-2 scene {}: {error}", scene_path.display()));
    fs::create_dir_all(&out).expect("capture output directory");

    let mut scene = IrScene::from_fscn_str(
        &fs::read_to_string(&scene_path).expect("read G7-2 scene"),
    )
    .expect("parse G7-2 scene");
    let persona = scene
        .nodes
        .iter()
        .filter(|(_, node)| node.properties.contains_key("persona_document"))
        .map(|(id, _)| *id)
        .collect::<Vec<_>>();
    assert_eq!(persona.len(), 1, "G7-2 harness expects one published Persona node");
    let persona = persona[0];

    let camera = NodeId::new(1, 1000 + scene.nodes.len() as u32).unwrap();
    assert!(!scene.nodes.contains_key(&camera), "G7-2 camera id collision");
    let mut camera_node = create_ir_node(camera, "G7-2 Player Camera", "Camera3D");
    camera_node
        .properties
        .insert("fov".into(), IrValue::F64(FOV_Y_DEG));
    scene.nodes.insert(camera, camera_node);

    let loaded = PortablePersonaScene::load(&scene_path, &scene)
        .expect("G7-2 published-persona scene must load through the generic loader");
    let origin = loaded.instances()[&persona]
        .placement_origin(&scene.nodes[&persona])
        .to_array();
    let initial_budget = loaded.instances()[&persona]
        .authored_groom_rendered_curves()
        .expect("Tina scene must have authored groom");
    assert_eq!(
        initial_budget, ladder[0],
        "round-57 ladder expects Hero budget 68005, got {initial_budget}"
    );

    let mut runtime = PlayerRuntime::new(scene.clone());
    assert!(
        runtime.render_device.is_hardware_accelerated(),
        "G7-2 requires a hardware GPU; WgpuRenderDevice::new_or_fallback is not sufficient"
    );
    assert_eq!(
        runtime.render_device.adapter_summary().contains("Software"),
        false,
        "G7-2 requires a hardware adapter, not the software fallback bridge"
    );
    runtime.set_portable_personas(loaded);

    let mut captures = Vec::new();
    let mut camera_meta = BTreeMap::new();
    camera_meta.insert("position_formula", serde_json::json!("origin + (0,0,d)"));
    camera_meta.insert("target", serde_json::json!(origin));
    camera_meta.insert("look_at_up", serde_json::json!("Vec3::Y"));
    camera_meta.insert("fov_y_deg", serde_json::json!(FOV_Y_DEG));
    camera_meta.insert("width", serde_json::json!(WIDTH));
    camera_meta.insert("height", serde_json::json!(HEIGHT));

    // Main ladder captures, ascending distance order: this also walks the
    // actual frame path through each boundary in the ascending direction.
    runtime
        .portable_personas_mut()
        .set_authored_groom_lod_budget_ladder(ladder)
        .expect("round-57 ladder must fit the 68005-curve Tina groom");
    for distance in DISTANCES {
        let name = format!("main_d{distance:.1}");
        let capture = capture(
            &mut runtime, persona, camera, origin, distance, &name, &out,
        );
        assert_eq!(
            capture["distance_m"], serde_json::json!(distance),
            "distance metadata"
        );
        assert_eq!(
            capture["tier"],
            serde_json::json!(tier_expected(distance)),
            "tier at {distance} m"
        );
        captures.push(capture);
    }

    // Higher-tier (previous) and groomless baselines at the three actual
    // boundary distances, with the same camera and same character revision.
    for distance in BOUNDARY_DISTANCES {
        let label = format!("{distance:.1}");
        let mut prev_ladder = ladder;
        match label.as_str() {
            "6.0" => prev_ladder[1] = ladder[0],
            "18.0" => prev_ladder[2] = ladder[1],
            "45.0" => prev_ladder[3] = ladder[2],
            _ => unreachable!(),
        }
        runtime
            .portable_personas_mut()
            .set_authored_groom_lod_budget_ladder(prev_ladder)
            .unwrap();
        let name = format!("prev_d{label}");
        captures.push(capture(
            &mut runtime, persona, camera, origin, distance, &name, &out,
        ));

        runtime
            .portable_personas_mut()
            .set_authored_groom_lod_budget_ladder([0, 0, 0, 0])
            .unwrap();
        let name = format!("nohair_d{label}");
        captures.push(capture(
            &mut runtime, persona, camera, origin, distance, &name, &out,
        ));
    }

    // Descending distance path: prove tier assignment at both sides and in
    // the reverse direction, using the same update_lod_tiers function the
    // frame path calls.
    runtime
        .portable_personas_mut()
        .set_authored_groom_lod_budget_ladder(ladder)
        .unwrap();
    let mut descending = Vec::new();
    for distance in DISTANCES.into_iter().rev() {
        let position = bevy_math::Vec3::new(origin[0], origin[1], origin[2] + distance);
        runtime
            .portable_personas_mut()
            .update_lod_tiers(&scene, position);
        let tier = tier_name(runtime.portable_personas().lod_tiers()[&persona]);
        assert_eq!(tier, tier_expected(distance), "descending tier at {distance} m");
        descending.push(serde_json::json!({"distance_m": distance, "tier": tier}));
    }

    let receipt = serde_json::json!({
        "schema": "foreplay.persona.g7-2-player-capture/1",
        "round": 58,
        "scene": scene_path.to_string_lossy(),
        "document": scene.nodes[&persona].properties.get("persona_document"),
        "revision": 0,
        "runner": "cargo run -p foreplay-player --example g7_2_player_lod_capture",
        "contract": "docs/persona/gates/G7-2-tolerance-contract-round57.json",
        "budget_ladder": {"HeroLod0": ladder[0], "NearLod1": ladder[1], "CrowdLod2": ladder[2], "ImpostorLod3": ladder[3]},
        "viewport": {"width": WIDTH, "height": HEIGHT, "vertical_fov_deg": FOV_Y_DEG},
        "camera": camera_meta,
        "persona_origin": origin,
        "initial_budget": initial_budget,
        "renderer": {
            "hardware_accelerated": runtime.render_device.is_hardware_accelerated(),
            "adapter_summary": runtime.render_device.adapter_summary(),
        },
        "ascending_captures": captures,
        "descending_tiers": descending,
        "distances_m": DISTANCES,
    });
    let receipt_path = out.join("player-capture-receipt.json");
    fs::write(
        &receipt_path,
        serde_json::to_vec_pretty(&receipt).expect("receipt JSON"),
    )
    .expect("receipt must save");
    eprintln!(
        "G7-2 Player capture: {} captures -> {}",
        captures.len(),
        receipt_path.display()
    );
}
