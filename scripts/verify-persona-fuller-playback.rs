// SPDX-License-Identifier: MPL-2.0
// Link the built Player library for a matched-camera native renderer probe.

use std::{fs, path::PathBuf};

use bevy_math::Vec3;
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::{
    portable_persona::PortablePersonaScene,
    runtime::{PlayerRuntime, create_ir_node},
};
use serde_json::{Value, json};

fn main() {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .expect("fuller comparison directory"),
    );
    for label in ["Old Fat Lady", "Fat Man"] {
        let dir = root.join(label);
        let scene_path = dir.join("Scene.fscn");
        let mut scene = IrScene::from_fscn_str(&fs::read_to_string(&scene_path).unwrap()).unwrap();
        let character = PortablePersonaScene::load(&scene_path, &scene).unwrap();
        let instance = character.instances().values().next().unwrap();
        assert_eq!(instance.selected_clip(), Some("Fuller identity head turn"));
        assert_eq!(instance.source_clips, 1);
        assert_eq!(instance.source_skins, 1);
        let receipt: Value =
            serde_json::from_slice(&fs::read(dir.join("Source receipt.json")).unwrap()).unwrap();
        let config = &receipt["camera"];
        let target = Vec3::from_array(std::array::from_fn(|i| {
            config["target"][i].as_f64().unwrap() as f32
        }));
        let distance = config["distance"].as_f64().unwrap() as f32;
        let fov = config["fov"].as_f64().unwrap();
        let camera_id = NodeId::new(2, 1).unwrap();
        let mut camera = create_ir_node(camera_id, "Matched camera", "Camera3D");
        camera
            .properties
            .insert("target".into(), IrValue::Vec3(target.to_array()));
        camera.properties.insert("fov".into(), IrValue::F64(fov));
        scene.nodes.insert(camera_id, camera);
        for (index, direction, energy) in
            [(3, [-0.24, -0.59, -1.0], 2.2), (4, [0.8, -0.1, 0.5], 0.95)]
        {
            let id = NodeId::new(index, 1).unwrap();
            let mut light = create_ir_node(id, "Comparison light", "DirectionalLight3D");
            light
                .properties
                .insert("direction".into(), IrValue::Vec3(direction));
            light
                .properties
                .insert("light_energy".into(), IrValue::F64(energy));
            light
                .properties
                .insert("shadow_enabled".into(), IrValue::Bool(false));
            scene.nodes.insert(id, light);
        }
        let mut player = PlayerRuntime::new(scene);
        player.set_portable_personas(character);
        let mut render_receipt = Vec::new();
        for (phase, ticks) in [("rest", 0), ("head-turn", 120), ("return", 120)] {
            if ticks != 0 {
                player.run_headless_ticks(ticks, 1.0 / 120.0);
            }
            for (view, angle) in [
                ("front", 0.0f32),
                ("profile", 90.0),
                ("three-quarter", 45.0),
            ] {
                if phase == "return" && view != "front" {
                    continue;
                }
                let radians = angle.to_radians();
                let origin = target + distance * Vec3::new(radians.sin(), 0.0, radians.cos());
                player
                    .scene_tree
                    .active_scene
                    .nodes
                    .get_mut(&camera_id)
                    .unwrap()
                    .properties
                    .insert("position".into(), IrValue::Vec3(origin.to_array()));
                let result = player.render_offscreen_unified_hdr(640, 640).unwrap();
                assert!(result.used_hardware_gpu);
                image::save_buffer(
                    dir.join(format!("Player-{phase}-{view}.png")),
                    &result.rgba8,
                    640,
                    640,
                    image::ColorType::Rgba8,
                )
                .unwrap();
                render_receipt
                    .push(json!({"phase":phase,"view":view,"backend":result.telemetry.backend}));
                eprintln!("{label}/{phase}/{view}");
            }
        }
        fs::write(
            dir.join("Native render receipt.json"),
            serde_json::to_vec_pretty(&render_receipt).unwrap(),
        )
        .unwrap();
    }
}
