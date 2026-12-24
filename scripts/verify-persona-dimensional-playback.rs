// SPDX-License-Identifier: MPL-2.0
// Build against the local Foreplay Player dependencies. See the dimensional body study runbook.

mod portable_persona;

use std::{fs, path::PathBuf};

use bevy_math::Vec3;
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_render::{
    ClusteredLight3D, PerspectiveCamera3D, UnifiedRenderFrameInput, WgpuRenderDevice,
};
use portable_persona::PortablePersonaScene;

const CLIP: &str = "Humanoit dimensional flex";

fn main() {
    let mut arguments = std::env::args_os().skip(1);
    let root = PathBuf::from(arguments.next().expect("variant root directory"));
    let mut cases = Vec::new();
    let mut render_all = false;
    let mut verify_portrait = false;
    for argument in arguments {
        let argument = argument.into_string().unwrap();
        match argument.as_str() {
            "--render" => render_all = true,
            "--portrait" => verify_portrait = true,
            _ => cases.push(argument),
        }
    }
    assert!(!cases.is_empty(), "at least one variant is required");
    let mut renderer = WgpuRenderDevice::new_or_fallback();
    for name in cases {
        let folder = root.join(&name);
        let id = NodeId::new(1, 1).unwrap();
        let node = IrNode {
            id,
            name: name.clone(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties: [
                (
                    "persona_document".into(),
                    IrValue::String("Character.persona.json".into()),
                ),
                ("persona_document_revision".into(), IrValue::I64(0)),
                ("persona_clip".into(), IrValue::String(CLIP.into())),
                ("persona_clip_loop".into(), IrValue::Bool(false)),
                ("position".into(), IrValue::Vec3([0.0, 0.89, 0.0])),
                ("scale".into(), IrValue::Vec3([1.78; 3])),
            ]
            .into(),
            groups: vec!["persona".into()],
        };
        let mut scene = IrScene::new(&name);
        scene.nodes.insert(id, node);
        let scene_path = folder.join("Scene.fscn");
        let loaded = PortablePersonaScene::load(&scene_path, &scene).unwrap();
        assert_eq!(loaded.instances()[&id].selected_clip(), Some(CLIP));

        let mut rest = Vec::new();
        for (frame, label) in ["rest", "flex", "counterflex", "return"]
            .into_iter()
            .enumerate()
        {
            let draws = loaded
                .draws(&scene.nodes[&id], frame as f64)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(draws.len(), 3, "expected one body and two separate eyes");
            let body = draws
                .iter()
                .find(|draw| draw.item.vertices.len() == 56_742)
                .unwrap();
            let points: Vec<_> = body
                .item
                .vertices
                .iter()
                .map(|vertex| vertex.position)
                .collect();
            if frame == 0 {
                rest = points.clone();
            }
            if frame > 0 {
                let motion = points
                    .iter()
                    .zip(&rest)
                    .map(|(&now, &before)| Vec3::from_array(now).distance(Vec3::from_array(before)))
                    .fold(0.0_f32, f32::max);
                if frame == 3 {
                    assert!(motion < 3e-6, "{name}: return drift {motion}");
                } else {
                    assert!(motion > 0.02, "{name}: no arm flex at {label}");
                }
            }
            for (index, draw) in draws.iter().enumerate() {
                let bytes: Vec<_> = draw
                    .item
                    .vertices
                    .iter()
                    .flat_map(|vertex| vertex.position)
                    .flat_map(f32::to_le_bytes)
                    .collect();
                fs::write(folder.join(format!("{label}-{index}.f32")), bytes).unwrap();
            }
            if (render_all
                || matches!(
                    name.as_str(),
                    "neutral" | "arms-long-mid" | "narrow-shoulders-long-arms"
                ))
                && matches!(label, "rest" | "flex")
            {
                for (view, camera_position) in [
                    ("front", Vec3::new(0.0, 0.95, 3.18)),
                    ("profile", Vec3::new(3.18, 0.95, 0.0)),
                ] {
                    let mut camera = PerspectiveCamera3D::new(camera_position, 35.0, 1.0);
                    camera.look_at(Vec3::new(0.0, 0.89, 0.0), Vec3::Y);
                    let mut input = UnifiedRenderFrameInput::new(480, 480, camera);
                    input.config.enable_ssgi = false;
                    input.config.enable_ssr = false;
                    input.config.enable_volumetric_fog = false;
                    input.lights.push(ClusteredLight3D::directional(
                        [-0.25, -0.6, -1.0],
                        [1.0, 0.96, 0.93],
                        2.0,
                        false,
                    ));
                    for draw in &draws {
                        input.draw_items.push(draw.item.clone());
                        input.imported_pbr_textures.push(draw.maps.clone());
                    }
                    let image = renderer.render_scene_unified_hdr(&input).unwrap();
                    eprintln!("{name}/{label}/{view}: {}", image.telemetry.backend);
                    image::save_buffer(
                        folder.join(format!("{label}-{view}.png")),
                        &image.rgba8,
                        480,
                        480,
                        image::ColorType::Rgba8,
                    )
                    .unwrap();
                }
            }
        }
        if verify_portrait {
            for control in [
                "jaw_width_wider",
                "jaw_width_narrower",
                "nose_width_wider",
                "nose_width_narrower",
            ] {
                let name = format!("face/{control}");
                scene.nodes.get_mut(&id).unwrap().properties.insert(
                    "persona_live_controls".into(),
                    IrValue::Map([(name.clone(), IrValue::F64(0.8))].into()),
                );
                let tuned = PortablePersonaScene::load(&scene_path, &scene).unwrap();
                assert_eq!(tuned.instances()[&id].controls[&name], 0.8);
                for time in [0.0, 1.0] {
                    let before = loaded.draws(&scene.nodes[&id], time).unwrap();
                    let after = tuned.draws(&scene.nodes[&id], time).unwrap();
                    for (before, after) in before.zip(after) {
                        let vertices = before.item.vertices.len();
                        let movement = before.item.vertices.iter().zip(&after.item.vertices).map(
                            |(original, adjusted)| {
                                Vec3::from_array(original.position)
                                    .distance(Vec3::from_array(adjusted.position))
                            },
                        );
                        let maximum = movement.fold(0.0_f32, f32::max);
                        if vertices == 56_742 {
                            assert!(maximum > 0.0001, "{name} does not move the face");
                            eprintln!("{name} time {time}: maximum movement {maximum:.8}");
                        } else {
                            assert_eq!(maximum, 0.0, "{name} moved an independent eye");
                        }
                    }
                }
            }
        }
        eprintln!(
            "{name}: Player reopened the pinned source and completed both flex keys and return"
        );
    }
}
