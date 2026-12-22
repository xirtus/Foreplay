// SPDX-License-Identifier: MPL-2.0
// Exercise the same clip-preview API used by the Editor's live viewport.

use std::{
    fs,
    path::{Path, PathBuf},
};

use bevy_math::Vec3;
use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_player::portable_persona::{PersonaClipFrame, PersonaClipPreview};
use foreplay_render::{
    ClusteredLight3D, PerspectiveCamera3D, UnifiedRenderFrameInput, WgpuRenderDevice,
};

fn open_scene(path: &Path) -> (Vec<u8>, IrNode, PathBuf, PersonaClipPreview) {
    let bytes = fs::read(path).unwrap();
    let scene = IrScene::from_fscn_str(std::str::from_utf8(&bytes).unwrap()).unwrap();
    let node = scene.nodes.into_values().next().unwrap();
    assert_eq!(
        node.properties.get("persona_clip"),
        Some(&IrValue::String("Humanoit dimensional flex".into()))
    );
    assert_eq!(
        node.properties.get("persona_document_revision"),
        Some(&IrValue::I64(0))
    );
    let Some(IrValue::String(document_name)) = node.properties.get("persona_document") else {
        panic!("the fixture must pin its character revision");
    };
    let document = path.with_file_name(document_name);
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&document).unwrap()).unwrap();
    let source = document.with_file_name(manifest["source"]["relative_path"].as_str().unwrap());
    let preview = PersonaClipPreview::open(Some(path), &source, &node).unwrap();
    (bytes, node, source, preview)
}

fn points(folder: &Path, phase: &str, frame: &PersonaClipFrame) {
    assert_eq!(frame.meshes.len(), 3);
    assert!(frame.groom.is_none());
    for (part, (mesh, _)) in frame.meshes.iter().enumerate() {
        let bytes = mesh
            .vertices
            .iter()
            .flat_map(|vertex| vertex.position)
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        fs::write(folder.join(format!("{phase}-{part}.f32")), bytes).unwrap();
    }
}

fn captures(renderer: &mut WgpuRenderDevice, folder: &Path, phase: &str, frame: PersonaClipFrame) {
    for (view, position) in [
        ("front", Vec3::new(0.0, 0.95, 3.18)),
        ("profile", Vec3::new(3.18, 0.95, 0.0)),
    ] {
        let mut camera = PerspectiveCamera3D::new(position, 35.0, 1.0);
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
        (input.draw_items, input.imported_pbr_textures) = frame.meshes.iter().cloned().unzip();
        let image = renderer.render_scene_unified_hdr(&input).unwrap();
        assert!(image.used_hardware_gpu, "the comparison requires hardware");
        image::save_buffer(
            folder.join(format!("{phase}-{view}.png")),
            &image.rgba8,
            480,
            480,
            image::ColorType::Rgba8,
        )
        .unwrap();
        println!("{phase}/{view}: {}", image.telemetry.backend);
    }
}

fn step(preview: &mut PersonaClipPreview, frame: &mut u32, end: u32) {
    while *frame < end {
        preview.advance(1.0 / 32.0);
        *frame += 1;
    }
    assert_eq!(preview.elapsed_seconds(), f64::from(end) / 32.0);
}

fn main() {
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    assert_eq!(
        arguments.len(),
        4,
        "studio-scene neutral-scene reference-scene output"
    );
    let output = Path::new(&arguments[3]);
    fs::create_dir(output).unwrap();
    let mut renderer = WgpuRenderDevice::new_or_fallback();
    for (index, label) in ["Studio revision", "Neutral", "Calibrated reference"]
        .into_iter()
        .enumerate()
    {
        let path = Path::new(&arguments[index]);
        let folder = output.join(label);
        fs::create_dir(&folder).unwrap();
        let (bytes, node, source, mut preview) = open_scene(path);
        let original = preview.frame(&node).unwrap();
        let mut frame_clock = 0;
        for (phase, end) in [("rest", 0), ("mid-flex", 16), ("flex", 32), ("return", 96)] {
            step(&mut preview, &mut frame_clock, end);
            let frame = preview.frame(&node).unwrap();
            for ((mesh, _), (rest, _)) in frame.meshes.iter().zip(&original.meshes) {
                assert_eq!(mesh.indices, rest.indices);
                assert_eq!(mesh.vertices.len(), rest.vertices.len());
                assert!(
                    mesh.vertices
                        .iter()
                        .zip(&rest.vertices)
                        .all(|(a, b)| a.uv == b.uv)
                );
                if phase == "return" {
                    assert!(mesh.vertices.iter().zip(&rest.vertices).all(|(a, b)| {
                        Vec3::from_array(a.position).distance(Vec3::from_array(b.position)) < 3.0e-6
                    }));
                }
            }
            points(&folder, phase, &frame);
            if index != 2 && matches!(phase, "rest" | "mid-flex" | "flex") {
                println!("{label} at {} seconds", preview.elapsed_seconds());
                captures(&mut renderer, &folder, phase, frame);
            }
        }

        if index == 0 {
            let mut edited = node.clone();
            edited.properties.insert(
                "persona_live_controls".into(),
                IrValue::Map([("face/jaw_width_wider".into(), IrValue::F64(0.8))].into()),
            );
            let mut jaw_preview = PersonaClipPreview::open(Some(path), &source, &edited).unwrap();
            let mut jaw_clock = 0;
            points(&folder, "rest-jaw", &jaw_preview.frame(&edited).unwrap());
            step(&mut jaw_preview, &mut jaw_clock, 16);
            points(
                &folder,
                "mid-flex-jaw",
                &jaw_preview.frame(&edited).unwrap(),
            );
            step(&mut jaw_preview, &mut jaw_clock, 32);
            points(&folder, "flex-jaw", &jaw_preview.frame(&edited).unwrap());
        }
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
}
