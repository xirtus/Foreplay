// SPDX-License-Identifier: MPL-2.0
// Link the existing Player modules next to this probe in a scratch build directory.
mod portable_persona;

use std::{fs, path::PathBuf};

use bevy_math::Vec3;
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_render::{
    ClusteredLight3D, PerspectiveCamera3D, UnifiedRenderFrameInput, WgpuRenderDevice,
    ZeroCopyViewportBridge,
};
use portable_persona::PortablePersonaScene;
use serde_json::{Value, json};

const CLIP: &str = "Petite Humanoit head turn";

fn vec3(value: &Value) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|index| {
        value[index].as_f64().unwrap() as f32
    }))
}

fn capture_resident_profile(
    renderer: &mut WgpuRenderDevice,
    frame: &UnifiedRenderFrameInput,
    path: &std::path::Path,
) {
    let device = renderer.device().unwrap().clone();
    let queue = renderer.queue().unwrap().clone();
    let mut viewport = ZeroCopyViewportBridge::new();
    viewport.ensure_target(&device, frame.width, frame.height);
    let presented = renderer
        .render_scene_unified_zero_copy(frame, &mut viewport)
        .unwrap();
    assert!(presented.rgba8.is_empty() && presented.hdr_rgba32f.is_empty());

    // The viewport frame itself is zero-copy. Read the viewport target only for this receipt.
    let bytes_per_row = frame.width * 4;
    assert_eq!(bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let buffer_size = (bytes_per_row * frame.height) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("petite_profile_readback"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        viewport.texture().unwrap().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(frame.height),
            },
        },
        wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));
    foreplay_render::gpu_scratch::map_and_wait_read_buffers(&device, &[&buffer]).unwrap();
    let mut pixels = Vec::new();
    foreplay_render::gpu_scratch::copy_mapped_bytes_into(
        &buffer,
        buffer_size as usize,
        &mut pixels,
    )
    .unwrap();
    image::save_buffer(
        path,
        &pixels,
        frame.width,
        frame.height,
        image::ColorType::Rgba8,
    )
    .unwrap();
    eprintln!(
        "Petite resident rest/profile: {}",
        presented.telemetry.backend
    );
}

fn main() {
    let mut arguments = std::env::args_os().skip(1);
    let root = PathBuf::from(arguments.next().expect("Petite study directory"));
    let input = PathBuf::from(arguments.next().expect("posed GLB source"));
    let verify_source_blend =
        arguments.next().as_deref() == Some(std::ffi::OsStr::new("--source-blend"));
    let receipt: Value =
        serde_json::from_slice(&fs::read(root.join("Pose receipt.json")).unwrap()).unwrap();
    let center = vec3(&receipt["source_placement"]["center"]);
    let height = receipt["source_placement"]["height"].as_f64().unwrap() as f32;
    let target = vec3(&receipt["camera"]["target"]);
    let fov = receipt["camera"]["fov"].as_f64().unwrap() as f32;
    let distance = receipt["camera"]["distance"].as_f64().unwrap() as f32;

    let id = NodeId::new(1, 1).unwrap();
    let node = IrNode {
        id,
        name: "Petite 01".into(),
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
            ("position".into(), IrValue::Vec3(center.to_array())),
            ("scale".into(), IrValue::Vec3([height; 3])),
        ]
        .into(),
        groups: vec!["persona".into()],
    };
    let mut scene = IrScene::new("Petite appearance and head turn");
    scene.nodes.insert(id, node);
    let native = PortablePersonaScene::load(&root.join("Scene.fscn"), &scene).unwrap();
    let character = &native.instances()[&id];
    assert_eq!(character.revision, 0);
    assert_eq!(character.selected_clip(), Some(CLIP));
    assert_eq!(character.source_skins, 3);
    assert_eq!(character.source_clips, 1);

    let glb = gltf::Gltf::open(input).unwrap();
    let binary = glb.blob.as_deref().unwrap();
    let data = glb
        .nodes()
        .flat_map(|node| {
            let name = node.name().unwrap().to_owned();
            node.mesh().into_iter().flat_map(move |mesh| {
                let name = name.clone();
                mesh.primitives()
                    .map(move |primitive| (name.clone(), primitive))
            })
        })
        .collect::<Vec<_>>();
    let mut renderer = WgpuRenderDevice::new_or_fallback();
    let angles = [
        ("front", 0.0_f32),
        ("profile", std::f32::consts::FRAC_PI_2),
        ("three-quarter", std::f32::consts::FRAC_PI_4),
    ];
    let mut coverage = Vec::new();
    let mut baseline = Vec::new();

    for (time, phase) in [(0.0, "rest"), (1.0, "head-turn"), (2.0, "return")] {
        let draws = native
            .draws(&scene.nodes[&id], time)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(draws.len(), data.len());
        assert_eq!(draws.len(), 18);
        for (index, (draw, (name, primitive))) in draws.iter().zip(&data).enumerate() {
            let read = primitive.reader(|buffer| (buffer.index() == 0).then_some(binary));
            let uv: Vec<_> = read.read_tex_coords(0).unwrap().into_f32().collect();
            let indices: Vec<_> = read.read_indices().unwrap().into_u32().collect();
            assert_eq!(
                draw.item.vertices.len(),
                uv.len(),
                "{name} vertex count changed"
            );
            assert!(
                draw.item
                    .vertices
                    .iter()
                    .zip(uv)
                    .all(|(out, source)| out.uv == source),
                "{name} UVs changed"
            );
            let mut source_triangles = indices.chunks_exact(3);
            for triangle in draw.item.indices.chunks_exact(3) {
                assert!(
                    source_triangles.any(|source| source == triangle),
                    "{name} triangle order or topology changed"
                );
            }
            let source_material = primitive.material();
            let mode = source_material.alpha_mode();
            if mode == gltf::material::AlphaMode::Opaque
                || (verify_source_blend && mode == gltf::material::AlphaMode::Blend)
            {
                assert_eq!(
                    draw.item.indices, indices,
                    "{name} source triangles were dropped"
                );
            }
            let points: Vec<_> = draw
                .item
                .vertices
                .iter()
                .map(|vertex| (Vec3::from_array(vertex.position) * height + center).to_array())
                .collect();
            let changed_mm = if time == 0.0 {
                baseline.push(points.clone());
                0.0
            } else {
                let neutral: &Vec<[f32; 3]> = &baseline[index];
                points
                    .iter()
                    .zip(neutral)
                    .map(|(&point, &before)| {
                        Vec3::from_array(point).distance(Vec3::from_array(before)) * 1000.0
                    })
                    .fold(0.0_f32, f32::max)
            };
            if phase == "return" {
                assert!(changed_mm < 0.003, "{name} failed to return to rest");
            } else if phase == "head-turn" {
                if matches!(name.as_str(), "Sand track shorts" | "Sand crop top") {
                    assert!(
                        changed_mm < 0.003,
                        "{name} changed under an isolated head turn"
                    );
                } else {
                    assert!(changed_mm > 0.5, "{name} detached from the animated head");
                }
            }
            if name == "Fitted body" {
                let bytes: Vec<_> = points
                    .into_iter()
                    .flatten()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                fs::write(root.join(format!("Persona-{phase}-body.f32")), bytes).unwrap();
            }
            coverage.push(json!({
                "phase": phase, "node": name, "material": source_material.name(),
                "vertices": draw.item.vertices.len(), "source_triangles": indices.len() / 3,
                "presented_triangles": draw.item.indices.len() / 3,
                "source_alpha_mode": format!("{mode:?}"), "maximum_change_mm": changed_mm,
                "base_color_map": draw.maps.as_ref().is_some_and(|map| map.albedo.is_some()),
                "normal_map": draw.maps.as_ref().is_some_and(|map| map.normal.is_some()),
                "roughness_map": draw.maps.as_ref().is_some_and(|map| map.roughness.is_some()),
            }));
        }
        if phase == "return" {
            continue;
        }
        for (view, angle) in angles {
            let eye = target + Vec3::new(angle.sin() * distance, 0.0, angle.cos() * distance);
            let mut camera = PerspectiveCamera3D::new(eye, fov, 1.0);
            camera.near = 0.05;
            camera.far = 20.0;
            camera.look_at(target, Vec3::Y);
            let mut frame = UnifiedRenderFrameInput::new(640, 640, camera);
            frame.config.enable_ssgi = false;
            frame.config.enable_ssr = false;
            frame.config.enable_volumetric_fog = false;
            frame.lights.push(ClusteredLight3D::directional(
                [-0.27, -0.62, -0.85],
                [1.0, 0.96, 0.92],
                2.1,
                false,
            ));
            for draw in &draws {
                frame.draw_items.push(draw.item.clone());
                frame.imported_pbr_textures.push(draw.maps.clone());
            }
            let image = renderer.render_scene_unified_hdr(&frame).unwrap();
            image::save_buffer(
                root.join(format!("Persona-{phase}-{view}.png")),
                &image.rgba8,
                640,
                640,
                image::ColorType::Rgba8,
            )
            .unwrap();
            eprintln!("Petite {phase}/{view}: {}", image.telemetry.backend);
            if verify_source_blend && phase == "rest" && view == "profile" {
                capture_resident_profile(
                    &mut renderer,
                    &frame,
                    &root.join("Persona-resident-rest-profile.png"),
                );
            }
        }
    }
    fs::write(
        root.join("Persona draw receipt.json"),
        serde_json::to_vec_pretty(&coverage).unwrap(),
    )
    .unwrap();
}
