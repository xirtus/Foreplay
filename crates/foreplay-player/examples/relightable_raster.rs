// SPDX-License-Identifier: MPL-2.0
//! Cook and relight a fixed gallery through the clustered HDR raster path.

use std::error::Error;
use std::fs::{self, File};
use std::io::Read;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::Instant;

use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::runtime::create_ir_node;
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::gi_probes::GiEnvironment;
use foreplay_render::lightmapper_bake::{
    CookedRelightableProbes, LightmapBakeConfig, LightmapBakeInput, LightmapEmitterGroup,
    LightmapLight, LightmapTriangle, TetrahedralProbeVolume, bake_relightable_lightmap_cpu,
};
use foreplay_render::wgpu_backend::{
    HardwareDrawItem3D, HardwareHdrFrameOutput, HardwareSceneConfig, WgpuRenderDevice,
};
use image::{Rgba, RgbaImage, imageops};

const WIDTH: u32 = 540;
const HEIGHT: u32 = 360;
const GAP: u32 = 12;
const CAMERA_POSITION: Vec3 = Vec3::new(0.80, 2.28, 6.55);
const CAMERA_TARGET: Vec3 = Vec3::new(-0.05, 1.16, -0.24);
const CAMERA_FOV: f32 = 44.0;

fn gallery() -> Vec<HardwareDrawItem3D> {
    let block = |position, scale, color| {
        HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_scale_rotation_translation(scale, bevy_math::Quat::IDENTITY, position),
            color,
            0.92,
            0.0,
        )
    };
    let plaster = [0.69, 0.68, 0.64, 1.0];
    let stone = [0.79, 0.77, 0.70, 1.0];
    vec![
        block(
            Vec3::new(0.0, -0.11, 0.0),
            Vec3::new(6.1, 0.22, 4.6),
            [0.43, 0.44, 0.47, 1.0],
        ),
        block(
            Vec3::new(0.0, 1.57, -2.28),
            Vec3::new(6.1, 3.18, 0.16),
            plaster,
        ),
        block(
            Vec3::new(-2.98, 1.57, -0.25),
            Vec3::new(0.16, 3.18, 4.10),
            plaster,
        ),
        block(
            Vec3::new(2.98, 1.57, -0.25),
            Vec3::new(0.16, 3.18, 4.10),
            plaster,
        ),
        block(
            Vec3::new(-1.54, 0.42, -0.24),
            Vec3::new(0.83, 0.84, 0.83),
            stone,
        ),
        block(
            Vec3::new(0.04, 0.26, -0.36),
            Vec3::new(0.91, 0.52, 0.87),
            stone,
        ),
        block(
            Vec3::new(0.04, 0.88, -0.36),
            Vec3::new(0.43, 0.72, 0.43),
            plaster,
        ),
        block(
            Vec3::new(1.38, 0.53, -0.55),
            Vec3::new(0.70, 1.06, 0.77),
            stone,
        ),
        block(
            Vec3::new(0.0, 0.15, 1.08),
            Vec3::new(1.70, 0.30, 0.68),
            [0.49, 0.51, 0.55, 1.0],
        ),
    ]
}

fn bake_input(axis: u32) -> LightmapBakeInput {
    // Use the same positions, normals, and diffuse colors as the raster gallery. UV charts are
    // unused by the cooked SH9 output, but a small atlas still allows the shared bake entry point.
    let mut triangles = Vec::new();
    for draw in gallery() {
        let normal_matrix = draw.model_matrix.inverse().transpose();
        for indices in draw.indices.chunks_exact(3) {
            let vertices = [indices[0], indices[1], indices[2]].map(|i| draw.vertices[i as usize]);
            triangles.push(LightmapTriangle::new(
                vertices.map(|v| {
                    draw.model_matrix
                        .transform_point3(Vec3::from_array(v.position))
                }),
                vertices.map(|v| normal_matrix.transform_vector3(Vec3::from_array(v.normal))),
                vertices.map(|v| Vec2::from_array(v.uv)),
                triangles.len() as u32,
                [
                    draw.albedo_color[0],
                    draw.albedo_color[1],
                    draw.albedo_color[2],
                ],
                draw.emission,
                false,
            ));
        }
    }
    LightmapBakeInput {
        config: LightmapBakeConfig {
            width: 4,
            height: 4,
            samples_per_texel: 128,
            sky_color: [0.39, 0.46, 0.62],
            sky_energy: 0.16,
            dilation_radius_px: 0,
            denoise_enabled: false,
            ..LightmapBakeConfig::default()
        },
        triangles,
        lights: vec![
            LightmapLight::point(Vec3::new(-1.75, 2.56, 1.18), 7.0, [1.0, 0.36, 0.10], 31.0),
            LightmapLight::point(Vec3::new(1.82, 2.55, 1.05), 7.0, [0.15, 0.51, 1.0], 31.0),
        ],
        probe_volume: Some(TetrahedralProbeVolume::new(
            Vec3::new(-2.90, 0.11, -2.12),
            Vec3::new(2.90, 3.0, 2.08),
            [axis; 3],
            0.0,
        )),
    }
}

fn cook(path: &Path, axis: u32) -> Result<(), Box<dyn Error>> {
    if !(2..=32).contains(&axis) {
        return Err("probe grid axis must be between 2 and 32".into());
    }
    let groups = [
        LightmapEmitterGroup {
            light_indices: &[0],
            emissive_triangle_indices: &[],
        },
        LightmapEmitterGroup {
            light_indices: &[1],
            emissive_triangle_indices: &[],
        },
    ];
    let start = Instant::now();
    let cooked = bake_relightable_lightmap_cpu(&bake_input(axis), &groups)?.cook_raster_probes()?;
    let bytes = cooked.to_bytes();
    fs::write(path, &bytes)?;
    eprintln!(
        "cooked {}³ SH9 probes, {} groups, {} bytes, {:.1} ms offline",
        axis,
        cooked.group_count(),
        bytes.len(),
        start.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn export_scene(path: &Path) -> Result<(), Box<dyn Error>> {
    let generation = NonZeroU32::MIN;
    let mut scene = IrScene::new("Relightable Gallery");
    for (index, block) in gallery().into_iter().enumerate() {
        let id = NodeId {
            index: index as u32,
            generation,
        };
        let (scale, _, position) = block.model_matrix.to_scale_rotation_translation();
        let mut node = create_ir_node(id, format!("Gallery block {index}"), "MeshInstance3D");
        node.properties.extend([
            ("position".into(), IrValue::Vec3(position.to_array())),
            ("scale".into(), IrValue::Vec3(scale.to_array())),
            ("albedo_color".into(), IrValue::Color(block.albedo_color)),
            ("roughness".into(), IrValue::F64(f64::from(block.roughness))),
        ]);
        scene.nodes.insert(id, node);
    }
    let id = NodeId {
        index: scene.nodes.len() as u32,
        generation,
    };
    let mut camera = create_ir_node(id, "Gallery camera", "Camera3D");
    camera.properties.extend([
        ("position".into(), IrValue::Vec3(CAMERA_POSITION.to_array())),
        ("target".into(), IrValue::Vec3(CAMERA_TARGET.to_array())),
        ("fov".into(), IrValue::F64(f64::from(CAMERA_FOV))),
    ]);
    scene.nodes.insert(id, camera);
    fs::write(path, scene.to_fscn_string())?;
    Ok(())
}

fn render(
    device: &mut WgpuRenderDevice,
    camera: &PerspectiveCamera3D,
    gallery: &[HardwareDrawItem3D],
    probes: &CookedRelightableProbes,
    states: [[f32; 3]; 2],
) -> Result<HardwareHdrFrameOutput, Box<dyn Error>> {
    let mut gi = GiEnvironment::minimal_ambient([0.0; 3], 0.0);
    gi.lightmap_sh = Some(probes.compose_raster_volume(&states, 1.0)?);
    let frame = device.render_scene_clustered_hdr(
        WIDTH,
        HEIGHT,
        camera,
        gallery,
        &[],
        &[],
        &HardwareSceneConfig {
            gi,
            clear_color: [0.014, 0.016, 0.020, 1.0],
            ..HardwareSceneConfig::default()
        },
    )?;
    if !frame.lightmap_sh_enabled || frame.active_lights != 0 || frame.sdf_gi_cascades != 0 {
        return Err("expected raster SH9 with zero live direct lights and no SDF live GI".into());
    }
    Ok(frame)
}

fn compare(asset: &Path, png: &Path) -> Result<(), Box<dyn Error>> {
    let mut bytes = Vec::new();
    File::open(asset)?
        .take(CookedRelightableProbes::MAX_ASSET_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let probes = CookedRelightableProbes::from_bytes(&bytes)?;
    if probes.group_count() != 2 {
        return Err("expected the two-group gallery probe asset from the cook command".into());
    }
    let mut device = WgpuRenderDevice::new_or_fallback();
    if !device.is_hardware_accelerated() {
        return Err("clustered raster comparison requires a working graphics adapter".into());
    }

    let mut camera =
        PerspectiveCamera3D::new(CAMERA_POSITION, CAMERA_FOV, WIDTH as f32 / HEIGHT as f32);
    camera.look_at(CAMERA_TARGET, Vec3::Y);
    let gallery = gallery();
    let warm = render(
        &mut device,
        &camera,
        &gallery,
        &probes,
        [[1.0; 3], [0.0; 3]],
    )?;
    let cool = render(
        &mut device,
        &camera,
        &gallery,
        &probes,
        [[0.0; 3], [1.0; 3]],
    )?;
    let mut peak_delta = 0.0_f32;
    let mut squares = 0.0_f64;
    for (warm, cool) in warm
        .hdr_rgba32f
        .chunks_exact(4)
        .zip(cool.hdr_rgba32f.chunks_exact(4))
    {
        for channel in 0..3 {
            let delta = (warm[channel] - cool[channel]).abs();
            if !delta.is_finite() {
                return Err("comparison produced nonfinite HDR values".into());
            }
            peak_delta = peak_delta.max(delta);
            squares += f64::from(delta).powi(2);
        }
    }
    if peak_delta < 0.01 {
        return Err("cooked lighting switch did not change the raster scene".into());
    }
    let warm_image =
        RgbaImage::from_raw(WIDTH, HEIGHT, warm.rgba8).ok_or("invalid warm frame dimensions")?;
    let cool_image =
        RgbaImage::from_raw(WIDTH, HEIGHT, cool.rgba8).ok_or("invalid cool frame dimensions")?;
    let mut comparison = RgbaImage::from_pixel(2 * WIDTH + GAP, HEIGHT, Rgba([23, 24, 27, 255]));
    imageops::replace(&mut comparison, &warm_image, 0, 0);
    imageops::replace(&mut comparison, &cool_image, i64::from(WIDTH + GAP), 0);
    comparison.save(png)?;
    let rms = (squares / f64::from(WIDTH * HEIGHT * 3)).sqrt();
    eprintln!(
        "{} / {} · warm left, cool right · live lights {} · HDR peak {:.6}, RMS {:.6}",
        warm.telemetry.adapter_name, warm.telemetry.backend, warm.active_lights, peak_delta, rms
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let command = args.next();
    let asset = args.next();
    let additional = args.next();
    if args.next().is_none() {
        match (
            command
                .and_then(|command| command.into_string().ok())
                .as_deref(),
            asset,
            additional,
        ) {
            (Some("cook"), Some(asset), axis) => {
                let axis = match axis {
                    Some(axis) => axis.to_str().ok_or("grid axis must be a number")?.parse()?,
                    None => 7,
                };
                return cook(Path::new(&asset), axis);
            }
            (Some("compare"), Some(asset), Some(png)) => {
                return compare(Path::new(&asset), Path::new(&png));
            }
            (Some("scene"), Some(scene), None) => {
                return export_scene(Path::new(&scene));
            }
            (Some("--help" | "-h"), None, None) => {
                println!(
                    "relightable_raster cook <asset.fpsh9> [grid-axis]\nrelightable_raster compare <asset.fpsh9> <comparison.png>\nrelightable_raster scene <gallery.fscn>"
                );
                return Ok(());
            }
            _ => {}
        }
    }
    Err("usage: relightable_raster cook <asset.fpsh9> [grid-axis] | compare <asset.fpsh9> <comparison.png> | scene <gallery.fscn>".into())
}
