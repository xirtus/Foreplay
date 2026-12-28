// SPDX-License-Identifier: MPL-2.0
//! Hardware inspection of TerrainForge ground before a storm and during recovery.
//! Use the ecology atlas seed, meteorology and scale. No placement overlays are
//! drawn, so a changed silhouette cannot come from foliage or a different camera.
use std::{error::Error, fs, path::Path};

use bevy_math::{Mat4, Vec3};
use foreplay_core::causal_field::WorldField;
use foreplay_ir::IrScene;
use foreplay_player::runtime::PlayerRuntime;
use foreplay_render::{HardwareDrawItem3D, HardwareVertex3D, PerspectiveCamera3D};
use foreplay_terrain::{
    LivingWeatheringConfig,
    contact_trail::ContactTrail,
    landform::{GameMap, MapConfig, MapPlace, succession::SuccessionStep},
};
use serde_json::json;

fn ground(map: &GameMap) -> HardwareDrawItem3D {
    let h = map.height_field();
    let mut vertices = Vec::with_capacity(h.data.len());
    let mut indices = Vec::with_capacity(6 * h.data.len());
    let mut roughness = 0.;
    for z in 0..h.height {
        for x in 0..h.width {
            let p = h.cell_world_pos(x, z);
            let i = z * h.width + x;
            let albedo = map.ground.albedo[i as usize];
            roughness += map.ground.roughness.get_f32(x, z);
            vertices.push(HardwareVertex3D {
                position: [p.x, h.data[i as usize], p.y],
                normal: h.normal_at_cell(x, z).to_array(),
                color: albedo.extend(1.).to_array(),
                ..Default::default()
            });
            if x + 1 < h.width && z + 1 < h.height {
                let j = i + h.width;
                indices.extend([i, j, i + 1, i + 1, j, j + 1]);
            }
        }
    }
    HardwareDrawItem3D {
        vertices,
        indices,
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.; 4],
        roughness: roughness / h.data.len() as f32,
        metallic: 0.,
        emission: [0.; 3],
        skin_palette_index: None,
        cast_shadows: true,
    }
}

pub(crate) fn gallery(output: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir(output)?;
    let mut player = PlayerRuntime::new(IrScene::new("Ground inspection"));
    crate::showcase_draw::report_adapter(&player.render_device);
    let mut receipts = Vec::new();
    let field = WorldField::new(0.5);
    let trail = ContactTrail::new(Default::default())?;
    for place in MapPlace::ALL {
        let mut map = MapConfig {
            cells: 192,
            size_m: 480.,
            seed: 7,
            ..MapConfig::new(place)
        }
        .grow()?;
        let mut history = map.succession();
        let center = Vec3::new(240., map.height(240., 240.), 240.);
        let mut camera =
            PerspectiveCamera3D::new(center + Vec3::new(0., 215., 210.), 29., 16. / 9.);
        camera.near = 2.;
        camera.far = 1100.;
        camera.look_at(center, Vec3::Y);
        let mut previous = Vec::new();
        for (phase, days) in [("initial", 0.), ("storm", 1.), ("recovery", 90.)] {
            let mut report = Default::default();
            if days > 0. {
                let mut weather = LivingWeatheringConfig {
                    cut_erodibility: 0.025,
                    shoulder_erodibility: 0.0075,
                    ..Default::default()
                };
                if phase == "recovery" {
                    weather.iterations = 0;
                }
                report = map.advance_succession(
                    &mut history,
                    &field,
                    &trail,
                    1,
                    &SuccessionStep {
                        days,
                        seed: 44,
                        weather,
                    },
                )?;
                if (phase == "storm" && !(report.eroded_m3 > 0. && report.grass_delta_m2 < 0.))
                    || (phase == "recovery"
                        && !(report.eroded_m3 == 0. && report.grass_delta_m2 > 0.))
                {
                    return Err(format!("Unexpected {place:?} {phase} response {report:?}").into());
                }
            }
            let mut input = player.unified_scene_input(960, 540)?;
            input.camera = camera;
            input.prev_camera = Some(camera);
            input.config.enable_taa = false;
            input.config.enable_volumetric_fog = false;
            input.draw_items = vec![ground(&map)];
            let frame = player.render_device.render_scene_unified_hdr(&input)?;
            let covered = frame.depth_ndc.iter().filter(|&&d| d < 0.99999).count();
            let changed = frame
                .rgba8
                .chunks_exact(4)
                .zip(previous.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            if !frame.used_hardware_gpu
                || covered < 100_000
                || (!previous.is_empty() && changed == 0)
            {
                return Err(format!(
                    "Invalid {place:?} {phase} capture {covered} covered, {changed} changed"
                )
                .into());
            }
            let name = format!("{place:?}-{phase}").to_lowercase();
            image::save_buffer(
                output.join(format!("{name}.png")),
                &frame.rgba8,
                frame.width,
                frame.height,
                image::ColorType::Rgba8,
            )?;
            previous = frame.rgba8;
            let receipt =
                json!({"name":name,"covered":covered,"pixels_changed":changed,"event":report});
            println!("{receipt}");
            receipts.push(receipt);
        }
    }
    fs::write(
        output.join("terrain.json"),
        serde_json::to_vec_pretty(&receipts)?,
    )?;
    Ok(())
}
