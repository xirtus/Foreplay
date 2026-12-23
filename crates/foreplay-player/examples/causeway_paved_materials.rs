// SPDX-License-Identifier: MPL-2.0
//! Compare three contact profiles through the native authored-road scene path.

use std::{error::Error, fmt::Write as _, fs, path::PathBuf};

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::{
    ROAD_TERRAIN_PROPERTY, RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain,
};
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::{PlayerRuntime, runtime::create_ir_node};
use foreplay_terrain::roads::authored::{AuthoredRoad, cook_bound_road};
use image::RgbaImage;

const START_X: f32 = -12.0;
const HALF_WIDTH: f32 = 2.1;
const FRAME_SAMPLES: u16 = 8;
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const MESH_TOLERANCE_M: f32 = 0.001;

#[derive(Clone, Copy)]
struct Witness {
    label: &'static str,
    station: f32,
    offset: f32,
}

struct Case {
    material: RoadMaterial,
    title: &'static str,
    key: &'static str,
    witnesses: &'static [Witness],
}

const CASES: [Case; 3] = [
    Case {
        material: RoadMaterial::Asphalt,
        title: "Asphalt settlement",
        key: "asphalt",
        witnesses: &[
            Witness {
                label: "upstream_flank",
                station: 4.0,
                offset: 0.0,
            },
            Witness {
                label: "settlement",
                station: 6.8,
                offset: 0.0,
            },
            Witness {
                label: "downstream_flank",
                station: 9.6,
                offset: 0.0,
            },
        ],
    },
    Case {
        material: RoadMaterial::Cobblestone,
        title: "Staggered cobble setts",
        key: "cobble",
        witnesses: &[
            Witness {
                label: "even_row_crown",
                station: 5.9787,
                offset: 0.119,
            },
            Witness {
                label: "even_row_bed",
                station: 6.0025,
                offset: 0.0,
            },
            Witness {
                label: "odd_row_crown",
                station: 6.2475,
                offset: 0.0,
            },
            Witness {
                label: "odd_row_bed",
                station: 6.2237,
                offset: 0.119,
            },
        ],
    },
    Case {
        material: RoadMaterial::CrackedConcrete,
        title: "Concrete slabs and joints",
        key: "concrete",
        witnesses: &[
            Witness {
                label: "first_panel_crown",
                station: 2.325,
                offset: 0.0,
            },
            Witness {
                label: "first_joint",
                station: 4.65,
                offset: 0.0,
            },
            Witness {
                label: "second_panel_crown",
                station: 6.975,
                offset: 0.0,
            },
            Witness {
                label: "second_joint",
                station: 9.30,
                offset: 0.0,
            },
        ],
    },
];

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("supply an output directory")?;
    fs::create_dir_all(&output)?;
    let terrain = RoadTerrain {
        width: 35,
        height: 19,
        origin_xz_m: [-17.0, -9.0],
        cell_size_m: 1.0,
        heights_m: vec![0.0; 35 * 19],
    };
    let id = NodeId::new(1, 1).unwrap();
    let mut receipt = String::from(
        "Matched native geometry probe. Flat control terrain, seed 0, identical road, camera, and lighting.\n",
    );
    let mut profiles =
        String::from("material,probe,station_m,offset_m,mesh_y_m,collider_y_m,residual_m\n");

    for case in CASES {
        let road_spec = RoadSpec {
            points_m: vec![[START_X, 0.0, 0.0], [12.0, 0.0, 0.0]],
            material: case.material,
            edges: [RoadEdgeStyle::SoftVerge; 2],
            half_width_m: HALF_WIDTH,
            shoulder_m: 0.4,
            apron_m: 1.4,
            seed: 0,
            ..RoadSpec::default()
        };
        let saved = fixture_scene(id, &terrain, &road_spec, case.title)?;
        let scene = IrScene::from_fscn_str(&saved)?;
        let saved_node = &scene.nodes[&id];
        let reopened_spec = RoadSpec::from_node(saved_node)?;
        if reopened_spec != road_spec {
            return Err(format!("{} lost its authored spec on round-trip", case.key).into());
        }
        let reopened_terrain = RoadTerrain::from_node(saved_node)?.ok_or("missing bound tile")?;
        let cooked = cook_bound_road(&reopened_terrain, &reopened_spec)?;
        let mut player = PlayerRuntime::new(scene);
        player.physics_space.step(1.0 / 60.0);

        let mut maximum_error_m = 0.0_f32;
        let mut named = Vec::with_capacity(case.witnesses.len());
        let mut probe = |label: &str, station: f32, offset: f32| -> Result<f32, Box<dyn Error>> {
            let surface = observe(&player, &cooked, id, station, offset)?;
            maximum_error_m = maximum_error_m.max((surface.cooked - surface.collider).abs());
            writeln!(
                profiles,
                "{},{label},{station:.6},{offset:.6},{:.9},{:.9},{:.9}",
                case.key, surface.cooked, surface.collider, surface.residual,
            )?;
            Ok(surface.residual)
        };

        for witness in case.witnesses {
            named.push(probe(witness.label, witness.station, witness.offset)?);
        }
        for (label, offset) in [("center_trace", 0.0), ("offset_trace", 0.119)] {
            for tick in 0..=600 {
                probe(label, 1.0 + tick as f32 * 0.02, offset)?;
            }
        }
        if maximum_error_m > MESH_TOLERANCE_M {
            return Err(
                format!("{} mesh/Rapier error was {maximum_error_m:.7} m", case.key).into(),
            );
        }
        let contrast_m = match case.material {
            RoadMaterial::Asphalt => named[0].min(named[2]) - named[1],
            RoadMaterial::Cobblestone => (named[0] - named[1]).min(named[2] - named[3]),
            RoadMaterial::CrackedConcrete => (named[0] - named[1]).min(named[2] - named[3]),
            _ => unreachable!("fixture has only the three paved materials"),
        };
        let minimum_contrast_m = if case.material == RoadMaterial::Cobblestone {
            0.008
        } else {
            0.020
        };
        if contrast_m < minimum_contrast_m {
            return Err(format!(
                "{} missing target relief. Contrast {:.3} mm, named residuals {named:?}",
                case.key,
                contrast_m * 1000.0,
            )
            .into());
        }

        let (image, backend, draws) = capture(&mut player)?;
        image.save(output.join(format!("{}.png", case.key)))?;
        fs::write(output.join(format!("{}.fscn", case.key)), saved)?;
        writeln!(
            receipt,
            "{}: witness contrast {:.3} mm; {} probes; max mesh/Rapier error {:.5} mm; {backend}; {draws} draws",
            case.key,
            contrast_m * 1000.0,
            2 * 601 + named.len(),
            maximum_error_m * 1000.0,
        )?;
        for (witness, y) in case.witnesses.iter().zip(named) {
            writeln!(
                receipt,
                "  {}: {:+.3} mm from the control crown",
                witness.label,
                y * 1000.0
            )?;
        }
    }
    fs::write(output.join("profiles.csv"), profiles)?;
    fs::write(output.join("verification.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

struct Observation {
    cooked: f32,
    collider: f32,
    residual: f32,
}

fn observe(
    player: &PlayerRuntime,
    cooked: &AuthoredRoad,
    id: NodeId,
    station: f32,
    offset: f32,
) -> Result<Observation, Box<dyn Error>> {
    let point = Vec2::new(START_X + station, offset);
    let cooked_y = cooked
        .sample_height(point)
        .ok_or("probe outside cooked tile")?;
    let hit = player
        .physics_space
        .direct_state()
        .intersect_ray(
            Vec3::new(point.x, 1.0, point.y),
            Vec3::new(point.x, -1.0, point.y),
            1,
            &[],
        )
        .ok_or("probe missed the installed collider")?;
    if hit.body_id != Some(id) || !hit.point.y.is_finite() || !cooked_y.is_finite() {
        return Err(format!("invalid support owner or height at {point:?}").into());
    }
    let relative = offset / HALF_WIDTH;
    let crown = cooked.centerline.profile.crown_height * (1.0 - relative * relative);
    Ok(Observation {
        cooked: cooked_y,
        collider: hit.point.y,
        residual: cooked_y - crown,
    })
}

fn fixture_scene(
    id: NodeId,
    terrain: &RoadTerrain,
    spec: &RoadSpec,
    title: &str,
) -> Result<String, Box<dyn Error>> {
    let mut scene = IrScene::new(title);
    spec.insert_command(id, title.into(), None)?
        .apply(&mut scene)?;
    scene
        .nodes
        .get_mut(&id)
        .unwrap()
        .properties
        .insert(ROAD_TERRAIN_PROPERTY.into(), terrain.to_value()?);
    let sun_id = NodeId::new(2, 1).unwrap();
    let mut sun = create_ir_node(sun_id, "Grazing daylight", "DirectionalLight3D");
    sun.properties
        .insert("direction".into(), IrValue::Vec3([0.8, -0.36, -0.26]));
    sun.properties
        .insert("light_energy".into(), IrValue::F64(2.4));
    scene.nodes.insert(sun_id, sun);

    let camera_id = NodeId::new(3, 1).unwrap();
    let mut camera = create_ir_node(camera_id, "Matched road-height camera", "Camera3D");
    camera
        .properties
        .insert("position".into(), IrValue::Vec3([-8.9, 0.62, -0.82]));
    camera
        .properties
        .insert("target".into(), IrValue::Vec3([-4.7, 0.02, 0.45]));
    camera.properties.insert("fov".into(), IrValue::F64(55.0));
    scene.nodes.insert(camera_id, camera);
    Ok(scene.to_fscn_string())
}

fn capture(player: &mut PlayerRuntime) -> Result<(RgbaImage, String, u32), Box<dyn Error>> {
    let mut frame = player.render_offscreen_unified_hdr(WIDTH, HEIGHT)?;
    let mut sums: Vec<u16> = frame.rgba8.iter().copied().map(u16::from).collect();
    for _ in 1..FRAME_SAMPLES {
        player.step_frame(1.0 / 60.0);
        frame = player.render_offscreen_unified_hdr(WIDTH, HEIGHT)?;
        for (sum, &color) in sums.iter_mut().zip(&frame.rgba8) {
            *sum += u16::from(color);
        }
    }
    let depth_pixels = frame
        .depth_ndc
        .iter()
        .filter(|d| d.is_finite() && **d < 0.99999)
        .count();
    if !frame.used_hardware_gpu || frame.telemetry.draw_calls == 0 || depth_pixels < 100_000 {
        return Err(format!(
            "expected visible authored terrain on the GPU: {} depth pixels",
            depth_pixels
        )
        .into());
    }
    let rgba = sums
        .into_iter()
        .map(|sum| ((sum + FRAME_SAMPLES / 2) / FRAME_SAMPLES) as u8)
        .collect();
    let image =
        RgbaImage::from_raw(frame.width, frame.height, rgba).ok_or("invalid capture size")?;
    Ok((
        image,
        frame.telemetry.backend.to_string(),
        frame.telemetry.draw_calls as u32,
    ))
}
