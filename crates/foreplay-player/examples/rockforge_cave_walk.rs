// SPDX-License-Identifier: MPL-2.0
//! Save and reopen a RockForge passage across two native terrain supports.

use std::{error::Error, fs, path::Path};

use bevy_math::{Vec2, Vec3};
use foreplay_ir::{
    EditorCommand, IrScene, IrValue, NodeId,
    flora_recipe::{FLORA_RECIPE_PROPERTY, FLORA_TREE_CLASS, FloraRecipe},
    road::{
        ROAD_NEPTUNE_STATE_PROPERTY, ROAD_SURFACE_STATE_PROPERTY, ROAD_TERRAIN_PROPERTY,
        RoadCrossingKind, RoadCrossingSpec, RoadMaterial, RoadSpec, RoadTerrain,
    },
    rock_recipe::{RockFormation, RockOutput, RockPassageSpec, RockRecipe, RockRecipeBinding},
    terrain_recipe::{
        TerrainFeature, TerrainRecipe, TerrainRecipeBinding, TerrainRockCaveBindings,
    },
};
use foreplay_physics::{CharacterBody3D, Collider3D, ShapeConfig3D};
use foreplay_player::{
    road_neptune::{RoadNeptuneGridSpec, RoadNeptuneReceiver},
    runtime::{PlayerRuntime, create_ir_node, surface_history, write_surface_history},
};
use foreplay_render::weather_surface::history::SurfaceHistory;
use foreplay_terrain::roads::{
    authored::cook_bound_network,
    surface_state::{RoadDrainOutlet, RoadRainStep, RoadSurfaceState, RoadWearEvent},
};

const fn id(index: u32) -> NodeId {
    match NodeId::new(index, 1) {
        Some(id) => id,
        None => panic!("the proof uses generation one"),
    }
}

const WEST: NodeId = id(20);
const EAST: NodeId = id(21);
const CAVE: NodeId = id(22);
const ROAD: NodeId = id(30);
const DECK: NodeId = id(31);
const CAMERA: NodeId = id(40);
const HORNBEAM: NodeId = id(43);
const HORNBEAM_ROOT: [f32; 3] = [5.4, 0.0, 2.45];
const DT: f32 = 1.0 / 60.0;
const ROAD_X: f32 = -7.2;
const SHOULDER: Vec2 = Vec2::new(ROAD_X + 0.6, -2.0);
const TREAD: Vec2 = Vec2::new(ROAD_X, -2.0);
const RECEIVER_XZ: Vec2 = Vec2::new(-8.65, -2.0);

struct Fixture {
    scene: IrScene,
    road_heights: [f32; 2],
    depth_m: f32,
    volume_m3: f64,
}

fn nearby_flora() -> FloraRecipe {
    FloraRecipe {
        height_m: 3.8,
        crown_radius_m: 1.2,
        canopy_density: 0.65,
        ..FloraRecipe::hornbeam(19037)
    }
}

fn terrain(x0: f32) -> RoadTerrain {
    let width = if x0 < 0.0 { 21 } else { 17 };
    let height = 25;
    RoadTerrain {
        width,
        height,
        origin_xz_m: [x0, -6.0],
        cell_size_m: 0.5,
        heights_m: (0..height)
            .flat_map(|_| {
                (0..width).map(move |x| {
                    let world_x = x0 + x as f32 * 0.5;
                    (3.8 - world_x.abs()).clamp(0.0, 1.1) * (2.7 / 1.1)
                })
            })
            .collect(),
    }
}

fn authored_scene() -> Result<Fixture, Box<dyn Error>> {
    let mut scene = IrScene::new("Causeway two-tile RockForge route");
    let west = terrain(-10.0);
    let east = terrain(0.0);
    for (owner, grid) in [(WEST, &west), (EAST, &east)] {
        TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![TerrainFeature::ProtectedPad {
                    id: format!("ridge-control-{}", owner.index),
                    center_xz_m: [if owner == WEST { -1.5 } else { 1.5 }, 3.5],
                    radius_m: 0.8,
                    elevation_m: 2.7,
                }],
                ..Default::default()
            },
            source: grid.clone(),
            residual_m: None,
            terrain: grid.clone(),
        }
        .insert_command(owner, format!("Terrain {}", owner.index))?
        .apply(&mut scene)?;
    }

    let road = RoadSpec {
        points_m: vec![[ROAD_X, 0.0, -4.0], [ROAD_X, 0.0, 4.0]],
        half_width_m: 0.69,
        shoulder_m: 0.27,
        apron_m: 0.45,
        material: RoadMaterial::Gravel,
        ..Default::default()
    };
    let EditorCommand::InsertNode { mut node } =
        road.insert_command(ROAD, "Causeway approach".into(), None)?
    else {
        return Err("road did not create a node".into());
    };
    node.properties
        .insert(ROAD_TERRAIN_PROPERTY.into(), west.to_value()?);
    EditorCommand::InsertNode { node }.apply(&mut scene)?;
    RoadCrossingSpec {
        start_m: [ROAD_X, 2.0, 2.4],
        end_m: [ROAD_X, 2.0, 3.6],
        half_width_m: 0.56,
        kind: RoadCrossingKind::Bridge { thickness_m: 0.25 },
    }
    .insert_command(DECK, "Independent Causeway deck".into(), &west)?
    .apply(&mut scene)?;

    let base = cook_bound_network(&west, &[road])?;
    let empty = RoadSurfaceState::from_network(&base, &[])?;
    let inlet = empty
        .samples()
        .iter()
        .min_by(|a, b| {
            Vec2::from_array(a.position_xz_m)
                .distance_squared(TREAD)
                .total_cmp(&Vec2::from_array(b.position_xz_m).distance_squared(TREAD))
        })
        .ok_or("road produced no catchment")?;
    let inlet_xz = inlet.position_xz_m;
    let outlet_y = inlet.support_y_m - 1.0;
    let mut road_state = RoadSurfaceState::from_network(
        &base,
        &[RoadDrainOutlet {
            inlet_xz_m: inlet_xz,
            receiver_xyz_m: [RECEIVER_XZ.x, outlet_y, RECEIVER_XZ.y],
        }],
    )?;
    for _ in 0..24 {
        road_state.step_water(RoadRainStep {
            dt_s: 0.25,
            rain_m_per_s: 0.004,
            infiltration_m_per_s: 0.000_1,
            evaporation_m_per_s: 0.0,
        })?;
    }
    road_state.apply_wear(RoadWearEvent {
        position_xz_m: inlet_xz,
        slip_work_j: 65_000.0,
    })?;
    let mut receiver = RoadNeptuneReceiver::new(RoadNeptuneGridSpec {
        dimensions: [4, 4],
        origin_xz_m: (RECEIVER_XZ - Vec2::splat(1.5)).to_array(),
        cell_size_m: 1.0,
        bed_y_m: outlet_y - 0.3,
        initial_depth_m: 0.002,
        max_depth_m: 0.012,
    })?;
    let queued_before = road_state.queued_outflow_m3();
    let transfer = receiver.transfer_outlet(&mut road_state, 0, [1, 1])?;
    assert!(transfer.accepted_m3 > 0.0);
    assert!((queued_before - transfer.accepted_m3 - transfer.remaining_m3).abs() < 1e-12);
    for (key, checkpoint) in [
        (
            ROAD_SURFACE_STATE_PROPERTY,
            serde_json::to_string(&road_state)?,
        ),
        (
            ROAD_NEPTUNE_STATE_PROPERTY,
            serde_json::to_string(&receiver.snapshot())?,
        ),
    ] {
        EditorCommand::SetProperty {
            node_id: ROAD,
            key: key.into(),
            old_value: None,
            new_value: Some(IrValue::String(checkpoint)),
        }
        .apply(&mut scene)?;
    }
    let deformed = road_state.deformed_network(&base)?;
    let road_heights = [TREAD, SHOULDER].map(|point| {
        deformed
            .sample_height(point)
            .expect("protected road control is inside support")
    });
    assert!(road_heights[0] < base.sample_height(TREAD).unwrap() - 0.01);

    let mut cave = RockRecipe::preset(RockFormation::Limestone, 9.0, 4.0, 14);
    cave.output = RockOutput::Tunnel;
    cave.passages = vec![RockPassageSpec {
        waypoints_m: vec![[-5.1, 0.10, 0.0], [5.1, 0.10, 0.0]],
        half_width_m: 0.92,
        headroom_m: 1.9,
        vault_rise_m: 0.20,
        flat_floor_allowance_m: 0.10,
    }];
    RockRecipeBinding {
        recipe: cave.clone(),
    }
    .insert_command(CAVE, "RockForge limestone passage".into())?
    .apply(&mut scene)?;
    TerrainRockCaveBindings {
        caves: [(CAVE, cave)].into(),
    }
    .update_command(&scene.nodes[&WEST])?
    .apply(&mut scene)?;

    let mut plant = create_ir_node(HORNBEAM, "Portal hornbeam", FLORA_TREE_CLASS);
    plant
        .properties
        .insert("position".into(), IrValue::Vec3(HORNBEAM_ROOT));
    EditorCommand::InsertNode { node: plant }.apply(&mut scene)?;
    nearby_flora()
        .update_command(&scene.nodes[&HORNBEAM])?
        .apply(&mut scene)?;

    let mut camera = create_ir_node(CAMERA, "Cave seam", "Camera3D");
    camera.properties.extend([
        ("position".into(), IrValue::Vec3([-2.6, 1.28, 0.15])),
        ("target".into(), IrValue::Vec3([1.3, 1.0, 0.0])),
        ("fov".into(), IrValue::F64(65.0)),
    ]);
    EditorCommand::InsertNode { node: camera }.apply(&mut scene)?;
    for (node, position) in [(id(41), [-1.8, 1.45, 0.0]), (id(42), [2.1, 1.48, 0.0])] {
        let mut light = create_ir_node(node, "Cave work light", "OmniLight3D");
        light.properties.extend([
            ("position".into(), IrValue::Vec3(position)),
            ("light_color".into(), IrValue::Vec3([1.0, 0.86, 0.72])),
            ("light_energy".into(), IrValue::F64(4.0)),
            ("omni_range".into(), IrValue::F64(9.0)),
            ("shadow_enabled".into(), IrValue::Bool(false)),
        ]);
        EditorCommand::InsertNode { node: light }.apply(&mut scene)?;
    }
    Ok(Fixture {
        scene,
        road_heights,
        depth_m: transfer.depth_m,
        volume_m3: transfer.accepted_m3,
    })
}

fn verify(
    fixture: &Fixture,
    reopened: IrScene,
    capture: Option<&Path>,
) -> Result<String, Box<dyn Error>> {
    assert_eq!(
        TerrainRockCaveBindings::from_node(&reopened.nodes[&WEST])?
            .caves
            .len(),
        1
    );
    assert!(
        TerrainRockCaveBindings::from_node(&reopened.nodes[&EAST])?
            .caves
            .is_empty()
    );
    let plant = reopened
        .nodes
        .get(&HORNBEAM)
        .ok_or("saved portal hornbeam is missing")?;
    let recipe = FloraRecipe::from_node(plant)?.ok_or("saved portal hornbeam recipe is missing")?;
    assert_eq!(recipe, nearby_flora());
    assert_eq!(plant.properties["position"], IrValue::Vec3(HORNBEAM_ROOT));
    let mut player = PlayerRuntime::new(reopened);
    let diagnostics = player.authored_terrain_diagnostics();
    if !diagnostics.is_empty() {
        return Err(format!("native terrain rejected the fixture: {diagnostics:?}").into());
    }
    let supports: Vec<_> = player.authored_cave_supports().collect();
    assert_eq!(supports.len(), 2, "{supports:?}");
    assert!(
        supports
            .iter()
            .any(|&(owner, count)| owner == ROAD && count > 0)
    );
    assert!(
        supports
            .iter()
            .any(|&(owner, count)| owner == EAST && count > 0)
    );
    for &(owner, render_triangles) in &supports {
        let collider =
            &player.physics_space.colliders[player.physics_space.node_to_collider[&owner]];
        let support = collider
            .shape()
            .as_trimesh()
            .expect("native cave support is a TriMesh");
        assert_eq!(support.indices().len(), render_triangles);
    }
    assert!(player.physics_space.get_body_position(CAVE).is_none());

    player.physics_space.step(DT);
    let ray = |xz: Vec2, from: f32, to: f32| {
        player
            .physics_space
            .direct_state()
            .intersect_ray(
                Vec3::new(xz.x, from, xz.y),
                Vec3::new(xz.x, to, xz.y),
                1,
                &[],
            )
            .expect("native Rapier mesh intersects support witness")
    };
    let mut seam = Vec::new();
    for (x, expected) in [(-0.20, ROAD), (0.20, EAST)] {
        let floor = ray(Vec2::new(x, 0.0), 1.55, -0.5);
        let ceiling = ray(Vec2::new(x, 0.0), 1.55, 3.0);
        assert_eq!(floor.body_id, Some(expected));
        assert_eq!(ceiling.body_id, Some(expected));
        assert!(floor.point.y.abs() < 0.04, "{floor:?}");
        assert!(ceiling.point.y - floor.point.y > 1.54, "{ceiling:?}");
        seam.push(floor.point.y);
    }
    assert!((seam[0] - seam[1]).abs() < 0.02, "step at cave tile seam");
    for (point, height) in [TREAD, SHOULDER].into_iter().zip(fixture.road_heights) {
        let road = ray(point, 1.0, -1.0);
        assert_eq!(road.body_id, Some(ROAD));
        assert!((road.point.y - height).abs() < 0.001);
    }
    let deck_point = Vec2::new(ROAD_X, 3.0);
    let deck = ray(deck_point, 3.0, -1.0);
    assert_eq!(deck.body_id, Some(DECK));
    assert!((deck.point.y - 2.0).abs() < 0.001);
    assert_eq!(ray(deck_point, 1.0, -1.0).body_id, Some(ROAD));
    let [root_x, root_y, root_z] = HORNBEAM_ROOT;
    let plant_support = ray(Vec2::new(root_x, root_z), 1.55, -0.5);
    assert_eq!(plant_support.body_id, Some(EAST));
    assert!((plant_support.point.y - root_y).abs() < 0.001);
    let depth = player
        .road_receiver_depth_m(RECEIVER_XZ)
        .ok_or("saved Neptune receiver is missing")?;
    assert!((depth - fixture.depth_m).abs() < 1e-7);

    let mut capsule = CharacterBody3D::new(
        id(71),
        Vec3::new(-4.4, 0.79, 0.0),
        Collider3D::Sphere { radius: 0.28 },
    )
    .with_shape(ShapeConfig3D::CapsuleY {
        half_height: 0.49,
        radius: 0.28,
    });
    let mut endpoints = [0.0; 2];
    for (leg, direction) in [1.0, -1.0].into_iter().enumerate() {
        for _ in 0..216 {
            capsule.velocity = Vec3::new(direction * 2.5, -0.45, 0.0);
            capsule.move_and_slide_rapier(DT, &mut player.physics_space);
            assert!(capsule.position.z.abs() < 0.15, "{:?}", capsule.position);
            assert!(
                (0.60..=1.05).contains(&capsule.position.y),
                "{:?}",
                capsule.position
            );
        }
        assert!(
            capsule.position.x * direction > 4.10,
            "{:?}",
            capsule.position
        );
        endpoints[leg] = capsule.position.x;
    }
    let mut report = format!(
        "terrain_render_support_triangles={supports:?}\nseam_floor_m={seam:?} capsule_roundtrip_endpoints_m={endpoints:?} ticks=432\nprotected_tread_shoulder_m={:?} bridge_deck_m={:.6} neptune_accepted_m3={:.9} reopened_depth_m={depth:.9}\nflora={:?} seed={} version={} root_m={HORNBEAM_ROOT:?} support_y_m={:.6}\n",
        fixture.road_heights,
        deck.point.y,
        fixture.volume_m3,
        recipe.species,
        recipe.seed,
        recipe.version,
        plant_support.point.y,
    );
    if let Some(folder) = capture {
        let frame = still(&mut player)?;
        if !frame.used_hardware_gpu {
            return Err("native cave capture requires a hardware wgpu adapter".into());
        }
        let covered = frame.depth_ndc.iter().filter(|&&d| d < 0.99999).count();
        assert!(
            covered > 50_000,
            "cave capture did not render enough native support"
        );
        let mut luma = frame.rgba8.chunks_exact(4).map(|pixel| {
            (54 * u32::from(pixel[0]) + 183 * u32::from(pixel[1]) + 19 * u32::from(pixel[2])) / 256
        });
        let first = luma.next().ok_or("cave capture returned no pixels")?;
        let (dark, bright) = luma.fold((first, first), |(low, high), value| {
            (low.min(value), high.max(value))
        });
        assert!(
            bright - dark > 16,
            "cave capture has no useful exposure range"
        );
        image::save_buffer(
            folder.join("cave-seam.png"),
            &frame.rgba8,
            frame.width,
            frame.height,
            image::ColorType::Rgba8,
        )?;
        report.push_str(&format!(
            "adapter={} backend={} width={} height={} covered_depth_pixels={covered}\n",
            frame.telemetry.adapter_name, frame.telemetry.backend, frame.width, frame.height
        ));
        let (flora_pixels, aged_pixels, repeat_pixels) = capture_portal_flora(&mut player, folder)?;
        report.push_str(&format!(
            "native_portal_flora_foreground_depth_pixels={flora_pixels}\nrepeat_changed_pixels={repeat_pixels}\naged_bark_changed_pixels={aged_pixels}\n"
        ));
    }
    Ok(report)
}

fn set_fixture_property(
    scene: &mut IrScene,
    node_id: NodeId,
    key: &str,
    new_value: Option<IrValue>,
) -> Result<(), Box<dyn Error>> {
    EditorCommand::SetProperty {
        node_id,
        key: key.into(),
        old_value: scene.nodes[&node_id].properties.get(key).cloned(),
        new_value,
    }
    .apply(scene)?;
    Ok(())
}

// No temporal accumulation across the tree removal and restoration controls.
// Retain the unified direct, indirect and shadow passes on the actual GPU.
fn still(
    player: &mut PlayerRuntime,
) -> Result<foreplay_render::UnifiedRenderFrameOutput, Box<dyn Error>> {
    let mut input = player.unified_scene_input(720, 440)?;
    input.config.enable_taa = false;
    input.config.enable_volumetric_fog = false;
    Ok(player.render_device.render_scene_unified_hdr(&input)?)
}

fn capture_portal_flora(
    player: &mut PlayerRuntime,
    folder: &Path,
) -> Result<(usize, usize, usize), Box<dyn Error>> {
    for (key, value) in [("position", [7.1, 1.85, 2.8]), ("target", [3.0, 0.95, 0.4])] {
        set_fixture_property(
            &mut player.scene_tree.active_scene,
            CAMERA,
            key,
            Some(IrValue::Vec3(value)),
        )?;
    }
    let with_plant = still(player)?;
    let recipe =
        player.scene_tree.active_scene.nodes[&HORNBEAM].properties[FLORA_RECIPE_PROPERTY].clone();
    set_fixture_property(
        &mut player.scene_tree.active_scene,
        HORNBEAM,
        FLORA_RECIPE_PROPERTY,
        None,
    )?;
    let control = still(player);
    set_fixture_property(
        &mut player.scene_tree.active_scene,
        HORNBEAM,
        FLORA_RECIPE_PROPERTY,
        Some(recipe),
    )?;
    let control = control?;
    let repeat = still(player)?;
    assert!(repeat.used_hardware_gpu);
    let flora_pixels = with_plant
        .depth_ndc
        .iter()
        .zip(&control.depth_ndc)
        .filter(|&(plant, background)| *plant < *background - 1e-4)
        .count();
    assert!(with_plant.used_hardware_gpu && control.used_hardware_gpu && flora_pixels > 250);
    image::save_buffer(
        folder.join("cave-portal-flora.png"),
        &with_plant.rgba8,
        with_plant.width,
        with_plant.height,
        image::ColorType::Rgba8,
    )?;
    // Keep the camera and support fixed. Isolate the bark's changed material
    // inside the measured plant silhouette, excluding the background.
    let history = SurfaceHistory::new(0.8, 0.6, 0.45, 0.1);
    let scene = &mut player.scene_tree.active_scene;
    assert!(write_surface_history(
        scene.nodes.get_mut(&HORNBEAM).ok_or("missing hornbeam")?,
        history,
    ));
    let saved = scene.to_fscn_string();
    fs::write(folder.join("aged.fscn"), &saved)?;
    let reopened = IrScene::from_fscn_str(&saved)?;
    assert_eq!(surface_history(&reopened.nodes[&HORNBEAM]), history);
    let aged = still(player)?;
    assert!(aged.used_hardware_gpu);
    assert_eq!(aged.depth_ndc.len(), with_plant.depth_ndc.len());
    let mut repeat_pixels = 0;
    let mut aged_pixels = 0;
    for (i, (before, after)) in with_plant
        .rgba8
        .chunks_exact(4)
        .zip(aged.rgba8.chunks_exact(4))
        .enumerate()
    {
        if with_plant.depth_ndc[i] < control.depth_ndc[i] - 1e-4 {
            let repeated = &repeat.rgba8[4 * i..4 * i + 3];
            if (0..3).any(|c| before[c].abs_diff(repeated[c]) > 4) {
                repeat_pixels += 1;
            } else if (0..3)
                .any(|c| before[c].abs_diff(after[c]) > 4 && repeated[c].abs_diff(after[c]) > 4)
            {
                aged_pixels += 1;
            }
        }
    }
    assert!(
        aged_pixels > repeat_pixels + 10,
        "aged bark change {aged_pixels} does not exceed repeat noise {repeat_pixels}"
    );
    image::save_buffer(
        folder.join("cave-portal-aged.png"),
        &aged.rgba8,
        aged.width,
        aged.height,
        image::ColorType::Rgba8,
    )?;
    Ok((flora_pixels, aged_pixels, repeat_pixels))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let output = args
        .next()
        .ok_or("Usage: rockforge_cave_walk OUTPUT_DIR [--capture]")?;
    let capture = match args.next() {
        None => false,
        Some(flag) if flag == "--capture" && args.next().is_none() => true,
        _ => return Err("Expected optional --capture".into()),
    };
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    let fixture = authored_scene()?;
    let path = output.join("two-tile-cave.fscn");
    fs::write(&path, fixture.scene.to_fscn_string())?;
    let reopened = IrScene::from_fscn_str(&fs::read_to_string(path)?)?;
    let report = verify(&fixture, reopened, capture.then_some(output))?;
    fs::write(output.join("verification.txt"), &report)?;
    print!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn cave_crosses_both_tiles_after_scene_roundtrip() {
        let fixture = super::authored_scene().unwrap();
        let reopened = super::IrScene::from_fscn_str(&fixture.scene.to_fscn_string()).unwrap();
        println!("{}", super::verify(&fixture, reopened, None).unwrap());
    }
}
