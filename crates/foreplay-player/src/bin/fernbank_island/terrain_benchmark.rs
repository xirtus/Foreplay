// SPDX-License-Identifier: MPL-2.0
//! A paired native replay for the editable dry escarpment above Fernbank's river.

use std::{fmt::Write as _, fs, path::Path, time::Instant};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::{
    EditorCommand, IrScene, IrValue, NodeId,
    road::RoadTerrain,
    terrain_recipe::{TERRAIN_RECIPE_CLASS, TerrainFeature, TerrainRecipe, TerrainRecipeBinding},
};
use foreplay_player::runtime::create_ir_node;
use foreplay_terrain::{
    HeightField,
    interchange::write_heightfield_obj,
    local_edit::trace_terrain_path,
    terrain_recipe::{cook_terrain_recipe, cook_terrain_recipe_with_residual},
};
use neptune::ShallowWaterGrid;

use super::{
    IslandRenderer, IslandState,
    gameplay::{replay_bridge, replay_ford},
    types::{
        ALPINE_LAKE_POS, BUNKER_DOOR_POS, CameraFrame, ISLAND_SEED, PLUNGE_POOL_POS,
        WATERFALL_LIP_POS, WeatherPreset,
    },
    world_gen::IslandWorld,
};

const WIDTH: u32 = 61;
const HEIGHT: u32 = 48;
const PITCH: f32 = 2.0;
const ORIGIN: Vec2 = Vec2::new(42.0, -54.0);
const WATER_RECEIVER: &str = "south-escarpment-meadow";
const STREAM_HALF_WIDTH: f32 = 2.25;

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn heightfield(tile: &RoadTerrain) -> Result<HeightField, String> {
    HeightField::from_data(
        tile.width,
        tile.height,
        Vec2::from_array(tile.origin_xz_m),
        tile.cell_size_m,
        tile.heights_m.clone(),
    )
    .map_err(|err| err.to_string())
}

fn source_tile(world: &IslandWorld) -> RoadTerrain {
    sample_source_tile(world, WIDTH, HEIGHT, ORIGIN, PITCH)
}

pub(super) fn sample_source_tile(
    world: &IslandWorld,
    width: u32,
    height: u32,
    origin: Vec2,
    pitch: f32,
) -> RoadTerrain {
    let mut heights_m = Vec::with_capacity((width * height) as usize);
    for z in 0..height {
        for x in 0..width {
            let p = origin + pitch * Vec2::new(x as f32, z as f32);
            heights_m.push(world.terrain_height(p.x, p.y));
        }
    }
    RoadTerrain {
        width,
        height,
        origin_xz_m: origin.to_array(),
        cell_size_m: pitch,
        heights_m,
    }
}

fn fixture_recipe(world: &IslandWorld, base: &HeightField) -> Result<TerrainRecipe, String> {
    let stroke = |point: Vec2| [point.x, base.sample_bilinear(point), point.y];
    let ridge = [
        Vec2::new(62.0, 9.0),
        Vec2::new(80.0, 9.0),
        Vec2::new(98.0, 13.0),
        Vec2::new(117.0, 8.0),
    ];
    let ledge = [
        Vec2::new(58.0, -1.0),
        Vec2::new(69.0, -1.0),
        Vec2::new(80.0, 3.0),
        Vec2::new(94.0, 0.0),
        Vec2::new(108.0, 3.0),
    ];
    let mut features = vec![
        TerrainFeature::Ridge {
            id: "upper-basalt-ridge".into(),
            points_m: ridge.into_iter().map(stroke).collect(),
            half_width_m: 11.0,
            height_m: 3.6,
        },
        TerrainFeature::RockBreak {
            id: "broken-lower-bench".into(),
            points_m: ledge.into_iter().map(stroke).collect(),
            half_width_m: 8.0,
            height_m: 2.9,
        },
    ];
    // Pick a real baseline flow path across the dry slope towards an inset meadow receiver.
    // Holding the receiver inside the tile leaves room for the stream mask to feather.
    let mut stream = None;
    for x in (72..=116).rev().step_by(4) {
        let path =
            trace_terrain_path(base, Vec2::new(x as f32, 18.0)).map_err(|err| err.to_string())?;
        let path: Vec<_> = path
            .into_iter()
            .map(|[x, z]| base.cell_world_pos(x, z))
            .take_while(|p| p.x >= 48.0 && p.x <= 145.0 && p.y >= -46.0 && p.y <= 34.0)
            .collect();
        if let Some(receiver) = path.iter().position(|p| p.y <= -24.0) {
            if receiver >= 10 {
                stream = Some(
                    path[..=receiver]
                        .iter()
                        .copied()
                        .map(stroke)
                        .collect::<Vec<_>>(),
                );
                break;
            }
        }
    }
    features.push(TerrainFeature::Stream {
        id: "cliff-runoff".into(),
        points_m: stream.ok_or("could not trace the existing cliff runoff")?,
        half_width_m: STREAM_HALF_WIDTH,
        depth_m: 0.22,
        outlet_id: WATER_RECEIVER.into(),
    });
    // The east switchback's grade and road shoulders are protected at the edge of this cook.
    for (index, node) in world.switchback_spline().iter().step_by(4).enumerate() {
        let p = Vec2::new(node.x, node.z);
        let radius = 9.0;
        if (p - radius).cmpge(base.bounds_min).all() && (p + radius).cmple(base.bounds_max()).all()
        {
            features.push(TerrainFeature::ProtectedPad {
                id: format!("switchback-{index}"),
                center_xz_m: p.to_array(),
                radius_m: radius,
                elevation_m: base.sample_bilinear(p),
            });
        }
    }
    Ok(TerrainRecipe {
        seed: ISLAND_SEED,
        features,
        footprint_xz_m: vec![
            [56.0, -8.0],
            [118.0, -8.0],
            [130.0, 4.0],
            [122.0, 15.0],
            [58.0, 14.0],
        ],
        max_delta_m: 4.0,
        max_added_grade: 0.55,
        ..TerrainRecipe::default()
    })
}

pub(super) fn load_binding(path: &Path) -> Result<TerrainRecipeBinding, String> {
    let text = fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let scene = IrScene::from_fscn_str(&text).map_err(|err| format!("parse scene: {err:?}"))?;
    let mut recipes = scene
        .nodes
        .values()
        .filter(|node| node.class_name == TERRAIN_RECIPE_CLASS);
    let node = recipes.next().ok_or("scene has no terrain recipe")?;
    if recipes.next().is_some() {
        return Err("the native island reach expects exactly one terrain recipe".into());
    }
    TerrainRecipeBinding::from_node(node)
}

pub(super) fn overlay(
    base: IslandWorld,
    binding: &TerrainRecipeBinding,
) -> Result<IslandWorld, String> {
    let mut delta = heightfield(&binding.terrain)?;
    for (accepted, old) in delta.data.iter_mut().zip(&binding.source.heights_m) {
        *accepted -= old;
    }
    Ok(base.with_terrain_delta(delta))
}

pub(super) fn load_world(path: &Path) -> Result<IslandWorld, String> {
    let base = IslandWorld::new(ISLAND_SEED);
    let binding = load_binding(path)?;
    let source = &binding.source;
    if *source
        != sample_source_tile(
            &base,
            source.width,
            source.height,
            Vec2::from_array(source.origin_xz_m),
            source.cell_size_m,
        )
    {
        return Err("recipe source does not match surveyed native Fernbank terrain".into());
    }
    let recooked = cook_terrain_recipe_with_residual(
        &binding.source,
        &binding.recipe,
        binding.residual_m.as_deref(),
    )
    .map_err(|err| err.to_string())?;
    if recooked.terrain != binding.terrain {
        return Err("saved relief differs from the reproducible recipe cook".into());
    }
    let variant = overlay(base.clone(), &binding)?;
    for point in protected_probes(&base) {
        if base.terrain_height(point.x, point.y).to_bits()
            != variant.terrain_height(point.x, point.y).to_bits()
        {
            return Err(format!("native road or water support moved at {point}"));
        }
    }
    Ok(variant)
}

pub(super) fn protected_probes(world: &IslandWorld) -> Vec<Vec2> {
    let mut probes = Vec::new();
    for curve in [
        world.road_spline(),
        world.switchback_spline(),
        world.nw_ramp_spline(),
        world.river_spline(),
    ] {
        for pair in curve.windows(2) {
            let [a, b] = [pair[0].xz(), pair[1].xz()];
            let step = b - a;
            let across = Vec2::new(-step.y, step.x).normalize_or_zero();
            for t in [0.0, 0.5] {
                for offset in [-4.5, -2.0, 0.0, 2.0, 4.5] {
                    probes.push(a.lerp(b, t) + across * offset);
                }
            }
        }
    }
    for center in [
        PLUNGE_POOL_POS,
        ALPINE_LAKE_POS,
        WATERFALL_LIP_POS,
        BUNKER_DOOR_POS,
    ] {
        for z in [-8.0, 0.0, 8.0] {
            for x in [-8.0, 0.0, 8.0] {
                probes.push(center.xz() + Vec2::new(x, z));
            }
        }
    }
    probes
}

fn record_crossings(
    out: &mut String,
    run: &str,
    world: &IslandWorld,
) -> Result<[usize; 2], String> {
    let receipts = [replay_bridge(world)?, replay_ford(world)?];
    for (name, receipt) in ["bridge", "ford"].into_iter().zip(&receipts) {
        for witness in &receipt.wheels {
            if (witness.height_m - witness.support_m).abs() > 0.001
                || !witness.load_n.is_finite()
                || witness.load_n < 0.0
            {
                return Err(format!(
                    "{run} {name} wheel {} at tick {} has invalid load or misses support by over 1 mm",
                    witness.wheel, witness.tick
                ));
            }
            writeln!(
                out,
                "{run},{name}-{}-{},{:.9},{:.9},{:.6}",
                witness.tick, witness.wheel, witness.height_m, witness.support_m, witness.load_n
            )
            .map_err(|err| err.to_string())?;
        }
        println!(
            "{run} {name}: {} wheel contacts, depth {:.3} m, current {:.3} m/s",
            receipt.wheels.len(),
            receipt.depth_m,
            receipt.current_mps
        );
    }
    Ok(receipts.map(|receipt| receipt.wheels.len()))
}

fn rain_grid_receipt(world: &IslandWorld) -> Result<(f64, f64), String> {
    // A closed, local Neptune rain pulse over the affected dry slope. Outlet topology is
    // measured separately so the mass ledger never counts an invented river transfer.
    let mut grid = ShallowWaterGrid::new(12, 12, 1.0, Vec2::new(88.0, -4.0), 0.0);
    for z in 0..grid.height {
        for x in 0..grid.width {
            let p = grid.cell_world_center(x, z);
            let index = z * grid.width + x;
            grid.bed_height[index] = world.terrain_height(p.x, p.y);
            grid.water_depth[index] = 0.002;
        }
    }
    let volume =
        |grid: &ShallowWaterGrid| grid.water_depth.iter().map(|&h| f64::from(h)).sum::<f64>();
    let rainfall = volume(&grid);
    for _ in 0..60 {
        grid.step(1.0 / 120.0);
    }
    let remaining = volume(&grid);
    if !remaining.is_finite() || (rainfall - remaining).abs() > 1e-6 {
        return Err(format!(
            "local rain pulse does not conserve volume: {rainfall} vs {remaining}"
        ));
    }
    Ok((rainfall, remaining))
}

pub(super) fn run(dir: &Path, width: u32, height: u32) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|err| err.to_string())?;
    let before = IslandWorld::new(ISLAND_SEED);
    let started = Instant::now();
    let source = source_tile(&before);
    let baseline_ms = ms(started);
    let base = heightfield(&source)?;
    let recipe = fixture_recipe(&before, &base)?;
    let started = Instant::now();
    let cooked = cook_terrain_recipe(&source, &recipe).map_err(|err| err.to_string())?;
    let variant_ms = ms(started);
    if cooked.changed_sample_count == 0 || cooked.max_delta_m < 0.05 {
        return Err("accepted cliff cook did not materially change the slope".into());
    }
    let binding = TerrainRecipeBinding {
        recipe,
        source,
        terrain: cooked.terrain.clone(),
        residual_m: None,
    };
    let request = serde_json::json!({
        "name": "East escarpment",
        "source": &binding.source,
        "recipe": &binding.recipe,
        "sample_xz_m": [[80.0, 9.0], [100.0, 4.0], [123.0, 2.0]],
    });
    fs::write(
        dir.join("terrain-request.json"),
        serde_json::to_vec_pretty(&request).map_err(|err| err.to_string())?,
    )
    .map_err(|err| err.to_string())?;
    let mut scene = IrScene::new("Fernbank escarpment recipe");
    binding
        .insert_command(
            NodeId::new(1, 1).ok_or("invalid fixture ID")?,
            "East escarpment".into(),
        )?
        .apply(&mut scene)
        .map_err(|err| err.to_string())?;
    let camera_id = NodeId::new(2, 1).ok_or("invalid fixture camera ID")?;
    let mut camera = create_ir_node(camera_id, "Escarpment preview", "Camera3D");
    camera.properties.extend([
        ("position".into(), IrValue::Vec3([45.0, 13.0, -70.0])),
        ("target".into(), IrValue::Vec3([85.0, 20.0, 4.0])),
        ("fov".into(), IrValue::F64(59.0)),
    ]);
    EditorCommand::InsertNode { node: camera }
        .apply(&mut scene)
        .map_err(|err| err.to_string())?;
    let scene_path = dir.join("escarpment.fscn");
    fs::write(&scene_path, scene.to_fscn_string()).map_err(|err| err.to_string())?;
    let after = load_world(&scene_path)?;
    // Both renderers can import these exact sample triangles for a neutral fixture.
    let accepted = heightfield(&binding.terrain)?;
    for (name, field) in [("baseline", &base), ("variant", &accepted)] {
        let output = fs::File::create(dir.join(format!("heightfield-{name}.obj")))
            .map_err(|err| err.to_string())?;
        let metadata = write_heightfield_obj(field, output).map_err(|err| err.to_string())?;
        let json = serde_json::to_vec_pretty(&metadata).map_err(|err| err.to_string())?;
        fs::write(dir.join(format!("heightfield-{name}.json")), json)
            .map_err(|err| err.to_string())?;
    }

    let mut samples = String::from("sample_id,x_m,z_m,region,baseline_height_m,variant_height_m\n");
    let mut row = |id: &str, point: Vec2, region: &str| -> Result<(), String> {
        let a = before.terrain_height(point.x, point.y);
        let b = after.terrain_height(point.x, point.y);
        if region != "editable" && a.to_bits() != b.to_bits() {
            return Err(format!("{id}: {region} sample moved at {point}"));
        }
        writeln!(
            samples,
            "{id},{},{},{region},{a:.9},{b:.9}",
            point.x, point.y
        )
        .map_err(|err| err.to_string())
    };
    for z in 0..HEIGHT {
        for x in 0..WIDTH {
            let region = if cooked.influence.get_f32(x, z) > 0.0 {
                "editable"
            } else {
                "outside"
            };
            row(&format!("cell-{x}-{z}"), base.cell_world_pos(x, z), region)?;
        }
    }
    for (index, point) in protected_probes(&before).into_iter().enumerate() {
        row(&format!("protected-{index}"), point, "protected")?;
    }
    fs::write(dir.join("terrain-samples.csv"), samples).map_err(|err| err.to_string())?;

    let [outlet] = cooked.outlets.as_slice() else {
        return Err("benchmark expected one named outlet".into());
    };
    let receiver = binding
        .recipe
        .features
        .iter()
        .find_map(|feature| match feature {
            TerrainFeature::Stream { points_m, .. } => {
                points_m.last().map(|p| Vec2::new(p[0], p[2]))
            }
            _ => None,
        })
        .ok_or("benchmark stream has no receiver")?;
    let runoff = trace_terrain_path(&base, Vec2::from_array(outlet.inlet_xz_m))
        .map_err(|err| err.to_string())?;
    if outlet.outlet_id != WATER_RECEIVER
        || !runoff.iter().skip(1).any(|&[x, z]| {
            base.cell_world_pos(x, z).distance(receiver) <= STREAM_HALF_WIDTH.max(PITCH * 1.5)
        })
    {
        return Err("baseline runoff does not reach the authored receiver".into());
    }
    fs::write(dir.join("runoff-paths.csv"), format!(
        "source_id,expected_outlet_id,baseline_outlet_id,variant_outlet_id\n{},{WATER_RECEIVER},{WATER_RECEIVER},{}\n",
        outlet.stream_id, outlet.outlet_id,
    )).map_err(|err| err.to_string())?;

    let mut wheels = String::from("run,contact_id,contact_height_m,support_height_m,load_n\n");
    let mut rain =
        String::from("run,initial_m3,rain_m3,infiltrated_m3,evaporated_m3,outflow_m3,final_m3\n");
    let mut timing = String::from(
        "run,cook_ms,capture_readback_ms,solid_triangles,translucent_triangles,backend\n",
    );
    let mut renderer = IslandRenderer::new_headless(width, height)?;
    let adapter = renderer.adapter_info().clone();
    let weather = WeatherPreset::CoastalSun;
    let time = 1.5;
    // Both worlds use the same camera, weather, exposure path and frame time.
    let overview = CameraFrame {
        eye: Vec3::new(45.0, 13.0, -70.0),
        target: Vec3::new(85.0, 20.0, 4.0),
        up: Vec3::Y,
        fov_deg: 59.0,
        near: 0.3,
        far: 1400.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    };
    let roadside = CameraFrame {
        eye: Vec3::new(156.0, 12.0, -24.0),
        target: Vec3::new(115.0, 22.0, 4.0),
        fov_deg: 65.0,
        ..overview
    };
    let stations = [
        ("escarpment", overview, "eye45-13-neg70-target85-20-4-fov59"),
        (
            "switchback-roadside",
            roadside,
            "eye156-12-neg24-target115-22-4-fov65",
        ),
    ];
    let mut captures = String::from(
        "station,baseline_image,variant_image,width,height,baseline_view_id,variant_view_id\n",
    );
    for (station, _, view) in &stations {
        let view = format!("{view}-upY-near0.3-far1400-coastal-sun-t1.5-native");
        writeln!(
            captures,
            "{station},{station}-baseline.png,{station}-variant.png,{width},{height},{view},{view}"
        )
        .map_err(|err| err.to_string())?;
    }
    let mut counts = None;
    for (name, world, cook) in [
        ("baseline", before, baseline_ms),
        ("variant", after, variant_ms),
    ] {
        let count = record_crossings(&mut wheels, name, &world)?;
        if counts.is_some_and(|expected| expected != count) {
            return Err("the terrain edit changed measured crossing contact counts".into());
        }
        counts = Some(count);
        let (rainfall, remaining) = rain_grid_receipt(&world)?;
        writeln!(rain, "{name},0,{rainfall:.10},0,0,0,{remaining:.10}")
            .map_err(|err| err.to_string())?;
        let state = IslandState::from_world(world);
        state.upload_to_renderer(&mut renderer);
        let started = Instant::now();
        let instances = state.collect_render_instances();
        for (station, camera, _) in &stations {
            renderer.render_to_png(
                &dir.join(format!("{station}-{name}.png")),
                camera,
                weather,
                time,
                &instances,
            )?;
        }
        writeln!(
            timing,
            "{name},{cook:.6},{:.6},{},{},\"{} {:?}\"",
            ms(started),
            state.geometry.solid_indices.len() / 3,
            state.geometry.translucent_indices.len() / 3,
            adapter.name.replace('"', "\"\""),
            adapter.backend
        )
        .map_err(|err| err.to_string())?;
    }
    for (name, receipt) in [
        ("wheel-support.csv", wheels),
        ("rain-ledger.csv", rain),
        ("native-timing.csv", timing),
        ("captures.csv", captures),
    ] {
        fs::write(dir.join(name), receipt).map_err(|err| err.to_string())?;
    }
    println!(
        "Cooked {} terrain samples, peak displacement {:.3} m, added grade {:.3}, accepted scale {:.3}",
        cooked.changed_sample_count,
        cooked.max_delta_m,
        cooked.max_added_grade,
        cooked.accepted_scale
    );
    Ok(())
}
