// SPDX-License-Identifier: MPL-2.0
//! Saved WorldForge fixture and matched Rainline foliage captures.

use std::{error::Error, fs, path::Path};

use bevy_math::Vec3;
use foreplay_ir::{
    EditorCommand, IrNode, IrScene, IrValue, NodeId,
    flora_patch::{FloraLeafEdit, FloraPatchKind, FloraPatchPlant, FloraPatchRecipe},
    flora_recipe::{FLORA_RECIPE_PROPERTY, FLORA_TREE_CLASS, FloraRecipe},
};

use super::{View, World, flora, graphics, terrain_height, water};

fn tree_node(scene: &IrScene) -> Result<&IrNode, String> {
    let mut trees = scene
        .nodes
        .values()
        .filter(|n| n.class_name == FLORA_TREE_CLASS);
    let tree = trees
        .next()
        .ok_or("Rainline Flora patch needs a FloraTree3D")?;
    if trees.next().is_some() {
        return Err("the Rainline fixture needs exactly one hero tree".into());
    }
    Ok(tree)
}

fn read(scene: &IrScene) -> Result<(FloraRecipe, FloraPatchRecipe), String> {
    let tree = tree_node(scene)?;
    Ok((
        FloraRecipe::from_node(tree)?.ok_or("no saved hornbeam recipe")?,
        FloraPatchRecipe::from_node(tree)?.ok_or("no saved companion plants")?,
    ))
}

fn build(scene: &IrScene) -> Result<World, String> {
    let (tree, patch) = read(scene)?;
    World::assemble_with_patch(&tree, None, water::CavePressureInputs::new(), Some(&patch))
}

pub(super) fn load(path: &Path) -> Result<World, Box<dyn Error>> {
    let scene = IrScene::from_fscn_str(&fs::read_to_string(path)?)?;
    Ok(build(&scene)?)
}

fn fixture(output: &Path) -> Result<IrScene, Box<dyn Error>> {
    let baseline = World::with_hornbeam(&FloraRecipe::rainline_hero())?;
    let root = baseline.hero.root;
    let (scale, rotation, _) = baseline.hero.placement.to_scale_rotation_translation();
    let mut scene = IrScene::new("Rainline Flora patch");
    let node_id = NodeId::new(1, 1).ok_or("invalid fixed Rainline node ID")?;
    EditorCommand::InsertNode {
        node: IrNode {
            id: node_id,
            name: "Rainline hornbeam and companion plants".into(),
            class_name: FLORA_TREE_CLASS.into(),
            parent: None,
            instance_scene: None,
            properties: [
                (
                    FLORA_RECIPE_PROPERTY.into(),
                    FloraRecipe::rainline_hero().to_value()?,
                ),
                ("position".into(), IrValue::Vec3(root.to_array())),
                ("scale".into(), IrValue::Vec3(scale.to_array())),
                ("rotation".into(), IrValue::Quat(rotation.to_array())),
            ]
            .into(),
            groups: vec!["flora".into(), "rainline".into()],
        },
    }
    .apply(&mut scene)?;
    let members = [
        (1, FloraPatchKind::RedFescue, 1.98, 1.48, 0.91),
        (2, FloraPatchKind::RedFescue, 2.25, 1.51, 1.00),
        (3, FloraPatchKind::RedFescue, 1.77, 1.74, 0.98),
        (4, FloraPatchKind::RedFescue, 2.21, 1.87, 1.14),
        (5, FloraPatchKind::RedFescue, 1.86, 2.05, 0.80),
        (6, FloraPatchKind::RedFescue, 2.30, 1.98, 0.85),
        (7, FloraPatchKind::RedFescue, 2.12, 2.21, 0.94),
        (8, FloraPatchKind::RedFescue, 1.69, 1.59, 0.81),
        (9, FloraPatchKind::WildGeranium, 1.96, 1.74, 1.05),
        (10, FloraPatchKind::WildGeranium, 2.29, 1.69, 0.79),
        (11, FloraPatchKind::WildGeranium, 2.14, 2.07, 0.90),
    ]
    .into_iter()
    .map(|(id, kind, x, z, scale)| FloraPatchPlant {
        id,
        kind,
        seed: 563_420 + u64::from(id),
        scale,
        flex: 1.0,
        offset_m: [
            x,
            terrain_height(root.x + x, root.z + z) - root.y + 0.018,
            z,
        ],
    })
    .collect();
    let mut patch = FloraPatchRecipe::new(members)?;
    patch.leaf_edit = Some(FloraLeafEdit {
        anchor: baseline.hero.focus_anchor,
        cup_delta: 0.0,
        twist_delta_rad: 0.0,
    });
    patch
        .update_command(tree_node(&scene)?)?
        .apply(&mut scene)?;
    fs::write(output.join("before-edit.fscn"), scene.to_fscn_string())?;
    let mut edited = patch.clone();
    let edit = edited
        .leaf_edit
        .as_mut()
        .ok_or("fixture leaf not assigned")?;
    edit.cup_delta = 0.27;
    edit.twist_delta_rad = 0.20;
    edited.members[8].scale = 1.24;
    edited.members[8].flex = 1.19;
    let command = edited.update_command(tree_node(&scene)?)?;
    command.apply(&mut scene)?;
    if command.apply(&mut scene).is_ok() {
        return Err("stale Flora patch edit was accepted".into());
    }
    command.inverse().apply(&mut scene)?;
    if read(&scene)?.1 != patch {
        return Err("Flora patch undo changed the saved anchor".into());
    }
    command.apply(&mut scene)?;
    let saved = scene.to_fscn_string();
    fs::write(output.join("rainline-flora-patch.fscn"), &saved)?;
    let reopened = IrScene::from_fscn_str(&saved)?;
    if read(&reopened)?.1 != edited {
        return Err("Flora patch changed while reopening the saved scene".into());
    }
    Ok(reopened)
}

pub(super) fn capture(output: &Path, input: Option<&Path>) -> Result<(), Box<dyn Error>> {
    const RATE: u32 = 24;
    const FRAMES: u32 = 72;
    const START: f32 = 4.8;
    fs::create_dir_all(output.join("shoot"))?;
    fs::create_dir_all(output.join("ground"))?;
    let scene = if let Some(path) = input {
        IrScene::from_fscn_str(&fs::read_to_string(path)?)?
    } else {
        fixture(output)?
    };
    let (recipe, patch) = read(&scene)?;
    let world = build(&scene)?;
    let [grass, flower] = world.hero.patch_triangles;
    let tris = world.hero.flora.indices.len() / 3;

    let mut warm = foreplay_flora::hornbeam::grow_hornbeam(&recipe)?;
    let mut cold = foreplay_flora::hornbeam::grow_hornbeam(
        &read(&IrScene::from_fscn_str(&scene.to_fscn_string())?)?.0,
    )?;
    if let Some(edit) = patch.leaf_edit {
        let index = warm.apply_leaf_edit(edit)?;
        let cold_index = cold.apply_leaf_edit(edit)?;
        if index != cold_index || warm.leaf_mesh(index) != cold.leaf_mesh(index) {
            return Err("saved leaf edit disagrees after a cold recook".into());
        }
    }
    let same_patch = read(&IrScene::from_fscn_str(&scene.to_fscn_string())?)?.1;
    let first = foreplay_flora::patch::cook_flora_patch(&patch, world.hero.root);
    let recooked = foreplay_flora::patch::cook_flora_patch(&same_patch, world.hero.root);
    if first.indices != recooked.indices || first.vertices != recooked.vertices {
        return Err("companion plant identities or geometry changed on reload".into());
    }
    let patch_joints = world.hero.patch_rig.joint_count();
    let mut still_pose = Vec::new();
    let mut gust_pose = Vec::new();
    world
        .hero
        .patch_rig
        .append_pose(world.hero.patch_wind, START, &mut still_pose);
    world
        .hero
        .patch_rig
        .append_pose(world.hero.patch_wind, START + 1.34, &mut gust_pose);
    if patch_joints > 0 && still_pose == gust_pose && world.hero.patch_wind.length_squared() > 0.0 {
        return Err("companion rig did not move under the common gust".into());
    }
    let shoot_camera = flora::REFERENCE_SHOOT;
    let ground_focus = world.hero.root + Vec3::new(2.02, 0.0, 1.85);
    let ground_y = terrain_height(ground_focus.x, ground_focus.z);
    let ground_camera = View {
        eye: Vec3::new(
            ground_focus.x + 0.97,
            ground_y + 0.69,
            ground_focus.z + 0.84,
        ),
        target: Vec3::new(ground_focus.x, ground_y + 0.16, ground_focus.z),
        fov: 43.0,
    };
    let mut device = graphics::Graphics::offscreen(&world, 1152, 720)?;
    let adapter = device.adapter().clone();
    if adapter.backend != wgpu::Backend::Metal && cfg!(target_os = "macos") {
        return Err("Rainline patch capture did not run on Metal".into());
    }
    for (path, camera) in [("shoot", shoot_camera), ("ground", ground_camera)] {
        for frame in 0..FRAMES {
            let time = START + frame as f32 / RATE as f32;
            device
                .capture_hero(camera, time, false)?
                .save(output.join(path).join(format!("frame-{frame:04}.png")))?;
        }
        println!("Rainline patch recorded {path} camera ({FRAMES} frames)");
    }
    let receipt = format!(
        "adapter={} backend={:?}\nfoliage_triangles={tris} hornbeam={} grass={grass} flowers={flower}\nshared_wind_joints={} companion_joints={patch_joints}\nleaf_edit={:?} plants={} frames_per_camera={FRAMES} fps={RATE}\nreference_shoot_eye={:?} target={:?} fov={}\nreopened_recipe_cold_recook=pass\n",
        adapter.name,
        adapter.backend,
        tris - grass - flower,
        world.hero.wind_rig.joint_count() + patch_joints,
        world.hero.patch_edit,
        patch.members.len(),
        shoot_camera.eye,
        shoot_camera.target,
        shoot_camera.fov
    );
    fs::write(output.join("rainline-patch-receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}
