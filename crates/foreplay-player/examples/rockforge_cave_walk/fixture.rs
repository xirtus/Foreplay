// SPDX-License-Identifier: MPL-2.0

use foreplay_ir::{
    EditorCommand, IrScene, IrValue, NodeId,
    road::{ROAD_TERRAIN_PROPERTY, RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain},
    rock_recipe::{
        RockAttributeSplat, RockFormation, RockOutput, RockPassageSpec, RockRecipe,
        RockRecipeBinding, RockSilhouette, RockSplatTarget, RockWeathering, RockWeatheringKind,
    },
    terrain_recipe::{
        ROCK_TERRAIN_GEOLOGY_PROPERTY, TerrainFeature, TerrainRecipe, TerrainRecipeBinding,
        TerrainRockCaveBindings,
    },
};
use foreplay_player::runtime::{cook_rock_preview_draw, create_ir_node};

pub const WEST: NodeId = node(20);
pub const EAST: NodeId = node(21);
pub const ROAD: NodeId = node(30);
const CAVE: NodeId = node(22);
pub const CAMERA: NodeId = node(1);

const fn node(index: u32) -> NodeId {
    NodeId {
        index,
        generation: std::num::NonZeroU32::MIN,
    }
}

pub const MAIN: [[f32; 3]; 9] = [
    [-9.02, 0.0, 0.82],
    [-7.8, 0.0, 0.25],
    [-7.00, 0.02, 0.01],
    [-3.2, 0.09, -0.10],
    [-1.85, 0.10, -0.75],
    [0.0, 0.10, -0.35],
    [1.35, 0.12, 0.0],
    [3.2, 0.14, -0.12],
    [5.55, 0.02, -0.10],
];
pub const FORK: usize = 6;
pub const BRANCH: [[f32; 3]; 4] = [
    MAIN[FORK],
    [1.52, 0.16, 0.91],
    [1.9, 0.20, 2.03],
    [2.17, 0.25, 2.85],
];

pub const ANGLE_VIEWS: [(&str, [f32; 3], [f32; 3]); 4] = [
    ("approach", [-9.74, 2.12, 1.89], [-5.31, 1.18, 0.30]),
    ("seam", [-1.59, 1.42, -0.78], [1.30, 1.10, 0.75]),
    ("chamber", [1.80, 1.35, 1.33], [2.61, 1.08, 3.34]),
    ("exit", [2.04, 1.39, 0.42], [6.05, 1.21, -0.48]),
];

pub fn regenerated_branch() -> [[f32; 3]; 4] {
    [BRANCH[0], BRANCH[1], [1.99, 0.28, 2.11], [2.28, 0.38, 3.05]]
}

#[derive(Clone, Copy)]
pub enum Family {
    Karst,
    Basalt,
    Sandstone,
}

impl Family {
    pub const ALL: [Self; 3] = [Self::Karst, Self::Basalt, Self::Sandstone];

    pub fn key(self) -> &'static str {
        match self {
            Self::Karst => "limestone-karst",
            Self::Basalt => "basalt-tube",
            Self::Sandstone => "sandstone-slot",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Karst => "Limestone karst",
            Self::Basalt => "Basalt tube",
            Self::Sandstone => "Sandstone joint shelter",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Karst => "Dissolved ledges, pale bedding and a wider side chamber.",
            Self::Basalt => {
                "A rounded dark corridor with a low lava shelf and angular basalt at the entrance."
            }
            Self::Sandstone => {
                "A drier joint-controlled passage with low bedding ledges and a sandstone buttress."
            }
        }
    }

    fn geology(self) -> (RockFormation, RockSilhouette, f32, f32, f32) {
        match self {
            Self::Karst => (
                RockFormation::Limestone,
                RockSilhouette::LayeredStack,
                0.42,
                0.56,
                0.24,
            ),
            Self::Basalt => (
                RockFormation::ColumnarBasalt,
                RockSilhouette::ShardCluster,
                0.0,
                0.84,
                0.43,
            ),
            Self::Sandstone => (
                RockFormation::LayeredSandstone,
                RockSilhouette::RakedSlabs,
                0.0,
                0.27,
                0.20,
            ),
        }
    }
}

pub fn built_scene(family: Family) -> Result<IrScene, String> {
    let mut scene = IrScene::new(family.name());
    let (formation, dressing, dissolution, crown, spacing) = family.geology();
    let seed = match family {
        Family::Karst => 93,
        Family::Basalt => 114,
        Family::Sandstone => 131,
    };
    let west = terrain(-11.0, family);
    let east = terrain(0.0, family);
    let mut host_material = RockRecipe::preset(formation, 13.0, 5.0, seed);
    host_material.bedding_dip_deg = 12.0;
    host_material.strata_spacing_m = Some(spacing);
    let host_material = RockRecipeBinding {
        recipe: host_material,
    }
    .to_value()?;
    for (id, grid, pad_x, face_x) in [(WEST, &west, -7.1, -2.52), (EAST, &east, 7.0, 2.52)] {
        let binding = TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![
                    TerrainFeature::ProtectedPad {
                        id: format!("outer-{}", id.index),
                        center_xz_m: [pad_x, 4.8],
                        radius_m: 0.35,
                        elevation_m: surface_height(family, pad_x, 4.8),
                    },
                    // The authored grid already contains this rock outcrop.
                    TerrainFeature::RockBreak {
                        id: "host-rock".into(),
                        points_m: vec![[face_x, 0.0, -3.45], [face_x, 0.0, 3.45]],
                        half_width_m: 2.50,
                        height_m: 0.65,
                    },
                ],
                ..Default::default()
            },
            source: grid.clone(),
            residual_m: None,
            terrain: grid.clone(),
        };
        let EditorCommand::InsertNode { mut node } = binding.insert_command(
            id,
            format!("{} terrain", if id == WEST { "West" } else { "East" }),
        )?
        else {
            unreachable!("terrain insertion")
        };
        node.properties.insert(
            ROCK_TERRAIN_GEOLOGY_PROPERTY.into(),
            IrValue::Map([("host-rock".into(), host_material.clone())].into()),
        );
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .map_err(|e| e.to_string())?;
    }
    let road = RoadSpec {
        points_m: MAIN[..3].to_vec(),
        material: if matches!(family, Family::Basalt) {
            RoadMaterial::Cobblestone
        } else {
            RoadMaterial::Gravel
        },
        edges: [RoadEdgeStyle::SoftVerge, RoadEdgeStyle::SoftVerge],
        half_width_m: 0.72,
        shoulder_m: 0.24,
        apron_m: 0.72,
        seed,
    };
    let EditorCommand::InsertNode {
        node: mut road_node,
    } = road.insert_command(ROAD, "Causeway approach".into(), None)?
    else {
        unreachable!("road insertion")
    };
    road_node
        .properties
        .insert(ROAD_TERRAIN_PROPERTY.into(), west.to_value()?);
    EditorCommand::InsertNode { node: road_node }
        .apply(&mut scene)
        .map_err(|e| e.to_string())?;

    let mut recipe = RockRecipe::preset(formation, 13.0, 3.7, seed);
    recipe.output = RockOutput::Cave;
    recipe.bedding_strike_deg = match family {
        Family::Karst => 18.0,
        Family::Basalt => 58.0,
        Family::Sandstone => 36.0,
    };
    recipe.bedding_dip_deg = match family {
        Family::Karst => 12.0,
        Family::Basalt => 4.0,
        Family::Sandstone => 18.0,
    };
    recipe.strata_spacing_m = Some(spacing);
    recipe.weathering.push(RockWeathering {
        kind: RockWeatheringKind::Dissolution,
        intensity: dissolution,
        feature_scale_m: 1.05,
        azimuth_deg: 28.0,
        elevation_deg: -12.0,
        height_range_m: None,
    });
    recipe.attribute_splats = vec![
        RockAttributeSplat {
            target: RockSplatTarget::Moisture,
            center_m: [0.7, 0.40, -0.72],
            sigma_m: [1.45, 0.42, 0.35],
            strength: 0.65,
        },
        RockAttributeSplat {
            target: RockSplatTarget::Oxidation,
            center_m: [2.4, 1.0, 2.85],
            sigma_m: [0.55, 0.80, 0.60],
            strength: if matches!(family, Family::Sandstone) {
                0.58
            } else {
                0.22
            },
        },
    ];
    let width = match family {
        Family::Karst => 1.02,
        Family::Basalt => 1.18,
        Family::Sandstone => 0.90,
    };
    recipe.passages = vec![
        passage(&MAIN[2..], width, 2.14, crown),
        passage(
            &BRANCH,
            if matches!(family, Family::Karst) {
                1.0
            } else {
                0.86
            },
            2.05,
            crown * 0.92,
        ),
        passage(
            &BRANCH[2..],
            if matches!(family, Family::Karst) {
                1.29
            } else {
                1.02
            },
            1.94,
            crown * 0.90,
        ),
    ];
    // The exposed natural approach meets the tapered road before the actual
    // portal. Keep the void clear of Causeway's protected terminal shoulders.
    recipe.passages[0].waypoints_m[0] = [-4.25, 0.09, 0.0];
    RockRecipeBinding {
        recipe: recipe.clone(),
    }
    .insert_command(CAVE, "Descent and chamber".into())?
    .apply(&mut scene)
    .map_err(|e| e.to_string())?;
    TerrainRockCaveBindings {
        caves: [(CAVE, recipe)].into(),
    }
    .update_command(&scene.nodes[&WEST])?
    .apply(&mut scene)
    .map_err(|e| e.to_string())?;

    for (index, (x, z, form, shape, diameter, height)) in [
        (-4.39, 1.83, formation, dressing, 2.40, 2.37),
        (-3.72, -1.92, formation, dressing, 2.17, 2.54),
        (-3.10, 2.92, formation, RockSilhouette::CliffKit, 3.32, 2.62),
        (
            -3.27,
            -3.36,
            formation,
            RockSilhouette::RakedSlabs,
            2.80,
            2.24,
        ),
        (
            -4.95,
            -1.38,
            formation,
            RockSilhouette::JointBlock,
            1.04,
            0.64,
        ),
        (
            -4.83,
            1.13,
            formation,
            RockSilhouette::FlatCobble,
            0.59,
            0.32,
        ),
        (
            -5.43,
            0.97,
            formation,
            RockSilhouette::FlatCobble,
            0.36,
            0.21,
        ),
        (
            -5.62,
            -0.66,
            formation,
            RockSilhouette::FlatCobble,
            0.42,
            0.19,
        ),
        (4.45, -1.73, formation, dressing, 1.86, 1.49),
        (
            4.58,
            1.31,
            formation,
            RockSilhouette::JointBlock,
            0.99,
            0.68,
        ),
        (
            7.38,
            1.69,
            formation,
            RockSilhouette::TalusOutcrop,
            3.64,
            2.47,
        ),
        (8.15, -1.55, formation, RockSilhouette::CliffKit, 2.62, 1.63),
    ]
    .into_iter()
    .enumerate()
    {
        let id = node(45 + index as u32);
        let mut rock = RockRecipe::preset(form, diameter, height, seed + 21 + index as u64);
        rock.silhouette = shape;
        rock.subdivisions = 14;
        rock.bedding_dip_deg = 12.0;
        rock.strata_spacing_m = Some(spacing);
        let (draw, _) = cook_rock_preview_draw(&rock)?;
        let lowest = draw
            .vertices
            .iter()
            .map(|vertex| vertex.position[1])
            .fold(f32::INFINITY, f32::min);
        let ground = surface_height(family, x, z);
        let EditorCommand::InsertNode { mut node } = (RockRecipeBinding { recipe: rock })
            .insert_command(id, format!("RockForge portal dressing {index}"))?
        else {
            unreachable!("rock insertion")
        };
        node.properties.insert(
            "position".into(),
            IrValue::Vec3([x, ground - lowest - height * 0.38, z]),
        );
        // Kept outside the padded centreline. These pieces do not alter verified support.
        node.properties
            .insert("collision_enabled".into(), IrValue::Bool(false));
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .map_err(|e| e.to_string())?;
    }

    for (index, (x, y, z, shape, diameter, height)) in [
        (3.44, 0.08, 3.04, RockSilhouette::RakedSlabs, 1.35, 1.12),
        (1.16, 0.03, 3.26, RockSilhouette::JointBlock, 0.66, 0.56),
        (2.41, 0.07, 3.96, RockSilhouette::LayeredStack, 1.03, 0.71),
        (3.05, 0.07, 3.65, RockSilhouette::FlatCobble, 0.53, 0.31),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rock = RockRecipe::preset(formation, diameter, height, seed + 52 + index as u64);
        rock.silhouette = if matches!(family, Family::Basalt) && index == 0 {
            RockSilhouette::ShardCluster
        } else {
            shape
        };
        rock.subdivisions = 16;
        let (draw, _) = cook_rock_preview_draw(&rock)?;
        let lowest = draw
            .vertices
            .iter()
            .map(|vertex| vertex.position[1])
            .fold(f32::INFINITY, f32::min);
        let EditorCommand::InsertNode { mut node } = (RockRecipeBinding { recipe: rock })
            .insert_command(
                node(70 + index as u32),
                format!("Chamber breakdown {index}"),
            )?
        else {
            unreachable!("rock insertion")
        };
        node.properties.insert(
            "position".into(),
            IrValue::Vec3([x, y - lowest - height * 0.26, z]),
        );
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .map_err(|e| e.to_string())?;
    }

    let mut environment = create_ir_node(node(60), "Cave daylight", "WorldEnvironment");
    environment
        .properties
        .insert("exposure_ev".into(), IrValue::F64(-1.15));
    environment.properties.insert(
        "background_color".into(),
        IrValue::Color([0.037, 0.070, 0.095, 1.0]),
    );
    environment.properties.insert(
        "ambient_color".into(),
        IrValue::Color([0.038, 0.046, 0.055, 1.0]),
    );
    scene.nodes.insert(environment.id, environment);
    let (_, eye, target) = ANGLE_VIEWS[0];
    let mut camera = create_ir_node(CAMERA, "Trail lookout", "Camera3D");
    camera
        .properties
        .insert("position".into(), IrValue::Vec3(eye));
    camera
        .properties
        .insert("target".into(), IrValue::Vec3(target));
    camera.properties.insert("fov".into(), IrValue::F64(64.0));
    scene.nodes.insert(CAMERA, camera);
    let mut sun = create_ir_node(node(61), "Exterior daylight", "DirectionalLight3D");
    sun.properties
        .insert("direction".into(), IrValue::Vec3([0.67, -0.50, 0.57]));
    sun.properties
        .insert("light_color".into(), IrValue::Color([1.0, 0.94, 0.83, 1.0]));
    sun.properties
        .insert("light_energy".into(), IrValue::F64(1.56));
    scene.nodes.insert(sun.id, sun);

    for (index, (name, position, color, power, range)) in [
        (
            "Reflected entrance light",
            [-3.76, 2.10, -0.56],
            [0.80, 0.91, 1.0],
            2.3,
            3.9,
        ),
        (
            "Raking light above the through route",
            [0.66, 1.62, 0.42],
            [1.0, 0.85, 0.65],
            1.7,
            2.8,
        ),
        (
            "Rock chamber side light",
            [2.66, 1.80, 2.58],
            [0.66, 0.83, 1.0],
            2.0,
            2.7,
        ),
        (
            "Reflected light at the far opening",
            [3.75, 1.66, -0.68],
            [0.87, 0.94, 1.0],
            2.75,
            3.5,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut light = create_ir_node(node(62 + index as u32), name, "OmniLight3D");
        light
            .properties
            .insert("position".into(), IrValue::Vec3(position));
        light
            .properties
            .insert("light_color".into(), IrValue::Vec3(color));
        light
            .properties
            .insert("light_energy".into(), IrValue::F64(power));
        light
            .properties
            .insert("omni_range".into(), IrValue::F64(range));
        light
            .properties
            .insert("shadow_enabled".into(), IrValue::Bool(false));
        scene.nodes.insert(light.id, light);
    }
    Ok(scene)
}

fn passage(
    points: &[[f32; 3]],
    half_width_m: f32,
    headroom_m: f32,
    vault_rise_m: f32,
) -> RockPassageSpec {
    RockPassageSpec {
        waypoints_m: points.to_vec(),
        half_width_m,
        headroom_m,
        vault_rise_m,
        flat_floor_allowance_m: 0.11,
    }
}

fn terrain(x0: f32, family: Family) -> RoadTerrain {
    let width = if x0 < 0.0 { 23 } else { 21 };
    let height = 25;
    let mut heights_m = Vec::with_capacity((width * height) as usize);
    for z in 0..height {
        for x in 0..width {
            heights_m.push(surface_height(
                family,
                x0 + x as f32 * 0.5,
                -6.0 + z as f32 * 0.5,
            ));
        }
    }
    RoadTerrain {
        width,
        height,
        origin_xz_m: [x0, -6.0],
        cell_size_m: 0.5,
        heights_m,
    }
}

fn surface_height(family: Family, x: f32, z: f32) -> f32 {
    let chamber_ridge = ((z - 0.68) * 0.57).clamp(0.0, 1.0);
    let skirt = ((4.40 + chamber_ridge * 0.98 - (x + 0.16 * (z * 0.78).sin()).abs()) / 1.38)
        .clamp(0.0, 1.0);
    let ridge = skirt * skirt * (3.0 - 2.0 * skirt);
    let beds = (z * 1.06 + x * 0.46).sin() * 0.24 + (z * 2.82 - x * 0.68).sin() * 0.18;
    let crest = match family {
        Family::Karst => 3.72,
        Family::Basalt => 3.87,
        Family::Sandstone => 3.43,
    };
    let outlying_ridge =
        (1.0 - ((x - 8.65) / 1.95).abs()).max(0.0) * (0.38 + 0.36 * ((z + 2.0) * 1.15).cos().abs());
    ridge * (crest + beds + chamber_ridge * 0.71) + outlying_ridge + (z * z * 0.014).min(0.24)
}

/// Regenerate the chamber in the saved cave source and its accepted terrain binding.
pub fn rebuild_branch(mut scene: IrScene) -> Result<IrScene, String> {
    let mut source = RockRecipeBinding::from_node(&scene.nodes[&CAVE])?;
    let branch = regenerated_branch();
    source.recipe.passages[1].waypoints_m = branch.to_vec();
    source.recipe.passages[2].waypoints_m = branch[2..].to_vec();
    source
        .update_command(&scene.nodes[&CAVE])?
        .apply(&mut scene)
        .map_err(|error| error.to_string())?;
    let mut accepted = TerrainRockCaveBindings::from_node(&scene.nodes[&WEST])?;
    accepted.caves.insert(CAVE, source.recipe);
    accepted
        .update_command(&scene.nodes[&WEST])?
        .apply(&mut scene)
        .map_err(|error| error.to_string())?;
    Ok(scene)
}
