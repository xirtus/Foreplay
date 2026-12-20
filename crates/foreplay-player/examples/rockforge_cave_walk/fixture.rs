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

use super::studies::Study;

pub const WEST: NodeId = node(20);
pub const EAST: NodeId = node(21);
pub const ROAD: NodeId = node(30);
pub const TERRACE: [[f32; 3]; 6] = [
    [-8.55, 0.20, -3.04],
    [-7.58, 0.28, -3.58],
    [-6.60, 0.35, -4.11],
    [-5.61, 0.42, -4.55],
    [-4.62, 0.55, -4.91],
    [-3.62, 0.68, -5.19],
];
const CAVE: NodeId = node(22);
pub const CAMERA: NodeId = node(1);

pub(super) const fn node(index: u32) -> NodeId {
    NodeId {
        index,
        generation: std::num::NonZeroU32::MIN,
    }
}

pub const MAIN: [[f32; 3]; 9] = [
    [-9.02, 0.0, 0.82],
    [-7.8, 0.0, 0.25],
    [-7.27, 0.02, 0.01],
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

pub type View = (&'static str, [f32; 3], [f32; 3]);

pub const ANGLE_VIEWS: [View; 5] = [
    ("approach", [-9.74, 2.12, 1.89], [-5.31, 1.18, 0.30]),
    ("seam", [-1.59, 1.42, -0.78], [1.30, 1.10, 0.75]),
    ("chamber", [1.80, 1.35, 1.33], [2.61, 1.08, 3.34]),
    ("exit", [2.04, 1.39, 0.42], [6.05, 1.21, -0.48]),
    ("terrace", [-7.33, 2.04, -4.61], [-4.63, 0.83, -4.72]),
];

#[derive(Clone, Copy)]
pub struct WalkLayout {
    pub main: [[f32; 3]; 9],
    pub branch: [[f32; 3]; 4],
    pub rebuilt: [[f32; 3]; 4],
}

pub const ORIGINAL_WALK: WalkLayout = WalkLayout {
    main: MAIN,
    branch: BRANCH,
    rebuilt: [BRANCH[0], BRANCH[1], [1.99, 0.28, 2.11], [2.28, 0.38, 3.05]],
};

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

pub fn built_scene(
    family: Family,
    natural: bool,
    study: Option<&Study>,
    detailed: bool,
    connected: bool,
) -> Result<IrScene, String> {
    let walk = study.map_or(ORIGINAL_WALK, |study| study.walk);
    let mut scene = IrScene::new(study.map_or(family.name(), |study| study.name));
    let (formation, dressing, dissolution, crown, spacing) = family.geology();
    let seed = match family {
        Family::Karst => 93,
        Family::Basalt => 114,
        Family::Sandstone => 131,
    };
    let west = terrain(-11.0, family, study.is_some(), detailed);
    let east = terrain(0.0, family, study.is_some(), detailed);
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
    recipe.structure.natural_passage = natural;
    recipe.structure.surface_relief_m = Some(match family {
        Family::Karst => 0.17,
        Family::Basalt => 0.115,
        Family::Sandstone => 0.15,
    });
    recipe.structure.joint_azimuth_deg = match family {
        Family::Karst => 37.0,
        Family::Basalt => -12.0,
        Family::Sandstone => 57.0,
    };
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
    let profiles = study.map_or(
        [
            [width, 2.14, crown],
            [
                if matches!(family, Family::Karst) {
                    1.0
                } else {
                    0.86
                },
                2.05,
                crown * 0.92,
            ],
            [
                if matches!(family, Family::Karst) {
                    1.29
                } else {
                    1.02
                },
                1.94,
                crown * 0.90,
            ],
        ],
        |study| study.passage_profiles,
    );
    if let Some(study) = study {
        study.tune_recipe(&mut recipe, family, detailed);
    }
    if connected {
        recipe.structure.portal_ledge_m = Some(match family {
            Family::Basalt => 0.65,
            Family::Karst => 0.57,
            Family::Sandstone => 0.61,
        });
        if matches!(family, Family::Sandstone) {
            recipe.structure.rib_definition = Some(1.0);
            recipe.structure.face_detail_m = Some(0.145);
        }
    }
    recipe.passages = [&walk.main[2..], walk.branch.as_slice(), &walk.branch[2..]]
        .into_iter()
        .zip(profiles)
        .map(|(points, [width, headroom, crown])| passage(points, width, headroom, crown))
        .collect();
    // Keep the void clear of Causeway's protected terminal shoulders.
    recipe.passages[0].waypoints_m[0] = [if natural { -4.02 } else { -4.13 }, 0.11, 0.0];
    let host_material = RockRecipeBinding {
        recipe: recipe.clone(),
    }
    .to_value()?;
    for (id, grid, pad_x, face_x) in [(WEST, &west, -7.1, -2.52), (EAST, &east, 7.0, 2.52)] {
        let mut binding = TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![
                    TerrainFeature::ProtectedPad {
                        id: format!("outer-{}", id.index),
                        center_xz_m: [pad_x, 4.8],
                        radius_m: 0.35,
                        elevation_m: surface_height(family, pad_x, 4.8, study.is_some(), detailed),
                    },
                    // The authored grid already contains this rock outcrop.
                    TerrainFeature::RockBreak {
                        id: "host-rock".into(),
                        points_m: vec![[face_x, 0.0, -6.75], [face_x, 0.0, 6.75]],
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
        let mut geology =
            std::collections::BTreeMap::from([("host-rock".into(), host_material.clone())]);
        if detailed {
            let rim_x = face_x.signum() * 4.87;
            binding.recipe.features.push(TerrainFeature::RockBreak {
                id: "portal-talus".into(),
                points_m: vec![[rim_x, 0.0, -2.45], [rim_x, 0.0, 2.75]],
                half_width_m: 1.39,
                height_m: 0.38,
            });
            geology.insert("portal-talus".into(), host_material.clone());
        }
        let EditorCommand::InsertNode { mut node } = binding.insert_command(
            id,
            format!("{} terrain", if id == WEST { "West" } else { "East" }),
        )?
        else {
            unreachable!("terrain insertion")
        };
        node.properties
            .insert(ROCK_TERRAIN_GEOLOGY_PROPERTY.into(), IrValue::Map(geology));
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .map_err(|e| e.to_string())?;
    }
    for (id, name, points, width, shoulder, apron) in [
        (ROAD, "Causeway dirt approach", &MAIN[..3], 0.82, 0.20, 0.61),
        (
            node(31),
            "Causeway cliff-terrace BMX trail",
            TERRACE.as_slice(),
            0.65,
            0.16,
            0.59,
        ),
    ] {
        let road = RoadSpec {
            points_m: points.to_vec(),
            material: RoadMaterial::Dirt,
            edges: [RoadEdgeStyle::SoftVerge, RoadEdgeStyle::SoftVerge],
            half_width_m: width,
            shoulder_m: shoulder,
            apron_m: apron,
            seed,
        };
        let EditorCommand::InsertNode { mut node } = road.insert_command(id, name.into(), None)?
        else {
            unreachable!("road insertion");
        };
        node.properties
            .insert(ROAD_TERRAIN_PROPERTY.into(), west.to_value()?);
        EditorCommand::InsertNode { node }
            .apply(&mut scene)
            .map_err(|e| e.to_string())?;
    }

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
        (-4.47, 1.70, formation, dressing, 2.05, 1.93),
        (-4.38, -1.95, formation, dressing, 2.1, 1.81),
        (
            -3.93,
            2.95,
            formation,
            RockSilhouette::TalusOutcrop,
            2.75,
            1.68,
        ),
        (
            -3.92,
            -2.84,
            formation,
            RockSilhouette::RakedSlabs,
            1.80,
            1.01,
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
        if detailed && index < 10 {
            continue;
        }
        let id = node(45 + index as u32);
        let mut rock = RockRecipe::preset(form, diameter, height, seed + 21 + index as u64);
        rock.silhouette = shape;
        rock.subdivisions = if diameter > 1.4 { 10 } else { 8 };
        rock.bedding_dip_deg = 12.0;
        rock.strata_spacing_m = Some(spacing);
        rock.structure.surface_relief_m = Some(0.26);
        let (draw, _) = cook_rock_preview_draw(&rock)?;
        let lowest = draw
            .vertices
            .iter()
            .map(|vertex| vertex.position[1])
            .fold(f32::INFINITY, f32::min);
        let ground = surface_height(family, x, z, study.is_some(), detailed);
        let EditorCommand::InsertNode { mut node } = (RockRecipeBinding { recipe: rock })
            .insert_command(id, format!("RockForge portal dressing {index}"))?
        else {
            unreachable!("rock insertion")
        };
        node.properties.insert(
            "position".into(),
            IrValue::Vec3([x, ground - lowest - height * 0.48, z]),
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
        (2.41, 0.07, 3.96, RockSilhouette::TalusOutcrop, 0.88, 0.39),
        (3.05, 0.07, 3.65, RockSilhouette::FlatCobble, 0.46, 0.22),
        (0.98, 0.08, 3.39, RockSilhouette::RakedSlabs, 0.32, 0.15),
        (2.90, 0.09, 3.67, RockSilhouette::FlatCobble, 0.23, 0.11),
        (3.23, 0.07, 3.38, RockSilhouette::FlatCobble, 0.33, 0.12),
    ]
    .into_iter()
    .enumerate()
    {
        if detailed {
            continue;
        }
        let mut rock = RockRecipe::preset(formation, diameter, height, seed + 52 + index as u64);
        rock.silhouette = if matches!(family, Family::Basalt) && index == 0 {
            RockSilhouette::ShardCluster
        } else {
            shape
        };
        rock.subdivisions = 10;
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
    environment.properties.insert(
        "exposure_ev".into(),
        IrValue::F64(study.map_or(-1.15, |study| study.exposure_ev)),
    );
    environment.properties.insert(
        "background_color".into(),
        IrValue::Color([0.037, 0.070, 0.095, 1.0]),
    );
    environment.properties.insert(
        "ambient_color".into(),
        IrValue::Color({
            let [r, g, b] = study.map_or([0.030, 0.034, 0.040], |study| study.ambient);
            [r, g, b, 1.0]
        }),
    );
    scene.nodes.insert(environment.id, environment);
    let (_, eye, target) = ANGLE_VIEWS[0];
    let mut camera = create_ir_node(CAMERA, "Trail lookout", "Camera3D");
    camera
        .properties
        .insert("walk_spawn".into(), IrValue::Vec3(MAIN[0]));
    camera
        .properties
        .insert("walk_forward".into(), IrValue::Vec3([1.0, 0.0, -0.24]));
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
    sun.properties
        .insert("shadow_normal_bias_m".into(), IrValue::F64(0.058));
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
            [1.13, 1.62, 3.30],
            [0.73, 0.87, 1.0],
            1.52,
            2.65,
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
    if let Some(study) = study {
        study.add_dressing(&mut scene, family, seed, detailed)?;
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

fn terrain(x0: f32, family: Family, studies: bool, detailed: bool) -> RoadTerrain {
    const CELL_M: f32 = 0.25;
    const Z0: f32 = -9.5;
    let width = if x0 < 0.0 { 45 } else { 41 };
    let height = 77;
    let mut heights_m = Vec::with_capacity((width * height) as usize);
    for z in 0..height {
        for x in 0..width {
            heights_m.push(surface_height(
                family,
                x0 + x as f32 * CELL_M,
                Z0 + z as f32 * CELL_M,
                studies,
                detailed,
            ));
        }
    }
    RoadTerrain {
        width,
        height,
        origin_xz_m: [x0, Z0],
        cell_size_m: CELL_M,
        heights_m,
    }
}

fn ramp(value: f32, low: f32, high: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn surface_height(family: Family, x: f32, z: f32, studies: bool, detailed: bool) -> f32 {
    let chamber_ridge = ramp(z, 0.34, 2.67);
    let lateral_joints =
        (z * 1.67 + 0.28 * (z * 4.2).sin()).sin() * 0.15 + (z * 3.12 - x * 1.81).sin() * 0.086;
    let chamber_cover = if studies && matches!(family, Family::Karst) {
        1.45
    } else {
        1.01
    };
    let skirt = ((4.42 + chamber_ridge * chamber_cover - (x + lateral_joints).abs()) / 1.66)
        .clamp(0.0, 1.0);
    let dip = (z * 0.22 + x * 0.35).sin() * 0.078;
    let ledges = 0.28 * ramp(skirt + dip, 0.05, 0.26)
        + 0.37 * ramp(skirt - dip, 0.37, 0.57)
        + 0.35 * ramp(skirt + dip * 0.4, 0.65, 0.90);
    let relief = match family {
        Family::Karst => 0.70,
        Family::Basalt => 0.43,
        Family::Sandstone => 0.84,
    };
    let ridge = ramp(skirt, 0.0, 1.0) * (1.0 - relief) + ledges * relief;
    let beds = (z * 1.06 + x * 0.46).sin() * 0.24 + (z * 2.82 - x * 0.68).sin() * 0.13;
    let broken = (x * 5.85 + z * 2.3).sin() * (z * 4.1 - x * 1.43).sin() * 0.112
        + (z * 8.1 + x * 4.0).sin() * 0.036;
    let crest = match family {
        Family::Karst => 4.08,
        Family::Basalt => 4.02,
        Family::Sandstone => 3.63,
    };
    let crest = if studies {
        crest
            + match family {
                Family::Karst => chamber_ridge * 0.43,
                Family::Basalt => 0.0,
                Family::Sandstone => 1.34 * (1.0 - 0.26 * (z * 0.97).sin().abs()),
            }
    } else {
        crest
    };
    let outlying_ridge =
        (1.0 - ((x - 8.65) / 1.95).abs()).max(0.0) * (0.38 + 0.36 * ((z + 2.0) * 1.15).cos().abs());
    let terrace = ramp(-z, 2.75, 4.1) * ramp(z, -6.75, -5.5) * (0.20 + ramp(x, -7.1, -3.9) * 0.70);
    let terrace_rollers = ramp(-z, 3.0, 4.0)
        * ramp(z, -6.7, -5.5)
        * ramp(x, -7.15, -5.75)
        * (0.07 + 0.11 * (x * 4.8 + z * 1.2).sin());
    let soil = 0.035 * (x * 3.5 + z * 2.8).sin() * (z * 4.8 - x * 1.5).sin();
    let lower_hills = ramp(z.abs(), 5.6, 8.4) * (0.4 + 0.54 * (x * 0.70 + z * 0.37).cos().abs());
    let talus = if detailed {
        let center = if x > 0.0 {
            super::studies::for_family(family).walk.main[8][2]
        } else {
            0.0
        };
        let edge = (z - center).abs();
        let flank = ramp(edge, 0.96, 1.52) * (1.0 - ramp(edge, 2.37, 3.46));
        let apron = ramp(x.abs(), 3.24, 4.34) * (1.0 - ramp(x.abs(), 4.72, 6.10));
        let scree = (x * 4.1 + z * 2.4).sin().abs() * (z * 3.86 - x * 1.37).sin().abs();
        flank * apron * (0.25 + 0.48 * scree + 0.10 * (z * 11.4 - x * 6.2).sin())
    } else {
        0.0
    };
    let natural = lower_hills
        + talus
        + ridge * (crest + beds + chamber_ridge * 0.71 + broken)
        + outlying_ridge
        + terrace
        + terrace_rollers
        + soil
        + (z * z * 0.018).min(0.28);
    let track_center = -3.05 - 0.43 * (x + 8.55) - 0.17 * ((x + 8.55) * 0.66).sin();
    let bench = ramp(x, -9.6, -8.4)
        * ramp(-x, 2.65, 3.56)
        * (1.0 - ramp((z - track_center).abs(), 0.59, 1.30));
    let roller = 0.073 * (3.85 * (x + 7.1)).sin();
    let track_height = 0.24 + 0.097 * (x + 8.55) + roller + soil * 0.55;
    natural * (1.0 - bench) + track_height * bench
}

/// Regenerate the chamber in the saved cave source and its accepted terrain binding.
pub fn rebuild_branch(mut scene: IrScene, branch: &[[f32; 3]; 4]) -> Result<IrScene, String> {
    let mut source = RockRecipeBinding::from_node(&scene.nodes[&CAVE])?;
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
