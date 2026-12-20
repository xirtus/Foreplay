// SPDX-License-Identifier: MPL-2.0
//! Reference studies with distinct routes, cross-sections, and light.

use bevy_math::Quat;
use foreplay_ir::{
    EditorCommand, IrScene, IrValue,
    rock_recipe::{
        RockAttributeSplat, RockFormation, RockOutput, RockRecipe, RockRecipeBinding,
        RockSilhouette, RockSplatTarget,
    },
};
use foreplay_player::runtime::{cook_rock_preview_draw, create_ir_node};

use super::fixture::{ANGLE_VIEWS, Family, MAIN, View, WalkLayout, node};

pub struct Study {
    pub name: &'static str,
    pub description: &'static str,
    pub walk: WalkLayout,
    pub passage_profiles: [[f32; 3]; 3],
    pub interior_views: [View; 3],
    pub material: &'static str,
    pub bedding: [f32; 3],
    pub relief_m: f32,
    pub exposure_ev: f64,
    pub ambient: [f32; 3],
    lamps: [Lamp; 4],
    gravel_margins: &'static [[f32; 3]],
}

#[derive(Clone, Copy)]
struct Lamp {
    position: [f32; 3],
    target: [f32; 3],
    color: [f32; 3],
    energy: f64,
    reach: f64,
    angle: f64,
}

const fn lamp(
    position: [f32; 3],
    target: [f32; 3],
    color: [f32; 3],
    energy: f64,
    reach: f64,
    angle: f64,
) -> Lamp {
    Lamp {
        position,
        target,
        color,
        energy,
        reach,
        angle,
    }
}

pub fn for_family(family: Family) -> &'static Study {
    match family {
        Family::Basalt => &DARK_TUNNEL,
        Family::Karst => &OCHRE_CHAMBER,
        Family::Sandstone => &RIBBED_SLOT,
    }
}

const DARK_TUNNEL: Study = Study {
    name: "Dark Fractured Gravel Tunnel",
    description: "A low, bent basalt tube with angular breakdown, slate-dark walls and beds of loose gravel.",
    walk: WalkLayout {
        main: [
            MAIN[0],
            MAIN[1],
            MAIN[2],
            [-3.2, 0.09, -0.18],
            [-1.86, 0.10, -1.18],
            [0.0, 0.10, -1.28],
            [1.35, 0.12, -0.76],
            [3.20, 0.14, -0.70],
            [5.55, 0.02, -0.45],
        ],
        branch: [
            [1.35, 0.12, -0.76],
            [1.52, 0.16, 0.47],
            [1.92, 0.20, 1.62],
            [2.22, 0.25, 2.50],
        ],
        rebuilt: [
            [1.35, 0.12, -0.76],
            [1.52, 0.16, 0.47],
            [2.00, 0.28, 1.70],
            [2.33, 0.38, 2.70],
        ],
    },
    passage_profiles: [[0.94, 1.77, 0.53], [0.82, 1.92, 0.34], [1.03, 1.96, 0.34]],
    interior_views: [
        ("seam", [-2.45, 1.33, -0.78], [0.20, 1.21, -1.43]),
        ("chamber", [1.44, 1.31, 0.67], [2.43, 1.08, 2.88]),
        ("exit", [1.35, 1.29, -0.98], [5.50, 1.11, -0.43]),
    ],
    material: "rockforge/basalt",
    bedding: [25.0, 9.0, 0.61],
    relief_m: 0.23,
    exposure_ev: -1.25,
    ambient: [0.024, 0.032, 0.044],
    lamps: [
        lamp(
            [-3.40, 1.69, -0.08],
            [-1.50, 0.44, -1.47],
            [0.54, 0.73, 1.0],
            4.0,
            4.7,
            50.0,
        ),
        lamp(
            [-0.72, 1.80, -1.55],
            [0.58, 0.74, -0.42],
            [0.66, 0.82, 1.0],
            2.8,
            4.2,
            42.0,
        ),
        lamp(
            [1.93, 1.63, 1.70],
            [2.50, 0.64, 2.64],
            [0.91, 0.76, 0.52],
            2.2,
            3.0,
            49.0,
        ),
        lamp(
            [4.10, 1.84, -0.74],
            [1.74, 1.38, -1.12],
            [1.0, 0.75, 0.44],
            4.0,
            5.0,
            47.0,
        ),
    ],
    gravel_margins: &[
        [-3.18, 0.025, -0.59],
        [-2.55, 0.040, -0.97],
        [-2.00, 0.045, -1.56],
        [-1.42, 0.045, -0.83],
        [-0.80, 0.050, -1.70],
        [-0.22, 0.050, -0.95],
        [0.44, 0.060, -1.46],
        [1.11, 0.058, -1.15],
        [2.60, 0.055, -0.99],
        [1.27, 0.10, 0.84],
        [1.42, 0.13, 1.51],
        [2.89, 0.21, 2.16],
    ],
};

const OCHRE_CHAMBER: Study = Study {
    name: "Ochre Limestone Chamber",
    description: "A wide, low dissolution chamber with subdued bedrock, warm mineral washes and gravel along the margins.",
    walk: WalkLayout {
        main: [
            MAIN[0],
            MAIN[1],
            MAIN[2],
            [-3.20, 0.09, 0.08],
            [-1.85, 0.10, -0.02],
            [0.0, 0.10, -0.27],
            [1.30, 0.12, -0.22],
            [3.20, 0.14, -0.33],
            [5.55, 0.02, -0.48],
        ],
        branch: [
            [1.30, 0.12, -0.22],
            [1.47, 0.16, 0.81],
            [1.67, 0.20, 2.01],
            [2.05, 0.25, 2.97],
        ],
        rebuilt: [
            [1.30, 0.12, -0.22],
            [1.47, 0.16, 0.81],
            [1.76, 0.28, 2.09],
            [2.15, 0.38, 3.17],
        ],
    },
    passage_profiles: [[1.00, 2.04, 0.45], [0.97, 2.02, 0.49], [1.76, 2.12, 0.58]],
    interior_views: [
        ("seam", [-1.52, 1.38, 0.05], [1.57, 1.18, 0.89]),
        ("chamber", [1.14, 1.37, 1.26], [2.28, 1.14, 3.46]),
        ("exit", [1.98, 1.37, 0.39], [5.52, 1.08, -0.38]),
    ],
    material: "rockforge/sandstone",
    bedding: [17.0, 10.0, 0.36],
    relief_m: 0.16,
    exposure_ev: -0.95,
    ambient: [0.048, 0.032, 0.022],
    lamps: [
        lamp(
            [-3.78, 1.75, 0.61],
            [-1.72, 0.87, 0.65],
            [1.0, 0.88, 0.66],
            3.4,
            4.5,
            49.0,
        ),
        lamp(
            [0.37, 1.84, -0.70],
            [1.76, 0.94, 1.16],
            [1.0, 0.65, 0.39],
            4.1,
            4.8,
            50.0,
        ),
        lamp(
            [0.87, 1.80, 2.80],
            [2.96, 1.29, 3.67],
            [1.0, 0.68, 0.39],
            4.9,
            4.2,
            55.0,
        ),
        lamp(
            [3.82, 1.76, -0.80],
            [2.30, 1.12, 0.52],
            [0.90, 0.89, 0.76],
            3.0,
            4.6,
            45.0,
        ),
    ],
    gravel_margins: &[
        [0.72, 0.080, 1.48],
        [0.56, 0.105, 2.41],
        [2.73, 0.17, 2.84],
        [2.68, 0.16, 3.49],
    ],
};

const RIBBED_SLOT: Study = Study {
    name: "Ribbed Sandstone Slot",
    description: "A narrow floor beneath a tall pinched vault. Tilted stone ribbons climb the cool walls above a warm sandy tread.",
    walk: WalkLayout {
        main: [
            MAIN[0],
            MAIN[1],
            MAIN[2],
            [-3.20, 0.09, 0.08],
            [-1.85, 0.10, 0.62],
            [0.0, 0.10, 0.37],
            [1.39, 0.12, 0.14],
            [3.20, 0.14, 0.68],
            [5.55, 0.02, 0.65],
        ],
        branch: [
            [1.39, 0.12, 0.14],
            [1.60, 0.16, 1.05],
            [2.06, 0.20, 2.13],
            [2.32, 0.25, 2.92],
        ],
        rebuilt: [
            [1.39, 0.12, 0.14],
            [1.60, 0.16, 1.05],
            [2.15, 0.28, 2.21],
            [2.43, 0.38, 3.12],
        ],
    },
    passage_profiles: [[0.71, 2.02, 1.15], [0.76, 2.02, 0.96], [0.90, 2.08, 0.91]],
    interior_views: [
        ("seam", [-1.72, 1.34, 0.66], [1.49, 2.52, 0.22]),
        ("chamber", [1.63, 1.36, 1.10], [2.48, 2.19, 3.30]),
        ("exit", [2.13, 1.32, 0.34], [5.30, 1.71, 0.68]),
    ],
    material: "rockforge/slate",
    bedding: [28.0, 59.0, 0.16],
    relief_m: 0.17,
    exposure_ev: -0.99,
    ambient: [0.029, 0.041, 0.063],
    lamps: [
        lamp(
            [-3.67, 2.24, 0.08],
            [-1.72, 2.19, 1.05],
            [0.38, 0.65, 1.0],
            5.6,
            5.2,
            47.0,
        ),
        lamp(
            [0.32, 2.91, 0.34],
            [1.03, 1.65, -0.34],
            [0.46, 0.69, 1.0],
            4.65,
            4.1,
            44.0,
        ),
        lamp(
            [2.11, 2.67, 1.94],
            [2.57, 1.49, 3.09],
            [0.45, 0.66, 1.0],
            4.0,
            4.0,
            51.0,
        ),
        lamp(
            [4.12, 1.73, 0.68],
            [2.21, 0.41, 0.53],
            [1.0, 0.80, 0.56],
            3.4,
            4.8,
            38.0,
        ),
    ],
    gravel_margins: &[
        [0.19, 0.045, 0.94],
        [1.36, 0.052, -0.36],
        [2.86, 0.12, 2.42],
    ],
};

impl Study {
    pub fn views(&self) -> [View; 5] {
        [
            ANGLE_VIEWS[0],
            self.interior_views[0],
            self.interior_views[1],
            self.interior_views[2],
            ANGLE_VIEWS[4],
        ]
    }

    pub fn tune_recipe(&self, recipe: &mut RockRecipe, family: Family, detailed: bool) {
        recipe.material_id = self.material.to_owned();
        recipe.bedding_strike_deg = self.bedding[0];
        recipe.bedding_dip_deg = self.bedding[1];
        recipe.strata_spacing_m = Some(self.bedding[2]);
        recipe.structure.surface_relief_m = Some(self.relief_m);
        match family {
            Family::Basalt => {
                recipe.finish.roughness = Some(0.73);
                recipe.attribute_splats = vec![
                    splat(
                        RockSplatTarget::Moisture,
                        [-1.50, 0.55, -1.55],
                        [1.55, 0.80, 0.82],
                        0.74,
                    ),
                    splat(
                        RockSplatTarget::Moisture,
                        [0.65, 1.13, -0.32],
                        [1.05, 0.95, 0.48],
                        0.59,
                    ),
                    splat(
                        RockSplatTarget::Oxidation,
                        [3.44, 0.98, -1.48],
                        [0.95, 0.66, 0.50],
                        0.33,
                    ),
                ];
            }
            Family::Karst => {
                recipe.attribute_splats = vec![
                    splat(
                        RockSplatTarget::Oxidation,
                        [1.66, 0.90, 2.59],
                        [2.60, 0.82, 1.88],
                        0.83,
                    ),
                    splat(
                        RockSplatTarget::Oxidation,
                        [3.02, 1.76, 3.44],
                        [0.89, 0.71, 0.86],
                        0.77,
                    ),
                    splat(
                        RockSplatTarget::Salt,
                        [0.40, 0.48, 3.01],
                        [0.72, 0.49, 0.96],
                        0.33,
                    ),
                    splat(
                        RockSplatTarget::Moisture,
                        [-0.98, 0.39, -0.61],
                        [1.27, 0.42, 0.59],
                        0.44,
                    ),
                ];
            }
            Family::Sandstone => {
                recipe.structure.fold_amplitude_m = Some(0.12);
                recipe.attribute_splats = vec![
                    splat(
                        RockSplatTarget::Moisture,
                        [-0.05, 1.62, 0.89],
                        [2.40, 1.26, 0.67],
                        0.50,
                    ),
                    splat(
                        RockSplatTarget::Oxidation,
                        [2.08, 0.33, 0.43],
                        [2.17, 0.34, 0.84],
                        0.69,
                    ),
                    splat(
                        RockSplatTarget::Salt,
                        [0.18, 2.34, -0.30],
                        [1.22, 0.48, 0.64],
                        0.42,
                    ),
                ];
            }
        }
        if detailed {
            let (relief, density) = match family {
                Family::Basalt => (0.24, 0.94),
                Family::Karst => (0.10, 0.80),
                Family::Sandstone => (0.115, 0.84),
            };
            recipe.structure.face_detail_m = Some(relief);
            recipe.structure.embedded_dressing = Some(density);
            if matches!(family, Family::Sandstone) {
                recipe.structure.fold_amplitude_m = Some(0.23);
            }
        }
    }

    pub fn add_dressing(
        &self,
        scene: &mut IrScene,
        family: Family,
        seed: u64,
        detailed: bool,
    ) -> Result<(), String> {
        for (index, lamp) in self.lamps.iter().enumerate() {
            let mut node = create_ir_node(
                node(62 + index as u32),
                "Reflected cave light",
                "SpotLight3D",
            );
            let direction = std::array::from_fn(|i| lamp.target[i] - lamp.position[i]);
            node.properties.extend([
                ("position".into(), IrValue::Vec3(lamp.position)),
                ("direction".into(), IrValue::Vec3(direction)),
                ("light_color".into(), IrValue::Vec3(lamp.color)),
                ("light_energy".into(), IrValue::F64(lamp.energy)),
                ("spot_range".into(), IrValue::F64(lamp.reach)),
                ("spot_angle".into(), IrValue::F64(lamp.angle)),
                ("shadow_enabled".into(), IrValue::Bool(false)),
            ]);
            scene.nodes.insert(node.id, node);
        }

        if detailed {
            return Ok(());
        }
        for (i, position) in self.gravel_margins.iter().enumerate() {
            let dark = matches!(family, Family::Basalt);
            let mut grit = RockRecipe::preset(
                if dark {
                    RockFormation::ColumnarBasalt
                } else {
                    RockFormation::CrushedGravel
                },
                if dark { 0.91 } else { 0.58 },
                0.24,
                seed + 121 + i as u64,
            );
            grit.output = RockOutput::GravelPatch;
            grit.subdivisions = 4;
            grit.fracture_count = Some(if dark { 20 } else { 8 });
            let EditorCommand::InsertNode { mut node } = (RockRecipeBinding { recipe: grit })
                .insert_command(node(100 + i as u32), "Loose gravel".into())?
            else {
                unreachable!("rock insertion");
            };
            let [x, y, z] = *position;
            node.properties
                .insert("position".into(), IrValue::Vec3([x, y - 0.06, z]));
            EditorCommand::InsertNode { node }
                .apply(scene)
                .map_err(|error| error.to_string())?;
        }
        if matches!(family, Family::Basalt) {
            add_basalt_fractures(scene, seed)?;
        }
        Ok(())
    }
}

pub fn portal_view(family: Family) -> View {
    match family {
        Family::Basalt => ("portal", [-5.27, 1.36, 0.89], [-3.85, 1.02, -0.32]),
        Family::Karst => ("portal", [-5.61, 1.55, 0.90], [-3.82, 1.19, 0.02]),
        Family::Sandstone => ("portal", [-5.72, 1.55, -0.67], [-3.95, 1.95, 0.15]),
    }
}

pub fn detail_view(family: Family) -> View {
    match family {
        Family::Basalt => ("detail", [-2.08, 1.38, -0.96], [-0.72, 1.12, -2.08]),
        Family::Karst => ("detail", [1.27, 1.24, 1.71], [2.54, 1.06, 3.56]),
        Family::Sandstone => ("detail", [-1.08, 1.43, 0.42], [0.48, 2.25, 0.84]),
    }
}

fn add_basalt_fractures(scene: &mut IrScene, seed: u64) -> Result<(), String> {
    for (index, (x, z, width, height, yaw, silhouette)) in [
        (-2.82, 0.17, 0.68, 1.36, 0.73, RockSilhouette::RakedSlabs),
        (-2.18, -1.96, 0.61, 1.14, -0.32, RockSilhouette::JointBlock),
        (-1.46, -2.22, 0.76, 1.69, 1.12, RockSilhouette::UprightShard),
        (-0.78, -0.29, 0.63, 1.32, -0.52, RockSilhouette::RakedSlabs),
        (0.52, -2.03, 0.73, 1.49, 0.19, RockSilhouette::UprightShard),
    ]
    .into_iter()
    .enumerate()
    {
        let mut recipe = RockRecipe::preset(
            RockFormation::ColumnarBasalt,
            width,
            height,
            seed + 205 + index as u64,
        );
        recipe.silhouette = silhouette;
        recipe.subdivisions = 8;
        recipe.structure.surface_relief_m = Some(0.15);
        let (draw, _) = cook_rock_preview_draw(&recipe)?;
        let lowest = draw
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::INFINITY, f32::min);
        let EditorCommand::InsertNode { mut node } = (RockRecipeBinding { recipe })
            .insert_command(node(130 + index as u32), "Anchored basalt fracture".into())?
        else {
            unreachable!("rock insertion");
        };
        node.properties
            .insert("position".into(), IrValue::Vec3([x, -0.13 - lowest, z]));
        node.properties.insert(
            "rotation".into(),
            IrValue::Quat(Quat::from_rotation_y(yaw).to_array()),
        );
        EditorCommand::InsertNode { node }
            .apply(scene)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

const fn splat(
    target: RockSplatTarget,
    center_m: [f32; 3],
    sigma_m: [f32; 3],
    strength: f32,
) -> RockAttributeSplat {
    RockAttributeSplat {
        target,
        center_m,
        sigma_m,
        strength,
    }
}
