// SPDX-License-Identifier: GPL-3.0-only

//! Typed Flora changes shared by the WorldForge controls and the 3D viewport.

use std::{cell::RefCell, collections::VecDeque, sync::Arc};

use bevy_math::Vec3;
use egui::{CollapsingHeader, Slider, TextEdit, Ui};
use foreplay_flora::hornbeam::{
    HornbeamError, HornbeamLod, HornbeamMesh, HornbeamSurface, grow_hornbeam,
};
use foreplay_ir::{
    EditorCommand, IrNode, IrValue, NodeId,
    flora_patch::{FloraLeafEdit, FloraPatchRecipe},
    flora_recipe::{FLORA_RECIPE_PROPERTY, FLORA_TREE_CLASS, FloraRecipe},
};
use foreplay_polyamour::TriangulatedMesh;
use foreplay_render::{HardwareDrawItem3D, HardwareVertex3D};
use serde::{Deserialize, Serialize};

use crate::ForeplayEditorApp;

#[derive(Clone, Debug, PartialEq)]
struct Draft {
    node: NodeId,
    initial: FloraRecipe,
    current: FloraRecipe,
}

#[derive(Clone, Debug, PartialEq)]
struct PatchDraft {
    node: NodeId,
    initial: FloraPatchRecipe,
    current: FloraPatchRecipe,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct HornbeamEditorState {
    new_recipe: FloraRecipe,
    #[serde(skip)]
    draft: Option<Draft>,
    #[serde(skip)]
    patch_draft: Option<PatchDraft>,
    #[serde(skip)]
    pub viewport_revision: u64,
}

impl HornbeamEditorState {
    pub fn preview_recipe(&self, node: &IrNode) -> Option<FloraRecipe> {
        let saved = FloraRecipe::from_node(node).ok()??;
        match &self.draft {
            Some(draft)
                if draft.node == node.id
                    && draft.initial == saved
                    && draft.current.validate().is_ok() =>
            {
                Some(draft.current)
            }
            _ => Some(saved),
        }
    }

    pub fn preview_patch(&self, node: &IrNode) -> Option<FloraPatchRecipe> {
        let saved = FloraPatchRecipe::from_node(node).ok()??;
        let draft = self
            .patch_draft
            .as_ref()
            .filter(|d| d.node == node.id && d.initial == saved);
        Some(draft.map_or(saved, |draft| draft.current.clone()))
    }

    fn follow(&mut self, node: Option<&IrNode>) {
        let selected = node.and_then(|node| Some((node.id, FloraRecipe::from_node(node).ok()??)));
        match selected {
            Some((id, recipe))
                if self
                    .draft
                    .as_ref()
                    .is_none_or(|d| d.node != id || d.initial != recipe) =>
            {
                self.draft = Some(Draft {
                    node: id,
                    initial: recipe,
                    current: recipe,
                });
                self.viewport_revision = self.viewport_revision.wrapping_add(1);
            }
            None if self.draft.take().is_some() => {
                self.viewport_revision = self.viewport_revision.wrapping_add(1);
            }
            _ => {}
        }
    }

    fn commit(&mut self, app: &mut ForeplayEditorApp, node: &IrNode) -> Result<(), String> {
        let Some(draft) = &self.draft else {
            return Ok(());
        };
        let expected = draft.current;
        app.execute_command(expected.update_command(node)?);
        let saved = app.session.tree.active_scene.nodes.get(&node.id);
        if saved.and_then(|node| FloraRecipe::from_node(node).ok().flatten()) != Some(expected) {
            return Err("Hornbeam edit could not be saved".into());
        }
        self.follow(saved);
        Ok(())
    }
}

pub(crate) fn insert_command(
    recipe: &FloraRecipe,
    id: NodeId,
    parent: Option<NodeId>,
    position: [f32; 3],
    scale: f32,
) -> Result<EditorCommand, String> {
    Ok(EditorCommand::InsertNode {
        node: IrNode {
            id,
            name: format!("Hornbeam {}", id.index),
            class_name: FLORA_TREE_CLASS.into(),
            parent,
            instance_scene: None,
            properties: [
                (FLORA_RECIPE_PROPERTY.into(), recipe.to_value()?),
                ("position".into(), IrValue::Vec3(position)),
                ("scale".into(), IrValue::Vec3([scale; 3])),
            ]
            .into(),
            groups: vec!["flora".into(), "vegetation".into()],
        },
    })
}

/// Draw the recipe panel. An edited tree is previewed throughout a drag, while
/// the completed gesture writes one undoable scene command.
pub(crate) fn show(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut HornbeamEditorState,
) -> Option<FloraRecipe> {
    let selected = app
        .selected_node
        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
        .cloned();
    state.follow(selected.as_ref());

    let draft = state.draft.as_mut();
    let editing = draft.is_some();
    let recipe = draft.map_or(&mut state.new_recipe, |d| &mut d.current);
    let before = *recipe;
    let mut dragging = false;
    let mut spawn = false;
    ui.heading("Hornbeam");
    if editing && let Some(node) = &selected {
        ui.label(format!("Editing {}", node.name));
        ui.horizontal_wrapped(|ui| {
            if ui.button("Frame tree").clicked() {
                frame(app, node, recipe, false);
            }
            if ui.button("Inspect leaf").clicked() {
                frame(app, node, recipe, true);
            }
        });
    }
    let seed_edit = ui.make_persistent_id(("hornbeam-seed", selected.as_ref().map(|node| node.id)));
    let seed_buffer = seed_edit.with("buffer");
    ui.horizontal_wrapped(|ui| {
        let use_hero = ui.button("Rainline hero").clicked();
        let reset = ui.button("Reset shape").clicked();
        if use_hero {
            *recipe = FloraRecipe::rainline_hero();
        }
        if reset {
            *recipe = FloraRecipe::hornbeam(recipe.seed);
        }
        if use_hero || reset {
            ui.data_mut(|data| data.remove::<String>(seed_buffer));
        }
        ui.label("Seed");
        let mut seed_text = ui
            .data_mut(|data| data.get_temp::<String>(seed_buffer))
            .unwrap_or_else(|| recipe.seed.to_string());
        let response = ui.add(
            TextEdit::singleline(&mut seed_text)
                .id(seed_edit)
                .desired_width(112.0),
        );
        let enter = response.has_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
        if enter || response.lost_focus() {
            match seed_text.trim().parse::<u64>() {
                Ok(seed) => recipe.seed = seed,
                Err(_) => {
                    ui.colored_label(
                        egui::Color32::LIGHT_RED,
                        "Enter a whole number from 0 to 2⁶⁴−1.",
                    );
                }
            }
            ui.data_mut(|data| data.remove::<String>(seed_buffer));
        } else if response.changed() {
            ui.data_mut(|data| data.insert_temp(seed_buffer, seed_text));
        }
    });

    CollapsingHeader::new("Crown and branches")
        .default_open(true)
        .show(ui, |ui| {
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.height_m, 2.5..=25.0)
                    .text("Height")
                    .suffix(" m"),
            );
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.crown_radius_m, 0.65..=12.0)
                    .text("Crown radius")
                    .suffix(" m"),
            );
            let mut first_branch = recipe.crown_base_fraction * recipe.height_m;
            let response = ui.add(
                Slider::new(
                    &mut first_branch,
                    recipe.height_m * 0.12..=recipe.height_m * 0.78,
                )
                .text("First branch")
                .suffix(" m"),
            );
            if response.changed() {
                recipe.crown_base_fraction = (first_branch / recipe.height_m).clamp(0.12, 0.78);
            }
            dragging |= response.is_pointer_button_down_on();
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.crown_taper, 0.0..=1.0).text("Crown taper"),
            );
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.branch_angle_deg, 20.0..=85.0)
                    .text("Branch angle")
                    .suffix("°"),
            );
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.canopy_density, 0.2..=1.8).text("Canopy density"),
            );
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.maturity, 0.10..=1.0).text("Maturity"),
            );
        });
    CollapsingHeader::new("Leaves")
        .default_open(true)
        .show(ui, |ui| {
            let [mut min_cm, mut max_cm] = recipe.leaf_length_m.map(|value| value * 100.0);
            let low = ui.add(
                Slider::new(&mut min_cm, 2.0..=max_cm)
                    .text("Min length")
                    .suffix(" cm"),
            );
            let high = ui.add(
                Slider::new(&mut max_cm, min_cm..=24.0)
                    .text("Max length")
                    .suffix(" cm"),
            );
            if low.changed() || high.changed() {
                recipe.leaf_length_m = [min_cm * 0.01, max_cm * 0.01];
            }
            dragging |= low.is_pointer_button_down_on() || high.is_pointer_button_down_on();
            let [mut min_width, mut max_width] = recipe.leaf_width_ratio;
            let low =
                ui.add(Slider::new(&mut min_width, 0.18..=max_width).text("Min width / length"));
            let high =
                ui.add(Slider::new(&mut max_width, min_width..=0.85).text("Max width / length"));
            if low.changed() || high.changed() {
                recipe.leaf_width_ratio = [min_width, max_width];
            }
            dragging |= low.is_pointer_button_down_on() || high.is_pointer_button_down_on();
            dragging |= add_slider(ui, Slider::new(&mut recipe.leaf_cup, 0.0..=1.0).text("Cup"));
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.serration, 0.0..=1.0).text("Serration"),
            );
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.vein_pairs, 4..=22).text("Vein pairs"),
            );
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.leaf_pairs_per_shoot, 2..=12).text("Leaf pairs per shoot"),
            );
            dragging |= add_slider(
                ui,
                Slider::new(&mut recipe.translucency, 0.0..=1.0).text("Translucency"),
            );
        });
    CollapsingHeader::new("Environment").show(ui, |ui| {
        dragging |= add_slider(
            ui,
            Slider::new(&mut recipe.gravity, 0.2..=2.0).text("Gravity"),
        );
        dragging |= add_slider(ui, Slider::new(&mut recipe.light, 0.0..=1.0).text("Light"));
        dragging |= add_slider(
            ui,
            Slider::new(&mut recipe.aridity, 0.0..=1.0).text("Aridity"),
        );
        for (wind, label) in recipe.wind.iter_mut().zip(["Wind X", "Wind Y", "Wind Z"]) {
            dragging |= add_slider(
                ui,
                Slider::new(wind, -35.0..=35.0).text(label).suffix(" m/s"),
            );
        }
    });
    let validation = recipe.validate();
    if let Err(error) = &validation {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    ui.horizontal_wrapped(|ui| {
        spawn = ui
            .add_enabled(validation.is_ok(), egui::Button::new("Add Hornbeam"))
            .clicked();
    });
    let spawn_recipe = spawn.then_some(*recipe);
    if let (Some(draft), Some(node)) = (&state.draft, &selected) {
        if before != draft.current {
            state.viewport_revision = state.viewport_revision.wrapping_add(1);
        }
        if !dragging && draft.initial != draft.current && validation.is_ok() {
            if let Err(error) = state.commit(app, node) {
                ui.colored_label(egui::Color32::LIGHT_RED, error);
            }
        }
    }
    spawn_recipe
}

pub(crate) fn show_patch(
    ui: &mut Ui,
    app: &mut ForeplayEditorApp,
    state: &mut HornbeamEditorState,
) {
    let Some(node) = app
        .selected_node
        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
        .cloned()
    else {
        return;
    };
    let Ok(Some(saved)) = FloraPatchRecipe::from_node(&node) else {
        return;
    };
    let recipe = state.preview_recipe(&node);
    if state
        .patch_draft
        .as_ref()
        .is_none_or(|draft| draft.node != node.id || draft.initial != saved)
    {
        state.patch_draft = Some(PatchDraft {
            node: node.id,
            initial: saved.clone(),
            current: saved.clone(),
        });
    }
    let draft = state.patch_draft.as_mut().expect("selected saved patch");
    let before = draft.current.clone();
    let patch = &mut draft.current;
    let mut applied = false;
    egui::CollapsingHeader::new("Rainline Flora patch")
        .default_open(true)
        .show(ui, |ui| {
            if let Some(edit) = &mut patch.leaf_edit {
                ui.label(format!(
                    "Hornbeam · shoot {} · leaf {}",
                    edit.anchor.shoot, edit.anchor.leaf_slot
                ));
                add_slider(
                    ui,
                    Slider::new(&mut edit.cup_delta, -0.9..=0.9).text("Local leaf cup"),
                );
                add_slider(
                    ui,
                    Slider::new(&mut edit.twist_delta_rad, -0.65..=0.65)
                        .text("Local leaf twist")
                        .suffix(" rad"),
                );
                if ui.button("Remove leaf correction").clicked() {
                    patch.leaf_edit = None;
                } else if let Some(recipe) = recipe
                    && let Some(preview) = cook_preview(&recipe, Some(*edit))
                    && let Some(error) = &preview.leaf_error
                {
                    ui.colored_label(
                        egui::Color32::LIGHT_RED,
                        format!("{error}. Remove the correction to pin a new leaf."),
                    );
                }
            } else if ui.button("Pin a representative crown leaf").clicked()
                && let Some(recipe) = recipe
                && let Ok(tree) = grow_hornbeam(&recipe)
                && let Some(index) = (0..tree.leaves.len()).find(|&i| tree.is_hero_leaf(i))
                && let Some(anchor) = tree.leaf_anchor(index)
            {
                patch.leaf_edit = Some(FloraLeafEdit {
                    anchor,
                    cup_delta: 0.0,
                    twist_delta_rad: 0.0,
                });
            }
            for plant in &mut patch.members {
                ui.push_id(plant.id, |ui| {
                    ui.collapsing(format!("{} {}", plant.kind.label(), plant.id), |ui| {
                        ui.add(Slider::new(&mut plant.scale, 0.25..=2.5).text("Size"));
                        ui.add(Slider::new(&mut plant.flex, 0.0..=2.5).text("Wind response"));
                        for (axis, value) in ["East", "Height", "North"]
                            .into_iter()
                            .zip(&mut plant.offset_m)
                        {
                            ui.add(Slider::new(value, -25.0..=25.0).text(axis).suffix(" m"));
                        }
                    });
                });
            }
            let changed = *patch != saved;
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(changed, egui::Button::new("Apply patch"))
                    .clicked()
                    && let Ok(command) = patch.update_command(&node)
                {
                    app.execute_command(command);
                    applied = true;
                }
                if ui
                    .add_enabled(changed, egui::Button::new("Discard changes"))
                    .clicked()
                {
                    *patch = saved;
                }
            });
        });
    if *patch != before || applied {
        state.viewport_revision = state.viewport_revision.wrapping_add(1);
    }
    if applied {
        state.patch_draft = None;
    }
}

fn add_slider(ui: &mut Ui, slider: Slider<'_>) -> bool {
    ui.add(slider).is_pointer_button_down_on()
}

fn frame(app: &mut ForeplayEditorApp, node: &IrNode, recipe: &FloraRecipe, leaf: bool) {
    app.view_mode_3d = super::viewport_3d::ViewMode3D::LitPbrAgx;
    let vector = |key| match node.properties.get(key) {
        Some(IrValue::Vec3(value)) => Some(Vec3::from_array(*value)),
        _ => None,
    };
    let position = vector("position").unwrap_or(Vec3::ZERO);
    let scale = vector("scale").unwrap_or(Vec3::ONE);
    let model = bevy_math::Mat4::from_scale_rotation_translation(
        scale,
        super::viewport_3d::node_model_rotation(node),
        position,
    );
    let camera = &mut app.camera_3d;
    if leaf && let Some(preview) = cook_preview(recipe, None) {
        let direction = (camera.eye() - camera.target).normalize_or(Vec3::X);
        let score = |vertex: &foreplay_flora::hornbeam::HornbeamVertex| {
            let p = model.transform_point3(Vec3::from_array(vertex.position)) - position;
            let center = (vertex.uv[0] - 0.5).abs() + (vertex.uv[1] - 0.5).abs();
            let facing = model
                .transform_vector3(Vec3::from_array(vertex.normal))
                .normalize_or(Vec3::Y)
                .dot(direction);
            p.dot(direction) + facing.max(0.0) * 0.74 - center * 0.36
        };
        if let Some(vertex) = preview
            .mesh
            .vertices
            .iter()
            .filter(|v| v.surface == HornbeamSurface::Lamina)
            .max_by(|left, right| score(left).total_cmp(&score(right)))
        {
            camera.target = model.transform_point3(Vec3::from_array(vertex.position));
            camera.distance = (recipe.leaf_length_m[1] * scale.abs().max_element() * 5.4).max(0.48);
            return;
        }
    }
    camera.target = model.transform_point3(Vec3::Y * recipe.height_m * 0.52);
    camera.distance = (recipe.height_m * scale.y.abs())
        .max(recipe.crown_radius_m * 2.0 * scale.abs().max_element())
        * 1.38;
}

struct HornbeamPreview {
    mesh: HornbeamMesh,
    leaf_error: Option<HornbeamError>,
}

thread_local! {
    static PREVIEWS: RefCell<VecDeque<(FloraRecipe, Option<FloraLeafEdit>, Arc<HornbeamPreview>)>> =
        const { RefCell::new(VecDeque::new()) };
}

fn cook_preview(recipe: &FloraRecipe, edit: Option<FloraLeafEdit>) -> Option<Arc<HornbeamPreview>> {
    PREVIEWS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(index) = cache
            .iter()
            .position(|(key, saved, _)| key == recipe && *saved == edit)
        {
            let entry = cache.remove(index)?;
            let preview = entry.2.clone();
            cache.push_front(entry);
            return Some(preview);
        }
        let mut tree = grow_hornbeam(recipe).ok()?;
        let leaf_error = edit.and_then(|edit| tree.apply_leaf_edit(edit).err());
        let preview = Arc::new(HornbeamPreview {
            mesh: tree.mesh(HornbeamLod::Close),
            leaf_error,
        });
        cache.push_front((*recipe, edit, preview.clone()));
        cache.truncate(3);
        Some(preview)
    })
}

pub(crate) fn triangulate(recipe: &FloraRecipe) -> Option<TriangulatedMesh> {
    let preview = cook_preview(recipe, None)?;
    let mesh = &preview.mesh;
    Some(TriangulatedMesh {
        positions: mesh
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.position))
            .collect(),
        normals: mesh
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.normal))
            .collect(),
        uvs: mesh.vertices.iter().map(|v| v.uv).collect(),
        indices: mesh.indices.clone(),
        material_slots: mesh.vertices.iter().map(|v| v.surface as u16).collect(),
    })
}

pub(crate) fn draw_item(
    recipe: &FloraRecipe,
    model: bevy_math::Mat4,
    patch: Option<&FloraPatchRecipe>,
) -> Option<HardwareDrawItem3D> {
    let preview = cook_preview(recipe, patch.and_then(|p| p.leaf_edit))?;
    let mesh = &preview.mesh;
    let mut mesh = HornbeamMesh {
        vertices: mesh.vertices.clone(),
        indices: mesh.indices.clone(),
    };
    mesh.add_lamina_backfaces();
    let mut indices = mesh.indices;
    if model.determinant().is_sign_negative() {
        for triangle in indices.chunks_exact_mut(3) {
            triangle.swap(1, 2);
        }
    }
    let mut vertices: Vec<HardwareVertex3D> = mesh
        .vertices
        .into_iter()
        .map(|vertex| {
            let [r, g, b] = vertex.preview_color();
            HardwareVertex3D {
                position: vertex.position,
                normal: vertex.normal,
                uv: vertex.uv,
                color: [r, g, b, 1.0],
                ..Default::default()
            }
        })
        .collect();
    if let Some(patch) = patch
        && model.determinant().abs() > 1e-8
    {
        let cooked = foreplay_flora::patch::cook_flora_patch(patch, Vec3::ZERO);
        let inverse = model.inverse();
        let base = vertices.len() as u32;
        for v in &cooked.vertices {
            let [r, g, b] = v.surface.color;
            vertices.push(HardwareVertex3D {
                position: inverse
                    .transform_vector3(Vec3::from(v.surface.position))
                    .to_array(),
                normal: model
                    .transpose()
                    .transform_vector3(Vec3::from(v.surface.normal))
                    .normalize()
                    .to_array(),
                uv: v.uv,
                color: [r, g, b, 1.0],
                ..Default::default()
            });
        }
        for face in cooked.indices.chunks_exact(3) {
            let [a, b, c] = [face[0] + base, face[1] + base, face[2] + base];
            let [a, b, c] = if model.determinant().is_sign_negative() {
                [a, c, b]
            } else {
                [a, b, c]
            };
            indices.extend([a, b, c, a, c, b]);
        }
    }
    Some(HardwareDrawItem3D {
        vertices,
        indices,
        model_matrix: model,
        albedo_color: [1.0; 4],
        roughness: 0.65,
        metallic: 0.0,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrScene;

    fn collect_text(shape: &egui::Shape, text: &mut String) {
        match shape {
            egui::Shape::Text(shape) => {
                text.push_str(&shape.galley.job.text);
                text.push('\n');
            }
            egui::Shape::Vec(children) => {
                for shape in children {
                    collect_text(shape, text);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn worldforge_uses_saved_patch_and_previews_the_draft() {
        let source =
            include_str!("../../../foreplay-player/src/bin/rainline/data/flora-patch.fscn");
        let mut scene = IrScene::from_fscn_str(source).unwrap();
        let node_id = *scene.nodes.keys().next().unwrap();
        let node = &scene.nodes[&node_id];
        let saved = FloraPatchRecipe::from_node(node).unwrap().unwrap();
        let mut edited = saved.clone();
        edited.members[0].scale *= 1.2;
        let state = HornbeamEditorState {
            patch_draft: Some(PatchDraft {
                node: node_id,
                initial: saved.clone(),
                current: edited.clone(),
            }),
            ..Default::default()
        };
        assert_eq!(state.preview_patch(node), Some(edited.clone()));
        assert_eq!(FloraPatchRecipe::from_node(node).unwrap(), Some(saved));
        let undoable = edited.update_command(node).unwrap();
        undoable.apply(&mut scene).unwrap();
        let reopened = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        assert_eq!(
            FloraPatchRecipe::from_node(&reopened.nodes[&node_id]).unwrap(),
            Some(edited)
        );
    }

    #[test]
    fn worldforge_hornbeam_controls_are_visible_for_a_selected_tree() {
        let mut app = ForeplayEditorApp::new("Hornbeam controls");
        let recipe = FloraRecipe::rainline_hero();
        let id = NodeId::new(142, 1).unwrap();
        app.execute_command(insert_command(&recipe, id, None, [0.0; 3], 1.0).unwrap());
        app.selected_node = Some(id);
        let context = egui::Context::default();
        let mut state = HornbeamEditorState::default();
        let mut output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(720.0, 1280.0),
                )),
                ..Default::default()
            },
            |ui| {
                assert!(show(ui, &mut app, &mut state).is_none());
            },
        );
        output.textures_delta.clear();
        let mut text = String::new();
        for shape in &output.shapes {
            collect_text(&shape.shape, &mut text);
        }
        for label in [
            "Rainline hero",
            "First branch",
            "Canopy density",
            "Serration",
            "Vein pairs",
            "Translucency",
            "Frame tree",
            "Inspect leaf",
        ] {
            assert!(text.contains(label), "missing {label:?} in {text:?}");
        }
    }

    #[test]
    fn worldforge_reports_a_displaced_pin_and_retains_the_saved_correction() {
        let recipe = FloraRecipe::rainline_hero();
        let tree = grow_hornbeam(&recipe).unwrap();
        let mut anchor = tree.leaf_anchor(0).unwrap();
        anchor.rest_attachment_m[0] += 0.10;
        let mut patch = FloraPatchRecipe::new(Vec::new()).unwrap();
        patch.leaf_edit = Some(FloraLeafEdit {
            anchor,
            cup_delta: 0.21,
            twist_delta_rad: 0.14,
        });

        let mut app = ForeplayEditorApp::new("Hornbeam pin diagnostics");
        let id = NodeId::new(142, 1).unwrap();
        app.execute_command(insert_command(&recipe, id, None, [0.0; 3], 1.0).unwrap());
        let node = &app.session.tree.active_scene.nodes[&id];
        app.execute_command(patch.update_command(node).unwrap());
        app.selected_node = Some(id);

        let mut state = HornbeamEditorState::default();
        let mut output = egui::Context::default().run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(720.0, 1280.0),
                )),
                ..Default::default()
            },
            |ui| show_patch(ui, &mut app, &mut state),
        );
        output.textures_delta.clear();
        let mut text = String::new();
        for shape in &output.shapes {
            collect_text(&shape.shape, &mut text);
        }
        assert!(
            text.contains("the leaf attachment moved beyond 4.5 cm"),
            "{text}"
        );
        let saved = &app.session.tree.active_scene.nodes[&id];
        assert_eq!(FloraPatchRecipe::from_node(saved).unwrap(), Some(patch));
    }

    #[test]
    fn hornbeam_editor_live_preview_reopens_and_undoes_the_same_recipe() {
        let mut app = ForeplayEditorApp::new("Hornbeam authoring");
        let id = NodeId::new(141, 1).unwrap();
        let recipe = FloraRecipe {
            height_m: 5.0,
            crown_radius_m: 1.5,
            canopy_density: 0.42,
            seed: 9187,
            ..FloraRecipe::rainline_hero()
        };
        let edited = FloraRecipe {
            leaf_cup: 0.92,
            leaf_length_m: [0.08, 0.14],
            crown_taper: 0.81,
            branch_angle_deg: 67.0,
            ..recipe
        };
        app.execute_command(insert_command(&recipe, id, None, [0.0; 3], 1.0).unwrap());
        app.selected_node = Some(id);
        let original = app.session.tree.active_scene.nodes[&id].clone();
        let original_preview =
            super::super::viewport_3d::resolve_node_hardware_draw_item(&app, &original);
        let direct = grow_hornbeam(&recipe).unwrap().mesh(HornbeamLod::Close);
        let mut native_preview = HornbeamMesh {
            vertices: direct.vertices.clone(),
            indices: direct.indices.clone(),
        };
        native_preview.add_lamina_backfaces();
        assert_eq!(original_preview.indices, native_preview.indices);
        assert_eq!(
            original_preview.vertices.len(),
            native_preview.vertices.len()
        );
        for (preview, native) in original_preview
            .vertices
            .iter()
            .zip(&native_preview.vertices)
        {
            assert_eq!(preview.position, native.position);
            assert_eq!(preview.normal, native.normal);
            assert_eq!(preview.uv, native.uv);
            let [r, g, b] = native.preview_color();
            assert_eq!(preview.color, [r, g, b, 1.0]);
        }
        let state = &mut app.world_forge_state.hornbeam;
        state.follow(Some(&original));
        state.draft.as_mut().unwrap().current = edited;
        let preview = super::super::viewport_3d::resolve_node_tri_mesh(&app, &original).unwrap();
        assert_ne!(
            preview.positions,
            direct
                .vertices
                .iter()
                .map(|v| Vec3::from_array(v.position))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            FloraRecipe::from_node(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            Some(recipe)
        );

        let mut state = std::mem::take(&mut app.world_forge_state.hornbeam);
        state.commit(&mut app, &original).unwrap();
        app.world_forge_state.hornbeam = state;
        let saved =
            IrScene::from_fscn_str(&app.session.tree.active_scene.to_fscn_string()).unwrap();
        assert_eq!(
            FloraRecipe::from_node(&saved.nodes[&id]).unwrap(),
            Some(edited)
        );
        assert_eq!(
            preview,
            super::super::viewport_3d::resolve_node_tri_mesh(&app, &saved.nodes[&id]).unwrap()
        );
        app.undo();
        let node = app.session.tree.active_scene.nodes[&id].clone();
        app.world_forge_state.hornbeam.follow(Some(&node));
        assert_eq!(
            app.world_forge_state.hornbeam.preview_recipe(&node),
            Some(recipe)
        );
        app.redo();
        assert_eq!(
            FloraRecipe::from_node(&app.session.tree.active_scene.nodes[&id]).unwrap(),
            Some(edited)
        );
    }
}
