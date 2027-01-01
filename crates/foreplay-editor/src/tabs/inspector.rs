//! Schema-Driven Inspector & FeelSpec Dock (`foreplay-editor`).
//!
//! Provides property drawers for every `IrValue` variant, property addition/deletion,
//! and live FeelSpec slider tuning bound to `EditorCommand` dispatches.

use crate::ForeplayEditorApp;
use crate::theme::{
    CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_GOLD_POLYAMOUR, CHROMA_VIOLET_ANIM, COLOR_ACCENT_BLUE,
    COLOR_AXIS_X, COLOR_AXIS_Y, COLOR_AXIS_Z, COLOR_ERROR_RED, COLOR_SUCCESS_GREEN,
    COLOR_TEXT_MUTED, COLOR_TEXT_NORMAL, COLOR_WARN_YELLOW, STUDIO_OBSIDIAN_ACCENT,
};
use crate::widgets::rotary_arc_knob_f64;
use egui::{DragValue, RichText, ScrollArea, Ui};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use std::collections::BTreeMap;

/// Synthetic property key for the node's editable `name` field inside [`InspectorEditBuf`].
pub const INSPECTOR_NAME_KEY: &str = "__node_name__";

/// Persistent multi-frame text edit buffer for the Inspector dock.
///
/// Keyed by `(NodeId, prop_key)` so keystrokes in Name, `String`, `NodePath`, and
/// `ResourcePath` fields persist across frames until explicitly committed (Enter /
/// focus loss) or discarded (Escape / selection switch).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InspectorEditBuf {
    pub buffers: BTreeMap<(NodeId, String), String>,
}

impl InspectorEditBuf {
    /// Returns the mutable edit buffer for `(node_id, prop_key)`, seeding it from
    /// `current_value` only when no in-progress edit exists for that key.
    pub fn buffer_mut(
        &mut self,
        node_id: NodeId,
        prop_key: &str,
        current_value: &str,
    ) -> &mut String {
        self.buffers
            .entry((node_id, prop_key.to_string()))
            .or_insert_with(|| current_value.to_string())
    }

    /// Reads the current in-progress text for `(node_id, prop_key)`, if any.
    #[must_use]
    pub fn get(&self, node_id: NodeId, prop_key: &str) -> Option<&str> {
        self.buffers
            .get(&(node_id, prop_key.to_string()))
            .map(String::as_str)
    }

    /// Removes and returns the in-progress text for `(node_id, prop_key)` on commit.
    pub fn take(&mut self, node_id: NodeId, prop_key: &str) -> Option<String> {
        self.buffers.remove(&(node_id, prop_key.to_string()))
    }

    /// Discards any in-progress edit for `(node_id, prop_key)`.
    pub fn discard(&mut self, node_id: NodeId, prop_key: &str) {
        self.buffers.remove(&(node_id, prop_key.to_string()));
    }

    /// Prunes edit buffers belonging to any node other than `selected_node`.
    pub fn retain_node(&mut self, selected_node: Option<NodeId>) {
        match selected_node {
            Some(id) => self.buffers.retain(|(k, _), _| *k == id),
            None => self.buffers.clear(),
        }
    }

    /// Clears all buffered inspector edits (e.g. when switching scene tabs).
    pub fn clear(&mut self) {
        self.buffers.clear();
    }
}

/// Commits an in-progress node rename from `app.inspector_edit_buf` using `EditorCommand::RenameNode`.
///
/// Returns `true` if a `RenameNode` command was executed.
pub fn commit_buffered_node_rename(app: &mut ForeplayEditorApp, node_id: NodeId) -> bool {
    let Some(new_name) = app.inspector_edit_buf.take(node_id, INSPECTOR_NAME_KEY) else {
        return false;
    };
    let Some(old_name) = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_id)
        .map(|n| n.name.clone())
    else {
        return false;
    };
    if new_name.is_empty() || new_name == old_name {
        return false;
    }
    app.execute_command(EditorCommand::RenameNode {
        node_id,
        old_name,
        new_name,
    });
    true
}

pub fn show_inspector(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ScrollArea::vertical().show(ui, |ui| {
        let Some(selected_id) = app.selected_node else {
            app.inspector_edit_buf.clear();
            ui.vertical_centered(|ui| {
                ui.add_space(30.0);
                ui.colored_label(COLOR_TEXT_MUTED, "No node selected.");
                ui.label("Select a node from Scene Hierarchy or Viewport to inspect.");
            });
            return;
        };

        app.inspector_edit_buf.retain_node(Some(selected_id));

        let Some(node) = app
            .session
            .tree
            .active_scene
            .nodes
            .get(&selected_id)
            .cloned()
        else {
            app.inspector_edit_buf.clear();
            ui.colored_label(COLOR_ERROR_RED, "Selected node not found in scene.");
            return;
        };

        // Header: Node ID & Class Name
        ui.horizontal(|ui| {
            ui.colored_label(
                COLOR_TEXT_MUTED,
                format!("NodeId({}:{})", node.id.index, node.id.generation),
            );
            ui.colored_label(COLOR_ACCENT_BLUE, format!("[{}]", node.class_name));
        });

        // Editable Node Name backed by persistent InspectorEditBuf + EditorCommand::RenameNode
        let mut commit_rename = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Name:").strong());
            let name_buf =
                app.inspector_edit_buf
                    .buffer_mut(selected_id, INSPECTOR_NAME_KEY, &node.name);
            let resp = ui.text_edit_singleline(name_buf);
            let escape_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));
            if resp.lost_focus() {
                if escape_pressed {
                    app.inspector_edit_buf
                        .discard(selected_id, INSPECTOR_NAME_KEY);
                } else {
                    commit_rename = true;
                }
            } else if !resp.has_focus() && !resp.changed() {
                // Keep unfocused field synchronized with external mutations (e.g. Undo/Redo).
                app.inspector_edit_buf
                    .discard(selected_id, INSPECTOR_NAME_KEY);
            }
        });
        if commit_rename {
            commit_buffered_node_rename(app, selected_id);
        }

        if let Some(inst) = &node.instance_scene {
            ui.colored_label(COLOR_SUCCESS_GREEN, format!("Instance: {inst}"));
        }

        if !node.groups.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(COLOR_TEXT_MUTED, "Groups:");
                for g in &node.groups {
                    ui.colored_label(COLOR_WARN_YELLOW, format!("#{g}"));
                }
            });
        }

        if crate::tabs::rock_forge::is_rock(&node) {
            crate::tabs::rock_forge::show_inspector(app, ui, &node);
        }

        ui.separator();
        ui.label(RichText::new("Exported Properties").strong());

        let mut commands_to_run = Vec::new();

        render_wave28_presets(ui, &node, selected_id, &mut commands_to_run);

        // Render each property drawer
        for (key, val) in &node.properties {
            if key == foreplay_ir::rock_recipe::ROCK_RECIPE_PROPERTY {
                continue;
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new(key).color(COLOR_TEXT_NORMAL));

                let (new_val, changed) =
                    render_ir_value_drawer(ui, selected_id, key, val, &mut app.inspector_edit_buf);
                if changed {
                    commands_to_run.push(EditorCommand::SetProperty {
                        node_id: selected_id,
                        key: key.clone(),
                        old_value: Some(val.clone()),
                        new_value: Some(new_val),
                    });
                }

                if ui
                    .small_button("🗑")
                    .on_hover_text("Remove property")
                    .clicked()
                {
                    commands_to_run.push(EditorCommand::SetProperty {
                        node_id: selected_id,
                        key: key.clone(),
                        old_value: Some(val.clone()),
                        new_value: None,
                    });
                }
            });
        }

        for cmd in commands_to_run {
            app.execute_command(cmd);
        }

        ui.separator();

        // + Add Property Helper
        render_add_property_helper(app, ui, selected_id);

        // Godot 4 CSG, Curve3D, Light/Probe/Volume & Live Theme/Noise/Tween Previews
        crate::godot_gizmos::show_inspector_godot_widgets(app, ui, Some(&node));

        ui.separator();
        crate::tabs::causal_strip::show_director_strip(app, ui);
    });
}

fn render_wave28_presets(
    ui: &mut Ui,
    node: &IrNode,
    node_id: NodeId,
    commands_to_run: &mut Vec<EditorCommand>,
) {
    let push_prop = |cmds: &mut Vec<EditorCommand>, key: &str, new_val: IrValue| {
        cmds.push(EditorCommand::SetProperty {
            node_id,
            key: key.to_string(),
            old_value: node.properties.get(key).cloned(),
            new_value: Some(new_val),
        });
    };

    match node.class_name.as_str() {
        "ClothMesh3D" | "BSplineCloth3D" | "CharlieFabricMaterial" => {
            ui.group(|ui| {
                ui.label(
                    RichText::new("Wave 28 Fabric & Vellum Presets")
                        .small()
                        .strong()
                        .color(COLOR_ACCENT_BLUE),
                );
                ui.horizontal_wrapped(|ui| {
                    let presets = [
                        ("Silk", "silk", 0.24_f64, 0.85_f64),
                        ("Linen", "linen", 0.58_f64, 0.95_f64),
                        ("Denim", "denim", 0.68_f64, 0.98_f64),
                        ("Velvet", "velvet", 0.32_f64, 0.90_f64),
                    ];
                    for (label, weave, sheen_rough, stiffness) in presets {
                        if ui.small_button(label).clicked() {
                            push_prop(
                                commands_to_run,
                                "weave_preset",
                                IrValue::String(weave.to_string()),
                            );
                            if node.class_name == "CharlieFabricMaterial" {
                                push_prop(
                                    commands_to_run,
                                    "sheen_roughness",
                                    IrValue::F64(sheen_rough),
                                );
                            } else if node.class_name == "ClothMesh3D" {
                                push_prop(commands_to_run, "stiffness", IrValue::F64(stiffness));
                            }
                        }
                    }
                });
            });
        }
        "VellumFluid3D" => {
            ui.group(|ui| {
                ui.label(
                    RichText::new("Wave 28 Fabric & Vellum Presets")
                        .small()
                        .strong()
                        .color(COLOR_ACCENT_BLUE),
                );
                ui.horizontal_wrapped(|ui| {
                    let presets = [
                        ("Water", 0.01_f64, 0.1_f64),
                        ("Honey", 1.5_f64, 0.25_f64),
                        ("Lava", 8.0_f64, 0.45_f64),
                    ];
                    for (label, viscosity, tension) in presets {
                        if ui.small_button(label).clicked() {
                            push_prop(
                                commands_to_run,
                                "kinematic_viscosity",
                                IrValue::F64(viscosity),
                            );
                            push_prop(commands_to_run, "surface_tension", IrValue::F64(tension));
                        }
                    }
                });
            });
        }
        _ => {}
    }
}

fn edit_persistent_text_field(
    ui: &mut Ui,
    node_id: NodeId,
    key: &str,
    current_value: &str,
    edit_buf: &mut InspectorEditBuf,
) -> Option<String> {
    let buf = edit_buf.buffer_mut(node_id, key, current_value);
    let resp = ui.text_edit_singleline(buf);
    let escape_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));
    if resp.lost_focus() {
        if escape_pressed {
            edit_buf.discard(node_id, key);
            None
        } else {
            edit_buf
                .take(node_id, key)
                .filter(|committed| committed != current_value)
        }
    } else {
        if !resp.has_focus() && !resp.changed() {
            edit_buf.discard(node_id, key);
        }
        None
    }
}

fn render_ir_value_drawer(
    ui: &mut Ui,
    node_id: NodeId,
    key: &str,
    value: &IrValue,
    edit_buf: &mut InspectorEditBuf,
) -> (IrValue, bool) {
    match value {
        IrValue::Nil => {
            ui.label("nil");
            (IrValue::Nil, false)
        }
        IrValue::Bool(b) => {
            let mut val = *b;
            let changed = ui.checkbox(&mut val, "").changed();
            (IrValue::Bool(val), changed)
        }
        IrValue::I64(n) => {
            let mut val = *n;
            let resp = ui.add(DragValue::new(&mut val).speed(1));
            (IrValue::I64(val), resp.changed())
        }
        IrValue::F64(f) => {
            let mut val = *f;
            let resp = ui.add(DragValue::new(&mut val).speed(0.1));
            (IrValue::F64(val), resp.changed())
        }
        IrValue::String(s) => {
            if let Some(committed) = edit_persistent_text_field(ui, node_id, key, s, edit_buf) {
                (IrValue::String(committed), true)
            } else {
                (IrValue::String(s.clone()), false)
            }
        }
        IrValue::Vec2(arr) => {
            let mut x = arr[0];
            let mut y = arr[1];
            ui.colored_label(COLOR_AXIS_X, "X");
            let rx = ui.add(DragValue::new(&mut x).speed(0.1));
            ui.colored_label(COLOR_AXIS_Y, "Y");
            let ry = ui.add(DragValue::new(&mut y).speed(0.1));
            let changed = rx.changed() || ry.changed();
            (IrValue::Vec2([x, y]), changed)
        }
        IrValue::Vec3(arr) => {
            let mut x = arr[0];
            let mut y = arr[1];
            let mut z = arr[2];
            ui.colored_label(COLOR_AXIS_X, "X");
            let rx = ui.add(DragValue::new(&mut x).speed(0.1));
            ui.colored_label(COLOR_AXIS_Y, "Y");
            let ry = ui.add(DragValue::new(&mut y).speed(0.1));
            ui.colored_label(COLOR_AXIS_Z, "Z");
            let rz = ui.add(DragValue::new(&mut z).speed(0.1));
            let changed = rx.changed() || ry.changed() || rz.changed();
            (IrValue::Vec3([x, y, z]), changed)
        }
        IrValue::Quat(arr) => {
            let mut q = *arr;
            let r0 = ui.add(DragValue::new(&mut q[0]).speed(0.01).prefix("X:"));
            let r1 = ui.add(DragValue::new(&mut q[1]).speed(0.01).prefix("Y:"));
            let r2 = ui.add(DragValue::new(&mut q[2]).speed(0.01).prefix("Z:"));
            let r3 = ui.add(DragValue::new(&mut q[3]).speed(0.01).prefix("W:"));
            let changed = r0.changed() || r1.changed() || r2.changed() || r3.changed();
            (IrValue::Quat(q), changed)
        }
        IrValue::Color(c) => {
            let mut col = *c;
            let resp = ui.color_edit_button_rgba_unmultiplied(&mut col);
            (IrValue::Color(col), resp.changed())
        }
        IrValue::NodePath(p) => {
            if let Some(committed) = edit_persistent_text_field(ui, node_id, key, p, edit_buf) {
                (IrValue::NodePath(committed), true)
            } else {
                (IrValue::NodePath(p.clone()), false)
            }
        }
        IrValue::ResourcePath(p) => {
            ui.label("📁");
            if let Some(committed) = edit_persistent_text_field(ui, node_id, key, p, edit_buf) {
                (IrValue::ResourcePath(committed), true)
            } else {
                (IrValue::ResourcePath(p.clone()), false)
            }
        }
        IrValue::Array(items) => {
            ui.label(format!("[{} items]", items.len()));
            (IrValue::Array(items.clone()), false)
        }
        IrValue::Map(map) => {
            ui.label(format!("Map({} entries)", map.len()));
            (IrValue::Map(map.clone()), false)
        }
    }
}

fn render_add_property_helper(app: &mut ForeplayEditorApp, ui: &mut Ui, node_id: NodeId) {
    ui.collapsing("➕ Add New Property", |ui| {
        ui.horizontal(|ui| {
            ui.label("Key:");
            ui.text_edit_singleline(&mut app.new_prop_key);
        });

        ui.horizontal(|ui| {
            ui.label("Type:");
            egui::ComboBox::from_id_salt("new_prop_type_combo")
                .selected_text(format!("{:?}", app.new_prop_type))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.new_prop_type, PropTypeChoice::F64, "F64");
                    ui.selectable_value(&mut app.new_prop_type, PropTypeChoice::Vec3, "Vec3");
                    ui.selectable_value(&mut app.new_prop_type, PropTypeChoice::String, "String");
                    ui.selectable_value(&mut app.new_prop_type, PropTypeChoice::Bool, "Bool");
                    ui.selectable_value(&mut app.new_prop_type, PropTypeChoice::I64, "I64");
                    ui.selectable_value(&mut app.new_prop_type, PropTypeChoice::Vec2, "Vec2");
                    ui.selectable_value(&mut app.new_prop_type, PropTypeChoice::Color, "Color");
                });
        });

        if ui.button("+ Insert Property").clicked() && !app.new_prop_key.is_empty() {
            let default_val = match app.new_prop_type {
                PropTypeChoice::F64 => IrValue::F64(1.0),
                PropTypeChoice::Vec3 => IrValue::Vec3([0.0, 0.0, 0.0]),
                PropTypeChoice::String => IrValue::String("new_val".into()),
                PropTypeChoice::Bool => IrValue::Bool(false),
                PropTypeChoice::I64 => IrValue::I64(0),
                PropTypeChoice::Vec2 => IrValue::Vec2([0.0, 0.0]),
                PropTypeChoice::Color => IrValue::Color([1.0, 1.0, 1.0, 1.0]),
            };

            let cmd = EditorCommand::SetProperty {
                node_id,
                key: app.new_prop_key.clone(),
                old_value: None,
                new_value: Some(default_val),
            };
            app.execute_command(cmd);
            app.new_prop_key.clear();
        }
    });
}

/// Dedicated FeelSpec live tuning dock panel.
pub fn show_feel_spec(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ScrollArea::vertical().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("3JSE FeelSpec Live Tuning").strong());
            ui.colored_label(COLOR_ACCENT_BLUE, "(Interactive Gameplay Knobs)");
        });
        ui.label(RichText::new("Every slider drag immediately updates physics and scene IR via EditorCommand::TuneFeelSpec.").small().color(COLOR_TEXT_MUTED));
        ui.separator();

        let feel_overrides = app.session.tree.active_scene.feel_overrides.clone();

        // Logic Pro 11-style Tactile Smart Controls Rack
        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("🎛 Smart Controls Rack").strong().color(STUDIO_OBSIDIAN_ACCENT));
                ui.colored_label(COLOR_TEXT_MUTED, "(Swept 270° Tactile Rotary Knobs)");
            });

            ui.horizontal_wrapped(|ui| {
                // 1. Ollie Pop Knob
                let mut pop_val = *feel_overrides.get("ollie_pop_impulse").unwrap_or(&6.8);
                if rotary_arc_knob_f64(ui, "Ollie Pop", &mut pop_val, 0.0, 20.0, CHROMA_CYAN_2D) {
                    app.execute_command(EditorCommand::TuneFeelSpec {
                        key: "ollie_pop_impulse".into(),
                        old_value: feel_overrides.get("ollie_pop_impulse").copied(),
                        new_value: Some(pop_val),
                    });
                }

                // 2. Grind Snap Knob
                let mut grind_val = *feel_overrides.get("grind_snap_radius").unwrap_or(&0.35);
                if rotary_arc_knob_f64(ui, "Grind Snap", &mut grind_val, 0.05, 2.0, CHROMA_GOLD_POLYAMOUR) {
                    app.execute_command(EditorCommand::TuneFeelSpec {
                        key: "grind_snap_radius".into(),
                        old_value: feel_overrides.get("grind_snap_radius").copied(),
                        new_value: Some(grind_val),
                    });
                }

                // 3. Gravity Scale Knob
                let mut grav_val = *feel_overrides.get("gravity_scale").unwrap_or(&1.2);
                if rotary_arc_knob_f64(ui, "Gravity", &mut grav_val, 0.1, 5.0, CHROMA_CORAL_3D) {
                    app.execute_command(EditorCommand::TuneFeelSpec {
                        key: "gravity_scale".into(),
                        old_value: feel_overrides.get("gravity_scale").copied(),
                        new_value: Some(grav_val),
                    });
                }

                // 4. Camera FOV Knob
                let mut fov_val = *feel_overrides.get("camera_fov").unwrap_or(&75.0);
                if rotary_arc_knob_f64(ui, "Cam FOV", &mut fov_val, 30.0, 120.0, CHROMA_VIOLET_ANIM) {
                    app.execute_command(EditorCommand::TuneFeelSpec {
                        key: "camera_fov".into(),
                        old_value: feel_overrides.get("camera_fov").copied(),
                        new_value: Some(fov_val),
                    });
                }
            });
        });

        ui.separator();
        ui.label(RichText::new("Parametric Fader Sliders").strong());

        // 1. Ollie Pop Impulse (Jump Height)
        feel_slider_row(
            app,
            ui,
            "ollie_pop_impulse",
            "Ollie Pop Impulse",
            "Jump vertical impulse force",
            "m/s",
            0.0,
            20.0,
            6.8,
            &feel_overrides,
        );

        // 2. Grind Snap Radius
        feel_slider_row(
            app,
            ui,
            "grind_snap_radius",
            "Grind Snap Radius",
            "Magnetic rail detection & lock distance",
            "m",
            0.05,
            2.0,
            0.35,
            &feel_overrides,
        );

        // 3. Gravity Scale
        feel_slider_row(
            app,
            ui,
            "gravity_scale",
            "Gravity Scale",
            "World gravity multiplier for skate physics",
            "x",
            0.1,
            5.0,
            1.2,
            &feel_overrides,
        );

        // 4. Camera FOV
        feel_slider_row(
            app,
            ui,
            "camera_fov",
            "Camera FOV",
            "Follow skate camera perspective field of view",
            "deg",
            30.0,
            120.0,
            75.0,
            &feel_overrides,
        );

        // Render any additional custom feel overrides
        let standard_keys = ["ollie_pop_impulse", "grind_snap_radius", "gravity_scale", "camera_fov"];
        for (key, &val) in &feel_overrides {
            if !standard_keys.contains(&key.as_str()) {
                feel_slider_row(
                    app,
                    ui,
                    key,
                    key,
                    "Custom feel parameter",
                    "unit",
                    0.0,
                    100.0,
                    val,
                    &feel_overrides,
                );
            }
        }

        ui.separator();

        // Helper to add custom feel knob
        ui.collapsing("➕ Add Custom FeelSpec Knob", |ui| {
            ui.horizontal(|ui| {
                ui.label("Knob Key:");
                ui.text_edit_singleline(&mut app.new_feel_key);
            });
            ui.horizontal(|ui| {
                ui.label("Initial Value:");
                ui.add(DragValue::new(&mut app.new_feel_value).speed(0.1));
            });
            if ui.button("+ Register Feel Knob").clicked() && !app.new_feel_key.is_empty() {
                let cmd = EditorCommand::TuneFeelSpec {
                    key: app.new_feel_key.clone(),
                    old_value: None,
                    new_value: Some(app.new_feel_value),
                };
                app.execute_command(cmd);
                app.new_feel_key.clear();
            }
        });
    });
}

#[expect(clippy::too_many_arguments)]
fn feel_slider_row(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    key: &str,
    label: &str,
    intent: &str,
    unit: &str,
    min: f64,
    max: f64,
    default_val: f64,
    current_overrides: &std::collections::BTreeMap<String, f64>,
) {
    let current_val = *current_overrides.get(key).unwrap_or(&default_val);
    let mut slider_val = current_val;

    ui.group(|ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).strong());
            ui.colored_label(COLOR_TEXT_MUTED, format!("({intent})"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.colored_label(COLOR_SUCCESS_GREEN, format!("{slider_val:.2} {unit}"));
            });
        });

        let slider = egui::Slider::new(&mut slider_val, min..=max)
            .suffix(format!(" {unit}"))
            .show_value(true);

        if ui.add(slider).changed() && (slider_val - current_val).abs() > 1e-5 {
            let cmd = EditorCommand::TuneFeelSpec {
                key: key.to_string(),
                old_value: Some(current_val),
                new_value: Some(slider_val),
            };
            app.execute_command(cmd);
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PropTypeChoice {
    F64,
    Vec3,
    String,
    Bool,
    I64,
    Vec2,
    Color,
}
