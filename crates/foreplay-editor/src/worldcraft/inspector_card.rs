//! Zone 4 — 3-Depth Progressive Inspector Card (`foreplay-editor`).
//!
//! Renders a floating borderless SexOS Dark Glass inspector on the right edge
//! whenever a scene node is selected, organized into 3 clean depth tabs:
//! - `Quick`: Capability Chips (attach/remove + FeelSpec defaults), Surface Material Swatches,
//!   and horizontal `FeelSpec` scrub bars (zero rotary knobs).
//! - `Pro`: Full UE 5.x Details + Godot Inspector parity (scrubbable XYZ transform pills,
//!   rendering/physics pill toggles, full node properties, and Universal Toolkit).
//! - `Wiring`: Godot Signals & Groups (`tabs::node_dock`) plus Script, Atlas, and 3D Wires shortcuts.
//!
//! Every scene mutation dispatches `foreplay_ir::EditorCommand` through `app.execute_command`.

use egui::{
    Color32, CornerRadius, DragValue, Frame, Margin, Order, Pos2, Rect, RichText, ScrollArea,
    Sense, Stroke, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};

use crate::modals::ActiveModal;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, COLOR_AXIS_X,
    COLOR_AXIS_Y, COLOR_AXIS_Z, SEXOS_GLASS_ACTIVE, SEXOS_GLASS_CARD, STUDIO_OBSIDIAN_ACCENT,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::icon;
use crate::worldcraft::state::{
    ActorMobility, InspectorDepth, ProDetailsFilter, SURFACE_SWATCHES, StudioTrayTab,
    WorkspaceShell,
};
use crate::{EditorWorkspace, ForeplayEditorApp};

/// Curated capability chip metadata spanning Foreplay's supported genres.
#[derive(Clone, Copy, Debug)]
struct CapabilityChipSpec {
    label: &'static str,
    group_tag: &'static str,
    feel_key: &'static str,
    feel_default: f64,
    accent: Color32,
}

const CAPABILITY_CHIPS: [CapabilityChipSpec; 12] = [
    CapabilityChipSpec {
        label: "Skate & Grind",
        group_tag: "cap:skate_grind",
        feel_key: "ollie_pop_impulse",
        feel_default: 6.8,
        accent: CHROMA_CYAN_2D,
    },
    CapabilityChipSpec {
        label: "Web Swing",
        group_tag: "cap:web_swing",
        feel_key: "web_swing_tension",
        feel_default: 1.45,
        accent: CHROMA_CORAL_3D,
    },
    CapabilityChipSpec {
        label: "Pursuit AI",
        group_tag: "cap:pursuit_ai",
        feel_key: "pursuit_aggression",
        feel_default: 0.75,
        accent: CHROMA_MAGENTA_AI,
    },
    CapabilityChipSpec {
        label: "Traffic Flow",
        group_tag: "cap:traffic_flow",
        feel_key: "traffic_cruise_speed",
        feel_default: 14.0,
        accent: CHROMA_AMBER_AUDIO,
    },
    CapabilityChipSpec {
        label: "SmartObject: Hangout",
        group_tag: "cap:smartobject_hangout",
        feel_key: "hangout_attract_radius",
        feel_default: 8.0,
        accent: CHROMA_MINT_UI,
    },
    CapabilityChipSpec {
        label: "Leviathan Patrol",
        group_tag: "cap:leviathan_patrol",
        feel_key: "leviathan_roam_radius",
        feel_default: 42.0,
        accent: CHROMA_CYAN_2D,
    },
    CapabilityChipSpec {
        label: "Friendly Companion",
        group_tag: "cap:friendly_companion",
        feel_key: "companion_follow_dist",
        feel_default: 3.2,
        accent: CHROMA_EMERALD_THREEJS,
    },
    CapabilityChipSpec {
        label: "Dialogue Ready",
        group_tag: "cap:dialogue_ready",
        feel_key: "dialogue_interact_range",
        feel_default: 3.5,
        accent: CHROMA_VIOLET_ANIM,
    },
    CapabilityChipSpec {
        label: "Bounce Pad",
        group_tag: "cap:bounce_pad",
        feel_key: "bounce_impulse",
        feel_default: 14.0,
        accent: CHROMA_GOLD_POLYAMOUR,
    },
    CapabilityChipSpec {
        label: "Wanted Heat",
        group_tag: "cap:wanted_heat",
        feel_key: "wanted_decay_rate",
        feel_default: 0.25,
        accent: CHROMA_CORAL_3D,
    },
    CapabilityChipSpec {
        label: "Diplomacy AI",
        group_tag: "cap:diplomacy_ai",
        feel_key: "diplomacy_trust_weight",
        feel_default: 0.60,
        accent: CHROMA_MAGENTA_AI,
    },
    CapabilityChipSpec {
        label: "Destructible",
        group_tag: "cap:destructible",
        feel_key: "fracture_threshold",
        feel_default: 45.0,
        accent: CHROMA_AMBER_AUDIO,
    },
];

// Commands and identity live outside presentation. Only this label atom changes
// between the two layouts. Keep full names available on hover and to AccessKit.
pub(crate) fn control(
    ui: &mut Ui,
    symbolic: bool,
    glyph: &str,
    label: &str,
    active: bool,
    accent: Color32,
    width: f32,
) -> egui::Response {
    let mut atoms = egui::Atoms::new(RichText::new(glyph).size(16.0).color(accent));
    if !symbolic {
        atoms.push_right(
            RichText::new(label)
                .size(11.5)
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
    }
    let fill = if active {
        SEXOS_GLASS_ACTIVE
    } else {
        SEXOS_GLASS_CARD
    };
    let response = ui.add(
        egui::Button::new(atoms)
            .selected(active)
            .fill(fill)
            .corner_radius(7)
            .min_size(Vec2::new(width.max(28.0), 27.0))
            .wrap_mode(egui::TextWrapMode::Extend),
    );
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, response.enabled(), active, label)
    });
    if active || response.hovered() || response.has_focus() {
        let rect = response.rect;
        let y = rect.bottom() - 1.5;
        let half = (rect.width() * 0.25).min(16.0);
        ui.painter().hline(
            rect.center().x - half..=rect.center().x + half,
            y,
            Stroke::new(if active { 2.0 } else { 1.0 }, accent),
        );
    }
    response
}

/// Width used by the inspector, including the gap to the viewport edge.
/// The mode ribbon reserves the same width to avoid placing controls beneath it.
pub(super) fn reserved_width(app: &ForeplayEditorApp, viewport_rect: Rect) -> f32 {
    if !app
        .selected_node
        .is_some_and(|id| app.session.tree.active_scene.nodes.contains_key(&id))
    {
        return 0.0;
    }
    let compact =
        app.worldcraft.symbolic && app.worldcraft.inspector_depth == InspectorDepth::Quick;
    let width: f32 = if compact { 248.0 } else { 300.0 };
    (width + 12.0).min((viewport_rect.width() - 8.0).max(32.0))
}

/// Renders Zone 4 — the 3-Depth Progressive Inspector floating on the right edge.
pub fn render_inspector_card(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: Rect) {
    let Some(selected_id) = app.selected_node else {
        return;
    };
    let Some(node) = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&selected_id)
        .cloned()
    else {
        return;
    };
    let symbolic = app.worldcraft.symbolic;
    let width = reserved_width(app, viewport_rect);
    let bottom =
        super::studio_tray::reserved_height(app.worldcraft.active_tray, viewport_rect.height());
    let top = viewport_rect.top() + 57.0;
    let max_height = (viewport_rect.bottom() - top - bottom).max(110.0);
    let anchor_pos = Pos2::new(viewport_rect.right() - width, top);

    egui::Area::new(egui::Id::new("worldcraft_inspector_card"))
        .order(Order::Foreground)
        .fixed_pos(anchor_pos)
        .movable(false)
        .show(ui.ctx(), |ui| {
            super::symbolic_widgets::sexos_glass_frame().show(ui, |ui| {
                ui.set_width(width - 32.0);
                ui.set_max_height(max_height - 16.0);
                ui.spacing_mut().button_padding = Vec2::new(5.0, 3.0);
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);

                // Reserve the right edge for actions first, even with long imported names.
                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width(), 30.0),
                    egui::Layout::right_to_left(egui::Align::Center),
                    |ui| {
                        if control(
                            ui,
                            true,
                            icon("x"),
                            "Deselect",
                            false,
                            STUDIO_OBSIDIAN_TEXT_MUTED,
                            28.0,
                        )
                        .on_hover_text("Deselect node")
                        .clicked()
                        {
                            app.selected_node = None;
                        }
                        if control(
                            ui,
                            symbolic,
                            icon("focus"),
                            "Focus",
                            false,
                            STUDIO_OBSIDIAN_TEXT_NORMAL,
                            28.0,
                        )
                        .on_hover_text("Frame selected node in 3D viewport (F)")
                        .clicked()
                        {
                            focus_camera_on_node(app, &node);
                        }
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&node.name)
                                        .strong()
                                        .size(13.0)
                                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                                )
                                .truncate(),
                            )
                            .on_hover_text(format!("{} ({})", node.name, node.class_name));
                            if !symbolic {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&node.class_name)
                                            .size(10.0)
                                            .color(CHROMA_CYAN_2D),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(&node.class_name);
                            }
                        });
                    },
                );

                ui.horizontal(|ui| {
                    let tabs = [
                        (
                            InspectorDepth::Quick,
                            icon("zap"),
                            "Quick",
                            "Capabilities, surfaces and FeelSpec",
                        ),
                        (
                            InspectorDepth::Pro,
                            icon("sliders-horizontal"),
                            "Pro",
                            "Components, transforms and toolkit",
                        ),
                        (
                            InspectorDepth::Wiring,
                            icon("workflow"),
                            "Wiring",
                            "Signals, groups, script and Atlas",
                        ),
                    ];
                    let tab_width =
                        ((ui.available_width() - 2.0 * ui.spacing().item_spacing.x) / 3.0).floor();
                    for (depth, glyph, label, detail) in tabs {
                        let active = app.worldcraft.inspector_depth == depth;
                        let color = if active {
                            CHROMA_CYAN_2D
                        } else {
                            STUDIO_OBSIDIAN_TEXT_MUTED
                        };
                        if control(ui, symbolic, glyph, label, active, color, tab_width)
                            .on_hover_text(format!("{label} · {detail}"))
                            .clicked()
                        {
                            app.worldcraft.inspector_depth = depth;
                        }
                    }
                });

                // Leave the tabs fixed. Specialist panels can exceed a narrow card;
                // give their controls a horizontal scroll path instead of clipping them.
                ui.add_space(3.0);
                let remaining = (max_height - (ui.cursor().top() - top) - 8.0).max(20.0);
                ScrollArea::both()
                    .id_salt((
                        "worldcraft_inspector_scroll",
                        app.worldcraft.inspector_depth,
                    ))
                    .max_width(ui.available_width())
                    .max_height(remaining)
                    .min_scrolled_height(20.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| match app.worldcraft.inspector_depth {
                        InspectorDepth::Quick => render_quick_tab(app, ui, selected_id, &node),
                        InspectorDepth::Pro => render_pro_tab(app, ui, selected_id, &node),
                        InspectorDepth::Wiring => render_wiring_tab(app, ui, &node),
                    });
            });
        });
}

fn focus_camera_on_node(app: &mut ForeplayEditorApp, node: &IrNode) {
    let pos = match node.properties.get("position") {
        Some(IrValue::Vec3([x, y, z])) => bevy_math::Vec3::new(*x, *y, *z),
        Some(IrValue::Vec2([x, y])) => bevy_math::Vec3::new(*x, *y, 0.0),
        _ => bevy_math::Vec3::ZERO,
    };
    app.camera_3d.target = pos;
    app.camera_3d.distance = app.camera_3d.distance.clamp(4.0, 12.0);
}

// =========================================================================
// Depth 1: Quick Tab (Capability Chips, Surface Swatches, FeelSpec Bars)
// =========================================================================

fn render_quick_tab(app: &mut ForeplayEditorApp, ui: &mut Ui, node_id: NodeId, node: &IrNode) {
    if crate::tabs::rock_forge::is_rock(node) {
        crate::tabs::rock_forge::show_inspector(app, ui, node);
        return;
    }

    // 1. Equipped Capability Chips
    let symbolic = app.worldcraft.symbolic;
    section_heading(ui, symbolic, icon("blocks"), "Capabilities");
    ui.add_space(4.0);

    let mut chip_cmds: Vec<EditorCommand> = Vec::new();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
        for chip in &CAPABILITY_CHIPS {
            let equipped = node.groups.iter().any(|g| g == chip.group_tag)
                || node.properties.contains_key(chip.group_tag);

            let hover = if equipped {
                format!("Remove {} capability", chip.label)
            } else {
                format!(
                    "Attach {} capability (sets {} = {:.2})",
                    chip.label, chip.feel_key, chip.feel_default
                )
            };

            let glyph = feel_glyph(chip.feel_key).expect("curated capability has a glyph");
            let color = if equipped {
                chip.accent
            } else {
                STUDIO_OBSIDIAN_TEXT_NORMAL
            };
            let label = format!("{} {}", if equipped { "✓" } else { "+" }, chip.label);
            if control(ui, symbolic, glyph, &label, equipped, color, 32.0)
                .on_hover_text(hover)
                .clicked()
            {
                let old_groups = node.groups.clone();
                let mut new_groups = old_groups.clone();
                if equipped {
                    new_groups.retain(|g| g != chip.group_tag);
                    chip_cmds.push(EditorCommand::SetGroups {
                        node_id,
                        old_groups,
                        new_groups,
                    });
                } else {
                    if !new_groups.iter().any(|g| g == chip.group_tag) {
                        new_groups.push(chip.group_tag.to_string());
                    }
                    chip_cmds.push(EditorCommand::SetGroups {
                        node_id,
                        old_groups,
                        new_groups,
                    });
                    let old_feel = app
                        .session
                        .tree
                        .active_scene
                        .feel_overrides
                        .get(chip.feel_key)
                        .copied();
                    chip_cmds.push(EditorCommand::TuneFeelSpec {
                        key: chip.feel_key.to_string(),
                        old_value: old_feel,
                        new_value: Some(chip.feel_default),
                    });
                }
            }
        }
    });

    for cmd in chip_cmds {
        app.execute_command(cmd);
    }

    ui.add_space(10.0);

    // 2. Surface Material Swatches
    section_heading(ui, symbolic, icon("palette"), "Surface material");
    ui.add_space(5.0);

    let current_hex = match node.properties.get("albedo_hex") {
        Some(IrValue::String(s)) => Some(s.as_str()),
        _ => None,
    };

    Frame::new()
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                // Equal click targets keep the palette on one line, even at 960px.
                ui.spacing_mut().item_spacing.x = 0.0;
                let cell = (ui.available_width() / SURFACE_SWATCHES.len() as f32)
                    .floor()
                    .max(22.0);
                for (idx, (name, hex, color)) in SURFACE_SWATCHES.iter().enumerate() {
                    let is_active = current_hex == Some(*hex);
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(cell, 22.0), Sense::click());
                    resp.widget_info(|| {
                        egui::WidgetInfo::selected(
                            egui::WidgetType::Button,
                            resp.enabled(),
                            is_active,
                            name,
                        )
                    });
                    let radius = if resp.hovered() || resp.has_focus() {
                        10.5
                    } else {
                        9.0
                    };
                    // Some materials (notably Obsidian) match the panel background.
                    ui.painter().circle(
                        rect.center(),
                        radius,
                        *color,
                        Stroke::new(1.0, Color32::from_white_alpha(78)),
                    );
                    if is_active {
                        ui.painter().circle_stroke(
                            rect.center(),
                            11.0,
                            Stroke::new(2.0, Color32::WHITE),
                        );
                    }
                    if resp.on_hover_text(format!("{name} ({hex})")).clicked() {
                        app.worldcraft.active_swatch_idx = idx;
                        app.execute_command(EditorCommand::SetProperty {
                            node_id,
                            key: "albedo_hex".into(),
                            old_value: node.properties.get("albedo_hex").cloned(),
                            new_value: Some(IrValue::String((*hex).to_string())),
                        });
                    }
                }
            });
        });

    ui.add_space(10.0);

    // 3. Horizontal FeelSpec Scrub Bars (NO rotary knobs!)
    section_heading(ui, symbolic, icon("sliders-vertical"), "Scene FeelSpec");
    ui.add_space(5.0);

    let feel_snapshot = app.session.tree.active_scene.feel_overrides.clone();
    if feel_snapshot.is_empty() {
        ui.label(
            RichText::new("No FeelSpec parameters yet — equip a capability or add one below.")
                .size(11.0)
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
    } else {
        for (idx, (key, val)) in feel_snapshot.iter().enumerate() {
            let (min, max) = feel_range_for_key(key, *val);
            let accent = feel_accent_for_index(idx);
            let mut next_val = *val;
            if horizontal_feel_scrub_bar(ui, symbolic, key, &mut next_val, min, max, accent)
                && (next_val - *val).abs() > 1e-5
            {
                app.execute_command(EditorCommand::TuneFeelSpec {
                    key: key.clone(),
                    old_value: Some(*val),
                    new_value: Some(next_val),
                });
            }
            ui.add_space(4.0);
        }
    }

    ui.add_space(6.0);

    // 1-Click Add FeelSpec Parameter
    Frame::new()
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let edit = egui::TextEdit::singleline(&mut app.new_feel_key)
                    .hint_text("new_feel_param")
                    .frame(egui::Frame::NONE)
                    .desired_width((ui.available_width() - 106.0).clamp(50.0, 135.0));
                ui.add(edit);

                ui.add(
                    DragValue::new(&mut app.new_feel_value)
                        .speed(0.1)
                        .max_decimals(2),
                );

                if control(
                    ui,
                    symbolic,
                    icon("plus"),
                    "Add",
                    false,
                    CHROMA_MINT_UI,
                    28.0,
                )
                .on_hover_text("Add or update a scene FeelSpec parameter")
                .clicked()
                {
                    let key = if app.new_feel_key.trim().is_empty() {
                        format!(
                            "custom_feel_{}",
                            app.session.tree.active_scene.feel_overrides.len() + 1
                        )
                    } else {
                        app.new_feel_key.trim().to_string()
                    };
                    let old_value = app
                        .session
                        .tree
                        .active_scene
                        .feel_overrides
                        .get(&key)
                        .copied();
                    app.execute_command(EditorCommand::TuneFeelSpec {
                        key,
                        old_value,
                        new_value: Some(app.new_feel_value),
                    });
                    app.new_feel_key.clear();
                }
            });
        });
}

// Keep user-defined keys readable. Only the closed set of known parameters has
// a shorthand, so two custom properties never collapse into identical controls.
fn feel_glyph(key: &str) -> Option<&'static str> {
    Some(match key {
        "ollie_pop_impulse" => icon("ice-skate"),
        "web_swing_tension" => icon("spline"),
        "pursuit_aggression" => icon("radar"),
        "traffic_cruise_speed" => icon("car"),
        "hangout_attract_radius" => icon("armchair"),
        "leviathan_roam_radius" => icon("fish"),
        "companion_follow_dist" => icon("users"),
        "dialogue_interact_range" => icon("messages-square"),
        "bounce_impulse" => icon("circle-bounce"),
        "wanted_decay_rate" => icon("flame"),
        "diplomacy_trust_weight" => icon("handshake"),
        "fracture_threshold" => icon("unplug"),
        "gravity_scale" => icon("arrow-down-to-line"),
        "grind_snap_radius" => icon("radius"),
        "camera_fov" => icon("camera"),
        "skate_speed" => icon("gauge"),
        _ => return None,
    })
}

fn feel_range_for_key(key: &str, current: f64) -> (f64, f64) {
    let (base_min, base_max): (f64, f64) = match key {
        "ollie_pop_impulse" => (0.0, 20.0),
        "grind_snap_radius" => (0.05, 2.5),
        "gravity_scale" => (0.1, 5.0),
        "camera_fov" => (30.0, 120.0),
        "web_swing_tension" => (0.2, 4.0),
        "pursuit_aggression" | "diplomacy_trust_weight" | "wanted_decay_rate" => (0.0, 1.0),
        _ => (0.0, (current.abs() * 2.0).max(20.0)),
    };
    (base_min.min(current), base_max.max(current))
}

fn feel_accent_for_index(idx: usize) -> Color32 {
    const PALETTE: [Color32; 6] = [
        CHROMA_CYAN_2D,
        CHROMA_MINT_UI,
        CHROMA_GOLD_POLYAMOUR,
        CHROMA_CORAL_3D,
        CHROMA_VIOLET_ANIM,
        CHROMA_MAGENTA_AI,
    ];
    PALETTE[idx % PALETTE.len()]
}

/// One binding for the precise numerical editor and its scrub track.
fn horizontal_feel_scrub_bar(
    ui: &mut Ui,
    symbolic: bool,
    key: &str,
    value: &mut f64,
    min: f64,
    max: f64,
    accent: Color32,
) -> bool {
    let span = (max - min).max(1e-5);
    let glyph = feel_glyph(key);
    let show_key = !symbolic || glyph.is_none();
    let mut changed = false;

    Frame::new()
        .fill(SEXOS_GLASS_CARD)
        .corner_radius(8)
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            if show_key {
                ui.add(
                    egui::Label::new(
                        RichText::new(key)
                            .size(11.0)
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    )
                    .truncate(),
                )
                .on_hover_text(key);
            }
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(glyph.unwrap_or_else(|| icon("settings-2")))
                        .size(16.0)
                        .color(accent),
                )
                .on_hover_text(key);
                ui.spacing_mut().interact_size.x = 56.0;
                let width = (ui.available_width() - 56.0 - ui.spacing().item_spacing.x).max(28.0);
                let (rect, response) =
                    ui.allocate_exact_size(Vec2::new(width, 22.0), Sense::click_and_drag());
                if (response.clicked() || response.dragged())
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let t = ((pos.x - rect.left()) / width).clamp(0.0, 1.0);
                    *value = min + t as f64 * span;
                    changed = true;
                }
                response.widget_info(|| {
                    egui::WidgetInfo::labeled(egui::WidgetType::Slider, response.enabled(), key)
                });
                response.on_hover_text(format!("{key} · {min:.2} – {max:.2}"));

                let t = ((*value - min) / span).clamp(0.0, 1.0) as f32;
                let x = rect.left() + width * t;
                let y = rect.center().y;
                let painter = ui.painter();
                painter.hline(rect.x_range(), y, Stroke::new(3.0, SEXOS_GLASS_ACTIVE));
                painter.hline(rect.left()..=x, y, Stroke::new(3.0, accent));
                painter.circle_filled(Pos2::new(x, y), 4.5, Color32::WHITE);

                let suffix = match key {
                    "gravity_scale" => "×",
                    "camera_fov" => "°",
                    _ => "",
                };
                let number = ui
                    .add(
                        DragValue::new(value)
                            .speed((span * 0.005).max(0.01))
                            .range(min..=max)
                            .suffix(suffix)
                            .max_decimals(2),
                    )
                    .on_hover_text(format!("{key} · Drag to adjust, click to type"));
                changed |= number.changed();
            });
        });
    changed
}

// =========================================================================
// Depth 2: Pro Tab (UE5 Details + Godot Inspector + Universal Toolkit)
// =========================================================================

fn render_pro_tab(app: &mut ForeplayEditorApp, ui: &mut Ui, node_id: NodeId, node: &IrNode) {
    let symbolic = app.worldcraft.symbolic;
    // 0a. Child Component Sub-Tree (UE5 Actor Component Tree parity)
    let mut children: Vec<(NodeId, String, String)> = app
        .session
        .tree
        .active_scene
        .nodes
        .values()
        .filter(|n| n.parent == Some(node_id))
        .map(|n| (n.id, n.name.clone(), n.class_name.clone()))
        .collect();
    children.sort_by(|a, b| a.1.cmp(&b.1));

    Frame::new()
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                section_heading(ui, symbolic, icon("component"), "Components");
                ui.label(
                    RichText::new(format!("({})", children.len() + 1))
                        .size(10.0)
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if control(
                        ui,
                        symbolic,
                        icon("plus"),
                        "Child",
                        false,
                        CHROMA_MINT_UI,
                        28.0,
                    )
                    .on_hover_text("Create a child component node under the selected node")
                    .clicked()
                    {
                        app.active_modal = Some(ActiveModal::CreateNodeDialog);
                    }
                });
            });

            ui.add_space(4.0);

            // Root (selected) node row
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(icon("box"))
                        .size(15.0)
                        .color(STUDIO_OBSIDIAN_ACCENT),
                );
                ui.add(
                    egui::Label::new(
                        RichText::new(&node.name)
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .truncate(),
                )
                .on_hover_text(format!("{} ({})", node.name, node.class_name));
            });

            // Direct child nodes
            let mut select_child: Option<NodeId> = None;
            for (child_id, child_name, child_class) in &children {
                ui.horizontal(|ui| {
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(icon("corner-down-right"))
                            .size(12.5)
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    let display = if symbolic {
                        child_name.to_string()
                    } else {
                        format!("{child_name}  ({child_class})")
                    };
                    let child_btn = egui::Button::new(
                        RichText::new(display)
                            .size(10.5)
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(6))
                    .truncate();
                    if ui
                        .add(child_btn)
                        .on_hover_text(format!("Select {child_name} ({child_class})"))
                        .clicked()
                    {
                        select_child = Some(*child_id);
                    }
                });
            }

            if let Some(cid) = select_child {
                app.selected_node = Some(cid);
            }
        });

    ui.add_space(8.0);

    // 0b. ProDetailsFilter Category Pills (UE5 Details Category Filter parity)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
        for cat in ProDetailsFilter::ALL {
            let active = app.worldcraft.pro_details_filter == cat;
            let glyph = match cat {
                ProDetailsFilter::All => icon("layout-grid"),
                ProDetailsFilter::Transform => icon("move-3d"),
                ProDetailsFilter::Physics => icon("orbit"),
                ProDetailsFilter::Rendering => icon("eye"),
                ProDetailsFilter::AiLogic => icon("brain"),
                ProDetailsFilter::Toolkit => icon("toolbox"),
            };
            let color = if active {
                CHROMA_CYAN_2D
            } else {
                STUDIO_OBSIDIAN_TEXT_NORMAL
            };
            if control(ui, symbolic, glyph, cat.label(), active, color, 35.0)
                .on_hover_text(format!("Show {} details", cat.label()))
                .clicked()
            {
                app.worldcraft.pro_details_filter = cat;
            }
        }
    });

    ui.add_space(8.0);

    let filter = app.worldcraft.pro_details_filter;
    let show_transform = matches!(filter, ProDetailsFilter::All | ProDetailsFilter::Transform);
    let show_rendering = matches!(filter, ProDetailsFilter::All | ProDetailsFilter::Rendering);
    let show_physics = matches!(filter, ProDetailsFilter::All | ProDetailsFilter::Physics);
    let show_ai = matches!(filter, ProDetailsFilter::All | ProDetailsFilter::AiLogic);
    let show_toolkit = matches!(filter, ProDetailsFilter::All | ProDetailsFilter::Toolkit);

    // 1. Transform Scrubbable Pills + Scale Lock + Reset Arrows + Mobility Segmented Pill
    if show_transform {
        section_heading(ui, symbolic, icon("move-3d"), "Transform");
        ui.add_space(4.0);

        for (key, label, glyph, default, speed) in [
            ("position", "Position", icon("move"), [0.0; 3], 0.1),
            ("rotation", "Rotation", icon("rotate-3d"), [0.0; 3], 0.5),
            ("scale", "Scale", icon("scaling"), [1.0; 3], 0.05),
        ] {
            let values = read_vec3(node, key, default);
            let lock = (key == "scale").then_some(&mut app.worldcraft.scale_locked);
            if let Some(new_values) =
                render_vec3_pill_row(ui, symbolic, (label, glyph), values, default, speed, lock)
            {
                app.execute_command(EditorCommand::SetProperty {
                    node_id,
                    key: key.into(),
                    old_value: node.properties.get(key).cloned(),
                    new_value: Some(IrValue::Vec3(new_values)),
                });
            }
            ui.add_space(3.0);
        }

        // Mobility Segmented Pill: Static | Stationary | Movable
        let current_mobility = read_mobility(node);
        section_heading(ui, symbolic, icon("move-horizontal"), "Mobility");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for mob in ActorMobility::ALL {
                let active = current_mobility == mob;
                let (glyph, accent) = match mob {
                    ActorMobility::Static => (icon("anchor"), CHROMA_CYAN_2D),
                    ActorMobility::Stationary => (icon("pin"), CHROMA_GOLD_POLYAMOUR),
                    ActorMobility::Movable => (icon("move"), CHROMA_CORAL_3D),
                };
                if control(ui, symbolic, glyph, mob.label(), active, accent, 52.0)
                    .on_hover_text(format!("Set mobility to {}", mob.label()))
                    .clicked()
                    && !active
                {
                    app.execute_command(EditorCommand::SetProperty {
                        node_id,
                        key: "mobility".into(),
                        old_value: node.properties.get("mobility").cloned(),
                        new_value: Some(IrValue::String(mob.label().to_string())),
                    });
                }
            }
        });

        ui.add_space(10.0);
    }

    // 2. UE5 Rendering, Physics & AI Pill Toggles
    if show_rendering || show_physics || show_ai {
        let (section, heading) = match filter {
            ProDetailsFilter::Rendering => (icon("eye"), "Rendering"),
            ProDetailsFilter::Physics => (icon("orbit"), "Physics"),
            ProDetailsFilter::AiLogic => (icon("brain"), "AI & SmartObjects"),
            _ => (icon("settings-2"), "Rendering & physics"),
        };
        section_heading(ui, symbolic, section, heading);

        let mut toggle_cmds: Vec<EditorCommand> = Vec::new();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);

            let toggles = [
                (
                    icon("contrast"),
                    "Cast Shadow",
                    "cast_shadow",
                    true,
                    CHROMA_GOLD_POLYAMOUR,
                    show_rendering,
                ),
                (
                    icon("boxes"),
                    "Nanite Meshlets",
                    "nanite_meshlets",
                    true,
                    CHROMA_CYAN_2D,
                    show_rendering,
                ),
                (
                    icon("squares-intersect"),
                    "Collision Enabled",
                    "collision_enabled",
                    true,
                    CHROMA_MINT_UI,
                    show_physics,
                ),
                (
                    icon("radio"),
                    "SmartObject Advertise",
                    "smartobject_advertise",
                    false,
                    CHROMA_MAGENTA_AI,
                    show_ai,
                ),
            ];

            for (glyph, label, prop_key, default_val, accent, visible) in toggles {
                if !visible {
                    continue;
                }
                let cur = read_bool(node, prop_key, default_val);
                let status = if cur { "On" } else { "Off" };
                let color = if cur {
                    accent
                } else {
                    STUDIO_OBSIDIAN_TEXT_MUTED
                };
                if control(ui, symbolic, glyph, label, cur, color, 38.0)
                    .on_hover_text(format!("{label} · {status}"))
                    .clicked()
                {
                    toggle_cmds.push(EditorCommand::SetProperty {
                        node_id,
                        key: prop_key.into(),
                        old_value: node.properties.get(prop_key).cloned(),
                        new_value: Some(IrValue::Bool(!cur)),
                    });
                }
            }
        });

        for cmd in toggle_cmds {
            app.execute_command(cmd);
        }

        ui.add_space(10.0);
    }

    // 3. All Node Properties (full Godot Inspector parity)
    if filter == ProDetailsFilter::All {
        egui::CollapsingHeader::new(
            RichText::new(if symbolic {
                icon("list-tree")
            } else {
                "All Node Properties"
            })
            .size(if symbolic { 16.0 } else { 11.5 })
            .strong()
            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        )
        .id_salt("wc_pro_all_props")
        .default_open(false)
        .show(ui, |ui| {
            crate::tabs::inspector::show_inspector(app, ui);
        })
        .header_response
        .on_hover_text("All Node Properties");

        ui.add_space(4.0);
    }

    // 4. Universal Toolkit (GAS/AI/Water/Locomotion)
    if show_toolkit {
        egui::CollapsingHeader::new(
            RichText::new(if symbolic {
                icon("toolbox")
            } else {
                "Universal Toolkit (GAS/AI/Water/Locomotion)"
            })
            .size(if symbolic { 16.0 } else { 11.5 })
            .strong()
            .color(STUDIO_OBSIDIAN_ACCENT),
        )
        .id_salt("wc_pro_universal_toolkit")
        .default_open(filter == ProDetailsFilter::Toolkit)
        .show(ui, |ui| {
            let cmds = app.toolkit_panel.ui(ui, &app.session.tree.active_scene);
            for cmd in cmds {
                app.execute_command(cmd);
            }
        })
        .header_response
        .on_hover_text("Universal Toolkit (GAS/AI/Water/Locomotion)");
    }
}

fn read_mobility(node: &IrNode) -> ActorMobility {
    match node.properties.get("mobility") {
        Some(IrValue::String(s)) => match s.as_str() {
            "Static" => ActorMobility::Static,
            "Stationary" => ActorMobility::Stationary,
            _ => ActorMobility::Movable,
        },
        _ => {
            if read_bool(node, "is_dynamic", true) {
                ActorMobility::Movable
            } else {
                ActorMobility::Static
            }
        }
    }
}

fn read_vec3(node: &IrNode, key: &str, default: [f32; 3]) -> [f32; 3] {
    match node.properties.get(key) {
        Some(IrValue::Vec3(v)) => *v,
        Some(IrValue::Vec2([x, y])) => [*x, *y, default[2]],
        _ => default,
    }
}

fn read_bool(node: &IrNode, key: &str, default: bool) -> bool {
    match node.properties.get(key) {
        Some(IrValue::Bool(b)) => *b,
        _ => default,
    }
}

fn render_vec3_pill_row(
    ui: &mut Ui,
    symbolic: bool,
    (label, glyph): (&str, &str),
    values: [f32; 3],
    default: [f32; 3],
    speed: f64,
    uniform_lock: Option<&mut bool>,
) -> Option<[f32; 3]> {
    let mut x = values[0];
    let mut y = values[1];
    let mut z = values[2];
    let mut x_changed = false;
    let mut y_changed = false;
    let mut z_changed = false;
    let mut reset_clicked = false;
    let mut is_locked = uniform_lock.as_deref().copied().unwrap_or(false);

    let is_modified = (values[0] - default[0]).abs() > 1e-4
        || (values[1] - default[1]).abs() > 1e-4
        || (values[2] - default[2]).abs() > 1e-4;

    Frame::new()
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(6, 5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            if !symbolic {
                ui.label(
                    RichText::new(label)
                        .size(11.0)
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.spacing_mut().button_padding.x = 4.0;
                ui.label(
                    RichText::new(glyph)
                        .size(16.0)
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                )
                .on_hover_text(label);

                // Leave the same two action slots after every XYZ row, including
                // rows without a lock, so all three axes and resets align.
                let axis_width = ((ui.available_width() - 2.0 * 28.0 - 4.0 * 3.0) / 3.0).floor();
                ui.spacing_mut().interact_size.x = axis_width.max(42.0);
                x_changed = axis_drag_pill(ui, label, "X", COLOR_AXIS_X, &mut x, speed);
                y_changed = axis_drag_pill(ui, label, "Y", COLOR_AXIS_Y, &mut y, speed);
                z_changed = axis_drag_pill(ui, label, "Z", COLOR_AXIS_Z, &mut z, speed);

                if let Some(lock_flag) = uniform_lock {
                    let glyph = if *lock_flag {
                        icon("lock")
                    } else {
                        icon("lock-open")
                    };
                    let color = if *lock_flag {
                        CHROMA_GOLD_POLYAMOUR
                    } else {
                        STUDIO_OBSIDIAN_TEXT_MUTED
                    };
                    if control(
                        ui,
                        true,
                        glyph,
                        "Uniform scale lock",
                        *lock_flag,
                        color,
                        28.0,
                    )
                    .on_hover_text("Toggle uniform scale lock (X/Y/Z)")
                    .clicked()
                    {
                        *lock_flag = !*lock_flag;
                        is_locked = *lock_flag;
                    }
                } else {
                    ui.add_space(31.0);
                }

                let reset_color = if is_modified {
                    STUDIO_OBSIDIAN_ACCENT
                } else {
                    STUDIO_OBSIDIAN_TEXT_MUTED
                };
                if control(
                    ui,
                    true,
                    icon("rotate-ccw"),
                    &format!("Reset {label}"),
                    false,
                    reset_color,
                    28.0,
                )
                .on_hover_text(format!(
                    "Reset {label} to [{:.0}, {:.0}, {:.0}]",
                    default[0], default[1], default[2]
                ))
                .clicked()
                {
                    reset_clicked = true;
                }
            });
        });

    if reset_clicked {
        return Some(default);
    }

    if x_changed || y_changed || z_changed {
        if is_locked {
            if x_changed {
                if values[0].abs() > 1e-4 {
                    let ratio = x / values[0];
                    y = values[1] * ratio;
                    z = values[2] * ratio;
                } else {
                    y = x;
                    z = x;
                }
            } else if y_changed {
                if values[1].abs() > 1e-4 {
                    let ratio = y / values[1];
                    x = values[0] * ratio;
                    z = values[2] * ratio;
                } else {
                    x = y;
                    z = y;
                }
            } else if z_changed {
                if values[2].abs() > 1e-4 {
                    let ratio = z / values[2];
                    x = values[0] * ratio;
                    y = values[1] * ratio;
                } else {
                    x = z;
                    y = z;
                }
            }
        }
        Some([x, y, z])
    } else {
        None
    }
}

fn axis_drag_pill(
    ui: &mut Ui,
    field: &str,
    axis: &str,
    color: Color32,
    value: &mut f32,
    speed: f64,
) -> bool {
    ui.add(
        DragValue::new(value)
            .prefix(RichText::new(format!("{axis} ")).size(10.5).color(color))
            .speed(speed)
            .max_decimals(2),
    )
    .on_hover_text(format!("{field} {axis} · Drag to adjust, click to type"))
    .changed()
}

// =========================================================================
// Depth 3: Wiring Tab (Signals, Groups, Script, Atlas, 3D Wires)
// =========================================================================

fn render_wiring_tab(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode) {
    let symbolic = app.worldcraft.symbolic;
    section_heading(ui, symbolic, icon("link-2"), "Quick links");
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
        if control(
            ui,
            symbolic,
            icon("square-code"),
            "Script",
            false,
            CHROMA_CYAN_2D,
            42.0,
        )
        .on_hover_text("Open the Script drawer in the bottom Studio Tray")
        .clicked()
        {
            app.worldcraft.active_tray = Some(StudioTrayTab::Script);
        }
        if control(
            ui,
            symbolic,
            icon("network"),
            "Atlas",
            false,
            CHROMA_MAGENTA_AI,
            42.0,
        )
        .on_hover_text("Switch to Studio Obsidian and open the Semantic Atlas Graph")
        .clicked()
        {
            app.worldcraft.shell = WorkspaceShell::StudioObsidian;
            app.set_workspace(EditorWorkspace::AtlasGraph);
        }
        let wires_on = app.worldcraft.show_3d_wires;
        let label = if wires_on {
            "3D Wires: On"
        } else {
            "3D Wires: Off"
        };
        if control(
            ui,
            symbolic,
            icon("cable"),
            label,
            wires_on,
            STUDIO_OBSIDIAN_TEXT_NORMAL,
            42.0,
        )
        .on_hover_text(format!("{label} · Toggle signal wires in the viewport"))
        .clicked()
        {
            app.worldcraft.show_3d_wires = !wires_on;
        }
    });

    ui.add_space(8.0);

    // Embedded Godot 4 Node Dock (Signals & Groups parity)
    Frame::new()
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            crate::tabs::node_dock::show_wiring(app, ui, node);
        });
}

pub(crate) fn section_heading(ui: &mut Ui, symbolic: bool, glyph: &str, text: &str) {
    let title = if symbolic { glyph } else { text };
    ui.label(
        RichText::new(title)
            .size(if symbolic { 15.0 } else { 11.0 })
            .strong()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
    )
    .on_hover_text(text);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, FullOutput, PointerButton, RawInput, Shape};

    fn frame(app: &mut ForeplayEditorApp, ctx: &Context, events: Vec<Event>) -> FullOutput {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 600.0));
        let input = RawInput {
            screen_rect: Some(viewport),
            events,
            ..Default::default()
        };
        crate::worldcraft::run_test_ui(ctx, input, |ui| render_inspector_card(app, ui, viewport))
    }

    fn position(output: &FullOutput, text: &str) -> Option<Pos2> {
        output
            .shapes
            .iter()
            .find_map(|clipped| match &clipped.shape {
                Shape::Text(shape) if shape.galley.text() == text => {
                    let center = shape.pos + shape.galley.size() * 0.5;
                    clipped.clip_rect.contains(center).then_some(center)
                }
                _ => None,
            })
    }

    fn click(app: &mut ForeplayEditorApp, ctx: &Context, glyph: &str) {
        let _ = frame(app, ctx, vec![]);
        let output = frame(app, ctx, vec![]);
        let pos = position(&output, glyph).expect("control must be visible");
        for pressed in [true, false] {
            frame(
                app,
                ctx,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Default::default(),
                    },
                ],
            );
        }
    }

    #[test]
    fn both_presentations_fit_between_transport_and_drawer_without_editing() {
        let ctx = Context::default();
        crate::worldcraft::install_icons(&ctx);
        let mut app = ForeplayEditorApp::new("inspector");
        app.populate_starter_scene();
        let scene = app.session.tree.active_scene.clone();
        let selected = app.selected_node;
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(960.0, 600.0));
        for tray in [None, Some(StudioTrayTab::Script)] {
            app.worldcraft.active_tray = tray;
            for depth in [
                InspectorDepth::Quick,
                InspectorDepth::Pro,
                InspectorDepth::Wiring,
            ] {
                app.worldcraft.inspector_depth = depth;
                for symbolic in [false, true] {
                    app.worldcraft.symbolic = symbolic;
                    let _ = frame(&mut app, &ctx, vec![]);
                    let output = frame(&mut app, &ctx, vec![]);
                    let area = ctx
                        .memory(|m| m.area_rect("worldcraft_inspector_card"))
                        .unwrap();
                    let bottom = super::super::studio_tray::reserved_height(tray, rect.height());
                    assert!(
                        area.top() >= 56.5 && area.bottom() <= rect.bottom() - bottom + 1.0,
                        "{depth:?} symbolic={symbolic} tray={tray:?}: {area:?}"
                    );
                    assert!(
                        area.left() >= rect.right() - reserved_width(&app, rect) - 1.0
                            && area.right() <= rect.right() - 11.0,
                        "{depth:?} symbolic={symbolic} tray={tray:?}: {area:?}"
                    );
                    for (name, glyph) in [
                        ("Quick", icon("zap")),
                        ("Pro", icon("sliders-horizontal")),
                        ("Wiring", icon("workflow")),
                    ] {
                        assert!(position(&output, glyph).is_some(), "{name}");
                        assert_eq!(position(&output, name).is_some(), !symbolic, "{name}");
                    }
                    assert_eq!(app.worldcraft.inspector_depth, depth);
                    assert_eq!(app.selected_node, selected);
                    assert_eq!(app.session.tree.active_scene, scene);
                }
            }
        }
    }

    #[test]
    fn wiring_keeps_both_endpoints_and_long_receiver_fields_inside_the_card() {
        let ctx = Context::default();
        crate::worldcraft::install_icons(&ctx);
        let mut app = ForeplayEditorApp::new("inspector");
        app.populate_starter_scene();
        let conn = app.session.tree.active_scene.connections[0].clone();
        let actor = "ImportedCharacterWithLongNodeName".repeat(4);
        let original = app.session.tree.active_scene.nodes[&conn.to_node]
            .name
            .clone();
        app.execute_command(EditorCommand::RenameNode {
            node_id: conn.to_node,
            old_name: original,
            new_name: actor.clone(),
        });
        app.node_dock_state.target_node_id = Some(conn.to_node);
        app.node_dock_state.receiver_method = "_on_reached_waypoint".repeat(6);
        let node = app.session.tree.active_scene.nodes[&conn.from_node].clone();
        let source = format!("{}.{}", node.name, conn.signal_name);
        let destination = format!("{} {}.{}()", icon("arrow-right"), actor, conn.method_name);
        for symbolic in [true, false] {
            app.worldcraft.symbolic = symbolic;
            let output = crate::worldcraft::run_test_ui(
                &ctx,
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 1600.0))),
                    ..Default::default()
                },
                |ui| {
                    ui.set_width(248.0);
                    crate::tabs::node_dock::show_wiring(&mut app, ui, &node);
                    assert!(
                        ui.min_rect().width() <= 249.0,
                        "wiring width {}",
                        ui.min_rect().width()
                    );
                },
            );
            for text in [&source[..], &destination, icon("link"), icon("unplug")] {
                assert!(position(&output, text).is_some(), "missing {text}");
            }
        }
    }

    #[test]
    fn both_presentations_keep_the_same_actions_and_undo_path() {
        for symbolic in [false, true] {
            let ctx = Context::default();
            crate::worldcraft::install_icons(&ctx);
            let mut app = ForeplayEditorApp::new("inspector");
            app.populate_starter_scene();
            app.worldcraft.symbolic = symbolic;
            let selected = app.selected_node.unwrap();
            let scene = app.session.tree.active_scene.clone();
            let _ = frame(&mut app, &ctx, vec![]);
            let output = frame(&mut app, &ctx, vec![]);
            let mut glyphs = std::collections::BTreeSet::new();
            for chip in CAPABILITY_CHIPS {
                let glyph = feel_glyph(chip.feel_key).unwrap();
                assert!(
                    glyphs.insert(glyph) && position(&output, glyph).is_some(),
                    "{}",
                    chip.label
                );
            }
            let swatches = output
                .shapes
                .iter()
                .filter_map(|item| match &item.shape {
                    Shape::Circle(circle)
                        if circle.radius >= 9.0
                            && circle.stroke.width > 0.0
                            && item.clip_rect.contains(circle.center) =>
                    {
                        Some(circle.center.y)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(swatches.len(), SURFACE_SWATCHES.len());
            assert!(swatches.iter().all(|y| *y == swatches[0]));
            click(&mut app, &ctx, icon("spline"));
            assert!(
                app.session.tree.active_scene.nodes[&selected]
                    .groups
                    .iter()
                    .any(|g| g == "cap:web_swing")
            );
            assert_eq!(
                app.session.tree.active_scene.feel_overrides["web_swing_tension"],
                1.45
            );
            app.undo();
            app.undo();
            assert_eq!(app.session.tree.active_scene, scene);

            click(&mut app, &ctx, icon("sliders-horizontal"));
            assert_eq!(app.worldcraft.inspector_depth, InspectorDepth::Pro);
            for (glyph, filter) in [
                (icon("move-3d"), ProDetailsFilter::Transform),
                (icon("orbit"), ProDetailsFilter::Physics),
                (icon("eye"), ProDetailsFilter::Rendering),
                (icon("brain"), ProDetailsFilter::AiLogic),
                (icon("toolbox"), ProDetailsFilter::Toolkit),
                (icon("layout-grid"), ProDetailsFilter::All),
            ] {
                click(&mut app, &ctx, glyph);
                assert_eq!(app.worldcraft.pro_details_filter, filter);
            }
            click(&mut app, &ctx, icon("workflow"));
            assert_eq!(app.worldcraft.inspector_depth, InspectorDepth::Wiring);
            let wires = app.worldcraft.show_3d_wires;
            click(&mut app, &ctx, icon("cable"));
            assert_eq!(app.worldcraft.show_3d_wires, !wires);
            click(&mut app, &ctx, icon("tags"));
            let group = "a-long-imported-group-name-".repeat(4);
            app.node_dock_state.new_group_name = group.clone();
            click(&mut app, &ctx, icon("plus"));
            assert!(
                app.session.tree.active_scene.nodes[&selected]
                    .groups
                    .contains(&group)
            );
            app.undo();
            assert_eq!(app.session.tree.active_scene, scene);
            click(&mut app, &ctx, icon("square-code"));
            assert_eq!(app.worldcraft.active_tray, Some(StudioTrayTab::Script));
        }
    }
}
