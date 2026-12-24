//! Zone 3 — Edge-Peek Semantic Outliner (`foreplay-editor`).
//!
//! Renders a floating borderless SexOS Dark Glass scene outliner on the left edge
//! of the viewport when `outliner_open || outliner_pinned`. Automatically groups
//! `IrScene` nodes into human semantic layers (Characters, Architecture & World,
//! Lighting & Sky, AI & Triggers, Cameras & Audio, Other) with instant search,
//! visibility toggles, duplicate, and delete strictly via `EditorCommand`.

use egui::{
    Color32, CornerRadius, Frame, Margin, Order, Pos2, RichText, ScrollArea, Stroke, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};

use super::{hud_chrome, icon, studio_tray};
use crate::ForeplayEditorApp;
use crate::modals::ActiveModal;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI,
    CHROMA_MINT_UI, COLOR_ERROR_RED, SEXOS_GLASS_ACTIVE, SEXOS_GLASS_BG, SEXOS_GLASS_CARD,
    SEXOS_GLASS_HOVER, STUDIO_OBSIDIAN_ACCENT, STUDIO_OBSIDIAN_TEXT_MUTED,
    STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Human-readable semantic layer bucket for auto-grouping scene nodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SemanticLayer {
    Characters,
    ArchitectureWorld,
    LightingSky,
    AiTriggers,
    CamerasAudio,
    Other,
}

impl SemanticLayer {
    const ALL: [Self; 6] = [
        Self::Characters,
        Self::ArchitectureWorld,
        Self::LightingSky,
        Self::AiTriggers,
        Self::CamerasAudio,
        Self::Other,
    ];

    fn title(self) -> &'static str {
        match self {
            Self::Characters => "Characters",
            Self::ArchitectureWorld => "Architecture & World",
            Self::LightingSky => "Lighting & Sky",
            Self::AiTriggers => "AI & Triggers",
            Self::CamerasAudio => "Cameras & Audio",
            Self::Other => "Other",
        }
    }

    fn glyph(self) -> &'static str {
        match self {
            Self::Characters => icon("users"),
            Self::ArchitectureWorld => icon("building-2"),
            Self::LightingSky => icon("sun"),
            Self::AiTriggers => icon("workflow"),
            Self::CamerasAudio => icon("video"),
            Self::Other => icon("layers"),
        }
    }

    fn dot_color(self) -> Color32 {
        match self {
            Self::Characters => CHROMA_CORAL_3D,
            Self::ArchitectureWorld => CHROMA_GOLD_POLYAMOUR,
            Self::LightingSky => CHROMA_AMBER_AUDIO,
            Self::AiTriggers => CHROMA_MAGENTA_AI,
            Self::CamerasAudio => CHROMA_CYAN_2D,
            Self::Other => STUDIO_OBSIDIAN_TEXT_MUTED,
        }
    }
}

/// Classifies an `IrNode` into a semantic layer based on its `class_name`, `name`, and `groups`.
fn classify_node(node: &IrNode) -> SemanticLayer {
    let class_lc = node.class_name.to_ascii_lowercase();
    let name_lc = node.name.to_ascii_lowercase();
    let groups_lc: Vec<String> = node.groups.iter().map(|g| g.to_ascii_lowercase()).collect();

    let matches_any = |keywords: &[&str]| -> bool {
        keywords.iter().any(|kw| {
            class_lc.contains(kw)
                || name_lc.contains(kw)
                || groups_lc.iter().any(|g| g.contains(kw))
        })
    };

    if matches_any(&[
        "characterbody3d",
        "characterbody2d",
        "player",
        "npc",
        "skater",
        "barista",
        "hero",
    ]) {
        return SemanticLayer::Characters;
    }

    if matches_any(&["light", "sun", "worldenvironment", "sky"]) {
        return SemanticLayer::LightingSky;
    }

    if matches_any(&[
        "area3d",
        "area2d",
        "smartobject",
        "path3d",
        "path2d",
        "flowlane",
        "trigger",
        "leviathan",
        "squad",
    ]) {
        return SemanticLayer::AiTriggers;
    }

    if matches_any(&["camera", "audio"]) {
        return SemanticLayer::CamerasAudio;
    }

    if matches_any(&[
        "meshinstance3d",
        "meshinstance2d",
        "staticbody3d",
        "staticbody2d",
        "csg",
        "ramp",
        "rail",
        "moonpool",
        "hex",
        "building",
        "ground",
        "funbox",
        "quarterpipe",
    ]) {
        return SemanticLayer::ArchitectureWorld;
    }

    SemanticLayer::Other
}

/// Panel width including the gap between the panel and the tool rail.
pub(super) fn reserved_width(symbolic: bool) -> f32 {
    if symbolic { 238.0 } else { 284.0 }
}

/// Renders Zone 3 — the Edge-Peek Semantic Outliner floating on the left of the viewport.
pub fn render_outliner_peek(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: egui::Rect) {
    if !app.worldcraft.outliner_open
        && !app.worldcraft.outliner_pinned
        && !app.worldcraft.outliner_peek
    {
        return;
    }

    let symbolic = app.worldcraft.symbolic;
    let anchor_pos = Pos2::new(
        viewport_rect.left() + hud_chrome::rail_right(symbolic) + 8.0,
        viewport_rect.top() + 57.0,
    );
    let panel_width = reserved_width(symbolic) - 8.0;
    let reserved = studio_tray::reserved_height(app.worldcraft.active_tray, viewport_rect.height());
    let max_height = (viewport_rect.bottom() - reserved - anchor_pos.y - 20.0).max(100.0);

    let glass_frame = Frame::new()
        .fill(SEXOS_GLASS_BG)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(10));

    egui::Area::new(egui::Id::new("worldcraft_outliner_peek"))
        .order(Order::Foreground)
        .fixed_pos(anchor_pos)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            glass_frame.show(ui, |ui| {
                ui.set_width(panel_width - 20.0);
                ui.set_max_height(max_height);

                let total_nodes = app.session.tree.active_scene.nodes.len();

                // --- Header Row ---
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(RichText::new(icon("list-tree")).size(16.0))
                        .on_hover_text("Scene outliner");
                    if !symbolic {
                        ui.label(RichText::new("Scene").strong().size(13.0));
                    }

                    // Node count pill
                    Frame::new()
                        .fill(SEXOS_GLASS_CARD)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(6, 1))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("{total_nodes}"))
                                    .size(11.0)
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            );
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Close button
                        if studio_tray::action(
                            ui,
                            icon("x"),
                            "Close outliner",
                            true,
                            false,
                            STUDIO_OBSIDIAN_TEXT_MUTED,
                        )
                        .on_hover_text("Close Outliner")
                        .clicked()
                        {
                            if app.worldcraft.outliner_peek {
                                app.worldcraft.outliner_peek = false;
                            } else {
                                app.worldcraft.outliner_open = false;
                                app.worldcraft.outliner_pinned = false;
                            }
                        }

                        // Pin toggle
                        let pinned = app.worldcraft.outliner_pinned;
                        let pin_color = if pinned {
                            STUDIO_OBSIDIAN_ACCENT
                        } else {
                            STUDIO_OBSIDIAN_TEXT_MUTED
                        };
                        if studio_tray::action(
                            ui,
                            icon("pin"),
                            "Pin outliner",
                            true,
                            pinned,
                            pin_color,
                        )
                        .on_hover_text(if pinned {
                            "Unpin Outliner"
                        } else {
                            "Pin Outliner Open"
                        })
                        .clicked()
                        {
                            app.worldcraft.outliner_pinned = !app.worldcraft.outliner_pinned;
                        }

                        // + Node button
                        if studio_tray::action(
                            ui,
                            icon("plus"),
                            "Node",
                            symbolic,
                            false,
                            CHROMA_MINT_UI,
                        )
                        .on_hover_text("Create a new scene node")
                        .clicked()
                        {
                            app.active_modal = Some(ActiveModal::CreateNodeDialog);
                        }
                    });
                });

                ui.add_space(6.0);

                // --- Search Filter Bar ---
                Frame::new()
                    .fill(SEXOS_GLASS_CARD)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.label(
                                RichText::new(icon("search"))
                                    .size(14.0)
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            );
                            let edit =
                                egui::TextEdit::singleline(&mut app.worldcraft.outliner_filter)
                                    .id(egui::Id::new("worldcraft_outliner_filter"))
                                    .hint_text(if symbolic {
                                        ""
                                    } else {
                                        "Nodes, classes, groups…"
                                    })
                                    .frame(egui::Frame::NONE)
                                    .desired_width((ui.available_width() - 27.0).max(30.0));
                            ui.add(edit)
                                .on_hover_text("Filter scene nodes by name, class or group");
                            if !app.worldcraft.outliner_filter.is_empty()
                                && compact_row_icon(
                                    ui,
                                    icon("x"),
                                    "Clear filter",
                                    STUDIO_OBSIDIAN_TEXT_MUTED,
                                )
                                .clicked()
                            {
                                app.worldcraft.outliner_filter.clear();
                            }
                        });
                    });

                ui.add_space(6.0);

                // Borrow nodes while drawing. Only edits need owned scene snapshots.
                let filter_lc = app.worldcraft.outliner_filter.trim().to_lowercase();
                let mut buckets: [Vec<&IrNode>; 6] = Default::default();
                for node in app.session.tree.active_scene.nodes.values() {
                    if !filter_lc.is_empty() {
                        let matches_filter = node.name.to_lowercase().contains(&filter_lc)
                            || node.class_name.to_lowercase().contains(&filter_lc)
                            || node
                                .groups
                                .iter()
                                .any(|g| g.to_lowercase().contains(&filter_lc));
                        if !matches_filter {
                            continue;
                        }
                    }
                    let layer = classify_node(node);
                    let idx = SemanticLayer::ALL
                        .iter()
                        .position(|l| *l == layer)
                        .unwrap_or(5);
                    buckets[idx].push(node);
                }

                // Collect deferred commands so we never mutably borrow `app` while iterating
                let mut commands: Vec<EditorCommand> = Vec::new();
                let mut new_selection: Option<Option<NodeId>> = None;
                let mut pending_duplicate: Option<IrNode> = None;

                let scroll_height = ui.available_height().max(30.0);
                ScrollArea::vertical()
                    .id_salt("worldcraft_outliner_scroll")
                    .min_scrolled_height(30.0)
                    .max_height(scroll_height)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let mut any_rendered = false;

                        for (idx, layer) in SemanticLayer::ALL.iter().enumerate() {
                            let nodes = &buckets[idx];
                            if nodes.is_empty() {
                                continue;
                            }
                            any_rendered = true;

                            let title = if symbolic {
                                format!("{}  {}", layer.glyph(), nodes.len())
                            } else {
                                format!("{}  {} ({})", layer.glyph(), layer.title(), nodes.len())
                            };
                            let layer_row = egui::CollapsingHeader::new(
                                RichText::new(title)
                                    .size(if symbolic { 14.0 } else { 12.0 })
                                    .strong()
                                    .color(layer.dot_color()),
                            )
                            .id_salt(("wc_layer", idx))
                            .default_open(true)
                            .show(ui, |ui| {
                                for node in nodes {
                                    render_node_row(
                                        ui,
                                        node,
                                        *layer,
                                        symbolic,
                                        app.selected_node == Some(node.id),
                                        &mut new_selection,
                                        &mut commands,
                                        &mut pending_duplicate,
                                    );
                                }
                            });
                            layer_row.header_response.on_hover_text(format!(
                                "{} ({})",
                                layer.title(),
                                nodes.len()
                            ));

                            ui.add_space(2.0);
                        }

                        if !any_rendered {
                            ui.add_space(16.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(if filter_lc.is_empty() {
                                        "No nodes in scene"
                                    } else {
                                        "No matching nodes"
                                    })
                                    .size(11.5)
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                );
                            });
                        }
                    });

                // Apply selection updates
                if let Some(sel) = new_selection {
                    if sel.is_some() {
                        super::select_or_pick(app, sel);
                    } else {
                        app.worldcraft.receiver_source = None;
                        app.selected_node = None;
                    }
                }

                // Apply deferred visibility / delete commands
                for cmd in commands {
                    app.execute_command(cmd);
                }

                // Apply duplicate via EditorCommand::InsertNode
                if let Some(src_node) = pending_duplicate {
                    let next_index = app
                        .session
                        .tree
                        .active_scene
                        .nodes
                        .keys()
                        .map(|k| k.index)
                        .max()
                        .unwrap_or(0)
                        + 1;
                    if let Some(new_id) = NodeId::new(next_index, 1) {
                        let mut dup = src_node.clone();
                        dup.id = new_id;
                        dup.name = format!("{}_copy", src_node.name);
                        if let Some(IrValue::Vec3([x, y, z])) =
                            dup.properties.get("position").cloned()
                        {
                            dup.properties
                                .insert("position".into(), IrValue::Vec3([x + 1.0, y, z]));
                        }
                        app.execute_command(EditorCommand::InsertNode { node: dup });
                        app.selected_node = Some(new_id);
                    }
                }
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_node_row(
    ui: &mut Ui,
    node: &IrNode,
    layer: SemanticLayer,
    symbolic: bool,
    is_selected: bool,
    new_selection: &mut Option<Option<NodeId>>,
    commands: &mut Vec<EditorCommand>,
    pending_duplicate: &mut Option<IrNode>,
) {
    let is_visible = match node.properties.get("visible") {
        Some(IrValue::Bool(v)) => *v,
        _ => true,
    };

    let row_fill = if is_selected {
        SEXOS_GLASS_ACTIVE
    } else {
        Color32::TRANSPARENT
    };

    Frame::new()
        .fill(row_fill)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;

                // Semantic dot
                let dot_color = if is_visible {
                    layer.dot_color()
                } else {
                    STUDIO_OBSIDIAN_TEXT_MUTED
                };
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 3.0, dot_color);

                // Selectable node name
                let name_color = if is_selected {
                    Color32::WHITE
                } else if is_visible {
                    STUDIO_OBSIDIAN_TEXT_NORMAL
                } else {
                    STUDIO_OBSIDIAN_TEXT_MUTED
                };
                // Reserve action space before measuring the name. Long scene names
                // are elided by egui, with the complete name and class on hover.
                let class_width = if symbolic { 0.0 } else { 50.0 };
                let name_width = (ui.available_width() - 78.0 - class_width).max(22.0);
                let name = ui
                    .allocate_ui(Vec2::new(name_width, 22.0), |ui| {
                        ui.set_width(name_width);
                        ui.add(
                            egui::Label::new(
                                RichText::new(&node.name).size(11.5).color(name_color),
                            )
                            .truncate()
                            .sense(egui::Sense::click()),
                        )
                    })
                    .inner;
                if name
                    .on_hover_text(format!("{} [{}]", node.name, node.class_name))
                    .clicked()
                {
                    *new_selection = Some(Some(node.id));
                }

                // Right-aligned compact class badge + quick actions
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;

                    // Delete button (EditorCommand::RemoveNode)
                    if compact_row_icon(ui, icon("trash-2"), "Delete node", COLOR_ERROR_RED)
                        .clicked()
                    {
                        commands.push(EditorCommand::RemoveNode { node: node.clone() });
                        if is_selected {
                            *new_selection = Some(None);
                        }
                    }

                    // Duplicate button (EditorCommand::InsertNode)
                    if compact_row_icon(
                        ui,
                        icon("copy"),
                        "Duplicate node",
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                    )
                    .clicked()
                    {
                        *pending_duplicate = Some(node.clone());
                    }

                    // Visibility toggle (EditorCommand::SetProperty "visible")
                    let eye_glyph = if is_visible {
                        icon("eye")
                    } else {
                        icon("eye-off")
                    };
                    let eye_color = if is_visible {
                        STUDIO_OBSIDIAN_TEXT_NORMAL
                    } else {
                        STUDIO_OBSIDIAN_TEXT_MUTED
                    };
                    if compact_row_icon(
                        ui,
                        eye_glyph,
                        if is_visible { "Hide node" } else { "Show node" },
                        eye_color,
                    )
                    .clicked()
                    {
                        commands.push(EditorCommand::SetProperty {
                            node_id: node.id,
                            key: "visible".into(),
                            old_value: node.properties.get("visible").cloned(),
                            new_value: Some(IrValue::Bool(!is_visible)),
                        });
                    }

                    if !symbolic {
                        ui.add_sized(
                            Vec2::new(class_width - 2.0, 22.0),
                            egui::Label::new(
                                RichText::new(&node.class_name)
                                    .size(9.5)
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&node.class_name);
                    }
                });
            });
        });
}

fn compact_row_icon(ui: &mut Ui, glyph: &str, label: &str, fg: Color32) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(22.0), egui::Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), label)
    });
    if response.hovered() || response.has_focus() {
        ui.painter().rect_filled(rect, 5, SEXOS_GLASS_HOVER);
    }
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        glyph,
        egui::FontId::proportional(14.0),
        fg,
    );
    response.on_hover_text(label)
}
