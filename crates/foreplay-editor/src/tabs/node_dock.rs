//! Godot 4 Node Dock (Signals & Groups) (`foreplay-editor`).
//!
//! Mirrors Godot 4's Node tab located beside the Inspector:
//! - Signals sub-tab: Displays real built-in Godot signals looked up from
//!   `foreplay_ir::catalog::get_node_class`, active signal connections, and signal connection picker
//!   dispatching `EditorCommand::ConnectSignal` and `EditorCommand::DisconnectSignal`.
//! - Groups sub-tab: Manages node groups dispatching `EditorCommand::SetGroups`.

use crate::ForeplayEditorApp;
use crate::theme::{
    COLOR_ACCENT_BLUE, COLOR_ERROR_RED, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_WARN_YELLOW,
};
use crate::worldcraft::{
    icon,
    inspector_card::{control, section_heading},
};
use egui::{RichText, ScrollArea, Ui};
use foreplay_ir::catalog::get_node_class;
use foreplay_ir::{EditorCommand, IrNode, NodeId, SignalConnection};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeDockSubTab {
    Signals,
    Groups,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeDockState {
    pub active_tab: NodeDockSubTab,
    pub selected_signal: String,
    pub target_node_id: Option<NodeId>,
    pub receiver_method: String,
    pub new_group_name: String,
}

impl Default for NodeDockState {
    fn default() -> Self {
        Self {
            active_tab: NodeDockSubTab::Signals,
            selected_signal: "trick_landed".into(),
            target_node_id: None,
            receiver_method: "_on_trick_landed".into(),
            new_group_name: String::new(),
        }
    }
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let Some(selected_id) = app.selected_node else {
        ui.vertical_centered(|ui| {
            ui.add_space(30.0);
            ui.colored_label(COLOR_TEXT_MUTED, "No node selected.");
            ui.label("Select a node to inspect its Signals and Groups.");
        });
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
        ui.colored_label(COLOR_ERROR_RED, "Selected node not found in scene.");
        return;
    };

    ui.horizontal(|ui| {
        ui.colored_label(
            COLOR_ACCENT_BLUE,
            format!("Node: '{}' [{}]", node.name, node.class_name),
        );
    });

    ui.separator();

    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut app.node_dock_state.active_tab,
            NodeDockSubTab::Signals,
            "🔌 Signals",
        );
        ui.selectable_value(
            &mut app.node_dock_state.active_tab,
            NodeDockSubTab::Groups,
            "🏷 Groups",
        );
    });

    ui.separator();

    ScrollArea::vertical().show(ui, |ui| {
        show_content(app, ui, &node, Presentation::Studio);
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Presentation {
    Studio,
    Expanded,
    Symbols,
}

impl Presentation {
    fn heading(self, ui: &mut Ui, glyph: &str, title: &str) {
        if self == Self::Studio {
            ui.label(RichText::new(title).strong());
        } else {
            section_heading(ui, self == Self::Symbols, glyph, title);
        }
    }

    fn field(self, ui: &mut Ui, glyph: &str, title: &str) {
        if self == Self::Symbols {
            ui.label(RichText::new(glyph).size(16.0).color(COLOR_ACCENT_BLUE))
                .on_hover_text(title);
        } else {
            ui.label(format!("{title}:"));
        }
    }
}

/// The card owns both the selected-node header and the scroll area. Sharing
/// these avoids nested scrolling when a drawer leaves only a short card.
pub(crate) fn show_wiring(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode) {
    let symbolic = app.worldcraft.symbolic;
    ui.horizontal(|ui| {
        let width = ((ui.available_width() - ui.spacing().item_spacing.x) / 2.0).floor();
        for (tab, glyph, label) in [
            (NodeDockSubTab::Signals, icon("radio"), "Signals"),
            (NodeDockSubTab::Groups, icon("tags"), "Groups"),
        ] {
            let active = app.node_dock_state.active_tab == tab;
            let accent = if active {
                COLOR_ACCENT_BLUE
            } else {
                COLOR_TEXT_MUTED
            };
            if control(ui, symbolic, glyph, label, active, accent, width)
                .on_hover_text(label)
                .clicked()
            {
                app.node_dock_state.active_tab = tab;
            }
        }
    });
    ui.separator();
    show_content(
        app,
        ui,
        node,
        if symbolic {
            Presentation::Symbols
        } else {
            Presentation::Expanded
        },
    );
}

fn show_content(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode, mode: Presentation) {
    match app.node_dock_state.active_tab {
        NodeDockSubTab::Signals => show_signals_tab(app, ui, node, mode),
        NodeDockSubTab::Groups => show_groups_tab(app, ui, node, mode),
    }
}

fn show_signals_tab(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode, mode: Presentation) {
    let selected_id = node.id;
    let embedded = mode != Presentation::Studio;
    let symbolic = mode == Presentation::Symbols;
    mode.heading(
        ui,
        icon("list"),
        if embedded {
            "Class signals"
        } else {
            "Canonical Class Signals (Godot 4.4 ClassDB)"
        },
    );

    // Look up class spec from foreplay-ir catalog
    let class_spec = get_node_class(&node.class_name);
    let signals = class_spec
        .map(|s| {
            s.built_in_signals
                .iter()
                .map(|sig| {
                    let sig_sig = if sig.parameters.is_empty() {
                        format!("{}()", sig.name)
                    } else {
                        let params = sig
                            .parameters
                            .iter()
                            .map(|(p, t)| format!("{p}: {t}"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("{}({params})", sig.name)
                    };
                    (sig.name.clone(), sig_sig, sig.doc.clone())
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| {
            vec![
                (
                    "ready".into(),
                    "ready()".into(),
                    "Emitted when node enters tree.".into(),
                ),
                (
                    "tree_entered".into(),
                    "tree_entered()".into(),
                    "Emitted upon tree entry.".into(),
                ),
                (
                    "tree_exited".into(),
                    "tree_exited()".into(),
                    "Emitted upon tree exit.".into(),
                ),
            ]
        });

    for (sig_name, sig_display, sig_doc) in signals {
        let is_sel = app.node_dock_state.selected_signal == sig_name;
        ui.horizontal(|ui| {
            let label_resp = if embedded {
                ui.label(
                    RichText::new(icon("zap"))
                        .size(15.0)
                        .color(COLOR_WARN_YELLOW),
                );
                ui.add(egui::Button::selectable(is_sel, &sig_display).truncate())
                    .on_hover_text(format!("{sig_display}\n{sig_doc}"))
            } else {
                ui.colored_label(COLOR_WARN_YELLOW, "⚡");
                ui.selectable_label(is_sel, &sig_display)
                    .on_hover_text(sig_doc)
            };
            if label_resp.clicked() {
                app.node_dock_state.selected_signal = sig_name.clone();
                app.node_dock_state.receiver_method =
                    format!("_on_{}_{}", node.name.to_lowercase(), sig_name);
            }
        });
    }

    ui.separator();
    mode.heading(ui, icon("plug"), "Active Signal Connections");

    let scene = &app.session.tree.active_scene;
    let mut to_disconnect = None;
    for conn in &scene.connections {
        if conn.from_node != selected_id && conn.to_node != selected_id {
            continue;
        }
        let actor_name = |id| {
            scene
                .nodes
                .get(&id)
                .map(|n| n.name.as_str())
                .unwrap_or("Unknown")
        };
        let from_node_name = actor_name(conn.from_node);
        let to_node_name = actor_name(conn.to_node);
        let source = format!("{}.{}", from_node_name, conn.signal_name);
        let destination = format!("{}.{}()", to_node_name, conn.method_name);

        ui.group(|ui| {
            if embedded {
                // Retain identifiers in either presentation, including the incoming actor.
                ui.add(egui::Label::new(RichText::new(&source).color(COLOR_WARN_YELLOW)).wrap());
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("{} {destination}", icon("arrow-right")))
                            .color(COLOR_SUCCESS_GREEN),
                    )
                    .wrap(),
                );
                if control(
                    ui,
                    symbolic,
                    icon("unplug"),
                    "Disconnect",
                    false,
                    COLOR_ERROR_RED,
                    32.0,
                )
                .on_hover_text(format!("Disconnect {source} → {destination}"))
                .clicked()
                {
                    to_disconnect = Some(conn.clone());
                }
            } else {
                ui.horizontal(|ui| {
                    ui.colored_label(COLOR_SUCCESS_GREEN, "🔌 Connected");
                    ui.label(format!(
                        "signal '{}' -> {}.{}()",
                        conn.signal_name, to_node_name, conn.method_name
                    ));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Disconnect").clicked() {
                            to_disconnect = Some(conn.clone());
                        }
                    });
                });
            }
        });
    }

    if let Some(conn) = to_disconnect {
        app.execute_command(EditorCommand::DisconnectSignal { connection: conn });
    }

    ui.separator();
    mode.heading(ui, icon("plug-zap"), "Connect Signal to Receiver Method");
    if embedded {
        let picking = app.worldcraft.receiver_source.is_some();
        let name = if picking {
            "Cancel pick"
        } else {
            "Pick receiver"
        };
        if control(
            ui,
            symbolic,
            if picking {
                icon("x")
            } else {
                icon("crosshair")
            },
            name,
            picking,
            COLOR_ACCENT_BLUE,
            32.0,
        )
        .on_hover_text("Pick a signal target on the canvas or in the outliner (Esc cancels)")
        .clicked()
        {
            crate::worldcraft::toggle_receiver_pick(app);
        }
    }

    ui.horizontal(|ui| {
        mode.field(ui, icon("zap"), "Signal");
        let signal = &app.node_dock_state.selected_signal;
        ui.add(egui::Label::new(RichText::new(signal).color(COLOR_WARN_YELLOW)).truncate())
            .on_hover_text(signal);
    });

    ui.horizontal(|ui| {
        mode.field(ui, icon("target"), "Target Node");
        let target_name = app
            .node_dock_state
            .target_node_id
            .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
            .map(|n| n.name.as_str())
            .unwrap_or(if symbolic { "—" } else { "None selected" });

        let combo =
            egui::ComboBox::from_id_salt("signal_target_node_combo").selected_text(target_name);
        let combo = if embedded {
            combo.width(ui.available_width()).truncate()
        } else {
            combo
        };
        combo
            .show_ui(ui, |ui| {
                for (&other_id, other_node) in &app.session.tree.active_scene.nodes {
                    if other_id != selected_id {
                        let is_chosen = app.node_dock_state.target_node_id == Some(other_id);
                        if ui
                            .add(egui::Button::selectable(is_chosen, &other_node.name).truncate())
                            .on_hover_text(format!(
                                "{} ({})",
                                other_node.name, other_node.class_name
                            ))
                            .clicked()
                        {
                            app.node_dock_state.target_node_id = Some(other_id);
                            app.worldcraft.receiver_source = None;
                        }
                    }
                }
            })
            .response
            .on_hover_text(format!("Target Node · {target_name}"));
    });

    ui.horizontal(|ui| {
        mode.field(ui, icon("square-function"), "Method");
        let method = &mut app.node_dock_state.receiver_method;
        if embedded {
            ui.add(egui::TextEdit::singleline(method).desired_width(ui.available_width()))
                .on_hover_text(format!("Receiver method · {method}"));
        } else {
            ui.text_edit_singleline(method);
        }
    });

    if let Some(target_id) = app.node_dock_state.target_node_id
        && target_id != selected_id
        && app.session.tree.active_scene.nodes.contains_key(&target_id)
        && (!embedded || app.worldcraft.receiver_source.is_none())
        && !app.node_dock_state.receiver_method.trim().is_empty()
        && !app.node_dock_state.selected_signal.trim().is_empty()
        && if embedded {
            control(
                ui,
                symbolic,
                icon("link"),
                "Connect Signal",
                false,
                COLOR_SUCCESS_GREEN,
                32.0,
            )
            .on_hover_text("Connect signal to receiver method")
            .clicked()
        } else {
            ui.button(
                RichText::new("🔗 Connect Signal")
                    .strong()
                    .color(COLOR_SUCCESS_GREEN),
            )
            .clicked()
        }
    {
        let conn = SignalConnection {
            from_node: selected_id,
            signal_name: app.node_dock_state.selected_signal.clone(),
            to_node: target_id,
            method_name: app.node_dock_state.receiver_method.clone(),
        };
        app.execute_command(EditorCommand::ConnectSignal { connection: conn });
    }
}

fn show_groups_tab(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode, mode: Presentation) {
    let selected_id = node.id;
    let embedded = mode != Presentation::Studio;
    let symbolic = mode == Presentation::Symbols;
    let description = "Groups tag nodes for collision queries, broadcast calls, and feel tuning.";
    if embedded {
        ui.label(
            RichText::new(if symbolic { icon("tag") } else { "Node Groups" })
                .color(COLOR_ACCENT_BLUE),
        )
        .on_hover_text(description);
    } else {
        ui.label(RichText::new("Node Groups").strong());
        ui.colored_label(COLOR_TEXT_MUTED, description);
    }
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        let name = &mut app.node_dock_state.new_group_name;
        let add = if embedded {
            let input_width = (ui.available_width() - if symbolic { 42.0 } else { 75.0 }).max(30.0);
            let input = egui::TextEdit::singleline(name)
                .desired_width(input_width)
                .hint_text(if symbolic { "" } else { "Group name" });
            let edit = ui.add(input).on_hover_text("New group name");
            let submit = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            control(
                ui,
                symbolic,
                icon("plus"),
                "Add",
                false,
                COLOR_SUCCESS_GREEN,
                30.0,
            )
            .on_hover_text("Add group")
            .clicked()
                || submit
        } else {
            ui.label("Add Group:");
            ui.text_edit_singleline(name);
            ui.button("➕ Add").clicked()
        };
        if add && !name.trim().is_empty() {
            let mut groups = node.groups.clone();
            let new_g = app.node_dock_state.new_group_name.trim().to_string();
            if !groups.contains(&new_g) {
                groups.push(new_g);
                let cmd = EditorCommand::SetGroups {
                    node_id: selected_id,
                    old_groups: node.groups.clone(),
                    new_groups: groups,
                };
                app.execute_command(cmd);
                app.node_dock_state.new_group_name.clear();
            }
        }
    });

    ui.separator();
    mode.heading(ui, icon("list-checks"), "Active Groups on Node");

    if node.groups.is_empty() {
        let empty = "This node does not belong to any groups.";
        ui.colored_label(COLOR_TEXT_MUTED, if symbolic { "0" } else { empty })
            .on_hover_text(empty);
    } else {
        let mut to_remove = None;
        for (idx, group) in node.groups.iter().enumerate() {
            ui.horizontal(|ui| {
                if embedded {
                    if control(
                        ui,
                        true,
                        icon("x"),
                        "Remove group",
                        false,
                        COLOR_ERROR_RED,
                        28.0,
                    )
                    .on_hover_text(format!("Remove group {group}"))
                    .clicked()
                    {
                        to_remove = Some(idx);
                    }
                    ui.add(
                        egui::Label::new(RichText::new(group).color(COLOR_ACCENT_BLUE)).truncate(),
                    )
                    .on_hover_text(group);
                } else {
                    ui.colored_label(COLOR_ACCENT_BLUE, format!("🏷 {group}"));
                    if ui.small_button("✖").clicked() {
                        to_remove = Some(idx);
                    }
                }
            });
        }

        if let Some(remove_idx) = to_remove {
            let mut groups = node.groups.clone();
            groups.remove(remove_idx);
            let cmd = EditorCommand::SetGroups {
                node_id: selected_id,
                old_groups: node.groups.clone(),
                new_groups: groups,
            };
            app.execute_command(cmd);
        }
    }

    ui.separator();
    mode.heading(ui, icon("list-plus"), "Common Group Presets");
    let presets = [
        "player",
        "skaters",
        "obstacles",
        "rails",
        "ramps",
        "ui",
        "triggers",
    ];
    let mut modified = false;
    let mut groups = node.groups.clone();

    ui.horizontal_wrapped(|ui| {
        for p in presets {
            let existing = groups.iter().any(|g| g == p);
            let clicked = if embedded {
                ui.add_enabled(
                    !existing,
                    egui::Button::new(format!("{} {p}", icon("plus"))),
                )
                .on_hover_text(format!("Add group {p}"))
                .clicked()
            } else {
                ui.small_button(format!("+ {p}")).clicked()
            };
            if clicked && !existing {
                groups.push(p.to_string());
                modified = true;
            }
        }
    });

    if modified {
        let cmd = EditorCommand::SetGroups {
            node_id: selected_id,
            old_groups: node.groups.clone(),
            new_groups: groups,
        };
        app.execute_command(cmd);
    }
}
