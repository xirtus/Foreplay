//! Scene Hierarchy Dock (`foreplay-editor`).
//!
//! Renders a tree view of `active_scene.nodes` with parent-child indentation,
//! Godot 4 category color badges (Coral 3D, Sky-blue 2D, Emerald UI, Violet Anim, Amber Audio, White Core),
//! search filtering, node creation dialog launcher, inline renaming, reparenting, and deletion.

use crate::ForeplayEditorApp;
use crate::modals::ActiveModal;
use crate::theme::{COLOR_ACCENT_BLUE, COLOR_ERROR_RED, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED};
use egui::{Color32, RichText, ScrollArea, Ui};
use foreplay_ir::{EditorCommand, IrNode, NodeId};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hasher};

const NO_SLOT: u32 = u32::MAX;

struct TreeNodeSlot {
    id: NodeId,
    first_child: u32,
    last_child: u32,
    next_sibling: u32,
}

#[derive(Default)]
struct NodeIdHasher(u64);

impl Hasher for NodeIdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

#[derive(Default)]
struct NodeIdBuildHasher;

impl BuildHasher for NodeIdBuildHasher {
    type Hasher = NodeIdHasher;

    fn build_hasher(&self) -> Self::Hasher {
        NodeIdHasher::default()
    }
}

/// Reusable O(N) intrusive adjacency list preserving `BTreeMap` ascending `NodeId` order
/// for roots and siblings with zero per-node `Vec` allocations.
#[derive(Default)]
struct SceneTreeAdjacency {
    index_by_id: HashMap<NodeId, u32, NodeIdBuildHasher>,
    slots: Vec<TreeNodeSlot>,
    roots: Vec<u32>,
    stack: Vec<(u32, usize)>,
}

impl SceneTreeAdjacency {
    fn build(&mut self, nodes: &BTreeMap<NodeId, IrNode>) {
        self.index_by_id.clear();
        self.slots.clear();
        self.roots.clear();

        let len = nodes.len();
        self.index_by_id.reserve(len);
        self.slots.reserve(len);

        for &id in nodes.keys() {
            let idx = self.slots.len() as u32;
            self.slots.push(TreeNodeSlot {
                id,
                first_child: NO_SLOT,
                last_child: NO_SLOT,
                next_sibling: NO_SLOT,
            });
            self.index_by_id.insert(id, idx);
        }

        for (idx, node) in nodes.values().enumerate() {
            let idx = idx as u32;
            if let Some(parent_id) = node.parent
                && let Some(&parent_idx) = self.index_by_id.get(&parent_id)
            {
                // Ignore self-parent links (matching legacy visibility: not a root, no cycle).
                if parent_idx == idx {
                    continue;
                }
                let parent_slot = &mut self.slots[parent_idx as usize];
                if parent_slot.last_child == NO_SLOT {
                    parent_slot.first_child = idx;
                    parent_slot.last_child = idx;
                } else {
                    let prev_last = parent_slot.last_child as usize;
                    parent_slot.last_child = idx;
                    self.slots[prev_last].next_sibling = idx;
                }
            } else {
                self.roots.push(idx);
            }
        }
    }

    fn visit_preorder(&mut self, mut f: impl FnMut(NodeId, usize)) {
        // Bound total visits to node count so malformed cyclic scenes always terminate.
        let mut budget = self.slots.len();
        for &root_idx in &self.roots {
            if budget == 0 {
                break;
            }
            self.stack.clear();
            self.stack.push((root_idx, 0));
            while let Some((slot_idx, depth)) = self.stack.pop() {
                if budget == 0 {
                    break;
                }
                budget -= 1;
                let slot = &self.slots[slot_idx as usize];
                let node_id = slot.id;
                let next_sibling = slot.next_sibling;
                let first_child = slot.first_child;

                f(node_id, depth);

                if next_sibling != NO_SLOT {
                    self.stack.push((next_sibling, depth));
                }
                if first_child != NO_SLOT {
                    self.stack.push((first_child, depth + 1));
                }
            }
        }
    }
}

#[derive(Default)]
struct HierarchyScratch {
    tree: SceneTreeAdjacency,
    rename_buf: String,
    rename_node: Option<NodeId>,
    rename_synced_name: String,
    search_lower: String,
}

impl HierarchyScratch {
    /// Keep `rename_buf` intact while the user is editing the same node; only
    /// re-seed from `node_name` when switching nodes or when an unfocused
    /// node's name changed externally (e.g. undo/redo or script rename).
    fn sync_rename_buf(&mut self, node_id: NodeId, node_name: &str, has_focus: bool) {
        let switched_node = self.rename_node != Some(node_id);
        let external_change = !has_focus && self.rename_synced_name != node_name;
        if switched_node || external_change {
            self.rename_buf.clear();
            self.rename_buf.push_str(node_name);
            self.rename_node = Some(node_id);
            self.rename_synced_name.clear();
            self.rename_synced_name.push_str(node_name);
        }
    }

    fn reset_rename_sync(&mut self, node_id: NodeId, committed_name: &str) {
        self.rename_node = Some(node_id);
        self.rename_buf.clear();
        self.rename_buf.push_str(committed_name);
        self.rename_synced_name.clear();
        self.rename_synced_name.push_str(committed_name);
    }
}

thread_local! {
    static HIERARCHY_SCRATCH: RefCell<HierarchyScratch> = RefCell::new(HierarchyScratch::default());
}

enum PendingHierarchyAction {
    Delete(NodeId),
    Rename {
        node_id: NodeId,
        old_name: String,
        new_name: String,
    },
    Reparent {
        node_id: NodeId,
        old_parent: Option<NodeId>,
        new_parent: Option<NodeId>,
    },
}

fn fill_lowercase(src: &str, dst: &mut String) {
    dst.clear();
    if src.is_ascii() {
        dst.reserve(src.len());
        for b in src.bytes() {
            dst.push(b.to_ascii_lowercase() as char);
        }
    } else {
        for c in src.chars() {
            for lc in c.to_lowercase() {
                dst.push(lc);
            }
        }
    }
}

fn contains_ignore_case(haystack: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if haystack.is_ascii() && needle_lower.is_ascii() {
        let h = haystack.as_bytes();
        let n = needle_lower.as_bytes();
        if n.len() > h.len() {
            return false;
        }
        h.windows(n.len())
            .any(|w| w.iter().zip(n).all(|(a, b)| a.to_ascii_lowercase() == *b))
    } else {
        haystack.to_lowercase().contains(needle_lower)
    }
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Scene Nodes")
                .strong()
                .color(COLOR_ACCENT_BLUE),
        );
        let count = app.session.tree.active_scene.nodes.len();
        ui.colored_label(COLOR_TEXT_MUTED, format!("({count})"));

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .button(
                    RichText::new("➕ Add Child...")
                        .strong()
                        .color(COLOR_SUCCESS_GREEN),
                )
                .clicked()
            {
                app.active_modal = Some(ActiveModal::CreateNodeDialog);
            }
        });
    });

    ui.separator();

    // Search filter
    ui.horizontal(|ui| {
        ui.label("🔍");
        ui.text_edit_singleline(&mut app.search_query);
        if !app.search_query.is_empty() && ui.small_button("✖").clicked() {
            app.search_query.clear();
        }
    });

    ui.separator();

    // Selected node actions (Rename, Reparent, Delete) — borrow nodes without cloning.
    let mut pending_action: Option<PendingHierarchyAction> = None;
    if let Some(selected_id) = app.selected_node {
        let nodes = &app.session.tree.active_scene.nodes;
        if let Some(target_node) = nodes.get(&selected_id) {
            let target_parent = target_node.parent;
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("Selected: '{}'", target_node.name)).strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(RichText::new("🗑 Delete").color(COLOR_ERROR_RED))
                            .clicked()
                        {
                            pending_action = Some(PendingHierarchyAction::Delete(selected_id));
                        }
                    });
                });

                // Inline Rename
                ui.horizontal(|ui| {
                    ui.label("Rename:");
                    HIERARCHY_SCRATCH.with_borrow_mut(|scratch| {
                        let edit_id = ui.make_persistent_id((
                            "hierarchy_rename",
                            selected_id.index,
                            selected_id.generation,
                        ));
                        let has_focus = ui.ctx().memory(|m| m.has_focus(edit_id));
                        scratch.sync_rename_buf(selected_id, &target_node.name, has_focus);
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut scratch.rename_buf).id(edit_id),
                        );
                        if (resp.lost_focus() || ui.button("Apply").clicked())
                            && scratch.rename_buf != target_node.name
                        {
                            let trimmed = scratch.rename_buf.trim();
                            if !trimmed.is_empty() {
                                let new_name = trimmed.to_string();
                                scratch.reset_rename_sync(selected_id, &new_name);
                                pending_action = Some(PendingHierarchyAction::Rename {
                                    node_id: selected_id,
                                    old_name: target_node.name.clone(),
                                    new_name,
                                });
                            } else {
                                scratch.reset_rename_sync(selected_id, &target_node.name);
                            }
                        }
                    });
                });

                // Reparent
                ui.horizontal(|ui| {
                    ui.label("Parent:");
                    if target_parent.is_some() {
                        if ui.button("⬆ Move to Scene Root").clicked() {
                            pending_action = Some(PendingHierarchyAction::Reparent {
                                node_id: selected_id,
                                old_parent: target_parent,
                                new_parent: None,
                            });
                        }
                    } else {
                        ui.colored_label(COLOR_TEXT_MUTED, "(Root Node)");
                    }

                    // Populate reparent candidates lazily inside the ComboBox closure only when open.
                    let has_other_nodes = nodes
                        .keys()
                        .any(|&id| id != selected_id && target_parent != Some(id));

                    if has_other_nodes {
                        egui::ComboBox::from_id_salt(("reparent_combo", selected_id))
                            .selected_text("Reparent to...")
                            .show_ui(ui, |ui| {
                                for (&candidate_id, candidate_node) in nodes {
                                    if candidate_id == selected_id
                                        || target_parent == Some(candidate_id)
                                    {
                                        continue;
                                    }
                                    if ui.button(format!("⤷ {}", candidate_node.name)).clicked() {
                                        pending_action = Some(PendingHierarchyAction::Reparent {
                                            node_id: selected_id,
                                            old_parent: target_parent,
                                            new_parent: Some(candidate_id),
                                        });
                                    }
                                }
                            });
                    }
                });
            });
            ui.separator();
        }
    }

    if let Some(action) = pending_action {
        match action {
            PendingHierarchyAction::Delete(node_id) => {
                if let Some(node) = app.session.tree.active_scene.nodes.get(&node_id).cloned() {
                    app.execute_command(EditorCommand::RemoveNode { node });
                    app.selected_node = None;
                }
            }
            PendingHierarchyAction::Rename {
                node_id,
                old_name,
                new_name,
            } => {
                app.execute_command(EditorCommand::RenameNode {
                    node_id,
                    old_name,
                    new_name,
                });
            }
            PendingHierarchyAction::Reparent {
                node_id,
                old_parent,
                new_parent,
            } => {
                app.execute_command(EditorCommand::ReparentNode {
                    node_id,
                    old_parent,
                    new_parent,
                });
            }
        }
    }

    // Quick node creation presets collapsible
    ui.collapsing("⚡ Quick Add Presets", |ui| {
        ui.horizontal_wrapped(|ui| {
            preset_button(app, ui, "CharacterBody3D", true);
            preset_button(app, ui, "StaticBody3D", true);
            preset_button(app, ui, "Camera3D", true);
            preset_button(app, ui, "DirectionalLight3D", true);
            preset_button(app, ui, "Node3D", true);
            preset_button(app, ui, "Node2D", false);
            preset_button(app, ui, "Sprite2D", false);
            preset_button(app, ui, "TileMapLayer", false);
            preset_button(app, ui, "Control", false);
            preset_button(app, ui, "AudioStreamPlayer3D", true);
        });
    });

    ui.separator();

    // Node Tree View — O(N) pooled adjacency build, zero BTreeMap/Vec clones per frame.
    ScrollArea::vertical().show(ui, |ui| {
        let nodes = &app.session.tree.active_scene.nodes;
        let selected_node = &mut app.selected_node;
        let search_query = &app.search_query;

        HIERARCHY_SCRATCH.with_borrow_mut(|scratch| {
            fill_lowercase(search_query, &mut scratch.search_lower);
            scratch.tree.build(nodes);
            let search = scratch.search_lower.as_str();

            scratch.tree.visit_preorder(|node_id, depth| {
                let Some(node) = nodes.get(&node_id) else {
                    return;
                };
                if render_node_row(ui, node_id, node, *selected_node == Some(node_id), depth, search)
                {
                    *selected_node = Some(node_id);
                }
            });
        });
    });
}

fn preset_button(app: &mut ForeplayEditorApp, ui: &mut Ui, class_name: &str, is_3d: bool) {
    if ui.button(format!("+ {class_name}")).clicked() {
        app.create_preset_node(class_name, is_3d);
    }
}

fn class_category_badge(class_name: &str) -> (&'static str, Color32) {
    match class_name {
        "CharacterBody3D" | "Camera3D" | "StaticBody3D" | "DirectionalLight3D" | "Node3D"
        | "CollisionShape3D" | "MeshInstance3D" | "Path3D" | "NavigationRegion3D" => {
            ("[3D]", Color32::from_rgb(0xfc, 0x7f, 0x7f)) // Coral 3D
        }
        "Node2D" | "Sprite2D" | "TileMapLayer" | "CharacterBody2D" | "StaticBody2D"
        | "CollisionShape2D" | "Camera2D" => {
            ("[2D]", Color32::from_rgb(0x8e, 0xc0, 0x7c)) // Sky-blue 2D
        }
        "Control" | "HUDCanvasRoot" | "Label" | "Button" | "Panel" | "MarginContainer"
        | "VBoxContainer" | "HBoxContainer" | "ScrollContainer" => {
            ("[UI]", Color32::from_rgb(0x4e, 0xc9, 0xb0)) // Emerald UI
        }
        "AnimationPlayer" | "AnimationTree" => {
            ("[Anim]", Color32::from_rgb(0xb3, 0x88, 0xff)) // Violet Anim
        }
        "AudioStreamPlayer" | "AudioStreamPlayer2D" | "AudioStreamPlayer3D" => {
            ("[Audio]", Color32::from_rgb(0xff, 0xb7, 0x4d)) // Amber Audio
        }
        _ => ("[Node]", Color32::from_rgb(0xd8, 0xde, 0xe9)), // Slate-white Node
    }
}

fn render_node_row(
    ui: &mut Ui,
    _node_id: NodeId,
    node: &IrNode,
    is_selected: bool,
    depth: usize,
    search_lower: &str,
) -> bool {
    let matches = search_lower.is_empty()
        || contains_ignore_case(&node.name, search_lower)
        || contains_ignore_case(&node.class_name, search_lower);

    if !matches {
        return false;
    }

    let indent = depth as f32 * 14.0;
    let response = ui.horizontal(|ui| {
        if indent > 0.0 {
            ui.add_space(indent);
        }

        // Godot 4 colored category badge
        let (badge, badge_color) = class_category_badge(&node.class_name);
        ui.colored_label(badge_color, badge);

        // Name
        let name_text = if is_selected {
            RichText::new(&node.name).color(Color32::WHITE).strong()
        } else {
            RichText::new(&node.name).color(Color32::from_rgb(0xdf, 0xe2, 0xe7))
        };
        let label_resp = ui.selectable_label(is_selected, name_text);

        // Instance scene badge if present
        if let Some(inst) = &node.instance_scene {
            ui.colored_label(COLOR_TEXT_MUTED, format!("📦 {inst}"));
        }

        // Groups count indicator
        if !node.groups.is_empty() {
            ui.colored_label(COLOR_TEXT_MUTED, format!("🏷 {}", node.groups.len()));
        }

        label_resp
    });

    response.inner.clicked()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn make_node(id: NodeId, name: String, class_name: &str, parent: Option<NodeId>) -> IrNode {
        IrNode {
            id,
            name,
            class_name: class_name.to_string(),
            parent,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: Vec::new(),
        }
    }

    fn legacy_collect_preorder(nodes: &BTreeMap<NodeId, IrNode>) -> Vec<(NodeId, usize)> {
        fn recurse(
            node_id: NodeId,
            nodes: &BTreeMap<NodeId, IrNode>,
            depth: usize,
            out: &mut Vec<(NodeId, usize)>,
        ) {
            if !nodes.contains_key(&node_id) {
                return;
            }
            out.push((node_id, depth));
            let children: Vec<NodeId> = nodes
                .iter()
                .filter(|(_, n)| n.parent == Some(node_id))
                .map(|(id, _)| *id)
                .collect();
            for child_id in children {
                recurse(child_id, nodes, depth + 1, out);
            }
        }

        let roots: Vec<NodeId> = nodes
            .iter()
            .filter(|(_, n)| n.parent.is_none() || !nodes.contains_key(&n.parent.unwrap()))
            .map(|(id, _)| *id)
            .collect();
        let mut out = Vec::new();
        for root_id in roots {
            recurse(root_id, nodes, 0, &mut out);
        }
        out
    }

    fn build_nested_scene(count: usize) -> BTreeMap<NodeId, IrNode> {
        let mut nodes = BTreeMap::new();
        let classes = ["Node3D", "MeshInstance3D", "Node2D", "Control"];
        let num_roots = 5.min(count);
        for i in 0..count {
            let id = NodeId::new(i as u32 + 1, 1).unwrap();
            let parent = if i < num_roots {
                None
            } else {
                // Multi-level nesting across 5 roots (branching factor ~4, depth ~6-7).
                let p_idx = (i - 1) / 4;
                Some(NodeId::new(p_idx as u32 + 1, 1).unwrap())
            };
            nodes.insert(
                id,
                make_node(id, format!("Node_{i}"), classes[i % classes.len()], parent),
            );
        }
        nodes
    }

    fn stats_us(mut samples_ns: Vec<u128>) -> (f64, f64, f64) {
        samples_ns.sort_unstable();
        let min = samples_ns[0] as f64 / 1_000.0;
        let p50 = samples_ns[samples_ns.len() / 2] as f64 / 1_000.0;
        let p99_idx = ((samples_ns.len() - 1) * 99) / 100;
        let p99 = samples_ns[p99_idx] as f64 / 1_000.0;
        (min, p50, p99)
    }

    #[test]
    fn scene_tree_adjacency_preserves_order_and_handles_orphans_and_cycles() {
        let mut nodes = BTreeMap::new();
        let n1 = NodeId::new(1, 1).unwrap();
        let n2 = NodeId::new(2, 1).unwrap();
        let n3 = NodeId::new(3, 1).unwrap();
        let n4 = NodeId::new(4, 1).unwrap();
        let n5 = NodeId::new(5, 1).unwrap();
        let missing = NodeId::new(999, 1).unwrap();

        nodes.insert(n4, make_node(n4, "ChildB".into(), "Node3D", Some(n1)));
        nodes.insert(n2, make_node(n2, "ChildA".into(), "Node3D", Some(n1)));
        nodes.insert(n5, make_node(n5, "Grandchild".into(), "Sprite2D", Some(n2)));
        nodes.insert(n1, make_node(n1, "Root".into(), "Node3D", None));
        nodes.insert(n3, make_node(n3, "Orphan".into(), "Control", Some(missing)));

        let expected = legacy_collect_preorder(&nodes);
        let mut adj = SceneTreeAdjacency::default();
        adj.build(&nodes);
        let mut actual = Vec::new();
        adj.visit_preorder(|id, depth| actual.push((id, depth)));
        assert_eq!(actual, expected);

        // Self-parent and 2-node cycle must terminate cleanly without hanging or panicking.
        let s1 = NodeId::new(10, 1).unwrap();
        let c1 = NodeId::new(11, 1).unwrap();
        let c2 = NodeId::new(12, 1).unwrap();
        nodes.insert(s1, make_node(s1, "Self".into(), "Node3D", Some(s1)));
        nodes.insert(c1, make_node(c1, "Cycle1".into(), "Node3D", Some(c2)));
        nodes.insert(c2, make_node(c2, "Cycle2".into(), "Node3D", Some(c1)));
        adj.build(&nodes);
        actual.clear();
        adj.visit_preorder(|id, depth| actual.push((id, depth)));
        assert_eq!(actual, expected);
    }

    #[test]
    fn contains_ignore_case_matches_ascii_and_unicode() {
        let mut lower = String::new();
        fill_lowercase("", &mut lower);
        assert!(contains_ignore_case("Anything", &lower));

        fill_lowercase("CaMeRa", &mut lower);
        assert!(contains_ignore_case("MainCamera3D", &lower));
        assert!(!contains_ignore_case("Sprite2D", &lower));

        fill_lowercase("CAFÉ", &mut lower);
        assert!(contains_ignore_case("Bistro Café Sign", &lower));
        assert!(!contains_ignore_case("Bistro Tea Sign", &lower));
    }

    #[test]
    fn hierarchy_show_renders_headlessly_with_selection() {
        let mut app = ForeplayEditorApp::new("HierarchyZeroCloneTest");
        let root_id = NodeId::new(1, 1).unwrap();
        let child_id = NodeId::new(2, 1).unwrap();
        app.session.tree.active_scene.nodes.insert(
            root_id,
            make_node(root_id, "RootNode".into(), "Node3D", None),
        );
        app.session.tree.active_scene.nodes.insert(
            child_id,
            make_node(child_id, "ChildSprite".into(), "Sprite2D", Some(root_id)),
        );
        app.selected_node = Some(child_id);
        app.search_query = "child".into();

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            show(&mut app, ui);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }

    #[test]
    #[ignore = "explicit release timing benchmark"]
    fn bench_scene_tree_2000_nested_nodes() {
        let nodes = build_nested_scene(2_000);
        let expected = legacy_collect_preorder(&nodes);
        assert_eq!(expected.len(), 2_000);

        let mut adj = SceneTreeAdjacency::default();
        let mut out = Vec::with_capacity(2_000);

        // Warmup
        adj.build(&nodes);
        adj.visit_preorder(|id, depth| out.push((id, depth)));
        assert_eq!(out, expected);

        let mut old_scan_ns = Vec::with_capacity(15);
        let mut old_clone_scan_ns = Vec::with_capacity(15);
        for _ in 0..15 {
            let t0 = Instant::now();
            let res = legacy_collect_preorder(black_box(&nodes));
            old_scan_ns.push(t0.elapsed().as_nanos());
            black_box(res);

            let t1 = Instant::now();
            let cloned = black_box(&nodes).clone();
            let res2 = legacy_collect_preorder(&cloned);
            old_clone_scan_ns.push(t1.elapsed().as_nanos());
            black_box(res2);
        }

        let mut new_ns = Vec::with_capacity(200);
        for _ in 0..200 {
            out.clear();
            let t0 = Instant::now();
            adj.build(black_box(&nodes));
            adj.visit_preorder(|id, depth| out.push((id, depth)));
            new_ns.push(t0.elapsed().as_nanos());
            black_box(out.as_slice());
        }

        let (old_min, old_p50, old_p99) = stats_us(old_scan_ns);
        let (oldc_min, oldc_p50, oldc_p99) = stats_us(old_clone_scan_ns);
        let (new_min, new_p50, new_p99) = stats_us(new_ns);
        eprintln!(
            "BENCH hierarchy 2000 nodes:\n  old_O(N^2)_scan_only  min={old_min:.1}us p50={old_p50:.1}us p99={old_p99:.1}us\n  old_clone+O(N^2)_scan min={oldc_min:.1}us p50={oldc_p50:.1}us p99={oldc_p99:.1}us\n  new_O(N)_pooled_adj   min={new_min:.1}us p50={new_p50:.1}us p99={new_p99:.1}us\n  speedup_vs_clone+scan p50={:.1}x",
            oldc_p50 / new_p50.max(0.001)
        );
    }

    #[test]
    fn inline_rename_buffer_survives_frames_while_editing() {
        let mut s = HierarchyScratch::default();
        let a = NodeId::new(1, 1).unwrap();
        let b = NodeId::new(2, 1).unwrap();
        // Selecting node A seeds its current name.
        s.sync_rename_buf(a, "Camera", false);
        assert_eq!(s.rename_buf, "Camera");
        // User types a new name across frames while focused -> buffer is preserved!
        s.rename_buf = "MainCamera".into();
        s.sync_rename_buf(a, "Camera", true);
        assert_eq!(s.rename_buf, "MainCamera");
        // Even briefly unfocused with the same underlying node name -> preserved so Apply works!
        s.sync_rename_buf(a, "Camera", false);
        assert_eq!(s.rename_buf, "MainCamera");
        // External rename (e.g. undo/redo) while unfocused updates buffer.
        s.sync_rename_buf(a, "UndoCamera", false);
        assert_eq!(s.rename_buf, "UndoCamera");
        // Switching selection resets cleanly to the new node.
        s.sync_rename_buf(b, "Sun", false);
        assert_eq!(s.rename_buf, "Sun");
        // Committing updates both buffer and synced name.
        s.reset_rename_sync(b, "KeySun");
        assert_eq!(s.rename_buf, "KeySun");
        s.sync_rename_buf(b, "KeySun", false);
        assert_eq!(s.rename_buf, "KeySun");
    }
}
