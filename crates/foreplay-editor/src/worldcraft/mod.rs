//! Foreplay "Worldcraft" — SexOS Dark Borderless Glass Pro Symbolic HUD (`foreplay-editor`).
//!
//! Both presentations use the same modes, actions, selections and session history.
//! The five main zones are the rail, transport, scene outliner, inspector and drawer.
//! The spatial agent and scene overlays are anchored in the viewport.

pub mod add_catalog;
pub mod console_cmd;
pub mod diegetic_overlay;
pub mod hud_chrome;
pub mod hud_designer;
mod icons;
pub use icons::{icon, install_icons};
pub mod inspector_card;
pub mod outliner_peek;
mod persona_clip;
mod persona_library;
pub(crate) mod persona_live;
pub(crate) mod persona_sandbox;
mod persona_sculpt;
mod persona_take;
mod persona_wizard;
pub mod quad_viewport;
pub(crate) mod road_tool;
pub mod spatial_agent;
pub mod state;
pub mod studio_tray;
pub mod symbolic_widgets;
pub mod terrain_graph_panel;
pub mod world_settings;

pub use state::{
    ActorMobility, AgentStepChip, AssetGenreCategory, CameraBookmark, DataLayerEntry,
    HudAnchorPreset, HudWidgetItem, InspectorDepth, ProDetailsFilter, SURFACE_SWATCHES,
    ScalabilityPreset, SpatialAgentState, SplineToolKind, StudioTrayTab, TargetPlatformPreview,
    ViewportLensFlags, WorkspaceShell, WorldcraftMode, WorldcraftState,
};

use crate::ForeplayEditorApp;
use egui::{Key, Ui};

const WORLD_WIDTH: f32 = 285.0;
const HUD_WIDTH: f32 = 280.0;
const TERRAIN_WIDTH: f32 = 420.0;
const GUTTER: f32 = 8.0;

/// Fit the expanded controls first. A change in label density on its own never
/// removes a panel, resets a filter or changes the selected scene object.
struct PanelLayout {
    canvas: egui::Rect,
    world_left: f32,
    hud_left: f32,
    terrain_left: f32,
    fold_tree: bool,
    fold_inspector: bool,
}

fn panel_layout(app: &ForeplayEditorApp, viewport: egui::Rect) -> PanelLayout {
    let wc = &app.worldcraft;
    let world = if wc.world_settings_open {
        WORLD_WIDTH + GUTTER
    } else {
        0.0
    };
    let hud = if wc.hud_designer_open {
        HUD_WIDTH + GUTTER
    } else {
        0.0
    };
    let terrain = if wc.terrain_graph_open {
        TERRAIN_WIDTH + GUTTER
    } else {
        0.0
    };
    let free = if wc.quad_viewport {
        480.0
    } else if wc.hud_designer_open || wc.spatial_agent.open || wc.cmd_bar_open {
        440.0
    } else if wc.world_settings_open || wc.terrain_graph_open {
        185.0
    } else {
        0.0
    };
    let has_tree = wc.outliner_open || wc.outliner_pinned;
    let inspector = inspector_card::reserved_width(app, viewport);
    let minimum = hud_chrome::rail_right(false) + GUTTER + world + hud + terrain + free;
    let right = if inspector > 0.0 { 312.0 } else { 0.0 };
    let fold_tree =
        free > 0.0 && minimum + outliner_peek::reserved_width(false) + right > viewport.width();
    let fold_inspector = free > 0.0 && minimum + right > viewport.width();
    let tree = if has_tree && !fold_tree {
        outliner_peek::reserved_width(wc.symbolic)
    } else {
        0.0
    };
    let world_left = viewport.left() + hud_chrome::rail_right(wc.symbolic) + GUTTER + tree;
    let hud_left = world_left + world;
    let terrain_left = hud_left + hud;
    let mut canvas = viewport;
    canvas.min.x = terrain_left + terrain;
    canvas.max.x -= if fold_inspector { 0.0 } else { inspector };
    canvas.min.y += 56.0;
    canvas.max.y -= studio_tray::reserved_height(wc.active_tray, viewport.height());
    PanelLayout {
        canvas,
        world_left,
        hud_left,
        terrain_left,
        fold_tree,
        fold_inspector,
    }
}

pub(crate) fn canvas_bounds(app: &ForeplayEditorApp, viewport: egui::Rect) -> egui::Rect {
    panel_layout(app, viewport).canvas
}

fn outliner_visible(app: &ForeplayEditorApp, viewport: egui::Rect) -> bool {
    let wc = &app.worldcraft;
    if panel_layout(app, viewport).fold_tree {
        wc.outliner_peek
    } else {
        wc.outliner_open || wc.outliner_pinned
    }
}

fn toggle_outliner(app: &mut ForeplayEditorApp, viewport: egui::Rect) {
    if panel_layout(app, viewport).fold_tree {
        app.worldcraft.outliner_peek = !app.worldcraft.outliner_peek;
    } else {
        let hide = app.worldcraft.outliner_open || app.worldcraft.outliner_pinned;
        app.worldcraft.outliner_open = !hide;
        if hide {
            app.worldcraft.outliner_pinned = false;
        }
    }
}

/// Start or cancel a pick without affecting the existing receiver or undo stack.
/// The inspector's normal Connect Signal action remains the sole commit point.
pub(crate) fn toggle_receiver_pick(app: &mut ForeplayEditorApp) {
    if app.worldcraft.receiver_source.take().is_some() {
        return;
    }
    if let Some(id) = app
        .selected_node
        .filter(|id| app.session.tree.active_scene.nodes.contains_key(id))
    {
        app.worldcraft.inspector_depth = InspectorDepth::Wiring;
        app.node_dock_state.active_tab = crate::tabs::node_dock::NodeDockSubTab::Signals;
        app.worldcraft.receiver_source = Some(id);
    }
}

pub(crate) fn select_or_pick(app: &mut ForeplayEditorApp, id: Option<foreplay_ir::NodeId>) {
    if let Some(source) = app.worldcraft.receiver_source {
        if let Some(target) =
            id.filter(|id| *id != source && app.session.tree.active_scene.nodes.contains_key(id))
        {
            app.node_dock_state.target_node_id = Some(target);
            app.worldcraft.receiver_source = None;
            app.worldcraft.outliner_peek = false;
        }
    } else {
        app.selected_node = id;
    }
}

/// Renders the full-bleed Worldcraft 5-Zone SexOS Dark Borderless Glass Pro Symbolic HUD.
pub fn render_worldcraft_shell(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    if let Some(source) = app.worldcraft.receiver_source
        && (app.selected_node != Some(source)
            || app.worldcraft.inspector_depth != InspectorDepth::Wiring
            || app.node_dock_state.active_tab != crate::tabs::node_dock::NodeDockSubTab::Signals
            || !app.session.tree.active_scene.nodes.contains_key(&source))
    {
        app.worldcraft.receiver_source = None;
    }
    // Handle Worldcraft keyboard shortcuts when the user is not typing into a text box
    let wants_kb = ui.ctx().egui_wants_keyboard_input();
    if !wants_kb && app.active_modal.is_none() && !egui::Popup::is_any_open(ui.ctx()) {
        enum WorldcraftShortcut {
            ToggleSymbolic,
            ToggleCmdBar,
            TogglePieEjected,
            SaveBookmark(usize),
            SetMode(WorldcraftMode),
            ToggleOutliner,
            ToggleTerrainGraph,
            Escape,
        }
        let pie_running = app.play_in_editor_running;
        let shortcut = ui.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            if i.events.iter().any(|event| {
                matches!(event,
                    egui::Event::Key {
                        key: Key::Backslash | Key::IntlBackslash,
                        pressed: true, repeat: false, modifiers, ..
                    } if modifiers.is_none()
                )
            }) {
                Some(WorldcraftShortcut::ToggleSymbolic)
            } else if i.key_pressed(Key::Backtick) {
                Some(WorldcraftShortcut::ToggleCmdBar)
            } else if i.modifiers.shift && i.key_pressed(Key::F1) && pie_running {
                Some(WorldcraftShortcut::TogglePieEjected)
            } else if ctrl && i.key_pressed(Key::Num1) {
                Some(WorldcraftShortcut::SaveBookmark(0))
            } else if ctrl && i.key_pressed(Key::Num2) {
                Some(WorldcraftShortcut::SaveBookmark(1))
            } else if ctrl && i.key_pressed(Key::Num3) {
                Some(WorldcraftShortcut::SaveBookmark(2))
            } else if i.key_pressed(Key::Num1) {
                Some(WorldcraftShortcut::SetMode(WorldcraftMode::SelectTransform))
            } else if i.key_pressed(Key::Num2) {
                Some(WorldcraftShortcut::SetMode(WorldcraftMode::SculptPolyamour))
            } else if i.key_pressed(Key::Num3) {
                Some(WorldcraftShortcut::SetMode(WorldcraftMode::SplinesPaths))
            } else if i.key_pressed(Key::Num4) {
                Some(WorldcraftShortcut::SetMode(
                    WorldcraftMode::MaterialsShaders,
                ))
            } else if i.key_pressed(Key::Num5) {
                Some(WorldcraftShortcut::SetMode(WorldcraftMode::AssignLogic))
            } else if i.key_pressed(Key::Num6) {
                Some(WorldcraftShortcut::SetMode(WorldcraftMode::SequencerAudio))
            } else if i.key_pressed(Key::Num7) {
                Some(WorldcraftShortcut::SetMode(WorldcraftMode::AiAtlas))
            } else if i.key_pressed(Key::O) {
                Some(WorldcraftShortcut::ToggleOutliner)
            } else if i.modifiers.is_none() && i.key_pressed(Key::T) {
                Some(WorldcraftShortcut::ToggleTerrainGraph)
            } else if i.key_pressed(Key::Escape) {
                Some(WorldcraftShortcut::Escape)
            } else {
                None
            }
        });
        match shortcut {
            Some(WorldcraftShortcut::ToggleSymbolic) => {
                app.worldcraft.symbolic = !app.worldcraft.symbolic;
            }
            Some(WorldcraftShortcut::ToggleCmdBar) => {
                app.worldcraft.cmd_bar_open = !app.worldcraft.cmd_bar_open;
            }
            Some(WorldcraftShortcut::TogglePieEjected) => {
                app.worldcraft.pie_ejected = !app.worldcraft.pie_ejected;
            }
            Some(WorldcraftShortcut::SaveBookmark(slot)) => {
                quad_viewport::save_camera_bookmark(app, slot);
            }
            Some(WorldcraftShortcut::SetMode(mode)) => {
                app.worldcraft.mode = mode;
            }
            Some(WorldcraftShortcut::ToggleOutliner) => {
                toggle_outliner(app, ui.ctx().content_rect());
            }
            Some(WorldcraftShortcut::ToggleTerrainGraph) => {
                app.worldcraft.terrain_graph_open = !app.worldcraft.terrain_graph_open;
            }
            Some(WorldcraftShortcut::Escape) => {
                if app.road_tool.is_open() {
                    app.road_tool.cancel();
                } else if app.worldcraft.receiver_source.is_some() {
                    app.worldcraft.receiver_source = None;
                } else if app.worldcraft.outliner_peek {
                    app.worldcraft.outliner_peek = false;
                } else if app.worldcraft.cmd_bar_open {
                    app.worldcraft.cmd_bar_open = false;
                } else if app.worldcraft.spatial_agent.open {
                    app.worldcraft.spatial_agent.open = false;
                } else if app.worldcraft.terrain_graph_open {
                    app.worldcraft.terrain_graph_open = false;
                } else if app.worldcraft.hud_designer_open {
                    app.worldcraft.hud_designer_open = false;
                } else if app.worldcraft.world_settings_open {
                    app.worldcraft.world_settings_open = false;
                } else if app.worldcraft.active_tray.is_some() {
                    app.worldcraft.active_tray = None;
                } else if app.worldcraft.outliner_open && !app.worldcraft.outliner_pinned {
                    app.worldcraft.outliner_open = false;
                }
            }
            None => {}
        }
    }

    // 100% Full-Bleed Live 3D Viewport Canvas (or Quad Orthographic 4-Up Split)
    let mut viewport_rect = ui.ctx().content_rect();
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ui, |ui| {
            viewport_rect = ui.max_rect();
            if app.worldcraft.quad_viewport {
                quad_viewport::render_quad_viewport(app, ui, canvas_bounds(app, viewport_rect));
            } else {
                crate::tabs::viewport_3d::show(app, ui);
                // Non-blocking diegetic 3D overlays (halos, bezier signal wires, UE5 viewport lenses, right-click detection)
                diegetic_overlay::render_diegetic_overlays(app, ui, viewport_rect);
            }
            // Live In-Game HUD & 3D Diegetic UI overlay preview
            if app.worldcraft.hud_designer_open {
                // Fit the read-only preview to the free space without modifying a widget's
                // authored pixel size or offset. Inspector edits remain in game coordinates.
                let area = canvas_bounds(app, viewport_rect);
                if area.is_positive() {
                    let scale = (area.width() / 450.0).min(area.height() / 310.0).min(1.0);
                    let local = egui::Rect::from_min_size(egui::Pos2::ZERO, area.size() / scale);
                    let transform = egui::emath::TSTransform::new(area.min.to_vec2(), scale);
                    ui.with_visual_transform(transform, |ui| {
                        ui.set_clip_rect(local);
                        hud_designer::render_hud_canvas_overlay(app, ui, local);
                    });
                }
            } else {
                hud_designer::render_hud_canvas_overlay(app, ui, viewport_rect);
            }
        });

    // Floating SexOS Dark Borderless Glass Pro Zones
    hud_chrome::render_top_transport_bar(app, ui, viewport_rect);
    persona_sandbox::draw(app, ui, canvas_bounds(app, viewport_rect));
    quad_viewport::render_pilot_banner(app, ui, viewport_rect);
    hud_chrome::render_mode_rail(app, ui, viewport_rect);
    let road_canvas = canvas_bounds(app, viewport_rect);
    road_tool::floating_controls(app, ui.ctx(), road_canvas);
    let layout = panel_layout(app, viewport_rect);
    if !layout.fold_tree {
        app.worldcraft.outliner_peek = false;
        outliner_peek::render_outliner_peek(app, ui, viewport_rect);
    }
    world_settings::render_world_settings_panel(app, ui, viewport_rect);
    hud_designer::render_hud_designer_panel(app, ui, viewport_rect);
    render_terrain_graph_panel(app, ui, viewport_rect);
    if !layout.fold_inspector && !persona_sandbox::live_inspector_visible(app) {
        inspector_card::render_inspector_card(app, ui, viewport_rect);
    }
    studio_tray::render_studio_tray(app, ui, viewport_rect);
    spatial_agent::render_spatial_agent_bar(app, ui, viewport_rect);
    console_cmd::render_floating_cmd_bar(app, ui, viewport_rect);
    if layout.fold_tree && app.worldcraft.outliner_peek {
        outliner_peek::render_outliner_peek(app, ui, viewport_rect);
    }
}

fn render_terrain_graph_panel(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: egui::Rect) {
    if !app.worldcraft.terrain_graph_open {
        return;
    }
    let layout = panel_layout(app, viewport_rect);
    let max_height = (viewport_rect.height()
        - 84.0
        - studio_tray::reserved_height(app.worldcraft.active_tray, viewport_rect.height()))
    .max(145.0);
    let avail_width = (viewport_rect.right() - layout.terrain_left - GUTTER).max(260.0);
    let panel_width = (TERRAIN_WIDTH - 20.0).min(avail_width);

    egui::Area::new(egui::Id::new("worldcraft_terrain_graph_panel"))
        .order(egui::Order::Foreground)
        .fixed_pos(egui::Pos2::new(
            layout.terrain_left,
            viewport_rect.top() + 56.0,
        ))
        .interactable(true)
        .show(ui.ctx(), |ui| {
            ui.set_width(panel_width);
            ui.set_max_height(max_height);
            egui::ScrollArea::vertical()
                .id_salt("worldcraft_terrain_graph_scroll")
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    terrain_graph_panel::draw_terrain_graph_panel(
                        ui,
                        &mut app.worldcraft.terrain_graph,
                    );
                });
        });
}

#[cfg(test)]
pub(crate) fn run_test_ui(
    ctx: &egui::Context,
    input: egui::RawInput,
    add_contents: impl FnMut(&mut egui::Ui),
) -> egui::FullOutput {
    let mut output = ctx.run_ui(input, add_contents);
    output.textures_delta.clear();
    output
}

#[cfg(test)]
mod presentation_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ForeplayEditorApp;

    #[test]
    fn worldcraft_headless_all_modes_inspector_depths_and_trays_render_cleanly() {
        let mut app = ForeplayEditorApp::new("WorldcraftHeadlessTest");
        app.populate_starter_scene();
        app.selected_node = app.session.tree.active_scene.nodes.keys().next().copied();
        app.worldcraft.shell = WorkspaceShell::Worldcraft;
        app.worldcraft.outliner_open = true;
        app.worldcraft.lenses = ViewportLensFlags {
            lit_path_trace: true,
            wire_meshlets: true,
            colliders: true,
            nav_flow_lanes: true,
            audio_radii: true,
            world_partition_grid: true,
            foliage_lods: true,
            wind_vectors: true,
            overdraw: true,
        };
        spatial_agent::open_at(&mut app, egui::Pos2::new(520.0, 320.0), [4.0, 0.0, -2.0]);

        for mode in WorldcraftMode::ALL {
            app.worldcraft.mode = mode;
            let out = app.run_headless_frame([1440.0, 900.0]);
            assert!(
                !out.shapes.is_empty(),
                "mode {mode:?} produced empty paint shapes"
            );
        }

        for depth in [
            InspectorDepth::Quick,
            InspectorDepth::Pro,
            InspectorDepth::Wiring,
        ] {
            app.worldcraft.inspector_depth = depth;
            let out = app.run_headless_frame([1440.0, 900.0]);
            assert!(
                !out.shapes.is_empty(),
                "inspector depth {depth:?} produced empty paint shapes"
            );
        }

        for tab in StudioTrayTab::ALL {
            app.worldcraft.active_tray = Some(tab);
            let out = app.run_headless_frame([1440.0, 900.0]);
            assert!(
                !out.shapes.is_empty(),
                "studio tray {tab:?} produced empty paint shapes"
            );
        }
    }

    #[test]
    fn worldcraft_add_catalog_spawns_via_editor_command_and_undoes_cleanly() {
        let mut app = ForeplayEditorApp::new("CatalogSpawnTest");
        assert!(add_catalog::CATALOG_ITEMS.len() >= 20);
        assert_eq!(app.session.tree.active_scene.nodes.len(), 0);

        let sample_indices = [0, 5, 11, 15, 19];
        for idx in sample_indices {
            let item = &add_catalog::CATALOG_ITEMS[idx];
            let spawned = add_catalog::spawn_catalog_item(&mut app, item);
            assert!(
                spawned.is_some(),
                "failed to spawn catalog item {}",
                item.title
            );
            assert_eq!(app.selected_node, spawned);
        }
        assert_eq!(
            app.session.tree.active_scene.nodes.len(),
            sample_indices.len()
        );

        // Each catalog spawn is a single invertible EditorCommand::Batch
        for _ in 0..sample_indices.len() {
            assert!(app.session.undo().unwrap());
        }
        assert_eq!(app.session.tree.active_scene.nodes.len(), 0);
    }

    #[test]
    fn worldcraft_spatial_mcp_agent_recipes_and_atomic_undo_rollback() {
        let recipes = [
            "Build a cozy café pergola with warm string lights and a friendly barista NPC",
            "Populate this subnautica trench with bioluminescent kelp, thermal vents, and a patrolling leviathan",
            "Create a GTA street crew with a sports car and traffic flow lane",
            "Set up a spider-man web swing rooftop encounter with anchor points",
            "Generate a civ Mediterranean archipelago with a coastal city and great library wonder",
        ];

        for prompt in recipes {
            let mut app = ForeplayEditorApp::new("SpatialAgentTest");
            spatial_agent::open_at(&mut app, egui::Pos2::new(600.0, 360.0), [10.0, 0.0, 5.0]);
            let initial_nodes = app.session.tree.active_scene.nodes.len();

            let cmds = spatial_agent::execute_spatial_prompt(&mut app, prompt);
            assert!(
                cmds >= 3,
                "recipe '{prompt}' should execute multi-step EditorCommands"
            );
            assert!(
                app.session.tree.active_scene.nodes.len() > initial_nodes,
                "recipe '{prompt}' should spawn nodes"
            );
            assert!(!app.worldcraft.spatial_agent.status_chips.is_empty());
            assert_eq!(app.worldcraft.spatial_agent.pending_undo_steps, cmds);

            // 1-click Undo rolls back the entire spatial preview batch cleanly
            spatial_agent::undo_pending(&mut app);
            assert_eq!(app.worldcraft.spatial_agent.pending_undo_steps, 0);
            assert_eq!(
                app.session.tree.active_scene.nodes.len(),
                initial_nodes,
                "undo_pending failed to restore node count for recipe '{prompt}'"
            );
        }
    }

    #[test]
    fn worldcraft_shell_and_sexos_dark_glass_theme_roundtrip() {
        let mut app = ForeplayEditorApp::new("ShellSwitchTest");
        app.populate_starter_scene();
        let node_count = app.session.tree.active_scene.nodes.len();

        app.worldcraft.shell = WorkspaceShell::Worldcraft;
        let wc_out = app.run_headless_frame([1280.0, 720.0]);
        assert!(!wc_out.shapes.is_empty());

        app.worldcraft.shell = WorkspaceShell::StudioObsidian;
        let ide_out = app.run_headless_frame([1280.0, 720.0]);
        assert!(!ide_out.shapes.is_empty());
        assert_eq!(app.session.tree.active_scene.nodes.len(), node_count);
    }

    #[test]
    fn worldcraft_phase2_ue5_pro_essentials_render_and_execute_cleanly() {
        let mut app = ForeplayEditorApp::new("Phase2ProEssentialsTest");
        app.populate_starter_scene();
        let first_node = app.session.tree.active_scene.nodes.keys().next().copied();
        app.selected_node = first_node;
        app.worldcraft.shell = WorkspaceShell::Worldcraft;

        // 1. Quad Orthographic Viewports + Pilot Banner + World Settings + HUD Designer + Cmd Bar
        app.worldcraft.quad_viewport = true;
        app.worldcraft.pilot_actor = first_node;
        app.worldcraft.world_settings_open = true;
        app.worldcraft.hud_designer_open = true;
        app.worldcraft.cmd_bar_open = true;
        app.worldcraft.inspector_depth = InspectorDepth::Pro;
        app.worldcraft.active_tray = Some(StudioTrayTab::Shader);

        let out = app.run_headless_frame([1600.0, 960.0]);
        assert!(!out.shapes.is_empty());

        // 2. Files sub-tab inside + Add catalog (35 total items)
        assert!(add_catalog::CATALOG_ITEMS.len() >= 35);
        app.worldcraft.active_tray = Some(StudioTrayTab::AddCatalog);
        app.worldcraft.catalog_show_files = true;
        let files_out = app.run_headless_frame([1600.0, 960.0]);
        assert!(!files_out.shapes.is_empty());

        // 3. Console commands mutate state and dispatch invertible EditorCommands
        let msg = console_cmd::execute_console_command(&mut app, "slomo 0.5");
        assert!(msg.contains("0.5"));
        assert!((app.worldcraft.pie_slomo - 0.5).abs() < 1e-4);

        let before = app.session.tree.active_scene.nodes.len();
        let _ = console_cmd::execute_console_command(&mut app, "spawn TestTower");
        assert_eq!(app.session.tree.active_scene.nodes.len(), before + 1);
    }

    #[test]
    fn worldcraft_terrain_graph_panel_wires_into_shell_and_toggles_cleanly() {
        let mut app = ForeplayEditorApp::new("TerrainGraphWiringTest");
        app.populate_starter_scene();
        app.worldcraft.shell = WorkspaceShell::Worldcraft;
        assert!(!app.worldcraft.terrain_graph_open);

        let ctx = egui::Context::default();
        install_icons(&ctx);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let closed_canvas = canvas_bounds(&app, rect);

        // Press `T` to toggle terrain graph panel open.
        let toggle_event = egui::Event::Key {
            key: Key::T,
            repeat: false,
            pressed: true,
            physical_key: None,
            modifiers: egui::Modifiers::NONE,
        };
        let out_open = run_test_ui(
            &ctx,
            egui::RawInput {
                screen_rect: Some(rect),
                events: vec![toggle_event],
                ..Default::default()
            },
            |ui| app.render_ui(ui),
        );
        assert!(app.worldcraft.terrain_graph_open);
        assert!(!out_open.shapes.is_empty());
        let open_canvas = canvas_bounds(&app, rect);
        assert!(open_canvas.min.x > closed_canvas.min.x);
        let panel_rect = ctx
            .memory(|m| m.area_rect(egui::Id::new("worldcraft_terrain_graph_panel")))
            .expect("worldcraft_terrain_graph_panel area must exist when open");
        assert!(rect.expand(2.0).contains_rect(panel_rect));

        // Wired TerrainGraphPanelState evaluates cleanly.
        let rep = app
            .worldcraft
            .terrain_graph
            .evaluate_dirty()
            .expect("wired terrain graph panel state must evaluate cleanly");
        assert_eq!(rep.output.heightfield.width, 256);

        // Press `Escape` to close terrain graph panel cleanly.
        let esc_event = egui::Event::Key {
            key: Key::Escape,
            repeat: false,
            pressed: true,
            physical_key: None,
            modifiers: egui::Modifiers::NONE,
        };
        let _ = run_test_ui(
            &ctx,
            egui::RawInput {
                screen_rect: Some(rect),
                events: vec![esc_event],
                ..Default::default()
            },
            |ui| app.render_ui(ui),
        );
        assert!(!app.worldcraft.terrain_graph_open);
    }
}
