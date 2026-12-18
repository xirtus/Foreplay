// SPDX-License-Identifier: GPL-3.0-only
//! Exercise real input on the combined canvas, beyond individual panel snapshots.
use super::*;
use egui::{Context, Event, Id, Modifiers, PointerButton, Pos2, RawInput, Rect};

fn context() -> Context {
    let ctx = Context::default();
    install_icons(&ctx);
    ctx
}

fn frame(ctx: &Context, app: &mut ForeplayEditorApp, rect: Rect, events: Vec<Event>) {
    let output = crate::worldcraft::run_test_ui(
        ctx,
        RawInput {
            screen_rect: Some(rect),
            events,
            ..Default::default()
        },
        |ui| app.render_ui(ui),
    );
    assert!(!output.shapes.is_empty());
}

fn click(ctx: &Context, app: &mut ForeplayEditorApp, rect: Rect, pos: Pos2) {
    for pressed in [true, false] {
        frame(
            ctx,
            app,
            rect,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    pressed,
                    button: PointerButton::Primary,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
    }
}

fn key(key: Key, repeat: bool) -> Event {
    Event::Key {
        key,
        repeat,
        pressed: true,
        physical_key: None,
        modifiers: Modifiers::NONE,
    }
}

#[test]
fn controls_only_change_presentation_and_preserve_redo_and_editor_drafts() {
    for size in [egui::vec2(1440.0, 900.0), egui::vec2(960.0, 600.0)] {
        let ctx = context();
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let mut app = ForeplayEditorApp::new("Presentation");
        app.populate_starter_scene();
        let restored = app.session.tree.active_scene.clone();
        assert!(app.session.undo().unwrap());
        let before = app.session.tree.active_scene.clone();
        let selected = app.selected_node;
        let count = app.command_history_count;
        let camera = app.camera_3d.eye();
        app.worldcraft.active_tray = Some(StudioTrayTab::Script);
        app.worldcraft.inspector_depth = InspectorDepth::Pro;
        app.worldcraft.pro_details_filter = ProDetailsFilter::Physics;
        app.worldcraft.mode = WorldcraftMode::SplinesPaths;
        app.worldcraft.spatial_agent.prompt = "Keep the draft".into();
        app.worldcraft.outliner_filter = "Skater".into();
        app.worldcraft.catalog_search = "Tree".into();
        app.script_buffer = "func editor_draft():\n    pass".into();
        for _ in 0..4 {
            frame(&ctx, &mut app, rect, vec![]);
        }
        assert!(app.worldcraft.symbolic);
        let toggle = ctx
            .read_response(Id::new("worldcraft_label_toggle"))
            .unwrap();
        click(&ctx, &mut app, rect, toggle.rect.center());
        assert!(
            !app.worldcraft.symbolic,
            "Aa must be clickable above the complete shell"
        );
        for _ in 0..3 {
            frame(&ctx, &mut app, rect, vec![]);
        }
        frame(&ctx, &mut app, rect, vec![key(Key::Backslash, false)]);
        assert!(app.worldcraft.symbolic);
        frame(&ctx, &mut app, rect, vec![key(Key::Backslash, true)]);
        assert!(app.worldcraft.symbolic, "autorepeat switched presentation");
        assert_eq!(app.worldcraft.shell, WorkspaceShell::Worldcraft);
        assert_eq!(app.worldcraft.active_tray, Some(StudioTrayTab::Script));
        assert_eq!(app.worldcraft.mode, WorldcraftMode::SplinesPaths);
        assert_eq!(app.worldcraft.inspector_depth, InspectorDepth::Pro);
        assert_eq!(app.worldcraft.pro_details_filter, ProDetailsFilter::Physics);
        assert_eq!(app.worldcraft.spatial_agent.prompt, "Keep the draft");
        assert_eq!(app.worldcraft.outliner_filter, "Skater");
        assert_eq!(app.worldcraft.catalog_search, "Tree");
        assert_eq!(app.script_buffer, "func editor_draft():\n    pass");
        assert_eq!(app.selected_node, selected);
        assert_eq!(app.command_history_count, count);
        assert_eq!(app.camera_3d.eye(), camera);
        assert_eq!(app.session.tree.active_scene, before);
        assert!(app.session.redo().unwrap());
        assert_eq!(app.session.tree.active_scene, restored);
    }
}

#[test]
fn typing_in_console_does_not_fire_editor_shortcuts() {
    let ctx = context();
    let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
    let mut app = ForeplayEditorApp::new("Typing");
    app.populate_starter_scene();
    app.worldcraft.cmd_bar_open = true;
    for _ in 0..3 {
        frame(&ctx, &mut app, rect, vec![]);
    }
    let id = Id::new(("worldcraft_console_input", true));
    ctx.memory_mut(|memory| memory.request_focus(id));
    frame(&ctx, &mut app, rect, vec![]);
    assert!(ctx.egui_wants_keyboard_input());
    let gizmo = app.gizmo_mode;
    let mut events = [Key::Backslash, Key::E, Key::O, Key::Num3]
        .into_iter()
        .map(|k| key(k, false))
        .collect::<Vec<_>>();
    events.push(Event::Text("\\eo3".to_string()));
    frame(&ctx, &mut app, rect, events);
    assert_eq!(app.worldcraft.cmd_input, "\\eo3");
    assert!(app.worldcraft.symbolic);
    assert_eq!(app.worldcraft.mode, WorldcraftMode::SelectTransform);
    assert!(app.worldcraft.outliner_open);
    assert_eq!(app.gizmo_mode, gizmo);
}

#[test]
fn canvas_selects_the_same_visible_box_in_both_presentations() {
    let ctx = context();
    let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(1440.0, 900.0));
    let mut app = ForeplayEditorApp::new("Pick");
    app.populate_starter_scene();
    let (&target, node) = app
        .session
        .tree
        .active_scene
        .nodes
        .iter()
        .find(|(_, n)| n.name == "FunBox")
        .unwrap();
    let Some(foreplay_ir::IrValue::Vec3(pos)) = node.properties.get("position") else {
        panic!("Missing position")
    };
    let old_value = node.properties.get("visible").cloned();
    let at = app.camera_3d.project((*pos).into(), rect).unwrap();
    for symbolic in [false, true] {
        app.worldcraft.symbolic = symbolic;
        app.selected_node = None;
        for _ in 0..4 {
            frame(&ctx, &mut app, rect, vec![]);
        }
        click(&ctx, &mut app, rect, at);
        assert_eq!(app.selected_node, Some(target));
    }
    app.execute_command(foreplay_ir::EditorCommand::SetProperty {
        node_id: target,
        key: "visible".into(),
        old_value,
        new_value: Some(foreplay_ir::IrValue::Bool(false)),
    });
    click(&ctx, &mut app, rect, at);
    assert_ne!(app.selected_node, Some(target));
}

#[test]
fn reference_pick_survives_the_label_switch_and_never_commits_on_click() {
    let ctx = context();
    let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(1440.0, 900.0));
    let mut app = ForeplayEditorApp::new("Wire");
    app.populate_starter_scene();
    let before = app.session.tree.active_scene.clone();
    let source = app.selected_node.unwrap();
    let (&id, node) = before
        .nodes
        .iter()
        .find(|(_, n)| n.name == "FunBox")
        .unwrap();
    let Some(foreplay_ir::IrValue::Vec3(pos)) = node.properties.get("position") else {
        panic!("Missing position")
    };
    let at = app.camera_3d.project((*pos).into(), rect).unwrap();
    app.worldcraft.mode = WorldcraftMode::AssignLogic;
    for _ in 0..4 {
        frame(&ctx, &mut app, rect, vec![]);
    }
    toggle_receiver_pick(&mut app);
    select_or_pick(&mut app, Some(source));
    select_or_pick(&mut app, None);
    assert_eq!(app.worldcraft.receiver_source, Some(source));
    assert_eq!(app.worldcraft.inspector_depth, InspectorDepth::Wiring);
    frame(&ctx, &mut app, rect, vec![key(Key::Backslash, false)]);
    assert!(!app.worldcraft.symbolic);
    assert_eq!(app.worldcraft.receiver_source, Some(source));
    click(&ctx, &mut app, rect, at);
    assert_eq!(app.worldcraft.receiver_source, None);
    assert_eq!(app.node_dock_state.target_node_id, Some(id));
    assert_eq!(app.selected_node, Some(source));
    assert_eq!(app.session.tree.active_scene, before);
    toggle_receiver_pick(&mut app);
    frame(&ctx, &mut app, rect, vec![key(Key::Escape, false)]);
    assert_eq!(app.worldcraft.receiver_source, None);
    assert_eq!(app.node_dock_state.target_node_id, Some(id));
    toggle_receiver_pick(&mut app);
    app.open_or_switch_scene("Another", None);
    assert_eq!(app.node_dock_state.target_node_id, None);
    assert_eq!(app.worldcraft.receiver_source, None);
}

#[test]
fn auxiliary_panels_clear_the_rail_and_drawer_and_restore_the_outliner() {
    for size in [egui::vec2(1440.0, 900.0), egui::vec2(960.0, 600.0)] {
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        for (world, hud) in [(true, false), (false, true), (true, true)] {
            for tray in [None, Some(StudioTrayTab::Animation)] {
                let mut app = ForeplayEditorApp::new("Reflow");
                let ctx = context();
                app.populate_starter_scene();
                app.worldcraft.active_tray = tray;
                app.worldcraft.world_settings_open = world;
                app.worldcraft.hud_designer_open = hud;
                app.worldcraft.outliner_filter = "Skater".into();
                let start = panel_layout(&app, rect);
                for symbols in [true, false] {
                    app.worldcraft.symbolic = symbols;
                    for _ in 0..3 {
                        frame(&ctx, &mut app, rect, vec![]);
                    }
                    let layout = panel_layout(&app, rect);
                    assert_eq!(start.fold_tree, layout.fold_tree);
                    assert_eq!(start.fold_inspector, layout.fold_inspector);
                    let mut regions = Vec::<(&str, Rect)>::new();
                    for (visible, name) in [
                        (true, "worldcraft_mode_rail"),
                        (!layout.fold_tree, "worldcraft_outliner_peek"),
                        (world, "worldcraft_world_settings_panel"),
                        (hud, "worldcraft_hud_designer_panel"),
                        (!layout.fold_inspector, "worldcraft_inspector_card"),
                        (tray.is_some(), "worldcraft_studio_tray_drawer"),
                        (true, "worldcraft_studio_tray_dock"),
                    ] {
                        if !visible {
                            continue;
                        }
                        let panel = ctx.memory(|m| m.area_rect(Id::new(name))).unwrap();
                        assert!(
                            rect.expand(1.5).contains_rect(panel),
                            "{name} outside {rect:?}: {panel:?}"
                        );
                        for (other, area) in &regions {
                            let overlap = panel.intersect(*area);
                            assert!(
                                overlap.width() < 2.0 || overlap.height() < 2.0,
                                "{name} {panel:?} covers {other} {area:?}"
                            );
                        }
                        regions.push((name, panel));
                    }
                }
                app.worldcraft.world_settings_open = false;
                app.worldcraft.hud_designer_open = false;
                frame(&ctx, &mut app, rect, vec![]);
                assert!(outliner_visible(&app, rect));
                assert_eq!(app.worldcraft.outliner_filter, "Skater");
            }
        }
    }
}

#[test]
fn changing_labels_keeps_recipe_undo_but_a_later_edit_invalidates_it() {
    let mut app = ForeplayEditorApp::new("Recipe");
    app.populate_starter_scene();
    let ctx = context();
    let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(1440.0, 900.0));
    spatial_agent::open_at(&mut app, rect.center(), [0.0; 3]);
    let n = spatial_agent::execute_spatial_prompt(&mut app, "Build a cafe pergola");
    assert!(n > 0);
    let preview = app.session.tree.active_scene.clone();
    frame(&ctx, &mut app, rect, vec![key(Key::Backslash, false)]);
    assert!(!app.worldcraft.symbolic);
    assert_eq!(app.worldcraft.spatial_agent.pending_undo_steps, n);
    assert_eq!(app.session.tree.active_scene, preview);
    let item = &add_catalog::CATALOG_ITEMS[0];
    let added = add_catalog::spawn_catalog_item(&mut app, item).unwrap();
    assert_eq!(app.worldcraft.spatial_agent.pending_undo_steps, 0);
    spatial_agent::undo_pending(&mut app);
    assert!(app.session.tree.active_scene.nodes.contains_key(&added));
    app.undo();
    assert_eq!(app.session.tree.active_scene, preview);
}
