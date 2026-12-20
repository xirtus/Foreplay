// SPDX-License-Identifier: GPL-3.0-only

use bevy_math::Vec3;
use egui::{Context, Event, FullOutput, PointerButton, Pos2, RawInput, Rect, Shape, vec2};
use foreplay_editor::{
    ForeplayEditorApp, tabs::viewport_3d, theme::COLOR_BG_DARK, worldcraft::WorkspaceShell,
};
use foreplay_ir::IrScene;
use foreplay_ir::road::{RoadSpec, RoadTerrain};

fn frame(ctx: &Context, app: &mut ForeplayEditorApp, events: Vec<Event>) -> FullOutput {
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            events,
            ..RawInput::default()
        },
        |ui| viewport_3d::show(app, ui),
    );
    output.textures_delta.clear();
    output
}

fn click(ctx: &Context, app: &mut ForeplayEditorApp, point: Pos2) -> FullOutput {
    let pointer = |pressed| {
        vec![
            Event::PointerMoved(point),
            Event::PointerButton {
                pos: point,
                button: PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            },
        ]
    };
    frame(ctx, app, pointer(true));
    frame(ctx, app, pointer(false))
}

fn label(frame: &FullOutput, value: &str) -> Pos2 {
    frame
        .shapes
        .iter()
        .find_map(|clipped| {
            let Shape::Text(text) = &clipped.shape else {
                return None;
            };
            (text.galley.text() == value).then(|| text.pos + text.galley.size() * 0.5)
        })
        .unwrap_or_else(|| panic!("missing editor label {value:?}"))
}

fn canvas(frame: &FullOutput) -> Rect {
    frame
        .shapes
        .iter()
        .filter_map(|clipped| {
            let Shape::Rect(shape) = &clipped.shape else {
                return None;
            };
            (shape.fill == COLOR_BG_DARK).then_some(shape.rect)
        })
        .max_by(|a, b| a.area().total_cmp(&b.area()))
        .expect("3D viewport canvas")
}

#[test]
fn draw_road_in_studio_and_save_reload_undo() {
    let ctx = Context::default();
    let mut app = ForeplayEditorApp::new("Viewport road authoring");
    app.worldcraft.shell = WorkspaceShell::StudioObsidian;
    let initial = frame(&ctx, &mut app, vec![]);
    let tool = label(&initial, "Draw road");
    click(&ctx, &mut app, tool);
    // Allow one layout frame after controls change the viewport bounds.
    let draft = frame(&ctx, &mut app, vec![]);
    let viewport = canvas(&draft);
    for point in [Vec3::new(-4.0, 0.0, -2.0), Vec3::new(4.0, 0.0, 1.0)] {
        let cursor = app.camera_3d.project(point, viewport).unwrap();
        assert!(viewport.contains(cursor));
        click(&ctx, &mut app, cursor);
    }
    let draft = frame(&ctx, &mut app, vec![]);
    label(&draft, "2 knots");
    assert!(app.session.tree.active_scene.nodes.is_empty());
    let finish = label(&draft, "Commit road");
    click(&ctx, &mut app, finish);
    let id = app.selected_node.expect("the committed road is selected");
    let node = &app.session.tree.active_scene.nodes[&id];
    assert_eq!(RoadSpec::from_node(node).unwrap().points_m.len(), 2);
    assert!(RoadTerrain::from_node(node).unwrap().is_some());
    let saved = app.session.tree.active_scene.to_fscn_string();
    let reopened = IrScene::from_fscn_str(&saved).unwrap();
    assert_eq!(
        RoadSpec::from_node(&reopened.nodes[&id]).unwrap(),
        RoadSpec::from_node(node).unwrap()
    );
    assert_eq!(
        RoadTerrain::from_node(&reopened.nodes[&id]).unwrap(),
        RoadTerrain::from_node(node).unwrap()
    );
    app.undo();
    assert!(app.session.tree.active_scene.nodes.is_empty());
    app.redo();
    assert_eq!(app.session.tree.active_scene.to_fscn_string(), saved);
}

#[test]
fn snap_a_branch_to_a_saved_through_road() {
    use foreplay_ir::NodeId;
    use foreplay_ir::road::{ROAD_TERRAIN_PROPERTY, RoadTJunction};

    let ctx = Context::default();
    let through_id = NodeId::new(1, 1).unwrap();
    let through = RoadSpec {
        points_m: vec![[-14.0, 0.0, 0.0], [14.0, 0.0, 0.0]],
        ..RoadSpec::default()
    };
    let base = RoadTerrain {
        width: 77,
        height: 77,
        origin_xz_m: [-38.0, -38.0],
        cell_size_m: 1.0,
        heights_m: vec![0.0; 77 * 77],
    };
    let mut insert = through
        .insert_command(through_id, "Main road".into(), None)
        .unwrap();
    let foreplay_ir::EditorCommand::InsertNode { node } = &mut insert else {
        unreachable!()
    };
    node.properties
        .insert(ROAD_TERRAIN_PROPERTY.into(), base.to_value().unwrap());
    let mut scene = IrScene::new("Road junction");
    insert.apply(&mut scene).unwrap();
    let mut app = ForeplayEditorApp::from_scene(scene, None);
    app.worldcraft.shell = WorkspaceShell::StudioObsidian;
    app.camera_3d.distance = 46.0;
    app.camera_3d.pitch = 0.95;
    let initial = frame(&ctx, &mut app, vec![]);
    click(&ctx, &mut app, label(&initial, "Draw road"));
    let draft = frame(&ctx, &mut app, vec![]);
    let viewport = canvas(&draft);
    for point in [Vec3::new(0.0, 0.0, 15.0), Vec3::new(0.0, 0.0, 1.0)] {
        let cursor = app.camera_3d.project(point, viewport).unwrap();
        assert!(viewport.contains(cursor));
        click(&ctx, &mut app, cursor);
    }
    let draft = frame(&ctx, &mut app, vec![]);
    click(&ctx, &mut app, label(&draft, "T-junction target"));
    let choices = frame(&ctx, &mut app, vec![]);
    click(&ctx, &mut app, label(&choices, "Main road"));
    let picked = frame(&ctx, &mut app, vec![]);
    click(&ctx, &mut app, label(&picked, "Snap last knot"));
    let snapped = frame(&ctx, &mut app, vec![]);
    label(&snapped, "End pinned to through road");
    let result = click(&ctx, &mut app, label(&snapped, "Commit road"));
    let branch = app.selected_node.unwrap_or_else(|| {
        panic!(
            "No branch selected: {:?}",
            result
                .shapes
                .iter()
                .filter_map(|shape| {
                    if let Shape::Text(text) = &shape.shape {
                        Some(text.galley.text())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        )
    });
    assert_ne!(branch, through_id);
    let branch = &app.session.tree.active_scene.nodes[&branch];
    let pin = RoadTJunction::from_node(branch).unwrap().unwrap();
    assert_eq!(pin.through, through_id);
    assert!(pin.position_xz_m[1].abs() < 0.002);
    assert_eq!(RoadTerrain::from_node(branch).unwrap(), Some(base));
    app.undo();
    assert_eq!(app.session.tree.active_scene.nodes.len(), 1);
}
