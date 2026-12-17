//! Interactive 3D Viewport Dock (`foreplay-editor`).
//!
//! Features:
//! - Orbit / Pan / Zoom 3D perspective camera (projected onto `egui::Painter`).
//! - Top Toolbar: Q (Select), W (Move), E (Rotate), R (Scale), Local/Global space,
//!   🧲 Snap toggle (0.5m / 15°), View Mode dropdown, Preview Camera3D toggle.
//! - Top-right 3D Orientation Gizmo (+X, -X, +Y, -Y, +Z, -Z click snapping).
//! - 3D ground plane grid & colored X/Y/Z origin axes.
//! - Wireframe & styled 3D bounding boxes for every node in `active_scene.nodes`.
//! - Interactive Translate, Rotate, and Scale Gizmos dispatching `EditorCommand::SetProperty`.
//! - HUD overlay with live FPS, node count, tick count, workspace, and PIE state.

use crate::ForeplayEditorApp;
use crate::camera::{GizmoAxis, GizmoMode};
use crate::theme::{
    COLOR_ACCENT_BLUE, COLOR_AXIS_X, COLOR_AXIS_Y, COLOR_AXIS_Z, COLOR_BG_DARK, COLOR_BORDER,
    COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_TEXT_NORMAL, COLOR_WARN_YELLOW,
};
use bevy_math::Vec3;
use egui::{Align2, Color32, FontId, Key, PointerButton, Pos2, Rect, Sense, Stroke, Ui, Vec2};
use foreplay_ir::{EditorCommand, IrValue, NodeId};

/// 3D Viewport rendering mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode3D {
    LitNormal,
    LitPbrAgx,
    Unshaded,
    Wireframe,
    Overdraw,
    Collision,
}

fn studio_toolbar(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        // Gizmo Mode buttons
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Select, "🔍 Select [Q]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Select;
        }
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Translate, "✥ Move [W]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Translate;
        }
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Rotate, "⟳ Rotate [E]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Rotate;
        }
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Scale, "⤢ Scale [R]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Scale;
        }

        ui.separator();

        // Local / Global coordinate space toggle
        let space_label = if app.is_local_transform {
            "📦 Local"
        } else {
            "🌐 Global"
        };
        if ui
            .button(space_label)
            .on_hover_text("Toggle between Local and Global transform space")
            .clicked()
        {
            app.is_local_transform = !app.is_local_transform;
        }

        // Snap toggle
        let snap_label = if app.snap_enabled {
            "🧲 Snap ON (0.5m / 15°)"
        } else {
            "🧲 Snap OFF"
        };
        let snap_color = if app.snap_enabled {
            COLOR_SUCCESS_GREEN
        } else {
            COLOR_TEXT_MUTED
        };
        if ui
            .button(egui::RichText::new(snap_label).color(snap_color))
            .on_hover_text("Toggle grid and angle snapping")
            .clicked()
        {
            app.snap_enabled = !app.snap_enabled;
        }

        ui.separator();

        egui::ComboBox::from_id_salt("view_mode_3d_combo")
            .selected_text(
                VIEW_MODES
                    .iter()
                    .find(|(mode, _)| *mode == app.view_mode_3d)
                    .map(|(_, label)| *label)
                    .unwrap_or("View"),
            )
            .show_ui(ui, |ui| choose_view_mode(app, ui));
        camera_options(app, ui);
    });
}

const VIEW_MODES: &[(ViewMode3D, &str)] = &[
    (ViewMode3D::LitNormal, "Lit Normal"),
    (ViewMode3D::LitPbrAgx, "Lit PBR AgX Filmic"),
    (ViewMode3D::Unshaded, "Unshaded"),
    (ViewMode3D::Wireframe, "Wireframe"),
    (ViewMode3D::Overdraw, "Overdraw"),
    (ViewMode3D::Collision, "Collision Shapes"),
];

fn choose_view_mode(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    for &(mode, name) in VIEW_MODES {
        ui.selectable_value(&mut app.view_mode_3d, mode, name);
    }
}

fn camera_options(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.toggle_value(&mut app.preview_camera, "Preview Camera");
    if ui.button("Reset Camera").clicked() {
        app.camera_3d = Default::default();
    }
    let hardware = app
        .render_device
        .as_ref()
        .is_some_and(|d| d.is_hardware_accelerated());
    let (color, label) = if hardware {
        (COLOR_SUCCESS_GREEN, "wgpu Hardware")
    } else {
        (COLOR_WARN_YELLOW, "wgpu Fallback")
    };
    ui.colored_label(color, label)
        .on_hover_text(format!("Graphics Adapter: {}", app.adapter_summary()));
}

/// Same controls as the docked viewport, collected under Worldcraft's View menu.
pub(crate) fn view_options(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    choose_view_mode(app, ui);
    ui.separator();
    ui.checkbox(&mut app.worldcraft.viewport_stats, "Viewport statistics");
    ui.checkbox(&mut app.worldcraft.orientation_axes, "Orientation gizmo");
    ui.checkbox(&mut app.worldcraft.all_object_labels, "All object names");
    camera_options(app, ui);
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let worldcraft = app.worldcraft.shell == crate::worldcraft::WorkspaceShell::Worldcraft;
    if !worldcraft {
        studio_toolbar(app, ui);
    }

    // Editing a property, prompt or script must not also switch tools.
    if !ui.ctx().egui_wants_keyboard_input()
        && app.active_modal.is_none()
        && !egui::Popup::is_any_open(ui.ctx())
    {
        for (key, mode) in [
            (Key::Q, GizmoMode::Select),
            (Key::W, GizmoMode::Translate),
            (Key::E, GizmoMode::Rotate),
            (Key::R, GizmoMode::Scale),
        ] {
            if ui.input(|i| i.modifiers.is_none() && i.key_pressed(key)) {
                app.gizmo_mode = mode;
            }
        }
    }

    // Allocate entire remaining viewport area
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    // Draw background
    let bg_color = match app.view_mode_3d {
        ViewMode3D::Overdraw => Color32::from_rgb(0x0a, 0x0c, 0x10),
        _ => COLOR_BG_DARK,
    };
    painter.rect_filled(rect, 0.0, bg_color);

    // Handle Camera Controls (macOS 120Hz Trackpad & Mouse Ergonomics)
    let input = ui.input(|i| i.clone());
    if response.dragged_by(PointerButton::Secondary) || response.dragged_by(PointerButton::Middle) {
        if input.modifiers.shift {
            app.camera_3d.pan(response.drag_delta());
        } else {
            app.camera_3d.orbit(response.drag_delta());
        }
    }

    if response.hovered() {
        // Trackpad pinch-to-zoom gesture
        let pinch = input.zoom_delta();
        if (pinch - 1.0).abs() > 0.001 {
            app.camera_3d.zoom(1.0 / pinch);
        }

        // Smooth two-finger scroll-pan & wheel zoom
        if input.smooth_scroll_delta != Vec2::ZERO && !response.dragged() {
            if input.modifiers.command || input.modifiers.ctrl {
                let factor = 1.0 - input.smooth_scroll_delta.y * 0.002;
                app.camera_3d.zoom(factor);
            } else if input.modifiers.shift {
                app.camera_3d.pan(input.smooth_scroll_delta * 0.5);
            } else {
                app.camera_3d.orbit(input.smooth_scroll_delta * 0.4);
            }
        }
    }

    // 0. Render PBR Shaded AgX rasterizer if active
    if app.view_mode_3d == ViewMode3D::LitPbrAgx {
        draw_pbr_agx_viewport(app, &painter, rect);
    }

    // 1. Draw 3D Ground Grid (Y = 0)
    if app.view_mode_3d != ViewMode3D::Overdraw && app.view_mode_3d != ViewMode3D::LitPbrAgx {
        draw_ground_grid(&painter, &app.camera_3d, rect);
    }

    // 2. Draw 3D World Origin Axes (X: red, Y: green, Z: blue)
    draw_origin_axes(&painter, &app.camera_3d, rect);

    // Keep the orientation control clear of the active ribbon and drawer. The docked
    // Studio viewport retains its original top-right placement.
    let canvas = if worldcraft {
        crate::worldcraft::canvas_bounds(app, ui.ctx().content_rect()).intersect(rect)
    } else {
        rect
    };
    let mut gizmo_bounds = canvas;
    if worldcraft {
        let console_clearance = if app.worldcraft.cmd_bar_open {
            108.0
        } else {
            0.0
        };
        gizmo_bounds.min.y = (canvas.bottom() - console_clearance - 108.0).max(canvas.top());
    }
    let show_axes = !worldcraft
        || (app.worldcraft.orientation_axes && canvas.width() >= 102.0 && canvas.height() >= 102.0);
    let over_axes = show_axes
        && response
            .hover_pos()
            .is_some_and(|p| orientation_rect(gizmo_bounds).contains(p));
    let hovered = if worldcraft
        && !over_axes
        && app.active_modal.is_none()
        && !egui::Popup::is_any_open(ui.ctx())
    {
        response
            .hover_pos()
            .and_then(|mouse| pick_box(app, rect, mouse))
    } else {
        None
    };
    if worldcraft
        && !over_axes
        && app.active_modal.is_none()
        && (app.worldcraft.mode == crate::worldcraft::WorldcraftMode::SelectTransform
            || app.worldcraft.receiver_source.is_some())
        && response.clicked_by(PointerButton::Primary)
        && !egui::Popup::is_any_open(ui.ctx())
    {
        crate::worldcraft::select_or_pick(app, hovered);
    }

    if worldcraft
        && let Some(source) = app.worldcraft.receiver_source
        && let Some(node) = app.session.tree.active_scene.nodes.get(&source)
        && let Some(from) = app
            .camera_3d
            .project(get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO), rect)
        && let Some(to) = response.hover_pos()
        && !over_axes
    {
        let valid = hovered.is_some_and(|id| id != source);
        let color = if valid {
            COLOR_SUCCESS_GREEN
        } else {
            COLOR_ACCENT_BLUE
        };
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        painter.arrow(from, to - from, Stroke::new(1.5, color));
        painter.circle_stroke(to, 8.0, Stroke::new(1.5, color));
    }
    // Worldcraft uses one persistent name pill for the selection. Reveal other names
    // on hover, with an explicit View option to keep every label on screen.
    for (&id, node) in &app.session.tree.active_scene.nodes {
        if worldcraft && !visible_3d(node) {
            continue;
        }
        let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
        let scale = get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE);
        let selected = app.selected_node == Some(id);
        let name = (!worldcraft
            || (selected && app.worldcraft.quad_viewport)
            || (!selected && (app.worldcraft.all_object_labels || hovered == Some(id))))
        .then_some(node.name.as_str());
        draw_node_box(
            &painter,
            &app.camera_3d,
            rect,
            pos,
            scale,
            name,
            selected,
            app.view_mode_3d,
            &node.class_name,
        );
    }

    if let Some(selected_id) = app.selected_node
        && (!worldcraft || app.worldcraft.receiver_source.is_none())
        && app.gizmo_mode != GizmoMode::Select
        && let Some(node) = app.session.tree.active_scene.nodes.get(&selected_id)
        && (!worldcraft || visible_3d(node))
    {
        let node = node.clone();
        handle_gizmo_interaction(app, rect, &response, &painter, selected_id, &node);
    }
    if show_axes {
        draw_orientation_gizmo(&painter, gizmo_bounds, &mut app.camera_3d, &response);
    }
    if !worldcraft || app.worldcraft.viewport_stats {
        let mut bounds = canvas;
        if worldcraft {
            bounds.min.y += 52.0;
        }
        draw_hud_overlay(&painter, bounds, app);
    }
}

fn visible_3d(node: &foreplay_ir::IrNode) -> bool {
    !matches!(node.properties.get("visible"), Some(IrValue::Bool(false)))
        && !matches!(node.properties.get("position"), Some(IrValue::Vec2(_)))
}

/// Nearest positive intersection with the same unrotated proxy boxes this view draws.
/// This deliberately does not claim mesh-accurate selection.
fn pick_box(app: &ForeplayEditorApp, rect: Rect, mouse: Pos2) -> Option<NodeId> {
    let cam = app.camera_3d;
    let xy = (mouse - rect.center()) * (2.0 * (cam.fov_y * 0.5).tan() / rect.height().max(1.0));
    let direction = cam.forward() + cam.right() * xy.x - cam.up() * xy.y;
    let eye = cam.eye();
    app.session
        .tree
        .active_scene
        .nodes
        .iter()
        .filter(|(_, node)| visible_3d(node))
        .filter_map(|(&id, node)| {
            let origin = eye - get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
            let half =
                (get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE) * 0.5).max(Vec3::splat(0.1));
            let mut near: f32 = 0.15;
            let mut far = f32::INFINITY;
            for axis in 0..3 {
                if direction[axis].abs() < 1e-6 {
                    if origin[axis].abs() > half[axis] {
                        return None;
                    }
                    continue;
                }
                let a = (-half[axis] - origin[axis]) / direction[axis];
                let b = (half[axis] - origin[axis]) / direction[axis];
                near = near.max(a.min(b));
                far = far.min(a.max(b));
                if far < near {
                    return None;
                }
            }
            Some((near, id))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
        .map(|(_, id)| id)
}

fn draw_ground_grid(painter: &egui::Painter, camera: &crate::camera::Camera3D, rect: Rect) {
    let grid_size = 14.0;
    let step = 2.0;
    let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(60, 68, 80, 100));

    let mut x = -grid_size;
    while x <= grid_size {
        let p1 = Vec3::new(x, 0.0, -grid_size);
        let p2 = Vec3::new(x, 0.0, grid_size);
        if let (Some(s1), Some(s2)) = (camera.project(p1, rect), camera.project(p2, rect)) {
            painter.line_segment([s1, s2], stroke);
        }
        x += step;
    }

    let mut z = -grid_size;
    while z <= grid_size {
        let p1 = Vec3::new(-grid_size, 0.0, z);
        let p2 = Vec3::new(grid_size, 0.0, z);
        if let (Some(s1), Some(s2)) = (camera.project(p1, rect), camera.project(p2, rect)) {
            painter.line_segment([s1, s2], stroke);
        }
        z += step;
    }
}

fn draw_origin_axes(painter: &egui::Painter, camera: &crate::camera::Camera3D, rect: Rect) {
    let origin = Vec3::ZERO;
    let Some(o_2d) = camera.project(origin, rect) else {
        return;
    };

    let len = 2.0;
    let x_pt = camera.project(Vec3::new(len, 0.0, 0.0), rect);
    let y_pt = camera.project(Vec3::new(0.0, len, 0.0), rect);
    let z_pt = camera.project(Vec3::new(0.0, 0.0, len), rect);

    if let Some(x_2d) = x_pt {
        painter.line_segment([o_2d, x_2d], Stroke::new(2.0, COLOR_AXIS_X));
        painter.text(
            x_2d,
            Align2::LEFT_CENTER,
            "X",
            FontId::proportional(11.0),
            COLOR_AXIS_X,
        );
    }
    if let Some(y_2d) = y_pt {
        painter.line_segment([o_2d, y_2d], Stroke::new(2.0, COLOR_AXIS_Y));
        painter.text(
            y_2d,
            Align2::CENTER_BOTTOM,
            "Y",
            FontId::proportional(11.0),
            COLOR_AXIS_Y,
        );
    }
    if let Some(z_2d) = z_pt {
        painter.line_segment([o_2d, z_2d], Stroke::new(2.0, COLOR_AXIS_Z));
        painter.text(
            z_2d,
            Align2::LEFT_CENTER,
            "Z",
            FontId::proportional(11.0),
            COLOR_AXIS_Z,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_node_box(
    painter: &egui::Painter,
    camera: &crate::camera::Camera3D,
    rect: Rect,
    pos: Vec3,
    scale: Vec3,
    name: Option<&str>,
    is_selected: bool,
    view_mode: ViewMode3D,
    class_name: &str,
) {
    let hx = (scale.x * 0.5).max(0.1);
    let hy = (scale.y * 0.5).max(0.1);
    let hz = (scale.z * 0.5).max(0.1);

    // 8 box vertices
    let v = [
        pos + Vec3::new(-hx, -hy, -hz), // 0: ---
        pos + Vec3::new(hx, -hy, -hz),  // 1: +--
        pos + Vec3::new(hx, hy, -hz),   // 2: ++-
        pos + Vec3::new(-hx, hy, -hz),  // 3: -+-
        pos + Vec3::new(-hx, -hy, hz),  // 4: --+
        pos + Vec3::new(hx, -hy, hz),   // 5: +-+
        pos + Vec3::new(hx, hy, hz),    // 6: +++
        pos + Vec3::new(-hx, hy, hz),   // 7: -++
    ];

    let mut screen_pts = [None; 8];
    for i in 0..8 {
        screen_pts[i] = camera.project(v[i], rect);
    }

    let stroke = match view_mode {
        ViewMode3D::Collision
            if class_name.contains("Body") || class_name.contains("Collision") =>
        {
            Stroke::new(2.0, Color32::from_rgb(0x4e, 0xc9, 0xb0))
        }
        ViewMode3D::Overdraw => {
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 120, 60, 160))
        }
        _ if is_selected => Stroke::new(2.2, COLOR_WARN_YELLOW),
        _ => Stroke::new(1.0, Color32::from_rgb(100, 150, 190)),
    };

    // 12 edges
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0), // back face
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4), // front face
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7), // connecting
    ];

    for (a, b) in edges {
        if let (Some(pa), Some(pb)) = (screen_pts[a], screen_pts[b]) {
            painter.line_segment([pa, pb], stroke);
        }
    }

    // Name tag above the box
    if let Some(name) = name
        && let Some(top_center_2d) = camera.project(pos + Vec3::new(0.0, hy + 0.3, 0.0), rect)
    {
        let tag_color = if is_selected {
            COLOR_WARN_YELLOW
        } else {
            COLOR_TEXT_NORMAL
        };
        painter.text(
            top_center_2d,
            Align2::CENTER_BOTTOM,
            name,
            FontId::proportional(12.0),
            tag_color,
        );
    }
}

fn handle_gizmo_interaction(
    app: &mut ForeplayEditorApp,
    rect: Rect,
    response: &egui::Response,
    painter: &egui::Painter,
    node_id: NodeId,
    node: &foreplay_ir::IrNode,
) {
    let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
    let scale = get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE);
    let rot = get_vec3_prop(node, "rotation").unwrap_or(Vec3::ZERO);

    let Some(origin_2d) = app.camera_3d.project(pos, rect) else {
        return;
    };

    let axis_len = 2.4;
    let x_pt = app.camera_3d.project(pos + Vec3::X * axis_len, rect);
    let y_pt = app.camera_3d.project(pos + Vec3::Y * axis_len, rect);
    let z_pt = app.camera_3d.project(pos + Vec3::Z * axis_len, rect);

    let is_translating = app.gizmo_mode == GizmoMode::Translate;
    let is_scaling = app.gizmo_mode == GizmoMode::Scale;
    let is_rotating = app.gizmo_mode == GizmoMode::Rotate;

    if is_rotating {
        // Draw 3 orthogonal rotation rings
        draw_rotation_ring(
            painter,
            &app.camera_3d,
            rect,
            pos,
            axis_len,
            GizmoAxis::X,
            COLOR_AXIS_X,
        );
        draw_rotation_ring(
            painter,
            &app.camera_3d,
            rect,
            pos,
            axis_len,
            GizmoAxis::Y,
            COLOR_AXIS_Y,
        );
        draw_rotation_ring(
            painter,
            &app.camera_3d,
            rect,
            pos,
            axis_len,
            GizmoAxis::Z,
            COLOR_AXIS_Z,
        );
    } else {
        // Draw translation/scale lines and handles
        if let Some(x_2d) = x_pt {
            painter.line_segment([origin_2d, x_2d], Stroke::new(3.0, COLOR_AXIS_X));
            if is_translating {
                painter.circle_filled(x_2d, 6.0, COLOR_AXIS_X);
            } else if is_scaling {
                painter.rect_filled(
                    Rect::from_center_size(x_2d, Vec2::splat(10.0)),
                    1.0,
                    COLOR_AXIS_X,
                );
            }
        }

        if let Some(y_2d) = y_pt {
            painter.line_segment([origin_2d, y_2d], Stroke::new(3.0, COLOR_AXIS_Y));
            if is_translating {
                painter.circle_filled(y_2d, 6.0, COLOR_AXIS_Y);
            } else if is_scaling {
                painter.rect_filled(
                    Rect::from_center_size(y_2d, Vec2::splat(10.0)),
                    1.0,
                    COLOR_AXIS_Y,
                );
            }
        }

        if let Some(z_2d) = z_pt {
            painter.line_segment([origin_2d, z_2d], Stroke::new(3.0, COLOR_AXIS_Z));
            if is_translating {
                painter.circle_filled(z_2d, 6.0, COLOR_AXIS_Z);
            } else if is_scaling {
                painter.rect_filled(
                    Rect::from_center_size(z_2d, Vec2::splat(10.0)),
                    1.0,
                    COLOR_AXIS_Z,
                );
            }
        }
    }

    // Check handle dragging with primary mouse button
    if response.dragged_by(PointerButton::Primary) {
        let delta = response.drag_delta();
        if delta.length_sq() > 0.0 {
            let pointer_pos = response.hover_pos().unwrap_or(origin_2d);

            let dist_x = x_pt.map_or(f32::MAX, |p| p.distance(pointer_pos));
            let dist_y = y_pt.map_or(f32::MAX, |p| p.distance(pointer_pos));
            let dist_z = z_pt.map_or(f32::MAX, |p| p.distance(pointer_pos));

            let chosen_axis = if dist_x <= dist_y && dist_x <= dist_z {
                GizmoAxis::X
            } else if dist_y <= dist_z {
                GizmoAxis::Y
            } else {
                GizmoAxis::Z
            };

            let step = (delta.x - delta.y) * 0.035;

            if is_translating {
                let mut new_pos = pos;
                match chosen_axis {
                    GizmoAxis::X => new_pos.x += delta.x * 0.04,
                    GizmoAxis::Y => new_pos.y -= delta.y * 0.04,
                    GizmoAxis::Z => new_pos.z += (delta.x + delta.y) * 0.04,
                    GizmoAxis::None => {}
                }

                if app.snap_enabled {
                    let snap = app.snap_step_translate;
                    new_pos.x = (new_pos.x / snap).round() * snap;
                    new_pos.y = (new_pos.y / snap).round() * snap;
                    new_pos.z = (new_pos.z / snap).round() * snap;
                }

                let cmd = EditorCommand::SetProperty {
                    node_id,
                    key: "position".into(),
                    old_value: Some(IrValue::Vec3([pos.x, pos.y, pos.z])),
                    new_value: Some(IrValue::Vec3([new_pos.x, new_pos.y, new_pos.z])),
                };
                app.execute_command(cmd);
            } else if is_rotating {
                let mut new_rot = rot;
                let angle_delta = (delta.x - delta.y) * 0.02;
                match chosen_axis {
                    GizmoAxis::X => new_rot.x += angle_delta,
                    GizmoAxis::Y => new_rot.y += angle_delta,
                    GizmoAxis::Z => new_rot.z += angle_delta,
                    GizmoAxis::None => {}
                }

                if app.snap_enabled {
                    let snap_rad = app.snap_step_rotate_deg.to_radians();
                    new_rot.x = (new_rot.x / snap_rad).round() * snap_rad;
                    new_rot.y = (new_rot.y / snap_rad).round() * snap_rad;
                    new_rot.z = (new_rot.z / snap_rad).round() * snap_rad;
                }

                let cmd = EditorCommand::SetProperty {
                    node_id,
                    key: "rotation".into(),
                    old_value: Some(IrValue::Vec3([rot.x, rot.y, rot.z])),
                    new_value: Some(IrValue::Vec3([new_rot.x, new_rot.y, new_rot.z])),
                };
                app.execute_command(cmd);
            } else if is_scaling {
                let mut new_scale = scale;
                match chosen_axis {
                    GizmoAxis::X => new_scale.x = (new_scale.x + step).max(0.1),
                    GizmoAxis::Y => new_scale.y = (new_scale.y + step).max(0.1),
                    GizmoAxis::Z => new_scale.z = (new_scale.z + step).max(0.1),
                    GizmoAxis::None => {}
                }

                let cmd = EditorCommand::SetProperty {
                    node_id,
                    key: "scale".into(),
                    old_value: Some(IrValue::Vec3([scale.x, scale.y, scale.z])),
                    new_value: Some(IrValue::Vec3([new_scale.x, new_scale.y, new_scale.z])),
                };
                app.execute_command(cmd);
            }
        }
    }
}

fn draw_rotation_ring(
    painter: &egui::Painter,
    camera: &crate::camera::Camera3D,
    rect: Rect,
    center: Vec3,
    radius: f32,
    axis: GizmoAxis,
    color: Color32,
) {
    let segments = 24;
    let step = std::f32::consts::TAU / segments as f32;
    let mut prev_pt: Option<Pos2> = None;

    for i in 0..=segments {
        let angle = i as f32 * step;
        let pt = match axis {
            GizmoAxis::X => center + Vec3::new(0.0, angle.cos() * radius, angle.sin() * radius),
            GizmoAxis::Y => center + Vec3::new(angle.cos() * radius, 0.0, angle.sin() * radius),
            GizmoAxis::Z => center + Vec3::new(angle.cos() * radius, angle.sin() * radius, 0.0),
            GizmoAxis::None => center,
        };

        if let Some(screen_pt) = camera.project(pt, rect) {
            if let Some(prev) = prev_pt {
                painter.line_segment([prev, screen_pt], Stroke::new(2.5, color));
            }
            prev_pt = Some(screen_pt);
        } else {
            prev_pt = None;
        }
    }
}

fn orientation_rect(rect: Rect) -> Rect {
    Rect::from_min_size(
        Pos2::new(rect.max.x - 94.0, rect.min.y + 14.0),
        Vec2::splat(80.0),
    )
}

fn draw_orientation_gizmo(
    painter: &egui::Painter,
    rect: Rect,
    camera: &mut crate::camera::Camera3D,
    response: &egui::Response,
) {
    let gizmo_rect = orientation_rect(rect);
    painter.rect_filled(
        gizmo_rect,
        6.0,
        Color32::from_rgba_unmultiplied(22, 25, 32, 210),
    );
    painter.rect_stroke(
        gizmo_rect,
        6.0,
        Stroke::new(1.0, COLOR_BORDER),
        egui::StrokeKind::Inside,
    );

    let center = gizmo_rect.center();
    let arm_len = 26.0;

    let cam_fwd = camera.forward();
    let cam_right = camera.right();
    let cam_up = camera.up();

    let axes = [
        (Vec3::X, "X", COLOR_AXIS_X, 0.0, 0.0),
        (
            -Vec3::X,
            "-X",
            Color32::from_rgb(180, 70, 70),
            std::f32::consts::PI,
            0.0,
        ),
        (Vec3::Y, "Y", COLOR_AXIS_Y, 0.0, 1.45),
        (-Vec3::Y, "-Y", Color32::from_rgb(70, 180, 70), 0.0, -1.45),
        (Vec3::Z, "Z", COLOR_AXIS_Z, std::f32::consts::FRAC_PI_2, 0.0),
        (
            -Vec3::Z,
            "-Z",
            Color32::from_rgb(70, 70, 180),
            -std::f32::consts::FRAC_PI_2,
            0.0,
        ),
    ];

    let mouse_pos = response.hover_pos();
    let clicked = response.clicked_by(PointerButton::Primary);

    for (dir, label, color, yaw, pitch) in axes {
        let sx = dir.dot(cam_right) * arm_len;
        let sy = -dir.dot(cam_up) * arm_len;
        let depth = dir.dot(cam_fwd);

        let pt = center + Vec2::new(sx, sy);
        let alpha = if depth > 0.0 { 255 } else { 120 };
        let draw_color = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha);

        painter.line_segment([center, pt], Stroke::new(2.0, draw_color));
        let handle_rect = Rect::from_center_size(pt, Vec2::splat(14.0));
        painter.circle_filled(pt, 6.0, draw_color);

        if let Some(mp) = mouse_pos
            && handle_rect.contains(mp)
            && clicked
        {
            camera.align_cardinal(yaw, pitch);
        }

        if depth >= -0.2 {
            painter.text(
                pt,
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(9.0),
                Color32::WHITE,
            );
        }
    }
}

fn draw_hud_overlay(painter: &egui::Painter, rect: Rect, app: &ForeplayEditorApp) {
    let hud_rect = Rect::from_min_size(rect.min + Vec2::new(12.0, 12.0), Vec2::new(280.0, 116.0));
    painter.rect_filled(
        hud_rect,
        4.0,
        Color32::from_rgba_unmultiplied(26, 29, 36, 220),
    );
    painter.rect_stroke(
        hud_rect,
        4.0,
        Stroke::new(1.0, COLOR_BORDER),
        egui::StrokeKind::Inside,
    );

    let entity_count = app.session.tree.ir_to_entity.len();
    let tick_count = app.session.tree.tick_count;
    let pie_status = if app.play_in_editor_running {
        if app.play_in_editor_paused {
            "[PAUSED]"
        } else {
            "[PLAYING]"
        }
    } else {
        "[STOPPED]"
    };

    let text_x = hud_rect.min.x + 8.0;
    let mut text_y = hud_rect.min.y + 8.0;

    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("Foreplay 3D Viewport | FPS: {:.1}", app.fps),
        FontId::proportional(12.0),
        COLOR_ACCENT_BLUE,
    );
    text_y += 18.0;

    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("Entities: {entity_count} | World Ticks: {tick_count}"),
        FontId::proportional(11.0),
        COLOR_TEXT_NORMAL,
    );
    text_y += 16.0;

    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("Workspace: {:?} | PIE: {pie_status}", app.active_workspace),
        FontId::proportional(11.0),
        if app.play_in_editor_running {
            COLOR_SUCCESS_GREEN
        } else {
            COLOR_TEXT_MUTED
        },
    );
    text_y += 16.0;

    let snap_str = if app.snap_enabled { "ON" } else { "OFF" };
    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!(
            "Mode: {:?} | Snap: {snap_str} | View: {:?}",
            app.gizmo_mode, app.view_mode_3d
        ),
        FontId::proportional(10.0),
        COLOR_WARN_YELLOW,
    );
    text_y += 16.0;

    let adapter_summary = app.adapter_summary();
    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("GPU: {adapter_summary}"),
        FontId::proportional(9.5),
        COLOR_TEXT_MUTED,
    );
    text_y += 14.0;

    let bridge_status = if app.is_zero_copy_viewport_active() {
        "ZeroCopyBridge: Hardware wgpu RGBA8 ✓"
    } else {
        "ZeroCopyBridge: Painter Fallback"
    };
    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        bridge_status,
        FontId::proportional(9.0),
        COLOR_SUCCESS_GREEN,
    );
}

fn get_vec3_prop(node: &foreplay_ir::IrNode, key: &str) -> Option<Vec3> {
    match node.properties.get(key) {
        Some(IrValue::Vec3(v)) => Some(Vec3::new(v[0], v[1], v[2])),
        _ => None,
    }
}

fn draw_pbr_agx_viewport(app: &mut ForeplayEditorApp, painter: &egui::Painter, rect: Rect) {
    let forward = app.camera_3d.forward();
    let rot = bevy_math::Quat::from_rotation_arc(Vec3::NEG_Z, forward);
    let cam = foreplay_render::PerspectiveCamera3D {
        position: app.camera_3d.eye(),
        rotation: rot,
        fov_y_radians: app.camera_3d.fov_y,
        aspect_ratio: (rect.width() / rect.height().max(1.0)).clamp(0.1, 10.0),
        near: 0.1,
        far: 1000.0,
    };

    let pbr_w = 160u32;
    let pbr_h = 100u32;

    let rgba_buffer = if let Some(dev) = &mut app.render_device {
        let mut draw_items = Vec::new();
        for node in app.session.tree.active_scene.nodes.values() {
            if app.worldcraft.shell == crate::worldcraft::WorkspaceShell::Worldcraft
                && !visible_3d(node)
            {
                continue;
            }
            let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
            let scale = get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE);
            let color = if let Some(IrValue::Color(c)) = node.properties.get("color") {
                [c[0], c[1], c[2], c[3]]
            } else {
                [0.37, 0.51, 1.0, 1.0]
            };
            let model_matrix = bevy_math::Mat4::from_scale_rotation_translation(
                scale,
                bevy_math::Quat::IDENTITY,
                pos,
            );
            let item =
                foreplay_render::HardwareDrawItem3D::new_cube(1.0, model_matrix, color, 0.35, 0.0);
            draw_items.push(item);
        }
        let sun = foreplay_render::HardwareLight3D {
            light_type: foreplay_render::HardwareLightType::Directional,
            direction: [-0.5, -1.0, -0.5],
            position: [0.0, 20.0, 0.0],
            color: [1.0, 0.95, 0.85],
            energy: 3.5,
            range: 500.0,
            cast_shadows: true,
        };
        match dev.render_scene_offscreen_rgba(pbr_w, pbr_h, &cam, &draw_items, &[sun], &[]) {
            Ok(output) => output.rgba8,
            Err(_) => {
                let params = foreplay_render::pbr_gi::PbrViewportParams {
                    width: pbr_w,
                    height: pbr_h,
                    camera: &cam,
                    meshes: &[],
                    sun_dir: Vec3::new(-0.5, -1.0, -0.5).normalize_or_zero(),
                    sun_color: [1.0, 0.95, 0.85],
                    sun_intensity: 3.5,
                    sky_color: [0.05, 0.06, 0.08],
                    voxel_gi: None,
                    radiance_cascade: None,
                    selected_mesh_index: None,
                    outline_color: [255, 140, 0, 255],
                    outline_width: 2,
                    enable_shadows: true,
                };
                foreplay_render::pbr_gi::render_shaded_pbr_viewport_rgba8(&params)
            }
        }
    } else {
        vec![0u8; (pbr_w * pbr_h * 4) as usize]
    };

    let color_img =
        egui::ColorImage::from_rgba_unmultiplied([pbr_w as usize, pbr_h as usize], &rgba_buffer);
    let tex =
        painter
            .ctx()
            .load_texture("viewport_pbr_agx", color_img, egui::TextureOptions::LINEAR);
    painter.image(
        tex.id(),
        rect,
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
}
