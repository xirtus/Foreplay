//! In-World 3D Glass Overlays, Viewport Lenses & Diegetic 3D Signal Wires (`worldcraft/diegetic_overlay.rs`).
//!
//! Renders non-blocking SexOS Dark Borderless Glass overlays directly over the
//! active 3D viewport via `ui.painter_at(viewport_rect)`:
//! 1. Selected Node diegetic cyan halo + floating borderless obsidian pill tag.
//! 2. Luminous 3D cubic-bezier signal / SmartObject wires with midpoint labels.
//! 3. Symbolic Viewport Lenses (Meshlets, Colliders, Nav Flow Lanes, Audio Radii, World Partition Grid).
//! 4. Spatial Agent target ring + Right-Click empty-viewport trigger.

use super::icon;
use bevy_math::Vec3;
use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, Ui, Vec2, epaint::CubicBezierShape,
};
use foreplay_ir::{IrNode, IrValue};

use crate::ForeplayEditorApp;
use crate::camera::Camera3D;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS, CHROMA_MAGENTA_AI,
    CHROMA_MINT_UI, SEXOS_GLASS_BG, STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Extracts a 3D world position from an `IrNode`'s `position` property.
fn node_world_pos(node: &IrNode) -> Vec3 {
    match node.properties.get("position") {
        Some(IrValue::Vec3([x, y, z])) => Vec3::new(*x, *y, *z),
        Some(IrValue::Vec2([x, y])) => Vec3::new(*x * 0.05, 0.5, *y * 0.05),
        _ => Vec3::ZERO,
    }
}

/// Extracts a 3D scale vector from an `IrNode`'s `scale` property.
fn node_world_scale(node: &IrNode) -> Vec3 {
    match node.properties.get("scale") {
        Some(IrValue::Vec3([x, y, z])) => {
            Vec3::new(x.abs().max(0.25), y.abs().max(0.25), z.abs().max(0.25))
        }
        Some(IrValue::Vec2([x, y])) => Vec3::new(x.abs().max(0.25), 1.0, y.abs().max(0.25)),
        _ => Vec3::ONE,
    }
}

/// Unprojects a 2D viewport screen coordinate onto the `y = 0.0` ground plane.
fn screen_to_ground_world(cam: &Camera3D, screen_pos: Pos2, rect: Rect) -> [f32; 3] {
    let width = rect.width().max(1.0);
    let height = rect.height().max(1.0);
    let aspect = (width / height).max(0.1);
    let tan_half_fov = (cam.fov_y * 0.5).tan();

    let norm_x = ((screen_pos.x - rect.center().x) / (width * 0.5)).clamp(-1.5, 1.5);
    let norm_y = ((rect.center().y - screen_pos.y) / (height * 0.5)).clamp(-1.5, 1.5);

    let ray_dir = (cam.forward()
        + cam.right() * (norm_x * tan_half_fov * aspect)
        + cam.up() * (norm_y * tan_half_fov))
        .normalize_or_zero();
    let eye = cam.eye();

    if ray_dir.y.abs() > 1e-4 {
        let t = -eye.y / ray_dir.y;
        if t > 0.1 && t < 160.0 {
            let hit = eye + ray_dir * t;
            return [hit.x, 0.0, hit.z];
        }
    }

    let fallback = eye + ray_dir * cam.distance.clamp(4.0, 24.0);
    [fallback.x, 0.0, fallback.z]
}

/// Evaluates a cubic bezier curve at parameter `t` in `[0.0, 1.0]`.
fn eval_cubic_bezier(p0: Pos2, p1: Pos2, p2: Pos2, p3: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    let tt = t * t;
    let uu = u * u;
    let uuu = uu * u;
    let ttt = tt * t;
    let x = uuu * p0.x + 3.0 * uu * t * p1.x + 3.0 * u * tt * p2.x + ttt * p3.x;
    let y = uuu * p0.y + 3.0 * uu * t * p1.y + 3.0 * u * tt * p2.y + ttt * p3.y;
    Pos2::new(x, y)
}

/// Draws a borderless smoked-obsidian glass pill centered at `center`.
fn draw_glass_pill(
    painter: &egui::Painter,
    center: Pos2,
    text: &str,
    text_color: Color32,
    font_size: f32,
) {
    let font = FontId::proportional(font_size);
    let galley = painter.layout_no_wrap(text.to_string(), font, text_color);
    let pad = Vec2::new(8.0, 4.0);
    let size = galley.size() + pad * 2.0;
    let rect = Rect::from_center_size(center, size);

    painter.rect_filled(rect, CornerRadius::same(10), SEXOS_GLASS_BG);
    painter.galley(rect.min + pad, galley, text_color);
}

/// Draws a tiny lens status pill at `top_left` and returns its width for horizontal stacking.
fn draw_lens_corner_pill(
    painter: &egui::Painter,
    top_left: Pos2,
    label: &str,
    accent: Color32,
) -> f32 {
    let font = FontId::proportional(if label.chars().count() == 1 {
        15.0
    } else {
        10.5
    });
    let galley = painter.layout_no_wrap(label.to_string(), font, accent);
    let pad = Vec2::new(8.0, 3.0);
    let size = galley.size() + pad * 2.0;
    let rect = Rect::from_min_size(top_left, size);
    painter.rect_filled(rect, CornerRadius::same(8), SEXOS_GLASS_BG);
    painter.galley(rect.min + pad, galley, accent);
    size.x + 6.0
}

/// Renders all non-blocking in-world 3D glass overlays, viewport lenses, 3D signal wires,
/// selected-node diegetic halo, spatial-agent target ring, and Right-Click viewport trigger.
pub fn render_diegetic_overlays(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: Rect) {
    let painter = ui.painter_at(viewport_rect);
    let cam = app.camera_3d;
    let lenses = app.worldcraft.lenses;
    let scene = &app.session.tree.active_scene;

    // -------------------------------------------------------------------------
    // 1. Viewport Lens Overlays
    // -------------------------------------------------------------------------
    // Keep lens indicators below the context ribbon, just above the tray.
    let symbolic = app.worldcraft.symbolic;
    let canvas = super::canvas_bounds(app, viewport_rect);
    let mut corner_x = canvas.left() + 2.0;
    let corner_y = canvas.bottom() - 36.0;
    let compact = symbolic || canvas.width() < 455.0;

    if lenses.world_partition_grid {
        let grid_color = Color32::from_rgba_unmultiplied(
            CHROMA_CYAN_2D.r(),
            CHROMA_CYAN_2D.g(),
            CHROMA_CYAN_2D.b(),
            42,
        );
        let grid_stroke = Stroke::new(1.0, grid_color);
        let extent = 24.0_f32;
        let step = 6.0_f32;
        let mut v = -extent;
        while v <= extent + 0.01 {
            if let (Some(a), Some(b)) = (
                cam.project(Vec3::new(v, 0.02, -extent), viewport_rect),
                cam.project(Vec3::new(v, 0.02, extent), viewport_rect),
            ) {
                painter.line_segment([a, b], grid_stroke);
            }
            if let (Some(a), Some(b)) = (
                cam.project(Vec3::new(-extent, 0.02, v), viewport_rect),
                cam.project(Vec3::new(extent, 0.02, v), viewport_rect),
            ) {
                painter.line_segment([a, b], grid_stroke);
            }
            v += step;
        }
        corner_x += draw_lens_corner_pill(
            &painter,
            Pos2::new(corner_x, corner_y),
            if compact {
                icon("grid-3x3")
            } else {
                "PARTITION GRID"
            },
            CHROMA_CYAN_2D,
        );
    }

    if lenses.nav_flow_lanes {
        let lane_cyan = Color32::from_rgba_unmultiplied(
            CHROMA_CYAN_2D.r(),
            CHROMA_CYAN_2D.g(),
            CHROMA_CYAN_2D.b(),
            95,
        );
        let lane_amber = Color32::from_rgba_unmultiplied(
            CHROMA_AMBER_AUDIO.r(),
            CHROMA_AMBER_AUDIO.g(),
            CHROMA_AMBER_AUDIO.b(),
            85,
        );
        // Ground-plane directional flow splines
        for (z_lane, color) in [(-4.0_f32, lane_cyan), (4.0_f32, lane_amber)] {
            let pts_world = [
                Vec3::new(-12.0, 0.08, z_lane),
                Vec3::new(-4.0, 0.08, z_lane + 1.2),
                Vec3::new(4.0, 0.08, z_lane - 1.2),
                Vec3::new(12.0, 0.08, z_lane),
            ];
            if let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                cam.project(pts_world[0], viewport_rect),
                cam.project(pts_world[1], viewport_rect),
                cam.project(pts_world[2], viewport_rect),
                cam.project(pts_world[3], viewport_rect),
            ) {
                painter.add(CubicBezierShape::from_points_stroke(
                    [p0, p1, p2, p3],
                    false,
                    Color32::TRANSPARENT,
                    Stroke::new(2.0, color),
                ));
                // Directional chevron arrows at t = 0.35 and t = 0.68
                for t in [0.35_f32, 0.68_f32] {
                    let mid = eval_cubic_bezier(p0, p1, p2, p3, t);
                    let ahead = eval_cubic_bezier(p0, p1, p2, p3, (t + 0.04).min(1.0));
                    let dir = (ahead - mid).normalized();
                    if dir.length_sq() > 0.01 {
                        let perp = Vec2::new(-dir.y, dir.x);
                        let tip = mid + dir * 7.0;
                        let left = mid - dir * 3.0 + perp * 4.5;
                        let right = mid - dir * 3.0 - perp * 4.5;
                        painter.line_segment([left, tip], Stroke::new(1.6, color));
                        painter.line_segment([right, tip], Stroke::new(1.6, color));
                    }
                }
            }
        }
    }

    if lenses.wire_meshlets {
        let meshlet_emerald = Color32::from_rgba_unmultiplied(
            CHROMA_EMERALD_THREEJS.r(),
            CHROMA_EMERALD_THREEJS.g(),
            CHROMA_EMERALD_THREEJS.b(),
            120,
        );
        let meshlet_cyan = Color32::from_rgba_unmultiplied(
            CHROMA_CYAN_2D.r(),
            CHROMA_CYAN_2D.g(),
            CHROMA_CYAN_2D.b(),
            95,
        );
        for (idx, node) in scene.nodes.values().enumerate() {
            let pos = node_world_pos(node);
            if let Some(screen) = cam.project(pos, viewport_rect) {
                let r = 14.0_f32;
                let color = if idx % 2 == 0 {
                    meshlet_emerald
                } else {
                    meshlet_cyan
                };
                let diamond = [
                    Pos2::new(screen.x, screen.y - r),
                    Pos2::new(screen.x + r, screen.y),
                    Pos2::new(screen.x, screen.y + r),
                    Pos2::new(screen.x - r, screen.y),
                ];
                painter.line_segment([diamond[0], diamond[1]], Stroke::new(1.1, color));
                painter.line_segment([diamond[1], diamond[2]], Stroke::new(1.1, color));
                painter.line_segment([diamond[2], diamond[3]], Stroke::new(1.1, color));
                painter.line_segment([diamond[3], diamond[0]], Stroke::new(1.1, color));
                painter.line_segment([diamond[0], diamond[2]], Stroke::new(0.8, color));
            }
        }
        corner_x += draw_lens_corner_pill(
            &painter,
            Pos2::new(corner_x, corner_y),
            if compact { icon("diamond") } else { "MESHLETS" },
            CHROMA_EMERALD_THREEJS,
        );
    }

    if lenses.colliders {
        let coral_stroke = Stroke::new(
            1.2,
            Color32::from_rgba_unmultiplied(
                CHROMA_CORAL_3D.r(),
                CHROMA_CORAL_3D.g(),
                CHROMA_CORAL_3D.b(),
                135,
            ),
        );
        let edges: [(usize, usize); 12] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for node in scene.nodes.values() {
            let center = node_world_pos(node);
            let half = node_world_scale(node) * 0.5;
            let corners = [
                center + Vec3::new(-half.x, -half.y, -half.z),
                center + Vec3::new(half.x, -half.y, -half.z),
                center + Vec3::new(half.x, -half.y, half.z),
                center + Vec3::new(-half.x, -half.y, half.z),
                center + Vec3::new(-half.x, half.y, -half.z),
                center + Vec3::new(half.x, half.y, -half.z),
                center + Vec3::new(half.x, half.y, half.z),
                center + Vec3::new(-half.x, half.y, half.z),
            ];
            let projected: [Option<Pos2>; 8] = corners.map(|c| cam.project(c, viewport_rect));
            for (a, b) in edges {
                if let (Some(pa), Some(pb)) = (projected[a], projected[b]) {
                    painter.line_segment([pa, pb], coral_stroke);
                }
            }
        }
        corner_x += draw_lens_corner_pill(
            &painter,
            Pos2::new(corner_x, corner_y),
            if compact { icon("shield") } else { "COLLIDERS" },
            CHROMA_CORAL_3D,
        );
    }

    if lenses.audio_radii {
        for node in scene.nodes.values() {
            let pos = node_world_pos(node);
            if let Some(screen) = cam.project(pos, viewport_rect) {
                for (radius, alpha) in [(18.0_f32, 110_u8), (34.0, 68), (52.0, 36)] {
                    let ring_color = Color32::from_rgba_unmultiplied(
                        CHROMA_AMBER_AUDIO.r(),
                        CHROMA_AMBER_AUDIO.g(),
                        CHROMA_AMBER_AUDIO.b(),
                        alpha,
                    );
                    painter.circle_stroke(screen, radius, Stroke::new(1.2, ring_color));
                }
            }
        }
        let _ = draw_lens_corner_pill(
            &painter,
            Pos2::new(corner_x, corner_y),
            if compact {
                icon("audio-lines")
            } else {
                "AUDIO RADII"
            },
            CHROMA_AMBER_AUDIO,
        );
    }

    // -------------------------------------------------------------------------
    // 2. Diegetic 3D Bezier Signal / SmartObject Wires
    // -------------------------------------------------------------------------
    if app.worldcraft.show_3d_wires {
        let glow_stroke = Stroke::new(
            5.0,
            Color32::from_rgba_unmultiplied(
                CHROMA_CYAN_2D.r(),
                CHROMA_CYAN_2D.g(),
                CHROMA_CYAN_2D.b(),
                48,
            ),
        );
        let wire_stroke = Stroke::new(
            2.0,
            Color32::from_rgba_unmultiplied(
                CHROMA_MINT_UI.r(),
                CHROMA_MINT_UI.g(),
                CHROMA_MINT_UI.b(),
                220,
            ),
        );

        for conn in &scene.connections {
            let (Some(from_node), Some(to_node)) = (
                scene.nodes.get(&conn.from_node),
                scene.nodes.get(&conn.to_node),
            ) else {
                continue;
            };
            if [from_node, to_node]
                .iter()
                .any(|node| matches!(node.properties.get("visible"), Some(IrValue::Bool(false))))
            {
                continue;
            }
            let (Some(p0), Some(p3)) = (
                cam.project(node_world_pos(from_node), viewport_rect),
                cam.project(node_world_pos(to_node), viewport_rect),
            ) else {
                continue;
            };

            let span = (p3 - p0).length().clamp(40.0, 260.0);
            let lift = (span * 0.28).clamp(24.0, 84.0);
            let p1 = Pos2::new(p0.x + (p3.x - p0.x) * 0.25, p0.y - lift);
            let p2 = Pos2::new(p0.x + (p3.x - p0.x) * 0.75, p3.y - lift);

            painter.add(CubicBezierShape::from_points_stroke(
                [p0, p1, p2, p3],
                false,
                Color32::TRANSPARENT,
                glow_stroke,
            ));
            painter.add(CubicBezierShape::from_points_stroke(
                [p0, p1, p2, p3],
                false,
                Color32::TRANSPARENT,
                wire_stroke,
            ));

            painter.circle_filled(p0, 3.5, CHROMA_CYAN_2D);
            painter.circle_filled(p3, 3.5, CHROMA_MINT_UI);

            let midpoint = eval_cubic_bezier(p0, p1, p2, p3, 0.5);
            // A signal is directional. Keep the user-defined signal name visible.
            let arrow = eval_cubic_bezier(p0, p1, p2, p3, 0.82);
            let tangent = arrow - eval_cubic_bezier(p0, p1, p2, p3, 0.78);
            if tangent.length_sq() > 0.01 {
                painter.arrow(
                    arrow - tangent.normalized() * 13.0,
                    tangent.normalized() * 13.0,
                    wire_stroke,
                );
            }
            let badge = format!("{} {}", icon("zap"), conn.signal_name);
            draw_glass_pill(&painter, midpoint, &badge, CHROMA_MINT_UI, 10.5);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Selected Node Diegetic Halo & Floating Tag
    // -------------------------------------------------------------------------
    if let Some(selected_id) = app.selected_node
        && let Some(node) = scene.nodes.get(&selected_id)
        && !matches!(node.properties.get("visible"), Some(IrValue::Bool(false)))
        && let Some(screen) = cam.project(node_world_pos(node), viewport_rect)
    {
        let outer_halo = Color32::from_rgba_unmultiplied(
            CHROMA_CYAN_2D.r(),
            CHROMA_CYAN_2D.g(),
            CHROMA_CYAN_2D.b(),
            60,
        );
        let inner_ring = Color32::from_rgba_unmultiplied(
            CHROMA_CYAN_2D.r(),
            CHROMA_CYAN_2D.g(),
            CHROMA_CYAN_2D.b(),
            220,
        );
        painter.circle_stroke(screen, 24.0, Stroke::new(4.0, outer_halo));
        painter.circle_stroke(screen, 16.0, Stroke::new(1.8, inner_ring));

        let primary_group = node
            .groups
            .first()
            .map(String::as_str)
            .unwrap_or(node.class_name.as_str());
        let tag = if symbolic {
            node.name.clone()
        } else {
            format!("{} • {}", node.name, primary_group)
        };
        // Leave clearance for the vertical transform handle and the wire label.
        let offset = if app.gizmo_mode == crate::camera::GizmoMode::Select {
            36.0
        } else {
            92.0
        };
        let tag_pos = Pos2::new(screen.x, (screen.y - offset).max(canvas.top() + 18.0));
        draw_glass_pill(&painter, tag_pos, &tag, STUDIO_OBSIDIAN_TEXT_NORMAL, 11.5);
    }

    // -------------------------------------------------------------------------
    // 4. Spatial Agent Target Ring
    // -------------------------------------------------------------------------
    if app.worldcraft.spatial_agent.open {
        let anchor = app.worldcraft.spatial_agent.screen_anchor;
        if viewport_rect.contains(anchor) {
            let outer_cyan = Color32::from_rgba_unmultiplied(
                CHROMA_CYAN_2D.r(),
                CHROMA_CYAN_2D.g(),
                CHROMA_CYAN_2D.b(),
                185,
            );
            let inner_magenta = Color32::from_rgba_unmultiplied(
                CHROMA_MAGENTA_AI.r(),
                CHROMA_MAGENTA_AI.g(),
                CHROMA_MAGENTA_AI.b(),
                220,
            );
            painter.circle_stroke(anchor, 16.0, Stroke::new(1.8, outer_cyan));
            painter.circle_stroke(anchor, 8.0, Stroke::new(1.4, inner_magenta));

            let cross = Stroke::new(1.2, outer_cyan);
            painter.line_segment(
                [
                    Pos2::new(anchor.x - 22.0, anchor.y),
                    Pos2::new(anchor.x - 10.0, anchor.y),
                ],
                cross,
            );
            painter.line_segment(
                [
                    Pos2::new(anchor.x + 10.0, anchor.y),
                    Pos2::new(anchor.x + 22.0, anchor.y),
                ],
                cross,
            );
            painter.line_segment(
                [
                    Pos2::new(anchor.x, anchor.y - 22.0),
                    Pos2::new(anchor.x, anchor.y - 10.0),
                ],
                cross,
            );
            painter.line_segment(
                [
                    Pos2::new(anchor.x, anchor.y + 10.0),
                    Pos2::new(anchor.x, anchor.y + 22.0),
                ],
                cross,
            );
            painter.text(
                Pos2::new(anchor.x, anchor.y + 24.0),
                Align2::CENTER_TOP,
                if symbolic { icon("target") } else { "Target" },
                FontId::proportional(9.5),
                CHROMA_CYAN_2D,
            );
        }
    }

    // -------------------------------------------------------------------------
    // 5. Right-Click Empty Viewport -> Open Spatial MCP Agent
    // -------------------------------------------------------------------------
    let right_click_pos = ui.input(|i| {
        if i.pointer.secondary_clicked() {
            i.pointer.interact_pos()
        } else {
            None
        }
    });
    if let Some(pos) = right_click_pos
        && viewport_rect.contains(pos)
    {
        let top_layer = ui.ctx().layer_id_at(pos);
        if top_layer.is_none() || top_layer == Some(ui.layer_id()) {
            let world_pos = screen_to_ground_world(&cam, pos, viewport_rect);
            crate::worldcraft::spatial_agent::open_at(app, pos, world_pos);
        }
    }
}
