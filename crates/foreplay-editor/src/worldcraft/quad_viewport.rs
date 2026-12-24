//! Quad Orthographic Viewports, Camera Bookmarks & Actor Pilot Banner (`worldcraft/quad_viewport.rs`).
//!
//! Provides UE5-grade spatial navigation inside the SexOS Dark Borderless Glass Worldcraft shell:
//! - 9-slot persistent viewport camera bookmarks (`save_camera_bookmark`, `recall_camera_bookmark`)
//! - 4-way split Quad Viewport (`Perspective`, `Top • XZ`, `Front • XY`, `Side • ZY`) with
//!   1m blueprint grids, ground horizon lines, click-to-select scene nodes, and subtle 1px dividers
//! - Floating borderless Actor Pilot banner (`render_pilot_banner`) for 1-click pilot ejection

use super::{
    icon,
    symbolic_widgets::{control_text, named},
};
use bevy_math::Vec3;
use egui::{
    Align2, Area, Color32, CornerRadius, FontId, Id, Order, Pos2, Rect, RichText, Sense, Stroke,
    Ui, UiBuilder, Vec2,
};
use foreplay_ir::{IrNode, IrValue, NodeId};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_GOLD_POLYAMOUR, CHROMA_MINT_UI,
    COLOR_AXIS_X, COLOR_AXIS_Y, COLOR_AXIS_Z, SEXOS_GLASS_BG, STUDIO_OBSIDIAN_TEXT_MUTED,
    STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::CameraBookmark;
use crate::worldcraft::symbolic_widgets::sexos_pill_frame;

/// Subtle 1px divider color between Quad Viewport panes.
const QUAD_DIVIDER_COLOR: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 18);
/// Deep obsidian blueprint backdrop for orthographic panes.
const ORTHO_BG_OBSIDIAN: Color32 = Color32::from_rgb(0x09, 0x0c, 0x12);

/// Saves the current 3D viewport camera (`yaw`, `pitch`, `distance`, `target`) into bookmark `slot` (`0..9`).
pub fn save_camera_bookmark(app: &mut ForeplayEditorApp, slot: usize) {
    if slot >= app.worldcraft.camera_bookmarks.len() {
        return;
    }
    let cam = app.camera_3d;
    app.worldcraft.camera_bookmarks[slot] = Some(CameraBookmark {
        yaw: cam.yaw,
        pitch: cam.pitch,
        distance: cam.distance,
        target: [cam.target.x, cam.target.y, cam.target.z],
    });
    app.log(
        LogLevel::Info,
        format!(
            "Saved camera bookmark {} (yaw {:.2}, pitch {:.2}, dist {:.1}m)",
            slot + 1,
            cam.yaw,
            cam.pitch,
            cam.distance
        ),
    );
}

/// Restores the 3D viewport camera from bookmark `slot` (`0..9`). Returns `true` if a bookmark existed.
pub fn recall_camera_bookmark(app: &mut ForeplayEditorApp, slot: usize) -> bool {
    let Some(Some(bm)) = app.worldcraft.camera_bookmarks.get(slot).copied() else {
        return false;
    };
    app.camera_3d.yaw = bm.yaw;
    app.camera_3d.pitch = bm.pitch;
    app.camera_3d.distance = bm.distance;
    app.camera_3d.target = Vec3::new(bm.target[0], bm.target[1], bm.target[2]);
    app.log(
        LogLevel::Info,
        format!(
            "Recalled camera bookmark {} (dist {:.1}m)",
            slot + 1,
            bm.distance
        ),
    );
    true
}

/// Orthographic projection plane for the 3 blueprint quadrants.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OrthoPlane {
    /// Top-down plan view (`+X` right, `+Z` down).
    TopXZ,
    /// Front elevation (`+X` right, `+Y` up).
    FrontXY,
    /// Side elevation (`+Z` right, `+Y` up).
    SideZY,
}

impl OrthoPlane {
    fn id_tag(self) -> &'static str {
        match self {
            Self::TopXZ => "top_xz",
            Self::FrontXY => "front_xy",
            Self::SideZY => "side_zy",
        }
    }

    fn pill_label(self, symbolic: bool) -> &'static str {
        if symbolic {
            return match self {
                Self::TopXZ => "XZ",
                Self::FrontXY => "XY",
                Self::SideZY => "ZY",
            };
        }
        match self {
            Self::TopXZ => "Top • XZ",
            Self::FrontXY => "Front • XY",
            Self::SideZY => "Side • ZY",
        }
    }

    fn has_ground_horizon(self) -> bool {
        matches!(self, Self::FrontXY | Self::SideZY)
    }

    /// Projects a 3D world point onto 2D plane coordinates `(u, v)` in meters.
    fn project_uv(self, pos: Vec3) -> (f32, f32) {
        match self {
            Self::TopXZ => (pos.x, pos.z),
            Self::FrontXY => (pos.x, pos.y),
            Self::SideZY => (pos.z, pos.y),
        }
    }

    /// Returns half-extents `(half_u, half_v)` in meters from a node's 3D scale.
    fn half_extents(self, scale: Vec3) -> (f32, f32) {
        match self {
            Self::TopXZ => (scale.x * 0.5, scale.z * 0.5),
            Self::FrontXY => (scale.x * 0.5, scale.y * 0.5),
            Self::SideZY => (scale.z * 0.5, scale.y * 0.5),
        }
    }

    /// Maps `(u, v)` in meters to screen pixels within `rect`, centered on `origin_uv`.
    fn uv_to_screen(self, u: f32, v: f32, origin_uv: (f32, f32), ppm: f32, rect: Rect) -> Pos2 {
        let sx = rect.center().x + (u - origin_uv.0) * ppm;
        let sy = match self {
            // Top-down XZ: +Z goes downward on screen
            Self::TopXZ => rect.center().y + (v - origin_uv.1) * ppm,
            // Elevation views: +Y goes upward on screen
            Self::FrontXY | Self::SideZY => rect.center().y - (v - origin_uv.1) * ppm,
        };
        Pos2::new(sx, sy)
    }
}

/// Extracts world position from an `IrNode`.
fn node_world_pos(node: &IrNode) -> Vec3 {
    match node.properties.get("position") {
        Some(IrValue::Vec3([x, y, z])) => Vec3::new(*x, *y, *z),
        Some(IrValue::Vec2([x, y])) => Vec3::new(*x * 0.05, 0.5, *y * 0.05),
        _ => Vec3::ZERO,
    }
}

/// Extracts positive world scale from an `IrNode`.
fn node_world_scale(node: &IrNode) -> Vec3 {
    match node.properties.get("scale") {
        Some(IrValue::Vec3([x, y, z])) => {
            Vec3::new(x.abs().max(0.4), y.abs().max(0.4), z.abs().max(0.4))
        }
        Some(IrValue::Vec2([x, y])) => Vec3::new(x.abs().max(0.4), 1.0, y.abs().max(0.4)),
        _ => Vec3::ONE,
    }
}

/// Semantic accent color for an unselected node marker in orthographic views.
fn node_class_accent(class_name: &str) -> Color32 {
    let lower = class_name.to_ascii_lowercase();
    if lower.contains("light") {
        CHROMA_GOLD_POLYAMOUR
    } else if lower.contains("camera") {
        CHROMA_AMBER_AUDIO
    } else if lower.contains("character") || lower.contains("player") || lower.contains("npc") {
        CHROMA_MINT_UI
    } else {
        CHROMA_CORAL_3D
    }
}

/// Draws a tiny borderless dark-glass projection pill and `1m` scale bar in the top-left of `rect`.
fn draw_quadrant_badge(
    painter: &egui::Painter,
    rect: Rect,
    label: &str,
    accent: Color32,
    pixels_per_meter: f32,
) {
    let font = FontId::proportional(11.0);
    let galley = painter.layout_no_wrap(label.to_string(), font, STUDIO_OBSIDIAN_TEXT_NORMAL);
    let pad = Vec2::new(8.0, 4.0);
    let dot_space = 10.0;
    let bar_px = pixels_per_meter.clamp(12.0, 42.0);
    let scale_galley = painter.layout_no_wrap(
        "1m".to_string(),
        FontId::monospace(10.0),
        STUDIO_OBSIDIAN_TEXT_MUTED,
    );

    let total_w =
        pad.x * 2.0 + dot_space + galley.size().x + 12.0 + bar_px + 5.0 + scale_galley.size().x;
    let total_h = (galley.size().y + pad.y * 2.0).max(22.0);
    // Each badge sits near the central dividers, clear of the side rails and top controls.
    let pill_origin = rect.min + Vec2::splat(8.0);
    let pill_rect = Rect::from_min_size(pill_origin, Vec2::new(total_w, total_h));

    painter.rect_filled(pill_rect, CornerRadius::same(10), SEXOS_GLASS_BG);

    // Accent micro-dot
    let dot_center = Pos2::new(pill_rect.left() + pad.x + 3.0, pill_rect.center().y);
    painter.circle_filled(dot_center, 2.5, accent);

    // Projection label
    let text_pos = Pos2::new(
        pill_rect.left() + pad.x + dot_space,
        pill_rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, STUDIO_OBSIDIAN_TEXT_NORMAL);

    // 1m blueprint scale bar
    let bar_start_x = pill_rect.right() - pad.x - scale_galley.size().x - 5.0 - bar_px;
    let bar_y = pill_rect.center().y + 2.0;
    let bar_stroke = Stroke::new(1.5, CHROMA_CYAN_2D);
    painter.line_segment(
        [
            Pos2::new(bar_start_x, bar_y),
            Pos2::new(bar_start_x + bar_px, bar_y),
        ],
        bar_stroke,
    );
    painter.line_segment(
        [
            Pos2::new(bar_start_x, bar_y - 3.0),
            Pos2::new(bar_start_x, bar_y + 1.5),
        ],
        bar_stroke,
    );
    painter.line_segment(
        [
            Pos2::new(bar_start_x + bar_px, bar_y - 3.0),
            Pos2::new(bar_start_x + bar_px, bar_y + 1.5),
        ],
        bar_stroke,
    );

    // "1m" label
    let scale_pos = Pos2::new(
        bar_start_x + bar_px + 5.0,
        pill_rect.center().y - scale_galley.size().y * 0.5,
    );
    painter.galley(scale_pos, scale_galley, STUDIO_OBSIDIAN_TEXT_MUTED);
}

/// Renders one orthographic blueprint quadrant (`Top • XZ`, `Front • XY`, or `Side • ZY`).
fn render_ortho_quadrant(app: &mut ForeplayEditorApp, ui: &mut Ui, rect: Rect, plane: OrthoPlane) {
    let response = ui.interact(
        rect,
        ui.id().with(("worldcraft_quad_ortho", plane.id_tag())),
        Sense::click(),
    );

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::ZERO, ORTHO_BG_OBSIDIAN);

    let ppm = (22.0_f32 * (18.0 / app.camera_3d.distance.max(2.0))).clamp(8.0, 56.0);
    let origin_uv = plane.project_uv(app.camera_3d.target);

    // 1. Blueprint 1m / 5m grid
    let minor_color = Color32::from_rgba_unmultiplied(120, 155, 195, 20);
    let major_color = Color32::from_rgba_unmultiplied(130, 180, 230, 42);

    let half_w_m = (rect.width() * 0.5 / ppm).ceil() as i32 + 1;
    let half_h_m = (rect.height() * 0.5 / ppm).ceil() as i32 + 1;
    let center_u = origin_uv.0.round() as i32;
    let center_v = origin_uv.1.round() as i32;

    for du in -half_w_m..=half_w_m {
        let u_val = (center_u + du) as f32;
        let x = plane
            .uv_to_screen(u_val, origin_uv.1, origin_uv, ppm, rect)
            .x;
        if x < rect.left() || x > rect.right() {
            continue;
        }
        let is_major = (center_u + du) % 5 == 0;
        painter.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            Stroke::new(1.0, if is_major { major_color } else { minor_color }),
        );
    }

    for dv in -half_h_m..=half_h_m {
        let v_val = (center_v + dv) as f32;
        let y = plane
            .uv_to_screen(origin_uv.0, v_val, origin_uv, ppm, rect)
            .y;
        if y < rect.top() || y > rect.bottom() {
            continue;
        }
        let is_major = (center_v + dv) % 5 == 0;
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.0, if is_major { major_color } else { minor_color }),
        );
    }

    // 2. Origin axes & ground horizon line (for Front/Side elevations)
    let origin_screen = plane.uv_to_screen(0.0, 0.0, origin_uv, ppm, rect);
    let (h_axis_color, v_axis_color) = match plane {
        OrthoPlane::TopXZ => (COLOR_AXIS_X, COLOR_AXIS_Z),
        OrthoPlane::FrontXY => (COLOR_AXIS_X, COLOR_AXIS_Y),
        OrthoPlane::SideZY => (COLOR_AXIS_Z, COLOR_AXIS_Y),
    };

    if origin_screen.x >= rect.left() && origin_screen.x <= rect.right() {
        painter.line_segment(
            [
                Pos2::new(origin_screen.x, rect.top()),
                Pos2::new(origin_screen.x, rect.bottom()),
            ],
            Stroke::new(
                1.2,
                Color32::from_rgba_unmultiplied(
                    v_axis_color.r(),
                    v_axis_color.g(),
                    v_axis_color.b(),
                    110,
                ),
            ),
        );
    }

    if origin_screen.y >= rect.top() && origin_screen.y <= rect.bottom() {
        let horizon_stroke = if plane.has_ground_horizon() {
            Stroke::new(
                1.6,
                Color32::from_rgba_unmultiplied(
                    CHROMA_MINT_UI.r(),
                    CHROMA_MINT_UI.g(),
                    CHROMA_MINT_UI.b(),
                    145,
                ),
            )
        } else {
            Stroke::new(
                1.2,
                Color32::from_rgba_unmultiplied(
                    h_axis_color.r(),
                    h_axis_color.g(),
                    h_axis_color.b(),
                    110,
                ),
            )
        };
        painter.line_segment(
            [
                Pos2::new(rect.left(), origin_screen.y),
                Pos2::new(rect.right(), origin_screen.y),
            ],
            horizon_stroke,
        );
        if plane.has_ground_horizon() {
            painter.text(
                Pos2::new(rect.right() - 8.0, origin_screen.y - 4.0),
                Align2::RIGHT_BOTTOM,
                "GROUND Y=0",
                FontId::monospace(9.5),
                Color32::from_rgba_unmultiplied(
                    CHROMA_MINT_UI.r(),
                    CHROMA_MINT_UI.g(),
                    CHROMA_MINT_UI.b(),
                    165,
                ),
            );
        }
    }

    // 3. Plot all scene nodes + click-to-select hit testing
    let click_pos = if response.clicked() {
        response.interact_pointer_pos()
    } else {
        None
    };
    let hover_pos = response.hover_pos();

    let mut picked_node: Option<(NodeId, f32)> = None;

    for (&node_id, node) in &app.session.tree.active_scene.nodes {
        if matches!(node.properties.get("visible"), Some(IrValue::Bool(false)))
            || matches!(node.properties.get("position"), Some(IrValue::Vec2(_)))
        {
            continue;
        }
        let pos = node_world_pos(node);
        let scale = node_world_scale(node);
        let (u, v) = plane.project_uv(pos);
        let (hu, hv) = plane.half_extents(scale);

        let center = plane.uv_to_screen(u, v, origin_uv, ppm, rect);
        let box_w = (hu * 2.0 * ppm).max(12.0);
        let box_h = (hv * 2.0 * ppm).max(12.0);
        let node_rect = Rect::from_center_size(center, Vec2::new(box_w, box_h));

        if !rect.intersects(node_rect) {
            continue;
        }

        let is_selected = app.selected_node == Some(node_id);
        let is_hovered = hover_pos.is_some_and(|p| node_rect.expand(4.0).contains(p));
        let accent = if is_selected {
            CHROMA_CYAN_2D
        } else {
            node_class_accent(&node.class_name)
        };

        let fill_alpha = if is_selected {
            58
        } else if is_hovered {
            42
        } else {
            24
        };
        painter.rect_filled(
            node_rect,
            CornerRadius::same(3),
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), fill_alpha),
        );
        painter.rect_stroke(
            node_rect,
            CornerRadius::same(3),
            Stroke::new(if is_selected { 1.8 } else { 1.0 }, accent),
            egui::StrokeKind::Inside,
        );
        painter.circle_filled(center, if is_selected { 3.2 } else { 2.2 }, accent);

        if is_selected || is_hovered || app.worldcraft.all_object_labels {
            painter.text(
                Pos2::new(node_rect.center().x, node_rect.top() - 3.0),
                Align2::CENTER_BOTTOM,
                &node.name,
                FontId::proportional(if is_selected { 11.0 } else { 9.5 }),
                if is_selected {
                    CHROMA_CYAN_2D
                } else {
                    STUDIO_OBSIDIAN_TEXT_MUTED
                },
            );
        }

        if let Some(cp) = click_pos {
            let hit_rect = node_rect.expand(5.0);
            if hit_rect.contains(cp) {
                let dist = cp.distance(center);
                if picked_node.is_none_or(|(_, best)| dist < best) {
                    picked_node = Some((node_id, dist));
                }
            }
        }
    }

    if let Some((hit_id, _)) = picked_node {
        super::select_or_pick(app, Some(hit_id));
    }

    // 4. Top-left projection pill + 1m scale bar
    let pill_accent = match plane {
        OrthoPlane::TopXZ => CHROMA_CYAN_2D,
        OrthoPlane::FrontXY => CHROMA_MINT_UI,
        OrthoPlane::SideZY => CHROMA_GOLD_POLYAMOUR,
    };
    draw_quadrant_badge(
        &painter,
        rect,
        plane.pill_label(app.worldcraft.symbolic),
        pill_accent,
        ppm,
    );
}

/// Renders the 4-way split Quad Viewport (`Perspective`, `Top • XZ`, `Front • XY`, `Side • ZY`).
pub fn render_quad_viewport(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: Rect) {
    if !viewport_rect.is_positive() {
        return;
    }
    let mid_x = viewport_rect.center().x;
    let mid_y = viewport_rect.center().y;

    let tl = Rect::from_min_max(viewport_rect.min, Pos2::new(mid_x, mid_y));
    let tr = Rect::from_min_max(
        Pos2::new(mid_x, viewport_rect.min.y),
        Pos2::new(viewport_rect.max.x, mid_y),
    );
    let bl = Rect::from_min_max(
        Pos2::new(viewport_rect.min.x, mid_y),
        Pos2::new(mid_x, viewport_rect.max.y),
    );
    let br = Rect::from_min_max(Pos2::new(mid_x, mid_y), viewport_rect.max);

    // Top-Left: Live 3D Perspective Viewport
    ui.scope_builder(UiBuilder::new().max_rect(tl), |ui| {
        ui.set_clip_rect(tl);
        crate::tabs::viewport_3d::show(app, ui);
    });
    let persp_ppm = (22.0_f32 * (18.0 / app.camera_3d.distance.max(2.0))).clamp(8.0, 56.0);
    draw_quadrant_badge(
        &ui.painter_at(tl),
        tl,
        if app.worldcraft.symbolic {
            icon("view")
        } else {
            "Perspective"
        },
        CHROMA_CORAL_3D,
        persp_ppm,
    );

    // Top-Right: Top — Orthographic XZ
    render_ortho_quadrant(app, ui, tr, OrthoPlane::TopXZ);

    // Bottom-Left: Front — Orthographic XY
    render_ortho_quadrant(app, ui, bl, OrthoPlane::FrontXY);

    // Bottom-Right: Side — Orthographic ZY
    render_ortho_quadrant(app, ui, br, OrthoPlane::SideZY);

    // Crisp 1px subtle dark dividers separating all 4 quadrants
    let divider_painter = ui.painter_at(viewport_rect);
    let divider_stroke = Stroke::new(1.0, QUAD_DIVIDER_COLOR);
    divider_painter.line_segment(
        [
            Pos2::new(mid_x, viewport_rect.top()),
            Pos2::new(mid_x, viewport_rect.bottom()),
        ],
        divider_stroke,
    );
    divider_painter.line_segment(
        [
            Pos2::new(viewport_rect.left(), mid_y),
            Pos2::new(viewport_rect.right(), mid_y),
        ],
        divider_stroke,
    );
}

/// Renders the floating borderless Actor Pilot banner when `app.worldcraft.pilot_actor` is active.
pub fn render_pilot_banner(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: Rect) {
    let Some(node_id) = app.worldcraft.pilot_actor else {
        return;
    };

    let node_name = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_id)
        .map(|n| n.name.clone())
        .unwrap_or_else(|| format!("Actor #{}", node_id.index));

    let mut eject_clicked = false;
    let banner_anchor = Pos2::new(viewport_rect.center().x, viewport_rect.top() + 56.0);

    Area::new(Id::new("worldcraft_pilot_banner"))
        .order(Order::Foreground)
        .movable(false)
        .pivot(Align2::CENTER_TOP)
        .fixed_pos(banner_anchor)
        .show(ui.ctx(), |ui| {
            sexos_pill_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    ui.label(
                        RichText::new(if app.worldcraft.symbolic {
                            format!("{} {node_name}", icon("video"))
                        } else {
                            format!("Piloting: {node_name}")
                        })
                        .strong()
                        .size(12.0)
                        .color(CHROMA_CYAN_2D),
                    );

                    let eject_btn = egui::Button::new(
                        control_text(app.worldcraft.symbolic, icon("log-out"), "Eject Pilot")
                            .strong()
                            .size(11.5)
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgba_unmultiplied(
                        CHROMA_CORAL_3D.r(),
                        CHROMA_CORAL_3D.g(),
                        CHROMA_CORAL_3D.b(),
                        185,
                    ))
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(10));

                    if named(
                        ui.add(eject_btn),
                        "Release piloted actor and return to free editor camera",
                    )
                    .clicked()
                    {
                        eject_clicked = true;
                    }
                });
            });
        });

    if eject_clicked {
        app.worldcraft.pilot_actor = None;
        app.log(
            LogLevel::Info,
            format!("Ejected pilot camera from '{node_name}'"),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_bookmark_save_and_recall_roundtrip() {
        let mut app = ForeplayEditorApp::new("BookmarkTest");
        app.camera_3d.yaw = 1.25;
        app.camera_3d.pitch = -0.35;
        app.camera_3d.distance = 42.5;
        app.camera_3d.target = Vec3::new(3.0, 4.0, -5.0);

        save_camera_bookmark(&mut app, 2);
        assert!(app.worldcraft.camera_bookmarks[2].is_some());

        // Move camera elsewhere
        app.camera_3d.yaw = 0.0;
        app.camera_3d.pitch = 0.0;
        app.camera_3d.distance = 10.0;
        app.camera_3d.target = Vec3::ZERO;

        assert!(!recall_camera_bookmark(&mut app, 0));
        assert!(recall_camera_bookmark(&mut app, 2));
        assert!((app.camera_3d.yaw - 1.25).abs() < 1e-5);
        assert!((app.camera_3d.pitch - (-0.35)).abs() < 1e-5);
        assert!((app.camera_3d.distance - 42.5).abs() < 1e-5);
        assert_eq!(app.camera_3d.target, Vec3::new(3.0, 4.0, -5.0));
    }
}
