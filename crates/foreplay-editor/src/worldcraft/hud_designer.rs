//! UMG / LGUI In-Game HUD & 3D Diegetic UI Canvas Designer (`foreplay-editor` Worldcraft Phase 2).
//!
//! Provides:
//! - `render_hud_canvas_overlay`: Live viewport preview of all visible `HudWidgetItem`s when
//!   `hud_designer_open || play_in_editor_running`, plus cyan anchor crosshair & dashed selection
//!   outline in design mode.
//! - `render_hud_designer_panel`: Borderless SexOS Dark Glass floating panel with quick `+ Widget`
//!   pills, widget hierarchy list, 3×3 visual 9-point anchor grid, scrubbable layout pills,
//!   Raycast/3D Diegetic toggles, and 1-click `Sync to Scene IR` via invertible `EditorCommand`s.

use super::{
    icon,
    symbolic_widgets::{control_text, named},
};
use std::collections::BTreeMap;

use egui::{
    Align2, Color32, CornerRadius, DragValue, FontId, Frame, Margin, Order, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, TextEdit, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};

use crate::ForeplayEditorApp;
use crate::tabs::console::LogLevel;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, COLOR_AXIS_X, COLOR_AXIS_Y,
    COLOR_AXIS_Z, COLOR_ERROR_RED, SEXOS_GLASS_ACTIVE, SEXOS_GLASS_BG, SEXOS_GLASS_CARD,
    SEXOS_GLASS_HOVER, SEXOS_GLASS_WHISPER, STUDIO_OBSIDIAN_TEXT_MUTED,
    STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::{HudAnchorPreset, HudWidgetItem};
use crate::worldcraft::symbolic_widgets::{
    scrubbable_value_pill, sexos_glass_frame, symbolic_lens_toggle, toggle_pill,
};

/// Computes the anchor point and screen-space rectangle of a `HudWidgetItem` inside `viewport_rect`.
fn compute_widget_rect(widget: &HudWidgetItem, viewport_rect: Rect) -> (Pos2, Rect) {
    let [nx, ny] = widget.anchor.normalized_pos();
    let anchor_pt = Pos2::new(
        viewport_rect.left() + nx * viewport_rect.width(),
        viewport_rect.top() + ny * viewport_rect.height(),
    );
    let w = widget.size[0].max(16.0);
    let h = widget.size[1].max(16.0);
    let min = Pos2::new(
        anchor_pt.x + widget.offset[0] - widget.pivot[0] * w,
        anchor_pt.y + widget.offset[1] - widget.pivot[1] * h,
    );
    (anchor_pt, Rect::from_min_size(min, Vec2::new(w, h)))
}

/// Draws a dashed rectangle outline using crisp line segments.
fn draw_dashed_rect(
    painter: &egui::Painter,
    rect: Rect,
    stroke: Stroke,
    dash_len: f32,
    gap_len: f32,
) {
    let corners = [
        rect.left_top(),
        rect.right_top(),
        rect.right_bottom(),
        rect.left_bottom(),
    ];
    let step = (dash_len + gap_len).max(1.0);
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        let delta = b - a;
        let len = delta.length();
        if len <= 0.5 {
            continue;
        }
        let dir = delta / len;
        let mut d = 0.0;
        while d < len {
            let seg_end = (d + dash_len).min(len);
            painter.line_segment([a + dir * d, a + dir * seg_end], stroke);
            d += step;
        }
    }
}

/// Accent color associated with a HUD widget kind.
fn kind_accent(kind: &str) -> Color32 {
    match kind {
        "HealthBar" => CHROMA_EMERALD_THREEJS,
        "Minimap" => CHROMA_CYAN_2D,
        "DiegeticPrompt" => CHROMA_GOLD_POLYAMOUR,
        "Crosshair" => CHROMA_CORAL_3D,
        "QuestTracker" => CHROMA_VIOLET_ANIM,
        "ComboCounter" => CHROMA_AMBER_AUDIO,
        _ => CHROMA_MINT_UI,
    }
}

/// Renders a live preview of all visible `app.worldcraft.hud_widgets` directly over `viewport_rect`
/// when `app.worldcraft.hud_designer_open || app.play_in_editor_running`.
pub fn render_hud_canvas_overlay(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    viewport_rect: egui::Rect,
) {
    if !app.worldcraft.hud_designer_open && !app.play_in_editor_running {
        return;
    }

    let painter = ui.painter_at(viewport_rect);
    let design_mode = app.worldcraft.hud_designer_open;
    let selected_id = app.worldcraft.selected_hud_widget;

    // Sort indices by depth_z ascending so higher Z widgets render cleanly on top.
    let mut order: Vec<usize> = (0..app.worldcraft.hud_widgets.len()).collect();
    order.sort_by_key(|&idx| app.worldcraft.hud_widgets[idx].depth_z);

    for idx in order {
        let widget = &app.worldcraft.hud_widgets[idx];
        if !widget.visible {
            continue;
        }

        let (anchor_pt, rect) = compute_widget_rect(widget, viewport_rect);

        // Draw styled game-HUD preview by kind
        match widget.kind.as_str() {
            "HealthBar" => draw_health_bar_preview(&painter, rect, widget),
            "Minimap" => draw_minimap_preview(&painter, rect, widget),
            "DiegeticPrompt" => draw_diegetic_prompt_preview(&painter, rect, widget),
            "Crosshair" => draw_crosshair_preview(&painter, rect, widget),
            "QuestTracker" => draw_quest_tracker_preview(&painter, rect, widget),
            "ComboCounter" => draw_combo_counter_preview(&painter, rect, widget),
            _ => draw_generic_widget_preview(&painter, rect, widget),
        }

        // Design-mode selection outline & cyan anchor crosshair
        if design_mode && selected_id == Some(widget.id) {
            let sel_rect = rect.expand(3.0);
            draw_dashed_rect(
                &painter,
                sel_rect,
                Stroke::new(1.5, CHROMA_CYAN_2D),
                6.0,
                4.0,
            );

            // Corner handle dots
            for pt in [
                sel_rect.left_top(),
                sel_rect.right_top(),
                sel_rect.right_bottom(),
                sel_rect.left_bottom(),
            ] {
                painter.circle_filled(pt, 3.0, CHROMA_CYAN_2D);
            }

            // Subtle tether line from anchor to widget pivot point
            let pivot_pt = Pos2::new(
                rect.left() + widget.pivot[0] * rect.width(),
                rect.top() + widget.pivot[1] * rect.height(),
            );
            painter.line_segment(
                [anchor_pt, pivot_pt],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 120)),
            );

            // Cyan anchor crosshair
            let cross = 7.0;
            painter.circle_filled(
                anchor_pt,
                5.0,
                Color32::from_rgba_unmultiplied(56, 189, 248, 42),
            );
            painter.line_segment(
                [
                    Pos2::new(anchor_pt.x - cross, anchor_pt.y),
                    Pos2::new(anchor_pt.x + cross, anchor_pt.y),
                ],
                Stroke::new(1.5, CHROMA_CYAN_2D),
            );
            painter.line_segment(
                [
                    Pos2::new(anchor_pt.x, anchor_pt.y - cross),
                    Pos2::new(anchor_pt.x, anchor_pt.y + cross),
                ],
                Stroke::new(1.5, CHROMA_CYAN_2D),
            );
            painter.circle_filled(anchor_pt, 2.2, Color32::WHITE);

            // Anchor & widget tag pill above selection
            let tag = format!("{} [{}]", widget.name, widget.anchor.short_label());
            painter.text(
                Pos2::new(sel_rect.left(), sel_rect.top() - 4.0),
                Align2::LEFT_BOTTOM,
                tag,
                FontId::monospace(10.0),
                CHROMA_CYAN_2D,
            );
        }
    }
}

fn draw_health_bar_preview(painter: &egui::Painter, rect: Rect, widget: &HudWidgetItem) {
    let radius = CornerRadius::same(8);
    painter.rect_filled(rect, radius, SEXOS_GLASS_BG);

    // Top specular whisper
    painter.line_segment(
        [
            Pos2::new(rect.left() + 6.0, rect.top() + 0.5),
            Pos2::new(rect.right() - 6.0, rect.top() + 0.5),
        ],
        Stroke::new(1.0, SEXOS_GLASS_WHISPER),
    );

    let pad = 4.0;
    let inner = rect.shrink(pad);
    let hp_h = (inner.height() * 0.62).max(6.0);
    let hp_bg = Rect::from_min_size(inner.min, Vec2::new(inner.width(), hp_h));
    painter.rect_filled(
        hp_bg,
        CornerRadius::same(4),
        Color32::from_rgb(0x16, 0x1c, 0x28),
    );

    // Glowing emerald-to-coral dual-tone fill (86% HP preview)
    let hp_fill_w = hp_bg.width() * 0.86;
    let hp_fill = Rect::from_min_size(hp_bg.min, Vec2::new(hp_fill_w, hp_bg.height()));
    painter.rect_filled(hp_fill, CornerRadius::same(4), CHROMA_EMERALD_THREEJS);
    // Coral reserve edge highlight
    let tip_w = (hp_bg.width() * 0.08).min(12.0);
    let tip_rect = Rect::from_min_size(
        Pos2::new((hp_fill.right() - tip_w).max(hp_fill.left()), hp_fill.top()),
        Vec2::new(tip_w, hp_fill.height()),
    );
    painter.rect_filled(
        tip_rect,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(
            CHROMA_CORAL_3D.r(),
            CHROMA_CORAL_3D.g(),
            CHROMA_CORAL_3D.b(),
            175,
        ),
    );

    // Stamina strip underneath
    let stam_top = hp_bg.bottom() + 2.5;
    let stam_h = (inner.bottom() - stam_top).max(2.5);
    let stam_bg = Rect::from_min_size(
        Pos2::new(inner.left(), stam_top),
        Vec2::new(inner.width(), stam_h),
    );
    painter.rect_filled(
        stam_bg,
        CornerRadius::same(2),
        Color32::from_rgb(0x14, 0x1a, 0x24),
    );
    let stam_fill = Rect::from_min_size(stam_bg.min, Vec2::new(stam_bg.width() * 0.72, stam_h));
    painter.rect_filled(stam_fill, CornerRadius::same(2), CHROMA_CYAN_2D);

    // "HP 100%" label
    let label = if widget.bound_stat.is_empty() || widget.bound_stat == "player_health" {
        "HP 100%".to_string()
    } else {
        format!("HP 100% • {}", widget.bound_stat)
    };
    painter.text(
        Pos2::new(hp_bg.left() + 6.0, hp_bg.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::monospace(10.5),
        Color32::WHITE,
    );
}

fn draw_minimap_preview(painter: &egui::Painter, rect: Rect, _widget: &HudWidgetItem) {
    let radius = CornerRadius::same(12);
    painter.rect_filled(
        rect,
        radius,
        Color32::from_rgba_premultiplied(10, 14, 22, 208),
    );

    let grid_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 32));
    let steps = 4;
    for i in 1..steps {
        let t = i as f32 / steps as f32;
        let x = rect.left() + t * rect.width();
        let y = rect.top() + t * rect.height();
        painter.line_segment(
            [
                Pos2::new(x, rect.top() + 4.0),
                Pos2::new(x, rect.bottom() - 4.0),
            ],
            grid_stroke,
        );
        painter.line_segment(
            [
                Pos2::new(rect.left() + 4.0, y),
                Pos2::new(rect.right() - 4.0, y),
            ],
            grid_stroke,
        );
    }

    // Radar sweep rings
    let c = rect.center();
    let max_r = (rect.width().min(rect.height()) * 0.42).max(8.0);
    painter.circle_stroke(
        c,
        max_r,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 52)),
    );
    painter.circle_stroke(
        c,
        max_r * 0.55,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 36)),
    );

    // Subtle POI blips
    painter.circle_filled(
        Pos2::new(c.x + max_r * 0.45, c.y - max_r * 0.35),
        3.0,
        CHROMA_AMBER_AUDIO,
    );
    painter.circle_filled(
        Pos2::new(c.x - max_r * 0.38, c.y + max_r * 0.28),
        2.5,
        CHROMA_EMERALD_THREEJS,
    );

    // North marker pill
    let north_pos = Pos2::new(c.x, rect.top() + 10.0);
    painter.circle_filled(
        north_pos,
        7.5,
        Color32::from_rgba_premultiplied(20, 26, 38, 230),
    );
    painter.text(
        north_pos,
        Align2::CENTER_CENTER,
        "N",
        FontId::monospace(9.5),
        CHROMA_CORAL_3D,
    );

    // Player directional chevron in center (convex triangle)
    let chev_pts = vec![
        Pos2::new(c.x, c.y - 7.5),
        Pos2::new(c.x + 5.5, c.y + 5.5),
        Pos2::new(c.x - 5.5, c.y + 5.5),
    ];
    painter.add(egui::Shape::convex_polygon(
        chev_pts,
        CHROMA_CYAN_2D,
        Stroke::new(1.0, Color32::WHITE),
    ));
}

fn draw_diegetic_prompt_preview(painter: &egui::Painter, rect: Rect, widget: &HudWidgetItem) {
    let radius = CornerRadius::same(16);
    painter.rect_filled(
        rect,
        radius,
        Color32::from_rgba_premultiplied(12, 16, 24, 224),
    );

    // Subtle gold accent glow strip on left for 3D diegetic feel
    let accent = CHROMA_GOLD_POLYAMOUR;
    let badge_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 6.0, rect.center().y - 10.0),
        Vec2::new(20.0, 20.0),
    );
    painter.rect_filled(
        badge_rect,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 44),
    );
    painter.text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        "E",
        FontId::monospace(11.0),
        accent,
    );

    let prompt_text = if widget.bound_stat.trim().is_empty() {
        "DRIVE • FUEL 89%".to_string()
    } else {
        widget.bound_stat.clone()
    };
    painter.text(
        Pos2::new(badge_rect.right() + 7.0, rect.center().y),
        Align2::LEFT_CENTER,
        prompt_text,
        FontId::proportional(11.5),
        Color32::WHITE,
    );

    // 3D world-space anchor stem below prompt when diegetic
    if widget.is_3d_diegetic {
        let stem_top = Pos2::new(rect.center().x, rect.bottom());
        let stem_bot = Pos2::new(rect.center().x, rect.bottom() + 10.0);
        painter.line_segment([stem_top, stem_bot], Stroke::new(1.5, accent));
        painter.circle_filled(stem_bot, 2.8, accent);
    }
}

fn draw_crosshair_preview(painter: &egui::Painter, rect: Rect, _widget: &HudWidgetItem) {
    let c = rect.center();
    let arm = (rect.width().min(rect.height()) * 0.34).clamp(5.0, 14.0);
    let gap = 4.0;
    let stroke = Stroke::new(1.6, Color32::from_rgba_unmultiplied(240, 245, 255, 220));

    painter.line_segment(
        [Pos2::new(c.x - gap - arm, c.y), Pos2::new(c.x - gap, c.y)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(c.x + gap, c.y), Pos2::new(c.x + gap + arm, c.y)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(c.x, c.y - gap - arm), Pos2::new(c.x, c.y - gap)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(c.x, c.y + gap), Pos2::new(c.x, c.y + gap + arm)],
        stroke,
    );
    painter.circle_filled(c, 2.0, CHROMA_CORAL_3D);
}

fn draw_quest_tracker_preview(painter: &egui::Painter, rect: Rect, widget: &HudWidgetItem) {
    painter.rect_filled(rect, CornerRadius::same(10), SEXOS_GLASS_BG);
    let stripe = Rect::from_min_size(
        Pos2::new(rect.left() + 4.0, rect.top() + 6.0),
        Vec2::new(3.0, (rect.height() - 12.0).max(8.0)),
    );
    painter.rect_filled(stripe, CornerRadius::same(2), CHROMA_VIOLET_ANIM);

    painter.text(
        Pos2::new(rect.left() + 13.0, rect.top() + 9.0),
        Align2::LEFT_TOP,
        &widget.name,
        FontId::proportional(11.5),
        Color32::WHITE,
    );
    let subtitle = if widget.bound_stat.trim().is_empty() {
        "• Reach the Rooftop Beacon (120m)"
    } else {
        widget.bound_stat.as_str()
    };
    painter.text(
        Pos2::new(rect.left() + 13.0, rect.top() + 25.0),
        Align2::LEFT_TOP,
        subtitle,
        FontId::proportional(10.0),
        STUDIO_OBSIDIAN_TEXT_MUTED,
    );
}

fn draw_combo_counter_preview(painter: &egui::Painter, rect: Rect, widget: &HudWidgetItem) {
    painter.rect_filled(rect, CornerRadius::same(10), SEXOS_GLASS_BG);
    painter.text(
        Pos2::new(rect.center().x, rect.center().y - 5.0),
        Align2::CENTER_CENTER,
        "12x COMBO",
        FontId::monospace(13.0),
        CHROMA_AMBER_AUDIO,
    );
    let sub = if widget.bound_stat.is_empty() {
        "KICKFLIP + GRIND"
    } else {
        widget.bound_stat.as_str()
    };
    painter.text(
        Pos2::new(rect.center().x, rect.center().y + 9.0),
        Align2::CENTER_CENTER,
        sub,
        FontId::proportional(9.5),
        STUDIO_OBSIDIAN_TEXT_MUTED,
    );
}

fn draw_generic_widget_preview(painter: &egui::Painter, rect: Rect, widget: &HudWidgetItem) {
    let accent = kind_accent(&widget.kind);
    painter.rect_filled(rect, CornerRadius::same(10), SEXOS_GLASS_BG);
    painter.circle_filled(Pos2::new(rect.left() + 10.0, rect.center().y), 3.0, accent);
    painter.text(
        Pos2::new(rect.left() + 18.0, rect.center().y),
        Align2::LEFT_CENTER,
        format!("{} ({})", widget.name, widget.kind),
        FontId::proportional(11.0),
        STUDIO_OBSIDIAN_TEXT_NORMAL,
    );
}

/// Renders the floating SexOS Dark Borderless Glass HUD & 3D UI Canvas Designer panel.
pub fn render_hud_designer_panel(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    viewport_rect: egui::Rect,
) {
    if !app.worldcraft.hud_designer_open {
        return;
    }

    let symbolic = app.worldcraft.symbolic;
    let anchor_pos = Pos2::new(
        super::panel_layout(app, viewport_rect).hud_left,
        viewport_rect.top() + 56.0,
    );
    let panel_width = super::HUD_WIDTH;
    let max_height = (viewport_rect.height()
        - 84.0
        - super::studio_tray::reserved_height(app.worldcraft.active_tray, viewport_rect.height()))
    .max(145.0);

    egui::Area::new(egui::Id::new("worldcraft_hud_designer_panel"))
        .order(Order::Foreground)
        .fixed_pos(anchor_pos)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            sexos_glass_frame().show(ui, |ui| {
                ui.set_width(panel_width - 20.0);
                ui.set_max_height(max_height);

                // --- Header ---
                ui.horizontal(|ui| {
                    ui.label(
                        control_text(symbolic, icon("panels-top-left"), "HUD & 3D UI Canvas")
                            .strong()
                            .size(13.0)
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let close_btn = egui::Button::new(
                            RichText::new(icon("x"))
                                .size(11.5)
                                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                        )
                        .fill(SEXOS_GLASS_CARD)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8));
                        if named(ui.add(close_btn), "Close HUD designer").clicked() {
                            app.worldcraft.hud_designer_open = false;
                        }
                    });
                });

                ui.add_space(6.0);

                // --- Quick + Widget Pills ---
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    let presets = [
                        (
                            "+ Health",
                            "Health Bar",
                            "HealthBar",
                            HudAnchorPreset::BottomLeft,
                            [24.0, -28.0],
                            [210.0, 26.0],
                            false,
                            "player_health",
                            CHROMA_EMERALD_THREEJS,
                        ),
                        (
                            "+ Minimap",
                            "Minimap Radar",
                            "Minimap",
                            HudAnchorPreset::TopRight,
                            [-24.0, 56.0],
                            [128.0, 128.0],
                            false,
                            "world_radar",
                            CHROMA_CYAN_2D,
                        ),
                        (
                            "+ 3D Prompt",
                            "3D Prompt",
                            "DiegeticPrompt",
                            HudAnchorPreset::Center,
                            [48.0, 18.0],
                            [160.0, 34.0],
                            true,
                            "INTERACT • READY",
                            CHROMA_GOLD_POLYAMOUR,
                        ),
                        (
                            "+ Quest",
                            "Quest Tracker",
                            "QuestTracker",
                            HudAnchorPreset::TopLeft,
                            [24.0, 64.0],
                            [200.0, 48.0],
                            false,
                            "Reach Rooftop Beacon",
                            CHROMA_VIOLET_ANIM,
                        ),
                        (
                            "+ Crosshair",
                            "Reticle",
                            "Crosshair",
                            HudAnchorPreset::Center,
                            [0.0, 0.0],
                            [32.0, 32.0],
                            false,
                            "aim_reticle",
                            CHROMA_CORAL_3D,
                        ),
                    ];
                    let glyphs = [
                        icon("heart-pulse"),
                        icon("radar"),
                        icon("message-square"),
                        icon("flag"),
                        icon("crosshair"),
                    ];
                    for ((pill, name, kind, anchor, offset, size, is_3d, stat, accent), glyph) in
                        presets.into_iter().zip(glyphs)
                    {
                        let btn = egui::Button::new(
                            control_text(symbolic, glyph, pill.trim_start_matches("+ "))
                                .color(accent),
                        )
                        .fill(Color32::from_rgba_unmultiplied(
                            accent.r(),
                            accent.g(),
                            accent.b(),
                            28,
                        ))
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(10));
                        if named(ui.add(btn), &format!("Add {name}")).clicked() {
                            let next_id = app
                                .worldcraft
                                .hud_widgets
                                .iter()
                                .map(|w| w.id)
                                .max()
                                .unwrap_or(0)
                                + 1;
                            let pivot = match anchor {
                                HudAnchorPreset::TopLeft => [0.0, 0.0],
                                HudAnchorPreset::TopRight => [1.0, 0.0],
                                HudAnchorPreset::BottomLeft => [0.0, 1.0],
                                HudAnchorPreset::BottomRight => [1.0, 1.0],
                                _ => [0.5, 0.5],
                            };
                            app.worldcraft.hud_widgets.push(HudWidgetItem {
                                id: next_id,
                                name: format!("{name} {next_id}"),
                                kind: kind.into(),
                                anchor,
                                offset,
                                size,
                                pivot,
                                depth_z: 10 + next_id as i32,
                                raycast_target: kind == "Minimap",
                                is_3d_diegetic: is_3d,
                                bound_stat: stat.into(),
                                visible: true,
                            });
                            app.worldcraft.selected_hud_widget = Some(next_id);
                            app.log(
                                LogLevel::Info,
                                format!("Added HUD widget '{name} {next_id}' ({kind})"),
                            );
                        }
                    }
                });

                ui.add_space(6.0);

                ScrollArea::vertical()
                    .id_salt("hud_designer_scroll")
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        // --- Widget List ---
                        ui.label(
                            RichText::new(format!(
                                "{}  {}",
                                if symbolic {
                                    icon("layers")
                                } else {
                                    "CANVAS WIDGETS"
                                },
                                app.worldcraft.hud_widgets.len()
                            ))
                            .size(10.0)
                            .strong()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                        );
                        ui.add_space(3.0);

                        let mut delete_id: Option<u32> = None;
                        for widget in &mut app.worldcraft.hud_widgets {
                            let is_sel = app.worldcraft.selected_hud_widget == Some(widget.id);
                            let accent = kind_accent(&widget.kind);
                            let row_fill = if is_sel {
                                SEXOS_GLASS_ACTIVE
                            } else {
                                SEXOS_GLASS_CARD
                            };

                            Frame::NONE
                                .fill(row_fill)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(7, 4))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let (dot_rect, _) = ui
                                            .allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                        ui.painter().circle_filled(dot_rect.center(), 3.0, accent);

                                        let label_resp = ui.add(
                                            egui::Label::new(
                                                RichText::new(&widget.name).size(11.5).color(
                                                    if is_sel {
                                                        Color32::WHITE
                                                    } else if widget.visible {
                                                        STUDIO_OBSIDIAN_TEXT_NORMAL
                                                    } else {
                                                        STUDIO_OBSIDIAN_TEXT_MUTED
                                                    },
                                                ),
                                            )
                                            .sense(Sense::click()),
                                        );
                                        if label_resp.clicked() {
                                            app.worldcraft.selected_hud_widget = Some(widget.id);
                                        }

                                        if widget.is_3d_diegetic {
                                            ui.label(
                                                RichText::new("3D")
                                                    .size(9.5)
                                                    .strong()
                                                    .color(CHROMA_GOLD_POLYAMOUR),
                                            );
                                        }

                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                let del_btn = egui::Button::new(
                                                    RichText::new(icon("trash-2"))
                                                        .size(11.0)
                                                        .color(COLOR_ERROR_RED),
                                                )
                                                .fill(Color32::TRANSPARENT)
                                                .stroke(Stroke::NONE);
                                                if ui
                                                    .add(del_btn)
                                                    .on_hover_text("Delete widget")
                                                    .clicked()
                                                {
                                                    delete_id = Some(widget.id);
                                                }

                                                let eye_glyph = if widget.visible {
                                                    icon("eye")
                                                } else {
                                                    icon("eye-off")
                                                };
                                                let eye_color = if widget.visible {
                                                    CHROMA_CYAN_2D
                                                } else {
                                                    STUDIO_OBSIDIAN_TEXT_MUTED
                                                };
                                                let eye_btn = egui::Button::new(
                                                    RichText::new(eye_glyph)
                                                        .size(11.5)
                                                        .color(eye_color),
                                                )
                                                .fill(Color32::TRANSPARENT)
                                                .stroke(Stroke::NONE);
                                                if ui
                                                    .add(eye_btn)
                                                    .on_hover_text("Toggle visibility")
                                                    .clicked()
                                                {
                                                    widget.visible = !widget.visible;
                                                }
                                            },
                                        );
                                    });
                                });
                            ui.add_space(3.0);
                        }

                        if let Some(rm_id) = delete_id {
                            app.worldcraft.hud_widgets.retain(|w| w.id != rm_id);
                            if app.worldcraft.selected_hud_widget == Some(rm_id) {
                                app.worldcraft.selected_hud_widget =
                                    app.worldcraft.hud_widgets.first().map(|w| w.id);
                            }
                            app.log(LogLevel::Info, format!("Removed HUD widget #{rm_id}"));
                        }

                        ui.add_space(6.0);

                        // --- Selected Widget Inspector ---
                        if let Some(sel_id) = app.worldcraft.selected_hud_widget
                            && let Some(widget) = app
                                .worldcraft
                                .hud_widgets
                                .iter_mut()
                                .find(|w| w.id == sel_id)
                        {
                            ui.label(
                                RichText::new(format!("INSPECTOR • {}", widget.kind))
                                    .size(10.0)
                                    .strong()
                                    .color(CHROMA_CYAN_2D),
                            );
                            ui.add_space(4.0);

                            // Name & Bound Stat inputs (borderless TextEdit)
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Name")
                                        .size(11.0)
                                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                );
                                Frame::NONE
                                    .fill(SEXOS_GLASS_CARD)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::symmetric(6, 3))
                                    .show(ui, |ui| {
                                        ui.add(
                                            TextEdit::singleline(&mut widget.name)
                                                .frame(egui::Frame::NONE)
                                                .desired_width(185.0),
                                        );
                                    });
                            });
                            ui.add_space(3.0);

                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Stat")
                                        .size(11.0)
                                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                );
                                Frame::NONE
                                    .fill(SEXOS_GLASS_CARD)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::symmetric(6, 3))
                                    .show(ui, |ui| {
                                        ui.add(
                                            TextEdit::singleline(&mut widget.bound_stat)
                                                .frame(egui::Frame::NONE)
                                                .desired_width(190.0),
                                        );
                                    });
                            });

                            ui.add_space(6.0);

                            // 3x3 Visual 9-Point Anchor Grid
                            ui.label(
                                control_text(symbolic, icon("grid-3x3"), "9-POINT ANCHOR")
                                    .size(10.0)
                                    .strong()
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            );
                            ui.add_space(3.0);
                            Frame::NONE
                                .fill(SEXOS_GLASS_CARD)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::same(6))
                                .show(ui, |ui| {
                                    for row in 0..3 {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 4.0;
                                            for col in 0..3 {
                                                let preset = HudAnchorPreset::ALL[row * 3 + col];
                                                let active = widget.anchor == preset;
                                                let fill = if active {
                                                    Color32::from_rgba_unmultiplied(
                                                        CHROMA_CYAN_2D.r(),
                                                        CHROMA_CYAN_2D.g(),
                                                        CHROMA_CYAN_2D.b(),
                                                        76,
                                                    )
                                                } else {
                                                    SEXOS_GLASS_HOVER
                                                };
                                                let btn = egui::Button::new(
                                                    RichText::new(if symbolic {
                                                        ""
                                                    } else {
                                                        preset.short_label()
                                                    })
                                                    .size(10.5)
                                                    .strong()
                                                    .color(if active {
                                                        Color32::WHITE
                                                    } else {
                                                        STUDIO_OBSIDIAN_TEXT_MUTED
                                                    }),
                                                )
                                                .min_size(Vec2::new(72.0, 22.0))
                                                .fill(fill)
                                                .stroke(Stroke::NONE)
                                                .corner_radius(CornerRadius::same(6));
                                                let response = named(
                                                    ui.add(btn),
                                                    &format!("Anchor {preset:?}"),
                                                );
                                                if symbolic {
                                                    let center = response.rect.center();
                                                    let guide = Rect::from_center_size(
                                                        center,
                                                        Vec2::new(22.0, 12.0),
                                                    );
                                                    let dot = Pos2::new(
                                                        guide.left() + col as f32 * 11.0,
                                                        guide.top() + row as f32 * 6.0,
                                                    );
                                                    ui.painter().rect_stroke(
                                                        guide,
                                                        1,
                                                        Stroke::new(
                                                            1.0,
                                                            STUDIO_OBSIDIAN_TEXT_MUTED,
                                                        ),
                                                        egui::StrokeKind::Inside,
                                                    );
                                                    ui.painter().circle_filled(
                                                        dot,
                                                        2.7,
                                                        if active {
                                                            CHROMA_CYAN_2D
                                                        } else {
                                                            STUDIO_OBSIDIAN_TEXT_NORMAL
                                                        },
                                                    );
                                                }
                                                if response.clicked() {
                                                    widget.anchor = preset;
                                                }
                                            }
                                        });
                                        if row < 2 {
                                            ui.add_space(3.0);
                                        }
                                    }
                                });

                            ui.add_space(6.0);

                            // Scrubbable Offset X/Y, Width/Height, Pivot X/Y, Depth Z
                            ui.horizontal(|ui| {
                                scrubbable_value_pill(
                                    ui,
                                    "Off X",
                                    &mut widget.offset[0],
                                    1.0,
                                    "px",
                                    COLOR_AXIS_X,
                                );
                                scrubbable_value_pill(
                                    ui,
                                    "Off Y",
                                    &mut widget.offset[1],
                                    1.0,
                                    "px",
                                    COLOR_AXIS_Y,
                                );
                            });
                            ui.add_space(3.0);

                            ui.horizontal(|ui| {
                                scrubbable_value_pill(
                                    ui,
                                    "W",
                                    &mut widget.size[0],
                                    1.0,
                                    "px",
                                    CHROMA_CYAN_2D,
                                );
                                scrubbable_value_pill(
                                    ui,
                                    "H",
                                    &mut widget.size[1],
                                    1.0,
                                    "px",
                                    CHROMA_MINT_UI,
                                );
                                widget.size[0] = widget.size[0].clamp(16.0, 800.0);
                                widget.size[1] = widget.size[1].clamp(16.0, 600.0);
                            });
                            ui.add_space(3.0);

                            ui.horizontal(|ui| {
                                scrubbable_value_pill(
                                    ui,
                                    "Piv X",
                                    &mut widget.pivot[0],
                                    0.05,
                                    "",
                                    COLOR_AXIS_X,
                                );
                                scrubbable_value_pill(
                                    ui,
                                    "Piv Y",
                                    &mut widget.pivot[1],
                                    0.05,
                                    "",
                                    COLOR_AXIS_Y,
                                );
                                widget.pivot[0] = widget.pivot[0].clamp(0.0, 1.0);
                                widget.pivot[1] = widget.pivot[1].clamp(0.0, 1.0);
                            });
                            ui.add_space(3.0);

                            // Depth Z borderless pill
                            Frame::NONE
                                .fill(SEXOS_GLASS_CARD)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(7, 3))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let (dot_rect, _) = ui
                                            .allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                        ui.painter().circle_filled(
                                            dot_rect.center(),
                                            2.4,
                                            COLOR_AXIS_Z,
                                        );
                                        ui.label(
                                            RichText::new("Depth Z")
                                                .size(11.0)
                                                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                        );
                                        ui.scope(|ui| {
                                            let w = &mut ui.visuals_mut().widgets;
                                            w.inactive.bg_fill = Color32::TRANSPARENT;
                                            w.inactive.weak_bg_fill = Color32::TRANSPARENT;
                                            w.inactive.bg_stroke = Stroke::NONE;
                                            ui.add(
                                                DragValue::new(&mut widget.depth_z)
                                                    .speed(1.0)
                                                    .range(-100..=500),
                                            );
                                        });
                                    });
                                });

                            ui.add_space(6.0);

                            // Toggles: Raycast Target & 3D Diegetic Space
                            ui.horizontal_wrapped(|ui| {
                                for (glyph, title, value, accent) in [
                                    (
                                        icon("mouse-pointer-click"),
                                        "Raycast Target",
                                        &mut widget.raycast_target,
                                        CHROMA_CYAN_2D,
                                    ),
                                    (
                                        icon("box"),
                                        "3D Diegetic Space",
                                        &mut widget.is_3d_diegetic,
                                        CHROMA_GOLD_POLYAMOUR,
                                    ),
                                ] {
                                    if symbolic {
                                        symbolic_lens_toggle(ui, glyph, title, value, accent);
                                    } else {
                                        toggle_pill(ui, title, value, accent);
                                    }
                                }
                            });
                        }

                        ui.add_space(8.0);

                        // --- Sync to Scene IR Button ---
                        let sync_btn = egui::Button::new(
                            control_text(symbolic, icon("refresh-cw"), "Sync to Scene IR")
                                .size(12.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .min_size(Vec2::new(panel_width - 26.0, 28.0))
                        .fill(Color32::from_rgba_unmultiplied(
                            CHROMA_MINT_UI.r(),
                            CHROMA_MINT_UI.g(),
                            CHROMA_MINT_UI.b(),
                            72,
                        ))
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(10));

                        if named(ui.add(sync_btn), "Sync HUD widgets to scene").clicked() {
                            sync_hud_widgets_to_scene_ir(app);
                        }
                    });
            });
        });
}

/// Persists all authored `HudWidgetItem`s into `foreplay-ir` (`app.session.tree.active_scene`)
/// strictly via invertible `EditorCommand::InsertNode` / `EditorCommand::SetProperty` commands.
fn sync_hud_widgets_to_scene_ir(app: &mut ForeplayEditorApp) {
    let widgets = app.worldcraft.hud_widgets.clone();
    let mut commands = Vec::new();

    let mut next_index = app
        .session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|k| k.index)
        .max()
        .unwrap_or(0)
        + 1;

    // Ensure a root "HudCanvasLayer" node exists in the active scene
    let existing_canvas_id = app
        .session
        .tree
        .active_scene
        .nodes
        .values()
        .find(|n| n.name == "HudCanvasLayer" && n.class_name == "CanvasLayer")
        .map(|n| n.id);

    let canvas_id = if let Some(id) = existing_canvas_id {
        id
    } else {
        let Some(id) = NodeId::new(next_index, 1) else {
            return;
        };
        next_index += 1;
        let mut props = BTreeMap::new();
        props.insert("layer".into(), IrValue::I64(10));
        props.insert("visible".into(), IrValue::Bool(true));
        commands.push(EditorCommand::InsertNode {
            node: IrNode {
                id,
                name: "HudCanvasLayer".into(),
                class_name: "CanvasLayer".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec!["hud_canvas".into()],
            },
        });
        id
    };

    for widget in &widgets {
        let widget_key = format!("hud_widget_{}", widget.id);
        let existing_node = app
            .session
            .tree
            .active_scene
            .nodes
            .values()
            .find(|n| {
                n.properties.get("hud_widget_key") == Some(&IrValue::String(widget_key.clone()))
            })
            .cloned();

        let props_to_sync: Vec<(String, IrValue)> = vec![
            ("hud_widget_key".into(), IrValue::String(widget_key.clone())),
            ("hud_kind".into(), IrValue::String(widget.kind.clone())),
            (
                "anchor_preset".into(),
                IrValue::String(widget.anchor.short_label().to_string()),
            ),
            ("offset".into(), IrValue::Vec2(widget.offset)),
            ("size".into(), IrValue::Vec2(widget.size)),
            ("pivot".into(), IrValue::Vec2(widget.pivot)),
            ("depth_z".into(), IrValue::I64(i64::from(widget.depth_z))),
            (
                "raycast_target".into(),
                IrValue::Bool(widget.raycast_target),
            ),
            (
                "is_3d_diegetic".into(),
                IrValue::Bool(widget.is_3d_diegetic),
            ),
            (
                "bound_stat".into(),
                IrValue::String(widget.bound_stat.clone()),
            ),
            ("visible".into(), IrValue::Bool(widget.visible)),
        ];

        if let Some(existing) = existing_node {
            for (k, new_val) in props_to_sync {
                let old_val = existing.properties.get(&k).cloned();
                if old_val.as_ref() != Some(&new_val) {
                    commands.push(EditorCommand::SetProperty {
                        node_id: existing.id,
                        key: k,
                        old_value: old_val,
                        new_value: Some(new_val),
                    });
                }
            }
        } else {
            let Some(node_id) = NodeId::new(next_index, 1) else {
                continue;
            };
            next_index += 1;
            let mut properties = BTreeMap::new();
            for (k, v) in &props_to_sync {
                properties.insert(k.clone(), v.clone());
            }
            let class_name = if widget.is_3d_diegetic {
                "Sprite3D".to_string()
            } else {
                "Control".to_string()
            };
            let safe_name = widget.name.replace(' ', "_");
            commands.push(EditorCommand::InsertNode {
                node: IrNode {
                    id: node_id,
                    name: safe_name,
                    class_name,
                    parent: Some(canvas_id),
                    instance_scene: None,
                    properties,
                    groups: vec!["hud_widget".into(), format!("hud:{}", widget.kind)],
                },
            });
        }
    }

    if commands.is_empty() {
        app.log(
            LogLevel::Info,
            "HUD Canvas is already in sync with Scene IR",
        );
        return;
    }

    let count = commands.len();
    app.execute_command(EditorCommand::Batch {
        label: format!("Sync {} HUD widgets to Scene IR", widgets.len()),
        commands,
    });
    app.log(
        LogLevel::Info,
        format!(
            "Synced {} HUD widget(s) to Scene IR ({count} command(s))",
            widgets.len()
        ),
    );
}
