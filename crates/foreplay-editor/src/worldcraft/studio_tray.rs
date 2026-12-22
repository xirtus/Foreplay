//! Zone 5 — Worldcraft Studio dock and drawer.
//!
//! Seven tools share the same actions and drawer state in icon and label modes.
//! Select an active tool again or press Escape to close its drawer.

use egui::{
    Align, Align2, Area, Color32, CornerRadius, Frame, Id, Layout, Margin, Order, Rect, RichText,
    Sense, Stroke, Ui, pos2, vec2,
};

use crate::bottom_panel::BottomPanelTab;
use crate::tabs::{ai_harness, animation, audio_mixer, console, debugger, script, shader_editor};
use crate::theme::{
    CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS, CHROMA_GOLD_POLYAMOUR, SEXOS_GLASS_ACTIVE,
    SEXOS_GLASS_BG, SEXOS_GLASS_CARD, SEXOS_GLASS_HOVER, SEXOS_GLASS_WHISPER,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::{SURFACE_SWATCHES, StudioTrayTab, WorkspaceShell};
use crate::worldcraft::{add_catalog, icon};
use crate::{EditorWorkspace, ForeplayEditorApp};

/// Renders Zone 5 (Bottom Centered Symbolic Dock + Expandable Dark-Glass Studio Drawer).
pub fn render_studio_tray(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport_rect: Rect) {
    let ctx = ui.ctx().clone();

    // The shell owns Escape priority so closing a modal never also closes the drawer.
    // 1. Expandable Glass Drawer (rendered above the dock when a tab is active)
    if let Some(active_tab) = app.worldcraft.active_tray {
        render_expanded_drawer(app, &ctx, viewport_rect, active_tab);
    }

    // 2. Always-Visible Whisper-Thin Centered Symbolic Dock
    render_bottom_dock(app, &ctx, viewport_rect);
}

const DOCK_CLEARANCE: f32 = 60.0;
const TRAY_GAP: f32 = 8.0;

fn drawer_height(viewport_height: f32) -> f32 {
    (viewport_height * 0.34).clamp(210.0, 340.0)
}

/// Space reserved below the rail, outliner and inspector, in logical points.
pub(super) fn reserved_height(active_tray: Option<StudioTrayTab>, viewport_height: f32) -> f32 {
    DOCK_CLEARANCE
        + if active_tray.is_some() {
            drawer_height(viewport_height) + TRAY_GAP
        } else {
            0.0
        }
}

fn tab_descriptor(tab: StudioTrayTab) -> (&'static str, &'static str) {
    match tab {
        StudioTrayTab::AddCatalog => (icon("plus"), "Add"),
        StudioTrayTab::Animation => (icon("clapperboard"), "Animation"),
        StudioTrayTab::Shader => (icon("blend"), "Shader"),
        StudioTrayTab::Audio => (icon("audio-lines"), "Audio"),
        StudioTrayTab::Script => (icon("file-code"), "Script"),
        StudioTrayTab::Debug => (icon("bug"), "Debug"),
        StudioTrayTab::AiAgent => (icon("sparkles"), "Agent"),
    }
}

/// The dock and IDE embed the same editors. Preserve the original IDE widgets
/// while letting a Worldcraft drawer use the dock's symbols, labels and focus.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StudioTools {
    pub(crate) in_drawer: bool,
    pub(crate) symbolic: bool,
    accent: Color32,
}

impl StudioTools {
    pub(crate) fn for_app(app: &ForeplayEditorApp) -> Self {
        let state = &app.worldcraft;
        let in_drawer = state.shell == WorkspaceShell::Worldcraft && state.active_tray.is_some();
        Self {
            in_drawer,
            symbolic: in_drawer && state.symbolic,
            accent: state
                .active_tray
                .map_or(STUDIO_OBSIDIAN_TEXT_NORMAL, StudioTrayTab::accent),
        }
    }

    pub(crate) fn button<'a>(
        self,
        ui: &mut Ui,
        glyph: &str,
        label: &str,
        ide: impl egui::IntoAtoms<'a>,
    ) -> egui::Response {
        if self.in_drawer {
            action(ui, glyph, label, self.symbolic, false, self.accent).on_hover_text(label)
        } else {
            ui.button(ide)
        }
    }

    pub(crate) fn toggle(
        self,
        ui: &mut Ui,
        active: bool,
        glyph: &str,
        label: &str,
        ide: &str,
    ) -> egui::Response {
        if self.in_drawer {
            action(ui, glyph, label, self.symbolic, active, self.accent).on_hover_text(label)
        } else {
            ui.selectable_label(active, ide)
        }
    }

    pub(crate) fn select<T: PartialEq>(
        self,
        ui: &mut Ui,
        selected: &mut T,
        value: T,
        glyph: &str,
        label: &str,
        ide: &str,
    ) {
        if !self.in_drawer {
            ui.selectable_value(selected, value, ide);
        } else if self
            .toggle(ui, *selected == value, glyph, label, ide)
            .clicked()
        {
            *selected = value;
        }
    }
}

pub(super) fn action_layout(
    ui: &Ui,
    label: &str,
    symbolic: bool,
) -> (f32, Option<std::sync::Arc<egui::Galley>>) {
    let font = egui::FontId::proportional(12.0);
    let text = (!symbolic).then(|| {
        ui.painter()
            .layout_no_wrap(label.to_owned(), font, STUDIO_OBSIDIAN_TEXT_NORMAL)
    });
    let w = 32.0 + text.as_ref().map_or(0.0, |g| g.size().x + 6.0);
    (w, text)
}

/// Both presentations use identical interaction IDs, keyboard navigation and semantic names.
pub(super) fn action(
    ui: &mut Ui,
    glyph: &str,
    label: &str,
    symbolic: bool,
    active: bool,
    color: Color32,
) -> egui::Response {
    let (w, text) = action_layout(ui, label, symbolic);
    let (rect, response) = ui.allocate_exact_size(vec2(w, 30.0), Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, ui.is_enabled(), active, label)
    });
    let highlighted = response.hovered() || response.has_focus();
    let fill = if active {
        SEXOS_GLASS_ACTIVE
    } else if highlighted {
        SEXOS_GLASS_HOVER
    } else {
        Color32::TRANSPARENT
    };
    let painter = ui.painter();
    painter.rect_filled(rect, 8, fill);
    painter.text(
        pos2(rect.left() + 16.0, rect.center().y),
        Align2::CENTER_CENTER,
        glyph,
        egui::FontId::proportional(16.0),
        if highlighted { Color32::WHITE } else { color },
    );
    if let Some(text) = text {
        painter.galley(
            pos2(rect.left() + 30.0, rect.center().y - text.size().y / 2.0),
            text,
            Color32::WHITE,
        );
    }
    if active {
        let bar = Rect::from_center_size(
            pos2(rect.center().x, rect.bottom() - 2.0),
            vec2((w * 0.42).clamp(14.0, 32.0), 2.0),
        );
        painter.rect_filled(bar, 1, color);
    }
    if response.has_focus() {
        painter.rect_stroke(rect, 8, Stroke::new(1.0, color), egui::StrokeKind::Inside);
    }
    response
}

fn render_bottom_dock(app: &mut ForeplayEditorApp, ctx: &egui::Context, viewport_rect: Rect) {
    let dock_anchor = pos2(viewport_rect.center().x, viewport_rect.max.y - 12.0);
    Area::new(Id::new("worldcraft_studio_tray_dock"))
        .order(Order::Foreground)
        .pivot(Align2::CENTER_BOTTOM)
        .fixed_pos(dock_anchor)
        .interactable(true)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(SEXOS_GLASS_BG)
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.set_max_width((viewport_rect.width() - 32.0).max(80.0));
                    egui::ScrollArea::horizontal()
                        .id_salt("studio_dock_scroll")
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                for tab in StudioTrayTab::ALL {
                                    let (glyph, label) = tab_descriptor(tab);
                                    let active = app.worldcraft.active_tray == Some(tab);
                                    let response = action(
                                        ui,
                                        glyph,
                                        label,
                                        app.worldcraft.symbolic,
                                        active,
                                        tab.accent(),
                                    );
                                    if response
                                        .on_hover_text(format!(
                                            "{label} · {}",
                                            drawer_subtitle(tab)
                                        ))
                                        .clicked()
                                    {
                                        app.worldcraft.active_tray = (!active).then_some(tab);
                                    }
                                }
                            });
                        });
                });
        });
}

/// Renders the borderless smoked-obsidian glass drawer directly above the dock.
fn render_expanded_drawer(
    app: &mut ForeplayEditorApp,
    ctx: &egui::Context,
    viewport_rect: Rect,
    tab: StudioTrayTab,
) {
    let drawer_height = drawer_height(viewport_rect.height());
    let horizontal_inset = if viewport_rect.width() > 480.0 {
        72.0
    } else {
        16.0
    };
    let drawer_width = (viewport_rect.width() - horizontal_inset * 2.0).max(260.0);
    let top_y =
        (viewport_rect.max.y - DOCK_CLEARANCE - drawer_height).max(viewport_rect.min.y + 44.0);
    let drawer_pos = pos2(viewport_rect.center().x - drawer_width * 0.5, top_y);

    Area::new(Id::new("worldcraft_studio_tray_drawer"))
        .order(Order::Foreground)
        .fixed_pos(drawer_pos)
        .interactable(true)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(SEXOS_GLASS_BG)
                .corner_radius(CornerRadius::same(12))
                .stroke(Stroke::NONE)
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(drawer_width - 20.0, drawer_height - 20.0));
                    ui.set_max_size(vec2(drawer_width - 20.0, drawer_height - 20.0));

                    // --- Drawer Header ---
                    let mut should_close = false;
                    let mut should_pop_to_ide = false;

                    let symbolic = app.worldcraft.symbolic;
                    ui.horizontal(|ui| {
                        let (glyph, label) = tab_descriptor(tab);
                        ui.label(RichText::new(glyph).size(17.0).color(tab.accent()))
                            .on_hover_text(format!("{label} · {}", drawer_subtitle(tab)));
                        if !symbolic {
                            ui.label(RichText::new(label).strong().size(13.0));
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            should_close = action(
                                ui,
                                icon("x"),
                                "Close",
                                symbolic,
                                false,
                                STUDIO_OBSIDIAN_TEXT_NORMAL,
                            )
                            .on_hover_text("Close drawer (Esc)")
                            .clicked();
                            should_pop_to_ide = action(
                                ui,
                                icon("external-link"),
                                "Pop to IDE",
                                symbolic,
                                false,
                                tab.accent(),
                            )
                            .on_hover_text(format!("Open {label} in Studio Obsidian"))
                            .clicked();
                            if !symbolic && ui.available_width() > 100.0 {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(drawer_subtitle(tab))
                                            .size(11.0)
                                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(drawer_subtitle(tab));
                            }
                        });
                    });

                    // Whisper-subtle divider (no harsh strokes)
                    let (div_rect, _) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
                    ui.painter().rect_filled(
                        Rect::from_min_size(
                            pos2(div_rect.min.x, div_rect.center().y),
                            vec2(div_rect.width(), 1.0),
                        ),
                        CornerRadius::ZERO,
                        SEXOS_GLASS_WHISPER,
                    );

                    // Shared Studio tabs have their own minimum canvas sizes. Preserve
                    // those canvases and scroll overflow inside this drawer, never over the dock.
                    let body = ui.available_size().max(vec2(120.0, 60.0));
                    egui::ScrollArea::both()
                        .id_salt(("studio_drawer_body", tab))
                        .auto_shrink([false, false])
                        .max_width(body.x)
                        .max_height(body.y)
                        .show(ui, |ui| {
                            ui.set_width(body.x);
                            ui.set_height(body.y);
                            match tab {
                                StudioTrayTab::AddCatalog => {
                                    add_catalog::render_add_catalog(app, ui)
                                }
                                StudioTrayTab::Animation => animation::show(app, ui),
                                StudioTrayTab::Shader => render_shader_split(app, ui),
                                StudioTrayTab::Audio => audio_mixer::show(app, ui),
                                StudioTrayTab::Script => script::show(app, ui),
                                StudioTrayTab::Debug => render_debug_split(app, ui),
                                StudioTrayTab::AiAgent => ai_harness::show(app, ui),
                            }
                        });

                    if should_close {
                        app.worldcraft.active_tray = None;
                    }
                    if should_pop_to_ide {
                        pop_tray_to_ide(app, tab);
                    }
                });
        });
}

/// Give each full-size Studio editor its own scrolling surface. Stacking the
/// toolbars above their contents requires a vertical layout inside each column.
fn editor_pane(
    ui: &mut Ui,
    key: &'static str,
    size: egui::Vec2,
    min_canvas: egui::Vec2,
    render: impl FnOnce(&mut Ui),
) {
    ui.allocate_ui_with_layout(size, Layout::top_down(Align::Min), |ui| {
        Frame::NONE
            .fill(SEXOS_GLASS_CARD)
            .corner_radius(10)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                let inner = size - vec2(12.0, 12.0);
                ui.set_min_size(inner);
                ui.set_max_size(inner);
                egui::ScrollArea::both()
                    .id_salt(key)
                    .min_scrolled_height(40.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let canvas = inner.max(min_canvas);
                        ui.set_width(canvas.x);
                        ui.set_height(canvas.y);
                        render(ui);
                    });
            });
    });
}

/// Renders the `Shader` drawer with a 165px Live 3D Material Preview Sphere + horizontal PBR
/// scrub bars + WGSL Stats Pill on the left, and the WGSL Node Graph editor on the right.
fn render_shader_split(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let avail_w = ui.available_width();
    let avail_h = ui.available_height().max(90.0);
    let left_w = 165.0_f32.min((avail_w * 0.42).max(120.0));
    let right_w = (avail_w - left_w - 8.0).max(120.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;

        // Left Column (165px): Live 3D PBR Material Preview Sphere + Scrub Bars + WGSL Stats Pill
        ui.allocate_ui_with_layout(vec2(left_w, avail_h), Layout::top_down(Align::Min), |ui| {
            Frame::NONE
                .fill(SEXOS_GLASS_CARD)
                .corner_radius(CornerRadius::same(10))
                .stroke(Stroke::NONE)
                .inner_margin(Margin::same(6))
                .show(ui, |ui| {
                    let inner_w = (left_w - 12.0).max(96.0);
                    let inner_h = (avail_h - 12.0).max(78.0);
                    ui.set_min_size(vec2(inner_w, inner_h));
                    ui.set_max_size(vec2(inner_w, inner_h));

                    egui::ScrollArea::vertical()
                        .id_salt("worldcraft_shader_preview_scroll")
                        .auto_shrink([false, false])
                        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                        .show(ui, |ui| {
                            let sphere_h = (inner_h - 92.0).clamp(58.0, 96.0);
                            let (sphere_rect, _) = ui.allocate_exact_size(
                                vec2(ui.available_width(), sphere_h),
                                Sense::hover(),
                            );
                            paint_pbr_preview_sphere(app, ui, sphere_rect);

                            ui.add_space(5.0);

                            // 3 sleek horizontal scrub bars (NO rotary music knobs)
                            render_material_scrub_bar(
                                ui,
                                "Roughness",
                                app.worldcraft.symbolic.then(|| icon("contrast")),
                                &mut app.worldcraft.shader_preview_roughness,
                                0.35,
                                CHROMA_CYAN_2D,
                            );
                            ui.add_space(3.0);
                            render_material_scrub_bar(
                                ui,
                                "Metallic",
                                app.worldcraft.symbolic.then(|| icon("diamond")),
                                &mut app.worldcraft.shader_preview_metallic,
                                0.15,
                                CHROMA_GOLD_POLYAMOUR,
                            );
                            ui.add_space(3.0);
                            render_material_scrub_bar(
                                ui,
                                "Emissive",
                                app.worldcraft.symbolic.then(|| icon("sun")),
                                &mut app.worldcraft.shader_preview_emissive,
                                0.0,
                                CHROMA_EMERALD_THREEJS,
                            );

                            ui.add_space(5.0);

                            // 1-line WGSL Stats Pill
                            let (stats_rect, _) = ui.allocate_exact_size(
                                vec2(ui.available_width(), 18.0),
                                Sense::hover(),
                            );
                            ui.painter().rect_filled(
                                stats_rect,
                                CornerRadius::same(6),
                                SEXOS_GLASS_BG,
                            );
                            ui.painter().text(
                                stats_rect.center(),
                                Align2::CENTER_CENTER,
                                "Samplers: 3/16 • ALU: 48 • Passes: 1",
                                egui::FontId::proportional(8.8),
                                STUDIO_OBSIDIAN_TEXT_MUTED,
                            );
                        });
                });
        });

        // The graph needs at least 505 points for the rightmost output port.
        editor_pane(
            ui,
            "wc_shader_graph",
            vec2(right_w, avail_h),
            vec2(530.0, 136.0),
            |ui| shader_editor::show(app, ui),
        );
    });
}

/// Paints a custom real-time shaded 3D PBR material preview sphere using `ui.painter()`.
/// Responds live to `SURFACE_SWATCHES[active_swatch_idx]`, roughness, metallic, and emissive.
fn paint_pbr_preview_sphere(app: &ForeplayEditorApp, ui: &Ui, rect: Rect) {
    let painter = ui.painter();

    // Dark studio stage backdrop
    painter.rect_filled(
        rect,
        CornerRadius::same(8),
        Color32::from_rgb(0x0b, 0x0d, 0x13),
    );

    let swatch_idx = app.worldcraft.active_swatch_idx % SURFACE_SWATCHES.len();
    let (swatch_name, _swatch_hex, base_color) = SURFACE_SWATCHES[swatch_idx];

    let roughness = app.worldcraft.shader_preview_roughness.clamp(0.0, 1.0);
    let metallic = app.worldcraft.shader_preview_metallic.clamp(0.0, 1.0);
    let emissive = app.worldcraft.shader_preview_emissive.clamp(0.0, 1.0);

    let center = pos2(rect.center().x, rect.center().y + 1.0);
    let radius = (rect.width().min(rect.height()) * 0.40).clamp(18.0, 38.0);

    let base_r = f32::from(base_color.r());
    let base_g = f32::from(base_color.g());
    let base_b = f32::from(base_color.b());

    // Soft studio contact shadow below the sphere
    let shadow_center = pos2(center.x, center.y + radius * 0.92);
    painter.circle_filled(shadow_center, radius * 0.62, Color32::from_black_alpha(75));

    // Emissive outer bloom halo when emissive > 0
    if emissive > 0.01 {
        for (scale, alpha_mul) in [(1.42_f32, 26.0_f32), (1.22, 46.0), (1.09, 68.0)] {
            let a = (emissive * alpha_mul).clamp(0.0, 200.0) as u8;
            painter.circle_filled(
                center,
                radius * scale,
                Color32::from_rgba_unmultiplied(
                    (base_r + 35.0).min(255.0) as u8,
                    (base_g + 35.0).min(255.0) as u8,
                    (base_b + 35.0).min(255.0) as u8,
                    a,
                ),
            );
        }
    }

    // Layered concentric PBR shading shells (ambient + diffuse + metallic reflection shift)
    let light_dir = vec2(-0.34, -0.36);
    let diffuse_atten = 1.0 - metallic * 0.68;
    let steps = 14usize;
    for i in 0..steps {
        let t = i as f32 / (steps - 1) as f32; // 0 = outer edge, 1 = lit core
        let r_step = radius * (1.0 - t * 0.84);
        let shift = light_dir * (radius * t * 0.66);
        let pos = center + shift;

        // Smooth diffuse ramp + subtle emissive self-illumination
        let shade = 0.16 + 0.84 * t.powf(0.85);
        let bounce = 0.06 * (1.0 - t);
        let lit_r = base_r * (shade * diffuse_atten + emissive * 0.72) + bounce * 38.0;
        let lit_g = base_g * (shade * diffuse_atten + emissive * 0.72) + bounce * 48.0;
        let lit_b = base_b * (shade * diffuse_atten + emissive * 0.72) + bounce * 68.0;

        // Metallic environment reflection band near mid-tones
        let env_ref =
            metallic * (0.25 + 0.55 * (1.0 - roughness)) * (1.0 - (t - 0.55).abs() * 1.8).max(0.0);
        let out_r = (lit_r + env_ref * (base_r * 0.65 + 75.0)).clamp(0.0, 255.0) as u8;
        let out_g = (lit_g + env_ref * (base_g * 0.65 + 85.0)).clamp(0.0, 255.0) as u8;
        let out_b = (lit_b + env_ref * (base_b * 0.65 + 105.0)).clamp(0.0, 255.0) as u8;

        painter.circle_filled(pos, r_step, Color32::from_rgb(out_r, out_g, out_b));
    }

    // Ambient bounce highlight on lower-right underside
    let bounce_pos = center + vec2(radius * 0.30, radius * 0.36);
    let bounce_alpha = ((0.22 + (1.0 - roughness) * 0.18) * 90.0) as u8;
    painter.circle_filled(
        bounce_pos,
        radius * 0.42,
        Color32::from_rgba_unmultiplied(110, 155, 220, bounce_alpha),
    );

    // Radial specular highlight (GGX-inspired: tight & bright when smooth, wide & soft when rough)
    let spec_pos = center + light_dir * (radius * 0.88);
    let spec_tint_r = 255.0 * (1.0 - metallic) + (base_r + 60.0).min(255.0) * metallic;
    let spec_tint_g = 255.0 * (1.0 - metallic) + (base_g + 60.0).min(255.0) * metallic;
    let spec_tint_b = 255.0 * (1.0 - metallic) + (base_b + 60.0).min(255.0) * metallic;

    let smoothness = 1.0 - roughness;
    let broad_r = radius * (0.20 + roughness * 0.34);
    let broad_alpha = ((0.18 + smoothness * 0.38) * 145.0).clamp(18.0, 165.0) as u8;
    painter.circle_filled(
        spec_pos,
        broad_r,
        Color32::from_rgba_unmultiplied(
            spec_tint_r as u8,
            spec_tint_g as u8,
            spec_tint_b as u8,
            broad_alpha,
        ),
    );

    let core_r = radius * (0.07 + roughness * 0.14);
    let core_alpha = ((0.25 + smoothness * 0.75) * 235.0).clamp(30.0, 240.0) as u8;
    painter.circle_filled(
        spec_pos,
        core_r,
        Color32::from_rgba_unmultiplied(
            spec_tint_r as u8,
            spec_tint_g as u8,
            spec_tint_b as u8,
            core_alpha,
        ),
    );

    // Subtle Fresnel rim light along sphere silhouette
    let rim_alpha = ((0.18 + smoothness * 0.25 + metallic * 0.18) * 140.0).clamp(24.0, 155.0) as u8;
    painter.circle_stroke(
        center,
        radius - 0.5,
        Stroke::new(
            1.1,
            Color32::from_rgba_unmultiplied(
                (base_r * 0.45 + 140.0).min(255.0) as u8,
                (base_g * 0.45 + 150.0).min(255.0) as u8,
                (base_b * 0.45 + 175.0).min(255.0) as u8,
                rim_alpha,
            ),
        ),
    );

    // Active swatch micro-label in top-left corner of preview stage
    painter.text(
        pos2(rect.min.x + 6.0, rect.min.y + 4.0),
        Align2::LEFT_TOP,
        swatch_name,
        egui::FontId::proportional(9.5),
        STUDIO_OBSIDIAN_TEXT_MUTED,
    );
}

/// Compact horizontal dark-glass scrub bar for Shader Preview PBR channels (NO rotary knobs).
/// Supports horizontal drag (`Shift` = fine scrub), direct click, and double-click reset.
fn render_material_scrub_bar(
    ui: &mut Ui,
    label: &str,
    glyph: Option<&str>,
    value: &mut f32,
    default_val: f32,
    accent: Color32,
) -> bool {
    let width = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 18.0), Sense::click_and_drag());
    let mut changed = false;

    if resp.double_clicked() {
        if (*value - default_val).abs() > 1e-4 {
            *value = default_val;
            changed = true;
        }
    } else if resp.dragged() {
        let fine = if ui.input(|i| i.modifiers.shift) {
            0.2
        } else {
            1.0
        };
        let dx = resp.drag_delta().x;
        if dx.abs() > 0.0 {
            let next = (*value + (dx / rect.width().max(1.0)) * fine).clamp(0.0, 1.0);
            if (next - *value).abs() > 1e-4 {
                *value = next;
                changed = true;
            }
        }
    } else if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let ratio = ((pos.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0);
        if (ratio - *value).abs() > 1e-4 {
            *value = ratio;
            changed = true;
        }
    }

    let t = value.clamp(0.0, 1.0);
    let painter = ui.painter();
    let track_bg = if resp.hovered() || resp.dragged() {
        SEXOS_GLASS_HOVER
    } else {
        SEXOS_GLASS_BG
    };
    painter.rect_filled(rect, CornerRadius::same(6), track_bg);

    // Filled horizontal bar
    let fill_w = (rect.width() * t).max(0.0);
    if fill_w > 1.0 {
        let fill_rect = Rect::from_min_size(rect.min, vec2(fill_w, rect.height()));
        painter.rect_filled(
            fill_rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 68),
        );
        // Crisp leading edge indicator
        let edge_x = (rect.min.x + fill_w - 1.5).clamp(rect.min.x + 1.0, rect.max.x - 2.0);
        painter.rect_filled(
            Rect::from_min_size(
                pos2(edge_x, rect.min.y + 3.0),
                vec2(2.0, rect.height() - 6.0),
            ),
            CornerRadius::same(1),
            accent,
        );
    }

    // Label left, numeric value right
    painter.text(
        pos2(rect.min.x + 6.0, rect.center().y),
        Align2::LEFT_CENTER,
        glyph.unwrap_or(label),
        egui::FontId::proportional(if glyph.is_some() { 14.0 } else { 10.0 }),
        if resp.hovered() || resp.dragged() {
            Color32::WHITE
        } else {
            STUDIO_OBSIDIAN_TEXT_NORMAL
        },
    );
    painter.text(
        pos2(rect.max.x - 6.0, rect.center().y),
        Align2::RIGHT_CENTER,
        format!("{:.2}", t),
        egui::FontId::proportional(10.0),
        STUDIO_OBSIDIAN_TEXT_MUTED,
    );

    resp.widget_info(|| egui::WidgetInfo::slider(ui.is_enabled(), f64::from(t), label));
    resp.on_hover_text(format!(
        "{label}: {:.2} (drag horizontally, Shift = fine, double-click = reset)",
        t
    ));

    changed
}

/// Keep the command input and quick actions below the two scrollable editors.
fn render_debug_split(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let split_h = (ui.available_height() - 77.0).max(60.0);
    let half_w = ((ui.available_width() - 10.0) * 0.5).max(120.0);
    let size = vec2(half_w, split_h);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        editor_pane(ui, "wc_debugger", size, vec2(870.0, 200.0), |ui| {
            debugger::show(app, ui)
        });
        editor_pane(ui, "wc_console", size, vec2(340.0, 56.0), |ui| {
            console::show(app, ui)
        });
    });
    ui.add_space(4.0);
    crate::worldcraft::console_cmd::render_cmd_bar_inline(app, ui);
}

/// Pops the current Worldcraft studio tray tab into the classic `StudioObsidian` IDE shell.
fn pop_tray_to_ide(app: &mut ForeplayEditorApp, tab: StudioTrayTab) {
    app.worldcraft.active_tray = None;
    app.worldcraft.shell = WorkspaceShell::StudioObsidian;

    match tab {
        StudioTrayTab::AddCatalog => {
            app.set_workspace(EditorWorkspace::AssetLib);
        }
        StudioTrayTab::Animation => {
            app.bottom_panel_state.active_tab = BottomPanelTab::Animation;
            app.bottom_panel_state.is_expanded = true;
        }
        StudioTrayTab::Shader => {
            app.bottom_panel_state.active_tab = BottomPanelTab::ShaderEditor;
            app.bottom_panel_state.is_expanded = true;
        }
        StudioTrayTab::Audio => {
            app.bottom_panel_state.active_tab = BottomPanelTab::AudioMixer;
            app.bottom_panel_state.is_expanded = true;
        }
        StudioTrayTab::Script => {
            app.set_workspace(EditorWorkspace::Script);
        }
        StudioTrayTab::Debug => {
            app.bottom_panel_state.active_tab = BottomPanelTab::Debugger;
            app.bottom_panel_state.is_expanded = true;
        }
        StudioTrayTab::AiAgent => {
            app.bottom_panel_state.active_tab = BottomPanelTab::AiHarness;
            app.bottom_panel_state.is_expanded = true;
        }
    }
}

fn drawer_subtitle(tab: StudioTrayTab) -> &'static str {
    match tab {
        StudioTrayTab::AddCatalog => "Assets, project files and surface swatches",
        StudioTrayTab::Animation => "Timeline, curves and state machines",
        StudioTrayTab::Shader => "Material preview, shader graph and WGSL",
        StudioTrayTab::Audio => "Mixer, spectrum and adaptive stems",
        StudioTrayTab::Script => "GDScript, diagnostics and scene source",
        StudioTrayTab::Debug => "Profiler, breakpoints and console",
        StudioTrayTab::AiAgent => "Local prompt preview and session actions",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worldcraft::{AssetGenreCategory, install_icons, outliner_peek};
    use egui::{Context, Event, FullOutput, PointerButton, Pos2, RawInput};

    fn frame(
        ctx: &Context,
        app: &mut ForeplayEditorApp,
        viewport: Rect,
        events: Vec<Event>,
    ) -> FullOutput {
        let input = RawInput {
            screen_rect: Some(viewport),
            events,
            ..Default::default()
        };
        crate::worldcraft::run_test_ui(ctx, input, |ui| {
            outliner_peek::render_outliner_peek(app, ui, viewport);
            render_studio_tray(app, ui, viewport);
        })
    }

    fn area(ctx: &Context, name: &str) -> Rect {
        ctx.memory(|m| m.area_rect(Id::new(name)))
            .expect("missing Worldcraft area")
    }

    fn text_center(frame: &FullOutput, area: Rect, label: &str) -> Option<Pos2> {
        frame.shapes.iter().find_map(|s| {
            let egui::Shape::Text(text) = &s.shape else {
                return None;
            };
            let center = text.pos + text.galley.size() * 0.5;
            (text.galley.text() == label && area.contains(center) && s.clip_rect.contains(center))
                .then_some(center)
        })
    }

    fn click(ctx: &Context, app: &mut ForeplayEditorApp, viewport: Rect, at: Pos2) {
        for pressed in [true, false] {
            let events = vec![
                Event::PointerMoved(at),
                Event::PointerButton {
                    pos: at,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Default::default(),
                },
            ];
            frame(ctx, app, viewport, events);
        }
    }

    fn click_text(
        ctx: &Context,
        app: &mut ForeplayEditorApp,
        viewport: Rect,
        panel: &str,
        text: &str,
    ) {
        frame(ctx, app, viewport, vec![]);
        let output = frame(ctx, app, viewport, vec![]);
        let target = text_center(&output, area(ctx, panel), text)
            .unwrap_or_else(|| panic!("Missing {:?} in {panel}", text));
        click(ctx, app, viewport, target);
    }

    #[test]
    fn worldcraft_dock_and_catalog_use_embedded_glyphs() {
        let ctx = Context::default();
        install_icons(&ctx);
        let _ = crate::worldcraft::run_test_ui(&ctx, RawInput::default(), |ui| {
            ui.fonts_mut(|fonts| {
                let font = egui::FontId::proportional(16.0);
                let tabs = StudioTrayTab::ALL.into_iter().map(tab_descriptor);
                let assets = add_catalog::CATALOG_ITEMS
                    .iter()
                    .map(|item| (icon(item.icon), item.title));
                for (glyph, label) in tabs.chain(assets) {
                    assert_ne!(glyph, "?", "unknown glyph for {label}");
                    assert!(fonts.has_glyphs(&font, glyph), "missing glyph for {label}");
                }
            });
        });
    }

    #[test]
    fn worldcraft_dock_specialist_actions_share_state_and_preview_stays_local() {
        let viewport = Rect::from_min_size(Pos2::ZERO, vec2(960.0, 600.0));
        let drawer = "worldcraft_studio_tray_drawer";
        for symbolic in [true, false] {
            let ctx = Context::default();
            install_icons(&ctx);
            crate::theme::apply_sexos_dark_glass_theme(&ctx);
            let mut app = ForeplayEditorApp::new("Specialists");
            app.worldcraft.symbolic = symbolic;
            app.worldcraft.active_tray = Some(StudioTrayTab::Animation);
            let playing = app.animation_state.is_playing;
            let glyph = if playing { icon("pause") } else { icon("play") };
            click_text(&ctx, &mut app, viewport, drawer, glyph);
            assert_ne!(app.animation_state.is_playing, playing);
            app.worldcraft.symbolic = !symbolic;
            click_text(&ctx, &mut app, viewport, drawer, icon("square"));
            assert!(!app.animation_state.is_playing);

            app.worldcraft.active_tray = Some(StudioTrayTab::Shader);
            click_text(&ctx, &mut app, viewport, drawer, icon("braces"));
            assert_eq!(
                app.shader_editor_state.view_mode,
                shader_editor::ShaderViewMode::WgslCompiled
            );

            app.worldcraft.active_tray = Some(StudioTrayTab::Debug);
            click_text(&ctx, &mut app, viewport, drawer, icon("monitor-dot"));
            assert_eq!(
                app.debugger_state.active_subtab,
                debugger::DebuggerSubtab::RemotePieIpc
            );

            app.worldcraft.active_tray = Some(StudioTrayTab::Script);
            let logs = app.console_logs.len();
            click_text(&ctx, &mut app, viewport, drawer, icon("clipboard-check"));
            assert_eq!(app.console_logs.len(), logs + 1);
            let output = frame(&ctx, &mut app, viewport, vec![]);
            assert!(text_center(&output, area(&ctx, drawer), icon("clipboard-copy")).is_some());
            let before = app.debugger_state.breakpoints.clone();
            click_text(&ctx, &mut app, viewport, drawer, "2");
            assert!(
                app.debugger_state
                    .breakpoints
                    .iter()
                    .any(|(_, line)| *line == 2)
            );
            click_text(&ctx, &mut app, viewport, drawer, "2");
            assert_eq!(app.debugger_state.breakpoints, before);

            app.worldcraft.active_tray = Some(StudioTrayTab::AiAgent);
            app.ai_harness_state.prompt_input = "Show \"Bridge\"\nScene".into();
            let history = app.command_history_count;
            click_text(&ctx, &mut app, viewport, drawer, icon("file-json"));
            let receipt: serde_json::Value =
                serde_json::from_str(&app.ai_harness_state.json_output_buffer).unwrap();
            assert_eq!(receipt["status"], "local_preview");
            assert_eq!(receipt["prompt"], app.ai_harness_state.prompt_input);
            assert!(receipt.get("ticks_verified").is_none());
            assert_eq!(app.command_history_count, history);
        }
    }

    #[test]
    fn worldcraft_dock_catalog_and_outliner_edits_are_undoable_in_both_modes() {
        use foreplay_ir::IrValue;
        let viewport = Rect::from_min_size(Pos2::ZERO, vec2(960.0, 600.0));
        for symbolic in [true, false] {
            let ctx = Context::default();
            install_icons(&ctx);
            let mut app = ForeplayEditorApp::new("Catalog");
            app.worldcraft.symbolic = symbolic;
            app.worldcraft.outliner_open = true;
            app.worldcraft.active_tray = Some(StudioTrayTab::AddCatalog);
            app.worldcraft.active_swatch_idx = 3;
            app.worldcraft.catalog_search = "quarter".into();
            app.worldcraft.outliner_filter = "QuarterPipe".into();
            let drawer = "worldcraft_studio_tray_drawer";
            let outliner = "worldcraft_outliner_peek";
            let count = app.session.tree.active_scene.nodes.len();
            click_text(&ctx, &mut app, viewport, drawer, icon("move-up-right"));
            assert_eq!(
                app.worldcraft.catalog_category,
                AssetGenreCategory::SkateAndFun
            );
            click_text(&ctx, &mut app, viewport, drawer, "Quarter Pipe");
            let id = app.selected_node.expect("asset selected on spawn");
            let node = &app.session.tree.active_scene.nodes[&id];
            assert_eq!(
                node.properties["surface_swatch"],
                IrValue::String(SURFACE_SWATCHES[3].1.into())
            );
            assert!(node.groups.iter().any(|group| group == "grindable"));

            click_text(&ctx, &mut app, viewport, outliner, icon("eye"));
            assert_eq!(
                app.session.tree.active_scene.nodes[&id].properties["visible"],
                IrValue::Bool(false)
            );
            click_text(&ctx, &mut app, viewport, outliner, icon("copy"));
            let copy = app.selected_node.expect("copy selected");
            assert_ne!(copy, id);
            assert_eq!(app.session.tree.active_scene.nodes.len(), count + 2);
            app.worldcraft.outliner_filter = "_copy".into();
            app.worldcraft.symbolic = !symbolic;
            click_text(&ctx, &mut app, viewport, outliner, icon("trash-2"));
            assert!(!app.session.tree.active_scene.nodes.contains_key(&copy));
            app.undo();
            assert!(app.session.tree.active_scene.nodes.contains_key(&copy));
            app.undo();
            app.undo();
            app.undo();
            assert_eq!(app.session.tree.active_scene.nodes.len(), count);
        }
    }

    #[test]
    fn worldcraft_dock_actions_and_geometry_survive_label_toggles() {
        let ctx = Context::default();
        install_icons(&ctx);
        let mut app = ForeplayEditorApp::new("Dock");
        app.populate_starter_scene();
        app.worldcraft.outliner_open = true;
        app.worldcraft.catalog_search = "quarter".into();
        app.worldcraft.catalog_category = AssetGenreCategory::SkateAndFun;
        app.worldcraft.active_swatch_idx = 3;
        let viewport = Rect::from_min_size(Pos2::ZERO, vec2(960.0, 600.0));
        for symbolic in [true, false] {
            app.worldcraft.symbolic = symbolic;
            for tab in StudioTrayTab::ALL {
                // egui Areas use a sizing pass before the first visible pass.
                frame(&ctx, &mut app, viewport, vec![]);
                let output = frame(&ctx, &mut app, viewport, vec![]);
                let dock = area(&ctx, "worldcraft_studio_tray_dock");
                assert_eq!(dock.width() < 300.0, symbolic, "{dock:?}");
                let (glyph, label) = tab_descriptor(tab);
                assert_eq!(
                    text_center(&output, dock, label).is_some(),
                    !symbolic,
                    "{tab:?}"
                );
                let at = text_center(&output, dock, glyph).expect("missing dock icon");
                click(&ctx, &mut app, viewport, at);
                assert_eq!(app.worldcraft.active_tray, Some(tab));
                app.worldcraft.symbolic = !symbolic;
                frame(&ctx, &mut app, viewport, vec![]);
                frame(&ctx, &mut app, viewport, vec![]);
                let drawer = area(&ctx, "worldcraft_studio_tray_drawer");
                let outliner = area(&ctx, "worldcraft_outliner_peek");
                let dock = area(&ctx, "worldcraft_studio_tray_dock");
                assert!(viewport.contains_rect(dock));
                assert!(viewport.contains_rect(drawer));
                assert!(
                    outliner.bottom() < drawer.top(),
                    "{tab:?} {outliner:?} overlaps {drawer:?}"
                );
                assert!(
                    drawer.bottom() < dock.top(),
                    "{tab:?} {drawer:?} overlaps {dock:?}"
                );
                assert_eq!(app.worldcraft.active_tray, Some(tab));
                app.worldcraft.symbolic = symbolic;
                frame(&ctx, &mut app, viewport, vec![]);
                frame(&ctx, &mut app, viewport, vec![]);
                click(&ctx, &mut app, viewport, at);
                assert_eq!(app.worldcraft.active_tray, None);
            }
        }
        assert_eq!(app.worldcraft.catalog_search, "quarter");
        assert_eq!(
            app.worldcraft.catalog_category,
            AssetGenreCategory::SkateAndFun
        );
        assert_eq!(app.worldcraft.active_swatch_idx, 3);
    }
}
