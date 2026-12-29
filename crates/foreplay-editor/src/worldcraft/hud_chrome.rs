//! Worldcraft's tool rail, context controls and transport.
//!
//! One control dispatches each command in either presentation. The compact
//! presentation removes captions but retains accessible names, help, scene
//! identifiers and measurement units. All scene changes use EditorCommand.

use std::collections::BTreeMap;

use egui::{
    Align2, Area, Color32, CornerRadius, FontId, Id, Order, Popup, PopupCloseBehavior, Pos2, Rect,
    Response, Sense, Stroke, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_polyamour::{SculptBrush, SubObjectMode};

use crate::camera::GizmoMode;
use crate::modals::ActiveModal;
use crate::tabs::console::LogLevel;
use crate::tabs::polyamour_model::PolyamourMode;
use crate::tabs::viewport_3d::{self, ViewMode3D};
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, COLOR_ERROR_RED,
    COLOR_WARN_YELLOW, SEXOS_GLASS_CARD, SEXOS_GLASS_HOVER, STUDIO_OBSIDIAN_ACCENT,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::worldcraft::state::{
    InspectorDepth, SURFACE_SWATCHES, ScalabilityPreset, SplineToolKind, StudioTrayTab,
    TargetPlatformPreview, WorkspaceShell, WorldcraftMode,
};
use crate::worldcraft::symbolic_widgets::{sexos_glass_frame, sexos_pill_frame};
use crate::worldcraft::{icon, inspector_card, outliner_peek, studio_tray};
use crate::{EditorWorkspace, ForeplayEditorApp};

const EDGE: f32 = 12.0;
const GAP: f32 = 4.0;
const CHIP_HEIGHT: f32 = 28.0;
const ICON_WIDTH: f32 = 32.0;
const RAIL_TOP: f32 = 56.0;

/// From the viewport's left edge, including both rail frame margins.
pub fn rail_right(symbolic: bool) -> f32 {
    EDGE + 12.0 + if symbolic { 34.0 } else { 103.0 }
}

/// The control's identity and semantics are independent of its caption.
struct Control<'a> {
    glyph: &'a str,
    caption: &'a str,
    help: &'a str,
    active: bool,
    accent: Color32,
}

impl<'a> Control<'a> {
    fn new(glyph: &'a str, caption: &'a str, help: &'a str) -> Self {
        Self {
            glyph,
            caption,
            help,
            active: false,
            accent: STUDIO_OBSIDIAN_ACCENT,
        }
    }

    fn accent(self, accent: Color32, active: bool) -> Self {
        Self {
            active,
            accent,
            ..self
        }
    }

    fn show(&self, ui: &mut Ui, symbolic: bool) -> Response {
        let width = if symbolic {
            ICON_WIDTH
        } else {
            let text = ui.painter().layout_no_wrap(
                self.caption.to_owned(),
                FontId::proportional(11.5),
                STUDIO_OBSIDIAN_TEXT_NORMAL,
            );
            ICON_WIDTH + 5.0 + text.size().x
        };
        self.sized(ui, symbolic, width, CHIP_HEIGHT, None)
    }

    fn sized(
        &self,
        ui: &mut Ui,
        symbolic: bool,
        width: f32,
        height: f32,
        id: Option<Id>,
    ) -> Response {
        let (auto, rect) = ui.allocate_space(Vec2::new(width, height));
        let response = ui.interact(rect, id.unwrap_or(auto), Sense::click());
        response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::Button,
                ui.is_enabled(),
                self.active,
                self.help,
            )
        });
        if ui.is_rect_visible(rect) {
            let p = ui.painter_at(rect);
            let emphasized = response.hovered() || response.has_focus();
            let radius = CornerRadius::same(8);
            let fill = if self.active {
                self.accent
                    .gamma_multiply(if emphasized { 0.39 } else { 0.25 })
            } else if emphasized {
                SEXOS_GLASS_HOVER
            } else {
                SEXOS_GLASS_CARD
            };
            p.rect_filled(rect, radius, fill);
            if response.has_focus() {
                p.rect_stroke(
                    rect,
                    radius,
                    Stroke::new(1.2, self.accent),
                    egui::StrokeKind::Inside,
                );
            }
            // Redundant active marker so selection doesn't rely on color.
            if self.active {
                let c = rect.center_bottom() - Vec2::new(0.0, 1.5);
                p.line_segment(
                    [c - Vec2::new(5.0, 0.0), c + Vec2::new(5.0, 0.0)],
                    Stroke::new(1.5, self.accent),
                );
            }
            let ink = if emphasized || self.active {
                Color32::WHITE
            } else {
                STUDIO_OBSIDIAN_TEXT_NORMAL
            };
            let glyph_center = if symbolic {
                rect.center()
            } else {
                rect.left_center() + Vec2::new(16.0, 0.0)
            };
            p.text(
                glyph_center,
                Align2::CENTER_CENTER,
                self.glyph,
                FontId::proportional(16.0),
                ink,
            );
            if !symbolic {
                let mut job = egui::text::LayoutJob::simple_singleline(
                    self.caption.to_owned(),
                    FontId::proportional(11.5),
                    ink,
                );
                job.wrap.max_width = (width - 36.0).max(1.0);
                job.wrap.max_rows = 1;
                let galley = p.layout_job(job);
                p.galley(
                    rect.left_center() + Vec2::new(30.0, -0.5 * galley.size().y),
                    galley,
                    ink,
                );
            }
        }
        response
            .on_disabled_hover_text(self.help)
            .on_hover_text(self.help)
    }
}

fn popup(button: &Response, requested_width: f32, content: impl FnOnce(&mut Ui)) {
    let rect = button.ctx.content_rect();
    let width = requested_width.min((rect.width() - 36.0).max(1.0));
    // A shared corner marker distinguishes menus from one-click actions.
    let br = button.rect.right_bottom() - Vec2::splat(4.0);
    button
        .ctx
        .layer_painter(button.layer_id)
        .with_clip_rect(button.interact_rect)
        .add(egui::Shape::convex_polygon(
            vec![br, br - Vec2::new(5.0, 0.0), br - Vec2::new(0.0, 5.0)],
            STUDIO_OBSIDIAN_TEXT_MUTED,
            Stroke::NONE,
        ));
    Popup::from_toggle_button_response(button)
        .gap(6.0)
        .width(width + 20.0)
        .frame(sexos_glass_frame())
        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_width(width);
            egui::ScrollArea::vertical()
                .max_height((rect.height() - 88.0).max(50.0))
                .show(ui, content);
        });
}

/// The rail uses the same shortcuts and tool order at all widths. When the
/// side panels leave too little room, the active tool opens its controls as
/// a flyout instead of painting the controls behind an inspector.
pub fn render_mode_rail(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport: Rect) {
    let symbolic = app.worldcraft.symbolic;
    let left = rail_right(symbolic);
    let has_tree = app.worldcraft.outliner_open || app.worldcraft.outliner_pinned;
    let tree = if has_tree {
        outliner_peek::reserved_width(symbolic)
    } else {
        0.0
    };
    let ribbon_x = viewport.left() + left + tree + 8.0;
    let room = viewport.right() - inspector_card::reserved_width(app, viewport) - ribbon_x - 12.0;
    let bottom = viewport.bottom()
        - studio_tray::reserved_height(app.worldcraft.active_tray, viewport.height());
    let top = viewport.top() + RAIL_TOP;
    let available_height = (bottom - top - 20.0).max(34.0);
    // Keep the last mode fully clickable at 960 × 600 with a drawer open.
    let rows = WorldcraftMode::ALL.len() as f32;
    let row_height = ((available_height - GAP * (rows - 1.0)) / rows)
        .floor()
        .clamp(CHIP_HEIGHT, 34.0);
    // At the desktop minimum (960 × 600) even with both side panels and a
    // drawer, labels can wrap within the remaining space. Only use a flyout
    // below that when there isn't room for the longest single tool.
    let needs_flyout = room < 165.0
        || available_height < 180.0
        || app.worldcraft.quad_viewport
        || app.worldcraft.world_settings_open
        || app.worldcraft.hud_designer_open
        || app.worldcraft.pilot_actor.is_some();
    let mut active_response = None;
    Area::new(Id::new("worldcraft_mode_rail"))
        .order(Order::Foreground)
        .movable(false)
        .fixed_pos(Pos2::new(viewport.left() + EDGE, top))
        .show(ui.ctx(), |ui| {
            sexos_glass_frame()
                .inner_margin(egui::Margin::symmetric(6, 8))
                .show(ui, |ui| {
                    ui.set_width(left - EDGE - 12.0);
                    egui::ScrollArea::vertical()
                        .max_height(available_height)
                        .scroll_bar_visibility(
                            egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                        )
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = GAP;
                            for mode in WorldcraftMode::ALL {
                                let response =
                                    Control::new(mode.glyph(), mode.label(), mode.tooltip())
                                        .accent(mode.accent(), app.worldcraft.mode == mode)
                                        .sized(
                                            ui,
                                            symbolic,
                                            left - EDGE - 12.0,
                                            row_height,
                                            Some(Id::new(("worldcraft_mode", mode))),
                                        );
                                if response.clicked() {
                                    app.worldcraft.mode = mode;
                                }
                                if app.worldcraft.mode == mode {
                                    active_response = Some(response);
                                }
                            }
                        });
                });
        });
    let Some(source) = active_response else {
        return;
    };
    if needs_flyout {
        popup(&source, if symbolic { 258.0 } else { 342.0 }, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::splat(GAP);
                render_mode_context_controls(app, ui, viewport);
            });
        });
    } else {
        let y = source.rect.top().min(bottom - 36.0).max(top);
        Area::new(Id::new(("worldcraft_mode_subpill", app.worldcraft.mode)))
            .order(Order::Foreground)
            .movable(false)
            .fixed_pos(Pos2::new(ribbon_x, y))
            .constrain_to(Rect::from_min_max(
                Pos2::new(ribbon_x, top),
                Pos2::new(ribbon_x + room, bottom),
            ))
            .show(ui.ctx(), |ui| {
                sexos_pill_frame().show(ui, |ui| {
                    ui.set_max_width(room - 16.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
                        render_mode_context_controls(app, ui, viewport);
                    });
                });
            });
    }
}

fn render_mode_context_controls(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport: Rect) {
    let symbolic = app.worldcraft.symbolic;
    let accent = app.worldcraft.mode.accent();
    match app.worldcraft.mode {
        WorldcraftMode::SelectTransform => {
            for (mode, glyph, label, help) in [
                (
                    GizmoMode::Select,
                    icon("mouse-pointer-2"),
                    "Select",
                    "Select Tool (Q)",
                ),
                (
                    GizmoMode::Translate,
                    icon("move"),
                    "Move",
                    "Translate Gizmo (W)",
                ),
                (
                    GizmoMode::Rotate,
                    icon("rotate-3d"),
                    "Rotate",
                    "Rotate Gizmo (E)",
                ),
                (
                    GizmoMode::Scale,
                    icon("scaling"),
                    "Scale",
                    "Scale Gizmo (R)",
                ),
            ] {
                if Control::new(glyph, label, help)
                    .accent(accent, app.gizmo_mode == mode)
                    .show(ui, symbolic)
                    .clicked()
                {
                    app.gizmo_mode = mode;
                }
            }
        }
        WorldcraftMode::SculptPolyamour => {
            for (mode, glyph, label) in [
                (SubObjectMode::Vertex, icon("dot"), "Vertex"),
                (SubObjectMode::Edge, icon("git-commit-horizontal"), "Edge"),
                (SubObjectMode::Face, icon("square"), "Face"),
            ] {
                let active = app.polyamour_state.subobject_mode == mode
                    && app.polyamour_state.mode != PolyamourMode::Sculpt;
                if Control::new(glyph, label, &format!("{label} selection"))
                    .accent(accent, active)
                    .show(ui, symbolic)
                    .clicked()
                {
                    app.polyamour_state.mode = PolyamourMode::EditMode;
                    app.polyamour_state.subobject_mode = mode;
                }
            }
            pill_divider(ui);
            for (brush, glyph, label) in [
                (SculptBrush::Grab, icon("hand"), "Grab"),
                (SculptBrush::ClayStrips, icon("layers-2"), "Clay"),
                (SculptBrush::Crease, icon("fold-vertical"), "Crease"),
                (SculptBrush::Smooth, icon("waves"), "Smooth"),
            ] {
                let active = app.polyamour_state.mode == PolyamourMode::Sculpt
                    && app.polyamour_state.sculpt_brush == brush;
                if Control::new(glyph, label, &format!("Polyamour sculpt brush · {label}"))
                    .accent(CHROMA_CORAL_3D, active)
                    .show(ui, symbolic)
                    .clicked()
                {
                    app.polyamour_state.mode = PolyamourMode::Sculpt;
                    app.polyamour_state.sculpt_brush = brush;
                }
            }
        }
        WorldcraftMode::SplinesPaths => {
            for tool in SplineToolKind::ALL {
                let glyph = match tool {
                    SplineToolKind::GrindRail => icon("train-track"),
                    SplineToolKind::TrafficFlowLane => icon("route"),
                    SplineToolKind::WebSwingArc => icon("spline"),
                    SplineToolKind::PcgScatterPath => icon("scatter-chart"),
                    SplineToolKind::TileMapBrush => icon("grid-3x3"),
                };
                if Control::new(glyph, tool.label(), tool.label())
                    .accent(accent, app.worldcraft.spline_tool == tool)
                    .show(ui, symbolic)
                    .clicked()
                {
                    app.worldcraft.spline_tool = tool;
                }
            }
            pill_divider(ui);
            if Control::new(icon("plus"), "Spawn spline", "Create a spline or path node")
                .accent(CHROMA_MINT_UI, true)
                .show(ui, symbolic)
                .clicked()
            {
                spawn_spline_node(app);
            }
            if Control::new(icon("route"), "Draw road", "Draw or edit a terrain road")
                .accent(accent, app.road_tool.is_open())
                .show(ui, symbolic)
                .clicked()
            {
                super::road_tool::begin(app);
            }
        }
        WorldcraftMode::MaterialsShaders => {
            for (idx, (name, hex, color)) in SURFACE_SWATCHES.iter().enumerate() {
                let active = app.worldcraft.active_swatch_idx == idx;
                let (rect, response) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
                let help = format!("Paint surface · {name} ({hex})");
                response.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::WidgetType::Button,
                        ui.is_enabled(),
                        active,
                        &help,
                    )
                });
                if response.clicked() {
                    app.worldcraft.active_swatch_idx = idx;
                    apply_surface_swatch(app, name, hex);
                }
                if ui.is_rect_visible(rect) {
                    let p = ui.painter_at(rect);
                    if active || response.hovered() || response.has_focus() {
                        p.circle_stroke(
                            rect.center(),
                            10.0,
                            Stroke::new(
                                1.5,
                                if active {
                                    Color32::WHITE
                                } else {
                                    STUDIO_OBSIDIAN_TEXT_MUTED
                                },
                            ),
                        );
                    }
                    p.circle_filled(rect.center(), 7.5, *color);
                }
                response.on_hover_text(help);
            }
            pill_divider(ui);
            tray_control(
                app,
                ui,
                StudioTrayTab::Shader,
                icon("blend"),
                "Shader graph",
                "Open WGSL shader graph",
            );
        }
        WorldcraftMode::AssignLogic => {
            if app.selected_node.is_some()
                && Control::new(
                    icon("crosshair"),
                    "Pick receiver",
                    "Pick a signal target on the canvas or in the outliner (Esc cancels)",
                )
                .accent(accent, app.worldcraft.receiver_source.is_some())
                .show(ui, symbolic)
                .clicked()
            {
                super::toggle_receiver_pick(app);
            }
            if Control::new(icon("cable"), "3D wires", "Toggle 3D signal wires")
                .accent(accent, app.worldcraft.show_3d_wires)
                .show(ui, symbolic)
                .clicked()
            {
                app.worldcraft.show_3d_wires = !app.worldcraft.show_3d_wires;
            }
            pill_divider(ui);
            if Control::new(
                icon("sliders-horizontal"),
                "Quick inspector",
                "Focus quick capability and FeelSpec inspector",
            )
            .accent(
                accent,
                app.worldcraft.inspector_depth == InspectorDepth::Quick,
            )
            .show(ui, symbolic)
            .clicked()
            {
                app.worldcraft.inspector_depth = InspectorDepth::Quick;
            }
        }
        WorldcraftMode::SequencerAudio => {
            tray_control(
                app,
                ui,
                StudioTrayTab::Animation,
                icon("clapperboard"),
                "Animation",
                "Open sequencer and keyframes",
            );
            tray_control(
                app,
                ui,
                StudioTrayTab::Audio,
                icon("audio-lines"),
                "Audio mixer",
                "Open spatial audio bus mixer",
            );
        }
        WorldcraftMode::AiAtlas => {
            if Control::new(icon("sparkles"), "Agent", "Toggle spatial MCP agent")
                .accent(CHROMA_MAGENTA_AI, app.worldcraft.spatial_agent.open)
                .show(ui, symbolic)
                .clicked()
            {
                app.worldcraft.spatial_agent.open = !app.worldcraft.spatial_agent.open;
                if app.worldcraft.spatial_agent.open {
                    app.worldcraft.spatial_agent.screen_anchor = viewport.center();
                }
            }
            if Control::new(
                icon("network"),
                "Atlas",
                "Open Semantic Atlas graph in Studio",
            )
            .show(ui, symbolic)
            .clicked()
            {
                app.worldcraft.shell = WorkspaceShell::StudioObsidian;
                app.set_workspace(EditorWorkspace::AtlasGraph);
            }
            if Control::new(
                icon("git-compare"),
                "Port Diff",
                "Open differential inspector in Studio",
            )
            .show(ui, symbolic)
            .clicked()
            {
                app.worldcraft.shell = WorkspaceShell::StudioObsidian;
                app.set_workspace(EditorWorkspace::PortDiff);
            }
            if Control::new(
                icon("package-open"),
                "Three.js export",
                "Open dual-target Rust and Three.js export",
            )
            .show(ui, symbolic)
            .clicked()
            {
                app.active_modal = Some(ActiveModal::ExportProject);
            }
        }
    }
}

fn tray_control(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    tab: StudioTrayTab,
    glyph: &str,
    label: &str,
    help: &str,
) {
    let open = app.worldcraft.active_tray == Some(tab);
    if Control::new(glyph, label, help)
        .accent(tab.accent(), open)
        .show(ui, app.worldcraft.symbolic)
        .clicked()
    {
        app.worldcraft.active_tray = (!open).then_some(tab);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Header {
    Scene,
    Outliner,
    Search,
    Undo,
    Redo,
    Snap,
    Space,
    Play,
    Pause,
    Step,
    Eject,
    Options,
    View,
    Studio,
    Presentation,
}

impl Header {
    /// Minimum set: scene tools, play, editing options, view and labels.
    /// The remaining buttons are shortcuts to controls that are always present
    /// in those popovers. Width decisions are shared by the two presentations.
    fn level(self, playing: bool) -> u8 {
        match self {
            Self::Scene | Self::Play | Self::Options | Self::View | Self::Presentation => 0,
            Self::Undo | Self::Redo => 1,
            Self::Pause if playing => 1,
            Self::Outliner | Self::Search => 2,
            Self::Studio => 3,
            Self::Space | Self::Snap => 4,
            Self::Pause | Self::Step | Self::Eject => {
                if playing {
                    3
                } else {
                    5
                }
            }
        }
    }
    fn width(self, symbolic: bool, tiny: bool) -> f32 {
        if tiny || (symbolic && self != Self::Scene) {
            return ICON_WIDTH;
        }
        match self {
            Self::Scene => 134.0,
            Self::View | Self::Snap | Self::Step | Self::Play | Self::Undo | Self::Redo => 68.0,
            Self::Studio | Self::Space | Self::Search => 76.0,
            Self::Eject | Self::Pause | Self::Options => 82.0,
            Self::Outliner | Self::Presentation => 88.0,
        }
    }
    fn control(self, app: &ForeplayEditorApp, viewport: Rect) -> Control<'_> {
        let wc = &app.worldcraft;
        match self {
            Self::Scene => {
                let title = app
                    .open_scenes
                    .get(app.active_scene_index)
                    .map(|d| d.title.as_str())
                    .unwrap_or("Scenes");
                Control::new(
                    icon("box"),
                    title,
                    "Scenes, new tab, world settings, HUD and console",
                )
            }
            Self::Outliner => {
                Control::new(icon("list-tree"), "Outliner", "Toggle scene outliner (O)").accent(
                    STUDIO_OBSIDIAN_ACCENT,
                    super::outliner_visible(app, viewport),
                )
            }
            Self::Search => Control::new(
                icon("search"),
                "Search",
                "Open command palette (⇧⌘P / Ctrl+Shift+P)",
            ),
            Self::Undo => Control::new(icon("undo-2"), "Undo", "Undo (⌘Z / Ctrl+Z)"),
            Self::Redo => Control::new(icon("redo-2"), "Redo", "Redo (⇧⌘Z / Ctrl+Shift+Z)"),
            Self::Snap => Control::new(icon("grid-3x3"), "Snap", "Toggle grid and angle snapping")
                .accent(CHROMA_MINT_UI, app.snap_enabled),
            Self::Space => {
                if app.is_local_transform {
                    Control::new(
                        icon("axis-3d"),
                        "Local",
                        "Local axes · switch to world space",
                    )
                    .accent(CHROMA_CYAN_2D, true)
                } else {
                    Control::new(icon("globe"), "World", "World axes · switch to local space")
                }
            }
            Self::Play => {
                if app.play_in_editor_running {
                    Control::new(icon("square"), "Stop", "Stop and restore pre-play snapshot")
                        .accent(COLOR_ERROR_RED, true)
                } else {
                    Control::new(icon("play"), "Play", "Play in editor with scene snapshot")
                        .accent(CHROMA_EMERALD_THREEJS, true)
                }
            }
            Self::Pause => {
                if app.play_in_editor_paused {
                    Control::new(icon("play"), "Resume", "Resume simulation")
                        .accent(COLOR_WARN_YELLOW, true)
                } else {
                    Control::new(icon("pause"), "Pause", "Pause simulation")
                }
            }
            Self::Step => Control::new(
                icon("step-forward"),
                "Step",
                "Advance one deterministic simulation tick",
            ),
            Self::Eject => {
                if wc.pie_ejected {
                    Control::new(
                        icon("user-round"),
                        "Possess",
                        "Possess player camera (Shift+F1)",
                    )
                    .accent(CHROMA_GOLD_POLYAMOUR, true)
                } else {
                    Control::new(icon("log-out"), "Eject", "Eject player camera (Shift+F1)")
                }
            }
            Self::Options => Control::new(
                icon("sliders-horizontal"),
                "Options",
                "Edit history, transform, snapping and simulation",
            ),
            Self::View => Control::new(
                icon("view"),
                "View",
                "Viewport, lenses, cameras, graphics and platform",
            ),
            Self::Studio => Control::new(
                icon("panels-top-left"),
                "Studio",
                "Switch to Studio Obsidian dockable editor (Tab)",
            ),
            Self::Presentation => {
                if wc.symbolic {
                    Control::new("Aa", "Labels", "Show expanded labels (\\)")
                } else {
                    Control::new(icon("shapes"), "Symbols", "Show symbols only (\\)")
                }
            }
        }
    }

    fn invoke(self, app: &mut ForeplayEditorApp, viewport: Rect) {
        match self {
            Self::Outliner => super::toggle_outliner(app, viewport),
            Self::Search => app.active_modal = Some(ActiveModal::CommandPalette),
            Self::Undo => app.undo(),
            Self::Redo => app.redo(),
            Self::Snap => app.snap_enabled = !app.snap_enabled,
            Self::Space => app.is_local_transform = !app.is_local_transform,
            Self::Play => {
                if app.play_in_editor_running {
                    app.pie_stop();
                    app.worldcraft.pie_ejected = false;
                } else {
                    app.pie_play()
                }
            }
            Self::Pause => app.pie_pause(),
            Self::Step => app.pie_step(),
            Self::Eject => app.worldcraft.pie_ejected = !app.worldcraft.pie_ejected,
            Self::Studio => app.worldcraft.shell = WorkspaceShell::StudioObsidian,
            Self::Presentation => app.worldcraft.symbolic = !app.worldcraft.symbolic,
            Self::Scene | Self::View | Self::Options => {
                unreachable!("popovers are opened by their Response")
            }
        }
    }

    fn shortcut(self, app: &mut ForeplayEditorApp, ui: &mut Ui) {
        let enabled = app.play_in_editor_running || !matches!(self, Self::Pause | Self::Eject);
        let clicked = ui
            .add_enabled_ui(enabled, |ui| {
                self.control(app, ui.ctx().content_rect())
                    .show(ui, app.worldcraft.symbolic)
                    .clicked()
            })
            .inner;
        if clicked {
            self.invoke(app, ui.ctx().content_rect());
            if matches!(self, Self::Studio | Self::Search) {
                ui.close();
            }
        }
    }
}

const BARS: [&[Header]; 3] = [
    &[Header::Scene, Header::Outliner, Header::Search],
    &[
        Header::Undo,
        Header::Redo,
        Header::Snap,
        Header::Space,
        Header::Play,
        Header::Pause,
        Header::Step,
        Header::Eject,
        Header::Options,
    ],
    &[Header::View, Header::Studio, Header::Presentation],
];

/// Measure the three groups before placing any egui areas. Reserve enough
/// space for the expanded form so toggling labels never removes a shortcut.
struct HeaderLayout {
    level: u8,
    tiny: bool,
    starts: [f32; 3],
    widths: [f32; 3],
}

impl HeaderLayout {
    fn new(viewport: Rect, symbolic: bool, playing: bool) -> Self {
        let widths_for = |level: u8, tiny: bool, symbolic: bool| {
            BARS.map(|group| {
                // 8px insets and no trailing item gap.
                group
                    .iter()
                    .filter(|item| item.level(playing) <= level)
                    .map(|item| item.width(symbolic, tiny) + GAP)
                    .sum::<f32>()
                    + 16.0
                    - GAP
            })
        };
        let available = viewport.width() - 2.0 * EDGE - 16.0;
        let level = (0..=4)
            .rev()
            .find(|&l| widths_for(l, false, false).iter().sum::<f32>() <= available);
        let tiny = level.is_none();
        let level = level.unwrap_or(0);
        let widths = widths_for(level, tiny, symbolic);
        let left = viewport.left() + EDGE;
        let right = viewport.right() - EDGE - widths[2];
        let first = left + widths[0] + 8.0;
        let last = right - 8.0 - widths[1];
        let center = (viewport.center().x - 0.5 * widths[1]).max(first).min(last);
        Self {
            level,
            tiny,
            starts: [left, center, right],
            widths,
        }
    }
}

pub fn render_top_transport_bar(app: &mut ForeplayEditorApp, ui: &mut Ui, viewport: Rect) {
    let symbolic = app.worldcraft.symbolic;
    let playing = app.play_in_editor_running;
    let plan = HeaderLayout::new(viewport, symbolic, playing);
    for (idx, group) in BARS.iter().enumerate() {
        Area::new(Id::new(("worldcraft_top_bar", idx)))
            .order(Order::Foreground)
            .movable(false)
            // We have already placed the groups against the current viewport.
            // egui's automatic clamp uses last frame's width after a resize.
            .constrain(false)
            .default_size(Vec2::new(plan.widths[idx], CHIP_HEIGHT + 8.0))
            .fixed_pos(Pos2::new(plan.starts[idx], viewport.top() + EDGE))
            .show(ui.ctx(), |ui| {
                sexos_pill_frame().show(ui, |ui| {
                    ui.set_width(plan.widths[idx] - 16.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = GAP;
                        for &action in *group {
                            if action.level(playing) > plan.level {
                                continue;
                            }
                            let id = if action == Header::Presentation {
                                Id::new("worldcraft_label_toggle")
                            } else {
                                Id::new(("worldcraft_header", action))
                            };
                            let width = action.width(symbolic, plan.tiny);
                            let response = action.control(app, viewport).sized(
                                ui,
                                width == ICON_WIDTH,
                                width,
                                CHIP_HEIGHT,
                                Some(id),
                            );
                            match action {
                                Header::Scene => {
                                    popup(&response, 278.0, |ui| scene_options(app, ui))
                                }
                                Header::Options => {
                                    popup(&response, 286.0, |ui| edit_options(app, ui))
                                }
                                Header::View => popup(&response, 290.0, |ui| view_options(app, ui)),
                                _ => {
                                    if response.clicked() {
                                        action.invoke(app, viewport);
                                    }
                                }
                            }
                        }
                    });
                });
            });
    }
}

fn scene_options(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let symbolic = app.worldcraft.symbolic;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        Header::Outliner.shortcut(app, ui);
        Header::Search.shortcut(app, ui);
        if Control::new(icon("globe"), "World", "World settings and data layers")
            .accent(CHROMA_EMERALD_THREEJS, app.worldcraft.world_settings_open)
            .show(ui, symbolic)
            .clicked()
        {
            app.worldcraft.world_settings_open = !app.worldcraft.world_settings_open;
            ui.close();
        }
        if Control::new(
            icon("monitor"),
            "HUD",
            "In-game HUD and 3D interface designer",
        )
        .accent(CHROMA_MINT_UI, app.worldcraft.hud_designer_open)
        .show(ui, symbolic)
        .clicked()
        {
            app.worldcraft.hud_designer_open = !app.worldcraft.hud_designer_open;
            ui.close();
        }
        if Control::new(
            icon("terminal"),
            "Console",
            "Toggle console command bar (~)",
        )
        .accent(CHROMA_AMBER_AUDIO, app.worldcraft.cmd_bar_open)
        .show(ui, symbolic)
        .clicked()
        {
            app.worldcraft.cmd_bar_open = !app.worldcraft.cmd_bar_open;
            ui.close();
        }
    });
    ui.separator();
    if ui.button("Project Manager…").clicked() {
        app.active_modal = Some(ActiveModal::ProjectManager);
        ui.close();
    }
    ui.horizontal(|ui| {
        if Control::new(icon("plus"), "New scene", "Open a new scene tab")
            .show(ui, symbolic)
            .clicked()
        {
            let name = format!("Scene_{}", app.open_scenes.len() + 1);
            app.open_or_switch_scene(name, None);
            ui.close();
        }
        ui.label(format!(
            "{} {}",
            icon("layers"),
            app.session.tree.active_scene.nodes.len()
        ))
        .on_hover_text("Scene node count");
    });
    let mut switch = None;
    for (idx, doc) in app.open_scenes.iter().enumerate() {
        if ui
            .add(egui::Button::selectable(app.active_scene_index == idx, &doc.title).truncate())
            .on_hover_text(format!("Switch to scene '{}'", doc.title))
            .clicked()
        {
            switch = Some(idx);
        }
    }
    if let Some(index) = switch {
        app.switch_to_scene_index(index);
        ui.close();
    }
}

fn edit_options(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        for action in [Header::Undo, Header::Redo, Header::Space, Header::Snap] {
            action.shortcut(app, ui);
        }
    });
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(icon("move")).on_hover_text("Grid step");
        compact_drag_pill(
            ui,
            &mut app.snap_step_translate,
            0.05..=10.0,
            0.05,
            "m",
            "Grid translate snap step",
        );
        ui.label(icon("rotate-3d")).on_hover_text("Rotation step");
        compact_drag_pill(
            ui,
            &mut app.snap_step_rotate_deg,
            1.0..=90.0,
            1.0,
            "°",
            "Rotation snap angle (degrees)",
        );
    });
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        for action in [Header::Pause, Header::Step, Header::Eject] {
            action.shortcut(app, ui);
        }
    });
}

fn view_options(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let symbolic = app.worldcraft.symbolic;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        Header::Studio.shortcut(app, ui);
        let piloting = app.worldcraft.pilot_actor.is_some();
        let can_pilot = piloting || app.selected_node.is_some();
        let help = if piloting {
            "Stop piloting actor camera"
        } else if can_pilot {
            "Pilot selected actor camera"
        } else {
            "Select a node to pilot its camera"
        };
        if ui
            .add_enabled_ui(can_pilot, |ui| {
                Control::new(icon("video"), "Pilot", help)
                    .accent(CHROMA_CORAL_3D, piloting)
                    .show(ui, symbolic)
                    .clicked()
            })
            .inner
        {
            app.worldcraft.pilot_actor = if piloting { None } else { app.selected_node };
            ui.close();
        }
        if Control::new(
            icon("grid-2x2"),
            "Quad",
            "Quad view · perspective, top, front and side",
        )
        .accent(CHROMA_CYAN_2D, app.worldcraft.quad_viewport)
        .show(ui, symbolic)
        .clicked()
        {
            app.worldcraft.quad_viewport = !app.worldcraft.quad_viewport;
        }
    });
    ui.horizontal_wrapped(|ui| {
        camera_speed_pill(ui, &mut app.worldcraft.camera_speed);
        sun_time_pill(ui, &mut app.worldcraft.sun_time_of_day);
    });
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(GAP);
        let lenses = &mut app.worldcraft.lenses;
        if Control::new(icon("sun"), "Lit", "Lit PBR AgX / path-trace lens")
            .accent(CHROMA_GOLD_POLYAMOUR, lenses.lit_path_trace)
            .show(ui, symbolic)
            .clicked()
        {
            lenses.lit_path_trace = !lenses.lit_path_trace;
            lenses.wire_meshlets = false;
            app.view_mode_3d = if lenses.lit_path_trace {
                ViewMode3D::LitPbrAgx
            } else {
                ViewMode3D::Unshaded
            };
        }
        if Control::new(
            icon("diamond"),
            "Wire",
            "Meshlets and wireframe topology lens",
        )
        .accent(CHROMA_CYAN_2D, lenses.wire_meshlets)
        .show(ui, symbolic)
        .clicked()
        {
            lenses.wire_meshlets = !lenses.wire_meshlets;
            lenses.lit_path_trace = !lenses.wire_meshlets;
            app.view_mode_3d = if lenses.wire_meshlets {
                ViewMode3D::Wireframe
            } else {
                ViewMode3D::LitPbrAgx
            };
        }
        for (glyph, name, help, value, color) in [
            (
                icon("shield"),
                "Collision",
                "Physics colliders",
                &mut lenses.colliders,
                CHROMA_MINT_UI,
            ),
            (
                icon("route"),
                "Navigation",
                "Navigation mesh and traffic flow lanes",
                &mut lenses.nav_flow_lanes,
                CHROMA_CORAL_3D,
            ),
            (
                icon("audio-lines"),
                "Audio",
                "Spatial audio radii",
                &mut lenses.audio_radii,
                CHROMA_AMBER_AUDIO,
            ),
            (
                icon("grid-3x3"),
                "Partition",
                "World partition streaming grid",
                &mut lenses.world_partition_grid,
                CHROMA_VIOLET_ANIM,
            ),
        ] {
            if Control::new(glyph, name, help)
                .accent(color, *value)
                .show(ui, symbolic)
                .clicked()
            {
                *value = !*value;
            }
        }
    });
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        let fps = app.fps.max(1.0);
        let timing = format!("{fps:.0} fps · {:.1} ms", 1000.0 / fps);
        let debug = app.worldcraft.active_tray == Some(StudioTrayTab::Debug);
        if Control::new(
            icon("activity"),
            &timing,
            "Toggle live debugger and profiler",
        )
        .accent(CHROMA_MINT_UI, debug)
        .show(ui, false)
        .clicked()
        {
            app.worldcraft.active_tray = (!debug).then_some(StudioTrayTab::Debug);
            ui.close();
        }
        let wc = &mut app.worldcraft;
        if Control::new(
            icon("gauge"),
            wc.scalability.label(),
            "Cycle graphics quality · Low, Medium, High, Path-Trace",
        )
        .accent(
            CHROMA_GOLD_POLYAMOUR,
            wc.scalability == ScalabilityPreset::PathTraced,
        )
        .show(ui, false)
        .clicked()
        {
            let all = ScalabilityPreset::ALL;
            let idx = all.iter().position(|p| *p == wc.scalability).unwrap_or(0);
            wc.scalability = all[(idx + 1) % all.len()];
        }
        if Control::new(
            icon("monitor"),
            wc.target_platform.label(),
            "Cycle preview platform · Native, Deck, WebGPU, SexOS",
        )
        .accent(
            CHROMA_CYAN_2D,
            wc.target_platform != TargetPlatformPreview::DesktopNative,
        )
        .show(ui, false)
        .clicked()
        {
            let all = TargetPlatformPreview::ALL;
            let idx = all
                .iter()
                .position(|p| *p == wc.target_platform)
                .unwrap_or(0);
            wc.target_platform = all[(idx + 1) % all.len()];
        }
    });
    ui.separator();
    let old = app.view_mode_3d;
    viewport_3d::view_options(app, ui);
    if old != app.view_mode_3d {
        app.worldcraft.lenses.lit_path_trace = matches!(
            app.view_mode_3d,
            ViewMode3D::LitNormal | ViewMode3D::LitPbrAgx
        );
        app.worldcraft.lenses.wire_meshlets = app.view_mode_3d == ViewMode3D::Wireframe;
    }
}

fn compact_drag_pill(
    ui: &mut Ui,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    speed: f32,
    suffix: &str,
    tooltip: &str,
) {
    ui.scope(|ui| {
        let widgets = &mut ui.visuals_mut().widgets;
        widgets.inactive.bg_fill = SEXOS_GLASS_CARD;
        widgets.inactive.weak_bg_fill = SEXOS_GLASS_CARD;
        widgets.inactive.bg_stroke = Stroke::NONE;
        widgets.hovered.bg_fill = SEXOS_GLASS_HOVER;
        widgets.hovered.weak_bg_fill = SEXOS_GLASS_HOVER;
        widgets.hovered.bg_stroke = Stroke::NONE;
        widgets.active.bg_stroke = Stroke::NONE;

        let dv = egui::DragValue::new(value)
            .range(range)
            .speed(speed)
            .suffix(suffix);
        ui.add(dv).on_hover_text(tooltip);
    });
}

fn sun_time_pill(ui: &mut Ui, hours_f32: &mut f32) {
    let clamped = hours_f32.rem_euclid(24.0);
    let total_mins = (clamped * 60.0).round() as u32 % (24 * 60);
    let hh = total_mins / 60;
    let mm = total_mins % 60;
    let text = format!("{} {hh:02}:{mm:02}", icon("sun"));

    let desired = Vec2::new(62.0, 24.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click_and_drag());

    if response.dragged() {
        let fine = if ui.input(|i| i.modifiers.shift) {
            0.02
        } else {
            0.08
        };
        *hours_f32 = (*hours_f32 + response.drag_delta().x * fine).clamp(0.0, 24.0);
    } else if response.double_clicked() {
        *hours_f32 = 16.5; // Golden hour default
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let bg = if response.dragged() || response.hovered() {
            SEXOS_GLASS_HOVER
        } else {
            SEXOS_GLASS_CARD
        };
        painter.rect_filled(rect, CornerRadius::same(10), bg);
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            text,
            FontId::monospace(11.0),
            CHROMA_GOLD_POLYAMOUR,
        );
    }

    response.on_hover_text("Scrub Sun Time-of-Day (00:00–24:00) • Double-click for Golden Hour");
}

fn camera_speed_pill(ui: &mut Ui, speed: &mut f32) {
    let text = format!("{} {:.1}", icon("video"), *speed);
    let desired = Vec2::new(56.0, 24.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click_and_drag());

    if response.dragged() {
        let step = if ui.input(|i| i.modifiers.shift) {
            0.05
        } else {
            0.25
        };
        *speed = (*speed + response.drag_delta().x * step).clamp(0.5, 100.0);
    } else if response.double_clicked() {
        *speed = 12.0;
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let bg = if response.dragged() || response.hovered() {
            SEXOS_GLASS_HOVER
        } else {
            SEXOS_GLASS_CARD
        };
        painter.rect_filled(rect, CornerRadius::same(10), bg);
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            text,
            FontId::monospace(11.0),
            STUDIO_OBSIDIAN_TEXT_NORMAL,
        );
    }

    response.on_hover_text("Scrub Viewport Camera Fly Speed • Double-click to reset (12.0)");
}

fn pill_divider(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(4.0, 16.0), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.center().x, rect.min.y + 1.0),
            Pos2::new(rect.center().x, rect.max.y - 1.0),
        ],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 22)),
    );
}

fn spawn_spline_node(app: &mut ForeplayEditorApp) {
    let next_index = app
        .session
        .tree
        .active_scene
        .nodes
        .keys()
        .map(|k| k.index)
        .max()
        .unwrap_or(0)
        + 1;
    let Some(node_id) = NodeId::new(next_index, 1) else {
        return;
    };

    let tool = app.worldcraft.spline_tool;
    let counter = app.worldcraft.spawn_counter;
    app.worldcraft.spawn_counter = counter.saturating_add(1);

    let (class_name, prefix, tag) = match tool {
        SplineToolKind::GrindRail => ("Path3D", "GrindRail", "grind_rail"),
        SplineToolKind::TrafficFlowLane => ("Path3D", "TrafficLane", "traffic_flow"),
        SplineToolKind::WebSwingArc => ("Path3D", "SwingArc", "web_swing"),
        SplineToolKind::PcgScatterPath => ("Path3D", "PcgScatter", "pcg_scatter"),
        SplineToolKind::TileMapBrush => ("TileMapLayer", "TileBrush", "tilemap_brush"),
    };

    let mut props = BTreeMap::new();
    props.insert("position".into(), IrValue::Vec3([0.0, 0.5, 0.0]));
    props.insert("scale".into(), IrValue::Vec3([1.0, 1.0, 1.0]));
    props.insert("rotation".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    props.insert("spline_kind".into(), IrValue::String(tag.into()));
    props.insert(
        "polyamour_primitive".into(),
        IrValue::String("SplineRail".into()),
    );

    let node = IrNode {
        id: node_id,
        name: format!("{prefix}_{counter}"),
        class_name: class_name.into(),
        parent: app.selected_node,
        instance_scene: None,
        properties: props,
        groups: vec![tag.into()],
    };

    app.execute_command(EditorCommand::InsertNode { node });
    app.selected_node = Some(node_id);
    app.log(
        LogLevel::Info,
        format!("Worldcraft: Spawned {} ({prefix}_{counter})", tool.label()),
    );
}

fn apply_surface_swatch(app: &mut ForeplayEditorApp, name: &str, hex: &str) {
    let Some(node_id) = app.selected_node else {
        app.log(
            LogLevel::Info,
            format!("Selected surface swatch '{name}' ({hex}) — select a node to paint"),
        );
        return;
    };

    let old_val = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_id)
        .and_then(|n| n.properties.get("material_albedo"))
        .cloned();

    app.execute_command(EditorCommand::SetProperty {
        node_id,
        key: "material_albedo".into(),
        old_value: old_val,
        new_value: Some(IrValue::String(hex.into())),
    });
    app.log(
        LogLevel::Info,
        format!("Worldcraft: Painted node {node_id:?} with '{name}' ({hex})"),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, PointerButton, RawInput};

    fn frame(
        ctx: &Context,
        app: &mut ForeplayEditorApp,
        rect: Rect,
        events: Vec<Event>,
    ) -> egui::FullOutput {
        crate::worldcraft::run_test_ui(
            ctx,
            RawInput {
                screen_rect: Some(rect),
                events,
                ..Default::default()
            },
            |ui| {
                render_top_transport_bar(app, ui, rect);
                render_mode_rail(app, ui, rect);
            },
        )
    }
    fn click(ctx: &Context, app: &mut ForeplayEditorApp, rect: Rect, at: Pos2) {
        for pressed in [true, false] {
            frame(
                ctx,
                app,
                rect,
                vec![
                    Event::PointerMoved(at),
                    Event::PointerButton {
                        pos: at,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Default::default(),
                    },
                ],
            );
        }
    }
    fn visible_text(out: &egui::FullOutput, text: &str) -> Option<Pos2> {
        visible_text_in(out, text, Rect::EVERYTHING)
    }
    fn visible_text_in(out: &egui::FullOutput, text: &str, bounds: Rect) -> Option<Pos2> {
        out.shapes.iter().find_map(|shape| {
            let egui::Shape::Text(t) = &shape.shape else {
                return None;
            };
            let center = t.pos + t.galley.size() * 0.5;
            (t.galley.text() == text && shape.clip_rect.contains(center) && bounds.contains(center))
                .then_some(center)
        })
    }

    #[test]
    fn worldcraft_header_keeps_same_shortcuts_and_nonoverlapping_controls() {
        let ctx = Context::default();
        crate::worldcraft::install_icons(&ctx);
        let mut app =
            ForeplayEditorApp::new("Scene with an unusually long tab title that must fit");
        app.populate_starter_scene();
        app.worldcraft.active_tray = Some(StudioTrayTab::Shader);
        app.worldcraft.outliner_open = true;
        app.selected_node = app.session.tree.active_scene.nodes.keys().next().copied();
        let selection = app.selected_node;
        for width in [320., 640., 800., 960., 1280., 1440., 1920.] {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 600.));
            for running in [true, false] {
                app.play_in_editor_running = running;
                let mut previous = None;
                for symbolic in [true, false] {
                    app.worldcraft.symbolic = symbolic;
                    let plan = HeaderLayout::new(rect, symbolic, running);
                    if let Some(prev) = previous {
                        assert_eq!(plan.level, prev)
                    }
                    previous = Some(plan.level);
                    // Area placement is measured on the first pass.
                    frame(&ctx, &mut app, rect, vec![]);
                    let out = frame(&ctx, &mut app, rect, vec![]);
                    let mut edge = 0.;
                    for action in BARS
                        .into_iter()
                        .flatten()
                        .copied()
                        .filter(|a| a.level(running) <= plan.level)
                    {
                        let id = if action == Header::Presentation {
                            Id::new("worldcraft_label_toggle")
                        } else {
                            Id::new(("worldcraft_header", action))
                        };
                        let r = ctx.read_response(id).unwrap().rect;
                        assert!(
                            rect.contains_rect(r) && r.left() >= edge && r.bottom() < RAIL_TOP,
                            "{width} {action:?} {r:?} overlaps preceding edge {edge}"
                        );
                        edge = r.right();
                    }
                    assert_eq!(visible_text(&out, "Aa").is_some(), symbolic);
                    assert_eq!(
                        visible_text(&out, "Symbols").is_some(),
                        !symbolic && !plan.tiny
                    );
                    let toggle = ctx
                        .read_response(Id::new("worldcraft_label_toggle"))
                        .unwrap();
                    click(&ctx, &mut app, rect, toggle.rect.center());
                    assert_ne!(app.worldcraft.symbolic, symbolic);
                    assert_eq!(app.play_in_editor_running, running);
                    assert_eq!(app.worldcraft.active_tray, Some(StudioTrayTab::Shader));
                    assert_eq!(app.selected_node, selection);
                }
            }
        }
    }

    #[test]
    fn worldcraft_can_change_labels_during_play_pause_and_restore() {
        for width in [960., 1440.] {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 600.));
            for symbolic in [true, false] {
                let ctx = Context::default();
                crate::worldcraft::install_icons(&ctx);
                let mut app = ForeplayEditorApp::new("Preview");
                app.populate_starter_scene();
                app.worldcraft.symbolic = symbolic;
                let scene = app.session.tree.active_scene.clone();
                let press = |app: &mut ForeplayEditorApp, id: Id| {
                    frame(&ctx, app, rect, vec![]);
                    frame(&ctx, app, rect, vec![]);
                    let button = ctx.read_response(id).unwrap();
                    click(&ctx, app, rect, button.rect.center());
                };
                let play = Id::new(("worldcraft_header", Header::Play));
                let pause = Id::new(("worldcraft_header", Header::Pause));
                press(&mut app, play);
                assert!(app.play_in_editor_running);
                press(&mut app, pause);
                assert!(app.play_in_editor_paused);
                press(&mut app, Id::new("worldcraft_label_toggle"));
                assert_ne!(app.worldcraft.symbolic, symbolic);
                assert!(app.play_in_editor_paused);
                assert_eq!(app.pie_snapshot.as_ref(), Some(&scene));
                press(&mut app, pause);
                assert!(!app.play_in_editor_paused);
                press(&mut app, play);
                assert!(!app.play_in_editor_running);
                assert!(app.pie_snapshot.is_none());
                assert_eq!(app.session.tree.active_scene, scene);
            }
        }
    }

    #[test]
    fn worldcraft_header_popovers_fit_and_dispatch_in_both_presentations() {
        for width in [640., 960., 1440.] {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 600.));
            for symbolic in [true, false] {
                let ctx = Context::default();
                crate::worldcraft::install_icons(&ctx);
                let mut app = ForeplayEditorApp::new("Test");
                app.populate_starter_scene();
                app.worldcraft.symbolic = symbolic;
                for (header, glyph, label) in [
                    (Header::Scene, icon("terminal"), "Console"),
                    (Header::Options, icon("grid-3x3"), "Snap"),
                    (Header::View, icon("shield"), "Collision"),
                ] {
                    frame(&ctx, &mut app, rect, vec![]);
                    frame(&ctx, &mut app, rect, vec![]);
                    let source = ctx
                        .read_response(Id::new(("worldcraft_header", header)))
                        .unwrap();
                    click(&ctx, &mut app, rect, source.rect.center());
                    frame(&ctx, &mut app, rect, vec![]);
                    let out = frame(&ctx, &mut app, rect, vec![]);
                    let popup_id = Popup::default_response_id(&source);
                    assert!(Popup::is_id_open(&ctx, popup_id));
                    let area = ctx.memory(|m| m.area_rect(popup_id)).unwrap();
                    assert!(
                        rect.contains_rect(area),
                        "{header:?} {area:?} outside {rect:?}"
                    );
                    assert_eq!(visible_text_in(&out, label, area).is_some(), !symbolic);
                    let at = visible_text_in(&out, glyph, area).expect("missing action");
                    let value = |app: &ForeplayEditorApp| match header {
                        Header::Scene => app.worldcraft.cmd_bar_open,
                        Header::Options => app.snap_enabled,
                        Header::View => app.worldcraft.lenses.colliders,
                        _ => unreachable!(),
                    };
                    let before = value(&app);
                    click(&ctx, &mut app, rect, at);
                    assert_ne!(value(&app), before, "{header:?} did not dispatch at {at:?}");
                    Popup::close_all(&ctx);
                }
            }
        }
    }

    #[test]
    fn worldcraft_all_mode_ribbons_fit_between_open_panels_and_drawer() {
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(960., 600.));
        let mut app = ForeplayEditorApp::new("Test");
        app.populate_starter_scene();
        app.worldcraft.active_tray = Some(StudioTrayTab::Shader);
        app.worldcraft.outliner_open = true;
        app.worldcraft.inspector_depth = InspectorDepth::Pro;
        let ctx = Context::default();
        crate::worldcraft::install_icons(&ctx);
        for symbolic in [true, false] {
            app.worldcraft.symbolic = symbolic;
            let space = Rect::from_min_max(
                Pos2::new(
                    rail_right(symbolic) + outliner_peek::reserved_width(symbolic) + 8.,
                    RAIL_TOP,
                ),
                Pos2::new(
                    rect.right() - inspector_card::reserved_width(&app, rect) - 12.,
                    rect.bottom()
                        - studio_tray::reserved_height(app.worldcraft.active_tray, rect.height()),
                ),
            );
            frame(&ctx, &mut app, rect, vec![]);
            frame(&ctx, &mut app, rect, vec![]);
            for mode in WorldcraftMode::ALL {
                let tool = ctx
                    .read_response(Id::new(("worldcraft_mode", mode)))
                    .unwrap();
                assert!(tool.rect.bottom() < space.bottom());
                assert_eq!(tool.rect, tool.interact_rect, "{mode:?} clipped");
                click(&ctx, &mut app, rect, tool.rect.center());
                assert_eq!(app.worldcraft.mode, mode, "{mode:?} not clickable");
                for _ in 0..3 {
                    frame(&ctx, &mut app, rect, vec![]);
                }
                let id = Id::new(("worldcraft_mode_subpill", mode));
                let area = ctx.memory(|m| m.area_rect(id)).unwrap();
                assert!(
                    space.expand(0.5).contains_rect(area),
                    "{mode:?} {area:?} exceeds {space:?} with symbolic={symbolic}"
                );
            }
        }
    }

    #[test]
    fn worldcraft_mode_flyout_and_inline_ribbon_share_the_same_gizmo_action() {
        let ctx = Context::default();
        crate::worldcraft::install_icons(&ctx);
        let mut app = ForeplayEditorApp::new("Gizmo");
        app.populate_starter_scene();
        app.selected_node = app.session.tree.active_scene.nodes.keys().next().copied();
        app.worldcraft.outliner_open = true;
        for symbolic in [true, false] {
            app.worldcraft.symbolic = symbolic;
            for width in [720., 960., 1440.] {
                app.gizmo_mode = GizmoMode::Select;
                let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 600.));
                frame(&ctx, &mut app, rect, vec![]);
                frame(&ctx, &mut app, rect, vec![]);
                if width < 960. {
                    let source = ctx
                        .read_response(Id::new((
                            "worldcraft_mode",
                            WorldcraftMode::SelectTransform,
                        )))
                        .unwrap();
                    click(&ctx, &mut app, rect, source.rect.center());
                    frame(&ctx, &mut app, rect, vec![]);
                }
                let out = frame(&ctx, &mut app, rect, vec![]);
                assert_eq!(visible_text(&out, "Rotate").is_some(), !symbolic);
                let at = visible_text(&out, icon("rotate-3d")).expect("rotation gizmo visible");
                click(&ctx, &mut app, rect, at);
                assert_eq!(app.gizmo_mode, GizmoMode::Rotate);
                Popup::close_all(&ctx);
            }
        }
    }
}
