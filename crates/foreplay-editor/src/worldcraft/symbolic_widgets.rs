//! SexOS Silk Dark Borderless Glass Pro Symbolic Micro-Widgets (`foreplay-editor`).
//!
//! Designed specifically for the Worldcraft HUD:
//! - Smoked-obsidian translucent glass frames with zero harsh outlines (`Stroke::NONE`)
//! - Practical horizontal scrub bars (`feelspec_scrub_bar`) with default-value tick & Shift fine-scrub
//! - Borderless scrubbable value pills (`scrubbable_value_pill`) with axis/Chroma micro-dots
//! - Compact symbolic lens toggles (`symbolic_lens_toggle`) and glowing status toggle pills (`toggle_pill`)
//!
//! Deliberately avoids DAW/music rotary knobs in favor of crisp spatial-editor controls.

use crate::theme::{
    SEXOS_GLASS_ACTIVE, SEXOS_GLASS_BG, SEXOS_GLASS_CARD, SEXOS_GLASS_HOVER, SEXOS_GLASS_WHISPER,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use egui::{
    Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Sense, Shadow, Stroke, Ui, Vec2,
};

/// Smoked-obsidian translucent floating glass container (`Stroke::NONE`, 12px radius, soft drop shadow).
pub fn sexos_glass_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(SEXOS_GLASS_BG)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(10, 8))
        .shadow(Shadow {
            offset: [0, 8],
            blur: 22,
            spread: 0,
            color: Color32::from_black_alpha(125),
        })
}

/// Compact borderless smoked-obsidian glass pill (`Stroke::NONE`, 16px radius, comfortable pill padding).
pub fn sexos_pill_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(SEXOS_GLASS_BG)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::symmetric(8, 4))
        .shadow(Shadow {
            offset: [0, 6],
            blur: 16,
            spread: 0,
            color: Color32::from_black_alpha(110),
        })
}

/// Borderless dark-glass scrubbable value pill with a colored micro-dot, label, and clean `DragValue`.
///
/// Returns `true` when the value is modified by scrubbing or keyboard entry.
pub fn scrubbable_value_pill(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    speed: f32,
    unit: &str,
    dot_color: Color32,
) -> bool {
    let mut changed = false;

    egui::Frame::NONE
        .fill(SEXOS_GLASS_CARD)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;

                // Colored micro-dot (axis or Chroma indicator)
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                let painter = ui.painter();
                painter.circle_filled(
                    dot_rect.center(),
                    3.6,
                    Color32::from_rgba_unmultiplied(
                        dot_color.r(),
                        dot_color.g(),
                        dot_color.b(),
                        48,
                    ),
                );
                painter.circle_filled(dot_rect.center(), 2.2, dot_color);

                if !label.is_empty() {
                    ui.label(
                        egui::RichText::new(label)
                            .size(11.0)
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                }

                // Strip heavy box outline from DragValue for borderless glass cohesion
                ui.scope(|ui| {
                    let widgets = &mut ui.visuals_mut().widgets;
                    widgets.inactive.bg_fill = Color32::TRANSPARENT;
                    widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
                    widgets.inactive.bg_stroke = Stroke::NONE;
                    widgets.hovered.bg_fill = SEXOS_GLASS_HOVER;
                    widgets.hovered.weak_bg_fill = SEXOS_GLASS_HOVER;
                    widgets.hovered.bg_stroke = Stroke::NONE;
                    widgets.active.bg_fill = SEXOS_GLASS_ACTIVE;
                    widgets.active.weak_bg_fill = SEXOS_GLASS_ACTIVE;
                    widgets.active.bg_stroke = Stroke::NONE;

                    let mut dv = egui::DragValue::new(value).speed(speed);
                    if !unit.is_empty() {
                        dv = dv.suffix(unit);
                    }
                    if ui.add(dv).changed() {
                        changed = true;
                    }
                });
            });
        });

    changed
}

/// Presentation belongs to the label only. The same slider handles interaction
/// and always exposes its full name to egui accessibility and the hover hint.
#[derive(Clone, Copy, Debug)]
pub struct FieldLabel<'a> {
    name: &'a str,
    glyph: Option<&'a str>,
}

impl<'a> From<&'a str> for FieldLabel<'a> {
    fn from(name: &'a str) -> Self {
        Self { name, glyph: None }
    }
}

impl<'a> FieldLabel<'a> {
    pub(super) fn new(name: &'a str, glyph: &'a str, symbolic: bool) -> Self {
        Self {
            name,
            glyph: symbolic.then_some(glyph),
        }
    }
}

/// Practical horizontal dark-glass scrub bar for `FeelSpec` and continuous numeric parameters.
///
/// Interaction:
/// - Horizontal drag scrubs smoothly (`Shift` = `0.15x` fine precision)
/// - Click jumps directly to the clicked ratio
/// - Double-click resets cleanly to `default_val`
///
/// Returns `true` when `*value` changes.
#[allow(clippy::too_many_arguments)]
pub fn feelspec_scrub_bar<'a>(
    ui: &mut Ui,
    label: impl Into<FieldLabel<'a>>,
    value: &mut f64,
    min: f64,
    max: f64,
    default_val: f64,
    unit: &str,
    accent: Color32,
) -> bool {
    let label = label.into();
    let width = ui.available_width().max(120.0);
    let desired_size = Vec2::new(width, 24.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, Sense::click_and_drag());
    response.widget_info(|| egui::WidgetInfo::slider(response.enabled(), *value, label.name));
    let response = response.on_hover_text(label.name);
    let span = (max - min).max(f64::EPSILON);
    let mut changed = false;

    if response.double_clicked() {
        let clamped_default = default_val.clamp(min, max);
        if (*value - clamped_default).abs() > 1e-9 {
            *value = clamped_default;
            changed = true;
        }
    } else if response.dragged() {
        let fine_scale = if ui.input(|i| i.modifiers.shift) {
            0.15
        } else {
            1.0
        };
        let dx = response.drag_delta().x as f64;
        if dx.abs() > 0.0 {
            let delta = (dx / (rect.width().max(1.0) as f64)) * span * fine_scale;
            let next = (*value + delta).clamp(min, max);
            if (next - *value).abs() > 1e-9 {
                *value = next;
                changed = true;
            }
        }
    } else if response.clicked()
        && let Some(pointer_pos) = response.interact_pointer_pos()
    {
        let ratio = ((pointer_pos.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
        let next = (min + ratio * span).clamp(min, max);
        if (next - *value).abs() > 1e-9 {
            *value = next;
            changed = true;
        }
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let radius = CornerRadius::same(7);

        // 1. Dark translucent glass track
        let track_fill = if response.dragged() || response.hovered() {
            SEXOS_GLASS_HOVER
        } else {
            SEXOS_GLASS_CARD
        };
        painter.rect_filled(rect, radius, track_fill);

        // Subtle whisper top specular sheen
        painter.line_segment(
            [
                Pos2::new(rect.min.x + 6.0, rect.min.y + 0.5),
                Pos2::new(rect.max.x - 6.0, rect.min.y + 0.5),
            ],
            Stroke::new(1.0, SEXOS_GLASS_WHISPER),
        );

        // 2. Proportional Chroma fill bar
        let ratio = ((*value - min) / span).clamp(0.0, 1.0) as f32;
        let fill_w = (rect.width() * ratio).max(0.0);
        if fill_w > 1.0 {
            let fill_rect =
                Rect::from_min_max(rect.min, Pos2::new(rect.min.x + fill_w, rect.max.y));
            let fill_alpha = if response.dragged() {
                92
            } else if response.hovered() {
                76
            } else {
                58
            };
            let fill_color =
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), fill_alpha);
            painter.rect_filled(fill_rect, radius, fill_color);

            // Crisp 2px Chroma edge cap at current value
            let cap_x = (rect.min.x + fill_w).clamp(rect.min.x + 1.5, rect.max.x - 1.5);
            let full_height = cap_x > rect.left() + 90.0 && cap_x < rect.right() - 85.0;
            painter.line_segment(
                [
                    Pos2::new(cap_x, rect.min.y + 3.0),
                    Pos2::new(
                        cap_x,
                        if full_height {
                            rect.max.y - 3.0
                        } else {
                            rect.min.y + 6.0
                        },
                    ),
                ],
                Stroke::new(2.0, accent),
            );
        }

        // 3. Crisp 1px default-value reference tick mark
        let def_ratio = ((default_val - min) / span).clamp(0.0, 1.0) as f32;
        let def_x = rect.min.x + rect.width() * def_ratio;
        painter.line_segment(
            [
                Pos2::new(def_x, rect.max.y - 5.0),
                Pos2::new(def_x, rect.max.y - 1.5),
            ],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 95)),
        );

        // 4. Left-aligned label
        painter.text(
            Pos2::new(rect.min.x + 8.0, rect.center().y),
            Align2::LEFT_CENTER,
            label.glyph.unwrap_or(label.name),
            FontId::proportional(if label.glyph.is_some() { 15.5 } else { 11.5 }),
            STUDIO_OBSIDIAN_TEXT_NORMAL,
        );

        // 5. Right-aligned formatted value + unit
        let formatted_val = if span >= 50.0 {
            format!("{:.1}{unit}", *value)
        } else if span >= 5.0 {
            format!("{:.2}{unit}", *value)
        } else {
            format!("{:.3}{unit}", *value)
        };
        let val_color = if response.dragged() || response.hovered() {
            Color32::WHITE
        } else {
            STUDIO_OBSIDIAN_TEXT_NORMAL
        };
        painter.text(
            Pos2::new(rect.max.x - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            formatted_val,
            FontId::monospace(11.0),
            val_color,
        );
    }

    changed
}

/// Compact borderless dark-glass symbolic lens pill button that lights up in `accent` tint when active.
///
/// Returns `true` when toggled.
pub fn symbolic_lens_toggle(
    ui: &mut Ui,
    glyph: &str,
    tooltip: &str,
    active: &mut bool,
    accent: Color32,
) -> bool {
    let desired_size = Vec2::new(32.0, 28.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            response.enabled(),
            *active,
            tooltip,
        )
    });
    let mut toggled = false;

    if response.clicked() {
        *active = !*active;
        toggled = true;
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let radius = CornerRadius::same(8);

        let bg_fill = if *active {
            let alpha = if response.hovered() { 78 } else { 54 };
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), alpha)
        } else if response.hovered() {
            SEXOS_GLASS_HOVER
        } else {
            Color32::TRANSPARENT
        };

        if bg_fill != Color32::TRANSPARENT {
            painter.rect_filled(rect, radius, bg_fill);
        }

        let glyph_color = if *active {
            accent
        } else if response.hovered() {
            Color32::WHITE
        } else {
            STUDIO_OBSIDIAN_TEXT_MUTED
        };

        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            glyph,
            FontId::proportional(13.0),
            glyph_color,
        );

        // Subtle glowing bottom dot when active
        if *active {
            painter.circle_filled(Pos2::new(rect.center().x, rect.max.y - 2.5), 1.6, accent);
        }
    }

    response.on_hover_text(tooltip);
    toggled
}

/// Clean horizontal borderless glass toggle pill with a subtle glowing status dot.
///
/// Returns `true` when toggled.
pub fn toggle_pill(ui: &mut Ui, label: &str, active: &mut bool, accent: Color32) -> bool {
    let font = FontId::proportional(11.5);
    let galley =
        ui.painter()
            .layout_no_wrap(label.to_string(), font.clone(), STUDIO_OBSIDIAN_TEXT_NORMAL);
    let desired_size = Vec2::new(galley.size().x + 26.0, 24.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, Sense::click());
    let mut toggled = false;

    if response.clicked() {
        *active = !*active;
        toggled = true;
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let radius = CornerRadius::same(12);

        let bg_fill = if *active {
            let alpha = if response.hovered() { 68 } else { 46 };
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), alpha)
        } else if response.hovered() {
            SEXOS_GLASS_HOVER
        } else {
            SEXOS_GLASS_CARD
        };
        painter.rect_filled(rect, radius, bg_fill);

        // Status dot
        let dot_center = Pos2::new(rect.min.x + 10.0, rect.center().y);
        if *active {
            painter.circle_filled(
                dot_center,
                4.5,
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 64),
            );
            painter.circle_filled(dot_center, 2.5, accent);
        } else {
            painter.circle_filled(dot_center, 2.3, Color32::from_rgb(0x52, 0x5d, 0x73));
        }

        let text_color = if *active || response.hovered() {
            Color32::WHITE
        } else {
            STUDIO_OBSIDIAN_TEXT_MUTED
        };
        painter.text(
            Pos2::new(rect.min.x + 19.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            font,
            text_color,
        );
    }

    toggled
}

/// A single visual/action binding for floating panels. The descriptive name remains
/// available to keyboard focus, assistive technology and hover, even without text.
pub(super) fn control_text(symbolic: bool, glyph: &str, name: &str) -> egui::RichText {
    if symbolic {
        egui::RichText::new(glyph).size(16.0)
    } else {
        egui::RichText::new(format!("{glyph}  {name}")).size(12.0)
    }
}

pub(super) fn named(response: egui::Response, name: &str) -> egui::Response {
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, response.enabled(), name)
    });
    response.on_hover_text(name)
}
