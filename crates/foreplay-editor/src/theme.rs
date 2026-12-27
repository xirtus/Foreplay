//! Apple Logic Pro & Final Cut Pro "Studio Obsidian & Chroma" & Godot Slate Editor Themes (`foreplay-editor`).
//!
//! Provides:
//! - `EditorThemePreset::StudioObsidianPro`: Apple Logic Pro 11 + Final Cut Pro 11 luxury aesthetic
//!   - Deep OLED obsidian canvas (`#0d0f14`), frosted charcoal panels (`#151922`), elevated cards (`#1d2230`)
//!   - Smooth 8px panel/window radii, 6px pill widget radii, crisp 1px `#2b3347` borders
//!   - Luminous electric cobalt/indigo accent (`#5e81ff`)
//!   - Jewel-Toned Semantic Track Chroma palette (Coral 3D, Cyan 2D, Mint UI, Violet Anim, Amber Audio, Magenta AI, Gold Polyamour, Emerald Three.js)
//! - `EditorThemePreset::ClassicGodotSlate`: Faithful Godot 4 dark-blue / slate palette (`#1a1d24`, `#478cbf`)

use egui::{
    Color32, CornerRadius, Margin, Stroke, Visuals,
    style::{WidgetVisuals, Widgets},
};
use std::sync::{Arc, Weak};

/// Active editor theme preset.
#[derive(
    Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize, Hash,
)]
pub enum EditorThemePreset {
    #[default]
    SexOsDarkGlass,
    StudioObsidianPro,
    ClassicGodotSlate,
}

impl EditorThemePreset {
    pub const ALL: [Self; 3] = [
        Self::SexOsDarkGlass,
        Self::StudioObsidianPro,
        Self::ClassicGodotSlate,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::SexOsDarkGlass => "SexOS Dark Borderless Glass",
            Self::StudioObsidianPro => "Studio Obsidian Pro (Logic & FCP)",
            Self::ClassicGodotSlate => "Classic Godot Slate",
        }
    }
}

// =========================================================================
// SexOS Silk Dark Borderless Glass Palette
// =========================================================================

/// Primary smoked-obsidian translucent glass fill (`#0b0d13` @ ~82% alpha).
pub const SEXOS_GLASS_BG: Color32 = Color32::from_rgba_premultiplied(11, 13, 19, 210);
/// Elevated card / pill fill inside SexOS Dark Glass.
pub const SEXOS_GLASS_CARD: Color32 = Color32::from_rgba_premultiplied(20, 24, 34, 215);
/// Hovered pill fill inside SexOS Dark Glass.
pub const SEXOS_GLASS_HOVER: Color32 = Color32::from_rgba_premultiplied(32, 39, 56, 230);
/// Subtle active translucent fill.
pub const SEXOS_GLASS_ACTIVE: Color32 = Color32::from_rgba_premultiplied(45, 58, 92, 235);
/// Whisper-subtle inner highlight (zero harsh outlines).
pub const SEXOS_GLASS_WHISPER: Color32 = Color32::from_rgba_premultiplied(14, 14, 14, 14);

// =========================================================================
// Apple Pro "Studio Obsidian & Chroma" Palette
// =========================================================================

pub const STUDIO_OBSIDIAN_CANVAS: Color32 = Color32::from_rgb(0x0d, 0x0f, 0x14);
pub const STUDIO_OBSIDIAN_PANEL: Color32 = Color32::from_rgb(0x15, 0x19, 0x22);
pub const STUDIO_OBSIDIAN_CARD: Color32 = Color32::from_rgb(0x1d, 0x22, 0x30);
pub const STUDIO_OBSIDIAN_CARD_HOVER: Color32 = Color32::from_rgb(0x25, 0x2c, 0x3e);
pub const STUDIO_OBSIDIAN_CARD_ACTIVE: Color32 = Color32::from_rgb(0x2e, 0x36, 0x4c);
pub const STUDIO_OBSIDIAN_BORDER: Color32 = Color32::from_rgb(0x2b, 0x33, 0x47);
pub const STUDIO_OBSIDIAN_ACCENT: Color32 = Color32::from_rgb(0x5e, 0x81, 0xff);
pub const STUDIO_OBSIDIAN_ACCENT_HOVER: Color32 = Color32::from_rgb(0x7a, 0x97, 0xff);
pub const STUDIO_OBSIDIAN_ACCENT_ACTIVE: Color32 = Color32::from_rgb(0x4b, 0x6f, 0xeb);
pub const STUDIO_OBSIDIAN_TEXT_NORMAL: Color32 = Color32::from_rgb(0xf0, 0xf3, 0xf8);
pub const STUDIO_OBSIDIAN_TEXT_MUTED: Color32 = Color32::from_rgb(0x8e, 0x9b, 0xb0);

// =========================================================================
// Jewel-Toned Semantic Track Chroma Palette
// =========================================================================

pub const CHROMA_CORAL_3D: Color32 = Color32::from_rgb(0xff, 0x6b, 0x6b);
pub const CHROMA_CYAN_2D: Color32 = Color32::from_rgb(0x38, 0xbd, 0xf8);
pub const CHROMA_MINT_UI: Color32 = Color32::from_rgb(0x34, 0xd3, 0x99);
pub const CHROMA_VIOLET_ANIM: Color32 = Color32::from_rgb(0xa8, 0x55, 0xf7);
pub const CHROMA_AMBER_AUDIO: Color32 = Color32::from_rgb(0xf5, 0x9e, 0x0b);
pub const CHROMA_MAGENTA_AI: Color32 = Color32::from_rgb(0xec, 0x48, 0x99);
pub const CHROMA_GOLD_POLYAMOUR: Color32 = Color32::from_rgb(0xfb, 0xbf, 0x24);
pub const CHROMA_EMERALD_THREEJS: Color32 = Color32::from_rgb(0x10, 0xb9, 0x81);

// =========================================================================
// Classic Godot Slate Palette (Preserved for backwards compatibility)
// =========================================================================

pub const COLOR_BG_DARK: Color32 = Color32::from_rgb(0x1a, 0x1d, 0x24);
pub const COLOR_PANEL_BG: Color32 = Color32::from_rgb(0x21, 0x25, 0x2b);
pub const COLOR_HEADER_BG: Color32 = Color32::from_rgb(0x18, 0x1b, 0x20);
pub const COLOR_WIDGET_BG: Color32 = Color32::from_rgb(0x2c, 0x31, 0x3c);
pub const COLOR_WIDGET_HOVER: Color32 = Color32::from_rgb(0x37, 0x3e, 0x4c);
pub const COLOR_WIDGET_ACTIVE: Color32 = Color32::from_rgb(0x40, 0x48, 0x58);
pub const COLOR_ACCENT_BLUE: Color32 = Color32::from_rgb(0x47, 0x8c, 0xbf);
pub const COLOR_ACCENT_HOVER: Color32 = Color32::from_rgb(0x5c, 0xa1, 0xd4);
pub const COLOR_TEXT_NORMAL: Color32 = Color32::from_rgb(0xdf, 0xe2, 0xe7);
pub const COLOR_TEXT_MUTED: Color32 = Color32::from_rgb(0x8a, 0x90, 0x9d);
pub const COLOR_BORDER: Color32 = Color32::from_rgb(0x32, 0x38, 0x43);
pub const COLOR_SUCCESS_GREEN: Color32 = Color32::from_rgb(0x4e, 0xc9, 0xb0);
pub const COLOR_WARN_YELLOW: Color32 = Color32::from_rgb(0xdc, 0xca, 0x84);
pub const COLOR_ERROR_RED: Color32 = Color32::from_rgb(0xf4, 0x47, 0x47);

/// X/Y/Z 3D World axis colors
pub const COLOR_AXIS_X: Color32 = Color32::from_rgb(0xeb, 0x4b, 0x4b); // Red
pub const COLOR_AXIS_Y: Color32 = Color32::from_rgb(0x4b, 0xeb, 0x4b); // Green
pub const COLOR_AXIS_Z: Color32 = Color32::from_rgb(0x4b, 0x7b, 0xeb); // Blue

#[derive(Clone)]
struct AppliedThemeState {
    preset: EditorThemePreset,
    active_theme: egui::Theme,
    installed_style: Weak<egui::Style>,
}

fn applied_theme_id() -> egui::Id {
    egui::Id::new("foreplay_applied_theme")
}

fn record_applied_theme(
    ctx: &egui::Context,
    preset: EditorThemePreset,
    active_theme: egui::Theme,
    installed: &Arc<egui::Style>,
) {
    let state = AppliedThemeState {
        preset,
        active_theme,
        installed_style: Arc::downgrade(installed),
    };
    ctx.data_mut(|d| d.insert_temp(applied_theme_id(), state));
}

fn install_theme_style(
    ctx: &egui::Context,
    preset: EditorThemePreset,
    visuals: Visuals,
    button_padding: egui::Vec2,
    window_margin: Margin,
) {
    let active_theme = ctx.theme();
    let mut style = (*ctx.style_of(active_theme)).clone();
    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = button_padding;
    style.spacing.window_margin = window_margin;
    let installed = Arc::new(style);
    ctx.set_style_of(active_theme, Arc::clone(&installed));
    if active_theme != egui::Theme::Dark {
        ctx.set_style_of(egui::Theme::Dark, Arc::clone(&installed));
    }
    record_applied_theme(ctx, preset, active_theme, &installed);
}

/// Applies the active editor theme preset to an `egui::Context`.
///
/// Tracks `(preset, ctx.theme(), Weak<egui::Style>)` per `egui::Context` so repeated
/// per-frame calls with an unchanged preset, theme slot, and installed `Style` return
/// in O(1) without rebuilding `Visuals` or cloning `Style`. External `ctx.set_visuals`,
/// `ctx.style_mut_of`, `ctx.set_style_of`, or `ctx.set_theme` calls invalidate the guard
/// immediately (the stored `Weak` forces `Arc::make_mut` to allocate a new `Style` `Arc`
/// without pinning the replaced `Style` data or risking pointer ABA).
pub fn apply_theme(ctx: &egui::Context, preset: EditorThemePreset) {
    let active_theme = ctx.theme();
    let current_style = ctx.style_of(active_theme);
    let id = applied_theme_id();
    let is_current = ctx.data(|d| {
        d.get_temp::<AppliedThemeState>(id).is_some_and(|state| {
            state.preset == preset
                && state.active_theme == active_theme
                && std::ptr::eq(state.installed_style.as_ptr(), Arc::as_ptr(&current_style))
        })
    });
    if is_current {
        return;
    }
    match preset {
        EditorThemePreset::SexOsDarkGlass => apply_sexos_dark_glass_theme(ctx),
        EditorThemePreset::StudioObsidianPro => apply_studio_obsidian_theme(ctx),
        EditorThemePreset::ClassicGodotSlate => apply_godot_theme(ctx),
    }
}

/// Applies the SexOS Silk Dark Borderless Glass theme (smoked OLED obsidian, zero harsh borders).
pub fn apply_sexos_dark_glass_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();

    visuals.panel_fill = Color32::from_rgb(0x09, 0x0b, 0x10);
    visuals.window_fill = SEXOS_GLASS_BG;
    visuals.extreme_bg_color = Color32::from_rgb(0x07, 0x09, 0x0d);
    visuals.selection.bg_fill = STUDIO_OBSIDIAN_ACCENT;
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);

    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.menu_corner_radius = CornerRadius::same(10);
    visuals.window_stroke = Stroke::NONE;

    visuals.widgets = Widgets {
        noninteractive: WidgetVisuals {
            bg_fill: SEXOS_GLASS_BG,
            weak_bg_fill: SEXOS_GLASS_BG,
            bg_stroke: Stroke::NONE,
            corner_radius: CornerRadius::same(8),
            fg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_TEXT_MUTED),
            expansion: 0.0,
        },
        inactive: WidgetVisuals {
            bg_fill: SEXOS_GLASS_CARD,
            weak_bg_fill: SEXOS_GLASS_CARD,
            bg_stroke: Stroke::NONE,
            corner_radius: CornerRadius::same(8),
            fg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_TEXT_NORMAL),
            expansion: 0.0,
        },
        hovered: WidgetVisuals {
            bg_fill: SEXOS_GLASS_HOVER,
            weak_bg_fill: SEXOS_GLASS_HOVER,
            bg_stroke: Stroke::NONE,
            corner_radius: CornerRadius::same(8),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 0.5,
        },
        active: WidgetVisuals {
            bg_fill: STUDIO_OBSIDIAN_ACCENT,
            weak_bg_fill: STUDIO_OBSIDIAN_ACCENT,
            bg_stroke: Stroke::NONE,
            corner_radius: CornerRadius::same(8),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 0.5,
        },
        open: WidgetVisuals {
            bg_fill: SEXOS_GLASS_ACTIVE,
            weak_bg_fill: SEXOS_GLASS_ACTIVE,
            bg_stroke: Stroke::NONE,
            corner_radius: CornerRadius::same(8),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 0.0,
        },
    };

    install_theme_style(
        ctx,
        EditorThemePreset::SexOsDarkGlass,
        visuals,
        egui::vec2(8.0, 5.0),
        Margin::same(8),
    );
}

/// Applies the macOS Logic Pro 11 + Final Cut Pro 11 "Studio Obsidian & Chroma" luxury styling.
pub fn apply_studio_obsidian_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();

    visuals.panel_fill = STUDIO_OBSIDIAN_PANEL;
    visuals.window_fill = STUDIO_OBSIDIAN_CANVAS;
    visuals.extreme_bg_color = STUDIO_OBSIDIAN_CANVAS;
    visuals.selection.bg_fill = STUDIO_OBSIDIAN_ACCENT;
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);

    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.menu_corner_radius = CornerRadius::same(6);
    visuals.window_stroke = Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER);

    visuals.widgets = Widgets {
        noninteractive: WidgetVisuals {
            bg_fill: STUDIO_OBSIDIAN_PANEL,
            weak_bg_fill: STUDIO_OBSIDIAN_PANEL,
            bg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
            corner_radius: CornerRadius::same(6),
            fg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_TEXT_MUTED),
            expansion: 0.0,
        },
        inactive: WidgetVisuals {
            bg_fill: STUDIO_OBSIDIAN_CARD,
            weak_bg_fill: STUDIO_OBSIDIAN_CARD,
            bg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
            corner_radius: CornerRadius::same(6),
            fg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_TEXT_NORMAL),
            expansion: 0.0,
        },
        hovered: WidgetVisuals {
            bg_fill: STUDIO_OBSIDIAN_CARD_HOVER,
            weak_bg_fill: STUDIO_OBSIDIAN_CARD_HOVER,
            bg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_ACCENT),
            corner_radius: CornerRadius::same(6),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 1.0,
        },
        active: WidgetVisuals {
            bg_fill: STUDIO_OBSIDIAN_ACCENT,
            weak_bg_fill: STUDIO_OBSIDIAN_ACCENT,
            bg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_ACCENT_HOVER),
            corner_radius: CornerRadius::same(6),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 1.0,
        },
        open: WidgetVisuals {
            bg_fill: STUDIO_OBSIDIAN_CARD_ACTIVE,
            weak_bg_fill: STUDIO_OBSIDIAN_CARD_ACTIVE,
            bg_stroke: Stroke::new(1.0, STUDIO_OBSIDIAN_ACCENT),
            corner_radius: CornerRadius::same(6),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 0.0,
        },
    };

    install_theme_style(
        ctx,
        EditorThemePreset::StudioObsidianPro,
        visuals,
        egui::vec2(8.0, 5.0),
        Margin::same(8),
    );
}

/// Applies the Godot 4 dark-blue / slate editor visual styling to an `egui::Context`.
pub fn apply_godot_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();

    visuals.panel_fill = COLOR_PANEL_BG;
    visuals.window_fill = COLOR_BG_DARK;
    visuals.extreme_bg_color = COLOR_BG_DARK;
    visuals.selection.bg_fill = COLOR_ACCENT_BLUE;
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);

    visuals.window_corner_radius = CornerRadius::same(4);
    visuals.menu_corner_radius = CornerRadius::same(4);
    visuals.window_stroke = Stroke::new(1.0, COLOR_BORDER);

    visuals.widgets = Widgets {
        noninteractive: WidgetVisuals {
            bg_fill: COLOR_PANEL_BG,
            weak_bg_fill: COLOR_PANEL_BG,
            bg_stroke: Stroke::new(1.0, COLOR_BORDER),
            corner_radius: CornerRadius::same(3),
            fg_stroke: Stroke::new(1.0, COLOR_TEXT_MUTED),
            expansion: 0.0,
        },
        inactive: WidgetVisuals {
            bg_fill: COLOR_WIDGET_BG,
            weak_bg_fill: COLOR_WIDGET_BG,
            bg_stroke: Stroke::new(1.0, COLOR_BORDER),
            corner_radius: CornerRadius::same(3),
            fg_stroke: Stroke::new(1.0, COLOR_TEXT_NORMAL),
            expansion: 0.0,
        },
        hovered: WidgetVisuals {
            bg_fill: COLOR_WIDGET_HOVER,
            weak_bg_fill: COLOR_WIDGET_HOVER,
            bg_stroke: Stroke::new(1.0, COLOR_ACCENT_BLUE),
            corner_radius: CornerRadius::same(3),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 1.0,
        },
        active: WidgetVisuals {
            bg_fill: COLOR_ACCENT_BLUE,
            weak_bg_fill: COLOR_ACCENT_BLUE,
            bg_stroke: Stroke::new(1.0, COLOR_ACCENT_HOVER),
            corner_radius: CornerRadius::same(3),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 1.0,
        },
        open: WidgetVisuals {
            bg_fill: COLOR_WIDGET_ACTIVE,
            weak_bg_fill: COLOR_WIDGET_ACTIVE,
            bg_stroke: Stroke::new(1.0, COLOR_ACCENT_BLUE),
            corner_radius: CornerRadius::same(3),
            fg_stroke: Stroke::new(1.0, Color32::WHITE),
            expansion: 0.0,
        },
    };

    install_theme_style(
        ctx,
        EditorThemePreset::ClassicGodotSlate,
        visuals,
        egui::vec2(8.0, 4.0),
        Margin::same(6),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn stats_us(mut samples_ns: Vec<u128>) -> (f64, f64, f64) {
        samples_ns.sort_unstable();
        let min = samples_ns[0] as f64 / 1_000.0;
        let p50 = samples_ns[samples_ns.len() / 2] as f64 / 1_000.0;
        let p99_idx = ((samples_ns.len() - 1) * 99) / 100;
        let p99 = samples_ns[p99_idx] as f64 / 1_000.0;
        (min, p50, p99)
    }

    #[test]
    fn apply_theme_skips_unchanged_and_switches_immediately() {
        let ctx = egui::Context::default();
        ctx.set_theme(egui::Theme::Dark);

        apply_theme(&ctx, EditorThemePreset::SexOsDarkGlass);
        let installed_sexos = ctx.style_of(egui::Theme::Dark);
        assert_eq!(
            installed_sexos.visuals.panel_fill,
            Color32::from_rgb(0x09, 0x0b, 0x10)
        );
        let state = ctx
            .data(|d| d.get_temp::<AppliedThemeState>(applied_theme_id()))
            .expect("applied theme state recorded");
        assert_eq!(state.preset, EditorThemePreset::SexOsDarkGlass);
        assert_eq!(state.active_theme, egui::Theme::Dark);

        // Same (preset, active_theme, Style Arc) must skip in O(1), keeping the exact Arc.
        apply_theme(&ctx, EditorThemePreset::SexOsDarkGlass);
        assert!(Arc::ptr_eq(&installed_sexos, &ctx.style_of(egui::Theme::Dark)));

        // External ctx.style_mut_of must invalidate the guard via Arc::make_mut copy-on-write.
        ctx.style_mut_of(egui::Theme::Dark, |s| {
            s.visuals.panel_fill = Color32::RED;
        });
        apply_theme(&ctx, EditorThemePreset::SexOsDarkGlass);
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).visuals.panel_fill,
            Color32::from_rgb(0x09, 0x0b, 0x10)
        );

        // External ctx.set_visuals must also invalidate the guard and be restored.
        let mut custom_visuals = Visuals::light();
        custom_visuals.panel_fill = Color32::BLUE;
        ctx.set_visuals(custom_visuals);
        apply_theme(&ctx, EditorThemePreset::SexOsDarkGlass);
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).visuals.panel_fill,
            Color32::from_rgb(0x09, 0x0b, 0x10)
        );

        // Switching presets must apply immediately and identically.
        apply_theme(&ctx, EditorThemePreset::StudioObsidianPro);
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).visuals.panel_fill,
            STUDIO_OBSIDIAN_PANEL
        );
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).spacing.window_margin,
            Margin::same(8)
        );

        apply_theme(&ctx, EditorThemePreset::ClassicGodotSlate);
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).visuals.panel_fill,
            COLOR_PANEL_BG
        );
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).spacing.button_padding,
            egui::vec2(8.0, 4.0)
        );
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).spacing.window_margin,
            Margin::same(6)
        );

        // External ctx.set_theme(Light) must invalidate the guard and apply visuals + spacing
        // consistently to the active Light slot without drifting from Dark.
        ctx.set_theme(egui::Theme::Light);
        apply_theme(&ctx, EditorThemePreset::ClassicGodotSlate);
        assert_eq!(
            ctx.style_of(egui::Theme::Light).visuals.panel_fill,
            COLOR_PANEL_BG
        );
        assert_eq!(
            ctx.style_of(egui::Theme::Light).spacing.window_margin,
            Margin::same(6)
        );
        assert_eq!(
            ctx.style_of(egui::Theme::Dark).visuals.panel_fill,
            COLOR_PANEL_BG
        );

        // Direct theme call also updates the cached guard so subsequent apply_theme skips.
        apply_sexos_dark_glass_theme(&ctx);
        let direct_style = ctx.style_of(egui::Theme::Light);
        assert_eq!(
            direct_style.visuals.panel_fill,
            Color32::from_rgb(0x09, 0x0b, 0x10)
        );
        apply_theme(&ctx, EditorThemePreset::SexOsDarkGlass);
        assert!(Arc::ptr_eq(&direct_style, &ctx.style_of(egui::Theme::Light)));
    }

    #[test]
    #[ignore = "explicit release timing benchmark"]
    fn bench_apply_theme_guarded_vs_unguarded() {
        let ctx = egui::Context::default();
        apply_theme(&ctx, EditorThemePreset::StudioObsidianPro);

        let mut old_ns = Vec::with_capacity(500);
        let mut new_ns = Vec::with_capacity(500);
        for _ in 0..500 {
            let t0 = Instant::now();
            apply_studio_obsidian_theme(black_box(&ctx));
            old_ns.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            apply_theme(black_box(&ctx), black_box(EditorThemePreset::StudioObsidianPro));
            new_ns.push(t1.elapsed().as_nanos());
        }

        let (old_min, old_p50, old_p99) = stats_us(old_ns);
        let (new_min, new_p50, new_p99) = stats_us(new_ns);
        eprintln!(
            "BENCH apply_theme (same preset, 500 iters):\n  old_unguarded min={old_min:.3}us p50={old_p50:.3}us p99={old_p99:.3}us\n  new_guarded   min={new_min:.3}us p50={new_p50:.3}us p99={new_p99:.3}us\n  speedup p50={:.1}x",
            old_p50 / new_p50.max(0.001)
        );
    }
}
