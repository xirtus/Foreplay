// SPDX-License-Identifier: MPL-2.0
//! Fernbank Live Gameplay HUD Overlay (`AssetProfile::Fernbank` only).
//!
//! Renders a sleek Obsidian/Emerald glass overlay in the post-grade `egui` pass
//! so typography and the 1P tactical crosshair remain razor-sharp after the
//! Fernbank lens/grade shader. Track H (`--hyper`) never invokes this module.

use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use foreplay_player::fernbank_brand::FernbankBrandTokens;

/// Brand chip label shown in the top-left Fernbank HUD pill.
pub const FERNBANK_HUD_BRAND_BADGE: &str = "FERNBANK";
/// View-mode tag shown when First-Person Wide mode is active.
pub const FERNBANK_HUD_MODE_1P: &str = "1P WIDE";
/// View-mode tag shown when Third-Person mode is active.
pub const FERNBANK_HUD_MODE_3P: &str = "3P";
/// Low-profile bottom-center gameplay key-hint strip.
pub const FERNBANK_HUD_KEY_HINTS: &str =
    "[LMB] Look/Shoot  [V] 1P/3P  [B] Shoulder  [Space×2] Double Jump  [X] Wingsuit  [Q] Strike  [E] Parry  [G] Gather  [F11] Dump";

/// Live telemetry and visibility state for the Fernbank gameplay HUD overlay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FernbankHudState {
    pub first_person: bool,
    pub speed_mps: f32,
    pub altitude_m: f32,
    pub wetness: f32,
    pub show_hud: bool,
}

impl Default for FernbankHudState {
    fn default() -> Self {
        Self {
            first_person: false,
            speed_mps: 0.0,
            altitude_m: 0.0,
            wetness: 0.0,
            show_hud: true,
        }
    }
}

impl FernbankHudState {
    /// Returns the view-mode tag (`"1P WIDE"` or `"3P"`).
    #[must_use]
    pub const fn mode_label(&self) -> &'static str {
        if self.first_person {
            FERNBANK_HUD_MODE_1P
        } else {
            FERNBANK_HUD_MODE_3P
        }
    }

    /// Formats the compact speed, altitude, and optional rain-wetness readout.
    #[must_use]
    pub fn telemetry_readout(&self) -> String {
        let speed = if self.speed_mps.is_finite() {
            self.speed_mps.max(0.0)
        } else {
            0.0
        };
        let alt = if self.altitude_m.is_finite() {
            self.altitude_m
        } else {
            0.0
        };
        let wet = if self.wetness.is_finite() {
            self.wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if wet > 0.15 {
            format!("{speed:.1} m/s · {alt:.0} m · WET {:.0}%", wet * 100.0)
        } else {
            format!("{speed:.1} m/s · {alt:.0} m")
        }
    }
}

fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

/// Paints the Obsidian/Emerald glass Fernbank Live Gameplay HUD directly on the
/// root `egui::Painter` so no widgets intercept mouse/keyboard gameplay input.
pub fn paint_fernbank_hud(ui: &egui::Ui, state: &FernbankHudState) {
    if !state.show_hud {
        return;
    }
    let rect = ui.max_rect();
    if !rect.is_finite() || rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }

    let tokens = FernbankBrandTokens::default();
    let painter = ui.painter();

    paint_top_left_badge(painter, rect, state, &tokens);
    if state.first_person {
        paint_first_person_crosshair(painter, rect.center(), &tokens);
    }
    paint_bottom_key_hints(painter, rect, &tokens);
}

fn paint_top_left_badge(
    painter: &egui::Painter,
    rect: Rect,
    state: &FernbankHudState,
    tokens: &FernbankBrandTokens,
) {
    let brand_font = FontId::proportional(13.0);
    let mode_font = FontId::monospace(12.0);
    let telemetry_font = FontId::monospace(12.0);

    let brand_galley = painter.layout_no_wrap(
        FERNBANK_HUD_BRAND_BADGE.to_owned(),
        brand_font,
        tokens.accent_fern,
    );
    let mode_color = if state.first_person {
        tokens.accent_amber
    } else {
        tokens.text_primary
    };
    let mode_galley =
        painter.layout_no_wrap(state.mode_label().to_owned(), mode_font, mode_color);
    let sep_galley = painter.layout_no_wrap(
        "·".to_owned(),
        FontId::proportional(13.0),
        tokens.text_muted,
    );
    let telemetry_galley = painter.layout_no_wrap(
        state.telemetry_readout(),
        telemetry_font,
        tokens.text_primary,
    );

    let pad_x = 13.0;
    let gap = 8.0;
    let dot_r = 3.2;
    let pill_h = 30.0;
    let content_w = (dot_r * 2.0)
        + gap
        + brand_galley.size().x
        + gap
        + sep_galley.size().x
        + gap
        + mode_galley.size().x
        + gap
        + sep_galley.size().x
        + gap
        + telemetry_galley.size().x;
    let pill_w = (content_w + pad_x * 2.0).min((rect.width() - 32.0).max(120.0));
    let pill_rect = Rect::from_min_size(rect.min + vec2(18.0, 16.0), vec2(pill_w, pill_h));

    // Subtle drop shadow + obsidian glass fill + emerald glass hairline border.
    painter.rect_filled(
        pill_rect.translate(vec2(0.0, 2.0)),
        15.0,
        Color32::from_black_alpha(72),
    );
    painter.rect_filled(pill_rect, 15.0, tokens.surface_glass);
    painter.rect_stroke(
        pill_rect,
        15.0,
        Stroke::new(1.0, with_alpha(tokens.accent_fern, 128)),
        StrokeKind::Inside,
    );

    let cy = pill_rect.center().y;
    let mut x = pill_rect.min.x + pad_x;

    // Live emerald fern status indicator dot.
    painter.circle_filled(pos2(x + dot_r, cy), dot_r, tokens.accent_fern);
    x += dot_r * 2.0 + gap;

    let bw = brand_galley.size().x;
    let bh = brand_galley.size().y;
    painter.galley(pos2(x, cy - bh * 0.5), brand_galley, tokens.accent_fern);
    x += bw + gap;

    let sw = sep_galley.size().x;
    let sh = sep_galley.size().y;
    painter.galley(
        pos2(x, cy - sh * 0.5),
        sep_galley.clone(),
        tokens.text_muted,
    );
    x += sw + gap;

    let mw = mode_galley.size().x;
    let mh = mode_galley.size().y;
    painter.galley(pos2(x, cy - mh * 0.5), mode_galley, mode_color);
    x += mw + gap;

    painter.galley(pos2(x, cy - sh * 0.5), sep_galley, tokens.text_muted);
    x += sw + gap;

    let th = telemetry_galley.size().y;
    painter.galley(
        pos2(x, cy - th * 0.5),
        telemetry_galley,
        tokens.text_primary,
    );
}

fn paint_first_person_crosshair(
    painter: &egui::Painter,
    center: Pos2,
    tokens: &FernbankBrandTokens,
) {
    let gap = 5.5;
    let len = 7.0;
    let shadow = Stroke::new(3.0, with_alpha(tokens.bg_obsidian, 175));
    let fg = Stroke::new(1.5, with_alpha(tokens.text_primary, 232));

    let ticks = [
        (
            pos2(center.x - gap - len, center.y),
            pos2(center.x - gap, center.y),
        ),
        (
            pos2(center.x + gap, center.y),
            pos2(center.x + gap + len, center.y),
        ),
        (
            pos2(center.x, center.y - gap - len),
            pos2(center.x, center.y - gap),
        ),
        (
            pos2(center.x, center.y + gap),
            pos2(center.x, center.y + gap + len),
        ),
    ];

    for (a, b) in ticks {
        painter.line_segment([a, b], shadow);
    }
    for (a, b) in ticks {
        painter.line_segment([a, b], fg);
    }

    // Crisp emerald center micro-dot with dark halo for bright-sky legibility.
    painter.circle_filled(center, 2.5, with_alpha(tokens.bg_obsidian, 175));
    painter.circle_filled(center, 1.4, tokens.accent_fern);
}

fn paint_bottom_key_hints(painter: &egui::Painter, rect: Rect, tokens: &FernbankBrandTokens) {
    let max_pill_w = (rect.width() - 36.0).max(160.0);
    let pad_x = 14.0;
    let max_text_w = (max_pill_w - pad_x * 2.0).max(120.0);

    let mut font = FontId::monospace(11.5);
    let mut galley = painter.layout_no_wrap(
        FERNBANK_HUD_KEY_HINTS.to_owned(),
        font.clone(),
        tokens.text_primary,
    );
    if galley.size().x > max_text_w {
        let shrink = (max_text_w / galley.size().x).clamp(0.55, 1.0);
        font.size *= shrink;
        galley = painter.layout_no_wrap(
            FERNBANK_HUD_KEY_HINTS.to_owned(),
            font.clone(),
            tokens.text_primary,
        );
    }

    let pill_w = (galley.size().x + pad_x * 2.0).min(max_pill_w);
    let pill_h = (galley.size().y + 10.0).max(24.0);
    let center = pos2(rect.center().x, rect.max.y - 14.0 - pill_h * 0.5);
    let pill_rect = Rect::from_center_size(center, vec2(pill_w, pill_h));

    painter.rect_filled(
        pill_rect.translate(vec2(0.0, 2.0)),
        12.0,
        Color32::from_black_alpha(64),
    );
    painter.rect_filled(pill_rect, 12.0, with_alpha(tokens.surface_glass, 212));
    painter.rect_stroke(
        pill_rect,
        12.0,
        Stroke::new(1.0, with_alpha(tokens.gallery.frame_border_idle, 180)),
        StrokeKind::Inside,
    );

    painter.text(
        pill_rect.center(),
        Align2::CENTER_CENTER,
        FERNBANK_HUD_KEY_HINTS,
        font,
        tokens.text_primary,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::fernbank_brand::audit_fernbank_surface_strings;

    fn run_headless_hud(viewport: [f32; 2], state: &FernbankHudState) -> usize {
        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                vec2(viewport[0], viewport[1]),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            paint_fernbank_hud(ui, state);
        });
        let shape_count = out.shapes.len();
        out.textures_delta.clear();
        shape_count
    }

    #[test]
    fn fernbank_hud_renders_cleanly_in_third_person_and_first_person_modes() {
        let third_person = FernbankHudState {
            first_person: false,
            speed_mps: 6.4,
            altitude_m: 14.0,
            wetness: 0.0,
            show_hud: true,
        };
        let first_person = FernbankHudState {
            first_person: true,
            ..third_person
        };
        let hidden = FernbankHudState {
            show_hud: false,
            ..first_person
        };

        let shapes_3p = run_headless_hud([1280.0, 720.0], &third_person);
        let shapes_1p = run_headless_hud([1280.0, 720.0], &first_person);
        let shapes_hidden = run_headless_hud([1280.0, 720.0], &hidden);

        assert!(shapes_3p > 0, "expected visible HUD shapes in 3P mode");
        assert!(
            shapes_1p > shapes_3p,
            "expected extra crosshair shapes in 1P mode (1P={shapes_1p}, 3P={shapes_3p})"
        );
        assert_eq!(shapes_hidden, 0, "hidden HUD must emit zero shapes");
    }

    #[test]
    fn fernbank_hud_surface_strings_pass_brand_isolation_audit() {
        let dry_3p = FernbankHudState {
            first_person: false,
            speed_mps: 3.5,
            altitude_m: 8.0,
            wetness: 0.0,
            show_hud: true,
        };
        let wet_1p = FernbankHudState {
            first_person: true,
            speed_mps: 24.8,
            altitude_m: 112.0,
            wetness: 0.72,
            show_hud: true,
        };
        let readout_dry = dry_3p.telemetry_readout();
        let readout_wet = wet_1p.telemetry_readout();

        let surfaces = [
            FERNBANK_HUD_BRAND_BADGE,
            dry_3p.mode_label(),
            wet_1p.mode_label(),
            FERNBANK_HUD_KEY_HINTS,
            readout_dry.as_str(),
            readout_wet.as_str(),
        ];
        assert_eq!(audit_fernbank_surface_strings(&surfaces), Ok(()));
    }

    #[test]
    fn fernbank_hud_handles_compact_viewport_and_non_finite_telemetry() {
        let edge_state = FernbankHudState {
            first_person: true,
            speed_mps: f32::NAN,
            altitude_m: f32::INFINITY,
            wetness: f32::NEG_INFINITY,
            show_hud: true,
        };
        let shapes = run_headless_hud([640.0, 360.0], &edge_state);
        assert!(shapes > 0);
        assert_eq!(edge_state.telemetry_readout(), "0.0 m/s · 0 m");
    }
}
