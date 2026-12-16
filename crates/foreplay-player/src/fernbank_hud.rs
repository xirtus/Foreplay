// SPDX-License-Identifier: MPL-2.0
//! Fernbank Live Gameplay HUD Overlay (`AssetProfile::Fernbank` only).
//!
//! Renders a sleek Obsidian/Emerald glass overlay in the post-grade `egui` pass
//! so typography and the 1P tactical crosshair remain razor-sharp after the
//! Fernbank lens/grade shader. Track H (`--hyper`) never invokes this module.

use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use foreplay_player::fernbank_brand::FernbankBrandTokens;

/// Brand chip label shown in the top-right Fernbank HUD pill.
pub const FERNBANK_HUD_BRAND_BADGE: &str = "FERNBANK";
/// View-mode tag shown when First-Person Wide mode is active.
pub const FERNBANK_HUD_MODE_1P: &str = "1P WIDE";
/// View-mode tag shown when Third-Person mode is active.
pub const FERNBANK_HUD_MODE_3P: &str = "3P";
/// Low-profile bottom-center gameplay key-hint strip.
pub const FERNBANK_HUD_KEY_HINTS: &str =
    "[F5] Zones  [F6] Waterfall  [F7] Voyager  [F8] Drive  [F9] Snow  [F10] Skate  [U] Wingsuit  [V] 1P/3P";

/// Metadata for each of the 6 Fernbank showcase zones displayed in the quick-nav strip & map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FernbankShowcaseZone {
    pub index: u8,
    pub key_hint: &'static str,
    pub short_label: &'static str,
    pub match_name: &'static str,
    pub features: [&'static str; 3],
}

/// Canonical 6-zone Fernbank showcase directory.
pub const FERNBANK_SHOWCASE_ZONES: [FernbankShowcaseZone; 6] = [
    FernbankShowcaseZone {
        index: 1,
        key_hint: "F5",
        short_label: "1 Coastal Bay",
        match_name: "COASTAL BAY",
        features: ["Ocean Swell & Foam", "Shoreline Wetness", "Coastal Cliffs"],
    },
    FernbankShowcaseZone {
        index: 2,
        key_hint: "F6",
        short_label: "2 Waterfall Cliff",
        match_name: "WATERFALL CLIFF",
        features: ["Cascading Mist", "Wet Rock Sheen", "Lens Droplets"],
    },
    FernbankShowcaseZone {
        index: 3,
        key_hint: "F7",
        short_label: "3 Voyager Arena",
        match_name: "VOYAGER ARENA",
        features: ["Tactical Optics 1x-8x", "Ballistic BDC", "Cover & Targets"],
    },
    FernbankShowcaseZone {
        index: 4,
        key_hint: "F8",
        short_label: "4 CitySample Highway",
        match_name: "CITYSAMPLE HIGHWAY",
        features: ["Apex GT Physics", "Nitro Boost", "Coastal Overpass"],
    },
    FernbankShowcaseZone {
        index: 5,
        key_hint: "F9",
        short_label: "5 X-Tricky Peak",
        match_name: "X-TRICKY PEAK",
        features: ["Alpine Powder", "Aerial Trick Combos", "Carve Trails"],
    },
    FernbankShowcaseZone {
        index: 6,
        key_hint: "F10",
        short_label: "6 Skate3 Plaza",
        match_name: "SKATE3 PLAZA",
        features: ["Concrete Bowls", "Grind Rails", "Flow Lines"],
    },
];

/// Optional Wave 30+ showcase navigator & Voyager ADS optic overlay controls.
///
/// Kept separate from [`FernbankHudState`] so existing callers that construct
/// `FernbankHudState` without `..Default::default()` continue compiling cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FernbankHudExtras {
    /// Toggle full 6-zone showcase map & feature checklist overlay (`Tab` / `M`).
    pub show_zone_map: bool,
    /// Voyager ADS optic overlay: `(optic_kind 0..=4, ads_blend 0.0..=1.0)`.
    /// `0` = Iron Micro-Dot, `1` = Red Dot, `2` = Holographic Ring,
    /// `3` = ACOG 4x Chevron BDC, `4` = Sniper 8x Mil-Dot.
    pub voyager_optic: Option<(u8, f32)>,
}

/// Live telemetry and visibility state for the Fernbank gameplay HUD overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct FernbankHudState {
    pub first_person: bool,
    pub speed_mps: f32,
    pub altitude_m: f32,
    pub wetness: f32,
    pub show_hud: bool,
    pub zone_name: &'static str,
    pub mode_pill: Option<String>,
}

impl Default for FernbankHudState {
    fn default() -> Self {
        Self {
            first_person: false,
            speed_mps: 0.0,
            altitude_m: 0.0,
            wetness: 0.0,
            show_hud: true,
            zone_name: "COASTAL BAY",
            mode_pill: None,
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
    paint_fernbank_hud_with_extras(ui, state, &FernbankHudExtras::default());
}

/// Paints the Fernbank Live Gameplay HUD plus optional Wave 30+ showcase zone map
/// and Voyager 1:1 ADS optic reticle overlays.
pub fn paint_fernbank_hud_with_extras(
    ui: &egui::Ui,
    state: &FernbankHudState,
    extras: &FernbankHudExtras,
) {
    if !state.show_hud {
        return;
    }
    let rect = ui.max_rect();
    if !rect.is_finite() || rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }

    let tokens = FernbankBrandTokens::default();
    let painter = ui.painter();

    let active_ads = extras
        .voyager_optic
        .map(|(_, blend)| blend.clamp(0.0, 1.0))
        .unwrap_or(0.0);
    if let Some((optic_kind, ads_blend)) = extras.voyager_optic {
        if ads_blend > 0.02 {
            paint_voyager_optic_reticle(painter, rect, optic_kind, ads_blend, &tokens);
        }
    }

    paint_top_right_badge(painter, rect, state, &tokens);
    if rect.width() >= 1120.0 {
        paint_top_center_zone_strip(painter, rect, state.zone_name, &tokens);
    }
    if state.first_person && active_ads <= 0.35 {
        paint_first_person_crosshair(painter, rect.center(), &tokens);
    }
    if let Some(mode_text) = state.mode_pill.as_deref().filter(|s| !s.is_empty()) {
        paint_mode_pill(painter, rect, mode_text, &tokens);
    }
    if extras.show_zone_map {
        paint_zone_map_overlay(painter, rect, state.zone_name, &tokens);
    }
    paint_bottom_key_hints(painter, rect, &tokens);
}

const TOP_RIGHT_BADGE_MARGIN_X: f32 = 16.0;
const TOP_RIGHT_BADGE_TOP_Y: f32 = 14.0;
const BOTTOM_KEY_HINTS_CLEARANCE_Y: f32 = 48.0;
const MODE_PILL_CLEARANCE_Y: f32 = 78.0;

fn top_right_badge_rect(rect: Rect, pill_w: f32, pill_h: f32) -> Rect {
    let min_x = (rect.right() - TOP_RIGHT_BADGE_MARGIN_X - pill_w)
        .max(rect.left() + TOP_RIGHT_BADGE_MARGIN_X);
    let min_y = rect.top() + TOP_RIGHT_BADGE_TOP_Y;
    Rect::from_min_size(pos2(min_x, min_y), vec2(pill_w, pill_h))
}

fn bottom_key_hints_rect(rect: Rect, pill_w: f32, pill_h: f32) -> Rect {
    let bottom_y = (rect.bottom() - BOTTOM_KEY_HINTS_CLEARANCE_Y).max(rect.top() + pill_h);
    let center = pos2(rect.center().x, bottom_y - pill_h * 0.5);
    Rect::from_center_size(center, vec2(pill_w, pill_h))
}

fn mode_pill_rect(rect: Rect, pill_w: f32, pill_h: f32) -> Rect {
    let bottom_y = (rect.bottom() - MODE_PILL_CLEARANCE_Y).max(rect.top() + pill_h);
    let center = pos2(rect.center().x, bottom_y - pill_h * 0.5);
    Rect::from_center_size(center, vec2(pill_w, pill_h))
}

fn paint_top_right_badge(
    painter: &egui::Painter,
    rect: Rect,
    state: &FernbankHudState,
    tokens: &FernbankBrandTokens,
) {
    let brand_font = FontId::proportional(13.0);
    let zone_font = FontId::monospace(11.5);
    let mode_font = FontId::monospace(12.0);
    let telemetry_font = FontId::monospace(12.0);

    let brand_galley = painter.layout_no_wrap(
        FERNBANK_HUD_BRAND_BADGE.to_owned(),
        brand_font,
        tokens.accent_fern,
    );
    let zone_galley = (!state.zone_name.is_empty()).then(|| {
        painter.layout_no_wrap(state.zone_name.to_owned(), zone_font, tokens.text_primary)
    });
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
    let zone_w = zone_galley
        .as_ref()
        .map_or(0.0, |g| gap + sep_galley.size().x + gap + g.size().x);
    let content_w = (dot_r * 2.0)
        + gap
        + brand_galley.size().x
        + zone_w
        + gap
        + sep_galley.size().x
        + gap
        + mode_galley.size().x
        + gap
        + sep_galley.size().x
        + gap
        + telemetry_galley.size().x;
    let pill_w = (content_w + pad_x * 2.0)
        .min((rect.width() - TOP_RIGHT_BADGE_MARGIN_X * 2.0).max(120.0));
    let pill_rect = top_right_badge_rect(rect, pill_w, pill_h);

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

    if let Some(zg) = zone_galley {
        painter.galley(
            pos2(x, cy - sh * 0.5),
            sep_galley.clone(),
            tokens.text_muted,
        );
        x += sw + gap;
        let zw = zg.size().x;
        let zh = zg.size().y;
        painter.galley(pos2(x, cy - zh * 0.5), zg, tokens.text_primary);
        x += zw + gap;
    }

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

fn paint_mode_pill(
    painter: &egui::Painter,
    rect: Rect,
    text: &str,
    tokens: &FernbankBrandTokens,
) {
    let max_pill_w = (rect.width() - 48.0).max(160.0);
    let pad_x = 14.0;
    let max_text_w = (max_pill_w - pad_x * 2.0).max(120.0);

    let mut font = FontId::monospace(12.0);
    let mut galley = painter.layout_no_wrap(text.to_owned(), font.clone(), tokens.accent_amber);
    if galley.size().x > max_text_w {
        let shrink = (max_text_w / galley.size().x).clamp(0.65, 1.0);
        font.size *= shrink;
        galley = painter.layout_no_wrap(text.to_owned(), font.clone(), tokens.accent_amber);
    }

    let pill_w = (galley.size().x + pad_x * 2.0).min(max_pill_w);
    let pill_h = (galley.size().y + 10.0).max(24.0);
    let pill_rect = mode_pill_rect(rect, pill_w, pill_h);
    let radius = (pill_h * 0.5).min(12.0);

    painter.rect_filled(
        pill_rect.translate(vec2(0.0, 2.0)),
        radius,
        Color32::from_black_alpha(76),
    );
    painter.rect_filled(pill_rect, radius, with_alpha(tokens.surface_glass, 232));
    painter.rect_stroke(
        pill_rect,
        radius,
        Stroke::new(1.0, with_alpha(tokens.accent_amber, 165)),
        StrokeKind::Inside,
    );
    painter.text(
        pill_rect.center(),
        Align2::CENTER_CENTER,
        text,
        font,
        tokens.accent_amber,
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
    let max_pill_w = (rect.width() - 32.0).max(160.0);
    let pad_x = 12.0;
    let max_text_w = (max_pill_w - pad_x * 2.0).max(120.0);

    let mut font = FontId::monospace(10.5);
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
    let pill_h = (galley.size().y + 8.0).max(20.0);
    let pill_rect = bottom_key_hints_rect(rect, pill_w, pill_h);
    let radius = (pill_h * 0.5).min(11.0);

    painter.rect_filled(
        pill_rect.translate(vec2(0.0, 2.0)),
        radius,
        Color32::from_black_alpha(64),
    );
    painter.rect_filled(pill_rect, radius, with_alpha(tokens.surface_glass, 212));
    painter.rect_stroke(
        pill_rect,
        radius,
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

fn is_active_zone(zone: &FernbankShowcaseZone, active_zone_name: &str) -> bool {
    active_zone_name.eq_ignore_ascii_case(zone.match_name)
        || active_zone_name
            .to_ascii_uppercase()
            .contains(zone.match_name)
}

fn top_center_zone_strip_rect(rect: Rect) -> Rect {
    let strip_w = 248.0;
    let strip_h = 26.0;
    let min_x = (rect.center().x - strip_w * 0.5).max(rect.left() + 502.0);
    let min_y = rect.top() + TOP_RIGHT_BADGE_TOP_Y;
    Rect::from_min_size(pos2(min_x, min_y), vec2(strip_w, strip_h))
}

fn paint_top_center_zone_strip(
    painter: &egui::Painter,
    rect: Rect,
    active_zone_name: &str,
    tokens: &FernbankBrandTokens,
) {
    let strip_rect = top_center_zone_strip_rect(rect);
    let radius = 13.0;
    painter.rect_filled(
        strip_rect.translate(vec2(0.0, 2.0)),
        radius,
        Color32::from_black_alpha(64),
    );
    painter.rect_filled(strip_rect, radius, with_alpha(tokens.surface_glass, 218));
    painter.rect_stroke(
        strip_rect,
        radius,
        Stroke::new(1.0, with_alpha(tokens.gallery.frame_border_idle, 180)),
        StrokeKind::Inside,
    );

    let step = (strip_rect.width() - 24.0) / 6.0;
    let cy = strip_rect.center().y;
    for (idx, zone) in FERNBANK_SHOWCASE_ZONES.iter().enumerate() {
        let active = is_active_zone(zone, active_zone_name);
        let cx = strip_rect.left() + 12.0 + step * (idx as f32 + 0.5);
        let pip_rect = Rect::from_center_size(pos2(cx, cy), vec2(30.0, 18.0));
        if active {
            painter.rect_filled(pip_rect, 9.0, with_alpha(tokens.accent_fern, 46));
            painter.rect_stroke(
                pip_rect,
                9.0,
                Stroke::new(1.0, with_alpha(tokens.accent_fern, 210)),
                StrokeKind::Inside,
            );
        }
        let label = format!("{}·{}", zone.index, zone.key_hint);
        let color = if active {
            tokens.accent_fern
        } else {
            tokens.text_muted
        };
        painter.text(
            pip_rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::monospace(10.0),
            color,
        );
    }
}

fn paint_zone_map_overlay(
    painter: &egui::Painter,
    rect: Rect,
    active_zone_name: &str,
    tokens: &FernbankBrandTokens,
) {
    let panel_w = (rect.width() - 64.0).clamp(320.0, 760.0);
    let panel_h = (rect.height() - 140.0).clamp(240.0, 390.0);
    let panel_rect = Rect::from_center_size(rect.center(), vec2(panel_w, panel_h));

    painter.rect_filled(
        rect,
        0.0,
        Color32::from_rgba_unmultiplied(8, 12, 14, 138),
    );
    painter.rect_filled(
        panel_rect.translate(vec2(0.0, 6.0)),
        14.0,
        Color32::from_black_alpha(120),
    );
    painter.rect_filled(panel_rect, 14.0, with_alpha(tokens.bg_obsidian, 242));
    painter.rect_stroke(
        panel_rect,
        14.0,
        Stroke::new(1.2, with_alpha(tokens.accent_fern, 165)),
        StrokeKind::Inside,
    );

    painter.text(
        pos2(panel_rect.left() + 20.0, panel_rect.top() + 22.0),
        Align2::LEFT_CENTER,
        "FERNBANK 6-ZONE SHOWCASE NAVIGATOR",
        FontId::proportional(14.5),
        tokens.accent_fern,
    );
    painter.text(
        pos2(panel_rect.right() - 20.0, panel_rect.top() + 22.0),
        Align2::RIGHT_CENTER,
        "F5 - F10 FAST TRAVEL",
        FontId::monospace(11.0),
        tokens.text_muted,
    );

    let cols = 3usize;
    let rows = 2usize;
    let pad_x = 18.0;
    let top_y = panel_rect.top() + 46.0;
    let gap = 12.0;
    let card_w = (panel_rect.width() - pad_x * 2.0 - gap * (cols as f32 - 1.0)) / cols as f32;
    let card_h = (panel_rect.height() - 66.0 - gap * (rows as f32 - 1.0)) / rows as f32;

    for (idx, zone) in FERNBANK_SHOWCASE_ZONES.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let min_x = panel_rect.left() + pad_x + col as f32 * (card_w + gap);
        let min_y = top_y + row as f32 * (card_h + gap);
        let card = Rect::from_min_size(pos2(min_x, min_y), vec2(card_w, card_h));
        let active = is_active_zone(zone, active_zone_name);

        let border_color = if active {
            tokens.accent_fern
        } else {
            with_alpha(tokens.gallery.frame_border_idle, 190)
        };
        let fill_color = if active {
            with_alpha(tokens.surface_glass, 245)
        } else {
            with_alpha(tokens.surface_glass, 196)
        };

        painter.rect_filled(card, 10.0, fill_color);
        painter.rect_stroke(
            card,
            10.0,
            Stroke::new(if active { 1.6 } else { 1.0 }, border_color),
            StrokeKind::Inside,
        );

        if active {
            let bar = Rect::from_min_size(card.min, vec2(card.width(), 3.0));
            painter.rect_filled(bar, 2.0, tokens.accent_fern);
        }

        painter.text(
            pos2(card.left() + 12.0, card.top() + 20.0),
            Align2::LEFT_CENTER,
            zone.short_label,
            FontId::proportional(13.0),
            if active {
                tokens.accent_amber
            } else {
                tokens.text_primary
            },
        );
        painter.text(
            pos2(card.right() - 12.0, card.top() + 20.0),
            Align2::RIGHT_CENTER,
            format!("[{}]", zone.key_hint),
            FontId::monospace(10.5),
            if active {
                tokens.accent_fern
            } else {
                tokens.text_muted
            },
        );

        for (f_idx, feat) in zone.features.iter().enumerate() {
            let fy = card.top() + 44.0 + f_idx as f32 * 18.0;
            if fy + 8.0 < card.bottom() {
                painter.circle_filled(
                    pos2(card.left() + 16.0, fy),
                    2.2,
                    if active {
                        tokens.accent_fern
                    } else {
                        tokens.text_muted
                    },
                );
                painter.text(
                    pos2(card.left() + 25.0, fy),
                    Align2::LEFT_CENTER,
                    *feat,
                    FontId::monospace(10.5),
                    tokens.text_muted,
                );
            }
        }
    }
}

fn paint_voyager_optic_reticle(
    painter: &egui::Painter,
    rect: Rect,
    optic_kind: u8,
    ads_blend: f32,
    tokens: &FernbankBrandTokens,
) {
    let blend = ads_blend.clamp(0.0, 1.0);
    let alpha = (blend * 240.0).round() as u8;
    let center = rect.center();
    let halo = Stroke::new(2.4, with_alpha(tokens.bg_obsidian, (blend * 180.0) as u8));
    let crimson = Color32::from_rgba_unmultiplied(245, 78, 72, alpha);
    let amber = with_alpha(tokens.accent_amber, alpha);
    let fern = with_alpha(tokens.accent_fern, alpha);
    let ivory = with_alpha(tokens.text_primary, alpha);

    match optic_kind {
        0 => {
            // Iron / Tactical Micro-Dot
            painter.circle_stroke(center, 11.0, Stroke::new(1.2, with_alpha(tokens.text_muted, alpha / 2)));
            painter.circle_filled(center, 2.8, with_alpha(tokens.bg_obsidian, alpha));
            painter.circle_filled(center, 1.7, fern);
        }
        1 => {
            // Red Dot Reflex
            let r = 24.0;
            painter.circle_stroke(center, r, Stroke::new(2.6, with_alpha(tokens.bg_obsidian, (blend * 195.0) as u8)));
            painter.circle_stroke(center, r, Stroke::new(1.2, with_alpha(tokens.text_muted, alpha)));
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                let p0 = pos2(center.x + dx * (r - 5.0), center.y + dy * (r - 5.0));
                let p1 = pos2(center.x + dx * (r - 1.0), center.y + dy * (r - 1.0));
                painter.line_segment([p0, p1], Stroke::new(1.4, ivory));
            }
            painter.circle_filled(center, 3.0, with_alpha(tokens.bg_obsidian, alpha));
            painter.circle_filled(center, 2.0, crimson);
        }
        2 => {
            // Holographic 65-MOA Ring
            let r = 30.0;
            painter.circle_stroke(center, r, Stroke::new(1.6, crimson));
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                let p0 = pos2(center.x + dx * (r - 6.0), center.y + dy * (r - 6.0));
                let p1 = pos2(center.x + dx * (r + 4.0), center.y + dy * (r + 4.0));
                painter.line_segment([p0, p1], Stroke::new(1.6, crimson));
            }
            painter.circle_filled(center, 2.6, with_alpha(tokens.bg_obsidian, alpha));
            painter.circle_filled(center, 1.5, crimson);
        }
        3 => {
            // ACOG 4x Chevron BDC
            let scope_r = (rect.height() * 0.24).clamp(90.0, 165.0);
            painter.circle_stroke(center, scope_r, Stroke::new(6.0, with_alpha(tokens.bg_obsidian, (blend * 210.0) as u8)));
            painter.circle_stroke(center, scope_r, Stroke::new(1.3, with_alpha(tokens.accent_fern, alpha / 2)));

            let apex = center;
            let left_wing = pos2(center.x - 8.5, center.y + 9.5);
            let right_wing = pos2(center.x + 8.5, center.y + 9.5);
            painter.line_segment([left_wing, apex], halo);
            painter.line_segment([apex, right_wing], halo);
            painter.line_segment([left_wing, apex], Stroke::new(2.0, amber));
            painter.line_segment([apex, right_wing], Stroke::new(2.0, amber));

            // Vertical BDC stadia ladder (200m / 400m / 600m)
            let bdc_bottom = pos2(center.x, center.y + scope_r * 0.72);
            painter.line_segment([pos2(center.x, center.y + 12.0), bdc_bottom], Stroke::new(1.3, ivory));
            for (i, half_w) in [10.0_f32, 7.5, 5.5].iter().enumerate() {
                let y = center.y + 24.0 + i as f32 * 18.0;
                painter.line_segment(
                    [pos2(center.x - half_w, y), pos2(center.x + half_w, y)],
                    Stroke::new(1.3, ivory),
                );
            }
            painter.text(
                pos2(center.x + scope_r - 18.0, center.y - scope_r + 18.0),
                Align2::RIGHT_TOP,
                "4X BDC",
                FontId::monospace(10.5),
                amber,
            );
        }
        _ => {
            // Sniper 8x Mil-Dot Scope Vignette
            let scope_r = (rect.height() * 0.34).clamp(115.0, 225.0);
            let vig_alpha = (blend * 215.0).round() as u8;
            let vig_color = with_alpha(tokens.bg_obsidian, vig_alpha);
            // Outer dark scope framing rectangles around the circular aperture.
            let left_w = (center.x - scope_r).max(0.0);
            let right_w = (rect.right() - (center.x + scope_r)).max(0.0);
            let top_h = (center.y - scope_r).max(0.0);
            let bot_h = (rect.bottom() - (center.y + scope_r)).max(0.0);
            if left_w > 0.0 {
                painter.rect_filled(Rect::from_min_size(rect.min, vec2(left_w, rect.height())), 0.0, vig_color);
            }
            if right_w > 0.0 {
                painter.rect_filled(Rect::from_min_size(pos2(center.x + scope_r, rect.top()), vec2(right_w, rect.height())), 0.0, vig_color);
            }
            if top_h > 0.0 {
                painter.rect_filled(Rect::from_min_size(pos2(center.x - scope_r, rect.top()), vec2(scope_r * 2.0, top_h)), 0.0, vig_color);
            }
            if bot_h > 0.0 {
                painter.rect_filled(Rect::from_min_size(pos2(center.x - scope_r, center.y + scope_r), vec2(scope_r * 2.0, bot_h)), 0.0, vig_color);
            }
            painter.circle_stroke(center, scope_r + 18.0, Stroke::new(38.0, vig_color));
            painter.circle_stroke(center, scope_r, Stroke::new(2.0, with_alpha(tokens.text_muted, alpha)));

            // Fine crosshair + mil-dot stadia ticks
            let fine = Stroke::new(1.1, ivory);
            painter.line_segment([pos2(center.x - scope_r, center.y), pos2(center.x + scope_r, center.y)], fine);
            painter.line_segment([pos2(center.x, center.y - scope_r), pos2(center.x, center.y + scope_r)], fine);
            for step in 1..=4 {
                let d = step as f32 * (scope_r * 0.18);
                painter.circle_filled(pos2(center.x + d, center.y), 2.0, ivory);
                painter.circle_filled(pos2(center.x - d, center.y), 2.0, ivory);
                painter.circle_filled(pos2(center.x, center.y + d), 2.0, ivory);
                painter.circle_filled(pos2(center.x, center.y - d), 2.0, ivory);
            }
            painter.circle_filled(center, 2.2, fern);
            painter.text(
                pos2(center.x, center.y + scope_r - 20.0),
                Align2::CENTER_BOTTOM,
                "8X MIL-DOT",
                FontId::monospace(10.5),
                fern,
            );
        }
    }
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
            zone_name: "WATERFALL CLIFF",
            mode_pill: None,
        };
        let first_person = FernbankHudState {
            first_person: true,
            ..third_person.clone()
        };
        let with_pill = FernbankHudState {
            mode_pill: Some("APEX GT · 142 km/h · GEAR 4 · NITRO 85% · CHASSIS 74%".into()),
            ..third_person.clone()
        };
        let hidden = FernbankHudState {
            show_hud: false,
            ..first_person.clone()
        };

        let shapes_3p = run_headless_hud([1280.0, 720.0], &third_person);
        let shapes_1p = run_headless_hud([1280.0, 720.0], &first_person);
        let shapes_pill = run_headless_hud([1280.0, 720.0], &with_pill);
        let shapes_hidden = run_headless_hud([1280.0, 720.0], &hidden);

        assert!(shapes_3p > 0, "expected visible HUD shapes in 3P mode");
        assert!(
            shapes_1p > shapes_3p,
            "expected extra crosshair shapes in 1P mode (1P={shapes_1p}, 3P={shapes_3p})"
        );
        assert!(
            shapes_pill > shapes_3p,
            "expected extra mode pill shapes when mode_pill is set"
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
            zone_name: "COASTAL BAY",
            mode_pill: Some("APEX GT · 142 km/h · GEAR 4 · NITRO 85% · CHASSIS 74%".into()),
        };
        let wet_1p = FernbankHudState {
            first_person: true,
            speed_mps: 24.8,
            altitude_m: 112.0,
            wetness: 0.72,
            show_hud: true,
            zone_name: "VOYAGER ARENA",
            mode_pill: Some("CARBINE (30+1) · ACOG 4x · LEAN · HITS 6".into()),
        };
        let readout_dry = dry_3p.telemetry_readout();
        let readout_wet = wet_1p.telemetry_readout();

        let surfaces = [
            FERNBANK_HUD_BRAND_BADGE,
            dry_3p.zone_name,
            wet_1p.zone_name,
            dry_3p.mode_label(),
            wet_1p.mode_label(),
            FERNBANK_HUD_KEY_HINTS,
            readout_dry.as_str(),
            readout_wet.as_str(),
            dry_3p.mode_pill.as_deref().unwrap(),
            wet_1p.mode_pill.as_deref().unwrap(),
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
            zone_name: "X-TRICKY PEAK",
            mode_pill: Some("UBER TRICKY · 4,200 PTS · 720 INDY GRAB".into()),
        };
        let shapes = run_headless_hud([640.0, 360.0], &edge_state);
        assert!(shapes > 0);
        assert_eq!(edge_state.telemetry_readout(), "0.0 m/s · 0 m");
    }

    #[test]
    fn fernbank_hud_layout_avoids_top_left_box_and_bottom_status_bar() {
        for [w, h] in [
            [1280.0_f32, 720.0],
            [1920.0, 1080.0],
            [1440.0, 900.0],
            [1680.0, 1050.0],
        ] {
            let viewport = Rect::from_min_size(Pos2::ZERO, vec2(w, h));
            let top_left_hyper_box = Rect::from_min_size(pos2(24.0, 24.0), vec2(464.0, 74.0));
            let bottom_status_bar =
                Rect::from_min_max(pos2(0.0, h - 40.0), pos2(w, h));

            let badge = top_right_badge_rect(viewport, 380.0, 30.0);
            assert!(
                !badge.intersects(top_left_hyper_box),
                "top-right badge {badge:?} must not overlap top-left Hyper box on {w}x{h}"
            );
            assert!(
                (badge.right() - (viewport.right() - TOP_RIGHT_BADGE_MARGIN_X)).abs() < 0.01,
                "badge should anchor to top-right margin on {w}x{h}"
            );
            assert!(
                (badge.top() - TOP_RIGHT_BADGE_TOP_Y).abs() < 0.01,
                "badge should sit at top + 14.0 on {w}x{h}"
            );

            let hints = bottom_key_hints_rect(viewport, 680.0, 22.0);
            assert!(
                !hints.intersects(bottom_status_bar),
                "key-hint strip {hints:?} must sit cleanly above bottom status bar on {w}x{h}"
            );
            assert!(
                (hints.bottom() - (viewport.bottom() - BOTTOM_KEY_HINTS_CLEARANCE_Y)).abs() < 0.01,
                "key-hint strip bottom should clear bottom status bar by 48px on {w}x{h}"
            );

            let mode_pill = mode_pill_rect(viewport, 420.0, 24.0);
            assert!(
                !mode_pill.intersects(hints),
                "mode pill {mode_pill:?} must sit cleanly above key-hint strip {hints:?} on {w}x{h}"
            );
            assert!(
                !mode_pill.intersects(bottom_status_bar),
                "mode pill {mode_pill:?} must not intersect bottom status bar on {w}x{h}"
            );

            let zone_strip = top_center_zone_strip_rect(viewport);
            assert!(
                !zone_strip.intersects(top_left_hyper_box),
                "top-center zone strip {zone_strip:?} must not overlap top-left box on {w}x{h}"
            );
            assert!(
                !zone_strip.intersects(badge),
                "top-center zone strip {zone_strip:?} must not overlap top-right badge on {w}x{h}"
            );
        }
    }

    fn run_headless_hud_with_extras(
        viewport: [f32; 2],
        state: &FernbankHudState,
        extras: &FernbankHudExtras,
    ) -> usize {
        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                vec2(viewport[0], viewport[1]),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            paint_fernbank_hud_with_extras(ui, state, extras);
        });
        let shape_count = out.shapes.len();
        out.textures_delta.clear();
        shape_count
    }

    #[test]
    fn fernbank_hud_zone_map_and_voyager_optics_render_cleanly() {
        let base_state = FernbankHudState {
            first_person: true,
            speed_mps: 4.2,
            altitude_m: 18.0,
            wetness: 0.15,
            show_hud: true,
            zone_name: "VOYAGER ARENA",
            mode_pill: None,
        };
        let base_shapes = run_headless_hud_with_extras(
            [1280.0, 720.0],
            &base_state,
            &FernbankHudExtras::default(),
        );
        let map_shapes = run_headless_hud_with_extras(
            [1280.0, 720.0],
            &base_state,
            &FernbankHudExtras {
                show_zone_map: true,
                voyager_optic: None,
            },
        );
        assert!(
            map_shapes > base_shapes + 12,
            "6-zone showcase map should emit cards & checklists (map={map_shapes}, base={base_shapes})"
        );

        for kind in 0..=4u8 {
            let optic_shapes = run_headless_hud_with_extras(
                [1280.0, 720.0],
                &base_state,
                &FernbankHudExtras {
                    show_zone_map: false,
                    voyager_optic: Some((kind, 0.90)),
                },
            );
            assert!(
                optic_shapes > 0,
                "optic kind {kind} should render cleanly during ADS"
            );
        }

        let hidden_shapes = run_headless_hud_with_extras(
            [1280.0, 720.0],
            &FernbankHudState {
                show_hud: false,
                ..base_state
            },
            &FernbankHudExtras {
                show_zone_map: true,
                voyager_optic: Some((4, 1.0)),
            },
        );
        assert_eq!(hidden_shapes, 0, "hidden HUD must suppress map and optic overlays");
    }

    #[test]
    fn fernbank_hud_zone_map_and_optics_pass_brand_isolation_audit() {
        let mut strings: Vec<&'static str> = vec![
            "FERNBANK 6-ZONE SHOWCASE NAVIGATOR",
            "F5 - F10 FAST TRAVEL",
            "4X BDC",
            "8X MIL-DOT",
        ];
        for zone in &FERNBANK_SHOWCASE_ZONES {
            strings.push(zone.key_hint);
            strings.push(zone.short_label);
            strings.push(zone.match_name);
            strings.extend_from_slice(&zone.features);
        }
        assert_eq!(audit_fernbank_surface_strings(&strings), Ok(()));
    }
}
