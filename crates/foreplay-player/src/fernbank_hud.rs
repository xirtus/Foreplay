// SPDX-License-Identifier: MPL-2.0
//! Fernbank Live Gameplay HUD Overlay (`AssetProfile::Fernbank` only).
//!
//! Renders a sleek Obsidian/Emerald glass overlay in the post-grade `egui` pass
//! so typography and the 1P tactical crosshair remain razor-sharp after the
//! Fernbank lens/grade shader. Track H (`--hyper`) never invokes this module.

use crate::fernbank_zones::FernbankZone;
use egui::{Align2, Color32, FontId, Id, Pos2, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use foreplay_player::fernbank_brand::FernbankBrandTokens;

/// Brand chip label shown in the top-right Fernbank HUD pill.
pub const FERNBANK_HUD_BRAND_BADGE: &str = "FERNBANK";
/// View-mode tag shown when First-Person Wide mode is active.
pub const FERNBANK_HUD_MODE_1P: &str = "1P WIDE";
/// View-mode tag shown when Third-Person mode is active.
pub const FERNBANK_HUD_MODE_3P: &str = "3P";
/// Low-profile bottom-center gameplay key-hint strip.
pub const FERNBANK_HUD_KEY_HINTS: &str = "[F5] Zones  [F6] Waterfall  [F7] Sisko  [F8] Drive  [F9] Snow  [F10] Skate  [U] Wingsuit  [V] 1P/3P";

/// Metadata for each of the 6 Fernbank showcase zones displayed in the quick-nav strip & map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FernbankShowcaseZone {
    pub index: u8,
    pub key_hint: &'static str,
    pub short_label: &'static str,
    pub match_name: &'static str,
    pub features: [&'static str; 3],
}

/// Canonical 7-zone Fernbank showcase directory.
pub const FERNBANK_SHOWCASE_ZONES: [FernbankShowcaseZone; 7] = [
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
        short_label: "3 Sisko Arena",
        match_name: "SISKO ARENA",
        features: ["Tactical Optics 1x-8x", "Ballistic BDC", "Cover & Targets"],
    },
    FernbankShowcaseZone {
        index: 4,
        key_hint: "F8",
        short_label: "4 Coastal Highway",
        match_name: "COASTAL HIGHWAY",
        features: ["Apex GT Physics", "Nitro Boost", "Coastal Overpass"],
    },
    FernbankShowcaseZone {
        index: 5,
        key_hint: "F9",
        short_label: "5 Alpine Peak",
        match_name: "ALPINE PEAK",
        features: ["Alpine Powder", "Aerial Trick Combos", "Carve Trails"],
    },
    FernbankShowcaseZone {
        index: 6,
        key_hint: "F10",
        short_label: "6 Skate Plaza",
        match_name: "SKATE PLAZA",
        features: ["Concrete Bowls", "Grind Rails", "Flow Lines"],
    },
    FernbankShowcaseZone {
        index: 7,
        key_hint: "7",
        short_label: "7 Aegean Harbor",
        match_name: "AEGEAN HARBOR",
        features: ["1950s Greek Alleys", "Storm Drainage", "Props & Rooftops"],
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

/// Live player spatial context passed to [`paint_fernbank_hud_with_actions`]
/// for the GTA/RAGE-style directional compass bar and 2D mini-island radar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FernbankHudNavContext {
    pub player_pos: [f32; 3],
    pub player_yaw_rad: f32,
}

impl Default for FernbankHudNavContext {
    fn default() -> Self {
        Self {
            player_pos: [0.0, 2.0, 0.0],
            player_yaw_rad: 0.0,
        }
    }
}

/// Quick-warp vehicle & activity presets shown in the Fernbank Fast-Travel Map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FernbankQuickWarp {
    ApexGt,
    VanguardMuscle,
    Outlander4x4,
    Surfboard,
    Snowboard,
    Skateboard,
    Wingsuit,
    VoyagerFps,
}

impl FernbankQuickWarp {
    /// All 8 quick-warp vehicles & activities in display order.
    pub const ALL: [Self; 8] = [
        Self::ApexGt,
        Self::VanguardMuscle,
        Self::Outlander4x4,
        Self::Surfboard,
        Self::Snowboard,
        Self::Skateboard,
        Self::Wingsuit,
        Self::VoyagerFps,
    ];

    /// Display label on the quick-warp pill.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ApexGt => "Apex GT",
            Self::VanguardMuscle => "Vanguard Muscle",
            Self::Outlander4x4 => "Outlander 4x4",
            Self::Surfboard => "Surfboard",
            Self::Snowboard => "Snowboard",
            Self::Skateboard => "Skateboard",
            Self::Wingsuit => "Wingsuit",
            Self::VoyagerFps => "Sisko Combat",
        }
    }

    /// Compact tag plotted next to the vehicle/activity pin on the radar minimap.
    #[must_use]
    pub const fn radar_tag(self) -> &'static str {
        match self {
            Self::ApexGt => "GT",
            Self::VanguardMuscle => "V8",
            Self::Outlander4x4 => "4x4",
            Self::Surfboard => "SURF",
            Self::Snowboard => "SNOW",
            Self::Skateboard => "SK8",
            Self::Wingsuit => "WING",
            Self::VoyagerFps => "FPS",
        }
    }

    /// Destination [`FernbankZone`] for this vehicle or activity.
    #[must_use]
    pub const fn zone(self) -> FernbankZone {
        match self {
            Self::ApexGt | Self::VanguardMuscle | Self::Outlander4x4 => {
                FernbankZone::CitySampleHighway
            }
            Self::Surfboard => FernbankZone::CoastalBay,
            Self::Snowboard => FernbankZone::XTrickyPeak,
            Self::Skateboard => FernbankZone::SkatePlaza,
            Self::Wingsuit => FernbankZone::WaterfallCliff,
            Self::VoyagerFps => FernbankZone::VoyagerArena,
        }
    }

    /// World `(x, z)` pin coordinates on the 2D mini-island radar, offset slightly
    /// from zone centers so pins remain distinct and clickable.
    #[must_use]
    pub const fn radar_world_xz(self) -> (f32, f32) {
        match self {
            Self::ApexGt => (-176.0, 128.0),
            Self::VanguardMuscle => (-142.0, 128.0),
            Self::Outlander4x4 => (-160.0, 86.0),
            Self::Surfboard => (16.0, 22.0),
            Self::Snowboard => (202.0, 160.0),
            Self::Skateboard => (-78.0, -112.0),
            Self::Wingsuit => (124.0, -108.0),
            Self::VoyagerFps => (158.0, -72.0),
        }
    }
}

/// Interactive action emitted by the Fernbank Fast-Travel Map overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneMapAction {
    /// Clicked one of the zone cards or numbered zone pins (`0..7`).
    Zone(usize),
    /// Clicked one of the Quick Warp vehicle/activity pills or radar pins.
    QuickWarp(FernbankQuickWarp),
}

/// Interactive output returned by [`paint_fernbank_hud_with_actions`] when the
/// player clicks a zone card, quick-warp pill, or radar pin in the fast-travel map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FernbankHudOutput {
    pub clicked_zone: Option<usize>,
    pub clicked_quick_warp: Option<FernbankQuickWarp>,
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
    let _ = paint_fernbank_hud_with_actions(ui, state, extras, None);
}

/// Paints the Fernbank Live Gameplay HUD, directional compass bar, and optional
/// clickable 6-zone showcase map + mini-island radar, returning any clicked zone
/// index (`0..6`) for instant fast-travel.
pub fn paint_fernbank_hud_with_actions(
    ui: &egui::Ui,
    state: &FernbankHudState,
    extras: &FernbankHudExtras,
    nav: Option<&FernbankHudNavContext>,
) -> FernbankHudOutput {
    let mut output = FernbankHudOutput::default();
    if !state.show_hud {
        return output;
    }
    let rect = ui.max_rect();
    if !rect.is_finite() || rect.width() <= 1.0 || rect.height() <= 1.0 {
        return output;
    }

    let tokens = FernbankBrandTokens::default();
    let nav_ctx = nav.copied().unwrap_or_default();

    let active_ads = extras
        .voyager_optic
        .map(|(_, blend)| blend.clamp(0.0, 1.0))
        .unwrap_or(0.0);
    if let Some((optic_kind, ads_blend)) = extras.voyager_optic {
        if ads_blend > 0.02 {
            paint_voyager_optic_reticle(ui.painter(), rect, optic_kind, ads_blend, &tokens);
        }
    }

    paint_top_right_badge(ui.painter(), rect, state, &tokens);
    if rect.width() >= 1120.0 {
        paint_top_center_zone_strip(ui.painter(), rect, state.zone_name, &tokens);
        paint_top_compass_bar(ui.painter(), rect, state.zone_name, &nav_ctx, &tokens);
    }
    if state.first_person && active_ads <= 0.35 {
        paint_first_person_crosshair(ui.painter(), rect.center(), &tokens);
    }
    if let Some(mode_text) = state.mode_pill.as_deref().filter(|s| !s.is_empty()) {
        paint_mode_pill(ui.painter(), rect, mode_text, &tokens);
    }
    if extras.show_zone_map {
        if let Some(action) = paint_zone_map_overlay(ui, rect, state.zone_name, &nav_ctx, &tokens) {
            match action {
                ZoneMapAction::Zone(idx) => output.clicked_zone = Some(idx),
                ZoneMapAction::QuickWarp(warp) => output.clicked_quick_warp = Some(warp),
            }
        }
    }
    paint_bottom_key_hints(ui.painter(), rect, &tokens);
    output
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
    let mode_galley = painter.layout_no_wrap(state.mode_label().to_owned(), mode_font, mode_color);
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
    let pill_w =
        (content_w + pad_x * 2.0).min((rect.width() - TOP_RIGHT_BADGE_MARGIN_X * 2.0).max(120.0));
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

fn paint_mode_pill(painter: &egui::Painter, rect: Rect, text: &str, tokens: &FernbankBrandTokens) {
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

fn wrap_angle_pi(angle: f32) -> f32 {
    let mut a =
        (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    if !a.is_finite() {
        a = 0.0;
    }
    a
}

fn zone_compass_name(zone: FernbankZone) -> &'static str {
    match zone {
        FernbankZone::CoastalBay => "Bay",
        FernbankZone::WaterfallCliff => "Waterfall",
        FernbankZone::VoyagerArena => "Sisko",
        FernbankZone::CitySampleHighway => "Highway",
        FernbankZone::XTrickyPeak => "Alpine",
        FernbankZone::SkatePlaza => "Skate",
        FernbankZone::AegeanHarbor => "Aegean",
    }
}

fn zone_accent_color32(zone: FernbankZone) -> Color32 {
    let [r, g, b, _] = zone.waypoint().accent_rgba;
    Color32::from_rgb(
        (r.clamp(0.0, 1.0) * 255.0) as u8,
        (g.clamp(0.0, 1.0) * 255.0) as u8,
        (b.clamp(0.0, 1.0) * 255.0) as u8,
    )
}

fn zone_horizontal_distance_m(player_pos: [f32; 3], target_pos: [f32; 3]) -> i32 {
    let dx = target_pos[0] - player_pos[0];
    let dz = target_pos[2] - player_pos[2];
    let dist = dx.hypot(dz);
    if dist.is_finite() {
        dist.round() as i32
    } else {
        0
    }
}

fn top_compass_bar_rect(rect: Rect) -> Rect {
    let bar_w = 340.0_f32.min((rect.width() - 920.0).max(276.0));
    let bar_h = 28.0;
    let min_x = (rect.center().x - bar_w * 0.5).max(rect.left() + 502.0);
    let min_y = rect.top() + TOP_RIGHT_BADGE_TOP_Y + 30.0;
    Rect::from_min_size(pos2(min_x, min_y), vec2(bar_w, bar_h))
}

/// Paints a sleek GTA/RAGE-style directional compass strip at top-center showing
/// cardinal directions (`N / E / S / W`) and live bearing markers to all 6 zones
/// with distance in meters.
pub fn paint_top_compass_bar(
    painter: &egui::Painter,
    rect: Rect,
    active_zone_name: &str,
    nav: &FernbankHudNavContext,
    tokens: &FernbankBrandTokens,
) {
    let bar_rect = top_compass_bar_rect(rect);
    let radius = 12.0;

    painter.rect_filled(
        bar_rect.translate(vec2(0.0, 2.0)),
        radius,
        Color32::from_black_alpha(64),
    );
    painter.rect_filled(bar_rect, radius, with_alpha(tokens.surface_glass, 218));
    painter.rect_stroke(
        bar_rect,
        radius,
        Stroke::new(1.0, with_alpha(tokens.gallery.frame_border_idle, 180)),
        StrokeKind::Inside,
    );

    let cx = bar_rect.center().x;
    let cy = bar_rect.center().y;
    let half_w = (bar_rect.width() * 0.5 - 14.0).max(40.0);
    let half_fov = 75.0_f32.to_radians();

    // Center lubber caret.
    painter.line_segment(
        [
            pos2(cx, bar_rect.top() + 2.0),
            pos2(cx, bar_rect.top() + 6.0),
        ],
        Stroke::new(1.5, tokens.accent_fern),
    );

    let cardinals: [(&str, f32); 8] = [
        ("N", 0.0),
        ("NE", std::f32::consts::FRAC_PI_4),
        ("E", std::f32::consts::FRAC_PI_2),
        ("SE", 3.0 * std::f32::consts::FRAC_PI_4),
        ("S", std::f32::consts::PI),
        ("SW", -3.0 * std::f32::consts::FRAC_PI_4),
        ("W", -std::f32::consts::FRAC_PI_2),
        ("NW", -std::f32::consts::FRAC_PI_4),
    ];
    for (label, angle) in cardinals {
        let rel = wrap_angle_pi(angle - nav.player_yaw_rad);
        if rel.abs() <= half_fov {
            let x = cx + (rel / half_fov) * half_w;
            let is_primary = label.len() == 1;
            painter.text(
                pos2(x, bar_rect.top() + 9.0),
                Align2::CENTER_CENTER,
                label,
                FontId::monospace(if is_primary { 10.0 } else { 8.5 }),
                if is_primary {
                    tokens.text_primary
                } else {
                    tokens.text_muted
                },
            );
        }
    }

    // Plot live bearing markers for all 6 zones.
    for (idx, zone) in FernbankZone::ALL.iter().enumerate() {
        let wp = zone.waypoint();
        let dx = wp.spawn_pos[0] - nav.player_pos[0];
        let dz = wp.spawn_pos[2] - nav.player_pos[2];
        let dist_m = zone_horizontal_distance_m(nav.player_pos, wp.spawn_pos);
        let bearing = dx.atan2(-dz);
        let rel = wrap_angle_pi(bearing - nav.player_yaw_rad);
        let accent = zone_accent_color32(*zone);
        let active = is_active_zone(&FERNBANK_SHOWCASE_ZONES[idx], active_zone_name);

        if rel.abs() <= half_fov {
            let x = cx + (rel / half_fov) * half_w;
            let marker_y = cy + 5.5;
            painter.circle_filled(pos2(x, marker_y - 5.5), 2.3, accent);
            let tag = format!("{} {}m", zone_compass_name(*zone), dist_m);
            painter.text(
                pos2(x, marker_y + 2.5),
                Align2::CENTER_CENTER,
                tag,
                FontId::monospace(8.5),
                if active { tokens.accent_amber } else { accent },
            );
        } else {
            // Edge pip so off-axis zones remain easy to locate by turning left/right.
            let edge_x = if rel < 0.0 {
                bar_rect.left() + 8.0
            } else {
                bar_rect.right() - 8.0
            };
            painter.circle_filled(pos2(edge_x, cy + 4.0), 2.0, with_alpha(accent, 190));
        }
    }
}

fn project_world_to_radar(world_x: f32, world_z: f32, radar_rect: Rect) -> Pos2 {
    // Covers all 6 zones: Highway (-160, 110), Skate (-95, -130), Bay (0, 0),
    // Waterfall/Voyager (140, -90), X-Tricky (220, 180).
    let min_x = -210.0_f32;
    let max_x = 270.0_f32;
    let min_z = -180.0_f32;
    let max_z = 230.0_f32;
    let u = ((world_x - min_x) / (max_x - min_x)).clamp(0.05, 0.95);
    let v = ((world_z - min_z) / (max_z - min_z)).clamp(0.05, 0.95);
    pos2(
        radar_rect.left() + u * radar_rect.width(),
        radar_rect.top() + v * radar_rect.height(),
    )
}

fn paint_zone_map_overlay(
    ui: &egui::Ui,
    rect: Rect,
    active_zone_name: &str,
    nav: &FernbankHudNavContext,
    tokens: &FernbankBrandTokens,
) -> Option<ZoneMapAction> {
    let mut action: Option<ZoneMapAction> = None;
    let panel_w = (rect.width() - 48.0).clamp(520.0, 920.0);
    let panel_h = (rect.height() - 120.0).clamp(320.0, 440.0);
    let panel_rect = Rect::from_center_size(rect.center(), vec2(panel_w, panel_h));

    {
        let painter = ui.painter();
        painter.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(8, 12, 14, 138));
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
            "CLICK ZONE OR F5-F10 TO FAST TRAVEL",
            FontId::monospace(11.0),
            tokens.text_muted,
        );
    }

    let pad_x = 18.0;
    let top_y = panel_rect.top() + 46.0;
    let body_h = (panel_rect.height() - 64.0).max(200.0);
    let radar_w = (panel_w * 0.34).clamp(170.0, 265.0);
    let radar_rect = Rect::from_min_size(
        pos2(panel_rect.left() + pad_x, top_y),
        vec2(radar_w, body_h),
    );

    // Left panel: 2D mini-island radar diagram with clickable [1]..[6] pins & player arrow.
    {
        let painter = ui.painter();
        painter.rect_filled(radar_rect, 10.0, with_alpha(tokens.surface_glass, 210));
        painter.rect_stroke(
            radar_rect,
            10.0,
            Stroke::new(1.0, with_alpha(tokens.gallery.frame_border_idle, 190)),
            StrokeKind::Inside,
        );

        // Subtle radar grid & island ring.
        for frac in [0.25_f32, 0.5, 0.75] {
            let gx = radar_rect.left() + radar_rect.width() * frac;
            let gy = radar_rect.top() + radar_rect.height() * frac;
            painter.line_segment(
                [
                    pos2(gx, radar_rect.top() + 8.0),
                    pos2(gx, radar_rect.bottom() - 8.0),
                ],
                Stroke::new(0.6, with_alpha(tokens.text_muted, 42)),
            );
            painter.line_segment(
                [
                    pos2(radar_rect.left() + 8.0, gy),
                    pos2(radar_rect.right() - 8.0, gy),
                ],
                Stroke::new(0.6, with_alpha(tokens.text_muted, 42)),
            );
        }
        painter.text(
            pos2(radar_rect.center().x, radar_rect.top() + 10.0),
            Align2::CENTER_CENTER,
            "N",
            FontId::monospace(9.5),
            tokens.accent_fern,
        );
        painter.text(
            pos2(radar_rect.center().x, radar_rect.bottom() - 10.0),
            Align2::CENTER_CENTER,
            "S",
            FontId::monospace(9.5),
            tokens.text_muted,
        );
        painter.text(
            pos2(radar_rect.left() + 10.0, radar_rect.center().y),
            Align2::CENTER_CENTER,
            "W",
            FontId::monospace(9.5),
            tokens.text_muted,
        );
        painter.text(
            pos2(radar_rect.right() - 10.0, radar_rect.center().y),
            Align2::CENTER_CENTER,
            "E",
            FontId::monospace(9.5),
            tokens.text_muted,
        );

        let bay_pt = project_world_to_radar(0.0, 0.0, radar_rect);
        for zone in FernbankZone::ALL.iter().skip(1) {
            let wp = zone.waypoint();
            let pt = project_world_to_radar(wp.spawn_pos[0], wp.spawn_pos[2], radar_rect);
            painter.line_segment(
                [bay_pt, pt],
                Stroke::new(0.8, with_alpha(tokens.text_muted, 60)),
            );
        }
    }

    // Clickable radar pins [1]..[6].
    for (idx, zone) in FernbankZone::ALL.iter().enumerate() {
        let wp = zone.waypoint();
        let pin_pos = project_world_to_radar(wp.spawn_pos[0], wp.spawn_pos[2], radar_rect);
        let pin_rect = Rect::from_center_size(pin_pos, vec2(22.0, 22.0));
        let resp = ui.interact(
            pin_rect,
            Id::new(("fernbank_radar_pin", idx)),
            Sense::click(),
        );
        if resp.clicked() {
            action = Some(ZoneMapAction::Zone(idx));
        }

        let active = is_active_zone(&FERNBANK_SHOWCASE_ZONES[idx], active_zone_name);
        let hovered = resp.hovered();
        let accent = zone_accent_color32(*zone);
        let painter = ui.painter();

        if active || hovered {
            painter.circle_stroke(
                pin_pos,
                11.0,
                Stroke::new(
                    1.5,
                    if hovered {
                        tokens.accent_amber
                    } else {
                        tokens.accent_fern
                    },
                ),
            );
        }
        painter.circle_filled(pin_pos, 7.5, accent);
        painter.text(
            pin_pos,
            Align2::CENTER_CENTER,
            format!("{}", idx + 1),
            FontId::monospace(9.5),
            tokens.bg_obsidian,
        );
        painter.text(
            pos2(pin_pos.x, pin_pos.y + 13.5),
            Align2::CENTER_CENTER,
            zone_compass_name(*zone),
            FontId::monospace(8.5),
            if active || hovered {
                tokens.text_primary
            } else {
                tokens.text_muted
            },
        );
    }

    // Player heading arrow on radar.
    {
        let painter = ui.painter();
        let p_pos = project_world_to_radar(nav.player_pos[0], nav.player_pos[2], radar_rect);
        let (sy, cy) = nav.player_yaw_rad.sin_cos();
        let fwd = vec2(sy, -cy);
        let right = vec2(cy, sy);
        let tip = p_pos + fwd * 8.0;
        let left = p_pos - fwd * 5.0 - right * 4.5;
        let right_pt = p_pos - fwd * 5.0 + right * 4.5;
        painter.line_segment([left, tip], Stroke::new(2.0, tokens.text_primary));
        painter.line_segment([right_pt, tip], Stroke::new(2.0, tokens.text_primary));
        painter.circle_filled(p_pos, 2.5, tokens.accent_amber);
    }

    // Clickable vehicle & activity pins on the radar minimap.
    for (idx, warp) in FernbankQuickWarp::ALL.iter().enumerate() {
        let (wx, wz) = warp.radar_world_xz();
        let pin_pos = project_world_to_radar(wx, wz, radar_rect);
        let pin_rect = Rect::from_center_size(pin_pos, vec2(18.0, 18.0));
        let resp = ui.interact(
            pin_rect,
            Id::new(("fernbank_radar_warp_pin", idx)),
            Sense::click(),
        );
        if resp.clicked() {
            action = Some(ZoneMapAction::QuickWarp(*warp));
        }
        let hovered = resp.hovered();
        let accent = zone_accent_color32(warp.zone());
        let painter = ui.painter();
        let r = if hovered { 5.2 } else { 4.2 };
        let diamond = vec![
            pos2(pin_pos.x, pin_pos.y - r),
            pos2(pin_pos.x + r, pin_pos.y),
            pos2(pin_pos.x, pin_pos.y + r),
            pos2(pin_pos.x - r, pin_pos.y),
        ];
        painter.add(egui::Shape::convex_polygon(
            diamond,
            if hovered { tokens.accent_amber } else { accent },
            Stroke::new(1.0, tokens.bg_obsidian),
        ));
        painter.text(
            pos2(pin_pos.x, pin_pos.y - 8.5),
            Align2::CENTER_CENTER,
            warp.radar_tag(),
            FontId::monospace(7.5),
            if hovered {
                tokens.accent_amber
            } else {
                tokens.text_primary
            },
        );
    }

    // Right panel: 2x3 clickable zone cards.
    let cards_left = radar_rect.right() + 14.0;
    let cards_w = (panel_rect.right() - pad_x - cards_left).max(260.0);
    let cols = 2usize;
    let rows = 3usize;
    let gap = 10.0;
    let card_w = (cards_w - gap * (cols as f32 - 1.0)) / cols as f32;
    let card_h = (body_h - gap * (rows as f32 - 1.0)) / rows as f32;

    for (idx, zone) in FERNBANK_SHOWCASE_ZONES.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let min_x = cards_left + col as f32 * (card_w + gap);
        let min_y = top_y + row as f32 * (card_h + gap);
        let card = Rect::from_min_size(pos2(min_x, min_y), vec2(card_w, card_h));

        let resp = ui.interact(card, Id::new(("fernbank_zone_card", idx)), Sense::click());
        if resp.clicked() {
            action = Some(ZoneMapAction::Zone(idx));
        }

        let active = is_active_zone(zone, active_zone_name);
        let hovered = resp.hovered();
        let dist_m =
            zone_horizontal_distance_m(nav.player_pos, FernbankZone::ALL[idx].waypoint().spawn_pos);

        let border_color = if hovered {
            tokens.accent_amber
        } else if active {
            tokens.accent_fern
        } else {
            with_alpha(tokens.gallery.frame_border_idle, 190)
        };
        let fill_color = if hovered || active {
            with_alpha(tokens.surface_glass, 245)
        } else {
            with_alpha(tokens.surface_glass, 196)
        };

        let painter = ui.painter();
        painter.rect_filled(card, 10.0, fill_color);
        painter.rect_stroke(
            card,
            10.0,
            Stroke::new(if active || hovered { 1.6 } else { 1.0 }, border_color),
            StrokeKind::Inside,
        );

        if active {
            let bar = Rect::from_min_size(card.min, vec2(card.width(), 3.0));
            painter.rect_filled(bar, 2.0, tokens.accent_fern);
        }

        painter.text(
            pos2(card.left() + 12.0, card.top() + 18.0),
            Align2::LEFT_CENTER,
            zone.short_label,
            FontId::proportional(12.5),
            if hovered || active {
                tokens.accent_amber
            } else {
                tokens.text_primary
            },
        );
        painter.text(
            pos2(card.right() - 12.0, card.top() + 18.0),
            Align2::RIGHT_CENTER,
            format!("{dist_m}m [{}]", zone.key_hint),
            FontId::monospace(10.0),
            if hovered {
                tokens.accent_amber
            } else if active {
                tokens.accent_fern
            } else {
                tokens.text_muted
            },
        );

        for (f_idx, feat) in zone.features.iter().enumerate() {
            let fy = card.top() + 38.0 + f_idx as f32 * 16.0;
            if fy + 8.0 < card.bottom() {
                painter.circle_filled(
                    pos2(card.left() + 16.0, fy),
                    2.0,
                    if active || hovered {
                        tokens.accent_fern
                    } else {
                        tokens.text_muted
                    },
                );
                painter.text(
                    pos2(card.left() + 24.0, fy),
                    Align2::LEFT_CENTER,
                    *feat,
                    FontId::monospace(10.0),
                    tokens.text_muted,
                );
            }
        }
    }

    // Compact "QUICK WARP · VEHICLES & ACTIVITIES" bar below the 2x3 zone panel.
    let warp_bar_h = 50.0;
    let warp_bar_top = panel_rect.bottom() + 6.0;
    let warp_bar_rect = Rect::from_min_size(
        pos2(panel_rect.left(), warp_bar_top),
        vec2(panel_w, warp_bar_h),
    );
    {
        let painter = ui.painter();
        painter.rect_filled(
            warp_bar_rect.translate(vec2(0.0, 4.0)),
            12.0,
            Color32::from_black_alpha(110),
        );
        painter.rect_filled(warp_bar_rect, 12.0, with_alpha(tokens.bg_obsidian, 242));
        painter.rect_stroke(
            warp_bar_rect,
            12.0,
            Stroke::new(1.1, with_alpha(tokens.accent_fern, 165)),
            StrokeKind::Inside,
        );
        painter.text(
            pos2(warp_bar_rect.left() + 14.0, warp_bar_rect.top() + 11.0),
            Align2::LEFT_CENTER,
            "QUICK WARP · VEHICLES & ACTIVITIES",
            FontId::monospace(9.5),
            tokens.accent_fern,
        );
    }

    let pill_pad_x = 12.0;
    let pill_gap = 6.0;
    let count = FernbankQuickWarp::ALL.len();
    let pill_w = ((warp_bar_rect.width() - pill_pad_x * 2.0 - pill_gap * (count as f32 - 1.0))
        / count as f32)
        .max(40.0);
    let pill_h = 22.0;
    let pill_y = warp_bar_rect.top() + 22.0;
    for (idx, warp) in FernbankQuickWarp::ALL.iter().enumerate() {
        let px = warp_bar_rect.left() + pill_pad_x + idx as f32 * (pill_w + pill_gap);
        let pill_rect = Rect::from_min_size(pos2(px, pill_y), vec2(pill_w, pill_h));
        let resp = ui.interact(
            pill_rect,
            Id::new(("fernbank_quick_warp_pill", idx)),
            Sense::click(),
        );
        if resp.clicked() {
            action = Some(ZoneMapAction::QuickWarp(*warp));
        }
        let hovered = resp.hovered();
        let accent = zone_accent_color32(warp.zone());
        let painter = ui.painter();
        painter.rect_filled(
            pill_rect,
            7.0,
            if hovered {
                with_alpha(tokens.surface_glass, 248)
            } else {
                with_alpha(tokens.surface_glass, 200)
            },
        );
        painter.rect_stroke(
            pill_rect,
            7.0,
            Stroke::new(
                if hovered { 1.4 } else { 1.0 },
                if hovered {
                    tokens.accent_amber
                } else {
                    with_alpha(accent, 185)
                },
            ),
            StrokeKind::Inside,
        );
        let label = if pill_w < 74.0 {
            warp.radar_tag()
        } else {
            warp.label()
        };
        painter.text(
            pill_rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(if pill_w < 90.0 { 9.5 } else { 10.5 }),
            if hovered {
                tokens.accent_amber
            } else {
                tokens.text_primary
            },
        );
    }

    action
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
            painter.circle_stroke(
                center,
                11.0,
                Stroke::new(1.2, with_alpha(tokens.text_muted, alpha / 2)),
            );
            painter.circle_filled(center, 2.8, with_alpha(tokens.bg_obsidian, alpha));
            painter.circle_filled(center, 1.7, fern);
        }
        1 => {
            // Red Dot Reflex
            let r = 24.0;
            painter.circle_stroke(
                center,
                r,
                Stroke::new(2.6, with_alpha(tokens.bg_obsidian, (blend * 195.0) as u8)),
            );
            painter.circle_stroke(
                center,
                r,
                Stroke::new(1.2, with_alpha(tokens.text_muted, alpha)),
            );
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
            painter.circle_stroke(
                center,
                scope_r,
                Stroke::new(6.0, with_alpha(tokens.bg_obsidian, (blend * 210.0) as u8)),
            );
            painter.circle_stroke(
                center,
                scope_r,
                Stroke::new(1.3, with_alpha(tokens.accent_fern, alpha / 2)),
            );

            let apex = center;
            let left_wing = pos2(center.x - 8.5, center.y + 9.5);
            let right_wing = pos2(center.x + 8.5, center.y + 9.5);
            painter.line_segment([left_wing, apex], halo);
            painter.line_segment([apex, right_wing], halo);
            painter.line_segment([left_wing, apex], Stroke::new(2.0, amber));
            painter.line_segment([apex, right_wing], Stroke::new(2.0, amber));

            // Vertical BDC stadia ladder (200m / 400m / 600m)
            let bdc_bottom = pos2(center.x, center.y + scope_r * 0.72);
            painter.line_segment(
                [pos2(center.x, center.y + 12.0), bdc_bottom],
                Stroke::new(1.3, ivory),
            );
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
                painter.rect_filled(
                    Rect::from_min_size(rect.min, vec2(left_w, rect.height())),
                    0.0,
                    vig_color,
                );
            }
            if right_w > 0.0 {
                painter.rect_filled(
                    Rect::from_min_size(
                        pos2(center.x + scope_r, rect.top()),
                        vec2(right_w, rect.height()),
                    ),
                    0.0,
                    vig_color,
                );
            }
            if top_h > 0.0 {
                painter.rect_filled(
                    Rect::from_min_size(
                        pos2(center.x - scope_r, rect.top()),
                        vec2(scope_r * 2.0, top_h),
                    ),
                    0.0,
                    vig_color,
                );
            }
            if bot_h > 0.0 {
                painter.rect_filled(
                    Rect::from_min_size(
                        pos2(center.x - scope_r, center.y + scope_r),
                        vec2(scope_r * 2.0, bot_h),
                    ),
                    0.0,
                    vig_color,
                );
            }
            painter.circle_stroke(center, scope_r + 18.0, Stroke::new(38.0, vig_color));
            painter.circle_stroke(
                center,
                scope_r,
                Stroke::new(2.0, with_alpha(tokens.text_muted, alpha)),
            );

            // Fine crosshair + mil-dot stadia ticks
            let fine = Stroke::new(1.1, ivory);
            painter.line_segment(
                [
                    pos2(center.x - scope_r, center.y),
                    pos2(center.x + scope_r, center.y),
                ],
                fine,
            );
            painter.line_segment(
                [
                    pos2(center.x, center.y - scope_r),
                    pos2(center.x, center.y + scope_r),
                ],
                fine,
            );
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
            zone_name: "SISKO ARENA",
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
            zone_name: "ALPINE PEAK",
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
            let bottom_status_bar = Rect::from_min_max(pos2(0.0, h - 40.0), pos2(w, h));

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
            zone_name: "SISKO ARENA",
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
        assert_eq!(
            hidden_shapes, 0,
            "hidden HUD must suppress map and optic overlays"
        );
    }

    #[test]
    fn fernbank_hud_zone_map_and_optics_pass_brand_isolation_audit() {
        let mut strings: Vec<&'static str> = vec![
            "FERNBANK 6-ZONE SHOWCASE NAVIGATOR",
            "CLICK ZONE OR F5-F10 TO FAST TRAVEL",
            "QUICK WARP · VEHICLES & ACTIVITIES",
            "4X BDC",
            "8X MIL-DOT",
        ];
        for warp in FernbankQuickWarp::ALL {
            strings.push(warp.label());
            strings.push(warp.radar_tag());
        }
        for zone in &FERNBANK_SHOWCASE_ZONES {
            strings.push(zone.key_hint);
            strings.push(zone.short_label);
            strings.push(zone.match_name);
            strings.extend_from_slice(&zone.features);
        }
        for z in FernbankZone::ALL {
            strings.push(zone_compass_name(z));
        }
        assert_eq!(audit_fernbank_surface_strings(&strings), Ok(()));
    }

    #[test]
    fn fernbank_hud_compass_bar_and_clickable_zone_map_work() {
        let state = FernbankHudState {
            first_person: false,
            speed_mps: 0.0,
            altitude_m: 2.0,
            wetness: 0.0,
            show_hud: true,
            zone_name: "COASTAL BAY",
            mode_pill: None,
        };
        let nav = FernbankHudNavContext {
            player_pos: [0.0, 2.0, 0.0],
            player_yaw_rad: 0.0,
        };
        let viewport = Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0));
        let top_left_hyper_box = Rect::from_min_size(pos2(24.0, 24.0), vec2(464.0, 74.0));
        let compass_rect = top_compass_bar_rect(viewport);
        assert!(
            !compass_rect.intersects(top_left_hyper_box),
            "compass bar {compass_rect:?} must not overlap top-left box"
        );
        assert!(
            !compass_rect.intersects(top_center_zone_strip_rect(viewport)),
            "compass bar {compass_rect:?} must sit below top-center zone strip"
        );

        // Click on the 4th zone card (Coastal Highway: col=1, row=1) inside the 1280x720 modal.
        let panel_w = (1280.0_f32 - 48.0).clamp(520.0, 920.0);
        let panel_h = (720.0_f32 - 120.0).clamp(320.0, 440.0);
        let panel_rect = Rect::from_center_size(viewport.center(), vec2(panel_w, panel_h));
        let pad_x = 18.0;
        let top_y = panel_rect.top() + 46.0;
        let body_h = (panel_rect.height() - 64.0).max(200.0);
        let radar_w = (panel_w * 0.34).clamp(170.0, 265.0);
        let cards_left = panel_rect.left() + pad_x + radar_w + 14.0;
        let cards_w = (panel_rect.right() - pad_x - cards_left).max(260.0);
        let card_w = (cards_w - 10.0) / 2.0;
        let card_h = (body_h - 20.0) / 3.0;
        let click_pos = pos2(
            cards_left + card_w + 10.0 + card_w * 0.5,
            top_y + card_h + 10.0 + card_h * 0.5,
        );

        let ctx = egui::Context::default();
        let extras = FernbankHudExtras {
            show_zone_map: true,
            voyager_optic: None,
        };
        // Frame 1: register widget rects; Frame 2: press; Frame 3: release -> clicked().
        let mut clicked = None;
        for step in 0..3 {
            let mut raw = egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            };
            if step == 1 {
                raw.events.push(egui::Event::PointerMoved(click_pos));
                raw.events.push(egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                });
            } else if step == 2 {
                raw.events.push(egui::Event::PointerMoved(click_pos));
                raw.events.push(egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let mut out = ctx.run_ui(raw, |ui| {
                let out = paint_fernbank_hud_with_actions(ui, &state, &extras, Some(&nav));
                if out.clicked_zone.is_some() {
                    clicked = out.clicked_zone;
                }
            });
            out.textures_delta.clear();
        }
        assert_eq!(
            clicked,
            Some(3),
            "clicking Coastal Highway card must return zone index 3"
        );

        // Also verify clicking a Quick Warp pill (Apex GT, idx 0) below the 2x3 panel.
        let warp_bar_top = panel_rect.bottom() + 6.0;
        let pill_w = (panel_w - 24.0 - 6.0 * 7.0) / 8.0;
        let warp_click_pos = pos2(
            panel_rect.left() + 12.0 + pill_w * 0.5,
            warp_bar_top + 22.0 + 11.0,
        );
        let mut clicked_warp = None;
        for step in 0..3 {
            let mut raw = egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            };
            if step == 1 {
                raw.events.push(egui::Event::PointerMoved(warp_click_pos));
                raw.events.push(egui::Event::PointerButton {
                    pos: warp_click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                });
            } else if step == 2 {
                raw.events.push(egui::Event::PointerMoved(warp_click_pos));
                raw.events.push(egui::Event::PointerButton {
                    pos: warp_click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let mut out = ctx.run_ui(raw, |ui| {
                let out = paint_fernbank_hud_with_actions(ui, &state, &extras, Some(&nav));
                if out.clicked_quick_warp.is_some() {
                    clicked_warp = out.clicked_quick_warp;
                }
            });
            out.textures_delta.clear();
        }
        assert_eq!(
            clicked_warp,
            Some(FernbankQuickWarp::ApexGt),
            "clicking Apex GT quick-warp pill must return FernbankQuickWarp::ApexGt"
        );
    }
}
