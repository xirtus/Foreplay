// SPDX-License-Identifier: MPL-2.0
//! Fernbank brand identity, typography scale, color palette, motion curves,
//! gallery styling, and automated brand-isolation sanitization/audit.
//!
//! Strictly gated to `AssetProfile::Fernbank` (Track F). Track H (`AssetProfile::Hyper`)
//! must remain 100% source-faithful and never consume these tokens or sanitizers.
//!
//! See `docs/ports/fernbank/brand-identity.md` for the brand specification.

use egui::Color32;

/// Primary display font family name for Fernbank UI surfaces.
pub const FERNBANK_FONT_DISPLAY: &str = "Fernbank Display";
/// Primary body/UI sans-serif font family name for Fernbank UI surfaces.
pub const FERNBANK_FONT_SANS: &str = "Fernbank Sans";
/// Monospace / numeric readout font family name for Fernbank UI surfaces.
pub const FERNBANK_FONT_MONO: &str = "Fernbank Mono";

/// Gallery card frame and caption styling tokens for Fernbank menus and tours.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FernbankGalleryStyle {
    /// Corner radius in logical pixels for gallery frames.
    pub frame_radius_px: f32,
    /// Border stroke thickness in logical pixels for gallery frames.
    pub frame_border_px: f32,
    /// Border color for the focused/selected gallery card.
    pub frame_border_selected: Color32,
    /// Border color for idle gallery cards.
    pub frame_border_idle: Color32,
    /// Translucent obsidian backdrop behind card captions.
    pub caption_bg: Color32,
    /// Height in logical pixels of the top accent bar on selected captions.
    pub caption_accent_bar_px: f32,
    /// Text color for idle card captions.
    pub caption_text: Color32,
    /// Text color for selected card captions.
    pub caption_selected_text: Color32,
    /// Vertical lift in logical pixels applied to the selected gallery card.
    pub selected_lift_px: f32,
}

/// Complete design-token bundle for the Fernbank (`AssetProfile::Fernbank`) UI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FernbankBrandTokens {
    /// Display/title typography size in points.
    pub display_pt: f32,
    /// Section heading typography size in points.
    pub heading_pt: f32,
    /// Body/menu label typography size in points.
    pub body_pt: f32,
    /// Monospace/telemetry typography size in points.
    pub mono_pt: f32,
    /// Display font family name (`"Fernbank Display"`).
    pub display_family: &'static str,
    /// UI sans-serif font family name (`"Fernbank Sans"`).
    pub sans_family: &'static str,
    /// Monospace font family name (`"Fernbank Mono"`).
    pub mono_family: &'static str,
    /// Deep obsidian primary background color.
    pub bg_obsidian: Color32,
    /// Translucent obsidian glass panel surface color.
    pub surface_glass: Color32,
    /// Signature emerald fern primary accent color.
    pub accent_fern: Color32,
    /// Warm sand / amber secondary highlight color.
    pub accent_amber: Color32,
    /// High-contrast warm ivory primary text color.
    pub text_primary: Color32,
    /// Muted sage-stone secondary text color.
    pub text_muted: Color32,
    /// Hover/focus transition duration in milliseconds.
    pub hover_ms: u16,
    /// Modal/overlay fade transition duration in milliseconds.
    pub modal_fade_ms: u16,
    /// Notification/toast slide-in duration in milliseconds.
    pub toast_slide_ms: u16,
    /// Gallery card frame and caption styling tokens.
    pub gallery: FernbankGalleryStyle,
}

impl FernbankBrandTokens {
    /// Canonical Fernbank Obsidian / Emerald / Warm-Sand brand token set.
    pub const DEFAULT: Self = Self {
        display_pt: 44.0,
        heading_pt: 28.0,
        body_pt: 18.0,
        mono_pt: 15.0,
        display_family: FERNBANK_FONT_DISPLAY,
        sans_family: FERNBANK_FONT_SANS,
        mono_family: FERNBANK_FONT_MONO,
        bg_obsidian: Color32::from_rgb(12, 16, 18),
        surface_glass: Color32::from_rgba_premultiplied(15, 22, 24, 226),
        accent_fern: Color32::from_rgb(68, 198, 134),
        accent_amber: Color32::from_rgb(232, 191, 122),
        text_primary: Color32::from_rgb(242, 239, 230),
        text_muted: Color32::from_rgb(166, 178, 174),
        hover_ms: 140,
        modal_fade_ms: 220,
        toast_slide_ms: 260,
        gallery: FernbankGalleryStyle {
            frame_radius_px: 10.0,
            frame_border_px: 2.0,
            frame_border_selected: Color32::from_rgb(68, 198, 134),
            frame_border_idle: Color32::from_rgb(56, 72, 74),
            caption_bg: Color32::from_rgba_premultiplied(10, 14, 16, 214),
            caption_accent_bar_px: 3.0,
            caption_text: Color32::from_rgb(242, 239, 230),
            caption_selected_text: Color32::from_rgb(232, 191, 122),
            selected_lift_px: 18.0,
        },
    };

    /// Returns a copy of these tokens with reduced-motion accessibility applied
    /// (zero animation durations and zero card lift).
    #[must_use]
    pub const fn with_reduced_motion(mut self) -> Self {
        self.hover_ms = 0;
        self.modal_fade_ms = 0;
        self.toast_slide_ms = 0;
        self.gallery.selected_lift_px = 0.0;
        self
    }

    /// Computes WCAG 2.1 relative luminance in `[0.0, 1.0]` for an sRGB color.
    #[must_use]
    pub fn relative_luminance(color: Color32) -> f32 {
        fn linearize(channel: u8) -> f32 {
            let c = f32::from(channel) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        let r = linearize(color.r());
        let g = linearize(color.g());
        let b = linearize(color.b());
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /// Computes the WCAG 2.1 contrast ratio (`1.0` to `21.0`) between two colors.
    #[must_use]
    pub fn contrast_ratio(fg: Color32, bg: Color32) -> f32 {
        let l1 = Self::relative_luminance(fg);
        let l2 = Self::relative_luminance(bg);
        let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
        (hi + 0.05) / (lo + 0.05)
    }

    /// Returns the WCAG 2.1 contrast ratio of `text_primary` on `bg_obsidian`.
    #[must_use]
    pub fn primary_text_contrast(&self) -> f32 {
        Self::contrast_ratio(self.text_primary, self.bg_obsidian)
    }
}

impl Default for FernbankBrandTokens {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Ordered replacement rules for [`sanitize_fernbank_label`].
/// Longest / most specific phrases come first.
const SANITIZE_RULES: &[(&str, &str, bool)] = &[
    // (needle_lowercase, replacement, require_word_boundary)
    ("voyagerthirdpersonshooter", "Sisko Combat", false),
    ("voyager fps", "Sisko Combat", false),
    ("voyager", "Sisko", false),
    ("citysample", "Coastal", false),
    ("city sample", "Coastal", false),
    ("hyper gamedev suite", "Fernbank", false),
    ("unreal engine 5", "Foreplay Engine", false),
    ("unreal engine", "Foreplay Engine", false),
    ("unreal", "Foreplay", false),
    ("ue 5.8", "Foreplay", false),
    ("ue 5", "Foreplay", false),
    ("ue5", "Foreplay", false),
    ("hyper", "Fernbank", false),
    ("ue", "Foreplay", true),
];

/// Forbidden source-brand tokens audited by [`audit_fernbank_surface_strings`].
const FORBIDDEN_AUDIT_TOKENS: &[(&str, bool)] = &[
    // (token_lowercase, require_word_boundary)
    ("unreal engine", false),
    ("unreal", false),
    ("ue5", false),
    ("ue 5", false),
    ("ue", true),
    ("voyager", false),
    ("citysample", false),
    ("city sample", false),
    ("hyper gamedev suite", false),
    ("hyper", false),
];

fn is_word_boundary(bytes: &[u8], start: usize, end: usize) -> bool {
    let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
    let right_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
    left_ok && right_ok
}

fn replace_case_insensitive(
    input: &str,
    needle_lower: &str,
    replacement: &str,
    word_boundary: bool,
) -> String {
    let lower = input.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let needle_len = needle_lower.len();
    if needle_len == 0 || input.len() < needle_len {
        return input.to_owned();
    }

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while cursor <= input.len().saturating_sub(needle_len) {
        if let Some(rel) = lower[cursor..].find(needle_lower) {
            let hit_start = cursor + rel;
            let hit_end = hit_start + needle_len;
            if !word_boundary || is_word_boundary(lower_bytes, hit_start, hit_end) {
                out.push_str(&input[cursor..hit_start]);
                out.push_str(replacement);
                cursor = hit_end;
            } else {
                out.push_str(&input[cursor..hit_start + 1]);
                cursor = hit_start + 1;
            }
        } else {
            break;
        }
    }
    out.push_str(&input[cursor..]);
    out
}

/// Ordered replacement rules for [`sanitize_oxide_sign`].
/// Longest / most specific phrases come first.
const OXIDE_SIGN_RULES: &[(&str, &str, bool)] = &[
    // (needle_lowercase, replacement, require_word_boundary)
    ("hyper gamedev suite core", "OXIDE GAME FRAMEWORK", false),
    ("hyper gamedev suite", "Oxide Game Framework", false),
    ("unreal engine 5", "Oxide Engine", false),
    ("unreal engine", "Oxide Engine", false),
    ("hyper", "Oxide", true),
];

const OXIDE_LABEL_RULES: &[(&str, &str, bool)] = &[
    ("unreal", "Oxide", false),
    ("ue 5.8", "Oxide", false),
    ("ue 5", "Oxide", false),
    ("ue5", "Oxide", false),
    ("voyagerthirdpersonshooter", "Sisko Combat", false),
    ("voyager fps", "Sisko Combat", false),
    ("voyager", "Sisko", false),
    ("citysample", "Coastal", false),
    ("city sample", "Coastal", false),
    ("ue", "Oxide", true),
];

/// Replaces Hyper / Unreal Engine branding in 3D world sign text with
/// Oxide (`Oxide Game Framework` / `Oxide Engine` / `Oxide`) equivalents.
///
/// Safe for compound words containing `"hyper"` as a prefix (such as `"HYPERBORNE"`).
#[must_use]
pub fn sanitize_oxide_sign(text: &str) -> String {
    let mut current = text.to_owned();
    for &(needle, replacement, word_boundary) in OXIDE_SIGN_RULES {
        current = replace_case_insensitive(&current, needle, replacement, word_boundary);
    }
    current
}

/// Sanitize imported text when displaying it in Oxide.
pub fn sanitize_oxide_label(text: &str) -> String {
    let mut current = sanitize_oxide_sign(text);
    for &(needle, replacement, word_boundary) in OXIDE_LABEL_RULES {
        current = replace_case_insensitive(&current, needle, replacement, word_boundary);
    }
    current
}

/// Strips or replaces any player-visible source branding (`"Unreal Engine"`,
/// `"UE5"`, `"UE 5"`, `"Hyper GameDev Suite"`, `"Hyper"`, standalone `"UE"`)
/// with clean Foreplay/Fernbank equivalents.
///
/// Safe for normal English words containing `"ue"` (such as `"Queue"`,
/// `"Continue"`, `"Fuel"`, `"Dialogue"`).
#[must_use]
pub fn sanitize_fernbank_label(raw: &str) -> String {
    let mut current = raw.to_owned();
    for &(needle, replacement, word_boundary) in SANITIZE_RULES {
        current = replace_case_insensitive(&current, needle, replacement, word_boundary);
    }
    current
}

/// Audits a slice of player-visible Fernbank surface strings, failing with a
/// list of violation descriptions if any forbidden source token is detected.
pub fn audit_fernbank_surface_strings(strings: &[&str]) -> Result<(), Vec<String>> {
    let mut violations = Vec::new();
    for &surface in strings {
        let lower = surface.to_ascii_lowercase();
        let lower_bytes = lower.as_bytes();
        for &(token, word_boundary) in FORBIDDEN_AUDIT_TOKENS {
            let mut search_from = 0usize;
            while let Some(rel) = lower[search_from..].find(token) {
                let start = search_from + rel;
                let end = start + token.len();
                if !word_boundary || is_word_boundary(lower_bytes, start, end) {
                    violations.push(format!(
                        "forbidden source token `{token}` in Fernbank surface string: {surface:?}"
                    ));
                    break;
                }
                search_from = start + 1;
            }
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fernbank_brand_tokens_wcag_contrast_meets_aa() {
        let tokens = FernbankBrandTokens::default();
        let primary_ratio = tokens.primary_text_contrast();
        assert!(
            primary_ratio >= 4.5,
            "primary text on obsidian must meet WCAG AA (>= 4.5), got {primary_ratio:.2}"
        );

        let muted_ratio =
            FernbankBrandTokens::contrast_ratio(tokens.text_muted, tokens.bg_obsidian);
        assert!(
            muted_ratio >= 4.5,
            "muted text on obsidian must meet WCAG AA (>= 4.5), got {muted_ratio:.2}"
        );

        let fern_ratio =
            FernbankBrandTokens::contrast_ratio(tokens.accent_fern, tokens.bg_obsidian);
        assert!(
            fern_ratio >= 4.5,
            "fern accent on obsidian must meet WCAG AA (>= 4.5), got {fern_ratio:.2}"
        );

        assert_eq!(tokens.display_family, "Fernbank Display");
        assert_eq!(tokens.sans_family, "Fernbank Sans");
        assert_eq!(tokens.mono_family, "Fernbank Mono");
        assert!(tokens.display_pt > tokens.heading_pt);
        assert!(tokens.heading_pt > tokens.body_pt);
        assert!(tokens.body_pt > tokens.mono_pt);
    }

    #[test]
    fn sanitize_fernbank_label_replaces_source_tokens_cleanly() {
        assert_eq!(sanitize_fernbank_label("Hyper GameDev Suite"), "Fernbank");
        assert_eq!(
            sanitize_fernbank_label("Powered by Unreal Engine 5"),
            "Powered by Foreplay Engine"
        );
        assert_eq!(
            sanitize_fernbank_label("Built on Unreal Engine"),
            "Built on Foreplay Engine"
        );
        assert_eq!(
            sanitize_fernbank_label("UE5 Demo — UE 5 Showcase"),
            "Foreplay Demo — Foreplay Showcase"
        );
        assert_eq!(
            sanitize_fernbank_label("Hyper Island (UE)"),
            "Fernbank Island (Foreplay)"
        );
        // Must not corrupt ordinary words containing "ue".
        assert_eq!(
            sanitize_fernbank_label("Continue · Crafting queue · Fuel · Dialogue"),
            "Continue · Crafting queue · Fuel · Dialogue"
        );
    }

    #[test]
    fn audit_fernbank_surface_strings_passes_clean_menu_title_credits_gallery() {
        let fernbank_surfaces = [
            "Fernbank  •  Foreplay",
            "FERNBANK",
            "Play",
            "Continue",
            "Settings",
            "Credits",
            "Quit",
            "New Game",
            "Resume",
            "Load Game",
            "Browse Games",
            "Host Game",
            "Crafting queue",
            "Built with Foreplay Engine",
            "Fernbank Original Asset Pipeline",
            "Harbor Overlook Gallery",
            "Tidal Causeway Showcase",
            "Thank you for playing Fernbank.",
        ];
        assert_eq!(audit_fernbank_surface_strings(&fernbank_surfaces), Ok(()));
    }

    #[test]
    fn audit_fernbank_surface_strings_rejects_forbidden_tokens() {
        let leaky = [
            "Fernbank",
            "Powered by Unreal Engine",
            "Hyper GameDev Suite",
            "UE5 Build",
            "UE 5.8 Preview",
            "Legacy UE Menu",
            "Voyager FPS",
            "VoyagerThirdPersonShooter",
        ];
        let err = audit_fernbank_surface_strings(&leaky)
            .expect_err("audit must fail when forbidden source tokens are present");
        assert!(
            err.len() >= 7,
            "expected violations for every leaky string, got {err:?}"
        );

        // After sanitizing, the exact same strings must pass the audit.
        let cleaned: Vec<String> = leaky.iter().map(|s| sanitize_fernbank_label(s)).collect();
        let cleaned_refs: Vec<&str> = cleaned.iter().map(String::as_str).collect();
        assert_eq!(audit_fernbank_surface_strings(&cleaned_refs), Ok(()));
    }

    #[test]
    fn reduced_motion_zeroes_timings_and_gallery_lift() {
        let normal = FernbankBrandTokens::default();
        assert!(normal.hover_ms > 0);
        assert!(normal.modal_fade_ms > 0);
        assert!(normal.toast_slide_ms > 0);
        assert!(normal.gallery.selected_lift_px > 0.0);

        let reduced = normal.with_reduced_motion();
        assert_eq!(reduced.hover_ms, 0);
        assert_eq!(reduced.modal_fade_ms, 0);
        assert_eq!(reduced.toast_slide_ms, 0);
        assert_eq!(reduced.gallery.selected_lift_px, 0.0);
    }

    #[test]
    fn sanitize_oxide_sign_replaces_hyper_and_unreal_branding() {
        assert_eq!(
            sanitize_oxide_sign("HYPER GAMEDEV SUITE CORE"),
            "OXIDE GAME FRAMEWORK"
        );
        assert_eq!(
            sanitize_oxide_sign("Hyper GameDev Suite"),
            "Oxide Game Framework"
        );
        assert_eq!(
            sanitize_oxide_sign("Powered by Unreal Engine 5"),
            "Powered by Oxide Engine"
        );
        assert_eq!(
            sanitize_oxide_sign("Built on Unreal Engine"),
            "Built on Oxide Engine"
        );
        assert_eq!(
            sanitize_oxide_sign("Hyper PSO Precaching"),
            "Oxide PSO Precaching"
        );
        let imported = sanitize_oxide_label("VOYAGER FPS · UE5 · Unreal");
        assert_eq!(imported, "Sisko Combat · Oxide · Oxide");
        assert_eq!(audit_fernbank_surface_strings(&[&imported]), Ok(()));
        // Standalone word boundary keeps compound words intact.
        assert_eq!(sanitize_oxide_sign("HYPERBORNE CREST"), "HYPERBORNE CREST");
    }
}
