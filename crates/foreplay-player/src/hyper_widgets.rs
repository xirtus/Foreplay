// SPDX-License-Identifier: MPL-2.0
//! Runtime layout for the mounted Hyper menu and game presentation.
//! Mirrors the WBP_MainMenu_home stack, WBP_Play_Buttons horizontal box,
//! WBP_Attribute_Canvas and WBP_InventoryGrid. Only the extracted numeric
//! layout, local labels and brush pixels are consumed. The game controller
//! remains responsible for input, navigation, availability and transitions.
use egui::{Align2, Color32 as Color, FontId, Pos2, Rect, TextureHandle, Vec2, pos2, vec2};
#[path = "hyper_guidance.rs"]
mod guidance;
mod scenic;
mod status;
pub(crate) use scenic::fade;
#[path = "hyper_widgets/settings.rs"]
pub(crate) mod settings;
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Deserialize)]
struct Entry {
    label: String,
    image: u32,
}
#[derive(Deserialize)]
struct Gauge {
    icon: u32,
    tint: [f32; 4],
}
#[derive(Deserialize)]
struct Layout {
    gauges: BTreeMap<String, Gauge>,
    buttons: Vec<Entry>,
    choices: Vec<Entry>,
    settings: Vec<String>,
    prompt: String,
    credits: Vec<String>,
    background: u32,
    inks: BTreeMap<String, u32>,
    strip: f32,
    width: f32,
    top: f32,
    font_size: f32,
    slot_size: f32,
    card: [f32; 2],
    brush: [f32; 2],
    stats: [f32; 2],
}
#[derive(Deserialize)]
struct Manifest {
    schema: String,
    ui: Layout,
    images: BTreeMap<u32, String>,
}

pub(crate) struct Widgets {
    spec: Layout,
    art: BTreeMap<u32, TextureHandle>,
    hits: Vec<Rect>,
    pack_hits: Vec<(Rect, usize)>,
    tabs: Vec<Rect>,
    keys: Vec<(String, String)>,
    capturing: bool,
    profile: foreplay_player::asset_profile::AssetProfile,
}

/// Clean Fernbank / Foreplay credits shown when `AssetProfile::Fernbank` is active.
/// Contains zero Unreal Engine / UE / Hyper source branding (see `docs/ports/fernbank/brand-identity.md`).
const FERNBANK_CREDITS: &[&str] = &[
    "FERNBANK",
    "",
    "Built with Foreplay Engine",
    "A pure-Rust game engine and authoring suite",
    "",
    "ENGINE & RUNTIME",
    "Foreplay Core & Simulation (Bevy ECS)",
    "Foreplay Renderer (wgpu PBR & GI)",
    "Foreplay Audio, Physics & Netcode",
    "Foreplay Assets & Motion Runtime",
    "",
    "USER INTERFACE",
    "egui Immediate-Mode Interface",
    "",
    "CHARACTER & WORLD ASSETS",
    "Fernbank Original Asset Pipeline",
    "",
    "LICENSING & ATTRIBUTION",
    "Foreplay Runtime Crates — MPL-2.0",
    "Foreplay Editor & Tools — GPL-3.0-only",
    "",
    "Thank you for playing Fernbank.",
];

/// Returns the brand-isolated Fernbank credits lines.
#[allow(dead_code)]
pub(crate) fn fernbank_credits() -> &'static [&'static str] {
    FERNBANK_CREDITS
}

/// Selects the credits lines for the active [`AssetProfile`].
///
/// - `AssetProfile::Fernbank`: returns clean Foreplay/Fernbank credits (zero source branding).
/// - `AssetProfile::Hyper`: returns the mounted Track H source credits unchanged.
pub(crate) fn credits_for_profile<'a>(
    profile: foreplay_player::asset_profile::AssetProfile,
    hyper_credits: &'a [String],
) -> Vec<&'a str> {
    match profile {
        foreplay_player::asset_profile::AssetProfile::Fernbank => FERNBANK_CREDITS.to_vec(),
        foreplay_player::asset_profile::AssetProfile::Hyper => {
            hyper_credits.iter().map(String::as_str).collect()
        }
    }
}

/// Formats a player-visible UI label for the active [`AssetProfile`].
///
/// - `AssetProfile::Fernbank`: sanitizes any source branding via `fernbank_brand`.
/// - `AssetProfile::Hyper`: preserves the mounted Track H label unchanged.
pub(crate) fn label_for_profile(
    profile: foreplay_player::asset_profile::AssetProfile,
    raw: &str,
) -> String {
    match profile {
        foreplay_player::asset_profile::AssetProfile::Fernbank => {
            foreplay_player::fernbank_brand::sanitize_fernbank_label(raw)
        }
        foreplay_player::asset_profile::AssetProfile::Hyper => raw.to_owned(),
    }
}

pub(crate) fn read(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let info = path
        .symlink_metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !info.is_file() || info.len() > limit {
        return Err("invalid widget file".into());
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() as u64 != info.len() {
        return Err("widget mount changed".into());
    }
    Ok(bytes)
}

pub(crate) fn rgba(data: &[u8]) -> Result<egui::ColorImage, String> {
    if data.len() < 16 || &data[..8] != b"FPUETEX1" {
        return Err("brush signature".into());
    }
    let w = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    if !(1..=2048).contains(&w) || !(1..=2048).contains(&h) || data.len() != 16 + w * h * 4 {
        return Err("brush dimensions".into());
    }
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        [w, h],
        &data[16..],
    ))
}
const GOLD: Color = Color::from_rgb(245, 206, 131);
const LIGHT: Color = Color::from_rgb(239, 238, 225);
const LOW: Color = Color::from_rgb(189, 201, 207);

struct Canvas<'a> {
    painter: &'a egui::Painter,
    art: &'a BTreeMap<u32, TextureHandle>,
    rect: Rect,
    scale: f32,
}
impl<'a> Canvas<'a> {
    fn new(ui: &'a egui::Ui, art: &'a BTreeMap<u32, TextureHandle>) -> Self {
        let rect = ui.max_rect();
        let scale = (rect.height() / 1080.).min(rect.width() / 1920.);
        Self {
            painter: ui.painter(),
            art,
            rect,
            scale,
        }
    }
    fn bounds(&self, mid: Pos2, w: f32, h: f32) -> Rect {
        Rect::from_center_size(mid, vec2(w, h) * self.scale)
    }
    fn image(&self, id: u32, rect: Rect, tint: Color) {
        if let Some(tex) = self.art.get(&id) {
            self.painter.image(
                tex.id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                tint,
            );
        }
    }
    fn backing(&self, id: u32, opacity: u8) {
        let pixel = self.art[&id].size_vec2();
        let factor = (self.rect.width() / pixel.x).max(self.rect.height() / pixel.y);
        self.image(
            id,
            Rect::from_center_size(self.rect.center(), pixel * factor),
            Color::WHITE,
        );
        self.fill(self.rect, Color::from_black_alpha(opacity));
    }
    fn fill(&self, rect: Rect, color: Color) {
        self.painter.rect_filled(rect, 0., color);
    }
    fn line(&self, rect: Rect, text: &str, size: f32, color: Color, alignment: Align2) {
        let galley = |sz| {
            self.painter
                .layout_no_wrap(text.into(), FontId::proportional(sz), color)
        };
        let mut layout = galley(size * self.scale);
        let scale =
            (rect.width() / layout.size().x.max(1.)).min(rect.height() / layout.size().y.max(1.));
        if scale < 1. {
            layout = galley(size * self.scale * scale * 0.985);
        }
        let r = alignment.align_size_within_rect(layout.size(), rect);
        self.painter.galley(r.min, layout, color);
    }
    fn text(&self, mid: Pos2, width: f32, text: &str, size: f32, color: Color) {
        self.line(
            self.bounds(mid, width, 1.4 * size),
            text,
            size,
            color,
            Align2::CENTER_CENTER,
        );
    }
    fn wordmark(
        &self,
        at: Pos2,
        alignment: Align2,
        size: f32,
        profile: foreplay_player::asset_profile::AssetProfile,
    ) {
        scenic::wordmark(self.painter, at, alignment, size * self.scale, profile);
    }
    fn trim(&self, rect: Rect) {
        self.trim_color(rect, GOLD);
    }
    fn trim_color(&self, rect: Rect, color: Color) {
        self.fill(
            Rect::from_min_size(rect.min, vec2(4. * self.scale, rect.height())),
            color,
        );
    }
}

impl Widgets {
    pub(crate) fn load(archive: &Path, ctx: &egui::Context) -> Result<Self, String> {
        let root = archive.join("scene/widgets");
        let Manifest {
            schema,
            ui: spec,
            images,
        } = serde_json::from_slice(&read(&root.join("layout.json"), 16 << 20)?)
            .map_err(|e| format!("widget manifest: {e}"))?;
        if schema != "foreplay.hyper_widgets/1"
            || spec.buttons.len() != 4
            || spec.choices.len() != 5
            || spec.settings.len() != 5
            || ![
                "HEALTH", "STAMINA", "MANA", "FOOD", "WATER", "REST", "OXYGEN", "ARMOR", "LOAD",
            ]
            .iter()
            .all(|key| spec.gauges.contains_key(*key))
            || images.len() > 1024
            || spec.credits.len() > 2048
            || ![
                spec.width,
                spec.top,
                spec.strip,
                spec.font_size,
                spec.slot_size,
                spec.brush[0],
                spec.brush[1],
                spec.card[0],
                spec.card[1],
            ]
            .into_iter()
            .all(|v| (1.0..=4096.).contains(&v))
            || !["NormalBase", "SelectedBase"]
                .iter()
                .all(|k| spec.inks.contains_key(*k))
        {
            return Err("incompatible mounted widget tree".into());
        }
        let mut art = BTreeMap::new();
        let mut budget = 96usize << 20;
        for (id, _) in images {
            let data = read(&root.join(format!("{id}.fpt")), (16 << 20) + 16)?;
            budget = budget
                .checked_sub(data.len())
                .ok_or("widget mount exceeds local budget")?;
            let image = rgba(&data)?;
            art.insert(
                id,
                ctx.load_texture(format!("UMG {id}"), image, egui::TextureOptions::LINEAR),
            );
        }
        for id in [spec.background, 8404, 8366, 8414, 8413]
            .into_iter()
            .chain(spec.inks.values().copied())
            .chain(spec.gauges.values().map(|g| g.icon))
            .chain(spec.choices.iter().map(|e| e.image))
        {
            if !art.contains_key(&id) {
                return Err(format!("missing brush {id}"));
            }
        }
        Ok(Self {
            spec,
            art,
            hits: Vec::with_capacity(9),
            pack_hits: Vec::with_capacity(9),
            tabs: Vec::with_capacity(5),
            keys: settings::bindings(archive)?,
            capturing: false,
            profile: foreplay_player::asset_profile::AssetProfile::Hyper,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn set_profile(&mut self, profile: foreplay_player::asset_profile::AssetProfile) {
        self.profile = profile;
    }

    fn brand_tokens(&self) -> Option<foreplay_player::fernbank_brand::FernbankBrandTokens> {
        (self.profile == foreplay_player::asset_profile::AssetProfile::Fernbank)
            .then(foreplay_player::fernbank_brand::FernbankBrandTokens::default)
    }

    fn surface_label(&self, raw: &str) -> String {
        label_for_profile(self.profile, raw)
    }

    pub(crate) fn menu_entries(&self) -> Vec<String> {
        self.spec
            .buttons
            .iter()
            .map(|r| self.surface_label(&r.label))
            .collect()
    }
    pub(crate) fn play_entries(&self) -> Vec<String> {
        self.spec
            .choices
            .iter()
            .map(|r| self.surface_label(&r.label))
            .collect()
    }
    pub(crate) fn settings_entries(&self) -> Vec<String> {
        self.spec
            .settings
            .iter()
            .map(|s| self.surface_label(s))
            .collect()
    }
    pub(crate) fn verify_pack_hits(&self) -> Result<(), String> {
        // The route stores logs and then a fish. Their two choices sort in
        // exactly the opposite order. Neither tap may alias the other item.
        let hits = &self.pack_hits;
        if hits.len() != 2
            || self.pack_hit(hits[0].0.center()) != Some(1)
            || self.pack_hit(hits[1].0.center()) != Some(0)
            || self.pack_hit(hits[0].0.max + vec2(1., 0.)).is_some()
        {
            return Err("Stored stack did not resolve to the transfer row".into());
        }
        Ok(())
    }
    pub(crate) fn pack_hit(&self, pos: Pos2) -> Option<usize> {
        self.pack_hits
            .iter()
            .find_map(|(rect, slot)| rect.contains(pos).then_some(*slot))
    }
    pub(crate) fn hit(&self, pos: Pos2) -> Option<usize> {
        self.hits.iter().position(|r| r.contains(pos))
    }

    pub(crate) fn startup(&mut self, ui: &mut egui::Ui, seconds: f32) -> bool {
        self.hits.clear();
        self.tabs.clear();
        let brand = self.brand_tokens();
        let c = Canvas::new(ui, &self.art);
        let mid = c.rect.center();
        c.backing(self.spec.background, 126);
        if let Some(tokens) = brand {
            c.fill(
                c.rect,
                Color::from_rgba_unmultiplied(
                    tokens.bg_obsidian.r(),
                    tokens.bg_obsidian.g(),
                    tokens.bg_obsidian.b(),
                    96,
                ),
            );
        }
        c.wordmark(
            mid - vec2(0., 110.) * c.scale,
            Align2::CENTER_CENTER,
            112.,
            self.profile,
        );
        let glow = 0.86 + 0.14 * (seconds * 3.2).cos();
        let prompt = self.surface_label(&self.spec.prompt);
        let prompt_ink = brand.map_or(GOLD, |t| t.accent_amber).gamma_multiply(glow);
        c.text(
            mid + vec2(0., 326.) * c.scale,
            920.,
            &prompt,
            35.,
            prompt_ink,
        );
        true
    }

    pub(crate) fn menu(&mut self, ui: &mut egui::Ui, selection: usize) -> bool {
        self.hits.clear();
        self.tabs.clear();
        let brand = self.brand_tokens();
        let c = Canvas::new(ui, &self.art);
        let l = &self.spec;
        c.backing(l.background, 22);
        let strip_rect = Rect::from_min_size(c.rect.min, vec2(l.strip * c.scale, c.rect.height()));
        if let Some(tokens) = brand {
            c.fill(strip_rect, tokens.surface_glass);
        } else {
            c.image(8404, strip_rect, Color::from_rgb(122, 135, 154));
        }
        let center = c.rect.left_center() + vec2(l.width * 0.5, -540. + l.top) * c.scale;
        c.wordmark(
            center + vec2(0., 132.) * c.scale,
            Align2::CENTER_CENTER,
            77.,
            self.profile,
        );
        let width = l.width - 40.;
        let height = width * l.brush[1] / l.brush[0];
        for (i, button) in l.buttons.iter().enumerate() {
            let selected = i == selection;
            let row = c.bounds(
                center + vec2(0., 325. + (height + 8.) * i as f32) * c.scale,
                width,
                height,
            );
            c.image(
                l.inks[if selected {
                    "SelectedBase"
                } else {
                    "NormalBase"
                }],
                row,
                Color::WHITE,
            );
            if selected {
                c.trim_color(row, brand.map_or(GOLD, |t| t.accent_fern));
            }
            let ink = match (brand, selected) {
                (Some(tokens), true) => tokens.accent_fern,
                (Some(tokens), false) => tokens.text_primary,
                (None, true) => GOLD,
                (None, false) => LIGHT,
            };
            let label = self.surface_label(&button.label).to_uppercase();
            c.line(
                row.shrink2(vec2(60., 0.) * c.scale),
                &label,
                l.font_size,
                ink,
                Align2::LEFT_CENTER,
            );
            self.hits.push(row);
        }
        true
    }

    pub(crate) fn hero_badge(&self, ui: &egui::Ui, hero: &str) {
        let rect = ui.max_rect();
        let p = ui.painter();
        let pos = rect.right_top() + vec2(-50., 46.);
        let label = format!("HERO  /  {}     F7", hero.to_uppercase());
        p.text(
            pos + vec2(0., 1.),
            Align2::RIGHT_CENTER,
            &label,
            FontId::new(15., egui::FontFamily::Name("Coast Figures".into())),
            Color::from_black_alpha(190),
        );
        p.text(
            pos,
            Align2::RIGHT_CENTER,
            &label,
            FontId::new(15., egui::FontFamily::Name("Coast Figures".into())),
            GOLD,
        );
    }

    pub(crate) fn switcher(&mut self, ui: &mut egui::Ui, selection: usize) -> bool {
        self.hits.clear();
        self.tabs.clear();
        self.choices(ui, selection, false, false)
    }
    pub(crate) fn choices(
        &mut self,
        ui: &mut egui::Ui,
        selection: usize,
        scenic: bool,
        solo: bool,
    ) -> bool {
        self.hits.clear();
        self.tabs.clear();
        let brand = self.brand_tokens();
        let c = Canvas::new(ui, &self.art);
        if scenic {
            let scrim = brand.map_or(Color::from_rgba_unmultiplied(2, 9, 16, 164), |t| {
                Color::from_rgba_unmultiplied(
                    t.bg_obsidian.r(),
                    t.bg_obsidian.g(),
                    t.bg_obsidian.b(),
                    176,
                )
            });
            c.fill(c.rect, scrim);
        } else {
            c.backing(self.spec.background, 146);
        }
        let step = self.spec.card[0] + 12.;
        let count = if solo { 3 } else { self.spec.choices.len() };
        let lift = brand.map_or(16., |t| t.gallery.selected_lift_px);
        for (i, item) in self.spec.choices.iter().take(count).enumerate() {
            let selected = i == selection;
            let mid = c.rect.center()
                + vec2(
                    (i as f32 - (count - 1) as f32 * 0.5) * step,
                    if selected { -lift } else { 0. },
                ) * c.scale;
            let rect = c.bounds(mid, self.spec.card[0], self.spec.card[1]);
            c.image(
                item.image,
                rect,
                if selected {
                    Color::WHITE
                } else {
                    Color::from_gray(179)
                },
            );
            let strip = Rect::from_min_max(rect.left_bottom() - vec2(0., 99.) * c.scale, rect.max);
            if let Some(tokens) = brand {
                let g = tokens.gallery;
                c.fill(strip, g.caption_bg);
                if selected {
                    c.fill(
                        Rect::from_min_size(
                            strip.min,
                            vec2(strip.width(), g.caption_accent_bar_px * c.scale),
                        ),
                        tokens.accent_fern,
                    );
                }
                c.painter.rect_stroke(
                    rect,
                    g.frame_radius_px * c.scale,
                    egui::Stroke::new(
                        g.frame_border_px * c.scale,
                        if selected {
                            g.frame_border_selected
                        } else {
                            g.frame_border_idle
                        },
                    ),
                    egui::StrokeKind::Inside,
                );
            } else {
                c.fill(strip, Color::from_black_alpha(178));
                if selected {
                    c.image(8413, rect, GOLD);
                    c.fill(
                        Rect::from_min_size(strip.min, vec2(strip.width(), 3. * c.scale)),
                        GOLD,
                    );
                }
                c.image(8414, rect, if selected { GOLD } else { LOW });
            }
            let caption = self.surface_label(&item.label).to_uppercase();
            let caption_ink = match (brand, selected) {
                (Some(tokens), true) => tokens.gallery.caption_selected_text,
                (Some(tokens), false) => tokens.gallery.caption_text,
                (None, true) => GOLD,
                (None, false) => LIGHT,
            };
            c.text(
                strip.center(),
                self.spec.card[0] - 24.,
                &caption,
                self.spec.font_size,
                caption_ink,
            );
            self.hits.push(rect);
        }
        true
    }

    pub(crate) fn credits(&mut self, ui: &mut egui::Ui, seconds: f32) -> bool {
        self.credits_with_profile(ui, seconds, self.profile)
    }

    pub(crate) fn credits_with_profile(
        &mut self,
        ui: &mut egui::Ui,
        seconds: f32,
        profile: foreplay_player::asset_profile::AssetProfile,
    ) -> bool {
        self.hits.clear();
        self.tabs.clear();
        let brand = (profile == foreplay_player::asset_profile::AssetProfile::Fernbank)
            .then(foreplay_player::fernbank_brand::FernbankBrandTokens::default);
        let c = Canvas::new(ui, &self.art);
        c.backing(self.spec.background, 192);
        if let Some(tokens) = brand {
            c.fill(
                c.rect,
                Color::from_rgba_unmultiplied(
                    tokens.bg_obsidian.r(),
                    tokens.bg_obsidian.g(),
                    tokens.bg_obsidian.b(),
                    112,
                ),
            );
        }
        let lines = credits_for_profile(profile, &self.spec.credits);
        let line = 45.;
        let length = 1410. + line * lines.len() as f32;
        let offset = (seconds.max(0.) * 60. + 820.) % length;
        let start = c.rect.center() + vec2(0., 660. - offset) * c.scale;
        c.wordmark(start, Align2::CENTER_CENTER, 84., profile);
        for (i, text) in lines.iter().enumerate() {
            let y = start.y + (182. + line * i as f32) * c.scale;
            if y > c.rect.top() && y < c.rect.bottom() {
                let ink = match brand {
                    Some(tokens) if *text == "FERNBANK" => tokens.accent_fern,
                    Some(tokens) => tokens.text_primary,
                    None => LIGHT,
                };
                c.text(pos2(start.x, y), 1400., text, 29., ink);
            }
        }
        true
    }

    pub(crate) fn icon_id(&self, id: u32) -> Option<egui::TextureId> {
        self.art.get(&id).map(TextureHandle::id)
    }
    pub(crate) fn play(
        &mut self,
        ui: &mut egui::Ui,
        game: &foreplay_player::hyper::session::Campaign,
        guided: bool,
    ) -> bool {
        let state = &game.play;
        self.pack_hits.clear();
        self.hits.clear();
        self.tabs.clear();
        let c = Canvas::new(ui, &self.art);
        let scale = c.scale;
        let meters = state.survival_rows();
        let at = c.rect.max + vec2(self.spec.stats[0], self.spec.stats[1]) * scale;
        // WBP_PlayerStats_Stacked display labels differ from the state keys.
        let height = 37.;
        let total = height * meters.len() as f32;
        if !meters.is_empty() {
            let backing = Rect::from_min_max(
                at - vec2(352., total + 12.) * scale,
                at + Vec2::splat(12. * scale),
            );
            c.fill(backing, Color::from_rgba_unmultiplied(11, 19, 26, 216));
            c.image(8404, backing, Color::from_white_alpha(61));
        }
        for (i, (name, v)) in meters.iter().enumerate() {
            let right = at - vec2(0., total - (i as f32 + 0.5) * height) * scale;
            let label = match name.as_str() {
                "Health" => "HEALTH",
                "Stamina" => "STAMINA",
                "Mana" => "MANA",
                "Food" => "FOOD",
                "Hydration" => "WATER",
                "Energy" => "REST",
                "Oxygen" => "OXYGEN",
                "Shield" => "ARMOR",
                _ => continue,
            };
            let gauge = &self.spec.gauges[label];
            let [r, g, b, _] = gauge.tint;
            let ink = Color::from(egui::Rgba::from_rgb(r, g, b));
            let pct = v.clamp(0., 1.);
            let danger = pct <= 0.2 && matches!(label, "HEALTH" | "OXYGEN" | "WATER" | "FOOD");
            let fg = if danger {
                Color::from_rgb(255, 143, 111)
            } else {
                LIGHT
            };
            c.image(
                gauge.icon,
                c.bounds(right - vec2(322., 0.) * scale, 28., 28.),
                fg,
            );
            c.line(
                c.bounds(right - vec2(245., 0.) * scale, 105., 31.),
                label,
                19.,
                fg,
                Align2::LEFT_CENTER,
            );
            let track = c.bounds(right - vec2(121., 0.) * scale, 138., 13.);
            c.fill(track, Color::from_white_alpha(45));
            c.fill(
                Rect::from_min_size(track.min, vec2(track.width() * pct, track.height())),
                if danger { fg } else { ink },
            );
            c.line(
                c.bounds(right - vec2(21., 0.) * scale, 44., 31.),
                &format!("{:.0}", pct * 100.),
                20.,
                fg,
                Align2::RIGHT_CENTER,
            );
        }
        let rows = state.rows();
        let rarities = state.rarity_rows();
        guidance::paint(&c, game, rows.first().map(|r| r.0.as_str()), guided);
        if let Some((lit, fraction, seconds)) = state.station_fuel() {
            let title = rows.first().map(|r| r.0.as_str());
            if matches!(
                title,
                None | Some("Station crafting" | "Store" | "Withdraw" | "Crafting queue")
            ) {
                let hint = match title {
                    Some("Station crafting") if lit => "K   Bank fire",
                    Some("Station crafting") => "K   Ignite",
                    Some("Store" | "Withdraw") => "E   Switch",
                    Some(_) => "Esc   Station",
                    None => "E   Supplies",
                };
                let label = if lit {
                    "BURNING"
                } else if fraction > 0. {
                    "BANKED"
                } else {
                    "UNLIT"
                };
                let panel = c.bounds(c.rect.left_bottom() + vec2(224., -83.) * scale, 350., 94.);
                let ink = if lit {
                    Color::from_rgb(255, 173, 84)
                } else {
                    LOW
                };
                c.painter
                    .rect_filled(panel, 6., Color::from_rgba_unmultiplied(10, 18, 25, 232));
                let line = c.bounds(panel.center() - vec2(0., 12.) * scale, 308., 42.);
                c.line(
                    line,
                    &format!("{label}  {seconds:.1}s"),
                    21.,
                    ink,
                    Align2::LEFT_CENTER,
                );
                c.line(line, hint, 20., LIGHT, Align2::RIGHT_CENTER);
                let track = c.bounds(panel.center() + vec2(0., 21.) * scale, 306., 7.);
                c.fill(track, Color::from_white_alpha(38));
                if fraction > 0. {
                    c.fill(
                        Rect::from_min_size(
                            track.min,
                            vec2(track.width() * fraction, track.height()),
                        ),
                        ink,
                    );
                }
            }
        }
        if rows.is_empty() || rows.first().is_some_and(|r| r.0 == "Inventory") {
            let pack = self
                .keys
                .iter()
                .find(|(name, _)| name == "Inventory")
                .map(|(_, code)| code.as_str())
                .unwrap_or("I");
            status::conditions(&c, state.conditions(), pack, !rows.is_empty());
        }
        let status = self.surface_label(&state.status());
        let action = if (game.player.mounted && state.walking())
            || game.gate_prompt().is_some()
            || rows
                .first()
                .is_some_and(|r| matches!(r.0.as_str(), "Loadouts" | "Local classes"))
        {
            String::new()
        } else {
            self.surface_label(&state.action())
        };
        let compact = action.is_empty();
        let key = self
            .keys
            .iter()
            .find(|(name, _)| name == "Interact")
            .map(|(_, key)| key)
            .filter(|_| {
                rows.is_empty() && !compact && !action.starts_with("Local player / Walking avatar")
            });
        let long = !compact || status.chars().count() > 53;
        let footer = c.bounds(
            c.rect.center_bottom() - vec2(0., if compact { 56. } else { 72. }) * scale,
            if long { 1020. } else { 710. },
            if compact { 52. } else { 84. },
        );
        c.fill(footer, Color::from_rgba_unmultiplied(11, 19, 26, 218));
        c.image(8404, footer, Color::from_white_alpha(55));
        if let Some(key) = key {
            let badge = c.bounds(footer.left_center() + vec2(67., 0.) * scale, 104., 52.);
            c.fill(badge, GOLD);
            c.text(badge.center(), 90., key, 26., Color::from_rgb(28, 32, 36));
        }
        if !compact {
            c.text(
                footer.center() - vec2(0., 17.) * scale,
                if key.is_some() { 750. } else { 990. },
                &action,
                25.,
                GOLD,
            );
        }
        c.text(
            footer.center() + vec2(0., if compact { 0. } else { 16. }) * scale,
            if long { 990. } else { 686. },
            &status,
            22.,
            LIGHT,
        );
        if let Some(presets) = state.loadout_panel() {
            status::loadouts(&c, &presets, &mut self.hits);
            return true;
        }
        if let Some(classes) = state.class_panel() {
            status::classes(
                &c,
                classes.cursor,
                classes.selected,
                &classes.classes,
                &mut self.hits,
            );
            return true;
        }
        let Some((title, count)) = rows.first() else {
            if state.walking() {
                let items = state.quick_slots();
                for (i, (slot, name, icon)) in items.iter().enumerate() {
                    let mid = footer.center_top()
                        + vec2((i as f32 - (items.len() as f32 - 1.) * 0.5) * 89., -54.) * scale;
                    let tile = c.bounds(mid, 82., 82.);
                    let (stock, worn) = state.shortcut_stock(*slot).unwrap_or((0, false));
                    let tint = if worn {
                        Color::from_rgb(143, 235, 213)
                    } else {
                        GOLD
                    };
                    c.painter
                        .rect_filled(tile, 7., Color::from_rgba_unmultiplied(9, 17, 25, 234));
                    c.painter.rect_stroke(
                        tile,
                        7.,
                        egui::Stroke::new(1., tint.gamma_multiply(0.72)),
                        egui::StrokeKind::Inside,
                    );
                    if let Some(id) = icon.filter(|k| self.art.contains_key(k)) {
                        c.image(id, c.bounds(mid, 62., 62.), Color::WHITE)
                    } else {
                        c.text(mid, 76., name, 17., LIGHT);
                    }
                    let badge = c.bounds(tile.min + vec2(14., 14.) * scale, 28., 28.);
                    c.painter.rect_filled(badge, 4., tint);
                    c.text(
                        badge.center(),
                        27.,
                        &slot.to_string(),
                        22.,
                        Color::from_rgb(17, 25, 37),
                    );
                    let quantity = if worn {
                        "On".to_string()
                    } else {
                        stock.to_string()
                    };
                    let count = c.bounds(tile.max - vec2(21., 14.) * scale, 41., 26.);
                    c.painter
                        .rect_filled(count, 4., Color::from_rgb(12, 22, 29));
                    c.text(count.center(), 39., &quantity, 20., tint);
                }
            }
            return true;
        };
        if state.inspection().is_some() {
            let hint = c.bounds(c.rect.right_top() + vec2(-185., 71.) * scale, 298., 61.);
            c.painter
                .rect_filled(hint, 6., Color::from_rgba_unmultiplied(11, 19, 26, 232));
            c.text(hint.center(), 258., "R     Inspect item", 24., GOLD);
        }
        let icons = state.item_icons();
        let pack = state.backpack_panel();
        let inventory = pack.is_some()
            || matches!(
                title.as_str(),
                "Inventory" | "Withdraw" | "Store" | "Buy" | "Sell"
            );
        if let Some(contents) = &pack {
            status::pack(&c, contents, state.page(), &mut self.pack_hits);
        }
        let width = if inventory { 650. } else { 820. };
        let center = c.rect.left_center() + vec2(82. + width * 0.5, -35.) * scale;
        let panel = c.bounds(center, width, 798.);
        c.fill(panel, Color::from_rgba_unmultiplied(15, 22, 27, 239));
        c.image(8404, panel, Color::from_white_alpha(100));
        let top = panel.min + vec2(32., 54.) * scale;
        c.line(
            c.bounds(top + vec2(width * 0.25, 0.) * scale, width * 0.5, 56.),
            &title.to_uppercase(),
            36.,
            LIGHT,
            Align2::LEFT_CENTER,
        );
        let pages = count
            .split_whitespace()
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0)
            .div_ceil(9);
        let headline = if pack.is_some() {
            format!("Page {}  ·  E  Switch", state.page())
        } else if pages > 1 {
            format!("{count}    {} / {pages}", state.page())
        } else {
            count.clone()
        };
        c.text(
            top + vec2(width - 188., 0.) * scale,
            242.,
            &headline,
            24.,
            GOLD,
        );
        let divider = c.bounds(top + vec2(width * 0.5 - 32., 34.) * scale, width - 62., 2.);
        c.fill(divider, Color::from_white_alpha(51));
        if rows.len() == 1 {
            if inventory {
                c.image(
                    self.spec.gauges["LOAD"].icon,
                    c.bounds(center - vec2(0., 36.) * scale, 87., 87.),
                    LOW,
                );
            }
            c.text(
                center + vec2(0., 42.) * scale,
                width - 120.,
                if title == "Inventory" {
                    "Your pack is empty"
                } else {
                    "No entries"
                },
                29.,
                LOW,
            );
        }
        for (i, (label, detail)) in rows.iter().skip(1).take(9).enumerate() {
            let selected = label.starts_with('>');
            let text = label.trim_start_matches('>').trim();
            let text = text.split_once(' ').map_or(text, |(_, name)| name);
            let ink = if selected { GOLD } else { LIGHT };
            if inventory {
                let mid =
                    top + vec2(94. + (i % 3) as f32 * 198., 162. + (i / 3) as f32 * 220.) * scale;
                let slot = c.bounds(mid, 188., 210.);
                c.image(8366, slot, Color::WHITE);
                c.text(
                    slot.min + vec2(21., 22.) * scale,
                    28.,
                    &(i + 1).to_string(),
                    22.,
                    ink,
                );
                if selected {
                    c.image(8413, slot, GOLD);
                    c.trim(slot);
                }
                let icon = c.bounds(
                    mid - vec2(0., 34.) * scale,
                    self.spec.slot_size,
                    self.spec.slot_size,
                );
                if let Some(Some(id)) = icons.get(i + 1) {
                    c.image(*id, icon, LIGHT);
                }
                let tier = rarities.get(i + 1).copied().flatten();
                let item_ink = tier.map_or(ink, |r| {
                    let [r, g, b] = r.srgb();
                    Color::from_rgb(r, g, b)
                });
                c.text(mid + vec2(0., 45.) * scale, 166., text, 22., item_ink);
                c.text(mid + vec2(0., 75.) * scale, 166., detail, 19., LOW);
                self.hits.push(slot);
            } else {
                let mid = top + vec2(width * 0.5 - 32., 89. + i as f32 * 74.) * scale;
                let slot = c.bounds(mid, width - 56., 70.);
                c.image(
                    self.spec.inks[if selected {
                        "SelectedBase"
                    } else {
                        "NormalBase"
                    }],
                    slot,
                    Color::WHITE,
                );
                if selected {
                    c.trim(slot);
                }
                c.text(
                    slot.left_center() + vec2(28., 0.) * scale,
                    32.,
                    &(i + 1).to_string(),
                    24.,
                    ink,
                );
                if let Some(Some(id)) = icons.get(i + 1) {
                    c.image(
                        *id,
                        c.bounds(slot.left_center() + vec2(75., 0.) * scale, 51., 51.),
                        LIGHT,
                    );
                }
                c.line(
                    c.bounds(mid - vec2(107., 0.) * scale, 319., 56.),
                    text,
                    24.,
                    ink,
                    Align2::LEFT_CENTER,
                );
                c.line(
                    c.bounds(mid + vec2(206., 0.) * scale, 294., 56.),
                    detail,
                    22.,
                    LOW,
                    Align2::RIGHT_CENTER,
                );
                self.hits.push(slot);
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DemoBossHud {
    pub name: &'static str,
    pub state_label: &'static str,
    pub hp: f32,
    pub max_hp: f32,
    pub poise: f32,
    pub max_poise: f32,
    pub alert_color: Color,
    pub defeated: bool,
    pub victory: bool,
    pub distance_m: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct DemoHudState {
    pub hero_name: &'static str,
    pub hp: f32,
    pub max_hp: f32,
    pub stamina: f32,
    pub max_stamina: f32,
    pub weapon_name: &'static str,
    pub guarding: bool,
    pub arrows: u32,
    pub tonics: u32,
    pub wood: u32,
    pub stone: u32,
    pub herbs: u32,
    pub iron: u32,
    pub nearby_prompt: Option<String>,
    pub craft_hint: Option<String>,
    pub boss: Option<DemoBossHud>,
}

fn draw_hud_bar(
    painter: &egui::Painter,
    rect: Rect,
    fraction: f32,
    fill_color: Color,
    track_color: Color,
) {
    let frac = fraction.clamp(0.0, 1.0);
    painter.rect_filled(rect, 3.0, track_color);
    if frac > 0.001 {
        let fill = Rect::from_min_size(rect.min, vec2(rect.width() * frac, rect.height()));
        painter.rect_filled(fill, 3.0, fill_color);
    }
}

impl Widgets {
    /// Clean Studio Obsidian & Chroma HUD overlay for active `HyperDemoWorld` gameplay.
    pub(crate) fn demo_hud(&self, ui: &egui::Ui, state: &DemoHudState) {
        let rect = ui.max_rect();
        let scale = (rect.width() / 1280.0)
            .min(rect.height() / 720.0)
            .clamp(0.65, 1.8);
        let painter = ui.painter();
        let dark_bg = Color::from_rgba_unmultiplied(10, 17, 24, 224);
        let border_gold = GOLD.gamma_multiply(0.42);
        let track_bg = Color::from_rgba_unmultiplied(255, 255, 255, 34);
        let font_ui = |sz: f32| FontId::new(sz * scale, egui::FontFamily::Name("Coast".into()));

        if let Some(boss) = &state.boss
            && (boss.victory || boss.defeated || boss.distance_m < 45.0)
        {
            if boss.victory || boss.defeated {
                let banner_w = 420.0 * scale;
                let banner_h = 56.0 * scale;
                let center_x = rect
                    .center()
                    .x
                    .max(rect.min.x + 510.0 * scale + banner_w * 0.5);
                let top_left = pos2(
                    (center_x - banner_w * 0.5).min(rect.max.x - banner_w - 20.0 * scale),
                    rect.min.y + 24.0 * scale,
                );
                let box_rect = Rect::from_min_size(top_left, vec2(banner_w, banner_h));
                painter.rect_filled(box_rect, 8.0 * scale, dark_bg);
                painter.rect_stroke(
                    box_rect,
                    8.0 * scale,
                    egui::Stroke::new(1.5, GOLD),
                    egui::StrokeKind::Inside,
                );
                let headline = if boss.victory {
                    "VICTORY  ·  RUIN BEHEMOTH VANQUISHED"
                } else {
                    "BOSS FELLED  ·  CLAIM RELIC DROP (E)"
                };
                painter.text(
                    box_rect.center() - vec2(0.0, 9.0 * scale),
                    Align2::CENTER_CENTER,
                    headline,
                    font_ui(15.0),
                    GOLD,
                );
                let sub = if boss.victory {
                    "Oxide Adventure Demo Complete"
                } else {
                    "Approach the gilded relic chest to claim the Trophy Core"
                };
                painter.text(
                    box_rect.center() + vec2(0.0, 12.0 * scale),
                    Align2::CENTER_CENTER,
                    sub,
                    font_ui(12.0),
                    LIGHT,
                );
            } else {
                let bar_w = 360.0 * scale;
                let bar_h = 58.0 * scale;
                let desired_x = rect.center().x - bar_w * 0.5;
                let safe_min_x = if rect.width() >= 1200.0 {
                    desired_x.max(rect.min.x + 502.0 * scale)
                } else {
                    desired_x.max(rect.min.x + 24.0 * scale)
                };
                let box_rect = Rect::from_min_size(
                    pos2(
                        safe_min_x.min(rect.max.x - bar_w - 24.0 * scale),
                        rect.min.y + 24.0 * scale,
                    ),
                    vec2(bar_w, bar_h),
                );
                painter.rect_filled(box_rect, 7.0 * scale, dark_bg);
                painter.rect_stroke(
                    box_rect,
                    7.0 * scale,
                    egui::Stroke::new(1.2, boss.alert_color.gamma_multiply(0.65)),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    box_rect.min + vec2(12.0, 14.0) * scale,
                    Align2::LEFT_CENTER,
                    boss.name,
                    font_ui(14.0),
                    LIGHT,
                );
                painter.text(
                    pos2(box_rect.max.x - 12.0 * scale, box_rect.min.y + 14.0 * scale),
                    Align2::RIGHT_CENTER,
                    &format!(
                        "{}  ·  {:.0}/{:.0}",
                        boss.state_label,
                        boss.hp.max(0.0),
                        boss.max_hp
                    ),
                    font_ui(12.5),
                    boss.alert_color,
                );
                let hp_rect = Rect::from_min_size(
                    box_rect.min + vec2(12.0, 29.0) * scale,
                    vec2(bar_w - 24.0 * scale, 9.0 * scale),
                );
                draw_hud_bar(
                    painter,
                    hp_rect,
                    boss.hp / boss.max_hp.max(1.0),
                    Color::from_rgb(220, 68, 62),
                    track_bg,
                );
                let poise_rect = Rect::from_min_size(
                    box_rect.min + vec2(12.0, 42.0) * scale,
                    vec2(bar_w - 24.0 * scale, 5.0 * scale),
                );
                draw_hud_bar(
                    painter,
                    poise_rect,
                    boss.poise / boss.max_poise.max(1.0),
                    Color::from_rgb(88, 224, 245),
                    track_bg,
                );
            }
        }

        // Bottom-left compact hero & crafting status pill (kept clear of bottom-right survival panel).
        let pill_w = 508.0 * scale;
        let pill_h = 112.0 * scale;
        let pill_rect = Rect::from_min_size(
            pos2(
                rect.min.x + 24.0 * scale,
                rect.max.y - pill_h - 24.0 * scale,
            ),
            vec2(pill_w, pill_h),
        );
        if let Some(prompt) = &state.nearby_prompt {
            let prompt_rect = Rect::from_min_size(
                pos2(pill_rect.min.x, pill_rect.min.y - 34.0 * scale),
                vec2(pill_w, 28.0 * scale),
            );
            painter.rect_filled(prompt_rect, 6.0 * scale, dark_bg);
            painter.rect_stroke(
                prompt_rect,
                6.0 * scale,
                egui::Stroke::new(1.0, border_gold),
                egui::StrokeKind::Inside,
            );
            painter.text(
                prompt_rect.min + vec2(12.0, 14.0) * scale,
                Align2::LEFT_CENTER,
                prompt,
                font_ui(13.5),
                GOLD,
            );
        }

        painter.rect_filled(pill_rect, 8.0 * scale, dark_bg);
        painter.rect_stroke(
            pill_rect,
            8.0 * scale,
            egui::Stroke::new(1.0, border_gold),
            egui::StrokeKind::Inside,
        );

        let guard_tag = if state.guarding { "  ·  GUARDING" } else { "" };
        painter.text(
            pill_rect.min + vec2(14.0, 17.0) * scale,
            Align2::LEFT_CENTER,
            &format!(
                "{}  ·  {}{}",
                state.hero_name.to_uppercase(),
                state.weapon_name,
                guard_tag
            ),
            font_ui(14.0),
            GOLD,
        );
        painter.text(
            pos2(
                pill_rect.max.x - 14.0 * scale,
                pill_rect.min.y + 17.0 * scale,
            ),
            Align2::RIGHT_CENTER,
            &format!(
                "Arr {}   Ton {}   W {}  S {}  H {}  Fe {}",
                state.arrows, state.tonics, state.wood, state.stone, state.herbs, state.iron
            ),
            font_ui(12.5),
            LIGHT,
        );

        // HP & Stamina compact dual gauges.
        let half_w = (pill_w - 40.0 * scale) * 0.5;
        let hp_y = pill_rect.min.y + 39.0 * scale;
        painter.text(
            pos2(pill_rect.min.x + 14.0 * scale, hp_y),
            Align2::LEFT_CENTER,
            &format!("HP {:.0}/{:.0}", state.hp.max(0.0), state.max_hp),
            font_ui(12.0),
            LIGHT,
        );
        draw_hud_bar(
            painter,
            Rect::from_min_size(
                pos2(pill_rect.min.x + 14.0 * scale, hp_y + 10.0 * scale),
                vec2(half_w, 7.0 * scale),
            ),
            state.hp / state.max_hp.max(1.0),
            Color::from_rgb(94, 212, 134),
            track_bg,
        );

        let stam_x = pill_rect.min.x + 26.0 * scale + half_w;
        painter.text(
            pos2(stam_x, hp_y),
            Align2::LEFT_CENTER,
            &format!(
                "STAM {:.0}/{:.0}",
                state.stamina.max(0.0),
                state.max_stamina
            ),
            font_ui(12.0),
            LIGHT,
        );
        draw_hud_bar(
            painter,
            Rect::from_min_size(pos2(stam_x, hp_y + 10.0 * scale), vec2(half_w, 7.0 * scale)),
            state.stamina / state.max_stamina.max(1.0),
            Color::from_rgb(137, 222, 205),
            track_bg,
        );

        let status_line = state.craft_hint.as_deref().unwrap_or(
            "LMB/J Strike · Shift+LMB/K Heavy · RMB/L Parry · B Bow · C/Alt Dodge · E Use · F Craft · H Tonic",
        );
        painter.text(
            pill_rect.min + vec2(14.0, 74.0) * scale,
            Align2::LEFT_CENTER,
            status_line,
            font_ui(11.5),
            LOW,
        );
        if state.craft_hint.is_some() {
            painter.text(
                pill_rect.min + vec2(14.0, 94.0) * scale,
                Align2::LEFT_CENTER,
                "LMB/J Strike · Shift+LMB/K Heavy · RMB/L Parry · B Bow · C/Alt Dodge · E Use · F Craft · H Tonic",
                font_ui(11.0),
                LOW.gamma_multiply(0.85),
            );
        } else {
            painter.text(
                pill_rect.min + vec2(14.0, 94.0) * scale,
                Align2::LEFT_CENTER,
                "Gather Wood/Stone/Herbs/Ore -> Craft Blade at Workbench -> Slay Ruin Behemoth",
                font_ui(11.0),
                GOLD.gamma_multiply(0.78),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_brush() {
        let mut bytes = b"FPUETEX1".to_vec();
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        assert!(rgba(&bytes).is_err());
        bytes.extend([1, 2, 3, 255]);
        assert_eq!(rgba(&bytes).unwrap().size, [1, 1]);
        bytes[8..12].fill(255);
        assert!(rgba(&bytes).is_err());
    }

    #[test]
    fn fernbank_credits_have_zero_source_branding() {
        let lines = fernbank_credits();
        assert!(!lines.is_empty());
        assert!(lines.iter().any(|l| l.contains("FERNBANK")));
        assert!(lines.iter().any(|l| l.contains("Foreplay")));

        const FORBIDDEN: [&str; 4] = ["unreal", "ue5", "ue", "hyper"];
        for line in lines {
            let lower = line.to_ascii_lowercase();
            for token in FORBIDDEN {
                assert!(
                    !lower.contains(token),
                    "Fernbank credits line `{line}` contains forbidden brand token `{token}`"
                );
            }
        }
    }

    #[test]
    fn credits_for_profile_isolates_fernbank_and_preserves_hyper() {
        use foreplay_player::asset_profile::AssetProfile;

        let hyper_source = vec![
            "Hyper GameDev Suite".to_owned(),
            "Powered by Unreal Engine 5".to_owned(),
        ];
        let fb = credits_for_profile(AssetProfile::Fernbank, &hyper_source);
        assert_eq!(fb, fernbank_credits());
        for line in &fb {
            let lower = line.to_ascii_lowercase();
            assert!(!lower.contains("unreal"));
            assert!(!lower.contains("hyper"));
            assert!(!lower.contains("ue"));
        }

        let hy = credits_for_profile(AssetProfile::Hyper, &hyper_source);
        assert_eq!(
            hy,
            vec!["Hyper GameDev Suite", "Powered by Unreal Engine 5"]
        );
    }

    #[test]
    fn fernbank_brand_audit_and_profile_label_gating() {
        use foreplay_player::asset_profile::AssetProfile;
        use foreplay_player::fernbank_brand::audit_fernbank_surface_strings;

        assert_eq!(audit_fernbank_surface_strings(fernbank_credits()), Ok(()));

        let raw = "Hyper GameDev Suite — Unreal Engine 5";
        let fb = label_for_profile(AssetProfile::Fernbank, raw);
        assert_eq!(fb, "Fernbank — Foreplay Engine");
        assert_eq!(audit_fernbank_surface_strings(&[fb.as_str()]), Ok(()));

        // Track H stays 100% source-faithful.
        let hy = label_for_profile(AssetProfile::Hyper, raw);
        assert_eq!(hy, raw);
    }

    #[test]
    #[ignore = "requires the private project widget mount"]
    fn mounted_egui_navigation() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let ctx = egui::Context::default();
        crate::showcase_hud::golden::fonts(&ctx);
        let mut widgets = Widgets::load(&dir, &ctx).unwrap();
        assert_eq!(
            widgets.menu_entries(),
            ["Play", "Settings", "Credits", "Quit"]
        );
        assert_eq!(
            widgets.play_entries(),
            [
                "New Game",
                "Resume",
                "Load Game",
                "Browse Games",
                "Host Game"
            ]
        );
        assert_eq!(widgets.settings_entries().len(), 5);
        for size in [vec2(1280., 720.), vec2(1460., 620.), vec2(800., 850.)] {
            let rect = Rect::from_min_size(Pos2::ZERO, size);
            widgets.keyboard(
                (1..=15)
                    .map(|i| (format!("Binding {i}"), "ShiftLeft".to_owned()))
                    .collect(),
                true,
            );
            for mode in 0..9 {
                let out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(rect),
                        ..Default::default()
                    },
                    |ui| {
                        assert!(match mode {
                            0 => widgets.startup(ui, 0.),
                            1 => widgets.menu(ui, 0),
                            2 => widgets.switcher(ui, 0),
                            3 => widgets.credits(ui, 1.),
                            _ => widgets.settings(
                                ui,
                                mode - 4,
                                if mode == 7 { 15 } else { 0 },
                                &settings::Options::default()
                            ),
                        });
                    },
                );
                let draws = ctx.tessellate(out.shapes, out.pixels_per_point);
                assert!(!draws.is_empty());
                assert_eq!(widgets.hits.len(), [0, 4, 5, 0, 2, 4, 4, 16, 4][mode]);
                for (i, slot) in widgets.hits.iter().enumerate() {
                    assert!(rect.contains_rect(*slot));
                    assert_eq!(widgets.hit(slot.center()), Some(i));
                    assert!(
                        widgets.hits[..i]
                            .iter()
                            .all(|other| !other.intersects(*slot))
                    );
                }
            }
        }
    }
}
