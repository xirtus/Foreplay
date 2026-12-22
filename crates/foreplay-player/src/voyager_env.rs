// SPDX-License-Identifier: GPL-3.0-only
//! Real UE 5.x per-map environment parameters and sniper scope reticle overlays
//! for the Voyager FPS port.
//!
//! - [`VoyagerEnvCatalog`] loads `port_mounts/port-archives/voyager-fps/scene/environment.json`
//!   (22 extracted `.umap` levels) into [`MapEnvironmentSpec`] records.
//! - [`ScopeOverlayTextures`] locates `T_SniperScope`, `T_SniperScope2`, and
//!   `T_SniperScope3` (plus crosshair textures) in `scene/textures_extra/` via
//!   `scene/textures_extra_manifest.json` and lazily decodes them into
//!   [`egui::TextureHandle`]s on first UI draw.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use egui::{Color32, Rect, Shape, Stroke, TextureHandle, TextureOptions, pos2, vec2};
use serde::Deserialize;
use serde_json::Value;

/// Default maximum width/height when decoding high-resolution scope overlays
/// (`8000x4500` UE textures downsample cleanly 4x to `2000x1125`, staying within
/// conservative GPU `max_texture_dimension_2d = 2048` limits while preserving 16:9
/// aspect ratio and crisp hairline reticles).
pub const DEFAULT_SCOPE_MAX_DIM: u32 = 2048;

/// Canonical UE scope asset stems in `Content/Voyager/Demo/Textures/WeaponScopes/`.
pub const SCOPE_TEXTURE_NAMES: [&str; 3] = ["T_SniperScope", "T_SniperScope2", "T_SniperScope3"];

const DEFAULT_SCOPE_FILENAMES: [&str; 3] = [
    "textures_extra/7816_T_SniperScope.png",
    "textures_extra/7817_T_SniperScope2.png",
    "textures_extra/7818_T_SniperScope3.png",
];

/// Extracted UE 5.x lighting, fog, sky, atmosphere, cloud, and post-process spec
/// for a single Voyager `.umap` level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapEnvironmentSpec {
    /// Exponential height fog density (`ExponentialHeightFogComponent.FogDensity`).
    pub fog_density: f32,
    /// Exponential height fog vertical falloff (`ExponentialHeightFogComponent.FogHeightFalloff`).
    pub fog_height_falloff: f32,
    /// Linear RGB fog inscattering / volumetric fog albedo color.
    pub fog_color: [f32; 3],
    /// Sky light intensity (`SkyLightComponent.Intensity`).
    pub sky_intensity: f32,
    /// Directional sunlight intensity (`DirectionalLightComponent.Intensity`).
    pub sun_intensity: f32,
    /// Linear RGB directional sunlight color (incorporating `LightColor` and `Temperature`).
    pub sun_color: [f32; 3],
    /// Auto-exposure EV100 bias (`PostProcessVolume.Settings.AutoExposureBias`).
    pub exposure_bias: f32,
    /// Post-process / light-shaft bloom intensity.
    pub bloom_intensity: f32,
    /// Whether the map contains an active `SkyAtmosphereComponent`.
    pub has_atmosphere: bool,
    /// Whether the map contains an active `VolumetricCloudComponent`.
    pub has_clouds: bool,
}

impl Default for MapEnvironmentSpec {
    fn default() -> Self {
        Self {
            fog_density: 0.0,
            fog_height_falloff: 0.2,
            fog_color: [0.75, 0.82, 0.92],
            sky_intensity: 1.0,
            sun_intensity: 1.5,
            sun_color: [1.0, 0.96, 0.90],
            exposure_bias: 0.0,
            bloom_intensity: 0.16,
            has_atmosphere: false,
            has_clouds: false,
        }
    }
}

/// Catalog of per-map [`MapEnvironmentSpec`] entries parsed from Voyager's
/// extracted `scene/environment.json`.
#[derive(Debug, Clone, Default)]
pub struct VoyagerEnvCatalog {
    maps: BTreeMap<String, MapEnvironmentSpec>,
}

impl VoyagerEnvCatalog {
    /// Locate `port_mounts/port-archives/voyager-fps/scene/environment.json`
    /// on disk and parse all map environment specs.
    pub fn load() -> Result<Self, String> {
        let scene_dir = find_voyager_scene_dir().ok_or_else(|| {
            "Could not locate port_mounts/port-archives/voyager-fps/scene".to_owned()
        })?;
        Self::load_from_path(scene_dir.join("environment.json"))
    }

    /// Load and parse an `environment.json` file from an explicit path.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let bytes = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        Self::from_json_str(&bytes)
    }

    /// Parse a catalog directly from an `environment.json` JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let parsed: RawEnvironmentFile =
            serde_json::from_str(json).map_err(|e| format!("Invalid environment.json: {e}"))?;
        let mut maps = BTreeMap::new();
        for (key, entry) in parsed.maps {
            let name = if entry.map_name.is_empty() {
                key
            } else {
                entry.map_name.clone()
            };
            let spec = build_map_spec(&entry);
            maps.insert(name, spec);
        }
        Ok(Self { maps })
    }

    /// Return the [`MapEnvironmentSpec`] for `map_name` (case-insensitive,
    /// stripping optional `.umap` suffix or path prefix), or sensible defaults
    /// when the map or any individual component is absent.
    pub fn for_map(&self, map_name: &str) -> MapEnvironmentSpec {
        self.get(map_name).copied().unwrap_or_default()
    }

    /// Look up a parsed map environment spec without falling back to defaults.
    pub fn get(&self, map_name: &str) -> Option<&MapEnvironmentSpec> {
        let normalized = normalize_map_key(map_name);
        if normalized.is_empty() {
            return None;
        }
        if let Some(exact) = self.maps.get(normalized) {
            return Some(exact);
        }
        self.maps
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(normalized))
            .map(|(_, v)| v)
    }

    /// Number of parsed maps in the catalog.
    pub fn map_count(&self) -> usize {
        self.maps.len()
    }

    /// Iterate over all parsed map names in sorted order.
    pub fn map_names(&self) -> impl Iterator<Item = &str> {
        self.maps.keys().map(String::as_str)
    }
}

/// Lazy loader and renderer for UE 5.x sniper scope overlay textures
/// (`T_SniperScope`, `T_SniperScope2`, `T_SniperScope3`) and crosshair assets
/// located under `scene/textures_extra/`.
pub struct ScopeOverlayTextures {
    paths: [Option<PathBuf>; 3],
    crosshairs: BTreeMap<String, PathBuf>,
    handles: [Option<TextureHandle>; 3],
    load_errors: [Option<String>; 3],
    max_dim: u32,
}

impl std::fmt::Debug for ScopeOverlayTextures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopeOverlayTextures")
            .field("paths", &self.paths)
            .field("crosshair_count", &self.crosshairs.len())
            .field(
                "loaded",
                &[
                    self.handles[0].is_some(),
                    self.handles[1].is_some(),
                    self.handles[2].is_some(),
                ],
            )
            .field("load_errors", &self.load_errors)
            .field("max_dim", &self.max_dim)
            .finish()
    }
}

impl Default for ScopeOverlayTextures {
    fn default() -> Self {
        Self::discover()
    }
}

impl ScopeOverlayTextures {
    /// Alias for [`ScopeOverlayTextures::discover`].
    pub fn new() -> Self {
        Self::discover()
    }

    /// Discover `port_mounts/port-archives/voyager-fps/scene` on disk and
    /// locate the scope and crosshair PNG paths without decoding images yet.
    pub fn discover() -> Self {
        match find_voyager_scene_dir() {
            Some(scene_dir) => Self::from_scene_dir(scene_dir),
            None => Self {
                paths: [None, None, None],
                crosshairs: BTreeMap::new(),
                handles: [None, None, None],
                load_errors: [None, None, None],
                max_dim: DEFAULT_SCOPE_MAX_DIM,
            },
        }
    }

    /// Locate `T_SniperScope*` and crosshair PNGs relative to an explicit
    /// Voyager `scene/` directory (does not decode PNGs until first UI draw).
    pub fn from_scene_dir(scene_dir: impl AsRef<Path>) -> Self {
        let scene_dir = scene_dir.as_ref();
        let mut paths: [Option<PathBuf>; 3] = [None, None, None];
        let mut crosshairs = BTreeMap::new();

        let manifest_path = scene_dir.join("textures_extra_manifest.json");
        if let Ok(manifest_text) = std::fs::read_to_string(&manifest_path)
            && let Ok(manifest) = serde_json::from_str::<RawTexturesExtraManifest>(&manifest_text)
        {
            for entry in manifest.textures_2d {
                let candidate = scene_dir.join(&entry.file);
                if !candidate.is_file() {
                    continue;
                }
                let stem = asset_stem(&entry.path);
                if let Some(slot) = scope_slot_for_stem(stem) {
                    if paths[slot].is_none() {
                        paths[slot] = Some(candidate);
                    }
                } else if is_crosshair_or_reticle_asset(&entry.path, stem) {
                    crosshairs.entry(stem.to_owned()).or_insert(candidate);
                }
            }
        }

        // Direct fallback in case manifest is absent or omits standard filenames.
        for (slot, rel_default) in DEFAULT_SCOPE_FILENAMES.iter().enumerate() {
            if paths[slot].is_none() {
                let candidate = scene_dir.join(rel_default);
                if candidate.is_file() {
                    paths[slot] = Some(candidate);
                } else if let Some(found) =
                    scan_textures_extra_for_stem(scene_dir, SCOPE_TEXTURE_NAMES[slot])
                {
                    paths[slot] = Some(found);
                }
            }
        }

        Self {
            paths,
            crosshairs,
            handles: [None, None, None],
            load_errors: [None, None, None],
            max_dim: DEFAULT_SCOPE_MAX_DIM,
        }
    }

    /// Override the maximum texture dimension used when lazily decoding PNGs.
    pub fn with_max_dim(mut self, max_dim: u32) -> Self {
        self.max_dim = max_dim.max(64);
        self
    }

    /// Configured maximum texture dimension when decoding scope PNGs.
    pub fn max_dim(&self) -> u32 {
        self.max_dim
    }

    /// Return the resolved on-disk PNG path for `scope_index`
    /// (`0 => T_SniperScope`, `1 => T_SniperScope2`, `2+ => T_SniperScope3`).
    pub fn scope_path(&self, scope_index: u8) -> Option<&Path> {
        self.paths[scope_slot_index(scope_index)].as_deref()
    }

    /// Return all three resolved scope PNG paths `[Scope1, Scope2, Scope3]`.
    pub fn all_scope_paths(&self) -> [Option<&Path>; 3] {
        [
            self.paths[0].as_deref(),
            self.paths[1].as_deref(),
            self.paths[2].as_deref(),
        ]
    }

    /// Returns `true` if all three `T_SniperScope*` PNG files were located on disk.
    pub fn has_all_scopes(&self) -> bool {
        self.paths
            .iter()
            .all(|p| p.as_ref().is_some_and(|f| f.is_file()))
    }

    /// Look up any crosshair / hitmarker / lens-mask PNG path indexed from
    /// `textures_extra_manifest.json` by asset stem (e.g. `"T_Crosshair2"`).
    pub fn crosshair_path(&self, stem: &str) -> Option<&Path> {
        if let Some(p) = self.crosshairs.get(stem) {
            return Some(p.as_path());
        }
        self.crosshairs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(stem))
            .map(|(_, v)| v.as_path())
    }

    /// Iterate over all discovered crosshair/hitmarker asset stems.
    pub fn crosshair_names(&self) -> impl Iterator<Item = &str> {
        self.crosshairs.keys().map(String::as_str)
    }

    /// Return an already-loaded [`TextureHandle`] for `scope_index` without decoding.
    pub fn texture(&self, scope_index: u8) -> Option<&TextureHandle> {
        self.handles[scope_slot_index(scope_index)].as_ref()
    }

    /// Return the decode error (if any) recorded on a previous lazy load attempt.
    pub fn last_error(&self, scope_index: u8) -> Option<&str> {
        self.load_errors[scope_slot_index(scope_index)].as_deref()
    }

    /// Lazily decode the PNG for `scope_index` via `image` into an
    /// [`egui::ColorImage`] and upload it to an [`egui::TextureHandle`] on first
    /// UI draw. Subsequent calls return the cached handle immediately.
    pub fn ensure_loaded(
        &mut self,
        ctx: &egui::Context,
        scope_index: u8,
    ) -> Option<&TextureHandle> {
        let slot = scope_slot_index(scope_index);
        if self.handles[slot].is_some() {
            return self.handles[slot].as_ref();
        }
        if self.load_errors[slot].is_some() {
            return None;
        }
        let Some(path) = self.paths[slot].as_deref() else {
            self.load_errors[slot] = Some(format!(
                "Scope PNG not found on disk for {}",
                SCOPE_TEXTURE_NAMES[slot]
            ));
            return None;
        };

        match decode_scope_color_image_with_max_dim(path, self.max_dim) {
            Ok(color_image) => {
                let handle = ctx.load_texture(
                    format!("voyager_{}", SCOPE_TEXTURE_NAMES[slot]),
                    color_image,
                    TextureOptions::LINEAR,
                );
                self.handles[slot] = Some(handle);
                self.handles[slot].as_ref()
            }
            Err(err) => {
                self.load_errors[slot] = Some(err);
                None
            }
        }
    }

    /// Convenience helper that lazily loads the texture for `scope_index` (when
    /// `zoom_alpha > 0.85`) and renders via [`ScopeOverlayTextures::draw_scope_overlay`].
    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        screen_rect: Rect,
        scope_index: u8,
        zoom_alpha: f32,
    ) {
        if !zoom_alpha.is_finite() || zoom_alpha <= 0.85 {
            return;
        }
        let tex = self.ensure_loaded(ctx, scope_index);
        Self::draw_scope_overlay(ctx, screen_rect, scope_index, zoom_alpha, tex);
    }

    /// Draw the real UE sniper scope reticle texture centered inside
    /// `screen_rect` with black letterbox/pillarbox matte when `zoom_alpha > 0.85`.
    ///
    /// When `tex` is `None` (e.g. archive textures absent), draws the black matte
    /// frame with a clean procedural fallback reticle so zoomed ADS stays usable.
    pub fn draw_scope_overlay(
        ctx: &egui::Context,
        screen_rect: Rect,
        scope_index: u8,
        zoom_alpha: f32,
        tex: Option<&TextureHandle>,
    ) {
        if !zoom_alpha.is_finite()
            || zoom_alpha <= 0.85
            || !screen_rect.is_finite()
            || screen_rect.width() < 2.0
            || screen_rect.height() < 2.0
        {
            return;
        }

        let painter = ctx
            .layer_painter(egui::LayerId::background())
            .with_clip_rect(screen_rect);

        let tex_aspect = match tex {
            Some(handle) => {
                let [w, h] = handle.size();
                if w > 0 && h > 0 {
                    w as f32 / h as f32
                } else {
                    16.0 / 9.0
                }
            }
            None => 16.0 / 9.0,
        };

        let screen_aspect = screen_rect.width() / screen_rect.height();
        let tex_size = if screen_aspect > tex_aspect {
            vec2(screen_rect.height() * tex_aspect, screen_rect.height())
        } else {
            vec2(screen_rect.width(), screen_rect.width() / tex_aspect)
        };
        let tex_rect = Rect::from_center_size(screen_rect.center(), tex_size);

        // Black letterbox / pillarbox matte around the centered scope texture.
        let matte = Color32::BLACK;
        let left_w = (tex_rect.left() - screen_rect.left()).max(0.0);
        if left_w > 0.0 {
            painter.rect_filled(
                Rect::from_min_max(screen_rect.min, pos2(tex_rect.left(), screen_rect.bottom())),
                0.0,
                matte,
            );
        }
        let right_w = (screen_rect.right() - tex_rect.right()).max(0.0);
        if right_w > 0.0 {
            painter.rect_filled(
                Rect::from_min_max(pos2(tex_rect.right(), screen_rect.top()), screen_rect.max),
                0.0,
                matte,
            );
        }
        let top_h = (tex_rect.top() - screen_rect.top()).max(0.0);
        if top_h > 0.0 {
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(tex_rect.left(), screen_rect.top()),
                    pos2(tex_rect.right(), tex_rect.top()),
                ),
                0.0,
                matte,
            );
        }
        let bottom_h = (screen_rect.bottom() - tex_rect.bottom()).max(0.0);
        if bottom_h > 0.0 {
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(tex_rect.left(), tex_rect.bottom()),
                    pos2(tex_rect.right(), screen_rect.bottom()),
                ),
                0.0,
                matte,
            );
        }

        if let Some(handle) = tex {
            painter.image(
                handle.id(),
                tex_rect,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            paint_fallback_scope_reticle(&painter, screen_rect, tex_rect, scope_index);
        }
    }
}

/// Decode a scope PNG file from disk into an [`egui::ColorImage`], downsampling
/// cleanly with premultiplied alpha weighting if larger than [`DEFAULT_SCOPE_MAX_DIM`].
pub fn decode_scope_color_image(path: &Path) -> Result<egui::ColorImage, String> {
    decode_scope_color_image_with_max_dim(path, DEFAULT_SCOPE_MAX_DIM)
}

/// Decode a scope PNG file from disk into an [`egui::ColorImage`], downsampling
/// cleanly with premultiplied alpha weighting until `max(width, height) <= max_dim`.
pub fn decode_scope_color_image_with_max_dim(
    path: &Path,
    max_dim: u32,
) -> Result<egui::ColorImage, String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let reader = image::ImageReader::new(std::io::BufReader::new(file))
        .with_guessed_format()
        .map_err(|e| format!("Failed to probe {}: {e}", path.display()))?;
    let img = reader
        .decode()
        .map_err(|e| format!("Failed to decode {}: {e}", path.display()))?
        .to_rgba8();
    let mut w = img.width().max(1);
    let mut h = img.height().max(1);
    let mut rgba = img.into_raw();
    let cap = max_dim.max(64);
    while w.max(h) > cap && w > 1 && h > 1 {
        let (nw, nh, next) = downsample_rgba8_2x_premul(w, h, &rgba);
        w = nw;
        h = nh;
        rgba = next;
    }
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        [w as usize, h as usize],
        &rgba,
    ))
}

// ============================================================================
// Internal JSON Schemas & Helpers
// ============================================================================

#[derive(Debug, Deserialize)]
struct RawEnvironmentFile {
    #[serde(default)]
    maps: BTreeMap<String, RawMapEnvironment>,
}

#[derive(Debug, Deserialize)]
struct RawMapEnvironment {
    #[serde(default)]
    map_name: String,
    #[serde(rename = "DirectionalLightComponent", default)]
    directional_lights: Vec<RawComponentEntry>,
    #[serde(rename = "ExponentialHeightFogComponent", default)]
    exponential_height_fogs: Vec<RawComponentEntry>,
    #[serde(rename = "PostProcessVolume", default)]
    post_process_volumes: Vec<RawComponentEntry>,
    #[serde(rename = "SkyAtmosphereComponent", default)]
    sky_atmospheres: Vec<RawComponentEntry>,
    #[serde(rename = "SkyLightComponent", default)]
    sky_lights: Vec<RawComponentEntry>,
    #[serde(rename = "VolumetricCloudComponent", default)]
    volumetric_clouds: Vec<RawComponentEntry>,
}

#[derive(Debug, Deserialize)]
struct RawComponentEntry {
    #[serde(default)]
    props: Value,
}

#[derive(Debug, Deserialize)]
struct RawTexturesExtraManifest {
    #[serde(default)]
    textures_2d: Vec<RawTextureExtraEntry>,
}

#[derive(Debug, Deserialize)]
struct RawTextureExtraEntry {
    #[serde(default)]
    path: String,
    #[serde(default)]
    file: String,
}

fn find_voyager_scene_dir() -> Option<PathBuf> {
    if let Some(archive_dir) = std::env::var_os("VOYAGER_ARCHIVE_DIR") {
        let candidate = PathBuf::from(archive_dir).join("scene");
        if is_valid_scene_dir(&candidate) {
            return Some(candidate);
        }
    }

    let mut candidates = vec![
        PathBuf::from("port_mounts/port-archives/voyager-fps/scene"),
        PathBuf::from("../port_mounts/port-archives/voyager-fps/scene"),
        PathBuf::from("../../port_mounts/port-archives/voyager-fps/scene"),
    ];
    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        candidates.push(
            Path::new(manifest_dir).join("../../port_mounts/port-archives/voyager-fps/scene"),
        );
    }

    candidates.into_iter().find(|p| is_valid_scene_dir(p))
}

#[inline]
fn is_valid_scene_dir(dir: &Path) -> bool {
    dir.join("environment.json").is_file() || dir.join("world.json").is_file()
}

fn normalize_map_key(map_name: &str) -> &str {
    let tail = map_name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(map_name)
        .trim();
    tail.strip_suffix(".umap")
        .or_else(|| tail.strip_suffix(".UMAP"))
        .unwrap_or(tail)
}

#[inline]
fn is_visible_component(props: &Value) -> bool {
    let visible = props
        .get("bVisible")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let hidden = props
        .get("bHidden")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    visible && !hidden
}

fn prop_f32(props: &Value, key: &str) -> Option<f32> {
    let val = props.get(key)?.as_f64()? as f32;
    val.is_finite().then_some(val)
}

fn prop_bool(props: &Value, key: &str) -> Option<bool> {
    props.get(key)?.as_bool()
}

fn prop_srgb_u8_to_linear_rgb(props: &Value, key: &str) -> Option<[f32; 3]> {
    let arr = props.get(key)?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    let to_lin = |v: &Value| -> Option<f32> {
        let c = (v.as_f64()? as f32 / 255.0).clamp(0.0, 1.0);
        Some(c.powf(2.2))
    };
    Some([to_lin(&arr[0])?, to_lin(&arr[1])?, to_lin(&arr[2])?])
}

fn prop_linear_rgb(props: &Value, key: &str) -> Option<[f32; 3]> {
    let arr = props.get(key)?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    let read_f = |v: &Value| -> Option<f32> {
        let x = v.as_f64()? as f32;
        x.is_finite().then(|| x.max(0.0))
    };
    Some([read_f(&arr[0])?, read_f(&arr[1])?, read_f(&arr[2])?])
}

fn post_process_setting_f32(ppv_props: &Value, setting_name: &str) -> Option<f32> {
    let settings = ppv_props.get("Settings")?;
    if settings.is_null() {
        return None;
    }
    let properties = settings.get("properties")?.as_array()?;
    for entry in properties {
        if entry.get("name").and_then(Value::as_str) == Some(setting_name) {
            let v = entry.get("value").and_then(Value::as_f64)? as f32;
            if v.is_finite() {
                return Some(v);
            }
        }
    }
    None
}

/// Convert correlated color temperature in Kelvin to normalized linear RGB,
/// anchored so `6500 K` evaluates to `[1.0, 1.0, 1.0]`.
fn kelvin_to_linear_rgb(kelvin: f32) -> [f32; 3] {
    let temp = kelvin.clamp(1500.0, 20_000.0) / 100.0;
    let r = if temp <= 66.0 {
        255.0
    } else {
        (329.69873 * (temp - 60.0).powf(-0.13320476)).clamp(0.0, 255.0)
    };
    let g = if temp <= 66.0 {
        (99.4708 * temp.ln() - 161.11957).clamp(0.0, 255.0)
    } else {
        (288.12216 * (temp - 60.0).powf(-0.075514846)).clamp(0.0, 255.0)
    };
    let b = if temp >= 66.0 {
        255.0
    } else if temp <= 19.0 {
        0.0
    } else {
        (138.51773 * (temp - 10.0).ln() - 305.0448).clamp(0.0, 255.0)
    };
    let srgb = [r / 255.0, g / 255.0, b / 255.0];
    let lin = srgb.map(|c| c.clamp(0.0, 1.0).powf(2.2));
    let peak = lin[0].max(lin[1]).max(lin[2]).max(1e-4);
    [lin[0] / peak, lin[1] / peak, lin[2] / peak]
}

fn build_map_spec(raw: &RawMapEnvironment) -> MapEnvironmentSpec {
    let mut spec = MapEnvironmentSpec::default();

    // 1. ExponentialHeightFogComponent (skip hidden entries such as LevelScifiHallway[1])
    if let Some(fog) = raw
        .exponential_height_fogs
        .iter()
        .find(|c| is_visible_component(&c.props))
    {
        spec.fog_density = prop_f32(&fog.props, "FogDensity").unwrap_or(0.02).max(0.0);
        spec.fog_height_falloff = prop_f32(&fog.props, "FogHeightFalloff")
            .unwrap_or(0.2)
            .max(0.0);
        if let Some(inscatter) = prop_linear_rgb(&fog.props, "FogInscatteringLuminance") {
            spec.fog_color = inscatter;
        } else if let Some(albedo) = prop_srgb_u8_to_linear_rgb(&fog.props, "VolumetricFogAlbedo") {
            spec.fog_color = albedo;
        }
    }

    // 2. SkyLightComponent (prefer first visible component that defines Intensity)
    let visible_skylights: Vec<&RawComponentEntry> = raw
        .sky_lights
        .iter()
        .filter(|c| is_visible_component(&c.props))
        .collect();
    if !visible_skylights.is_empty() {
        let primary = visible_skylights
            .iter()
            .copied()
            .find(|c| prop_f32(&c.props, "Intensity").is_some())
            .unwrap_or(visible_skylights[0]);
        spec.sky_intensity = prop_f32(&primary.props, "Intensity")
            .unwrap_or(1.0)
            .max(0.0);
    }

    // 3. DirectionalLightComponent
    let mut light_shaft_bloom_scale: Option<f32> = None;
    if let Some(sun) = raw
        .directional_lights
        .iter()
        .find(|c| is_visible_component(&c.props))
    {
        spec.sun_intensity = prop_f32(&sun.props, "Intensity").unwrap_or(1.5).max(0.0);
        let mut color =
            prop_srgb_u8_to_linear_rgb(&sun.props, "LightColor").unwrap_or([1.0, 1.0, 1.0]);
        if prop_bool(&sun.props, "bUseTemperature").unwrap_or(false) {
            let temp = prop_f32(&sun.props, "Temperature").unwrap_or(6500.0);
            let tint = kelvin_to_linear_rgb(temp);
            color = [color[0] * tint[0], color[1] * tint[1], color[2] * tint[2]];
        }
        spec.sun_color = color;
        if prop_bool(&sun.props, "bEnableLightShaftBloom").unwrap_or(false)
            && let Some(scale) = prop_f32(&sun.props, "BloomScale")
        {
            light_shaft_bloom_scale = Some(scale.max(0.0));
        }
    }

    // 4. PostProcessVolume (prefer unbound visible volumes with non-null Settings)
    let visible_ppvs: Vec<&RawComponentEntry> = raw
        .post_process_volumes
        .iter()
        .filter(|c| is_visible_component(&c.props))
        .collect();
    if !visible_ppvs.is_empty() {
        for ppv in &visible_ppvs {
            if let Some(bias) = post_process_setting_f32(&ppv.props, "AutoExposureBias") {
                spec.exposure_bias = bias;
                break;
            }
        }
        let mut found_pp_bloom = false;
        for ppv in &visible_ppvs {
            if let Some(bloom) = post_process_setting_f32(&ppv.props, "BloomIntensity") {
                spec.bloom_intensity = bloom.max(0.0);
                found_pp_bloom = true;
                break;
            }
        }
        if !found_pp_bloom && let Some(scale) = light_shaft_bloom_scale {
            spec.bloom_intensity = (spec.bloom_intensity + scale).max(0.0);
        }
    } else if let Some(scale) = light_shaft_bloom_scale {
        spec.bloom_intensity = (spec.bloom_intensity + scale).max(0.0);
    }

    // 5. SkyAtmosphereComponent & VolumetricCloudComponent presence
    spec.has_atmosphere = raw
        .sky_atmospheres
        .iter()
        .any(|c| is_visible_component(&c.props));
    spec.has_clouds = raw
        .volumetric_clouds
        .iter()
        .any(|c| is_visible_component(&c.props));

    spec
}

#[inline]
fn scope_slot_index(scope_index: u8) -> usize {
    (scope_index as usize).min(2)
}

fn asset_stem(uasset_path: &str) -> &str {
    let file = uasset_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(uasset_path);
    file.strip_suffix(".uasset").unwrap_or(file)
}

fn scope_slot_for_stem(stem: &str) -> Option<usize> {
    if stem.eq_ignore_ascii_case("T_SniperScope") {
        Some(0)
    } else if stem.eq_ignore_ascii_case("T_SniperScope2") {
        Some(1)
    } else if stem.eq_ignore_ascii_case("T_SniperScope3") {
        Some(2)
    } else {
        None
    }
}

fn is_crosshair_or_reticle_asset(uasset_path: &str, stem: &str) -> bool {
    let lower = uasset_path.to_ascii_lowercase();
    let stem_lower = stem.to_ascii_lowercase();
    lower.contains("/crosshairs/")
        || stem_lower.contains("crosshair")
        || stem_lower.contains("hitmarker")
        || stem_lower.contains("sightlens")
}

fn scan_textures_extra_for_stem(scene_dir: &Path, stem: &str) -> Option<PathBuf> {
    let dir = scene_dir.join("textures_extra");
    let suffix = format!("_{stem}.png");
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str())
            && name.ends_with(&suffix)
            && p.is_file()
        {
            return Some(p);
        }
    }
    None
}

fn downsample_rgba8_2x_premul(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let stride = (w * 4) as usize;
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for ny in 0..nh {
        let sy0 = ((ny * 2).min(h - 1)) as usize;
        let sy1 = ((ny * 2 + 1).min(h - 1)) as usize;
        let row0 = &src[sy0 * stride..(sy0 + 1) * stride];
        let row1 = &src[sy1 * stride..(sy1 + 1) * stride];
        let out_row = &mut dst[(ny * nw * 4) as usize..((ny + 1) * nw * 4) as usize];
        for nx in 0..nw {
            let x0 = ((nx * 2).min(w - 1) * 4) as usize;
            let x1 = ((nx * 2 + 1).min(w - 1) * 4) as usize;

            let a00 = u32::from(row0[x0 + 3]);
            let a10 = u32::from(row0[x1 + 3]);
            let a01 = u32::from(row1[x0 + 3]);
            let a11 = u32::from(row1[x1 + 3]);
            let sum_a = a00 + a10 + a01 + a11;

            let out = (nx * 4) as usize;
            out_row[out + 3] = ((sum_a + 2) / 4).min(255) as u8;
            if sum_a > 0 {
                let sum_r = u32::from(row0[x0]) * a00
                    + u32::from(row0[x1]) * a10
                    + u32::from(row1[x0]) * a01
                    + u32::from(row1[x1]) * a11;
                let sum_g = u32::from(row0[x0 + 1]) * a00
                    + u32::from(row0[x1 + 1]) * a10
                    + u32::from(row1[x0 + 1]) * a01
                    + u32::from(row1[x1 + 1]) * a11;
                let sum_b = u32::from(row0[x0 + 2]) * a00
                    + u32::from(row0[x1 + 2]) * a10
                    + u32::from(row1[x0 + 2]) * a01
                    + u32::from(row1[x1 + 2]) * a11;
                out_row[out] = (sum_r / sum_a).min(255) as u8;
                out_row[out + 1] = (sum_g / sum_a).min(255) as u8;
                out_row[out + 2] = (sum_b / sum_a).min(255) as u8;
            }
        }
    }
    (nw, nh, dst)
}

fn paint_fallback_scope_reticle(
    painter: &egui::Painter,
    screen_rect: Rect,
    tex_rect: Rect,
    scope_index: u8,
) {
    let center = screen_rect.center();
    let radius = (tex_rect.height() * 0.41).max(32.0);
    let accent = match scope_index {
        0 => Color32::from_rgb(220, 224, 216),
        1 => Color32::from_rgb(235, 198, 120),
        _ => Color32::from_rgb(92, 224, 228),
    };
    let ring = Stroke::new(2.0, accent);
    let fine = Stroke::new(1.2, accent);
    painter.add(Shape::circle_stroke(center, radius, ring));
    painter.line_segment(
        [
            pos2(center.x - radius, center.y),
            pos2(center.x + radius, center.y),
        ],
        fine,
    );
    painter.line_segment(
        [
            pos2(center.x, center.y - radius),
            pos2(center.x, center.y + radius),
        ],
        fine,
    );
    painter.circle_filled(center, 2.0, accent);
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_22_MAPS: [&str; 22] = [
        "LevelGASP",
        "LevelSurvival",
        "LevelAdvancedAI",
        "LevelBlockout",
        "LevelCity",
        "LevelCover",
        "LevelDestructibles",
        "LevelDialogueBlockout",
        "LevelElevator",
        "LevelMainMenu",
        "LevelModularCharacter",
        "LevelMountedGunWave",
        "LevelScifiHallway",
        "LevelUndergroundBase",
        "LevelVehiclePossession",
        "LevelWaveAssault",
        "LevelWeapons",
        "LevelTest",
        "LevelTest2",
        "LevelTest3",
        "LevelTest4",
        "LevelTest5",
    ];

    #[test]
    fn voyager_env_catalog_load_parses_all_22_maps() {
        let catalog = VoyagerEnvCatalog::load()
            .expect("VoyagerEnvCatalog::load() must succeed when scene/environment.json exists");
        assert_eq!(
            catalog.map_count(),
            22,
            "expected 22 maps in environment.json"
        );

        for map_name in ALL_22_MAPS {
            assert!(
                catalog.get(map_name).is_some(),
                "missing map {map_name} in VoyagerEnvCatalog"
            );
            let spec = catalog.for_map(map_name);
            assert!(spec.fog_density.is_finite() && spec.fog_density >= 0.0);
            assert!(spec.fog_height_falloff.is_finite() && spec.fog_height_falloff >= 0.0);
            assert!(spec.sky_intensity.is_finite() && spec.sky_intensity >= 0.0);
            assert!(spec.sun_intensity.is_finite() && spec.sun_intensity >= 0.0);
            assert!(spec.exposure_bias.is_finite());
            assert!(spec.bloom_intensity.is_finite() && spec.bloom_intensity >= 0.0);
            assert!(spec.fog_color.iter().all(|c| c.is_finite() && *c >= 0.0));
            assert!(spec.sun_color.iter().all(|c| c.is_finite() && *c >= 0.0));
        }

        // Case-insensitive and `.umap` suffix normalization
        assert_eq!(
            catalog.for_map("levelweapons"),
            catalog.for_map("Content/Voyager/Demo/Levels/LevelWeapons.umap")
        );

        // Spot-check extracted UE values across distinct map archetypes
        let weapons = catalog.for_map("LevelWeapons");
        assert!((weapons.fog_density - 0.1).abs() < 1e-4);
        assert!((weapons.fog_height_falloff - 0.1).abs() < 1e-4);
        assert!((weapons.sun_intensity - 1.5).abs() < 1e-4);
        assert!((weapons.sky_intensity - 7.0).abs() < 1e-4);
        assert!(weapons.has_atmosphere);
        assert!(weapons.has_clouds);

        // LevelScifiHallway has a second ExponentialHeightFogComponent with bVisible=false;
        // must use the first visible component (FogDensity 0.1).
        let hallway = catalog.for_map("LevelScifiHallway");
        assert!((hallway.fog_density - 0.1).abs() < 1e-4);
        assert!(hallway.has_atmosphere);
        assert!(hallway.has_clouds);

        // LevelSurvival specifies FogInscatteringLuminance directly & 5200K warm sun
        let survival = catalog.for_map("LevelSurvival");
        assert!((survival.fog_color[0] - 0.05).abs() < 1e-4);
        assert!((survival.fog_color[1] - 0.06).abs() < 1e-4);
        assert!((survival.fog_color[2] - 0.08).abs() < 1e-4);
        assert!(survival.sun_color[0] > survival.sun_color[2]);

        // LevelTest5 has PostProcessVolume AutoExposureBias = -15.0
        let test5 = catalog.for_map("LevelTest5");
        assert!((test5.exposure_bias - (-15.0)).abs() < 1e-4);
        assert!((test5.sun_intensity - 4.0).abs() < 1e-4);
        assert!((test5.sky_intensity - 3.0).abs() < 1e-4);

        // LevelUndergroundBase explicitly sets SkyLight Intensity = 0.0 and lacks fog/clouds/atmo
        let underground = catalog.for_map("LevelUndergroundBase");
        assert_eq!(underground.sky_intensity, 0.0);
        assert_eq!(underground.fog_density, 0.0);
        assert!(!underground.has_atmosphere);
        assert!(!underground.has_clouds);

        // LevelMainMenu has mild fog and no atmosphere/clouds
        let menu = catalog.for_map("LevelMainMenu");
        assert!((menu.fog_density - 0.01256).abs() < 1e-4);
        assert!(!menu.has_atmosphere);
        assert!(!menu.has_clouds);
    }

    #[test]
    fn voyager_env_catalog_uses_sensible_defaults_when_components_absent() {
        let json = r#"{"schema":"foreplay.voyager_environment/1","maps":{"EmptyMap":{"map_name":"EmptyMap"}}}"#;
        let catalog = VoyagerEnvCatalog::from_json_str(json).expect("parse minimal JSON");
        assert_eq!(catalog.map_count(), 1);
        let spec = catalog.for_map("EmptyMap");
        assert_eq!(spec, MapEnvironmentSpec::default());
        assert_eq!(
            catalog.for_map("NonExistentMap"),
            MapEnvironmentSpec::default()
        );
    }

    #[test]
    fn scope_overlay_textures_locates_all_scope_and_crosshair_pngs_on_disk() {
        let scopes = ScopeOverlayTextures::discover();
        assert!(
            scopes.has_all_scopes(),
            "All 3 T_SniperScope* PNGs must be located on disk: {:?}",
            scopes.all_scope_paths()
        );

        let p0 = scopes.scope_path(0).expect("T_SniperScope path");
        let p1 = scopes.scope_path(1).expect("T_SniperScope2 path");
        let p2 = scopes.scope_path(2).expect("T_SniperScope3 path");
        assert!(p0.to_string_lossy().ends_with("7816_T_SniperScope.png"));
        assert!(p1.to_string_lossy().ends_with("7817_T_SniperScope2.png"));
        assert!(p2.to_string_lossy().ends_with("7818_T_SniperScope3.png"));
        for p in [p0, p1, p2] {
            let meta = std::fs::metadata(p).expect("scope PNG metadata");
            assert!(
                meta.len() > 100_000,
                "scope PNG should be non-trivial: {}",
                p.display()
            );
        }
        // Scope index >= 3 clamps safely to scope slot 2
        assert_eq!(scopes.scope_path(9), Some(p2));

        // Crosshair textures from textures_extra_manifest.json are also discovered
        assert!(
            scopes
                .crosshair_path("T_BasicCrosshair1-1")
                .is_some_and(|p| p.is_file())
        );
        assert!(
            scopes
                .crosshair_path("T_Crosshair2")
                .is_some_and(|p| p.is_file())
        );
        assert!(
            scopes
                .crosshair_path("T_HitMarker")
                .is_some_and(|p| p.is_file())
        );
    }

    #[test]
    fn scope_overlay_lazy_load_and_draw_letterbox_matte() {
        let temp_root =
            std::env::temp_dir().join(format!("voyager_env_scope_test_{}", std::process::id()));
        let extra_dir = temp_root.join("textures_extra");
        std::fs::create_dir_all(&extra_dir).expect("create temp textures_extra");

        // Write a tiny 16x9 RGBA PNG for fast unit testing of decode + lazy upload + draw
        let w = 32u32;
        let h = 18u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let dx = x as f32 - 15.5;
                let dy = y as f32 - 8.5;
                if dx * dx + dy * dy < 36.0 {
                    rgba[idx + 3] = 0; // transparent lens center
                } else {
                    rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 255]); // opaque matte
                }
            }
        }
        let png_path = extra_dir.join("7816_T_SniperScope.png");
        image::save_buffer(&png_path, &rgba, w, h, image::ColorType::Rgba8)
            .expect("save synthetic scope PNG");

        let mut scopes = ScopeOverlayTextures::from_scene_dir(&temp_root);
        assert_eq!(scopes.scope_path(0), Some(png_path.as_path()));
        assert!(
            scopes.texture(0).is_none(),
            "must remain unloaded before first UI draw"
        );

        let ctx = egui::Context::default();
        let screen_16_10 = Rect::from_min_size(pos2(0.0, 0.0), vec2(1440.0, 900.0));

        // 1. zoom_alpha <= 0.85 must NOT load or draw anything
        let mut raw_a = egui::RawInput::default();
        raw_a.screen_rect = Some(screen_16_10);
        let mut out_hidden = ctx.run_ui(raw_a, |_ui| {
            scopes.draw(&ctx, screen_16_10, 0, 0.85);
        });
        assert!(
            scopes.texture(0).is_none(),
            "zoom_alpha <= 0.85 should stay lazy"
        );
        assert!(
            out_hidden.shapes.is_empty(),
            "zoom_alpha <= 0.85 draws no shapes"
        );
        out_hidden.textures_delta.clear();

        // 2. zoom_alpha > 0.85 lazily decodes PNG -> ColorImage -> TextureHandle and draws matte + image
        let mut raw_b = egui::RawInput::default();
        raw_b.screen_rect = Some(screen_16_10);
        let mut out_shown = ctx.run_ui(raw_b, |_ui| {
            scopes.draw(&ctx, screen_16_10, 0, 0.96);
        });
        let handle = scopes
            .texture(0)
            .expect("lazy TextureHandle created on first draw");
        assert_eq!(handle.size(), [32, 18]);
        assert!(
            !out_shown.textures_delta.set.is_empty(),
            "first draw must upload texture delta to egui"
        );
        // 1440x900 with 16:9 image produces 2 letterbox black rects (top/bottom) + 1 textured mesh
        assert!(
            out_shown.shapes.len() >= 3,
            "expected letterbox matte + scope image shapes, got {}",
            out_shown.shapes.len()
        );
        out_shown.textures_delta.clear();

        // 3. Ultrawide screen (2560x1080) draws left/right black pillarbox matte + reused cached texture
        let screen_ultrawide = Rect::from_min_size(pos2(0.0, 0.0), vec2(2560.0, 1080.0));
        let mut raw_c = egui::RawInput::default();
        raw_c.screen_rect = Some(screen_ultrawide);
        let mut out_wide = ctx.run_ui(raw_c, |_ui| {
            scopes.draw(&ctx, screen_ultrawide, 0, 1.0);
        });
        assert!(
            out_wide.textures_delta.set.is_empty(),
            "cached handle reused without re-upload"
        );
        assert!(
            out_wide.shapes.len() >= 3,
            "expected pillarbox matte + scope image shapes"
        );
        out_wide.textures_delta.clear();

        // 4. Fallback path when tex == None still draws matte + reticle cleanly
        let mut raw_d = egui::RawInput::default();
        raw_d.screen_rect = Some(screen_16_10);
        let mut out_fallback = ctx.run_ui(raw_d, |_ui| {
            ScopeOverlayTextures::draw_scope_overlay(&ctx, screen_16_10, 2, 0.95, None);
        });
        assert!(
            out_fallback.shapes.len() >= 5,
            "expected matte + fallback reticle shapes"
        );
        out_fallback.textures_delta.clear();

        let _ = std::fs::remove_dir_all(&temp_root);
    }
}
