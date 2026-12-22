// SPDX-License-Identifier: MPL-2.0
//! Baseline M2 height-first MatSynth trim-sheet fixture builder.
//!
//! This is the first *baseline* fixture for the trim-sheet track: a deterministic
//! 2:1 atlas with 12 rectangular, non-overlapping regions derived from shipped
//! MatSynth presets. Every map comes from the same grown `Material`, and the
//! height map is the real `Material.height` field (metres), never roughness.
//!
//! It deliberately stops short of an authoring pipeline: there is no UV unwrap,
//! no chart packing, no gutter/mip chain, no lighting bake and no parallax. See
//! the `limitations` array written into the manifest.
//!
//! Usage:
//! ```text
//! cargo run -p foreplay-player --bin matsynth_trim_builder -- --out <dir> [--width 3072] [--height 1536]
//! ```

#![forbid(unsafe_code)]

use std::io::Cursor;
use std::path::{Path, PathBuf};

use foreplay_ir::trim_sheet::{
    TRIM_SHEET_FORMAT_VERSION, TrimSheetError, TrimSheetOrientation, TrimSheetPhysicalRect,
    TrimSheetPixelRect, TrimSheetRect, TrimSheetRegion, TrimSheetSpec,
};
use foreplay_matsynth::material::to_srgb;
use foreplay_matsynth::presets;
use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, RgbImage};
use serde::Serialize;
use sha2::{Digest, Sha256};

/// Physical width spanned by the default atlas, in metres.
pub const BASELINE_ATLAS_WIDTH_M: f32 = 4.0;
/// Physical height spanned by the default atlas, in metres.
pub const BASELINE_ATLAS_HEIGHT_M: f32 = 2.0;
/// Default atlas width in pixels (768 px/m at 4 m).
pub const DEFAULT_ATLAS_WIDTH: u32 = 3072;
/// Default atlas height in pixels (768 px/m at 2 m).
pub const DEFAULT_ATLAS_HEIGHT: u32 = 1536;
/// MatSynth checkout revision this fixture was authored against (MPL-2.0).
pub const MATSYNTH_SOURCE_REVISION: &str = "daf0bd23dbc0ae10b444f85f3fe440f231559944";

/// Stable asset id stored in the generated spec.
pub const BASELINE_ASSET_ID: &str = "trim.baseline.matsynth_12region";

/// File name of the sRGB albedo atlas (RGB8).
pub const ALBEDO_FILE: &str = "albedo_srgb.png";
/// File name of the tangent-space normal atlas (RGB8, OpenGL +Y up).
pub const NORMAL_FILE: &str = "normal_gl.png";
/// File name of the perceptual roughness atlas (L8).
pub const ROUGHNESS_FILE: &str = "roughness.png";
/// File name of the local height ambient-occlusion atlas (L8).
pub const AO_FILE: &str = "ao.png";
/// File name of the globally normalised 16-bit height atlas (L16).
pub const HEIGHT_FILE: &str = "height16.png";
/// File name of the serialized [`TrimSheetSpec`].
pub const SPEC_FILE: &str = "trim_sheet_spec.json";
/// File name of the build manifest.
pub const MANIFEST_FILE: &str = "trim_sheet_manifest.json";

/// Manifest schema identifier.
pub const MANIFEST_SCHEMA: &str = "foreplay.matsynth_trim_sheet_manifest";
/// Manifest schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Ceiling on atlas pixels accepted by this baseline builder (64 Mi pixels).
const MAX_ATLAS_PIXELS: u64 = 64 * 1024 * 1024;
/// Base for deterministic per-region seeds; the region index is added.
const REGION_SEED_BASE: u64 = 0x7472_696d_0000;

/// Top band: 2 wide strips (W/2 x H/4 each).
const TOP_BAND: [(&str, &str); 2] = [
    ("trim_top_red_plaster_weathered", "red_plaster_weathered"),
    ("trim_top_white_stucco", "white_stucco"),
];

/// Middle band: 4 strips (W/4 x H/4 each).
const MIDDLE_BAND: [(&str, &str); 4] = [
    ("trim_mid_medieval_blocks_05", "medieval_blocks_05"),
    ("trim_mid_large_sandstone_blocks", "large_sandstone_blocks"),
    ("trim_mid_old_stone_wall", "old_stone_wall"),
    ("trim_mid_sandstone_blocks_04", "sandstone_blocks_04"),
];

/// Bottom band: 6 tall cells (W/6 x H/2 each).
const BOTTOM_BAND: [(&str, &str); 6] = [
    ("trim_bottom_gravel_ground_01", "gravel_ground_01"),
    ("trim_bottom_cobblestone_01", "cobblestone_01"),
    ("trim_bottom_rock_face", "rock_face"),
    ("trim_bottom_cliff_side", "cliff_side"),
    ("trim_bottom_worn_cracked_plaster", "worn_cracked_plaster"),
    ("trim_bottom_quarry_wall", "quarry_wall"),
];

struct BandRecipes {
    columns: u32,
    height_divisor: u32,
    entries: &'static [(&'static str, &'static str)],
}

const BANDS: [BandRecipes; 3] = [
    BandRecipes {
        columns: 2,
        height_divisor: 4,
        entries: &TOP_BAND,
    },
    BandRecipes {
        columns: 4,
        height_divisor: 4,
        entries: &MIDDLE_BAND,
    },
    BandRecipes {
        columns: 6,
        height_divisor: 2,
        entries: &BOTTOM_BAND,
    },
];

/// Honest limits of the baseline fixture written into every manifest.
pub const LIMITATIONS: &[&str] = &[
    "Baseline M2 fixture only: not a completion claim, not an AAA-quality proof.",
    "Level-0 maps only: no mip chain, no normal regeneration per mip, no gutter/dilation, no seam validation.",
    "No UV unwrap, UV assignment, chart IDs, UDIM, POM, or baked shadows/object-space visibility.",
    "AO is MatSynth's local height AO (Material::ao), not mesh, sky or sun visibility.",
    "Each region is the top-left crop of a square tile grown at n = max(region_w, region_h); cropped edges are not guaranteed to wrap, so wrap_u is spec metadata rather than a measured seam guarantee.",
    "Regions are uniform texel density by construction from pixel/physical rectangles, not from an unwrapped mesh; density tests use synthetic corner triangles.",
    "height16.png is globally normalised 16-bit with the metric range recorded in the manifest; it is not a float32 metric map.",
    "Determinism is claimed for the same binary/toolchain/host; cross-platform bit equality is not claimed.",
];

/// Typed failures from the trim-sheet fixture builder.
#[derive(Debug, thiserror::Error)]
pub enum TrimBuilderError {
    #[error("invalid atlas dimensions {width}x{height}: {requirement}")]
    InvalidAtlasDimensions {
        width: u32,
        height: u32,
        requirement: &'static str,
    },
    #[error(transparent)]
    Spec(#[from] TrimSheetError),
    #[error("atlas {width}x{height} has {pixels} pixels, above the builder limit of {limit}")]
    AtlasTooLarge {
        width: u32,
        height: u32,
        pixels: u64,
        limit: u64,
    },
    #[error("region {region:?} references unknown MatSynth preset {recipe:?}")]
    UnknownRecipe { region: String, recipe: String },
    #[error("region {region:?} has an invalid pixel extent: {reason}")]
    InvalidRegionExtent { region: String, reason: String },
    #[error(
        "MatSynth returned a {actual}x{actual} material for region {region:?}; expected {expected}x{expected}"
    )]
    UnexpectedMaterialSize {
        region: String,
        expected: u32,
        actual: u32,
    },
    #[error("region {region:?} height at ({x},{y}) is not finite: {value}")]
    NonFiniteHeight {
        region: String,
        x: u32,
        y: u32,
        value: f32,
    },
    #[error(
        "the composited height field has zero or non-finite range {range_m}; cannot encode {HEIGHT_FILE}"
    )]
    DegenerateHeightRange { range_m: f64 },
    #[error("cannot build image for {role}: expected {expected} bytes, got {actual}")]
    InvalidBufferSize {
        role: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("failed to {action} {path:?}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to encode {file}: {source}")]
    Png {
        file: &'static str,
        #[source]
        source: image::ImageError,
    },
    #[error("failed to serialize {what}: {source}")]
    Json {
        what: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid command line: {0}")]
    Usage(String),
}

/// Build the default deterministic 12-region, 2:1 trim-sheet spec.
///
/// Layout, top to bottom: 2 regions of `W/2 x H/4`, 4 regions of `W/4 x H/4`,
/// then 6 regions of `W/6 x H/2`. Width must be a multiple of 12, height a
/// multiple of 4, and width must equal `2 * height`. The atlas always represents
/// 4 m x 2 m, so `target_px_per_m == width / 4.0`.
///
/// Every region has `wrap_u = true`, `wrap_v = false`, a unique stable id, a
/// unique seed and one of 12 distinct shipped MatSynth recipes. The returned
/// spec has already passed [`TrimSheetSpec::validate_full_coverage`].
pub fn default_trim_sheet_spec(
    atlas_width: u32,
    atlas_height: u32,
) -> Result<TrimSheetSpec, TrimBuilderError> {
    let invalid = |requirement: &'static str| TrimBuilderError::InvalidAtlasDimensions {
        width: atlas_width,
        height: atlas_height,
        requirement,
    };
    if atlas_width == 0 || atlas_height == 0 {
        return Err(invalid("width and height must both be positive"));
    }
    if u64::from(atlas_width) != 2 * u64::from(atlas_height) {
        return Err(invalid("width must equal 2 * height (2:1 atlas)"));
    }
    if atlas_width % 12 != 0 {
        return Err(invalid(
            "width must be divisible by 12 so the 2/4/6-column bands split exactly",
        ));
    }
    if atlas_height % 4 != 0 {
        return Err(invalid(
            "height must be divisible by 4 so the 2/4/6 band rows split exactly",
        ));
    }

    let density = atlas_width as f32 / BASELINE_ATLAS_WIDTH_M;
    let mut regions = Vec::with_capacity(12);
    let mut y_px = 0u32;
    let mut region_index = 0u64;
    for band in &BANDS {
        let region_width = atlas_width / band.columns;
        let region_height = atlas_height / band.height_divisor;
        let mut x_px = 0u32;
        for &(region_id, recipe) in band.entries {
            regions.push(TrimSheetRegion {
                id: region_id.to_owned(),
                pixel_rect: TrimSheetRect::new(x_px, y_px, region_width, region_height),
                physical_rect: TrimSheetRect::new(
                    x_px as f32 / density,
                    y_px as f32 / density,
                    region_width as f32 / density,
                    region_height as f32 / density,
                ),
                wrap_u: true,
                wrap_v: false,
                material_recipe: recipe.to_owned(),
                seed: REGION_SEED_BASE + region_index,
                cap_policy: None,
                orientation: TrimSheetOrientation::Upright,
            });
            x_px += region_width;
            region_index += 1;
        }
        y_px += region_height;
    }

    let spec = TrimSheetSpec {
        format_version: TRIM_SHEET_FORMAT_VERSION,
        asset_id: BASELINE_ASSET_ID.to_owned(),
        source_revision: Some(MATSYNTH_SOURCE_REVISION.to_owned()),
        pixel_width: atlas_width,
        pixel_height: atlas_height,
        physical_width_m: BASELINE_ATLAS_WIDTH_M,
        physical_height_m: BASELINE_ATLAS_HEIGHT_M,
        target_px_per_m: Some(density),
        udim: None,
        regions,
    };
    spec.validate_full_coverage()?;
    Ok(spec)
}

/// Linear-light albedo channel to an sRGB-encoded byte.
fn unit_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Unit normal channel to an 8-bit UNORM byte (OpenGL +Y up, +Z out).
fn normal_u8(value: f32) -> u8 {
    ((value.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0 + 0.5) as u8
}

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn io_error(action: &'static str, path: &Path, source: std::io::Error) -> TrimBuilderError {
    TrimBuilderError::Io {
        action,
        path: path.to_path_buf(),
        source,
    }
}

fn encode_png(image: DynamicImage, file: &'static str) -> Result<Vec<u8>, TrimBuilderError> {
    let mut bytes = Vec::new();
    image
        .write_to(Cursor::new(&mut bytes), ImageFormat::Png)
        .map_err(|source| TrimBuilderError::Png { file, source })?;
    Ok(bytes)
}

fn rgb_image(
    role: &'static str,
    width: u32,
    height: u32,
    bytes: Vec<u8>,
) -> Result<RgbImage, TrimBuilderError> {
    let actual = bytes.len();
    let expected = width as usize * height as usize * 3;
    RgbImage::from_raw(width, height, bytes).ok_or(TrimBuilderError::InvalidBufferSize {
        role,
        expected,
        actual,
    })
}

fn gray8_image(
    role: &'static str,
    width: u32,
    height: u32,
    bytes: Vec<u8>,
) -> Result<ImageBuffer<Luma<u8>, Vec<u8>>, TrimBuilderError> {
    let actual = bytes.len();
    let expected = width as usize * height as usize;
    ImageBuffer::from_raw(width, height, bytes).ok_or(TrimBuilderError::InvalidBufferSize {
        role,
        expected,
        actual,
    })
}

fn gray16_image(
    role: &'static str,
    width: u32,
    height: u32,
    values: Vec<u16>,
) -> Result<ImageBuffer<Luma<u16>, Vec<u16>>, TrimBuilderError> {
    let actual = values.len();
    let expected = width as usize * height as usize;
    ImageBuffer::from_raw(width, height, values).ok_or(TrimBuilderError::InvalidBufferSize {
        role,
        expected,
        actual,
    })
}

/// One serialized artifact entry (a PNG atlas map or the spec JSON).
#[derive(Debug, Clone, Serialize)]
pub struct ArtifactRecord {
    pub role: &'static str,
    pub file: &'static str,
    pub bytes: u64,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pixel_format: Option<&'static str>,
}

/// Manifest description of one channel.
#[derive(Debug, Clone, Serialize)]
pub struct ChannelInfo {
    pub role: &'static str,
    pub file: &'static str,
    pub encoding: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub convention: Option<&'static str>,
    pub source: &'static str,
}

/// Identifier and command metadata for the builder.
#[derive(Debug, Clone, Serialize)]
pub struct BuilderInfo {
    pub name: &'static str,
    pub crate_version: &'static str,
    pub matsynth_source_revision: &'static str,
    pub command: String,
}

/// Atlas dimensions, density and coverage.
#[derive(Debug, Clone, Serialize)]
pub struct AtlasInfo {
    pub width: u32,
    pub height: u32,
    pub physical_width_m: f32,
    pub physical_height_m: f32,
    pub px_per_m: f32,
    pub target_px_per_m: Option<f32>,
    pub covered_pixels: u64,
    pub uncovered_pixels: u64,
}

/// Global height range and decode information for the normalised 16-bit map.
#[derive(Debug, Clone, Serialize)]
pub struct HeightInfo {
    pub file: &'static str,
    pub encoding: &'static str,
    pub min_m: f64,
    pub max_m: f64,
    pub range_m: f64,
    pub mean_m: f64,
    pub std_m: f64,
    pub quantization_step_m: f64,
    pub decode: &'static str,
}

/// Per-region height/source statistics.
#[derive(Debug, Clone, Serialize)]
pub struct RegionStats {
    pub id: String,
    pub recipe: String,
    pub seed: u64,
    pub pixel_rect: TrimSheetPixelRect,
    pub physical_rect: TrimSheetPhysicalRect,
    pub source_side_px: u32,
    pub source_size_m: f32,
    pub height_min_m: f64,
    pub height_max_m: f64,
    pub height_mean_m: f64,
    pub height_std_m: f64,
    pub albedo_mean_linear: [f64; 3],
    pub roughness_mean: f64,
    pub ao_mean: f64,
}

/// Deterministic manifest written next to the atlas maps.
#[derive(Debug, Clone, Serialize)]
pub struct TrimSheetManifest {
    pub schema: &'static str,
    pub schema_version: u32,
    pub asset_id: String,
    pub builder: BuilderInfo,
    pub atlas: AtlasInfo,
    pub height: HeightInfo,
    pub channels: Vec<ChannelInfo>,
    pub region_count: usize,
    pub regions: Vec<RegionStats>,
    pub artifacts: Vec<ArtifactRecord>,
    pub limitations: &'static [&'static str],
}

fn artifact_record(
    role: &'static str,
    file: &'static str,
    bytes: &[u8],
    width: Option<u32>,
    height: Option<u32>,
    pixel_format: Option<&'static str>,
) -> ArtifactRecord {
    ArtifactRecord {
        role,
        file,
        bytes: bytes.len() as u64,
        sha256: sha256_hex(bytes),
        width,
        height,
        pixel_format,
    }
}

fn channel_table() -> Vec<ChannelInfo> {
    vec![
        ChannelInfo {
            role: "albedo",
            file: ALBEDO_FILE,
            encoding: "rgb8_srgb",
            convention: None,
            source: "MatSynth Material.albedo (linear) encoded with foreplay_matsynth::material::to_srgb",
        },
        ChannelInfo {
            role: "normal",
            file: NORMAL_FILE,
            encoding: "rgb8_unorm",
            convention: Some(
                "tangent space, OpenGL +Y up and +Z out; decode n = rgb/255*2 - 1, renormalise",
            ),
            source: "MatSynth Material.normals() central differences of Material.height in metres",
        },
        ChannelInfo {
            role: "roughness",
            file: ROUGHNESS_FILE,
            encoding: "gray8_unorm",
            convention: None,
            source: "MatSynth Material.rough (perceptual roughness), encoded 0..1",
        },
        ChannelInfo {
            role: "ao",
            file: AO_FILE,
            encoding: "gray8_unorm",
            convention: None,
            source: "MatSynth Material.ao(), local height AO over 8 directions and 3 radii",
        },
        ChannelInfo {
            role: "height",
            file: HEIGHT_FILE,
            encoding: "gray16_unorm_normalized",
            convention: Some(
                "decode height_m = min_m + (u16_code / 65535) * range_m using the height block below",
            ),
            source: "MatSynth Material.height (metres, f32) cropped per region; global min/max normalisation",
        },
    ]
}

/// Build the atlas for `spec`, write every artifact plus the manifest into
/// `out_dir`, and return the manifest.
///
/// All validation and recipe lookup happens before any output directory is
/// created. Every map is produced from the same grown `Material` per region:
/// albedo and roughness from that material's fields, normals and AO from its
/// height, and the 16-bit height from `Material.height` in metres.
pub fn build_trim_sheet(
    spec: &TrimSheetSpec,
    out_dir: &Path,
    build_command: &str,
) -> Result<TrimSheetManifest, TrimBuilderError> {
    spec.validate_full_coverage()?;

    let width_u32 = spec.pixel_width;
    let height_u32 = spec.pixel_height;
    let pixel_total = u64::from(width_u32) * u64::from(height_u32);
    if pixel_total > MAX_ATLAS_PIXELS {
        return Err(TrimBuilderError::AtlasTooLarge {
            width: width_u32,
            height: height_u32,
            pixels: pixel_total,
            limit: MAX_ATLAS_PIXELS,
        });
    }

    // Resolve every recipe before growing anything or touching the output dir.
    let mut resolved_presets = Vec::with_capacity(spec.regions.len());
    for region in &spec.regions {
        let preset = presets::get(&region.material_recipe).ok_or_else(|| {
            TrimBuilderError::UnknownRecipe {
                region: region.id.clone(),
                recipe: region.material_recipe.clone(),
            }
        })?;
        resolved_presets.push(preset);
    }

    let width = width_u32 as usize;
    let pixel_count = pixel_total as usize;
    let density_px_per_m = width_u32 as f32 / spec.physical_width_m;

    let mut albedo_bytes = vec![0u8; pixel_count * 3];
    let mut normal_bytes = vec![0u8; pixel_count * 3];
    let mut roughness_bytes = vec![0u8; pixel_count];
    let mut ao_bytes = vec![0u8; pixel_count];
    let mut height_m = vec![0f32; pixel_count];
    let mut region_stats = Vec::with_capacity(spec.regions.len());
    let mut total_height_sum = 0f64;
    let mut total_height_sum_sq = 0f64;

    for (region, mut preset) in spec.regions.iter().zip(resolved_presets.into_iter()) {
        let crop_width = region.pixel_rect.width as usize;
        let crop_height = region.pixel_rect.height as usize;
        let side_u32 = region.pixel_rect.width.max(region.pixel_rect.height);
        if crop_width == 0 || crop_height == 0 || side_u32 == 0 {
            return Err(TrimBuilderError::InvalidRegionExtent {
                region: region.id.clone(),
                reason: "pixel rectangle has zero width or height".to_owned(),
            });
        }
        let side = side_u32 as usize;
        let size_m = side as f32 / density_px_per_m;

        // The region seed and tile extent are part of the recipe input, not
        // incidental preset defaults.
        *preset.seed() = region.seed;
        *preset.size_m() = size_m;
        let material = preset.grow(side);
        if material.n != side {
            return Err(TrimBuilderError::UnexpectedMaterialSize {
                region: region.id.clone(),
                expected: side_u32,
                actual: material.n as u32,
            });
        }

        // Derived from the same corrected Material.height state.
        let normals = material.normals();
        let ao = material.ao();

        let mut height_min = f32::INFINITY;
        let mut height_max = f32::NEG_INFINITY;
        let mut height_sum = 0f64;
        let mut height_sum_sq = 0f64;
        let mut albedo_sum = [0f64; 3];
        let mut roughness_sum = 0f64;
        let mut ao_sum = 0f64;

        let origin_x = region.pixel_rect.x as usize;
        let origin_y = region.pixel_rect.y as usize;
        for y in 0..crop_height {
            let source_row = y * side;
            let dest_row = (origin_y + y) * width + origin_x;
            for x in 0..crop_width {
                let source_index = source_row + x;
                let dest_index = dest_row + x;

                let color = material.albedo[source_index];
                for channel in 0..3 {
                    albedo_bytes[dest_index * 3 + channel] = unit_u8(to_srgb(color[channel]));
                    albedo_sum[channel] += f64::from(color[channel]);
                }

                let normal = normals[source_index];
                for channel in 0..3 {
                    normal_bytes[dest_index * 3 + channel] = normal_u8(normal[channel]);
                }

                let roughness = material.rough.d[source_index];
                roughness_bytes[dest_index] = unit_u8(roughness);
                roughness_sum += f64::from(roughness);

                let occlusion = ao.d[source_index];
                ao_bytes[dest_index] = unit_u8(occlusion);
                ao_sum += f64::from(occlusion);

                // Height lineage: Material.height in metres. Never roughness.
                let metres = material.height.d[source_index];
                if !metres.is_finite() {
                    return Err(TrimBuilderError::NonFiniteHeight {
                        region: region.id.clone(),
                        x: region.pixel_rect.x + x as u32,
                        y: region.pixel_rect.y + y as u32,
                        value: metres,
                    });
                }
                height_m[dest_index] = metres;
                height_min = height_min.min(metres);
                height_max = height_max.max(metres);
                let metres64 = f64::from(metres);
                height_sum += metres64;
                height_sum_sq += metres64 * metres64;
            }
        }

        let count = (crop_width * crop_height) as f64;
        let height_mean = height_sum / count;
        let height_std = (height_sum_sq / count - height_mean * height_mean)
            .max(0.0)
            .sqrt();
        total_height_sum += height_sum;
        total_height_sum_sq += height_sum_sq;
        region_stats.push(RegionStats {
            id: region.id.clone(),
            recipe: region.material_recipe.clone(),
            seed: region.seed,
            pixel_rect: region.pixel_rect,
            physical_rect: region.physical_rect,
            source_side_px: side_u32,
            source_size_m: size_m,
            height_min_m: f64::from(height_min),
            height_max_m: f64::from(height_max),
            height_mean_m: height_mean,
            height_std_m: height_std,
            albedo_mean_linear: [
                albedo_sum[0] / count,
                albedo_sum[1] / count,
                albedo_sum[2] / count,
            ],
            roughness_mean: roughness_sum / count,
            ao_mean: ao_sum / count,
        });
    }

    let mut height_min = f32::INFINITY;
    let mut height_max = f32::NEG_INFINITY;
    for &metres in &height_m {
        height_min = height_min.min(metres);
        height_max = height_max.max(metres);
    }
    let height_min_m = f64::from(height_min);
    let height_max_m = f64::from(height_max);
    let height_range_m = height_max_m - height_min_m;
    if !height_range_m.is_finite() || height_range_m <= 0.0 {
        return Err(TrimBuilderError::DegenerateHeightRange {
            range_m: height_range_m,
        });
    }
    let height_mean = total_height_sum / pixel_count as f64;
    let height_std = (total_height_sum_sq / pixel_count as f64 - height_mean * height_mean)
        .max(0.0)
        .sqrt();

    let height16: Vec<u16> = height_m
        .iter()
        .map(|&metres| {
            let normalized = ((f64::from(metres) - height_min_m) / height_range_m).clamp(0.0, 1.0);
            (normalized * 65535.0 + 0.5) as u16
        })
        .collect();
    drop(height_m);

    let albedo_image = rgb_image("albedo_srgb", width_u32, height_u32, albedo_bytes)?;
    let normal_image = rgb_image("normal_gl", width_u32, height_u32, normal_bytes)?;
    let roughness_image = gray8_image("roughness", width_u32, height_u32, roughness_bytes)?;
    let ao_image = gray8_image("ao", width_u32, height_u32, ao_bytes)?;
    let height_image = gray16_image("height16", width_u32, height_u32, height16)?;

    let albedo_png = encode_png(DynamicImage::ImageRgb8(albedo_image), ALBEDO_FILE)?;
    let normal_png = encode_png(DynamicImage::ImageRgb8(normal_image), NORMAL_FILE)?;
    let roughness_png = encode_png(DynamicImage::ImageLuma8(roughness_image), ROUGHNESS_FILE)?;
    let ao_png = encode_png(DynamicImage::ImageLuma8(ao_image), AO_FILE)?;
    let height_png = encode_png(DynamicImage::ImageLuma16(height_image), HEIGHT_FILE)?;

    let mut spec_json =
        serde_json::to_vec_pretty(spec).map_err(|source| TrimBuilderError::Json {
            what: "trim sheet spec",
            source,
        })?;
    spec_json.push(b'\n');

    let artifacts = vec![
        artifact_record(
            "albedo_srgb",
            ALBEDO_FILE,
            &albedo_png,
            Some(width_u32),
            Some(height_u32),
            Some("rgb8_srgb"),
        ),
        artifact_record(
            "normal_gl",
            NORMAL_FILE,
            &normal_png,
            Some(width_u32),
            Some(height_u32),
            Some("rgb8_unorm"),
        ),
        artifact_record(
            "roughness",
            ROUGHNESS_FILE,
            &roughness_png,
            Some(width_u32),
            Some(height_u32),
            Some("gray8_unorm"),
        ),
        artifact_record(
            "ao",
            AO_FILE,
            &ao_png,
            Some(width_u32),
            Some(height_u32),
            Some("gray8_unorm"),
        ),
        artifact_record(
            "height16",
            HEIGHT_FILE,
            &height_png,
            Some(width_u32),
            Some(height_u32),
            Some("gray16_unorm_normalized"),
        ),
        artifact_record("spec", SPEC_FILE, &spec_json, None, None, Some("json")),
    ];

    let coverage = spec.coverage();
    let manifest = TrimSheetManifest {
        schema: MANIFEST_SCHEMA,
        schema_version: MANIFEST_SCHEMA_VERSION,
        asset_id: spec.asset_id.clone(),
        builder: BuilderInfo {
            name: "matsynth_trim_builder",
            crate_version: env!("CARGO_PKG_VERSION"),
            matsynth_source_revision: MATSYNTH_SOURCE_REVISION,
            command: build_command.to_owned(),
        },
        atlas: AtlasInfo {
            width: width_u32,
            height: height_u32,
            physical_width_m: spec.physical_width_m,
            physical_height_m: spec.physical_height_m,
            px_per_m: density_px_per_m,
            target_px_per_m: spec.target_px_per_m,
            covered_pixels: coverage.covered_pixels,
            uncovered_pixels: coverage.uncovered_pixels,
        },
        height: HeightInfo {
            file: HEIGHT_FILE,
            encoding: "u16_linear_normalized",
            min_m: height_min_m,
            max_m: height_max_m,
            range_m: height_range_m,
            mean_m: height_mean,
            std_m: height_std,
            quantization_step_m: height_range_m / 65535.0,
            decode: "height_m = min_m + (u16_code / 65535) * range_m",
        },
        channels: channel_table(),
        region_count: spec.regions.len(),
        regions: region_stats,
        artifacts,
        limitations: LIMITATIONS,
    };

    let mut manifest_json =
        serde_json::to_vec_pretty(&manifest).map_err(|source| TrimBuilderError::Json {
            what: "trim sheet manifest",
            source,
        })?;
    manifest_json.push(b'\n');

    std::fs::create_dir_all(out_dir)
        .map_err(|source| io_error("create output directory", out_dir, source))?;
    let files: [(&'static str, &[u8]); 6] = [
        (ALBEDO_FILE, &albedo_png),
        (NORMAL_FILE, &normal_png),
        (ROUGHNESS_FILE, &roughness_png),
        (AO_FILE, &ao_png),
        (HEIGHT_FILE, &height_png),
        (SPEC_FILE, &spec_json),
    ];
    for (file, bytes) in files {
        let path = out_dir.join(file);
        std::fs::write(&path, bytes).map_err(|source| io_error("write", &path, source))?;
    }
    let manifest_path = out_dir.join(MANIFEST_FILE);
    std::fs::write(&manifest_path, &manifest_json)
        .map_err(|source| io_error("write", &manifest_path, source))?;

    Ok(manifest)
}

const USAGE: &str = concat!(
    "matsynth_trim_builder - baseline height-first MatSynth trim-sheet fixture\n",
    "\n",
    "USAGE:\n",
    "    cargo run -p foreplay-player --bin matsynth_trim_builder -- --out <dir> [--width 3072] [--height 1536]\n",
    "\n",
    "OPTIONS:\n",
    "    --out <dir>     Output directory, created if missing (required)\n",
    "    --width <px>    Atlas width in pixels (default 3072; multiple of 12)\n",
    "    --height <px>   Atlas height in pixels (default 1536; multiple of 4)\n",
    "    -h, --help      Print this help\n",
    "\n",
    "The 12-region sheet spans 4 m x 2 m and requires width = 2 * height.\n",
    "Outputs: albedo_srgb.png, normal_gl.png, roughness.png, ao.png, height16.png,\n",
    "         trim_sheet_spec.json, trim_sheet_manifest.json\n",
);

#[derive(Debug)]
enum CliAction {
    Help,
    Build(CliArguments),
}

#[derive(Debug)]
struct CliArguments {
    out_dir: PathBuf,
    width: u32,
    height: u32,
}

fn parse_dimension(
    args: &[String],
    index: &mut usize,
    flag: &str,
) -> Result<u32, TrimBuilderError> {
    *index += 1;
    let value = args.get(*index).ok_or_else(|| {
        TrimBuilderError::Usage(format!("{flag} requires an unsigned integer value"))
    })?;
    value.parse::<u32>().map_err(|_| {
        TrimBuilderError::Usage(format!("{flag} value {value:?} is not an unsigned integer"))
    })
}

fn parse_cli(args: &[String]) -> Result<CliAction, TrimBuilderError> {
    let mut out_dir: Option<PathBuf> = None;
    let mut width = DEFAULT_ATLAS_WIDTH;
    let mut height = DEFAULT_ATLAS_HEIGHT;
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "-h" | "--help" => return Ok(CliAction::Help),
            "--out" => {
                if out_dir.is_some() {
                    return Err(TrimBuilderError::Usage(
                        "--out was provided more than once".to_owned(),
                    ));
                }
                index += 1;
                let value = args.get(index).ok_or_else(|| {
                    TrimBuilderError::Usage("--out requires a directory path".to_owned())
                })?;
                if value.is_empty() {
                    return Err(TrimBuilderError::Usage(
                        "--out requires a non-empty directory path".to_owned(),
                    ));
                }
                out_dir = Some(PathBuf::from(value));
            }
            "--width" => width = parse_dimension(args, &mut index, "--width")?,
            "--height" => height = parse_dimension(args, &mut index, "--height")?,
            other => {
                return Err(TrimBuilderError::Usage(format!(
                    "unknown argument {other:?}"
                )));
            }
        }
        index += 1;
    }
    let out_dir =
        out_dir.ok_or_else(|| TrimBuilderError::Usage("--out <dir> is required".to_owned()))?;
    Ok(CliAction::Build(CliArguments {
        out_dir,
        width,
        height,
    }))
}

fn render_command(args: &[String]) -> String {
    let mut rendered = String::new();
    for (index, arg) in args.iter().enumerate() {
        if index > 0 {
            rendered.push(' ');
        }
        let needs_quotes = arg.is_empty()
            || arg
                .chars()
                .any(|ch| ch.is_whitespace() || matches!(ch, '"' | '\'' | '\\' | '$' | '`'));
        if needs_quotes {
            rendered.push('"');
            for ch in arg.chars() {
                if matches!(ch, '"' | '\\' | '$' | '`') {
                    rendered.push('\\');
                }
                rendered.push(ch);
            }
            rendered.push('"');
        } else {
            rendered.push_str(arg);
        }
    }
    rendered
}

fn run() -> Result<(), TrimBuilderError> {
    let argv: Vec<String> = std::env::args().collect();
    let action = parse_cli(argv.get(1..).unwrap_or(&[]))?;
    match action {
        CliAction::Help => {
            print!("{USAGE}");
            Ok(())
        }
        CliAction::Build(cli) => {
            let spec = default_trim_sheet_spec(cli.width, cli.height)?;
            let manifest = build_trim_sheet(&spec, &cli.out_dir, &render_command(&argv))?;
            println!(
                "wrote {} regions at {}x{} px ({:.3} px/m) to {}",
                manifest.region_count,
                manifest.atlas.width,
                manifest.atlas.height,
                manifest.atlas.px_per_m,
                cli.out_dir.display()
            );
            println!(
                "height range {:.6} .. {:.6} m (mean {:.6} m)",
                manifest.height.min_m, manifest.height.max_m, manifest.height.mean_m
            );
            for artifact in &manifest.artifacts {
                println!(
                    "  {:<20} {:>10} bytes  sha256 {}",
                    artifact.file, artifact.bytes, artifact.sha256
                );
            }
            println!("  {MANIFEST_FILE:<20} (manifest)");
            Ok(())
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_builder: {error}");
        if matches!(&error, TrimBuilderError::Usage(_)) {
            eprintln!("\n{USAGE}");
        }
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::trim_sheet::{TexelDensityContract, TexelDensityTriangle};
    use image::GenericImageView;
    use std::collections::BTreeSet;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    const SMALL_COMMAND: &str = "test-build --width 768 --height 384";

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let serial = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "foreplay-matsynth-trim-builder-{}-{label}-{serial}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean previous temp dir");
        }
        dir
    }

    fn small_spec() -> TrimSheetSpec {
        default_trim_sheet_spec(768, 384).expect("768x384 is a valid baseline atlas")
    }

    static SMALL_FIXTURE: OnceLock<(PathBuf, TrimSheetManifest)> = OnceLock::new();

    fn small_fixture() -> &'static (PathBuf, TrimSheetManifest) {
        SMALL_FIXTURE.get_or_init(|| {
            let dir = temp_dir("small");
            let manifest = build_trim_sheet(&small_spec(), &dir, SMALL_COMMAND)
                .expect("baseline small fixture builds");
            (dir, manifest)
        })
    }

    #[test]
    fn default_spec_validates_covers_atlas_and_has_twelve_regions() {
        for (width, height) in [(3072, 1536), (768, 384)] {
            let spec = default_trim_sheet_spec(width, height)
                .unwrap_or_else(|error| panic!("{width}x{height}: {error}"));
            spec.validate().expect("spec validates");
            spec.validate_full_coverage().expect("full coverage");
            assert_eq!(spec.regions.len(), 12);
            assert_eq!(spec.pixel_width, width);
            assert_eq!(spec.pixel_height, height);
            assert_eq!(spec.physical_width_m, 4.0);
            assert_eq!(spec.physical_height_m, 2.0);

            let target = spec.target_px_per_m.expect("target density present");
            assert!((target - width as f32 / 4.0).abs() <= 1e-4);
            assert!((target - height as f32 / 2.0).abs() <= 1e-4);

            let coverage = spec.coverage();
            assert_eq!(coverage.covered_pixels, coverage.atlas_pixels);
            assert_eq!(coverage.uncovered_pixels, 0);
            assert_eq!(coverage.uncovered_fraction, 0.0);
            assert!(coverage.uncovered_rects.is_empty());

            let mut ids = BTreeSet::new();
            let mut seeds = BTreeSet::new();
            let mut recipes = BTreeSet::new();
            let mut band_counts = std::collections::BTreeMap::<u32, usize>::new();
            for region in &spec.regions {
                assert!(region.wrap_u);
                assert!(!region.wrap_v);
                assert!(ids.insert(region.id.as_str()), "duplicate id {}", region.id);
                assert!(seeds.insert(region.seed), "duplicate seed {}", region.seed);
                assert!(
                    recipes.insert(region.material_recipe.as_str()),
                    "duplicate recipe {}",
                    region.material_recipe
                );
                assert!(
                    presets::get(&region.material_recipe).is_some(),
                    "missing MatSynth preset {}",
                    region.material_recipe
                );
                let pixel = region.pixel_rect;
                let physical = region.physical_rect;
                let density = width as f32 / 4.0;
                assert!((pixel.x as f32 / density - physical.x).abs() <= 1e-5);
                assert!((pixel.y as f32 / density - physical.y).abs() <= 1e-5);
                assert!((pixel.width as f32 / density - physical.width).abs() <= 1e-5);
                assert!((pixel.height as f32 / density - physical.height).abs() <= 1e-5);
                *band_counts.entry(pixel.y).or_insert(0) += 1;
            }
            assert_eq!(ids.len(), 12);
            assert_eq!(seeds.len(), 12);
            assert_eq!(recipes.len(), 12);
            assert_eq!(band_counts.len(), 3, "three bands");
            assert_eq!(
                band_counts.values().copied().collect::<Vec<_>>(),
                vec![2, 4, 6]
            );
        }
    }

    #[test]
    fn default_spec_rejects_dimensions_that_do_not_split_exactly() {
        for (width, height) in [(0, 0), (1024, 512), (768, 400), (768, 383), (3072, 1535)] {
            let error = default_trim_sheet_spec(width, height)
                .expect_err("invalid dimensions must be rejected");
            assert!(
                matches!(error, TrimBuilderError::InvalidAtlasDimensions { .. }),
                "{width}x{height}: {error}"
            );
        }
    }

    fn corner_triangles(spec: &TrimSheetSpec) -> Vec<TexelDensityTriangle> {
        let mut triangles = Vec::with_capacity(spec.regions.len() * 2);
        for region in &spec.regions {
            let x0 = region.physical_rect.x;
            let y0 = region.physical_rect.y;
            let x1 = x0 + region.physical_rect.width;
            let y1 = y0 + region.physical_rect.height;
            let u0 = region.pixel_rect.x as f32 / spec.pixel_width as f32;
            let v0 = region.pixel_rect.y as f32 / spec.pixel_height as f32;
            let u1 =
                (region.pixel_rect.x + region.pixel_rect.width) as f32 / spec.pixel_width as f32;
            let v1 =
                (region.pixel_rect.y + region.pixel_rect.height) as f32 / spec.pixel_height as f32;
            let world_0 = [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0]];
            let world_1 = [[x0, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]];
            let uv_0 = [[u0, v0], [u1, v0], [u1, v1]];
            let uv_1 = [[u0, v0], [u1, v1], [u0, v1]];
            triangles.push(TexelDensityTriangle {
                world: world_0,
                uv: uv_0,
            });
            triangles.push(TexelDensityTriangle {
                world: world_1,
                uv: uv_1,
            });
        }
        triangles
    }

    #[test]
    fn twelve_uv_normalised_corner_triangles_hit_the_target_density() {
        let spec = small_spec();
        let triangles = corner_triangles(&spec);
        assert_eq!(triangles.len(), 24);
        let target = spec.target_px_per_m.expect("target");

        let summary = spec
            .summarize_texel_density(&triangles)
            .expect("density summarises");
        assert_eq!(summary.triangle_count, 24);
        for value in [
            summary.min_px_per_m,
            summary.p05_px_per_m,
            summary.median_px_per_m,
            summary.p95_px_per_m,
            summary.max_px_per_m,
        ] {
            assert!(
                (value - target).abs() <= target * 0.001,
                "{value} vs target {target}"
            );
        }
        assert!(summary.max_anisotropy <= 1.001);

        let contract = TexelDensityContract::new(target);
        let validation = spec
            .validate_texel_density(&triangles, &contract)
            .expect("density contract evaluates");
        assert!(validation.passed);
        assert_eq!(validation.compliant_triangles, 24);
        assert!(validation.exceptions.is_empty());

        // Also exercise the raw pixel-UV entry point directly.
        for triangle in &triangles {
            let uv_px = triangle.uv.map(|point| {
                [
                    point[0] * spec.pixel_width as f32,
                    point[1] * spec.pixel_height as f32,
                ]
            });
            let density =
                foreplay_ir::trim_sheet::triangle_texel_density_px_per_m(triangle.world, uv_px)
                    .expect("raw density");
            assert!((density.px_per_m - target).abs() <= target * 0.001);
            assert!(density.anisotropy <= 1.001);
        }
    }

    #[test]
    fn small_fixture_writes_all_maps_and_a_twelve_region_manifest() {
        let (dir, manifest) = small_fixture();
        assert_eq!(manifest.region_count, 12);
        assert_eq!(manifest.regions.len(), 12);
        assert_eq!(manifest.atlas.width, 768);
        assert_eq!(manifest.atlas.height, 384);
        assert_eq!(manifest.atlas.uncovered_pixels, 0);
        assert_eq!(manifest.artifacts.len(), 6);

        let spec_bytes = std::fs::read(dir.join(SPEC_FILE)).expect("spec file");
        let spec_from_file: TrimSheetSpec =
            serde_json::from_slice(&spec_bytes).expect("spec is valid JSON");
        assert_eq!(spec_from_file, small_spec());
        spec_from_file
            .validate_full_coverage()
            .expect("spec validates");

        let manifest_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).expect("manifest"))
                .expect("manifest is valid JSON");
        assert_eq!(manifest_json["schema"], MANIFEST_SCHEMA);
        assert_eq!(manifest_json["region_count"], 12);
        assert_eq!(
            manifest_json["regions"].as_array().expect("regions").len(),
            12
        );
        assert_eq!(
            manifest_json["artifacts"]
                .as_array()
                .expect("artifacts")
                .len(),
            6
        );
        let min_m = manifest_json["height"]["min_m"].as_f64().expect("min_m");
        let max_m = manifest_json["height"]["max_m"].as_f64().expect("max_m");
        let range_m = manifest_json["height"]["range_m"].as_f64().expect("range");
        assert!(min_m.is_finite() && max_m.is_finite());
        assert!(max_m > min_m, "height range must be nonzero");
        assert!((range_m - (max_m - min_m)).abs() <= 1e-9);
        assert_eq!(manifest.height.min_m, min_m);
        assert_eq!(manifest.height.max_m, max_m);

        // Every listed artifact exists, has the recorded size and hash, and the
        // hashes on disk match the in-memory manifest.
        for artifact in &manifest.artifacts {
            let bytes = std::fs::read(dir.join(artifact.file)).expect("artifact exists");
            assert_eq!(bytes.len() as u64, artifact.bytes, "{}", artifact.file);
            assert_eq!(sha256_hex(&bytes), artifact.sha256, "{}", artifact.file);
            let json_artifact = manifest_json["artifacts"]
                .as_array()
                .expect("artifacts")
                .iter()
                .find(|entry| entry["file"] == artifact.file)
                .expect("artifact listed in manifest JSON");
            assert_eq!(json_artifact["sha256"], artifact.sha256);
        }

        let albedo = image::open(dir.join(ALBEDO_FILE)).expect("albedo png");
        assert_eq!(albedo.dimensions(), (768, 384));
        assert!(albedo.as_rgb8().is_some());
        let normal = image::open(dir.join(NORMAL_FILE)).expect("normal png");
        assert_eq!(normal.dimensions(), (768, 384));
        assert!(normal.as_rgb8().is_some());
        let roughness = image::open(dir.join(ROUGHNESS_FILE)).expect("roughness png");
        assert_eq!(roughness.dimensions(), (768, 384));
        assert!(roughness.as_luma8().is_some());
        let ao = image::open(dir.join(AO_FILE)).expect("ao png");
        assert_eq!(ao.dimensions(), (768, 384));
        assert!(ao.as_luma8().is_some());
        let height = image::open(dir.join(HEIGHT_FILE)).expect("height png");
        assert_eq!(height.dimensions(), (768, 384));
        assert!(height.as_luma16().is_some(), "height must stay 16-bit");

        assert!(
            manifest.regions.iter().any(
                |region| region.height_std_m > 0.0 && region.height_max_m > region.height_min_m
            ),
            "at least one region must have non-constant height"
        );
        assert!(
            manifest
                .regions
                .iter()
                .all(|region| region.height_min_m.is_finite()
                    && region.height_max_m.is_finite()
                    && region.height_std_m.is_finite())
        );
        let codes = height.as_luma16().expect("16-bit luma").as_raw();
        let code_min = codes.iter().copied().min().expect("non-empty height map");
        let code_max = codes.iter().copied().max().expect("non-empty height map");
        assert!(code_max > code_min, "height16 must vary");
    }

    #[test]
    fn small_fixture_build_is_byte_deterministic() {
        let (first_dir, _) = small_fixture();
        let second_dir = temp_dir("small-repeat");
        build_trim_sheet(&small_spec(), &second_dir, SMALL_COMMAND).expect("repeat build succeeds");
        for file in [
            ALBEDO_FILE,
            NORMAL_FILE,
            ROUGHNESS_FILE,
            AO_FILE,
            HEIGHT_FILE,
            SPEC_FILE,
            MANIFEST_FILE,
        ] {
            let first = std::fs::read(first_dir.join(file)).expect("first build artifact");
            let second = std::fs::read(second_dir.join(file)).expect("second build artifact");
            assert_eq!(
                sha256_hex(&first),
                sha256_hex(&second),
                "{file} differs between identical builds"
            );
        }
        let _ = std::fs::remove_dir_all(&second_dir);
    }

    #[test]
    fn height16_decodes_to_the_grown_material_height_in_metres() {
        let (dir, manifest) = small_fixture();
        let spec = small_spec();
        let region = &spec.regions[0];
        let side = region.pixel_rect.width.max(region.pixel_rect.height) as usize;
        let density = spec.pixel_width as f32 / spec.physical_width_m;

        // Regrow just the first region from the recipe input declared by the
        // spec. The decoded atlas height must equal Material.height in metres
        // (within one 16-bit quantisation step), which also rules out any
        // roughness-derived substitute.
        let mut preset = presets::get(&region.material_recipe).expect("first region preset");
        *preset.seed() = region.seed;
        *preset.size_m() = side as f32 / density;
        let material = preset.grow(side);

        let height = image::open(dir.join(HEIGHT_FILE)).expect("height png");
        let height = height.as_luma16().expect("16-bit height");
        let atlas_width = spec.pixel_width as usize;
        let step = manifest.height.range_m / 65535.0;
        let origin_x = region.pixel_rect.x as usize;
        let origin_y = region.pixel_rect.y as usize;
        for y in 0..region.pixel_rect.height as usize {
            for x in 0..region.pixel_rect.width as usize {
                let code = height.as_raw()[(origin_y + y) * atlas_width + origin_x + x];
                let decoded =
                    manifest.height.min_m + f64::from(code) / 65535.0 * manifest.height.range_m;
                let expected = f64::from(material.height.d[y * side + x]);
                assert!(
                    (decoded - expected).abs() <= step + 1e-12,
                    "height mismatch at ({x},{y}): decoded {decoded} m vs Material.height {expected} m"
                );
            }
        }
    }

    #[test]
    fn unknown_recipe_and_invalid_spec_are_typed_errors_without_output() {
        let mut bad_recipe = small_spec();
        bad_recipe.regions[3].material_recipe = "definitely_not_a_matsynth_preset".to_owned();
        let recipe_dir = temp_dir("bad-recipe");
        let error = build_trim_sheet(&bad_recipe, &recipe_dir, "test")
            .expect_err("unknown recipe must fail");
        match &error {
            TrimBuilderError::UnknownRecipe { region, recipe } => {
                assert_eq!(region, &bad_recipe.regions[3].id);
                assert_eq!(recipe, "definitely_not_a_matsynth_preset");
            }
            other => panic!("expected UnknownRecipe, got {other:?}"),
        }
        assert!(!recipe_dir.exists(), "failed build must not create output");

        let mut invalid = small_spec();
        invalid.target_px_per_m = Some(123.0);
        let spec_dir = temp_dir("invalid-spec");
        let error =
            build_trim_sheet(&invalid, &spec_dir, "test").expect_err("invalid spec must fail");
        assert!(
            matches!(
                error,
                TrimBuilderError::Spec(TrimSheetError::InvalidSpec { .. })
            ),
            "expected InvalidSpec, got {error:?}"
        );
        assert!(!spec_dir.exists(), "invalid spec must not create output");
    }
}
