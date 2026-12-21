// SPDX-License-Identifier: MPL-2.0
//! Versioned trim-sheet data contract and UV-derived texel-density validation.
//!
//! A trim sheet is an atlas split into authored regions. Each region records both
//! its integer pixel rectangle and the physical rectangle it represents, plus the
//! material recipe, seed, wrap flags and authoring hints. This module is data-only
//! and deterministic: no I/O, no hidden state and no iteration over unordered
//! collections in any returned ordering.
//!
//! # Units and conventions
//!
//! * Pixel rectangles are half-open (`x .. x + width`, `y .. y + height`) in atlas
//!   pixels, with the origin at the top-left corner and `y` growing down.
//! * Physical rectangles are metres over the same top-left origin: `x` maps to
//!   atlas `u` and `y` maps to atlas `v`.
//! * Texel-density values are always computed from the supplied world-space
//!   triangle corners and their UV coordinates. [`TrimSheetSpec::target_px_per_m`]
//!   is only an authored intent that layout validation cross-checks against the
//!   pixel/physical rectangles; the density API never reads it.
//!
//! # Validation and coverage
//!
//! [`TrimSheetSpec::validate`] performs the structural checks (version, IDs,
//! bounds, overlap, finite positive sizes and pixel/physical density consistency).
//! It deliberately leaves coverage to [`TrimSheetSpec::validate_full_coverage`],
//! because a partially authored atlas is useful while editing.
//! [`TrimSheetSpec::coverage`] computes an exact, deterministic report of every
//! uncovered pixel and the uncovered fraction. A trim sheet has no transparent
//! background layer here: every atlas pixel not owned by a region is an uncovered
//! gap.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Schema version serialized in [`TrimSheetSpec::format_version`].
pub const TRIM_SHEET_FORMAT_VERSION: u32 = 1;
/// Upper bound on the number of regions accepted by [`TrimSheetSpec::validate`].
pub const MAX_TRIM_SHEET_REGIONS: usize = 256;
/// Relative tolerance used to cross-check atlas pixel density against physical
/// size, the optional target, and each region (0.1%).
pub const TRIM_SHEET_DENSITY_TOLERANCE: f32 = 1e-3;

const MAX_IDENTIFIER_BYTES: usize = 128;
const MAX_SOURCE_REVISION_BYTES: usize = 256;
const PHYSICAL_BOUNDS_EPSILON_REL: f32 = 1e-5;
/// World-space triangles with an area at or below this many square metres are
/// treated as degenerate.
const MIN_WORLD_AREA_M2: f64 = 1e-12;
/// Triangles with a UV area at or below this many squared atlas pixels are
/// treated as degenerate.
const MIN_UV_AREA_PX2: f64 = 1e-9;

/// Typed failures from trim-sheet validation and texel-density measurement.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum TrimSheetError {
    #[error("unsupported trim-sheet format version {found} (expected {expected})")]
    UnsupportedVersion { found: u32, expected: u32 },
    #[error("invalid trim-sheet field {field}: {reason}")]
    InvalidSpec { field: &'static str, reason: String },
    #[error("invalid trim-sheet region {region:?}: {reason}")]
    InvalidRegion { region: String, reason: String },
    #[error("duplicate trim-sheet region id {0:?}")]
    DuplicateRegionId(String),
    #[error("trim-sheet regions {first:?} and {second:?} overlap")]
    OverlappingRegions { first: String, second: String },
    #[error(
        "trim sheet leaves {uncovered_pixels} atlas pixels ({uncovered_fraction:.6} of the atlas) uncovered"
    )]
    UncoveredArea {
        uncovered_pixels: u64,
        uncovered_fraction: f32,
    },
    #[error(
        "triangle world-space area is {world_area_m2:e} m², which is not a valid non-degenerate triangle"
    )]
    DegenerateWorldTriangle { world_area_m2: f32 },
    #[error("triangle UV area is {uv_area:e} px², which is not a valid non-degenerate triangle")]
    DegenerateUvTriangle { uv_area: f32 },
    #[error("triangle {space} coordinates contain a non-finite value")]
    NonFiniteTriangleInput { space: &'static str },
    #[error("texel-density measurement requires at least one triangle")]
    EmptyTriangleSet,
    #[error("invalid texel-density contract: {0}")]
    InvalidDensityContract(String),
}

/// Axis-aligned rectangle in an integer or floating-point coordinate space.
///
/// The rectangle is half-open: it contains `x`, `y`, but not `x + width` or
/// `y + height`. [`TrimSheetRect<u32>`] is the pixel rectangle type, and
/// [`TrimSheetRect<f32>`] is the physical-rectangle type in metres.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimSheetRect<T> {
    pub x: T,
    pub y: T,
    pub width: T,
    pub height: T,
}

impl<T> TrimSheetRect<T> {
    pub const fn new(x: T, y: T, width: T, height: T) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

impl TrimSheetRect<u32> {
    /// Rectangle area in square pixels; `u64` keeps the result exact and
    /// overflow-free for every `u32` width and height.
    pub const fn area(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// Half-open containment test for one integer pixel coordinate.
    pub const fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x && y >= self.y && (x - self.x) < self.width && (y - self.y) < self.height
    }

    /// Returns `true` only when the rectangles share at least one whole pixel;
    /// rectangles that merely touch at an edge or corner do not intersect.
    pub fn intersects(&self, other: &Self) -> bool {
        let self_x1 = u64::from(self.x) + u64::from(self.width);
        let self_y1 = u64::from(self.y) + u64::from(self.height);
        let other_x1 = u64::from(other.x) + u64::from(other.width);
        let other_y1 = u64::from(other.y) + u64::from(other.height);
        u64::from(self.x) < other_x1
            && u64::from(other.x) < self_x1
            && u64::from(self.y) < other_y1
            && u64::from(other.y) < self_y1
    }

    /// Returns `true` when the rectangle is fully inside an atlas of the given
    /// pixel dimensions. A zero-area rectangle can be inside; region validation
    /// separately rejects it.
    pub fn is_inside(&self, atlas_pixel_width: u32, atlas_pixel_height: u32) -> bool {
        let right = u64::from(self.x) + u64::from(self.width);
        let bottom = u64::from(self.y) + u64::from(self.height);
        right <= u64::from(atlas_pixel_width) && bottom <= u64::from(atlas_pixel_height)
    }
}

impl TrimSheetRect<f32> {
    /// Rectangle area in square metres.
    pub fn area(&self) -> f32 {
        self.width * self.height
    }

    /// Half-open containment test for a physical-space point in metres.
    pub fn contains(&self, point: [f32; 2]) -> bool {
        point[0] >= self.x
            && point[1] >= self.y
            && point[0] < self.x + self.width
            && point[1] < self.y + self.height
    }

    /// Returns `true` only when the rectangles overlap with positive area.
    pub fn intersects(&self, other: &Self) -> bool {
        self.x < other.x + other.width
            && other.x < self.x + self.width
            && self.y < other.y + other.height
            && other.y < self.y + self.height
    }

    /// Returns `true` when every coordinate is finite and both extents are
    /// strictly positive.
    pub fn is_finite_positive(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }
}

/// Integer atlas-pixel rectangle type.
pub type TrimSheetPixelRect = TrimSheetRect<u32>;
/// Physical rectangle type, in metres.
pub type TrimSheetPhysicalRect = TrimSheetRect<f32>;

/// Authoring label for how a region's local U/V surface frame is placed in the
/// atlas. This is metadata only: texel density is always derived from mesh UVs,
/// never from this field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimSheetOrientation {
    /// Local U runs along atlas `+x`, local V along atlas `+y`.
    #[default]
    Upright,
    /// Region is rotated 90 degrees clockwise in atlas pixel space.
    Rotated90,
    /// Region is rotated 180 degrees in atlas pixel space.
    Rotated180,
    /// Region is rotated 270 degrees clockwise (90 degrees counter-clockwise).
    Rotated270,
}

/// How the two ends of a strip region are authored.
///
/// "Start" and "end" refer to the region's local U axis, the long axis of a
/// horizontal trim band before [`TrimSheetOrientation`] is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimSheetCapPolicy {
    /// The strip continues seamlessly; neither end has authored cap detail.
    Continuous,
    /// The low-U end has cap detail, the high-U end is continuous.
    CapStart,
    /// The high-U end has cap detail, the low-U end is continuous.
    CapEnd,
    /// Both ends have authored cap detail.
    CapBoth,
}

/// One named, non-overlapping region of a trim sheet with its physical mapping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimSheetRegion {
    /// Stable identifier, unique within the sheet.
    pub id: String,
    /// Half-open rectangle in atlas pixels and inside the atlas bounds.
    pub pixel_rect: TrimSheetPixelRect,
    /// Physical rectangle in metres; must be proportional to `pixel_rect` at
    /// the atlas pixel density (checked by [`TrimSheetSpec::validate`]).
    pub physical_rect: TrimSheetPhysicalRect,
    /// Whether the region tiles along its local U axis.
    pub wrap_u: bool,
    /// Whether the region tiles along its local V axis.
    pub wrap_v: bool,
    /// Material recipe identifier the region is generated from.
    pub material_recipe: String,
    /// Per-region seed; combined with the other stable identifiers by producers
    /// (this module only stores it).
    pub seed: u64,
    /// Optional cap/end policy for strip regions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap_policy: Option<TrimSheetCapPolicy>,
    /// Authoring orientation label; does not change density math.
    #[serde(default)]
    pub orientation: TrimSheetOrientation,
}

/// Versioned trim-sheet specification: atlas dimensions, physical floor-plan
/// size, optional density target, and the ordered region table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimSheetSpec {
    /// Must equal [`TRIM_SHEET_FORMAT_VERSION`].
    pub format_version: u32,
    /// Stable identifier of the sheet asset.
    pub asset_id: String,
    /// Optional upstream revision the sheet was authored from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_revision: Option<String>,
    /// Atlas width in pixels; must be positive.
    pub pixel_width: u32,
    /// Atlas height in pixels; must be positive.
    pub pixel_height: u32,
    /// Physical width represented by the atlas, in metres; finite and positive.
    pub physical_width_m: f32,
    /// Physical height represented by the atlas, in metres; finite and positive.
    pub physical_height_m: f32,
    /// Optional chosen density target in atlas pixels per metre. Validated
    /// against the atlas and region rectangles when present, but never consulted
    /// by the texel-density calculation API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_px_per_m: Option<f32>,
    /// Optional UDIM tile coordinate `[u, v]` with `u >= 1`; pixel (0, 0) of the
    /// sheet is the top-left of that tile. No UDIM streaming is implemented here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udim: Option<[u16; 2]>,
    /// Ordered region table; order is stable authoring data.
    pub regions: Vec<TrimSheetRegion>,
}

/// Exact pixel-coverage report for a trim sheet.
///
/// Computed by the union of the (atlas-clipped) region pixel rectangles, so an
/// invalid overlapping spec still yields an honest union area. There is no
/// transparency layer: every uncovered pixel is a gap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrimSheetCoverage {
    /// `pixel_width * pixel_height`.
    pub atlas_pixels: u64,
    /// Pixels covered by the union of all regions.
    pub covered_pixels: u64,
    /// Pixels not covered by any region (`atlas_pixels - covered_pixels`).
    pub uncovered_pixels: u64,
    /// `uncovered_pixels / atlas_pixels`, or `0.0` for a zero-sized atlas.
    pub uncovered_fraction: f32,
    /// Disjoint rectangles partitioning the uncovered area on a compressed pixel
    /// grid, ordered by `y` then `x`. They are exact but not necessarily maximal.
    pub uncovered_rects: Vec<TrimSheetPixelRect>,
}

impl TrimSheetSpec {
    /// Structural validation: version, identifiers, dimensions, region bounds,
    /// duplicate IDs, pairwise pixel overlap, physical rectangles, and
    /// pixel/physical density consistency (including the optional target).
    ///
    /// Coverage is intentionally **not** part of this method so partially
    /// authored sheets can still be structurally valid while being edited. Use
    /// [`Self::validate_full_coverage`] for the opaque-atlas gate, or
    /// [`Self::coverage`] to inspect uncovered pixels and percent.
    pub fn validate(&self) -> Result<(), TrimSheetError> {
        if self.format_version != TRIM_SHEET_FORMAT_VERSION {
            return Err(TrimSheetError::UnsupportedVersion {
                found: self.format_version,
                expected: TRIM_SHEET_FORMAT_VERSION,
            });
        }
        if let Some(reason) = identifier_problem(&self.asset_id, MAX_IDENTIFIER_BYTES) {
            return Err(TrimSheetError::InvalidSpec {
                field: "asset_id",
                reason,
            });
        }
        if let Some(revision) = &self.source_revision {
            if revision.is_empty()
                || revision.len() > MAX_SOURCE_REVISION_BYTES
                || revision.chars().any(char::is_control)
            {
                return Err(TrimSheetError::InvalidSpec {
                    field: "source_revision",
                    reason: format!(
                        "must contain 1–{MAX_SOURCE_REVISION_BYTES} bytes and no control characters"
                    ),
                });
            }
        }
        if self.pixel_width == 0 {
            return Err(TrimSheetError::InvalidSpec {
                field: "pixel_width",
                reason: "must be positive".into(),
            });
        }
        if self.pixel_height == 0 {
            return Err(TrimSheetError::InvalidSpec {
                field: "pixel_height",
                reason: "must be positive".into(),
            });
        }
        if !self.physical_width_m.is_finite() || self.physical_width_m <= 0.0 {
            return Err(TrimSheetError::InvalidSpec {
                field: "physical_width_m",
                reason: "must be finite and positive".into(),
            });
        }
        if !self.physical_height_m.is_finite() || self.physical_height_m <= 0.0 {
            return Err(TrimSheetError::InvalidSpec {
                field: "physical_height_m",
                reason: "must be finite and positive".into(),
            });
        }
        if let Some(target) = self.target_px_per_m {
            if !target.is_finite() || target <= 0.0 {
                return Err(TrimSheetError::InvalidSpec {
                    field: "target_px_per_m",
                    reason: "must be finite and positive".into(),
                });
            }
        }
        if let Some([u, _v]) = self.udim {
            if u == 0 {
                return Err(TrimSheetError::InvalidSpec {
                    field: "udim",
                    reason: "UDIM tile u must be at least 1".into(),
                });
            }
        }
        if self.regions.is_empty() {
            return Err(TrimSheetError::InvalidSpec {
                field: "regions",
                reason: "a trim sheet requires at least one region".into(),
            });
        }
        if self.regions.len() > MAX_TRIM_SHEET_REGIONS {
            return Err(TrimSheetError::InvalidSpec {
                field: "regions",
                reason: format!("at most {MAX_TRIM_SHEET_REGIONS} regions are supported"),
            });
        }

        let atlas_density_u = f64::from(self.pixel_width) / f64::from(self.physical_width_m);
        let atlas_density_v = f64::from(self.pixel_height) / f64::from(self.physical_height_m);
        let tolerance = f64::from(TRIM_SHEET_DENSITY_TOLERANCE);
        if !relatively_equal(atlas_density_u, atlas_density_v, tolerance) {
            return Err(TrimSheetError::InvalidSpec {
                field: "physical_width_m",
                reason: format!(
                    "atlas texels are not square: {atlas_density_u} px/m in u vs {atlas_density_v} px/m in v"
                ),
            });
        }
        if let Some(target) = self.target_px_per_m {
            let target = f64::from(target);
            if !relatively_equal(atlas_density_u, target, tolerance)
                || !relatively_equal(atlas_density_v, target, tolerance)
            {
                return Err(TrimSheetError::InvalidSpec {
                    field: "target_px_per_m",
                    reason: format!(
                        "target {target} px/m does not match atlas densities {atlas_density_u} px/m (u) and {atlas_density_v} px/m (v)"
                    ),
                });
            }
        }

        let mut ids: BTreeSet<&str> = BTreeSet::new();
        for region in &self.regions {
            region.validate(
                self.pixel_width,
                self.pixel_height,
                self.physical_width_m,
                self.physical_height_m,
                atlas_density_u,
                atlas_density_v,
            )?;
            if !ids.insert(region.id.as_str()) {
                return Err(TrimSheetError::DuplicateRegionId(region.id.clone()));
            }
        }

        for (index, first) in self.regions.iter().enumerate() {
            for second in &self.regions[index + 1..] {
                if first.pixel_rect.intersects(&second.pixel_rect) {
                    return Err(TrimSheetError::OverlappingRegions {
                        first: first.id.clone(),
                        second: second.id.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Structural validation plus the opaque-atlas rule: every atlas pixel must
    /// belong to a region. Fails with [`TrimSheetError::UncoveredArea`] carrying
    /// the uncovered pixel count and fraction; call [`Self::coverage`] for the
    /// full diagnostic including uncovered rectangles.
    pub fn validate_full_coverage(&self) -> Result<(), TrimSheetError> {
        self.validate()?;
        let coverage = self.coverage();
        if coverage.uncovered_pixels > 0 {
            return Err(TrimSheetError::UncoveredArea {
                uncovered_pixels: coverage.uncovered_pixels,
                uncovered_fraction: coverage.uncovered_fraction,
            });
        }
        Ok(())
    }

    /// Exact union coverage of the atlas by the region pixel rectangles.
    ///
    /// The computation is a coordinate-compressed sweep in `O(regions²)` cells
    /// and does not require the spec to pass [`Self::validate`]. Rectangles are
    /// clipped to the atlas, so an out-of-bounds region cannot inflate the
    /// covered area. Uncovered rectangles are disjoint, sorted by `y` then `x`,
    /// and need not be maximal.
    pub fn coverage(&self) -> TrimSheetCoverage {
        let atlas_width = u64::from(self.pixel_width);
        let atlas_height = u64::from(self.pixel_height);
        let atlas_pixels = atlas_width.saturating_mul(atlas_height);
        if atlas_pixels == 0 {
            return TrimSheetCoverage {
                atlas_pixels: 0,
                covered_pixels: 0,
                uncovered_pixels: 0,
                uncovered_fraction: 0.0,
                uncovered_rects: Vec::new(),
            };
        }

        let mut clipped: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(self.regions.len());
        for region in &self.regions {
            let x0 = u64::from(region.pixel_rect.x).min(atlas_width);
            let y0 = u64::from(region.pixel_rect.y).min(atlas_height);
            let x1 = u64::from(region.pixel_rect.x)
                .saturating_add(u64::from(region.pixel_rect.width))
                .min(atlas_width);
            let y1 = u64::from(region.pixel_rect.y)
                .saturating_add(u64::from(region.pixel_rect.height))
                .min(atlas_height);
            if x1 > x0 && y1 > y0 {
                clipped.push((x0, y0, x1, y1));
            }
        }

        let mut xs = Vec::with_capacity(clipped.len() * 2 + 2);
        xs.extend([0, atlas_width]);
        let mut ys = Vec::with_capacity(clipped.len() * 2 + 2);
        ys.extend([0, atlas_height]);
        for &(x0, y0, x1, y1) in &clipped {
            xs.extend([x0, x1]);
            ys.extend([y0, y1]);
        }
        xs.sort_unstable();
        xs.dedup();
        ys.sort_unstable();
        ys.dedup();

        let columns = xs.len() - 1;
        let rows = ys.len() - 1;
        let stride = columns + 1;
        let mut counts = vec![0i32; stride * (rows + 1)];
        for &(x0, y0, x1, y1) in &clipped {
            let (Ok(i0), Ok(i1), Ok(j0), Ok(j1)) = (
                xs.binary_search(&x0),
                xs.binary_search(&x1),
                ys.binary_search(&y0),
                ys.binary_search(&y1),
            ) else {
                continue;
            };
            counts[j0 * stride + i0] += 1;
            counts[j0 * stride + i1] -= 1;
            counts[j1 * stride + i0] -= 1;
            counts[j1 * stride + i1] += 1;
        }
        for row in 0..=rows {
            for column in 0..=columns {
                let index = row * stride + column;
                let mut value = counts[index];
                if column > 0 {
                    value += counts[index - 1];
                }
                if row > 0 {
                    value += counts[index - stride];
                }
                if column > 0 && row > 0 {
                    value -= counts[index - stride - 1];
                }
                counts[index] = value;
            }
        }

        let mut covered_pixels = 0u64;
        let mut uncovered_pixels = 0u64;
        let mut uncovered_rects = Vec::new();
        for row in 0..rows {
            let y = ys[row];
            let height = ys[row + 1] - ys[row];
            let mut run_start: Option<u64> = None;
            for column in 0..columns {
                let width = xs[column + 1] - xs[column];
                let area = width * height;
                if counts[row * stride + column] > 0 {
                    covered_pixels += area;
                    if let Some(start) = run_start.take() {
                        uncovered_rects.push(TrimSheetRect::new(
                            start as u32,
                            y as u32,
                            (xs[column] - start) as u32,
                            height as u32,
                        ));
                    }
                } else {
                    uncovered_pixels += area;
                    if run_start.is_none() {
                        run_start = Some(xs[column]);
                    }
                }
            }
            if let Some(start) = run_start {
                uncovered_rects.push(TrimSheetRect::new(
                    start as u32,
                    y as u32,
                    (xs[columns] - start) as u32,
                    height as u32,
                ));
            }
        }
        let uncovered_fraction = uncovered_pixels as f64 / atlas_pixels as f64;
        TrimSheetCoverage {
            atlas_pixels,
            covered_pixels,
            uncovered_pixels,
            uncovered_fraction: uncovered_fraction as f32,
            uncovered_rects,
        }
    }

    /// Texel density of one triangle whose UVs are normalized to this atlas:
    /// `u in [0, 1]` spans `pixel_width` texels and `v in [0, 1]` spans
    /// `pixel_height` texels. UVs may lie outside `[0, 1]` (tiling); only edge
    /// differences matter. Density is derived from the triangle's UV and world
    /// area and never from [`Self::target_px_per_m`].
    pub fn triangle_texel_density(
        &self,
        triangle: &TexelDensityTriangle,
    ) -> Result<TexelDensity, TrimSheetError> {
        let mut uv_px = triangle.uv;
        for point in &mut uv_px {
            point[0] *= self.pixel_width as f32;
            point[1] *= self.pixel_height as f32;
        }
        triangle_texel_density_px_per_m(triangle.world, uv_px)
    }

    /// Per-triangle densities, quantiles, area-weighted mean/CV and anisotropy
    /// for a non-empty triangle set. Returns [`TrimSheetError::EmptyTriangleSet`]
    /// for an empty slice and the triangle errors of
    /// [`triangle_texel_density_px_per_m`] for malformed input.
    pub fn summarize_texel_density(
        &self,
        triangles: &[TexelDensityTriangle],
    ) -> Result<TexelDensitySummary, TrimSheetError> {
        let densities = triangle_densities(self, triangles)?;
        summarize_densities(&densities)
    }

    /// Validate a triangle set against a density contract. This never rescales
    /// or edits UVs: the returned report names the target, compliance counts and
    /// every exception. `Ok(report)` with `report.passed == false` is a normal
    /// contract failure; `Err` is reserved for malformed input.
    pub fn validate_texel_density(
        &self,
        triangles: &[TexelDensityTriangle],
        contract: &TexelDensityContract,
    ) -> Result<TexelDensityValidation, TrimSheetError> {
        contract.validate(self, triangles)
    }
}

impl TrimSheetRegion {
    fn validate(
        &self,
        atlas_pixel_width: u32,
        atlas_pixel_height: u32,
        atlas_physical_width_m: f32,
        atlas_physical_height_m: f32,
        atlas_density_u: f64,
        atlas_density_v: f64,
    ) -> Result<(), TrimSheetError> {
        let fail = |reason: String| TrimSheetError::InvalidRegion {
            region: self.id.clone(),
            reason,
        };
        if let Some(reason) = identifier_problem(&self.id, MAX_IDENTIFIER_BYTES) {
            return Err(fail(format!("id {reason}")));
        }
        if let Some(reason) = identifier_problem(&self.material_recipe, MAX_IDENTIFIER_BYTES) {
            return Err(fail(format!("material_recipe {reason}")));
        }
        if self.pixel_rect.width == 0 || self.pixel_rect.height == 0 {
            return Err(fail(format!(
                "pixel rectangle {:?} has zero area",
                self.pixel_rect
            )));
        }
        if !self
            .pixel_rect
            .is_inside(atlas_pixel_width, atlas_pixel_height)
        {
            return Err(fail(format!(
                "pixel rectangle {:?} is outside the {}x{} atlas",
                self.pixel_rect, atlas_pixel_width, atlas_pixel_height
            )));
        }
        if !self.physical_rect.is_finite_positive() {
            return Err(fail(format!(
                "physical rectangle {:?} must be finite with positive width and height",
                self.physical_rect
            )));
        }
        let physical = &self.physical_rect;
        let epsilon_x = atlas_physical_width_m * PHYSICAL_BOUNDS_EPSILON_REL + 1e-6;
        let epsilon_y = atlas_physical_height_m * PHYSICAL_BOUNDS_EPSILON_REL + 1e-6;
        if physical.x < 0.0
            || physical.y < 0.0
            || physical.x + physical.width > atlas_physical_width_m + epsilon_x
            || physical.y + physical.height > atlas_physical_height_m + epsilon_y
        {
            return Err(fail(format!(
                "physical rectangle {:?} is outside the {atlas_physical_width_m} x {atlas_physical_height_m} m atlas",
                physical
            )));
        }

        let region_density_u = f64::from(self.pixel_rect.width) / f64::from(physical.width);
        let region_density_v = f64::from(self.pixel_rect.height) / f64::from(physical.height);
        let tolerance = f64::from(TRIM_SHEET_DENSITY_TOLERANCE);
        if !relatively_equal(region_density_u, atlas_density_u, tolerance)
            || !relatively_equal(region_density_v, atlas_density_v, tolerance)
        {
            return Err(fail(format!(
                "pixel and physical rectangles disagree with the atlas density: region is {region_density_u} px/m (u) and {region_density_v} px/m (v), atlas is {atlas_density_u} px/m (u) and {atlas_density_v} px/m (v)"
            )));
        }
        Ok(())
    }
}

fn identifier_problem(value: &str, max_bytes: usize) -> Option<String> {
    if value.is_empty() {
        Some("must not be empty".to_owned())
    } else if value.len() > max_bytes {
        Some(format!("must be at most {max_bytes} bytes"))
    } else if value.chars().any(char::is_control) {
        Some("must not contain control characters".to_owned())
    } else {
        None
    }
}

fn relatively_equal(a: f64, b: f64, tolerance: f64) -> bool {
    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        true
    } else {
        (a - b).abs() <= tolerance * scale
    }
}

/// One mesh triangle for texel-density measurement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TexelDensityTriangle {
    /// World-space vertex positions in metres.
    pub world: [[f32; 3]; 3],
    /// UV coordinates normalized to the atlas: `u in [0, 1]` spans
    /// `pixel_width` texels and `v in [0, 1]` spans `pixel_height` texels.
    pub uv: [[f32; 2]; 3],
}

/// UV-derived density of one triangle.
///
/// `px_per_m` is the area-derived equivalent density
/// `sqrt(uv_area / world_area_m2)`. `axis_u_px_per_m` and `axis_v_px_per_m`
/// measure texels per metre along the U and V parameter axes of the chart. The
/// principal magnitudes and `anisotropy` come from the singular values of the
/// UV/world Jacobian, so they remain meaningful for sheared charts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TexelDensity {
    /// Area-derived density `sqrt(uv_area / world_area_m2)` in texels per metre.
    pub px_per_m: f32,
    /// Texels per metre along the U parameter axis: `1 / |dP/du_px|`.
    pub axis_u_px_per_m: f32,
    /// Texels per metre along the V parameter axis: `1 / |dP/dv_px|`.
    pub axis_v_px_per_m: f32,
    /// Principal-axis anisotropy (largest / smallest density), always `>= 1`.
    /// For an unsheared chart this equals the ratio of the two axis densities.
    pub anisotropy: f32,
    /// Sorted `[minimum, maximum]` principal density magnitudes in px/m.
    pub principal_px_per_m: [f32; 2],
    /// World-space triangle area in square metres.
    pub world_area_m2: f32,
    /// Triangle area in squared atlas pixels.
    pub uv_area: f32,
}

/// Deterministic summary of a non-empty triangle density set.
///
/// `p05_px_per_m`, `median_px_per_m`, `p95_px_per_m`, `min_px_per_m` and
/// `max_px_per_m` are unweighted per-triangle values after an ascending sort.
/// Percentiles use the nearest-rank rule (`ceil(p * n)`, clamped to the list),
/// and the median averages the two middle values for an even count. The mean and
/// coefficient of variation are weighted by world-space triangle area.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TexelDensitySummary {
    pub triangle_count: usize,
    pub total_world_area_m2: f32,
    pub total_uv_area: f32,
    pub min_px_per_m: f32,
    pub p05_px_per_m: f32,
    pub median_px_per_m: f32,
    pub p95_px_per_m: f32,
    pub max_px_per_m: f32,
    pub area_weighted_mean_px_per_m: f32,
    /// Area-weighted standard deviation divided by the area-weighted mean.
    pub area_weighted_cv: f32,
    pub median_anisotropy: f32,
    pub max_anisotropy: f32,
}

/// Density gate: a target in px/m, a symmetric relative tolerance band, the
/// minimum fraction of triangles that must land inside it, and an optional
/// maximum anisotropy. Defaults follow the reported target tier: ±5% and 95%.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TexelDensityContract {
    pub target_px_per_m: f32,
    #[serde(default = "default_relative_tolerance")]
    pub relative_tolerance: f32,
    #[serde(default = "default_min_compliant_fraction")]
    pub min_within_tolerance_fraction: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_anisotropy: Option<f32>,
}

impl TexelDensityContract {
    pub const DEFAULT_RELATIVE_TOLERANCE: f32 = 0.05;
    pub const DEFAULT_MIN_COMPLIANT_FRACTION: f32 = 0.95;

    /// A contract at `target_px_per_m` with the default ±5% / 95% gates and no
    /// anisotropy cap.
    pub fn new(target_px_per_m: f32) -> Self {
        Self {
            target_px_per_m,
            relative_tolerance: Self::DEFAULT_RELATIVE_TOLERANCE,
            min_within_tolerance_fraction: Self::DEFAULT_MIN_COMPLIANT_FRACTION,
            max_anisotropy: None,
        }
    }

    /// Rejects non-finite or out-of-range contract parameters.
    pub fn validate_parameters(&self) -> Result<(), TrimSheetError> {
        if !self.target_px_per_m.is_finite() || self.target_px_per_m <= 0.0 {
            return Err(TrimSheetError::InvalidDensityContract(
                "target_px_per_m must be finite and positive".into(),
            ));
        }
        if !self.relative_tolerance.is_finite() || !(0.0..=1.0).contains(&self.relative_tolerance) {
            return Err(TrimSheetError::InvalidDensityContract(
                "relative_tolerance must be finite and within [0, 1]".into(),
            ));
        }
        if !self.min_within_tolerance_fraction.is_finite()
            || self.min_within_tolerance_fraction <= 0.0
            || self.min_within_tolerance_fraction > 1.0
        {
            return Err(TrimSheetError::InvalidDensityContract(
                "min_within_tolerance_fraction must be finite and within (0, 1]".into(),
            ));
        }
        if let Some(max_anisotropy) = self.max_anisotropy {
            if !max_anisotropy.is_finite() || max_anisotropy < 1.0 {
                return Err(TrimSheetError::InvalidDensityContract(
                    "max_anisotropy must be finite and at least 1".into(),
                ));
            }
        }
        Ok(())
    }

    /// Measure every triangle against this contract and return the full report.
    /// Density is recomputed from UV/world area only; the sheet's declared target
    /// is not consulted and UVs are never rescaled.
    pub fn validate(
        &self,
        spec: &TrimSheetSpec,
        triangles: &[TexelDensityTriangle],
    ) -> Result<TexelDensityValidation, TrimSheetError> {
        self.validate_parameters()?;
        let densities = triangle_densities(spec, triangles)?;
        let summary = summarize_densities(&densities)?;
        let total_triangles = densities.len();
        let target = f64::from(self.target_px_per_m);
        let tolerance = f64::from(self.relative_tolerance);
        let mut compliant_triangles = 0usize;
        let mut all_within_tolerance = true;
        let mut anisotropy_ok = true;
        let mut exceptions = Vec::new();
        for (triangle_index, density) in densities.iter().enumerate() {
            let relative_error = (f64::from(density.px_per_m) - target) / target;
            let outside_tolerance = relative_error.abs() > tolerance;
            let exceeded_anisotropy = self
                .max_anisotropy
                .is_some_and(|limit| density.anisotropy > limit);
            if outside_tolerance {
                all_within_tolerance = false;
            } else {
                compliant_triangles += 1;
            }
            if exceeded_anisotropy {
                anisotropy_ok = false;
            }
            if outside_tolerance || exceeded_anisotropy {
                exceptions.push(TexelDensityException {
                    triangle_index,
                    px_per_m: density.px_per_m,
                    relative_error: relative_error as f32,
                    anisotropy: density.anisotropy,
                    outside_tolerance,
                    exceeded_anisotropy,
                });
            }
        }
        // Compare the same f32-rounded fraction that the report carries so a
        // threshold such as 0.2 or 0.95 is not tripped by f32 -> f64 widening.
        let compliant_fraction = compliant_triangles as f32 / total_triangles as f32;
        let compliance_fraction_ok =
            f64::from(compliant_fraction) >= f64::from(self.min_within_tolerance_fraction);
        let passed = compliance_fraction_ok && anisotropy_ok;
        Ok(TexelDensityValidation {
            summary,
            target_px_per_m: self.target_px_per_m,
            relative_tolerance: self.relative_tolerance,
            min_within_tolerance_fraction: self.min_within_tolerance_fraction,
            max_anisotropy: self.max_anisotropy,
            total_triangles,
            compliant_triangles,
            compliant_fraction,
            all_within_tolerance,
            compliance_fraction_ok,
            anisotropy_ok,
            passed,
            exceptions,
        })
    }
}

fn default_relative_tolerance() -> f32 {
    TexelDensityContract::DEFAULT_RELATIVE_TOLERANCE
}

fn default_min_compliant_fraction() -> f32 {
    TexelDensityContract::DEFAULT_MIN_COMPLIANT_FRACTION
}

/// One triangle that missed the density target band or the anisotropy cap.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TexelDensityException {
    /// Zero-based index in the input triangle slice.
    pub triangle_index: usize,
    pub px_per_m: f32,
    /// Signed `(px_per_m - target) / target`.
    pub relative_error: f32,
    pub anisotropy: f32,
    pub outside_tolerance: bool,
    pub exceeded_anisotropy: bool,
}

/// Full result of a [`TexelDensityContract`] check, including the target, the
/// sorted summary, compliance counts and exceptions in input order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TexelDensityValidation {
    pub summary: TexelDensitySummary,
    pub target_px_per_m: f32,
    pub relative_tolerance: f32,
    pub min_within_tolerance_fraction: f32,
    pub max_anisotropy: Option<f32>,
    pub total_triangles: usize,
    pub compliant_triangles: usize,
    pub compliant_fraction: f32,
    pub all_within_tolerance: bool,
    pub compliance_fraction_ok: bool,
    pub anisotropy_ok: bool,
    /// `compliance_fraction_ok && anisotropy_ok`.
    pub passed: bool,
    pub exceptions: Vec<TexelDensityException>,
}

/// Measure one triangle whose UV coordinates are already in **atlas pixels**
/// (normalized UV multiplied by the atlas pixel dimensions on each axis).
///
/// The result is derived only from UV area and world-space area. Degenerate
/// world or UV area, non-finite input, and triangles below the internal area
/// floors return typed errors. Mirrored (negative signed UV area) triangles are
/// measured by area magnitude.
pub fn triangle_texel_density_px_per_m(
    world: [[f32; 3]; 3],
    uv_px: [[f32; 2]; 3],
) -> Result<TexelDensity, TrimSheetError> {
    if world
        .iter()
        .any(|point| point.iter().any(|v| !v.is_finite()))
    {
        return Err(TrimSheetError::NonFiniteTriangleInput { space: "world" });
    }
    if uv_px
        .iter()
        .any(|point| point.iter().any(|v| !v.is_finite()))
    {
        return Err(TrimSheetError::NonFiniteTriangleInput { space: "uv" });
    }

    let p0 = world[0].map(f64::from);
    let p1 = world[1].map(f64::from);
    let p2 = world[2].map(f64::from);
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let cross = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let cross_squared = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    let world_area_m2 = 0.5 * cross_squared.sqrt();
    if !world_area_m2.is_finite() || world_area_m2 <= MIN_WORLD_AREA_M2 {
        return Err(TrimSheetError::DegenerateWorldTriangle {
            world_area_m2: world_area_m2 as f32,
        });
    }

    let d1 = [
        f64::from(uv_px[1][0]) - f64::from(uv_px[0][0]),
        f64::from(uv_px[1][1]) - f64::from(uv_px[0][1]),
    ];
    let d2 = [
        f64::from(uv_px[2][0]) - f64::from(uv_px[0][0]),
        f64::from(uv_px[2][1]) - f64::from(uv_px[0][1]),
    ];
    let det = d1[0] * d2[1] - d1[1] * d2[0];
    let uv_area = 0.5 * det.abs();
    if !uv_area.is_finite() || uv_area <= MIN_UV_AREA_PX2 {
        return Err(TrimSheetError::DegenerateUvTriangle {
            uv_area: uv_area as f32,
        });
    }

    // dP/du and dP/dv in metres per atlas pixel: the columns of the
    // UV -> world Jacobian inverse.
    let a = [
        (e1[0] * d2[1] - e2[0] * d1[1]) / det,
        (e1[1] * d2[1] - e2[1] * d1[1]) / det,
        (e1[2] * d2[1] - e2[2] * d1[1]) / det,
    ];
    let b = [
        (e2[0] * d1[0] - e1[0] * d2[0]) / det,
        (e2[1] * d1[0] - e1[1] * d2[0]) / det,
        (e2[2] * d1[0] - e1[2] * d2[0]) / det,
    ];
    let aa = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    let bb = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    let ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let axis_u_px_per_m = 1.0 / aa.sqrt();
    let axis_v_px_per_m = 1.0 / bb.sqrt();

    // Eigenvalues of the 2x2 Gram matrix of (a, b); its determinant is
    // |a x b|^2 = |e1 x e2|^2 / det^2, which avoids cancellation in aa*bb-ab^2.
    let trace = aa + bb;
    let gram_det = cross_squared / (det * det);
    let discriminant = (trace * trace - 4.0 * gram_det).max(0.0);
    let lambda_max = 0.5 * (trace + discriminant.sqrt());
    let lambda_min = gram_det / lambda_max;
    let principal_min_px_per_m = 1.0 / lambda_max.sqrt();
    let principal_max_px_per_m = 1.0 / lambda_min.sqrt();
    let px_per_m = (uv_area / world_area_m2).sqrt();
    let anisotropy = (principal_max_px_per_m / principal_min_px_per_m).max(1.0);

    Ok(TexelDensity {
        px_per_m: px_per_m as f32,
        axis_u_px_per_m: axis_u_px_per_m as f32,
        axis_v_px_per_m: axis_v_px_per_m as f32,
        anisotropy: anisotropy as f32,
        principal_px_per_m: [principal_min_px_per_m as f32, principal_max_px_per_m as f32],
        world_area_m2: world_area_m2 as f32,
        uv_area: uv_area as f32,
    })
}

fn triangle_densities(
    spec: &TrimSheetSpec,
    triangles: &[TexelDensityTriangle],
) -> Result<Vec<TexelDensity>, TrimSheetError> {
    if triangles.is_empty() {
        return Err(TrimSheetError::EmptyTriangleSet);
    }
    let mut densities = Vec::with_capacity(triangles.len());
    for triangle in triangles {
        densities.push(spec.triangle_texel_density(triangle)?);
    }
    Ok(densities)
}

fn nearest_rank_index(probability: f64, count: usize) -> usize {
    let rank = (probability * count as f64).ceil() as usize;
    rank.saturating_sub(1).min(count.saturating_sub(1))
}

fn summarize_densities(densities: &[TexelDensity]) -> Result<TexelDensitySummary, TrimSheetError> {
    if densities.is_empty() {
        return Err(TrimSheetError::EmptyTriangleSet);
    }
    let count = densities.len();
    let mut sorted: Vec<f32> = densities.iter().map(|d| d.px_per_m).collect();
    sorted.sort_by(f32::total_cmp);
    let median = if count % 2 == 0 {
        0.5 * (sorted[count / 2 - 1] + sorted[count / 2])
    } else {
        sorted[count / 2]
    };
    let p05 = sorted[nearest_rank_index(0.05, count)];
    let p95 = sorted[nearest_rank_index(0.95, count)];

    let mut total_world_area = 0.0f64;
    let mut total_uv_area = 0.0f64;
    let mut weighted_sum = 0.0f64;
    for density in densities {
        let area = f64::from(density.world_area_m2);
        total_world_area += area;
        total_uv_area += f64::from(density.uv_area);
        weighted_sum += area * f64::from(density.px_per_m);
    }
    let mean = if total_world_area > 0.0 {
        weighted_sum / total_world_area
    } else {
        0.0
    };
    let mut weighted_squares = 0.0f64;
    for density in densities {
        let difference = f64::from(density.px_per_m) - mean;
        weighted_squares += f64::from(density.world_area_m2) * difference * difference;
    }
    let variance = if total_world_area > 0.0 {
        weighted_squares / total_world_area
    } else {
        0.0
    };
    let coefficient_of_variation = if mean > 0.0 {
        variance.sqrt() / mean
    } else {
        0.0
    };

    let mut anisotropies: Vec<f32> = densities.iter().map(|d| d.anisotropy).collect();
    anisotropies.sort_by(f32::total_cmp);
    let median_anisotropy = if count % 2 == 0 {
        0.5 * (anisotropies[count / 2 - 1] + anisotropies[count / 2])
    } else {
        anisotropies[count / 2]
    };

    Ok(TexelDensitySummary {
        triangle_count: count,
        total_world_area_m2: total_world_area as f32,
        total_uv_area: total_uv_area as f32,
        min_px_per_m: sorted[0],
        p05_px_per_m: p05,
        median_px_per_m: median,
        p95_px_per_m: p95,
        max_px_per_m: sorted[count - 1],
        area_weighted_mean_px_per_m: mean as f32,
        area_weighted_cv: coefficient_of_variation as f32,
        median_anisotropy,
        max_anisotropy: anisotropies[count - 1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const DENSITY_EPSILON: f32 = 1e-3;

    fn approx(actual: f32, expected: f32, epsilon: f32) {
        assert!(
            (actual - expected).abs() <= epsilon,
            "expected {actual} to be within {epsilon} of {expected}"
        );
    }

    fn fixture_2to1() -> TrimSheetSpec {
        let materials = ["plaster", "brick_grout", "gravel", "cut_stone"];
        let column_widths_px = [1024u32; 4];
        let row_heights_px = [512u32, 768, 768];
        let column_widths_m = [2.0f32; 4];
        let row_heights_m = [1.0f32, 1.5, 1.5];
        let mut regions = Vec::with_capacity(12);
        let mut y_px = 0u32;
        let mut y_m = 0.0f32;
        for (row, (&height_px, &height_m)) in
            row_heights_px.iter().zip(row_heights_m.iter()).enumerate()
        {
            let mut x_px = 0u32;
            let mut x_m = 0.0f32;
            for (column, (&width_px, &width_m)) in column_widths_px
                .iter()
                .zip(column_widths_m.iter())
                .enumerate()
            {
                regions.push(TrimSheetRegion {
                    id: format!("{}.r{row}.c{column}", materials[column]),
                    pixel_rect: TrimSheetRect::new(x_px, y_px, width_px, height_px),
                    physical_rect: TrimSheetRect::new(x_m, y_m, width_m, height_m),
                    wrap_u: true,
                    wrap_v: false,
                    material_recipe: materials[column].to_owned(),
                    seed: 0x5eed_0000 + (row * 4 + column) as u64,
                    cap_policy: if row == 2 {
                        Some(TrimSheetCapPolicy::CapBoth)
                    } else {
                        None
                    },
                    orientation: match column {
                        0 => TrimSheetOrientation::Upright,
                        1 => TrimSheetOrientation::Rotated90,
                        2 => TrimSheetOrientation::Upright,
                        _ => TrimSheetOrientation::Rotated180,
                    },
                });
                x_px += width_px;
                x_m += width_m;
            }
            y_px += height_px;
            y_m += height_m;
        }
        TrimSheetSpec {
            format_version: TRIM_SHEET_FORMAT_VERSION,
            asset_id: "trim.fixture.2to1".into(),
            source_revision: Some("fixture-v1".into()),
            pixel_width: 4096,
            pixel_height: 2048,
            physical_width_m: 8.0,
            physical_height_m: 4.0,
            target_px_per_m: Some(512.0),
            udim: Some([1001, 0]),
            regions,
        }
    }

    fn square_spec() -> TrimSheetSpec {
        TrimSheetSpec {
            format_version: TRIM_SHEET_FORMAT_VERSION,
            asset_id: "trim.fixture.square".into(),
            source_revision: None,
            pixel_width: 1024,
            pixel_height: 1024,
            physical_width_m: 1.0,
            physical_height_m: 1.0,
            target_px_per_m: Some(1024.0),
            udim: None,
            regions: vec![TrimSheetRegion {
                id: "whole".into(),
                pixel_rect: TrimSheetRect::new(0, 0, 1024, 1024),
                physical_rect: TrimSheetRect::new(0.0, 0.0, 1.0, 1.0),
                wrap_u: false,
                wrap_v: false,
                material_recipe: "plaster".into(),
                seed: 1,
                cap_policy: None,
                orientation: TrimSheetOrientation::Upright,
            }],
        }
    }

    fn right_triangle_at_density(density_px_per_m: f32) -> TexelDensityTriangle {
        let uv_extent = density_px_per_m / 1024.0;
        TexelDensityTriangle {
            world: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            uv: [[0.0, 0.0], [uv_extent, 0.0], [0.0, uv_extent]],
        }
    }

    #[test]
    fn valid_2to1_fixture_covers_twelve_regions_without_gaps() {
        let spec = fixture_2to1();
        assert_eq!(spec.regions.len(), 12);
        spec.validate().unwrap();
        spec.validate_full_coverage().unwrap();
        let coverage = spec.coverage();
        assert_eq!(coverage.atlas_pixels, 4096 * 2048);
        assert_eq!(coverage.covered_pixels, coverage.atlas_pixels);
        assert_eq!(coverage.uncovered_pixels, 0);
        assert_eq!(coverage.uncovered_fraction, 0.0);
        assert!(coverage.uncovered_rects.is_empty());
        assert_eq!(
            spec.regions[0].pixel_rect,
            TrimSheetRect::new(0, 0, 1024, 512)
        );
        assert_eq!(
            spec.regions[11].pixel_rect,
            TrimSheetRect::new(3072, 1280, 1024, 768)
        );
    }

    #[test]
    fn square_and_portrait_specs_validate() {
        assert!(square_spec().validate_full_coverage().is_ok());

        let mut portrait = square_spec();
        portrait.asset_id = "trim.fixture.portrait".into();
        portrait.pixel_height = 2048;
        portrait.physical_height_m = 2.0;
        portrait.regions[0].pixel_rect = TrimSheetRect::new(0, 0, 1024, 2048);
        portrait.regions[0].physical_rect = TrimSheetRect::new(0.0, 0.0, 1.0, 2.0);
        assert!(portrait.validate_full_coverage().is_ok());
    }

    #[test]
    fn spec_round_trips_serde_and_rejects_unknown_fields() {
        let spec = fixture_2to1();
        let json = serde_json::to_string_pretty(&spec).unwrap();
        let parsed: TrimSheetSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, spec);
        assert_eq!(serde_json::to_string_pretty(&parsed).unwrap(), json);
        assert!(json.contains("format_version"));
        assert!(json.contains("cap_policy"));

        let with_unknown = json.replacen("\"asset_id\"", "\"unexpected\": 1, \"asset_id\"", 1);
        assert!(serde_json::from_str::<TrimSheetSpec>(&with_unknown).is_err());
    }

    #[test]
    fn validation_rejects_bad_version_overlap_bounds_and_non_finite_values() {
        let mut bad_version = fixture_2to1();
        bad_version.format_version = TRIM_SHEET_FORMAT_VERSION + 1;
        assert!(matches!(
            bad_version.validate(),
            Err(TrimSheetError::UnsupportedVersion { .. })
        ));

        let mut overlap = fixture_2to1();
        overlap.regions[1].pixel_rect = overlap.regions[0].pixel_rect;
        overlap.regions[1].physical_rect = overlap.regions[0].physical_rect;
        assert!(matches!(
            overlap.validate(),
            Err(TrimSheetError::OverlappingRegions { .. })
        ));

        let mut out_of_bounds = fixture_2to1();
        out_of_bounds.regions[0].pixel_rect.width = 5000;
        assert!(matches!(
            out_of_bounds.validate(),
            Err(TrimSheetError::InvalidRegion { .. })
        ));

        let mut physical_out_of_bounds = fixture_2to1();
        physical_out_of_bounds.regions[0].physical_rect.width = 3.0;
        assert!(matches!(
            physical_out_of_bounds.validate(),
            Err(TrimSheetError::InvalidRegion { .. })
        ));

        let mut non_finite_spec = fixture_2to1();
        non_finite_spec.physical_width_m = f32::NAN;
        assert!(matches!(
            non_finite_spec.validate(),
            Err(TrimSheetError::InvalidSpec {
                field: "physical_width_m",
                ..
            })
        ));

        let mut non_finite_region = fixture_2to1();
        non_finite_region.regions[0].physical_rect.width = f32::NAN;
        assert!(matches!(
            non_finite_region.validate(),
            Err(TrimSheetError::InvalidRegion { .. })
        ));

        let mut zero_area = fixture_2to1();
        zero_area.regions[0].pixel_rect.width = 0;
        assert!(matches!(
            zero_area.validate(),
            Err(TrimSheetError::InvalidRegion { .. })
        ));

        let mut duplicate = fixture_2to1();
        duplicate.regions[1].id = duplicate.regions[0].id.clone();
        assert!(matches!(
            duplicate.validate(),
            Err(TrimSheetError::DuplicateRegionId(_))
        ));

        let mut wrong_target = fixture_2to1();
        wrong_target.target_px_per_m = Some(500.0);
        assert!(matches!(
            wrong_target.validate(),
            Err(TrimSheetError::InvalidSpec {
                field: "target_px_per_m",
                ..
            })
        ));

        let mut inconsistent_region = fixture_2to1();
        inconsistent_region.regions[0].physical_rect.width = 2.5;
        assert!(matches!(
            inconsistent_region.validate(),
            Err(TrimSheetError::InvalidRegion { .. })
        ));

        let mut empty = fixture_2to1();
        empty.regions.clear();
        assert!(matches!(
            empty.validate(),
            Err(TrimSheetError::InvalidSpec {
                field: "regions",
                ..
            })
        ));
    }

    #[test]
    fn uncovered_area_is_reported_and_the_full_coverage_gate_rejects_it() {
        let mut spec = fixture_2to1();
        let removed = spec.regions.pop().unwrap();
        // Structural validation intentionally permits a partially authored sheet.
        spec.validate().unwrap();

        let coverage = spec.coverage();
        assert_eq!(coverage.uncovered_pixels, 1024 * 768);
        assert_eq!(coverage.uncovered_rects, vec![removed.pixel_rect]);
        approx(
            coverage.uncovered_fraction,
            (1024.0 * 768.0) / (4096.0 * 2048.0),
            1e-7,
        );
        assert_eq!(
            coverage.covered_pixels + coverage.uncovered_pixels,
            coverage.atlas_pixels
        );

        assert!(matches!(
            spec.validate_full_coverage(),
            Err(TrimSheetError::UncoveredArea {
                uncovered_pixels: 786_432,
                ..
            })
        ));
        spec.regions.push(removed);
        spec.validate_full_coverage().unwrap();
    }

    #[test]
    fn rect_helpers_use_half_open_pixels_and_positive_area_overlap() {
        let rect = TrimSheetRect::new(10u32, 20, 30, 40);
        assert_eq!(rect.area(), 1200);
        assert!(rect.contains(10, 20));
        assert!(rect.contains(39, 59));
        assert!(!rect.contains(40, 59));
        assert!(!rect.contains(39, 60));
        assert!(!rect.is_inside(39, 60));
        assert!(rect.is_inside(40, 60));

        let touching = TrimSheetRect::new(40u32, 20, 10, 40);
        let overlapping = TrimSheetRect::new(39u32, 20, 10, 40);
        assert!(!rect.intersects(&touching));
        assert!(rect.intersects(&overlapping));

        let physical = TrimSheetRect::new(0.0f32, 0.0, 2.0, 1.0);
        assert!(physical.is_finite_positive());
        assert!(physical.contains([1.0, 0.5]));
        assert!(!physical.contains([2.0, 0.5]));
        assert_eq!(physical.area(), 2.0);
    }

    #[test]
    fn triangle_density_is_exact_for_one_metre_triangle_at_1024_px_per_metre() {
        let spec = fixture_2to1();
        let triangle = TexelDensityTriangle {
            world: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            // 0.25 * 4096 px and 0.5 * 2048 px both span 1024 px for 1 m.
            uv: [[0.0, 0.0], [0.25, 0.0], [0.0, 0.5]],
        };
        let density = spec.triangle_texel_density(&triangle).unwrap();
        approx(density.px_per_m, 1024.0, DENSITY_EPSILON);
        approx(density.axis_u_px_per_m, 1024.0, DENSITY_EPSILON);
        approx(density.axis_v_px_per_m, 1024.0, DENSITY_EPSILON);
        approx(density.anisotropy, 1.0, 1e-5);
        approx(density.principal_px_per_m[0], 1024.0, DENSITY_EPSILON);
        approx(density.principal_px_per_m[1], 1024.0, DENSITY_EPSILON);
        approx(density.world_area_m2, 0.5, 1e-7);
        approx(density.uv_area, 0.5 * 1024.0 * 1024.0, 1.0);

        let raw = triangle_texel_density_px_per_m(
            triangle.world,
            [[0.0, 0.0], [1024.0, 0.0], [0.0, 1024.0]],
        )
        .unwrap();
        assert_eq!(raw, density);
    }

    #[test]
    fn anisotropy_reports_axis_densities_and_swaps_with_the_uv_axes() {
        let world = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let stretched =
            triangle_texel_density_px_per_m(world, [[0.0, 0.0], [512.0, 0.0], [0.0, 1024.0]])
                .unwrap();
        approx(stretched.axis_u_px_per_m, 512.0, DENSITY_EPSILON);
        approx(stretched.axis_v_px_per_m, 1024.0, DENSITY_EPSILON);
        approx(stretched.anisotropy, 2.0, 1e-5);
        approx(stretched.px_per_m, (512.0f32 * 1024.0).sqrt(), 1e-2);
        approx(stretched.principal_px_per_m[0], 512.0, DENSITY_EPSILON);
        approx(stretched.principal_px_per_m[1], 1024.0, DENSITY_EPSILON);

        let swapped =
            triangle_texel_density_px_per_m(world, [[0.0, 0.0], [0.0, 512.0], [1024.0, 0.0]])
                .unwrap();
        approx(swapped.axis_u_px_per_m, 1024.0, DENSITY_EPSILON);
        approx(swapped.axis_v_px_per_m, 512.0, DENSITY_EPSILON);
        approx(swapped.anisotropy, 2.0, 1e-5);
        approx(swapped.px_per_m, stretched.px_per_m, 1e-5);
    }

    #[test]
    fn sheared_charts_keep_area_density_consistent_with_principal_axes() {
        let world = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 1.0, 0.0]];
        let density =
            triangle_texel_density_px_per_m(world, [[0.0, 0.0], [1000.0, 0.0], [250.0, 1000.0]])
                .unwrap();
        approx(
            density.px_per_m,
            (density.principal_px_per_m[0] * density.principal_px_per_m[1]).sqrt(),
            1e-2,
        );
        assert!(density.anisotropy >= 1.0);
        approx(density.axis_u_px_per_m, 1000.0, 1e-2);
        approx(density.axis_v_px_per_m, 1000.0, 1e-2);
    }

    #[test]
    fn degenerate_and_non_finite_triangles_are_rejected_with_typed_errors() {
        let world = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(
            triangle_texel_density_px_per_m(world, [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
            Err(TrimSheetError::DegenerateUvTriangle { .. })
        ));
        assert!(matches!(
            triangle_texel_density_px_per_m(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            ),
            Err(TrimSheetError::DegenerateWorldTriangle { .. })
        ));
        let mut non_finite = world;
        non_finite[2][1] = f32::NAN;
        assert!(matches!(
            triangle_texel_density_px_per_m(non_finite, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            Err(TrimSheetError::NonFiniteTriangleInput { space: "world" })
        ));
        assert!(matches!(
            triangle_texel_density_px_per_m(world, [[0.0, 0.0], [1.0, 0.0], [f32::INFINITY, 1.0]]),
            Err(TrimSheetError::NonFiniteTriangleInput { space: "uv" })
        ));
    }

    #[test]
    fn summary_reports_sorted_quantiles_area_weighted_mean_and_cv() {
        let spec = square_spec();
        let triangles = [100.0, 200.0, 300.0, 400.0, 500.0]
            .into_iter()
            .map(right_triangle_at_density)
            .collect::<Vec<_>>();
        let summary = spec.summarize_texel_density(&triangles).unwrap();
        assert_eq!(summary.triangle_count, 5);
        assert_eq!(summary.min_px_per_m, 100.0);
        assert_eq!(summary.p05_px_per_m, 100.0); // nearest rank ceil(0.25) = 1
        assert_eq!(summary.median_px_per_m, 300.0);
        assert_eq!(summary.p95_px_per_m, 500.0); // nearest rank ceil(4.75) = 5
        assert_eq!(summary.max_px_per_m, 500.0);
        approx(summary.area_weighted_mean_px_per_m, 300.0, 1e-3);
        // Population standard deviation 141.421... over mean 300.
        approx(summary.area_weighted_cv, 0.471_404_5, 1e-4);
        approx(summary.total_world_area_m2, 2.5, 1e-6);
        approx(summary.median_anisotropy, 1.0, 1e-5);
        approx(summary.max_anisotropy, 1.0, 1e-5);

        assert!(matches!(
            spec.summarize_texel_density(&[]),
            Err(TrimSheetError::EmptyTriangleSet)
        ));
    }

    #[test]
    fn density_contract_reports_target_compliance_counts_and_exceptions() {
        let spec = square_spec();
        let triangles = [100.0, 200.0, 300.0, 400.0, 500.0]
            .into_iter()
            .map(right_triangle_at_density)
            .collect::<Vec<_>>();

        let mut lenient = TexelDensityContract::new(300.0);
        lenient.min_within_tolerance_fraction = 0.2;
        let report = spec.validate_texel_density(&triangles, &lenient).unwrap();
        assert!(report.passed);
        assert_eq!(report.target_px_per_m, 300.0);
        assert_eq!(report.total_triangles, 5);
        assert_eq!(report.compliant_triangles, 1);
        approx(report.compliant_fraction, 0.2, 1e-6);
        assert!(!report.all_within_tolerance);
        assert!(report.compliance_fraction_ok);
        assert_eq!(report.exceptions.len(), 4);
        assert_eq!(report.exceptions[0].triangle_index, 0);
        approx(report.exceptions[0].relative_error, -2.0 / 3.0, 1e-3);
        assert!(report.exceptions[0].outside_tolerance);

        let strict = TexelDensityContract::new(300.0);
        let report = spec.validate_texel_density(&triangles, &strict).unwrap();
        assert!(!report.passed);
        assert!(!report.compliance_fraction_ok);
        assert!(report.anisotropy_ok);

        let mut capped = TexelDensityContract::new(300.0);
        capped.min_within_tolerance_fraction = 0.01;
        capped.max_anisotropy = Some(1.0);
        let stretched = vec![
            right_triangle_at_density(300.0),
            TexelDensityTriangle {
                world: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                uv: [[0.0, 0.0], [0.15, 0.0], [0.0, 0.3]],
            },
        ];
        let report = spec.validate_texel_density(&stretched, &capped).unwrap();
        assert!(!report.anisotropy_ok);
        assert!(!report.passed);
        assert!(report.exceptions.iter().any(|e| e.exceeded_anisotropy));

        assert!(matches!(
            TexelDensityContract::new(f32::NAN).validate(&spec, &triangles),
            Err(TrimSheetError::InvalidDensityContract(_))
        ));
    }
}
