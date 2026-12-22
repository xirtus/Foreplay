#![forbid(unsafe_code)]
//! Engine-owned UV authoring adapter over the pinned `foil-core` crate.
//!
//! This is the first, deliberately narrow adapter: it turns triangle positions
//! and indices into per-corner UVs with optional exact texel density, then
//! reports the same per-triangle density invariant as
//! [`foreplay_ir::trim_sheet`]. No foil type appears in the public API.
//!
//! What the adapter does:
//!
//! * runs foil's seam-aware unwrap and fit-to-atlas pack (`unwrap_and_pack`);
//! * when `density_px_per_m` is `Some(d)`, runs foil's two-pass exact density
//!   path: unwrap, then `tools::run_tools(Operation::Pack)` with `density = d`;
//!   "density does not fit" is a typed error and the density is never lowered;
//! * converts foil's f64 UVs to f32 with a per-triangle orientation/area check;
//! * derives per-triangle chart ids from foil's final-UV diagnostics
//!   (`Diagnostics::faces[i].island`), not from solver-internal state;
//! * builds a deterministic receipt (FNV-1a fingerprints, no timestamps).
//!
//! Honest limits (observed upstream behaviour, kept visible here):
//!
//! * Foil packs on a 1024 grid and requires every chart to fit wholly inside
//!   one UDIM tile. Extra tiles are extra boards, not a continuous high
//!   resolution surface. A flat 4 m x 4 m, 128-triangle grid therefore fits at
//!   250 px/m with one tile, but fails at 300 px/m for `tile_count` 1..16
//!   because the single chart does not fit any tile at that density.
//! * Exact density is per-chart area only; local stretch remains, so per-face
//!   density is not guaranteed uniform on curved or non-uniform charts.
//! * Chart ids are diagnostic island ids on the final UVs. They are not
//!   persistent asset ids, and the simple unwrap API exposes no solver chart id.
//! * `TrimSheetRepack` is not implemented: foil is not a trim-sheet template
//!   assigner and this entry point takes no existing UVs to repack.
//! * `LightmapUv2` uses the same unwrap and only enforces the minimum gutter
//!   (`margin_px >= 4`, twice the default 2 px lightmapper dilation); no bake
//!   parity test is claimed here.
//! * `unwrap_and_pack` always packs into one 1024 tile; UDIM placement is only
//!   available on the exact-density `Pack` path.

use foil_core::diagnostics::Diagnostics as FoilDiagnostics;
use foil_core::tools::{self, Operation, ToolMesh, ToolRequest};
use foil_core::{MeshInput, UnwrapConfig, unwrap_and_pack};
use foreplay_ir::trim_sheet::{
    TRIM_SHEET_FORMAT_VERSION, TexelDensitySummary, TexelDensityTriangle, TrimSheetSpec,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The pinned upstream foil commit. Recorded in every receipt.
pub const FOIL_COMMIT: &str = "3a525785a23092b85a918e7f5a3b9a31217c319a";
/// The foil-core release at [`FOIL_COMMIT`].
pub const FOIL_CORE_VERSION: &str = "0.2.0";

/// Largest source vertex count accepted by foil's tool validation.
pub const MAX_SOURCE_VERTICES: usize = 6_000_000;
/// Largest source triangle count accepted by foil's tool validation.
pub const MAX_SOURCE_TRIANGLES: usize = 2_000_000;

/// Minimum gutter for the lightmap UV2 purpose: twice the default 2 px
/// lightmapper dilation radius.
pub const LIGHTMAP_MIN_MARGIN_PX: u32 = 4;

/// Same world-area floor as the `foreplay-ir` triangle texel-density invariant.
const MIN_WORLD_TRIANGLE_AREA_M2: f64 = 1e-12;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// UV channel released to the caller. This is engine-owned metadata; the
/// adapter itself writes one UV set and does not mutate an IR mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct UvChannel(pub u8);

impl UvChannel {
    /// Primary UV channel (`uv0`).
    pub const UV0: Self = Self(0);
    /// Second UV channel (`uv1`, conventionally lightmap UV2).
    pub const UV1: Self = Self(1);
}

/// What the authored UV set is for. `UniqueAtlas` and `LightmapUv2` currently
/// share the same seam-aware unwrap; `LightmapUv2` adds a minimum gutter gate.
/// `TrimSheetRepack` is recognised but not implemented in this adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UvPurpose {
    /// A unique atlas for a mesh (UV0-style authoring).
    #[default]
    UniqueAtlas,
    /// A separate lightmap UV2-style unwrap. Requires `margin_px >= 4`.
    LightmapUv2,
    /// Repacking existing trim-sheet UVs. Not implemented (typed error).
    TrimSheetRepack,
}

/// Optional foil unwrap controls exposed with engine-owned types.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UvAuthorOptions {
    /// Weld vertices at identical positions before unwrapping (foil default true).
    pub weld_positions: bool,
    /// Maximum stretch ratio before foil splits a chart (foil default 4.2).
    pub sd_limit: f64,
    /// Visibility rays cast per edge for seam cost (foil default 24).
    pub rays_per_edge: u32,
    /// Maximum recursive chart split depth (foil default 4).
    pub max_split_depth: u32,
    /// Skip foil's cleanup/relaxation passes (foil `fast_mode`).
    pub fast_mode: bool,
    /// Optional polygon/face group per input triangle. Empty means each face
    /// is its own group, matching foil's unwrap default. Length must be zero or
    /// `triangle_indices.len()`.
    pub face_groups: Vec<u32>,
    /// Optional forced seam edges as pairs of input vertex indices.
    pub forced_seams: Vec<[u32; 2]>,
}

impl Default for UvAuthorOptions {
    fn default() -> Self {
        Self {
            weld_positions: true,
            sd_limit: 4.2,
            rays_per_edge: 24,
            max_split_depth: 4,
            fast_mode: false,
            face_groups: Vec::new(),
            forced_seams: Vec::new(),
        }
    }
}

/// Engine-owned request for one UV authoring run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UvAuthorRequest {
    /// Output channel label stored in the receipt.
    pub channel: UvChannel,
    /// Authoring purpose; see [`UvPurpose`].
    pub purpose: UvPurpose,
    /// Square atlas resolution in texels, `1..=65536`.
    pub resolution: u32,
    /// Gutter between islands in texels at `resolution`. Foil represents the
    /// gutter in cells of its 1024 grid; this adapter rejects margins beyond
    /// the largest half-margin foil honours (8 cells for an unwrap pack, 32
    /// cells for an exact-density tile pack) instead of letting foil clamp.
    pub margin_px: u32,
    /// `None` = fit-to-atlas (relative island sizes preserved, one tile only).
    /// `Some(px_per_m)` = exact density through foil's `tools::Pack`. A density
    /// that does not fit returns [`UvAtlasError::DensityDoesNotFit`] and is
    /// never silently lowered.
    pub density_px_per_m: Option<f64>,
    /// First UDIM tile for the exact-density pack, `1001..=1999`.
    pub tile_start: u16,
    /// Consecutive UDIM tiles for the exact-density pack, `1..=100`.
    pub tile_count: u16,
    /// Optional unwrap controls.
    pub options: UvAuthorOptions,
}

impl Default for UvAuthorRequest {
    fn default() -> Self {
        Self {
            channel: UvChannel::UV0,
            purpose: UvPurpose::UniqueAtlas,
            resolution: 1024,
            margin_px: 4,
            density_px_per_m: None,
            tile_start: 1001,
            tile_count: 1,
            options: UvAuthorOptions::default(),
        }
    }
}

/// Flag counts and aggregate numbers from foil's final-UV diagnostic pass.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UvAtlasDiagnostics {
    pub overlap_pairs: usize,
    pub close_pairs: usize,
    pub flipped_faces: usize,
    pub degenerate_faces: usize,
    pub tiny_island_faces: usize,
    pub insufficient_gap_faces: usize,
    pub stretched_faces: usize,
    /// Foil's aggregate area-derived density in px/m (resolution-scaled).
    pub foil_density_px_per_m: f64,
}

/// Deterministic receipt for one UV authoring run.
///
/// The three digests are 64-bit FNV-1a fingerprints of canonical little-endian
/// field encodings. They are stable determinism/cache-key receipts, not a
/// cryptographic content address, and the algorithm is fixed by this module.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvAuthorReceipt {
    /// Pinned foil commit that produced the UVs.
    pub foil_commit: String,
    /// Pinned foil-core release string.
    pub foil_core_version: String,
    pub channel: UvChannel,
    pub purpose: UvPurpose,
    pub resolution: u32,
    pub margin_px: u32,
    pub requested_density_px_per_m: Option<f64>,
    pub tile_start: u16,
    pub tile_count: u16,
    /// True when the two-pass exact-density `tools::Pack` path ran.
    pub exact_density_pack: bool,
    /// Fingerprint of positions and triangle indices only.
    pub input_digest: u64,
    /// Fingerprint of the full request fields (channel, purpose, options).
    pub request_digest: u64,
    /// Fingerprint of input digest + request digest (cache-key style).
    pub config_digest: u64,
    /// Fingerprint of the emitted per-corner f32 UVs in input triangle order.
    pub uv_digest: u64,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub corner_count: usize,
    /// Number of final-UV diagnostic islands (chart ids are 0-based indices
    /// into this count, ordered by first occurrence).
    pub chart_count: usize,
    /// Sum of input triangle world areas in square metres.
    pub world_area_m2: f32,
    /// Sum of triangle UV areas in squared atlas pixels (all UDIM tiles).
    pub uv_area_px2: f32,
    /// `uv_area_px2 / (resolution^2 * tile_count)`; fraction of the requested
    /// tile area covered by UV triangles.
    pub coverage: f32,
    /// Per-triangle texel-density summary from the `foreplay-ir` invariant at
    /// the request resolution (UVs are normalized tile coordinates).
    pub density: TexelDensitySummary,
    /// Counts from foil diagnostics on the final f32-rounded UVs.
    pub diagnostics: UvAtlasDiagnostics,
    /// True when every emitted UV stayed finite and every UV triangle kept a
    /// non-zero signed area after conversion to f32.
    pub float32_roundtrip: bool,
}

/// Authored UV data and its receipt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvAuthorResult {
    /// One UV per input triangle corner, in input order:
    /// `corner_uvs[3 * i + c]` belongs to `triangle_indices[i][c]`.
    pub corner_uvs: Vec<[f32; 2]>,
    /// One 0-based diagnostic chart/island id per input triangle, in input
    /// order. These are foil diagnostic island ids on the final UVs, not
    /// persistent asset ids; see the module docs.
    pub chart_ids: Vec<u32>,
    pub receipt: UvAuthorReceipt,
}

/// Typed failures of the UV authoring adapter.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum UvAtlasError {
    #[error(
        "positions must contain at least one vertex and triangle_indices at least one triangle"
    )]
    EmptyMesh,
    #[error("position {vertex_index} contains a non-finite coordinate")]
    NonFinitePosition { vertex_index: usize },
    #[error("position {vertex_index} did not round-trip f32 -> f64 -> f32")]
    PositionRoundTripFailed { vertex_index: usize },
    #[error(
        "triangle {triangle_index} references vertex {vertex_index}, but the mesh has {vertex_count} vertices"
    )]
    TriangleIndexOutOfBounds {
        triangle_index: usize,
        vertex_index: u32,
        vertex_count: usize,
    },
    #[error("triangle {triangle_index} is degenerate (world area {area_m2} m^2)")]
    DegenerateTriangle { triangle_index: usize, area_m2: f64 },
    #[error(
        "input has {vertex_count} vertices and {triangle_count} triangles; foil accepts at most {max_vertices} vertices and {max_triangles} triangles"
    )]
    InputTooLarge {
        vertex_count: usize,
        triangle_count: usize,
        max_vertices: usize,
        max_triangles: usize,
    },
    #[error("invalid UV author request: {reason}")]
    InvalidRequest { reason: String },
    #[error("UV purpose {purpose:?} is not supported by this adapter")]
    UnsupportedPurpose { purpose: UvPurpose },
    #[error("foil unwrap failed: {detail}")]
    UnwrapFailed { detail: String },
    #[error(
        "exact density {density_px_per_m} px/m does not fit {tile_count} tile(s) at {resolution} px resolution (margin {margin_px} px, tile_start {tile_start}): {detail}"
    )]
    DensityDoesNotFit {
        density_px_per_m: f64,
        resolution: u32,
        margin_px: u32,
        tile_start: u16,
        tile_count: u16,
        detail: String,
    },
    #[error("foil exact-density pack failed: {detail}")]
    DensityPackFailed { detail: String },
    #[error("foil diagnostics failed: {detail}")]
    DiagnosticsFailed { detail: String },
    #[error("triangle {triangle_index} has zero or non-finite UV area after unwrap")]
    DegenerateUvTriangle { triangle_index: usize },
    #[error("triangle {triangle_index} collapses when UVs are rounded to f32")]
    Float32Collapse { triangle_index: usize },
    #[error("foil returned an invalid UV output: {detail}")]
    InvalidFoilOutput { detail: String },
    #[error("texel density measurement failed: {detail}")]
    DensityMeasurementFailed { detail: String },
}

/// Author per-corner UVs for `positions` / `triangle_indices`.
///
/// The function is pure CPU and deterministic for a given input and request.
/// It handles every supported [`UvPurpose`] (`TrimSheetRepack` is rejected).
/// `corner_uvs[3 * i + c]` is the UV for corner `c` of input triangle `i`;
/// triangle order and triangle count are preserved exactly.
pub fn author_uv_unique_atlas(
    positions: &[[f32; 3]],
    triangle_indices: &[[u32; 3]],
    request: &UvAuthorRequest,
) -> Result<UvAuthorResult, UvAtlasError> {
    if request.purpose == UvPurpose::TrimSheetRepack {
        return Err(UvAtlasError::UnsupportedPurpose {
            purpose: request.purpose,
        });
    }
    validate_request(request, triangle_indices.len())?;
    validate_geometry(positions, triangle_indices, request)?;

    let input_digest = geometry_digest(positions, triangle_indices);
    let request_digest = request_digest(request);
    let config_digest = config_digest(input_digest, request_digest);

    let mesh = MeshInput {
        positions: positions.iter().map(|point| point.map(f64::from)).collect(),
        faces: triangle_indices
            .iter()
            .map(|triangle| triangle.map(|index| index as usize))
            .collect(),
        forced_seams: request
            .options
            .forced_seams
            .iter()
            .map(|seam| [seam[0] as usize, seam[1] as usize])
            .collect(),
        face_groups: request.options.face_groups.clone(),
    };

    let config = UnwrapConfig {
        margin_px: request.margin_px as usize,
        resolution: request.resolution as usize,
        sd_limit: request.options.sd_limit,
        rays_per_edge: request.options.rays_per_edge as usize,
        max_split_depth: request.options.max_split_depth as usize,
        fast_mode: request.options.fast_mode,
        weld_positions: request.options.weld_positions,
    };

    let (uv_output, _stats) =
        unwrap_and_pack(&mesh, &config).map_err(|detail| UvAtlasError::UnwrapFailed { detail })?;
    let unwrap_corner_uvs = corner_uvs_from_foil_output(&uv_output, &mesh)?;

    let corner_uvs_f64 = match request.density_px_per_m {
        Some(density) => {
            // Two-pass exact density: foil's unwrap seeds the chart layout and
            // its `Pack` tool rescales each chart to the requested px/m without
            // ever lowering it.
            let mut tool_mesh = ToolMesh::new(mesh.clone());
            tool_mesh.corner_uvs = unwrap_corner_uvs.iter().map(|uv| [uv[0], uv[1]]).collect();
            let mut tool_request = ToolRequest::new(Operation::Pack, vec![tool_mesh]);
            tool_request.resolution = request.resolution as usize;
            tool_request.margin_px = request.margin_px as usize;
            tool_request.weld_positions = request.options.weld_positions;
            tool_request.density = density;
            tool_request.tile_start = request.tile_start as usize;
            tool_request.tile_count = request.tile_count as usize;
            let tool_result = tools::run_tools(tool_request)
                .map_err(|detail| classify_pack_error(detail, request))?;
            let mesh_result = tool_result.meshes.into_iter().next().ok_or_else(|| {
                UvAtlasError::DensityPackFailed {
                    detail: "foil returned no mesh result".into(),
                }
            })?;
            corner_uvs_from_tool_mesh(&mesh_result, triangle_indices.len())?
        }
        None => unwrap_corner_uvs,
    };

    let corner_uvs = quantize_uvs_to_f32(&corner_uvs_f64, triangle_indices.len())?;

    let diagnostics = run_diagnostics(&mesh, &corner_uvs, request)?;
    if diagnostics.faces.len() != triangle_indices.len() {
        return Err(UvAtlasError::DiagnosticsFailed {
            detail: format!(
                "foil diagnostics returned {} faces for {} triangles",
                diagnostics.faces.len(),
                triangle_indices.len()
            ),
        });
    }
    let chart_count = diagnostics.island_count;
    let chart_ids = diagnostics
        .faces
        .iter()
        .map(|face| {
            u32::try_from(face.island).map_err(|_| UvAtlasError::DiagnosticsFailed {
                detail: format!("chart id {} does not fit u32", face.island),
            })
        })
        .collect::<Result<Vec<u32>, UvAtlasError>>()?;
    let counts = diagnostics_counts(&diagnostics);

    let density = density_summary(positions, triangle_indices, &corner_uvs, request.resolution)?;
    let tile_denominator = f64::from(request.resolution)
        * f64::from(request.resolution)
        * f64::from(request.tile_count);
    let coverage = if tile_denominator > 0.0 {
        (f64::from(density.total_uv_area) / tile_denominator) as f32
    } else {
        0.0
    };

    let receipt = UvAuthorReceipt {
        foil_commit: FOIL_COMMIT.to_owned(),
        foil_core_version: FOIL_CORE_VERSION.to_owned(),
        channel: request.channel,
        purpose: request.purpose,
        resolution: request.resolution,
        margin_px: request.margin_px,
        requested_density_px_per_m: request.density_px_per_m,
        tile_start: request.tile_start,
        tile_count: request.tile_count,
        exact_density_pack: request.density_px_per_m.is_some(),
        input_digest,
        request_digest,
        config_digest,
        uv_digest: uv_digest(&corner_uvs),
        vertex_count: positions.len(),
        triangle_count: triangle_indices.len(),
        corner_count: corner_uvs.len(),
        chart_count,
        world_area_m2: density.total_world_area_m2,
        uv_area_px2: density.total_uv_area,
        coverage,
        density: density.clone(),
        diagnostics: counts,
        float32_roundtrip: true,
    };

    Ok(UvAuthorResult {
        corner_uvs,
        chart_ids,
        receipt,
    })
}

fn validate_request(request: &UvAuthorRequest, triangle_count: usize) -> Result<(), UvAtlasError> {
    let invalid = |reason: String| UvAtlasError::InvalidRequest { reason };

    if !(1..=65_536).contains(&request.resolution) {
        return Err(invalid(format!(
            "resolution must be 1..=65536, got {}",
            request.resolution
        )));
    }
    if request.margin_px > request.resolution {
        return Err(invalid(format!(
            "margin_px {} must not exceed resolution {}",
            request.margin_px, request.resolution
        )));
    }
    let half_margin = half_margin_cells(request.margin_px, request.resolution);
    let half_margin_limit = if request.density_px_per_m.is_some() {
        32
    } else {
        8
    };
    if half_margin > half_margin_limit {
        return Err(invalid(format!(
            "margin_px {} at resolution {} needs a {} cell half-margin; foil honours at most {} cells for this pack path",
            request.margin_px, request.resolution, half_margin, half_margin_limit
        )));
    }

    match request.density_px_per_m {
        Some(density) => {
            if !density.is_finite() || density <= 0.0 {
                return Err(invalid(format!(
                    "density_px_per_m must be finite and positive when present, got {density}"
                )));
            }
        }
        None => {
            if request.tile_start != 1001 || request.tile_count != 1 {
                return Err(invalid(
                    "fit mode (density_px_per_m = None) always packs one 1024 tile; set density_px_per_m to use UDIM tiles"
                        .into(),
                ));
            }
        }
    }

    if !(1001..=1999).contains(&request.tile_start)
        || !(1..=100).contains(&request.tile_count)
        || u32::from(request.tile_start) + u32::from(request.tile_count) > 2000
    {
        return Err(invalid(format!(
            "choose 1..=100 consecutive UDIM tiles from 1001..=1999 (got tile_start {}, tile_count {})",
            request.tile_start, request.tile_count
        )));
    }

    if request.purpose == UvPurpose::LightmapUv2 && request.margin_px < LIGHTMAP_MIN_MARGIN_PX {
        return Err(invalid(format!(
            "LightmapUv2 requires margin_px >= {LIGHTMAP_MIN_MARGIN_PX} (2 x the default 2 px lightmapper dilation), got {}",
            request.margin_px
        )));
    }

    let options = &request.options;
    if !options.sd_limit.is_finite() || options.sd_limit <= 0.0 {
        return Err(invalid(format!(
            "options.sd_limit must be finite and positive (foil splits above this stretch ratio), got {}",
            options.sd_limit
        )));
    }
    if options.rays_per_edge > 4096 {
        return Err(invalid(format!(
            "options.rays_per_edge must be at most 4096, got {}",
            options.rays_per_edge
        )));
    }
    if options.max_split_depth > 32 {
        return Err(invalid(format!(
            "options.max_split_depth must be at most 32, got {}",
            options.max_split_depth
        )));
    }
    if !options.face_groups.is_empty() && options.face_groups.len() != triangle_count {
        return Err(invalid(format!(
            "options.face_groups has {} entries for {triangle_count} triangles; it must be empty or one per triangle",
            options.face_groups.len()
        )));
    }
    Ok(())
}

fn validate_geometry(
    positions: &[[f32; 3]],
    triangle_indices: &[[u32; 3]],
    request: &UvAuthorRequest,
) -> Result<(), UvAtlasError> {
    if positions.is_empty() || triangle_indices.is_empty() {
        return Err(UvAtlasError::EmptyMesh);
    }
    if positions.len() > MAX_SOURCE_VERTICES || triangle_indices.len() > MAX_SOURCE_TRIANGLES {
        return Err(UvAtlasError::InputTooLarge {
            vertex_count: positions.len(),
            triangle_count: triangle_indices.len(),
            max_vertices: MAX_SOURCE_VERTICES,
            max_triangles: MAX_SOURCE_TRIANGLES,
        });
    }
    for (vertex_index, position) in positions.iter().enumerate() {
        for coordinate in position {
            if !coordinate.is_finite() {
                return Err(UvAtlasError::NonFinitePosition { vertex_index });
            }
            // The adapter widens f32 positions to f64 for foil; check that the
            // widening loses nothing when foil's own validation/solver uses it.
            if (f64::from(*coordinate) as f32).to_bits() != coordinate.to_bits() {
                return Err(UvAtlasError::PositionRoundTripFailed { vertex_index });
            }
        }
    }

    let vertex_count = positions.len();
    for (triangle_index, triangle) in triangle_indices.iter().enumerate() {
        for &vertex_index in triangle {
            let index = usize::try_from(vertex_index).map_err(|_| {
                UvAtlasError::TriangleIndexOutOfBounds {
                    triangle_index,
                    vertex_index,
                    vertex_count,
                }
            })?;
            if index >= vertex_count {
                return Err(UvAtlasError::TriangleIndexOutOfBounds {
                    triangle_index,
                    vertex_index,
                    vertex_count,
                });
            }
        }
        let a = positions[triangle[0] as usize];
        let b = positions[triangle[1] as usize];
        let c = positions[triangle[2] as usize];
        let area_m2 = world_triangle_area(a, b, c);
        if !area_m2.is_finite() || area_m2 <= MIN_WORLD_TRIANGLE_AREA_M2 {
            return Err(UvAtlasError::DegenerateTriangle {
                triangle_index,
                area_m2,
            });
        }
    }

    for (seam_index, seam) in request.options.forced_seams.iter().enumerate() {
        for &vertex_index in seam {
            if usize::try_from(vertex_index).map_or(true, |index| index >= vertex_count) {
                return Err(UvAtlasError::InvalidRequest {
                    reason: format!(
                        "options.forced_seams[{seam_index}] references vertex {vertex_index}, but the mesh has {vertex_count} vertices"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn half_margin_cells(margin_px: u32, resolution: u32) -> u64 {
    let cells = (u64::from(margin_px) * 1024).div_ceil(u64::from(resolution));
    cells.div_ceil(2).max(1)
}

fn world_triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f64 {
    let a = a.map(f64::from);
    let b = b.map(f64::from);
    let c = c.map(f64::from);
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
}

fn signed_uv_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

fn corner_uvs_from_foil_output(
    output: &foil_core::UvOutput,
    mesh: &MeshInput,
) -> Result<Vec<[f64; 2]>, UvAtlasError> {
    if output.face_uvs.len() != mesh.faces.len() || output.face_positions.len() != mesh.faces.len()
    {
        return Err(UvAtlasError::InvalidFoilOutput {
            detail: format!(
                "foil returned {} face_uvs and {} face_positions for {} input triangles",
                output.face_uvs.len(),
                output.face_positions.len(),
                mesh.faces.len()
            ),
        });
    }
    let mut corner_uvs = Vec::with_capacity(mesh.faces.len().saturating_mul(3));
    for (face_index, (positions, uvs)) in output
        .face_positions
        .iter()
        .zip(&output.face_uvs)
        .enumerate()
    {
        if *positions != mesh.faces[face_index] {
            return Err(UvAtlasError::InvalidFoilOutput {
                detail: format!(
                    "foil reordered input triangle {face_index}: expected {:?}, got {:?}",
                    mesh.faces[face_index], positions
                ),
            });
        }
        for &uv_index in uvs {
            let uv = output.uvs.get(uv_index).ok_or_else(|| {
                UvAtlasError::InvalidFoilOutput {
                    detail: format!(
                        "foil triangle {face_index} references UV {uv_index} outside {} emitted UVs",
                        output.uvs.len()
                    ),
                }
            })?;
            if !uv[0].is_finite() || !uv[1].is_finite() {
                return Err(UvAtlasError::InvalidFoilOutput {
                    detail: format!("foil triangle {face_index} has a non-finite UV"),
                });
            }
            corner_uvs.push([uv[0], uv[1]]);
        }
    }
    Ok(corner_uvs)
}

fn corner_uvs_from_tool_mesh(
    mesh_result: &foil_core::tools::MeshResult,
    triangle_count: usize,
) -> Result<Vec<[f64; 2]>, UvAtlasError> {
    if mesh_result.face_uvs.len() != triangle_count {
        return Err(UvAtlasError::InvalidFoilOutput {
            detail: format!(
                "foil Pack returned {} face_uvs for {triangle_count} input triangles",
                mesh_result.face_uvs.len()
            ),
        });
    }
    let mut corner_uvs = Vec::with_capacity(triangle_count.saturating_mul(3));
    for (face_index, uvs) in mesh_result.face_uvs.iter().enumerate() {
        for &uv_index in uvs {
            let uv = mesh_result.uvs.get(uv_index).ok_or_else(|| {
                UvAtlasError::InvalidFoilOutput {
                    detail: format!(
                        "foil Pack triangle {face_index} references UV {uv_index} outside {} emitted UVs",
                        mesh_result.uvs.len()
                    ),
                }
            })?;
            if !uv[0].is_finite() || !uv[1].is_finite() {
                return Err(UvAtlasError::InvalidFoilOutput {
                    detail: format!("foil Pack triangle {face_index} has a non-finite UV"),
                });
            }
            corner_uvs.push([uv[0], uv[1]]);
        }
    }
    Ok(corner_uvs)
}

fn quantize_uvs_to_f32(
    corner_uvs_f64: &[[f64; 2]],
    triangle_count: usize,
) -> Result<Vec<[f32; 2]>, UvAtlasError> {
    let expected =
        triangle_count
            .checked_mul(3)
            .ok_or_else(|| UvAtlasError::InvalidFoilOutput {
                detail: "triangle corner count overflows usize".into(),
            })?;
    if corner_uvs_f64.len() != expected {
        return Err(UvAtlasError::InvalidFoilOutput {
            detail: format!(
                "foil returned {} corner UVs for {triangle_count} triangles ({expected} expected)",
                corner_uvs_f64.len()
            ),
        });
    }
    let mut corner_uvs = Vec::with_capacity(expected);
    for (triangle_index, triangle) in corner_uvs_f64.chunks_exact(3).enumerate() {
        let mut rounded = [[0.0f32; 2]; 3];
        for (corner, uv) in triangle.iter().enumerate() {
            let x = uv[0] as f32;
            let y = uv[1] as f32;
            if !x.is_finite() || !y.is_finite() {
                return Err(UvAtlasError::InvalidFoilOutput {
                    detail: format!(
                        "triangle {triangle_index} has a non-finite UV after f32 rounding"
                    ),
                });
            }
            rounded[corner] = [x, y];
        }
        let before = signed_uv_area(triangle[0], triangle[1], triangle[2]);
        if !before.is_finite() || before == 0.0 {
            return Err(UvAtlasError::DegenerateUvTriangle { triangle_index });
        }
        let after = signed_uv_area(
            [f64::from(rounded[0][0]), f64::from(rounded[0][1])],
            [f64::from(rounded[1][0]), f64::from(rounded[1][1])],
            [f64::from(rounded[2][0]), f64::from(rounded[2][1])],
        );
        if !after.is_finite() || after == 0.0 || (before > 0.0) != (after > 0.0) {
            return Err(UvAtlasError::Float32Collapse { triangle_index });
        }
        corner_uvs.extend_from_slice(&rounded);
    }
    Ok(corner_uvs)
}

fn run_diagnostics(
    mesh: &MeshInput,
    corner_uvs: &[[f32; 2]],
    request: &UvAuthorRequest,
) -> Result<FoilDiagnostics, UvAtlasError> {
    let mut tool_mesh = ToolMesh::new(mesh.clone());
    tool_mesh.corner_uvs = corner_uvs
        .iter()
        .map(|uv| [f64::from(uv[0]), f64::from(uv[1])])
        .collect();
    let mut tool_request = ToolRequest::new(Operation::Diagnose, vec![tool_mesh]);
    tool_request.resolution = request.resolution as usize;
    tool_request.margin_px = request.margin_px as usize;
    tool_request.weld_positions = request.options.weld_positions;
    let tool_result = tools::run_tools(tool_request)
        .map_err(|detail| UvAtlasError::DiagnosticsFailed { detail })?;
    tool_result
        .meshes
        .into_iter()
        .next()
        .and_then(|mesh| mesh.diagnostics)
        .ok_or_else(|| UvAtlasError::DiagnosticsFailed {
            detail: "foil returned no diagnostics".into(),
        })
}

fn diagnostics_counts(diagnostics: &FoilDiagnostics) -> UvAtlasDiagnostics {
    let mut counts = UvAtlasDiagnostics {
        overlap_pairs: diagnostics.overlap_pairs,
        close_pairs: diagnostics.close_pairs,
        foil_density_px_per_m: diagnostics.density,
        ..UvAtlasDiagnostics::default()
    };
    for face in &diagnostics.faces {
        if face.flags & foil_core::diagnostics::FLIPPED != 0 {
            counts.flipped_faces += 1;
        }
        if face.flags & foil_core::diagnostics::DEGENERATE != 0 {
            counts.degenerate_faces += 1;
        }
        if face.flags & foil_core::diagnostics::TINY_ISLAND != 0 {
            counts.tiny_island_faces += 1;
        }
        if face.flags & foil_core::diagnostics::INSUFFICIENT_GAP != 0 {
            counts.insufficient_gap_faces += 1;
        }
        if face.flags & foil_core::diagnostics::STRETCHED != 0 {
            counts.stretched_faces += 1;
        }
    }
    counts
}

fn density_summary(
    positions: &[[f32; 3]],
    triangle_indices: &[[u32; 3]],
    corner_uvs: &[[f32; 2]],
    resolution: u32,
) -> Result<TexelDensitySummary, UvAtlasError> {
    let mut triangles = Vec::with_capacity(triangle_indices.len());
    for (triangle_index, triangle) in triangle_indices.iter().enumerate() {
        let base = triangle_index * 3;
        let uv = [corner_uvs[base], corner_uvs[base + 1], corner_uvs[base + 2]];
        triangles.push(TexelDensityTriangle {
            world: [
                positions[triangle[0] as usize],
                positions[triangle[1] as usize],
                positions[triangle[2] as usize],
            ],
            uv,
        });
    }
    // `summarize_texel_density` only reads the atlas pixel dimensions; this
    // throwaway spec carries the request resolution into the foreplay-ir
    // invariant without pretending to be an authored trim sheet.
    let density_carrier = TrimSheetSpec {
        format_version: TRIM_SHEET_FORMAT_VERSION,
        asset_id: "foreplay.uv_atlas.density".to_owned(),
        source_revision: None,
        pixel_width: resolution,
        pixel_height: resolution,
        physical_width_m: 1.0,
        physical_height_m: 1.0,
        target_px_per_m: None,
        udim: None,
        regions: Vec::new(),
    };
    density_carrier
        .summarize_texel_density(&triangles)
        .map_err(|error| UvAtlasError::DensityMeasurementFailed {
            detail: error.to_string(),
        })
}

fn classify_pack_error(detail: String, request: &UvAuthorRequest) -> UvAtlasError {
    if detail.contains("Cannot fit this density") {
        let density_px_per_m = match request.density_px_per_m {
            Some(density) => density,
            None => 0.0,
        };
        return UvAtlasError::DensityDoesNotFit {
            density_px_per_m,
            resolution: request.resolution,
            margin_px: request.margin_px,
            tile_start: request.tile_start,
            tile_count: request.tile_count,
            detail,
        };
    }
    if let Some(triangle_index) = parse_f32_collapse_face(&detail) {
        return UvAtlasError::Float32Collapse { triangle_index };
    }
    UvAtlasError::DensityPackFailed { detail }
}

fn parse_f32_collapse_face(detail: &str) -> Option<usize> {
    if !detail.contains("collapses at float32 precision") {
        return None;
    }
    detail
        .strip_prefix("Face ")?
        .split_whitespace()
        .next()?
        .parse::<usize>()
        .ok()
}

fn geometry_digest(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv_bytes(&mut hash, b"foreplay.uv_atlas.geometry.v1");
    fnv_u64(&mut hash, positions.len() as u64);
    for position in positions {
        for coordinate in position {
            fnv_u32(&mut hash, coordinate.to_bits());
        }
    }
    fnv_u64(&mut hash, triangles.len() as u64);
    for triangle in triangles {
        for &index in triangle {
            fnv_u32(&mut hash, index);
        }
    }
    hash
}

fn request_digest(request: &UvAuthorRequest) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv_bytes(&mut hash, b"foreplay.uv_atlas.request.v1");
    fnv_u32(&mut hash, u32::from(request.channel.0));
    fnv_u32(
        &mut hash,
        match request.purpose {
            UvPurpose::UniqueAtlas => 0,
            UvPurpose::LightmapUv2 => 1,
            UvPurpose::TrimSheetRepack => 2,
        },
    );
    fnv_u32(&mut hash, request.resolution);
    fnv_u32(&mut hash, request.margin_px);
    match request.density_px_per_m {
        Some(density) => {
            fnv_u32(&mut hash, 1);
            fnv_u64(&mut hash, density.to_bits());
        }
        None => fnv_u32(&mut hash, 0),
    }
    fnv_u32(&mut hash, u32::from(request.tile_start));
    fnv_u32(&mut hash, u32::from(request.tile_count));
    fnv_u32(&mut hash, u32::from(request.options.weld_positions));
    fnv_u64(&mut hash, request.options.sd_limit.to_bits());
    fnv_u32(&mut hash, request.options.rays_per_edge);
    fnv_u32(&mut hash, request.options.max_split_depth);
    fnv_u32(&mut hash, u32::from(request.options.fast_mode));
    fnv_u64(&mut hash, request.options.face_groups.len() as u64);
    for &group in &request.options.face_groups {
        fnv_u32(&mut hash, group);
    }
    fnv_u64(&mut hash, request.options.forced_seams.len() as u64);
    for seam in &request.options.forced_seams {
        fnv_u32(&mut hash, seam[0]);
        fnv_u32(&mut hash, seam[1]);
    }
    hash
}

fn config_digest(input_digest: u64, request_digest: u64) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv_bytes(&mut hash, b"foreplay.uv_atlas.config.v1");
    fnv_u64(&mut hash, input_digest);
    fnv_u64(&mut hash, request_digest);
    hash
}

fn uv_digest(corner_uvs: &[[f32; 2]]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    fnv_bytes(&mut hash, b"foreplay.uv_atlas.uv.f32.v1");
    for uv in corner_uvs {
        fnv_u32(&mut hash, uv[0].to_bits());
        fnv_u32(&mut hash, uv[1].to_bits());
    }
    hash
}

fn fnv_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_u32(hash: &mut u64, value: u32) {
    fnv_bytes(hash, &value.to_le_bytes());
}

fn fnv_u64(hash: &mut u64, value: u64) {
    fnv_bytes(hash, &value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_square() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
    }

    /// Flat `divisions` x `divisions` quad grid in the z = 0 plane. Returns
    /// positions, two counter-clockwise triangles per quad, and one face group
    /// per quad.
    fn quad_grid(divisions: usize, size_m: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<u32>) {
        let stride = divisions + 1;
        let mut positions = Vec::with_capacity(stride * stride);
        for y in 0..=divisions {
            for x in 0..=divisions {
                positions.push([
                    x as f32 * size_m / divisions as f32,
                    y as f32 * size_m / divisions as f32,
                    0.0,
                ]);
            }
        }
        let mut triangles = Vec::with_capacity(divisions * divisions * 2);
        let mut groups = Vec::with_capacity(divisions * divisions * 2);
        for y in 0..divisions {
            for x in 0..divisions {
                let a = (y * stride + x) as u32;
                let b = a + 1;
                let c = a + stride as u32 + 1;
                let d = a + stride as u32;
                let group = (y * divisions + x) as u32;
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
                groups.push(group);
                groups.push(group);
            }
        }
        (positions, triangles, groups)
    }

    fn unit_cube() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let positions = vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        let faces = vec![
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (positions, faces)
    }

    fn grid_request(
        density_px_per_m: Option<f64>,
        tile_count: u16,
        groups: Vec<u32>,
    ) -> UvAuthorRequest {
        UvAuthorRequest {
            density_px_per_m,
            tile_count,
            options: UvAuthorOptions {
                face_groups: groups,
                ..UvAuthorOptions::default()
            },
            ..UvAuthorRequest::default()
        }
    }

    #[test]
    fn unit_square_fit_density_is_within_five_percent_of_1024_px_per_m() {
        let (positions, triangles) = unit_square();
        let request = UvAuthorRequest::default();
        let result = author_uv_unique_atlas(&positions, &triangles, &request)
            .expect("unit square must unwrap");

        assert_eq!(result.corner_uvs.len(), 6);
        assert_eq!(result.chart_ids.len(), 2);
        assert!(result.chart_ids.iter().all(|&id| id == 0));
        assert_eq!(result.receipt.vertex_count, 4);
        assert_eq!(result.receipt.triangle_count, 2);
        assert_eq!(result.receipt.corner_count, 6);
        assert_eq!(result.receipt.chart_count, 1);
        assert_eq!(result.receipt.foil_commit, FOIL_COMMIT);
        assert_eq!(result.receipt.foil_core_version, FOIL_CORE_VERSION);
        assert!(!result.receipt.exact_density_pack);
        assert!(result.receipt.float32_roundtrip);
        assert_eq!(result.receipt.diagnostics.overlap_pairs, 0);
        assert_eq!(result.receipt.diagnostics.flipped_faces, 0);
        assert_eq!(result.receipt.diagnostics.degenerate_faces, 0);

        let density = &result.receipt.density;
        assert_eq!(density.triangle_count, 2);
        assert!((density.total_world_area_m2 - 1.0).abs() < 1e-6);
        // Foil's fit pack leaves about 5.3% of the board unused on this fixture,
        // so the measured density is 996.356 px/m: 2.7% below the 1024 px/m
        // resolution. That misses a 2% gate but passes the default 5%
        // `TexelDensityContract`; exact density is covered by the next test.
        let relative_error = (density.area_weighted_mean_px_per_m - 1024.0).abs() / 1024.0;
        assert!(
            relative_error < 0.05,
            "unit-square fit density {:.3} px/m is not within 5% of 1024 px/m",
            density.area_weighted_mean_px_per_m
        );
        assert!((density.area_weighted_mean_px_per_m - 996.356).abs() < 1.0);
        assert!(density.median_px_per_m > 990.0);
        assert!(density.max_anisotropy < 1.01);
        for uv in &result.corner_uvs {
            assert!(uv[0].is_finite() && uv[1].is_finite());
            assert!(
                uv[0] >= -1e-5 && uv[0] <= 1.0 + 1e-5,
                "u out of atlas: {uv:?}"
            );
            assert!(
                uv[1] >= -1e-5 && uv[1] <= 1.0 + 1e-5,
                "v out of atlas: {uv:?}"
            );
        }
    }

    #[test]
    fn unit_square_exact_density_1024_is_within_one_percent() {
        // At 1024 px resolution a 1 m square at exactly 1024 px/m would need the
        // whole atlas minus a gutter, so the exact pack cannot fit it. Using a
        // 2048 px atlas gives the same 1024 px/m target room for the margin.
        let (positions, triangles) = unit_square();
        let request = UvAuthorRequest {
            resolution: 2048,
            density_px_per_m: Some(1024.0),
            ..UvAuthorRequest::default()
        };
        let result = author_uv_unique_atlas(&positions, &triangles, &request)
            .expect("unit square at 1024 px/m with a 2048 atlas must fit");
        assert!(result.receipt.exact_density_pack);
        let density = &result.receipt.density;
        assert_eq!(density.triangle_count, 2);
        let relative_error = (density.area_weighted_mean_px_per_m - 1024.0).abs() / 1024.0;
        assert!(
            relative_error < 0.01,
            "exact density should measure near 1024 px/m, got {:.4}",
            density.area_weighted_mean_px_per_m
        );
        assert!(
            (density.min_px_per_m - 1024.0).abs() < 1.0
                && (density.max_px_per_m - 1024.0).abs() < 1.0
        );
        assert!(density.max_anisotropy < 1.01);
        assert_eq!(result.receipt.diagnostics.overlap_pairs, 0);
        assert_eq!(result.receipt.diagnostics.flipped_faces, 0);
    }

    #[test]
    fn grid_8x8_fit_matches_observed_249_px_per_m_behaviour() {
        let (positions, triangles, groups) = quad_grid(8, 4.0);
        assert_eq!(triangles.len(), 128);
        let request = grid_request(None, 1, groups);
        let result = author_uv_unique_atlas(&positions, &triangles, &request)
            .expect("flat 4 m grid must unwrap");

        assert_eq!(result.corner_uvs.len(), 128 * 3);
        assert_eq!(result.chart_ids.len(), 128);
        assert_eq!(result.receipt.triangle_count, 128);
        assert_eq!(result.receipt.corner_count, 128 * 3);
        assert_eq!(result.receipt.chart_count, 1);
        assert!(result.receipt.float32_roundtrip);
        assert_eq!(result.receipt.diagnostics.overlap_pairs, 0);
        assert_eq!(result.receipt.diagnostics.flipped_faces, 0);
        assert_eq!(result.receipt.diagnostics.degenerate_faces, 0);
        assert!((result.receipt.world_area_m2 - 16.0).abs() < 1e-3);
        assert!(
            result.receipt.coverage > 0.9 && result.receipt.coverage < 1.0,
            "unexpected fit coverage {}",
            result.receipt.coverage
        );
        let density = &result.receipt.density;
        assert!(
            (density.area_weighted_mean_px_per_m - 249.1).abs() < 6.0,
            "observed fit density should be near 249.1 px/m, got {:.3}",
            density.area_weighted_mean_px_per_m
        );
        assert!((density.min_px_per_m - density.max_px_per_m).abs() < 2.0);
    }

    #[test]
    fn grid_8x8_exact_density_250_succeeds_and_measures_250() {
        let (positions, triangles, groups) = quad_grid(8, 4.0);
        let request = grid_request(Some(250.0), 1, groups);
        let result = author_uv_unique_atlas(&positions, &triangles, &request)
            .expect("4 m grid at 250 px/m must fit one tile");

        assert!(result.receipt.exact_density_pack);
        assert_eq!(result.receipt.requested_density_px_per_m, Some(250.0));
        assert_eq!(result.receipt.triangle_count, 128);
        assert_eq!(result.receipt.corner_count, 128 * 3);
        assert_eq!(result.receipt.chart_count, 1);
        assert_eq!(result.receipt.diagnostics.overlap_pairs, 0);
        assert_eq!(result.receipt.diagnostics.flipped_faces, 0);
        let density = &result.receipt.density;
        assert_eq!(density.triangle_count, 128);
        assert!(
            (density.area_weighted_mean_px_per_m - 250.0).abs() < 0.5,
            "exact density should measure near 250 px/m, got {:.4}",
            density.area_weighted_mean_px_per_m
        );
        assert!(
            (density.min_px_per_m - 250.0).abs() < 0.5
                && (density.max_px_per_m - 250.0).abs() < 0.5
        );
        assert!(result.receipt.coverage > 0.9 && result.receipt.coverage <= 1.0);
        assert!((result.receipt.world_area_m2 - 16.0).abs() < 1e-3);
    }

    #[test]
    fn grid_8x8_exact_density_250_fits_with_extra_tiles() {
        let (positions, triangles, groups) = quad_grid(8, 4.0);
        for tile_count in [2u16, 4, 9, 16] {
            let request = grid_request(Some(250.0), tile_count, groups.clone());
            let result = author_uv_unique_atlas(&positions, &triangles, &request)
                .expect("250 px/m must fit even when extra UDIM tiles are allowed");
            assert!(result.receipt.exact_density_pack);
            assert_eq!(result.receipt.tile_count, tile_count);
            assert!(result.receipt.coverage <= 1.0);
        }
    }

    #[test]
    fn grid_8x8_exact_density_300_and_above_fails_for_one_to_sixteen_tiles() {
        let (positions, triangles, groups) = quad_grid(8, 4.0);
        for density in [300.0_f64, 350.0, 400.0, 512.0] {
            for tile_count in [1u16, 2, 4, 9, 16] {
                let request = grid_request(Some(density), tile_count, groups.clone());
                match author_uv_unique_atlas(&positions, &triangles, &request) {
                    Err(UvAtlasError::DensityDoesNotFit {
                        density_px_per_m,
                        resolution,
                        margin_px,
                        tile_start,
                        tile_count: failed_tile_count,
                        ..
                    }) => {
                        assert_eq!(density_px_per_m, density);
                        assert_eq!(resolution, 1024);
                        assert_eq!(margin_px, 4);
                        assert_eq!(tile_start, 1001);
                        assert_eq!(failed_tile_count, tile_count);
                    }
                    Err(other) => panic!(
                        "expected typed DensityDoesNotFit for {density} px/m with {tile_count} tiles, got {other:?}"
                    ),
                    Ok(_) => panic!(
                        "4 m, 128-triangle grid unexpectedly fit at {density} px/m with {tile_count} tiles; the observed foil per-tile limit must stay visible"
                    ),
                }
            }
        }
    }

    #[test]
    fn forced_seams_precut_the_4m_grid_so_300_px_per_m_fits_four_tiles() {
        let (positions, triangles, groups) = quad_grid(8, 4.0);
        // Cut along x = 2 m and y = 2 m, i.e. the grid lines at index 4.
        let mut forced_seams = Vec::new();
        for y in 0..8u32 {
            forced_seams.push([y * 9 + 4, (y + 1) * 9 + 4]);
        }
        for x in 0..8u32 {
            forced_seams.push([4 * 9 + x, 4 * 9 + x + 1]);
        }
        let mut request = grid_request(Some(300.0), 4, groups);
        request.options.forced_seams = forced_seams;
        let result = author_uv_unique_atlas(&positions, &triangles, &request)
            .expect("pre-cut 4 m grid should fit 300 px/m in four tiles");
        assert!(result.receipt.exact_density_pack);
        assert_eq!(result.receipt.triangle_count, 128);
        assert!(
            result.receipt.chart_count >= 4,
            "forced seams should cut charts, got {}",
            result.receipt.chart_count
        );
        assert!(
            (result.receipt.density.area_weighted_mean_px_per_m - 300.0).abs() < 1.0,
            "pre-cut exact density should be near 300 px/m, got {:.3}",
            result.receipt.density.area_weighted_mean_px_per_m
        );
    }

    #[test]
    fn cube_unwraps_with_all_twelve_triangles() {
        let (positions, triangles) = unit_cube();
        let result = author_uv_unique_atlas(&positions, &triangles, &UvAuthorRequest::default())
            .expect("unit cube must unwrap");
        assert_eq!(result.receipt.triangle_count, 12);
        assert_eq!(result.receipt.corner_count, 36);
        assert_eq!(result.corner_uvs.len(), 36);
        assert_eq!(result.chart_ids.len(), 12);
        assert!(result.receipt.chart_count >= 1);
        assert!(
            result
                .chart_ids
                .iter()
                .all(|&id| (id as usize) < result.receipt.chart_count)
        );
        assert_eq!(result.receipt.diagnostics.overlap_pairs, 0);
        assert_eq!(result.receipt.diagnostics.flipped_faces, 0);
        assert!((result.receipt.world_area_m2 - 6.0).abs() < 1e-4);
        assert!(result.receipt.density.area_weighted_mean_px_per_m > 0.0);
    }

    #[test]
    fn mirrored_winding_does_not_drop_or_renumber_triangles() {
        let (positions, mut triangles) = unit_square();
        triangles[1] = [0, 3, 2]; // reversed winding: a mirrored triangle
        let result = author_uv_unique_atlas(&positions, &triangles, &UvAuthorRequest::default())
            .expect("mirrored triangle input must still unwrap");
        assert_eq!(result.receipt.triangle_count, 2);
        assert_eq!(result.receipt.corner_count, 6);
        assert_eq!(result.corner_uvs.len(), 6);
        assert_eq!(result.chart_ids.len(), 2);
        assert!(result.receipt.float32_roundtrip);
    }

    #[test]
    fn triangle_soup_keeps_every_original_corner_after_weld() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let triangles = vec![[0, 1, 2], [3, 4, 5]];
        let result = author_uv_unique_atlas(&positions, &triangles, &UvAuthorRequest::default())
            .expect("duplicated corner vertices must weld and unwrap");
        assert_eq!(result.receipt.vertex_count, 6);
        assert_eq!(result.receipt.triangle_count, 2);
        assert_eq!(result.receipt.corner_count, 6);
        assert_eq!(result.corner_uvs.len(), 6);
        assert_eq!(result.chart_ids.len(), 2);
        assert_eq!(result.receipt.chart_count, 1);
    }

    #[test]
    fn repeated_runs_are_bit_identical_including_receipts() {
        let (positions, triangles, groups) = quad_grid(8, 4.0);
        for density in [None, Some(250.0)] {
            let request = grid_request(density, 1, groups.clone());
            let first = author_uv_unique_atlas(&positions, &triangles, &request)
                .expect("determinism fixture must unwrap");
            let second = author_uv_unique_atlas(&positions, &triangles, &request)
                .expect("determinism fixture must unwrap");
            assert_eq!(first.corner_uvs, second.corner_uvs);
            assert_eq!(first.chart_ids, second.chart_ids);
            assert_eq!(first.receipt, second.receipt);
            assert_eq!(first.receipt.uv_digest, second.receipt.uv_digest);
            assert_eq!(first.receipt.input_digest, second.receipt.input_digest);
            assert_eq!(first.receipt.config_digest, second.receipt.config_digest);
        }
    }

    #[test]
    fn digests_change_when_geometry_or_request_changes() {
        let (positions, triangles, groups) = quad_grid(8, 4.0);
        let request = grid_request(None, 1, groups.clone());
        let first = author_uv_unique_atlas(&positions, &triangles, &request).unwrap();

        let mut moved = positions.clone();
        moved[0][0] += 0.25;
        let moved_result = author_uv_unique_atlas(&moved, &triangles, &request).unwrap();
        assert_ne!(
            first.receipt.input_digest,
            moved_result.receipt.input_digest
        );
        assert_ne!(
            first.receipt.config_digest,
            moved_result.receipt.config_digest
        );

        let changed_request = grid_request(None, 1, groups);
        let mut changed_request = changed_request;
        changed_request.resolution = 512;
        let changed_result =
            author_uv_unique_atlas(&positions, &triangles, &changed_request).unwrap();
        assert_eq!(
            first.receipt.input_digest,
            changed_result.receipt.input_digest
        );
        assert_ne!(
            first.receipt.request_digest,
            changed_result.receipt.request_digest
        );
        assert_ne!(
            first.receipt.config_digest,
            changed_result.receipt.config_digest
        );
    }

    #[test]
    fn request_validation_returns_typed_errors() {
        let (positions, triangles) = unit_square();
        let default = UvAuthorRequest::default();

        let bad_resolution = UvAuthorRequest {
            resolution: 0,
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &bad_resolution),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let bad_density = UvAuthorRequest {
            density_px_per_m: Some(0.0),
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &bad_density),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let nan_density = UvAuthorRequest {
            density_px_per_m: Some(f64::NAN),
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &nan_density),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let extra_tile_without_density = UvAuthorRequest {
            tile_count: 2,
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &extra_tile_without_density),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let bad_tile_range = UvAuthorRequest {
            density_px_per_m: Some(250.0),
            tile_start: 1999,
            tile_count: 2,
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &bad_tile_range),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        // 20 px margin at 1024 needs a 10-cell half-margin; unwrap-fit honours 8.
        let margin_too_large = UvAuthorRequest {
            margin_px: 20,
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &margin_too_large),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let margin_above_resolution = UvAuthorRequest {
            resolution: 8,
            margin_px: 9,
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &margin_above_resolution),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let wrong_face_groups = UvAuthorRequest {
            options: UvAuthorOptions {
                face_groups: vec![0],
                ..UvAuthorOptions::default()
            },
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &wrong_face_groups),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let bad_seam = UvAuthorRequest {
            options: UvAuthorOptions {
                forced_seams: vec![[0, 99]],
                ..UvAuthorOptions::default()
            },
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &bad_seam),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let repack = UvAuthorRequest {
            purpose: UvPurpose::TrimSheetRepack,
            ..default.clone()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &repack),
            Err(UvAtlasError::UnsupportedPurpose {
                purpose: UvPurpose::TrimSheetRepack
            })
        ));
    }

    #[test]
    fn geometry_validation_returns_typed_errors() {
        let (positions, triangles) = unit_square();
        let default = UvAuthorRequest::default();

        assert!(matches!(
            author_uv_unique_atlas(&[], &[], &default),
            Err(UvAtlasError::EmptyMesh)
        ));

        let mut with_nan = positions.clone();
        with_nan[2][1] = f32::NAN;
        assert!(matches!(
            author_uv_unique_atlas(&with_nan, &triangles, &default),
            Err(UvAtlasError::NonFinitePosition { vertex_index: 2 })
        ));

        let out_of_range = vec![[0, 1, 9]];
        assert!(matches!(
            author_uv_unique_atlas(&positions, &out_of_range, &default),
            Err(UvAtlasError::TriangleIndexOutOfBounds {
                triangle_index: 0,
                vertex_index: 9,
                vertex_count: 4
            })
        ));

        let collinear = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(matches!(
            author_uv_unique_atlas(&collinear, &[[0, 1, 2]], &default),
            Err(UvAtlasError::DegenerateTriangle {
                triangle_index: 0,
                ..
            })
        ));

        let duplicate_corner = vec![[0, 1, 1]];
        assert!(matches!(
            author_uv_unique_atlas(&positions, &duplicate_corner, &default),
            Err(UvAtlasError::DegenerateTriangle {
                triangle_index: 0,
                ..
            })
        ));
    }

    #[test]
    fn lightmap_uv2_requires_at_least_four_px_margin() {
        let (positions, triangles) = unit_square();
        let too_small = UvAuthorRequest {
            channel: UvChannel::UV1,
            purpose: UvPurpose::LightmapUv2,
            margin_px: 2,
            ..UvAuthorRequest::default()
        };
        assert!(matches!(
            author_uv_unique_atlas(&positions, &triangles, &too_small),
            Err(UvAtlasError::InvalidRequest { .. })
        ));

        let accepted = UvAuthorRequest {
            channel: UvChannel::UV1,
            purpose: UvPurpose::LightmapUv2,
            margin_px: LIGHTMAP_MIN_MARGIN_PX,
            ..UvAuthorRequest::default()
        };
        let result = author_uv_unique_atlas(&positions, &triangles, &accepted)
            .expect("lightmap UV2 at the minimum margin must unwrap");
        assert_eq!(result.receipt.purpose, UvPurpose::LightmapUv2);
        assert_eq!(result.receipt.channel, UvChannel::UV1);
        assert_eq!(result.receipt.margin_px, LIGHTMAP_MIN_MARGIN_PX);
        assert_eq!(result.receipt.triangle_count, 2);
    }
}
