// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! 6-zone procedural strand groom synthesis, single-mesh bust hair extraction,
//! `FPGM001` binary curve serialization, and Ogawa-ready Alembic curve schema
//! JSON export.
//!
//! Space: metres, +Y up, the head faces +Z, +X is the character's left.

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};
use std::fmt::{self, Write as _};

/// Magic header for the compact little-endian binary strand curve format.
pub const FPGM_MAGIC: &[u8; 7] = b"FPGM001";
/// Current `FPGM001` binary format version.
pub const FPGM_VERSION: u32 = 1;
/// Maximum number of strands permitted in a single groom or binary payload.
pub const MAX_STRANDS: usize = 200_000;
/// Maximum number of control points permitted on a single strand.
pub const MAX_POINTS_PER_STRAND: usize = 256;

/// Relative cranial ellipsoid semi-axes scaled by `head_radius`.
pub const CRANIAL_AXES_SCALE: Vec3 = Vec3::new(0.86, 1.12, 0.98);

const FPGM_HEADER_LEN: usize = 7 + 4 + 4 + 12; // magic + version + count + color_rgb
const FPGM_STRAND_HEADER_LEN: usize = 1 + 2 + 12 + 4 + 4; // zone + count + normal + 2 radii
const SCALP_HAIRLINE_BASE: f32 = 0.04;
const SCALP_HAIRLINE_AMP: f32 = 0.38;
/// Fractional golden-angle turn (`1 - 1 / phi == GOLDEN_ANGLE / TAU`).
const GOLDEN_TURN: f64 = 0.381_966_011_250_105_1;

/// Anatomical hair growth zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GroomZone {
    Scalp,
    Eyebrows,
    UpperEyelashes,
    LowerEyelashes,
    Mustache,
    BeardStubble,
}

impl GroomZone {
    /// All six groom zones in canonical order.
    pub const ALL: [Self; 6] = [
        Self::Scalp,
        Self::Eyebrows,
        Self::UpperEyelashes,
        Self::LowerEyelashes,
        Self::Mustache,
        Self::BeardStubble,
    ];

    /// Stable snake_case identifier used in exports and diagnostics.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Scalp => "scalp",
            Self::Eyebrows => "eyebrows",
            Self::UpperEyelashes => "upper_eyelashes",
            Self::LowerEyelashes => "lower_eyelashes",
            Self::Mustache => "mustache",
            Self::BeardStubble => "beard_stubble",
        }
    }

    /// Compact numeric tag matching indices in [`AnatomicalGroom::zone_counts`].
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Scalp => 0,
            Self::Eyebrows => 1,
            Self::UpperEyelashes => 2,
            Self::LowerEyelashes => 3,
            Self::Mustache => 4,
            Self::BeardStubble => 5,
        }
    }

    /// Decodes a compact numeric zone tag.
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Scalp),
            1 => Some(Self::Eyebrows),
            2 => Some(Self::UpperEyelashes),
            3 => Some(Self::LowerEyelashes),
            4 => Some(Self::Mustache),
            5 => Some(Self::BeardStubble),
            _ => None,
        }
    }
}

/// Parametric recipe driving all six procedural groom zones.
#[derive(Clone, Debug, PartialEq)]
pub struct GroomRecipe {
    pub enable_scalp: bool,
    pub enable_eyebrows: bool,
    pub enable_eyelashes: bool,
    pub enable_mustache: bool,
    pub enable_beard: bool,
    pub scalp_strand_count: usize,
    pub eyebrow_strand_count: usize,
    pub lash_strand_count_per_lid: usize,
    pub mustache_strand_count: usize,
    pub beard_strand_count: usize,
    pub scalp_length_m: f32,
    pub curl_amp: f32,
    pub part_x: f32,
    pub whorl_pos_xz: [f32; 2],
    pub eyebrow_arch: f32,
    pub lash_lift_deg: f32,
    pub stubble_length_m: f32,
    pub color_rgb: [f32; 3],
}

impl Default for GroomRecipe {
    fn default() -> Self {
        Self {
            enable_scalp: true,
            enable_eyebrows: true,
            enable_eyelashes: true,
            enable_mustache: true,
            enable_beard: true,
            scalp_strand_count: 640,
            eyebrow_strand_count: 120,
            lash_strand_count_per_lid: 28,
            mustache_strand_count: 96,
            beard_strand_count: 240,
            scalp_length_m: 0.11,
            curl_amp: 0.008,
            part_x: -0.14,
            whorl_pos_xz: [0.05, -0.32],
            eyebrow_arch: 0.35,
            lash_lift_deg: 36.0,
            stubble_length_m: 0.003,
            color_rgb: [0.16, 0.11, 0.08],
        }
    }
}

impl GroomRecipe {
    /// Short cropped scalp hair with light 1.5 mm stubble.
    pub fn short_crop() -> Self {
        Self {
            enable_scalp: true,
            enable_eyebrows: true,
            enable_eyelashes: true,
            enable_mustache: true,
            enable_beard: true,
            scalp_strand_count: 560,
            eyebrow_strand_count: 112,
            lash_strand_count_per_lid: 26,
            mustache_strand_count: 80,
            beard_strand_count: 200,
            scalp_length_m: 0.024,
            curl_amp: 0.002,
            part_x: 0.0,
            whorl_pos_xz: [0.02, -0.30],
            eyebrow_arch: 0.28,
            lash_lift_deg: 30.0,
            stubble_length_m: 0.0015,
            color_rgb: [0.18, 0.13, 0.09],
        }
    }

    /// Medium-length swept scalp hair paired with a dense full beard.
    pub fn full_beard() -> Self {
        Self {
            enable_scalp: true,
            enable_eyebrows: true,
            enable_eyelashes: true,
            enable_mustache: true,
            enable_beard: true,
            scalp_strand_count: 680,
            eyebrow_strand_count: 132,
            lash_strand_count_per_lid: 28,
            mustache_strand_count: 140,
            beard_strand_count: 460,
            scalp_length_m: 0.095,
            curl_amp: 0.010,
            part_x: -0.18,
            whorl_pos_xz: [0.06, -0.34],
            eyebrow_arch: 0.32,
            lash_lift_deg: 34.0,
            stubble_length_m: 0.065,
            color_rgb: [0.14, 0.09, 0.06],
        }
    }
}

/// Single tapered hair strand curve anchored on the head surface.
#[derive(Clone, Debug, PartialEq)]
pub struct StrandCurve {
    pub zone: GroomZone,
    pub points: Vec<Vec3>,
    pub root_normal: Vec3,
    pub radius_root_mm: f32,
    pub radius_tip_mm: f32,
}

impl StrandCurve {
    /// Total polyline arc length in metres.
    pub fn arc_length(&self) -> f32 {
        let mut total = 0.0_f32;
        for pair in self.points.windows(2) {
            total += pair[0].distance(pair[1]);
        }
        total
    }
}

/// Errors produced when decoding an `FPGM001` binary strand pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroomBinaryError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u32),
    TooManyStrands(usize),
    InvalidColor,
    TooFewPoints { strand: usize, count: usize },
    TooManyPoints { strand: usize, count: usize },
    InvalidZone { strand: usize, zone: u8 },
    InvalidNormal { strand: usize },
    NonFiniteFloat,
    InvalidRadius { strand: usize },
    TrailingBytes(usize),
}

impl fmt::Display for GroomBinaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "FPGM001 buffer is truncated"),
            Self::BadMagic => write!(f, "invalid FPGM001 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported FPGM001 version: {v}"),
            Self::TooManyStrands(n) => write!(f, "strand count {n} exceeds limit {MAX_STRANDS}"),
            Self::InvalidColor => write!(f, "color_rgb channel out of [0.0, 1.0] range"),
            Self::TooFewPoints { strand, count } => {
                write!(f, "strand {strand} has {count} point(s); at least 2 are required")
            }
            Self::TooManyPoints { strand, count } => write!(
                f,
                "strand {strand} has {count} points, exceeding limit {MAX_POINTS_PER_STRAND}"
            ),
            Self::InvalidZone { strand, zone } => {
                write!(f, "strand {strand} has invalid zone id {zone}")
            }
            Self::InvalidNormal { strand } => {
                write!(f, "strand {strand} has degenerate or non-unit root_normal")
            }
            Self::NonFiniteFloat => write!(f, "non-finite float encountered in FPGM001 payload"),
            Self::InvalidRadius { strand } => write!(
                f,
                "strand {strand} has invalid radius (must be non-negative with root >= tip)"
            ),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing byte(s) after FPGM001 data"),
        }
    }
}

impl std::error::Error for GroomBinaryError {}

/// Complete multi-zone procedural groom anchored to an anatomical head frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnatomicalGroom {
    pub strands: Vec<StrandCurve>,
    pub color_rgb: [f32; 3],
}

/// Output of single-mesh sculpted bust hair segmentation and groom synthesis.
#[derive(Clone, Debug, PartialEq)]
pub struct BustExtractionResult {
    pub groom: AnatomicalGroom,
    pub hair_vertex_count: usize,
    pub skin_vertex_count: usize,
    pub reconstructed_scalp_points: Vec<Vec3>,
}

/// Returns the cranial ellipsoid semi-axes (metres) for a given `head_radius`.
pub fn cranial_radii(head_radius: f32) -> Vec3 {
    CRANIAL_AXES_SCALE * head_radius
}

/// Returns the left (`+X`) and right (`-X`) eyeball centers (metres).
pub fn eye_centers(head_center: Vec3, head_radius: f32) -> [Vec3; 2] {
    let x = head_radius * 0.31;
    let y = head_radius * 0.08;
    let z = head_radius * 0.81;
    [
        head_center + Vec3::new(x, y, z),
        head_center + Vec3::new(-x, y, z),
    ]
}

/// Returns the eyeball sphere radius (metres) for a given `head_radius`.
pub fn eye_radius(head_radius: f32) -> f32 {
    head_radius * 0.125
}

impl AnatomicalGroom {
    /// Generates a 6-zone anatomical groom around `(head_center, head_radius)`.
    ///
    /// **Orbital recess assumption:** Eyelash roots are anchored relative to
    /// the recessed eyeball spheres ([`eye_centers`], `z = 0.81 * head_radius`,
    /// radius `0.125 * head_radius`) at `1.06 * eye_radius`, placing them
    /// behind the smooth cranial ellipsoid front (`CRANIAL_AXES_SCALE.z =
    /// 0.98 * head_radius`). This assumes the target head mesh has carved eye
    /// sockets; uncarved smooth shells must re-seat lash roots onto the eyelid
    /// margin.
    ///
    /// Non-finite or non-positive head parameters produce an empty groom
    /// without panicking.
    pub fn generate(head_center: Vec3, head_radius: f32, recipe: &GroomRecipe) -> Self {
        let color_rgb = sanitize_color(recipe.color_rgb);
        if !head_center.is_finite() || !head_radius.is_finite() || head_radius <= 0.0 {
            return Self {
                strands: Vec::new(),
                color_rgb,
            };
        }

        let clean = sanitize_recipe(recipe);
        let mut strands = Vec::new();
        let mut rng = DetRng::new(0x5EED_6A00_4D11_C0DE);

        if clean.enable_scalp {
            let cap = remaining_capacity(strands.len(), clean.scalp_strand_count);
            generate_scalp_zone(head_center, head_radius, &clean, cap, &mut rng, &mut strands);
        }
        if clean.enable_eyebrows {
            let cap = remaining_capacity(strands.len(), clean.eyebrow_strand_count);
            generate_eyebrow_zone(head_center, head_radius, &clean, cap, &mut rng, &mut strands);
        }
        if clean.enable_eyelashes {
            let per_lid_cap =
                remaining_capacity(strands.len(), clean.lash_strand_count_per_lid.saturating_mul(4))
                    / 4;
            generate_eyelash_zones(
                head_center,
                head_radius,
                &clean,
                per_lid_cap,
                &mut rng,
                &mut strands,
            );
        }
        if clean.enable_mustache {
            let cap = remaining_capacity(strands.len(), clean.mustache_strand_count);
            generate_mustache_zone(head_center, head_radius, &clean, cap, &mut rng, &mut strands);
        }
        if clean.enable_beard {
            let cap = remaining_capacity(strands.len(), clean.beard_strand_count);
            generate_beard_zone(head_center, head_radius, &clean, cap, &mut rng, &mut strands);
        }

        Self { strands, color_rgb }
    }

    /// Counts strands in each [`GroomZone`] indexed by [`GroomZone::to_u8`].
    pub fn zone_counts(&self) -> [usize; 6] {
        let mut counts = [0_usize; 6];
        for strand in &self.strands {
            counts[usize::from(strand.zone.to_u8())] += 1;
        }
        counts
    }

    /// Encodes the groom into the compact little-endian `FPGM001` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let strand_count = self.strands.len().min(MAX_STRANDS);
        let mut estimated = FPGM_HEADER_LEN;
        for strand in self.strands.iter().take(strand_count) {
            let pt_count = strand.points.len().min(MAX_POINTS_PER_STRAND);
            estimated = estimated
                .saturating_add(FPGM_STRAND_HEADER_LEN)
                .saturating_add(pt_count.saturating_mul(12));
        }

        let mut out = Vec::with_capacity(estimated);
        out.extend_from_slice(FPGM_MAGIC);
        out.extend_from_slice(&FPGM_VERSION.to_le_bytes());
        out.extend_from_slice(&(strand_count as u32).to_le_bytes());
        for c in self.color_rgb {
            out.extend_from_slice(&c.to_le_bytes());
        }

        for strand in self.strands.iter().take(strand_count) {
            let pt_count = strand.points.len().min(MAX_POINTS_PER_STRAND);
            out.push(strand.zone.to_u8());
            out.extend_from_slice(&(pt_count as u16).to_le_bytes());
            out.extend_from_slice(&strand.root_normal.x.to_le_bytes());
            out.extend_from_slice(&strand.root_normal.y.to_le_bytes());
            out.extend_from_slice(&strand.root_normal.z.to_le_bytes());
            out.extend_from_slice(&strand.radius_root_mm.to_le_bytes());
            out.extend_from_slice(&strand.radius_tip_mm.to_le_bytes());
            for pt in strand.points.iter().take(pt_count) {
                out.extend_from_slice(&pt.x.to_le_bytes());
                out.extend_from_slice(&pt.y.to_le_bytes());
                out.extend_from_slice(&pt.z.to_le_bytes());
            }
        }

        out
    }

    /// Decodes an `FPGM001` binary buffer with strict bounds, finiteness, and
    /// trailing-byte validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GroomBinaryError> {
        let mut cursor = ByteCursor::new(bytes);

        let magic = cursor.read_bytes(FPGM_MAGIC.len())?;
        if magic != FPGM_MAGIC {
            return Err(GroomBinaryError::BadMagic);
        }

        let version = cursor.read_u32()?;
        if version != FPGM_VERSION {
            return Err(GroomBinaryError::UnsupportedVersion(version));
        }

        let strand_count = cursor.read_u32()? as usize;
        if strand_count > MAX_STRANDS {
            return Err(GroomBinaryError::TooManyStrands(strand_count));
        }

        let color_rgb = [
            cursor.read_finite_f32()?,
            cursor.read_finite_f32()?,
            cursor.read_finite_f32()?,
        ];
        if color_rgb.iter().any(|&c| !(0.0..=1.0).contains(&c)) {
            return Err(GroomBinaryError::InvalidColor);
        }

        let mut strands = Vec::with_capacity(strand_count.min(bytes.len() / FPGM_STRAND_HEADER_LEN + 1));
        for strand_idx in 0..strand_count {
            let zone_byte = cursor.read_u8()?;
            let zone = GroomZone::from_u8(zone_byte).ok_or(GroomBinaryError::InvalidZone {
                strand: strand_idx,
                zone: zone_byte,
            })?;

            let point_count = cursor.read_u16()? as usize;
            if point_count < 2 {
                return Err(GroomBinaryError::TooFewPoints {
                    strand: strand_idx,
                    count: point_count,
                });
            }
            if point_count > MAX_POINTS_PER_STRAND {
                return Err(GroomBinaryError::TooManyPoints {
                    strand: strand_idx,
                    count: point_count,
                });
            }

            let root_normal = Vec3::new(
                cursor.read_finite_f32()?,
                cursor.read_finite_f32()?,
                cursor.read_finite_f32()?,
            );
            let normal_len = root_normal.length();
            if !normal_len.is_finite() || normal_len < 1e-4 || (normal_len - 1.0).abs() > 0.05 {
                return Err(GroomBinaryError::InvalidNormal { strand: strand_idx });
            }
            let radius_root_mm = cursor.read_finite_f32()?;
            let radius_tip_mm = cursor.read_finite_f32()?;
            if radius_root_mm < 0.0 || radius_tip_mm < 0.0 || radius_root_mm < radius_tip_mm {
                return Err(GroomBinaryError::InvalidRadius { strand: strand_idx });
            }

            let needed = point_count
                .checked_mul(12)
                .ok_or(GroomBinaryError::Truncated)?;
            if cursor.remaining() < needed {
                return Err(GroomBinaryError::Truncated);
            }

            let mut points = Vec::with_capacity(point_count);
            for _ in 0..point_count {
                points.push(Vec3::new(
                    cursor.read_finite_f32()?,
                    cursor.read_finite_f32()?,
                    cursor.read_finite_f32()?,
                ));
            }

            strands.push(StrandCurve {
                zone,
                points,
                root_normal,
                radius_root_mm,
                radius_tip_mm,
            });
        }

        let trailing = cursor.remaining();
        if trailing != 0 {
            return Err(GroomBinaryError::TrailingBytes(trailing));
        }

        Ok(Self { strands, color_rgb })
    }

    /// Exports an Ogawa-ready Alembic Curves metadata JSON manifest with per-zone
    /// statistics, root/tip radii ranges, vertex counts, and world bounds.
    pub fn export_alembic_curve_schema_json(&self) -> String {
        let mut zone_strands = [0_usize; 6];
        let mut zone_verts = [0_usize; 6];
        let mut root_min = [f32::INFINITY; 6];
        let mut root_max = [f32::NEG_INFINITY; 6];
        let mut tip_min = [f32::INFINITY; 6];
        let mut tip_max = [f32::NEG_INFINITY; 6];

        let mut bounds_min = Vec3::splat(f32::INFINITY);
        let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
        let mut any_point = false;
        let mut total_verts = 0_usize;

        for strand in &self.strands {
            let idx = usize::from(strand.zone.to_u8());
            zone_strands[idx] += 1;
            zone_verts[idx] += strand.points.len();
            total_verts += strand.points.len();

            if strand.radius_root_mm.is_finite() {
                root_min[idx] = root_min[idx].min(strand.radius_root_mm);
                root_max[idx] = root_max[idx].max(strand.radius_root_mm);
            }
            if strand.radius_tip_mm.is_finite() {
                tip_min[idx] = tip_min[idx].min(strand.radius_tip_mm);
                tip_max[idx] = tip_max[idx].max(strand.radius_tip_mm);
            }

            for &pt in &strand.points {
                if pt.is_finite() {
                    bounds_min = bounds_min.min(pt);
                    bounds_max = bounds_max.max(pt);
                    any_point = true;
                }
            }
        }

        if !any_point {
            bounds_min = Vec3::ZERO;
            bounds_max = Vec3::ZERO;
        }

        let mut out = String::with_capacity(1400);
        let _ = write!(
            out,
            concat!(
                "{{\n",
                "  \"schema\": \"AbcGeom_Curve_v2\",\n",
                "  \"storage\": \"Ogawa\",\n",
                "  \"format\": \"FPGM001\",\n",
                "  \"version\": {version},\n",
                "  \"total_strands\": {total_strands},\n",
                "  \"total_vertices\": {total_verts},\n",
                "  \"color_rgb\": [{cr:.6}, {cg:.6}, {cb:.6}],\n",
                "  \"bounds\": {{\n",
                "    \"min\": [{minx:.6}, {miny:.6}, {minz:.6}],\n",
                "    \"max\": [{maxx:.6}, {maxy:.6}, {maxz:.6}]\n",
                "  }},\n",
                "  \"zones\": {{\n",
            ),
            version = FPGM_VERSION,
            total_strands = self.strands.len(),
            total_verts = total_verts,
            cr = finite_or_zero(self.color_rgb[0]),
            cg = finite_or_zero(self.color_rgb[1]),
            cb = finite_or_zero(self.color_rgb[2]),
            minx = finite_or_zero(bounds_min.x),
            miny = finite_or_zero(bounds_min.y),
            minz = finite_or_zero(bounds_min.z),
            maxx = finite_or_zero(bounds_max.x),
            maxy = finite_or_zero(bounds_max.y),
            maxz = finite_or_zero(bounds_max.z),
        );

        for (i, zone) in GroomZone::ALL.iter().enumerate() {
            let r_lo = finite_or_zero(root_min[i]);
            let r_hi = finite_or_zero(root_max[i]);
            let t_lo = finite_or_zero(tip_min[i]);
            let t_hi = finite_or_zero(tip_max[i]);
            let comma = if i + 1 < GroomZone::ALL.len() { "," } else { "" };
            let _ = write!(
                out,
                concat!(
                    "    \"{slug}\": {{\n",
                    "      \"strand_count\": {sc},\n",
                    "      \"vertex_count\": {vc},\n",
                    "      \"radius_root_mm_range\": [{r_lo:.4}, {r_hi:.4}],\n",
                    "      \"radius_tip_mm_range\": [{t_lo:.4}, {t_hi:.4}],\n",
                    "      \"basis\": \"catmull_rom\",\n",
                    "      \"type\": \"cubic\",\n",
                    "      \"periodicity\": \"non_periodic\"\n",
                    "    }}{comma}\n",
                ),
                slug = zone.slug(),
                sc = zone_strands[i],
                vc = zone_verts[i],
                r_lo = r_lo,
                r_hi = r_hi,
                t_lo = t_lo,
                t_hi = t_hi,
                comma = comma,
            );
        }

        out.push_str("  }\n}");
        out
    }
}

/// Separates hair-cap vertices from face skin on a vertex-colored sculpted bust,
/// reconstructs the underlying scalp shell, and synthesizes multi-zone strands
/// anchored directly to the extracted bust geometry.
///
/// Mismatched slice lengths and non-finite inputs are handled gracefully without
/// panicking.
pub fn extract_groom_from_sculpted_mesh(
    positions: &[Vec3],
    normals: &[Vec3],
    colors_rgb: &[[f32; 3]],
    head_center: Vec3,
    head_radius: f32,
    recipe: &GroomRecipe,
) -> BustExtractionResult {
    let fallback_color = sanitize_color(recipe.color_rgb);
    let vertex_count = positions.len().min(normals.len()).min(colors_rgb.len());
    if !head_center.is_finite() || !head_radius.is_finite() || head_radius <= 0.0 || vertex_count == 0
    {
        return BustExtractionResult {
            groom: AnatomicalGroom {
                strands: Vec::new(),
                color_rgb: fallback_color,
            },
            hair_vertex_count: 0,
            skin_vertex_count: 0,
            reconstructed_scalp_points: Vec::new(),
        };
    }

    let radii = cranial_radii(head_radius);
    let shell_thickness = head_radius * 0.025;
    let skull_clearance = (head_radius * 0.008).max(0.0005);

    let mut hair_vertex_count = 0_usize;
    let mut skin_vertex_count = 0_usize;
    let mut reconstructed_scalp_points = Vec::new();
    let mut hair_color_sum = Vec3::ZERO;

    for i in 0..vertex_count {
        let pos = positions[i];
        let raw_normal = normals[i];
        let raw_color = colors_rgb[i];
        if !pos.is_finite()
            || !raw_normal.is_finite()
            || !raw_color[0].is_finite()
            || !raw_color[1].is_finite()
            || !raw_color[2].is_finite()
        {
            continue;
        }

        let r = raw_color[0].clamp(0.0, 1.0);
        let g = raw_color[1].clamp(0.0, 1.0);
        let b = raw_color[2].clamp(0.0, 1.0);
        let nrm = raw_normal.normalize_or_zero();
        let rel = (pos - head_center) / head_radius;

        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let cb = -0.168_736 * r - 0.331_264 * g + 0.5 * b + 0.5;
        let cr = 0.5 * r - 0.418_688 * g - 0.081_312 * b + 0.5;

        let is_skin_chroma = (0.53..=0.72).contains(&cr)
            && (0.27..=0.50).contains(&cb)
            && (r - b) >= 0.08
            && luma >= 0.22;
        let in_hair_region = rel.y > 0.10 || rel.z < -0.15;
        let in_crown_cap = rel.y > 0.42 && nrm.y > 0.30;
        let is_bright_crown_hair = in_crown_cap && luma >= 0.60 && (cb <= 0.39 || cr <= 0.56);

        let is_hair = in_hair_region && (luma < 0.30 || !is_skin_chroma || is_bright_crown_hair);
        if is_hair {
            hair_vertex_count += 1;
            hair_color_sum += Vec3::new(r, g, b);

            let inward_dir = if nrm.length_squared() > 0.25 {
                nrm
            } else {
                (pos - head_center).normalize_or_zero()
            };
            let recessed = pos - inward_dir * shell_thickness;
            let scalp_pt = clamp_outside_ellipsoid(recessed, head_center, radii, skull_clearance);
            reconstructed_scalp_points.push(scalp_pt);
        } else {
            skin_vertex_count += 1;
        }
    }

    let mut clean = sanitize_recipe(recipe);
    if hair_vertex_count > 0 {
        let avg = hair_color_sum / (hair_vertex_count as f32);
        clean.color_rgb = [
            avg.x.clamp(0.0, 1.0),
            avg.y.clamp(0.0, 1.0),
            avg.z.clamp(0.0, 1.0),
        ];
    }

    let mut strands = Vec::new();
    let mut rng = DetRng::new(0xB057_EA71_5C41_0001);

    if clean.enable_scalp && !reconstructed_scalp_points.is_empty() {
        let target = remaining_capacity(strands.len(), clean.scalp_strand_count);
        generate_scalp_from_anchors(
            &reconstructed_scalp_points,
            head_center,
            head_radius,
            &clean,
            target,
            &mut rng,
            &mut strands,
        );
    }
    if clean.enable_eyebrows {
        let cap = remaining_capacity(strands.len(), clean.eyebrow_strand_count);
        generate_eyebrow_zone(head_center, head_radius, &clean, cap, &mut rng, &mut strands);
    }
    if clean.enable_eyelashes {
        let per_lid_cap =
            remaining_capacity(strands.len(), clean.lash_strand_count_per_lid.saturating_mul(4))
                / 4;
        generate_eyelash_zones(
            head_center,
            head_radius,
            &clean,
            per_lid_cap,
            &mut rng,
            &mut strands,
        );
    }
    if clean.enable_mustache {
        let cap = remaining_capacity(strands.len(), clean.mustache_strand_count);
        generate_mustache_zone(head_center, head_radius, &clean, cap, &mut rng, &mut strands);
    }
    if clean.enable_beard {
        let cap = remaining_capacity(strands.len(), clean.beard_strand_count);
        generate_beard_zone(head_center, head_radius, &clean, cap, &mut rng, &mut strands);
    }

    BustExtractionResult {
        groom: AnatomicalGroom {
            strands,
            color_rgb: clean.color_rgb,
        },
        hair_vertex_count,
        skin_vertex_count,
        reconstructed_scalp_points,
    }
}

fn scalp_hairline_y(dir: Vec3) -> f32 {
    SCALP_HAIRLINE_BASE + SCALP_HAIRLINE_AMP * dir.x.atan2(dir.z).cos()
}

/// Solves the equal-area azimuth CDF for the anatomical scalp cap
/// `y in [hairline_y(phi), 1.0]` using Newton-Raphson iterations.
fn scalp_azimuth_from_cdf(u: f32) -> f32 {
    const SPAN: f32 = 1.0 - SCALP_HAIRLINE_BASE;
    const RATIO: f32 = SCALP_HAIRLINE_AMP / SPAN;
    let target = u * TAU - PI;
    let mut phi = target;
    for _ in 0..5 {
        let err = (phi - RATIO * phi.sin()) - target;
        let deriv = 1.0 - RATIO * phi.cos();
        phi -= err / deriv;
    }
    phi
}

fn generate_scalp_zone(
    head_center: Vec3,
    head_radius: f32,
    recipe: &GroomRecipe,
    count: usize,
    rng: &mut DetRng,
    out: &mut Vec<StrandCurve>,
) {
    if count == 0 {
        return;
    }

    let radii = cranial_radii(head_radius);
    let clearance = (head_radius * 0.014).max(0.0005);
    let whorl_dir = whorl_direction(recipe.whorl_pos_xz);
    let segments = scalp_segment_count(recipe.scalp_length_m);

    // Distribute roots across the full anatomical scalp cap (crown, forehead,
    // sides, and nape) via an equal-area warped Fibonacci lattice so every
    // sample lies above the hairline without clustering on the crown.
    for idx in 0..count {
        let t = (idx as f32 + 0.5) / (count as f32);
        let u = ((idx as f64) * GOLDEN_TURN).rem_euclid(1.0) as f32;
        let phi = scalp_azimuth_from_cdf(u);
        let span = (1.0 - SCALP_HAIRLINE_BASE) - SCALP_HAIRLINE_AMP * phi.cos();
        let y = 1.0 - t * span;
        let radial = (1.0 - y * y).max(0.0).sqrt();
        let d = Vec3::new(radial * phi.sin(), y, radial * phi.cos()).normalize_or_zero();

        let jitter = Vec3::new(
            rng.next_signed_f32() * 0.035,
            rng.next_signed_f32() * 0.025,
            rng.next_signed_f32() * 0.035,
        );
        let jittered = (d + jitter).normalize_or_zero();
        let dir = if jittered.y >= scalp_hairline_y(jittered) {
            jittered
        } else {
            d
        };

        let root = head_center + dir * radii + ellipsoid_normal(dir * radii, radii) * clearance;
        let strand = build_scalp_strand(
            root,
            head_center,
            radii,
            head_radius,
            whorl_dir,
            recipe,
            segments,
            clearance,
            idx,
            rng,
        );
        out.push(strand);
    }
}

fn generate_scalp_from_anchors(
    anchors: &[Vec3],
    head_center: Vec3,
    head_radius: f32,
    recipe: &GroomRecipe,
    count: usize,
    rng: &mut DetRng,
    out: &mut Vec<StrandCurve>,
) {
    if count == 0 || anchors.is_empty() {
        return;
    }

    let radii = cranial_radii(head_radius);
    let clearance = (head_radius * 0.014).max(0.0005);
    let whorl_dir = whorl_direction(recipe.whorl_pos_xz);
    let segments = scalp_segment_count(recipe.scalp_length_m);

    for i in 0..count {
        let idx = ((i as u128 * anchors.len() as u128) / count as u128) as usize;
        let base = anchors[idx];
        let strand = build_scalp_strand(
            base,
            head_center,
            radii,
            head_radius,
            whorl_dir,
            recipe,
            segments,
            clearance,
            i,
            rng,
        );
        out.push(strand);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_scalp_strand(
    raw_root: Vec3,
    head_center: Vec3,
    radii: Vec3,
    head_radius: f32,
    whorl_dir: Vec3,
    recipe: &GroomRecipe,
    segments: usize,
    clearance: f32,
    idx: usize,
    rng: &mut DetRng,
) -> StrandCurve {
    let root = clamp_outside_ellipsoid(raw_root, head_center, radii, clearance);
    let local = root - head_center;
    let dir = Vec3::new(local.x / radii.x, local.y / radii.y, local.z / radii.z).normalize_or_zero();
    let root_normal = ellipsoid_normal(local, radii);

    // Crown whorl swirl tangent around the whorl axis.
    let from_whorl = dir - whorl_dir * dir.dot(whorl_dir);
    let angular_dist = dir.dot(whorl_dir).clamp(-1.0, 1.0).acos();
    let whorl_weight = (-(angular_dist * angular_dist) / (0.62 * 0.62)).exp();
    let radial_out = from_whorl.normalize_or_zero();
    let swirl_tan = root_normal.cross(radial_out).normalize_or_zero();
    let whorl_flow = (radial_out * 0.45 + swirl_tan * 0.89).normalize_or_zero();

    // Part-line divergence pushes hair laterally away from recipe.part_x.
    let part_dx = dir.x - recipe.part_x;
    let part_side = if part_dx >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let part_mask = if dir.z > -0.35 && dir.y > 0.35 {
        let falloff = (-(part_dx * part_dx) / (0.28 * 0.28)).exp();
        falloff * ((dir.y - 0.35) / 0.35).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let raw_part_dir = Vec3::new(part_side, -0.15, 0.10 * dir.z);
    let part_flow = project_tangent(raw_part_dir, root_normal);

    // General outward-downward comb direction projected onto the scalp tangent plane.
    let base_flow = project_tangent(Vec3::new(dir.x * 0.5, -0.85, dir.z * 0.45), root_normal);
    let initial_flow = (base_flow * (1.0 - 0.55 * whorl_weight)
        + whorl_flow * (0.85 * whorl_weight)
        + part_flow * (0.95 * part_mask))
        .normalize_or_zero();

    let length_jitter = 0.86 + 0.28 * rng.next_f32();
    let total_len = recipe.scalp_length_m * length_jitter;
    let step_len = total_len / (segments as f32);
    let curl_phase = (idx as f32) * 0.73 + rng.next_f32() * TAU;

    let mut points = Vec::with_capacity(segments + 1);
    points.push(root);

    let mut pos = root;
    let mut tangent = if initial_flow.length_squared() > 1e-6 {
        initial_flow
    } else {
        project_tangent(Vec3::NEG_Y, root_normal)
    };

    for step in 1..=segments {
        let u = (step as f32) / (segments as f32);
        let nrm = ellipsoid_normal(pos - head_center, radii);
        let gravity = Vec3::NEG_Y * (0.25 + 1.35 * u);
        let lift = nrm * (0.32 * (1.0 - u) + 0.08 * whorl_weight);
        let flow = (tangent * 0.72 + gravity * 0.48 + lift).normalize_or_zero();
        let dir_step = if flow.length_squared() > 1e-6 {
            flow
        } else {
            tangent
        };

        let side = dir_step.cross(nrm).normalize_or_zero();
        let curl_scale = recipe.curl_amp * u.sqrt();
        let curl_wave = (curl_phase + u * TAU * 1.5).sin() * curl_scale;
        let curl_lift = (curl_phase + u * TAU * 1.5).cos() * curl_scale * 0.35;

        let candidate = pos + dir_step * step_len + side * curl_wave + nrm * curl_lift;
        let clamped = clamp_outside_ellipsoid(
            candidate,
            head_center,
            radii,
            clearance + head_radius * 0.002 * u,
        );
        let moved = (clamped - pos).normalize_or_zero();
        if moved.length_squared() > 1e-6 {
            tangent = moved;
        }
        pos = clamped;
        points.push(pos);
    }

    StrandCurve {
        zone: GroomZone::Scalp,
        points,
        root_normal,
        radius_root_mm: 0.045,
        radius_tip_mm: 0.012,
    }
}

fn generate_eyebrow_zone(
    head_center: Vec3,
    head_radius: f32,
    recipe: &GroomRecipe,
    count: usize,
    rng: &mut DetRng,
    out: &mut Vec<StrandCurve>,
) {
    if count == 0 {
        return;
    }
    let radii = cranial_radii(head_radius);
    let clearance = (head_radius * 0.009).max(0.0004);
    let eye_y = head_radius * 0.08;
    let segments = 4_usize;
    let base_len = (head_radius * 0.095).clamp(0.005, 0.016);

    for i in 0..count {
        let side = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let local_idx = i / 2;
        let per_brow = (count / 2).max(1);
        let t = ((local_idx as f32 + rng.next_f32() * 0.6) / (per_brow as f32)).clamp(0.0, 1.0);

        // Arch peaks around t = 0.62 and tapers laterally.
        let arch_bump = (-(t - 0.62) * (t - 0.62) / (0.30 * 0.30)).exp();
        let band_half_h = head_radius * (0.042 * (1.0 - 0.45 * t) + 0.010);
        let band_offset = rng.next_signed_f32() * band_half_h;

        let x = side * head_radius * (0.11 + t * 0.36);
        let y = eye_y
            + head_radius * (0.215 + recipe.eyebrow_arch * 0.095 * arch_bump - 0.032 * t * t)
            + band_offset;
        let z = brow_surface_z(x, y, radii);

        let root = clamp_outside_ellipsoid(
            head_center + Vec3::new(x, y, z),
            head_center,
            radii,
            clearance,
        );
        let root_normal = ellipsoid_normal(root - head_center, radii);

        // Natural medial-to-lateral sweep: steeper upward near glabella, flatter toward tail.
        let upward_bias = if t < 0.25 {
            0.55
        } else {
            0.22 * (1.0 - t) - 0.14 * t
        };
        let sweep = project_tangent(Vec3::new(side * 0.90, upward_bias, -0.10), root_normal);
        let strand_len = base_len * (0.75 + 0.45 * (1.0 - t * 0.4)) * (0.85 + 0.30 * rng.next_f32());
        let step_len = strand_len / (segments as f32);

        let mut points = Vec::with_capacity(segments + 1);
        points.push(root);
        let mut pos = root;
        for step in 1..=segments {
            let u = (step as f32) / (segments as f32);
            let nrm = ellipsoid_normal(pos - head_center, radii);
            let dir = (sweep * 0.88 + nrm * (0.18 * (1.0 - u))).normalize_or_zero();
            pos = clamp_outside_ellipsoid(pos + dir * step_len, head_center, radii, clearance);
            points.push(pos);
        }

        out.push(StrandCurve {
            zone: GroomZone::Eyebrows,
            points,
            root_normal,
            radius_root_mm: 0.052,
            radius_tip_mm: 0.015,
        });
    }
}

/// Generates upper and lower eyelashes around both eyeball spheres.
///
/// Assumes recessed orbital sockets: roots are placed on the eyeball offset
/// sphere (`eye_center + lid_dir * (1.06 * eye_radius)`), reaching at most
/// `z = (0.81 + 0.1325) * head_radius = 0.9425 * head_radius`, which sits
/// intentionally inside the uncarved cranial ellipsoid front (`0.98 * head_radius`).
/// Strands are clamped only against the eyeball spheres, not the cranial ellipsoid.
fn generate_eyelash_zones(
    head_center: Vec3,
    head_radius: f32,
    recipe: &GroomRecipe,
    per_lid_count: usize,
    rng: &mut DetRng,
    out: &mut Vec<StrandCurve>,
) {
    if per_lid_count == 0 {
        return;
    }

    let eyes = eye_centers(head_center, head_radius);
    let r_eye = eye_radius(head_radius);
    let min_eye_clear = r_eye * 1.045;
    let lift_rad = recipe.lash_lift_deg.to_radians();
    let segments = 5_usize;
    let upper_base_len = r_eye * 0.72;
    let lower_base_len = r_eye * 0.46;

    for (eye_idx, &eye_center) in eyes.iter().enumerate() {
        let side = if eye_idx == 0 { 1.0_f32 } else { -1.0_f32 };

        for is_upper in [true, false] {
            let zone = if is_upper {
                GroomZone::UpperEyelashes
            } else {
                GroomZone::LowerEyelashes
            };
            let base_len = if is_upper {
                upper_base_len
            } else {
                lower_base_len
            };

            for i in 0..per_lid_count {
                let t = if per_lid_count == 1 {
                    0.5
                } else {
                    (i as f32) / ((per_lid_count - 1) as f32)
                };
                // Span from medial canthus (-0.82) to lateral canthus (+0.82) rad.
                let az = side * (-0.80 + 1.60 * t);
                let arch = (t * PI).sin();
                let elev = if is_upper {
                    0.06 + 0.40 * arch
                } else {
                    -0.06 - 0.34 * arch
                };

                let lid_dir = Vec3::new(
                    elev.cos() * az.sin(),
                    elev.sin(),
                    elev.cos() * az.cos(),
                )
                .normalize_or_zero();
                let root = eye_center + lid_dir * (r_eye * 1.06);
                let root_normal = lid_dir;

                let lash_len = base_len
                    * (0.68 + 0.42 * arch + 0.14 * t)
                    * (0.90 + 0.20 * rng.next_f32());
                let step_len = lash_len / (segments as f32);

                let fan = Vec3::new(side * (t - 0.42) * 0.35, 0.0, 0.0);
                let mut points = Vec::with_capacity(segments + 1);
                points.push(root);
                let mut pos = root;

                for step in 1..=segments {
                    let u = (step as f32) / (segments as f32);
                    let curl_angle = if is_upper {
                        lift_rad * (0.45 + 0.95 * u)
                    } else {
                        -lift_rad * (0.30 + 0.65 * u)
                    };
                    let dir = (Vec3::new(
                        lid_dir.x * 0.32 + fan.x,
                        curl_angle.sin(),
                        curl_angle.cos().max(0.25),
                    ))
                    .normalize_or_zero();

                    let next = pos + dir * step_len;
                    pos = clamp_outside_all_spheres(next, &eyes, min_eye_clear);
                    points.push(pos);
                }

                out.push(StrandCurve {
                    zone,
                    points,
                    root_normal,
                    radius_root_mm: if is_upper { 0.048 } else { 0.036 },
                    radius_tip_mm: if is_upper { 0.010 } else { 0.009 },
                });
            }
        }
    }
}

fn generate_mustache_zone(
    head_center: Vec3,
    head_radius: f32,
    recipe: &GroomRecipe,
    count: usize,
    rng: &mut DetRng,
    out: &mut Vec<StrandCurve>,
) {
    if count == 0 {
        return;
    }

    let radii = cranial_radii(head_radius);
    let clearance = (head_radius * 0.008).max(0.0004);
    let stache_len = (recipe.stubble_length_m * 0.55).clamp(0.001, 0.055);
    let segments = facial_segment_count(stache_len);

    for i in 0..count {
        let side = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let u_lat = rng.next_f32();
        let u_vert = rng.next_f32();

        let x = side * head_radius * (0.018 + u_lat * 0.25);
        let y = head_radius * (-0.215 - u_vert * 0.115 - u_lat * 0.035);
        let z = brow_surface_z(x, y, radii);

        let root = clamp_outside_ellipsoid(
            head_center + Vec3::new(x, y, z),
            head_center,
            radii,
            clearance,
        );
        let root_normal = ellipsoid_normal(root - head_center, radii);

        let flow = project_tangent(
            Vec3::new(side * (0.38 + 0.42 * u_lat), -0.82, 0.08),
            root_normal,
        );
        let len = stache_len * (0.72 + 0.46 * rng.next_f32());
        let step_len = len / (segments as f32);

        let mut points = Vec::with_capacity(segments + 1);
        points.push(root);
        let mut pos = root;
        for step in 1..=segments {
            let u = (step as f32) / (segments as f32);
            let nrm = ellipsoid_normal(pos - head_center, radii);
            let dir = (flow * (1.0 - 0.35 * u) + Vec3::NEG_Y * (0.55 * u) + nrm * 0.22)
                .normalize_or_zero();
            pos = clamp_outside_ellipsoid(pos + dir * step_len, head_center, radii, clearance);
            points.push(pos);
        }

        out.push(StrandCurve {
            zone: GroomZone::Mustache,
            points,
            root_normal,
            radius_root_mm: 0.060,
            radius_tip_mm: 0.018,
        });
    }
}

fn generate_beard_zone(
    head_center: Vec3,
    head_radius: f32,
    recipe: &GroomRecipe,
    count: usize,
    rng: &mut DetRng,
    out: &mut Vec<StrandCurve>,
) {
    if count == 0 {
        return;
    }

    let radii = cranial_radii(head_radius);
    let clearance = (head_radius * 0.008).max(0.0004);
    let beard_len = recipe.stubble_length_m.clamp(0.001, 0.25);
    let segments = facial_segment_count(beard_len);
    let is_long_beard = beard_len > 0.015;

    let mut placed = 0_usize;
    let mut attempts = 0_usize;
    let max_attempts = count.saturating_mul(6).max(64);
    while placed < count && attempts < max_attempts {
        attempts += 1;
        let az = rng.next_signed_f32() * 1.18;
        let y_norm = -0.92 + rng.next_f32() * 0.68;

        // Leave a natural opening around the lips and mouth corners.
        let in_mouth_opening = az.abs() < 0.36 && (-0.43..=-0.27).contains(&y_norm);
        if in_mouth_opening {
            continue;
        }

        let dir_y = y_norm.clamp(-0.98, 0.0);
        let horiz = (1.0 - dir_y * dir_y).max(0.0).sqrt();
        let dir = Vec3::new(horiz * az.sin(), dir_y, horiz * az.cos()).normalize_or_zero();
        let root = clamp_outside_ellipsoid(
            head_center + dir * radii,
            head_center,
            radii,
            clearance,
        );
        let root_normal = ellipsoid_normal(root - head_center, radii);

        // Longer growth near the chin, tapered shorter along the cheek line.
        let chin_weight = (1.0 - (az.abs() / 1.18) * 0.45).clamp(0.45, 1.0);
        let len = beard_len * chin_weight * (0.78 + 0.40 * rng.next_f32());
        let step_len = len / (segments as f32);
        let phase = rng.next_f32() * TAU;

        let mut points = Vec::with_capacity(segments + 1);
        points.push(root);
        let mut pos = root;

        for step in 1..=segments {
            let u = (step as f32) / (segments as f32);
            let nrm = ellipsoid_normal(pos - head_center, radii);
            let flow = if is_long_beard {
                Vec3::new(
                    dir.x * 0.14 * (1.0 - u),
                    -0.94,
                    0.20 * (1.0 - u) + 0.08 * dir.z,
                ) + nrm * (0.28 * (1.0 - u))
            } else {
                nrm * 0.72 + Vec3::NEG_Y * 0.42
            };
            let side = flow.cross(nrm).normalize_or_zero();
            let curl = if is_long_beard {
                (phase + u * TAU).sin() * (recipe.curl_amp * 0.6 * u.sqrt())
            } else {
                0.0
            };

            let step_dir = flow.normalize_or_zero();
            let candidate = pos + step_dir * step_len + side * curl;
            pos = clamp_outside_ellipsoid(candidate, head_center, radii, clearance);
            points.push(pos);
        }

        out.push(StrandCurve {
            zone: GroomZone::BeardStubble,
            points,
            root_normal,
            radius_root_mm: 0.068,
            radius_tip_mm: if is_long_beard { 0.020 } else { 0.045 },
        });
        placed += 1;
    }
}

fn sanitize_recipe(recipe: &GroomRecipe) -> GroomRecipe {
    let default = GroomRecipe::default();
    GroomRecipe {
        enable_scalp: recipe.enable_scalp,
        enable_eyebrows: recipe.enable_eyebrows,
        enable_eyelashes: recipe.enable_eyelashes,
        enable_mustache: recipe.enable_mustache,
        enable_beard: recipe.enable_beard,
        scalp_strand_count: recipe.scalp_strand_count.min(MAX_STRANDS),
        eyebrow_strand_count: recipe.eyebrow_strand_count.min(MAX_STRANDS),
        lash_strand_count_per_lid: recipe.lash_strand_count_per_lid.min(MAX_STRANDS / 4),
        mustache_strand_count: recipe.mustache_strand_count.min(MAX_STRANDS),
        beard_strand_count: recipe.beard_strand_count.min(MAX_STRANDS),
        scalp_length_m: finite_clamp(recipe.scalp_length_m, default.scalp_length_m, 0.002, 1.2),
        curl_amp: finite_clamp(recipe.curl_amp, default.curl_amp, 0.0, 0.08),
        part_x: finite_clamp(recipe.part_x, default.part_x, -0.5, 0.5),
        whorl_pos_xz: [
            finite_clamp(recipe.whorl_pos_xz[0], default.whorl_pos_xz[0], -0.6, 0.6),
            finite_clamp(recipe.whorl_pos_xz[1], default.whorl_pos_xz[1], -0.85, 0.6),
        ],
        eyebrow_arch: finite_clamp(recipe.eyebrow_arch, default.eyebrow_arch, 0.0, 1.0),
        lash_lift_deg: finite_clamp(recipe.lash_lift_deg, default.lash_lift_deg, 0.0, 75.0),
        stubble_length_m: finite_clamp(
            recipe.stubble_length_m,
            default.stubble_length_m,
            0.001,
            0.25,
        ),
        color_rgb: sanitize_color(recipe.color_rgb),
    }
}

fn sanitize_color(rgb: [f32; 3]) -> [f32; 3] {
    [
        finite_clamp(rgb[0], 0.16, 0.0, 1.0),
        finite_clamp(rgb[1], 0.11, 0.0, 1.0),
        finite_clamp(rgb[2], 0.08, 0.0, 1.0),
    ]
}

fn finite_clamp(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback.clamp(min, max)
    }
}

fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

fn remaining_capacity(current: usize, requested: usize) -> usize {
    MAX_STRANDS.saturating_sub(current).min(requested)
}

fn scalp_segment_count(length_m: f32) -> usize {
    let scaled = (6.0 + length_m * 48.0).round() as usize;
    scaled.clamp(5, 16)
}

fn facial_segment_count(length_m: f32) -> usize {
    let scaled = (3.0 + length_m * 90.0).round() as usize;
    scaled.clamp(3, 10)
}

fn whorl_direction(whorl_xz: [f32; 2]) -> Vec3 {
    let wx = whorl_xz[0].clamp(-0.6, 0.6);
    let wz = whorl_xz[1].clamp(-0.85, 0.6);
    let wy = (1.0 - wx * wx - wz * wz).max(0.05).sqrt();
    Vec3::new(wx, wy, wz).normalize_or_zero()
}

fn brow_surface_z(x: f32, y: f32, radii: Vec3) -> f32 {
    let q = 1.0 - (x / radii.x) * (x / radii.x) - (y / radii.y) * (y / radii.y);
    radii.z * q.max(0.04).sqrt()
}

fn ellipsoid_normal(local: Vec3, radii: Vec3) -> Vec3 {
    let n = Vec3::new(
        local.x / (radii.x * radii.x),
        local.y / (radii.y * radii.y),
        local.z / (radii.z * radii.z),
    );
    let unit = n.normalize_or_zero();
    if unit.length_squared() > 1e-6 {
        unit
    } else {
        Vec3::Y
    }
}

fn clamp_outside_ellipsoid(point: Vec3, center: Vec3, radii: Vec3, clearance: f32) -> Vec3 {
    let local = point - center;
    let scaled = Vec3::new(local.x / radii.x, local.y / radii.y, local.z / radii.z);
    let len = scaled.length();
    let min_radius = radii.x.min(radii.y).min(radii.z).max(1e-6);
    let min_scale = 1.0 + clearance / min_radius;
    if len < 1e-6 {
        return center + Vec3::new(0.0, radii.y * min_scale, 0.0);
    }
    if len < min_scale {
        return center + local * (min_scale / len);
    }
    point
}

fn clamp_outside_all_spheres(mut point: Vec3, centers: &[Vec3; 2], min_radius: f32) -> Vec3 {
    for &c in centers {
        let delta = point - c;
        let dist = delta.length();
        if dist < min_radius {
            let dir = if dist > 1e-6 { delta / dist } else { Vec3::Z };
            point = c + dir * min_radius;
        }
    }
    point
}

fn project_tangent(vec: Vec3, normal: Vec3) -> Vec3 {
    let projected = vec - normal * vec.dot(normal);
    projected.normalize_or_zero()
}

struct DetRng {
    state: u64,
}

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1_u32 << 24) as f32))
    }

    fn next_signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], GroomBinaryError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(GroomBinaryError::Truncated)?;
        let slice = self.bytes.get(self.offset..end).ok_or(GroomBinaryError::Truncated)?;
        self.offset = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, GroomBinaryError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, GroomBinaryError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, GroomBinaryError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_finite_f32(&mut self) -> Result<f32, GroomBinaryError> {
        let b = self.read_bytes(4)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() {
            return Err(GroomBinaryError::NonFiniteFloat);
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN_ANGLE: f32 = 2.399_963_2;

    fn test_head() -> (Vec3, f32) {
        (Vec3::new(0.0, 1.65, 0.0), 0.10)
    }

    fn mean_zone_length(groom: &AnatomicalGroom, zone: GroomZone) -> f32 {
        let mut sum = 0.0_f32;
        let mut count = 0_usize;
        for strand in &groom.strands {
            if strand.zone == zone {
                sum += strand.arc_length();
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / (count as f32)
        }
    }

    #[test]
    fn all_six_zones_generated_finite_and_tapered() {
        let (center, radius) = test_head();
        let recipe = GroomRecipe::default();
        let groom = AnatomicalGroom::generate(center, radius, &recipe);
        let counts = groom.zone_counts();

        for zone in GroomZone::ALL {
            assert!(
                counts[usize::from(zone.to_u8())] > 0,
                "zone {} should have non-zero strands",
                zone.slug()
            );
        }

        for strand in &groom.strands {
            assert!(strand.points.len() >= 2);
            assert!(strand.root_normal.is_finite());
            assert!(strand.radius_root_mm.is_finite() && strand.radius_tip_mm.is_finite());
            assert!(strand.radius_tip_mm > 0.0);
            assert!(strand.radius_root_mm >= strand.radius_tip_mm);
            for pt in &strand.points {
                assert!(pt.is_finite(), "non-finite point in zone {}", strand.zone.slug());
            }
        }
    }

    #[test]
    fn eyelashes_clear_eyeballs_and_upper_curls_upward() {
        let (center, radius) = test_head();
        let groom = AnatomicalGroom::generate(center, radius, &GroomRecipe::default());
        let eyes = eye_centers(center, radius);
        let r_eye = eye_radius(radius);

        let mut upper_count = 0_usize;
        let mut lower_count = 0_usize;
        for strand in &groom.strands {
            if strand.zone == GroomZone::UpperEyelashes || strand.zone == GroomZone::LowerEyelashes {
                for &pt in &strand.points {
                    for &eye in &eyes {
                        assert!(
                            pt.distance(eye) > r_eye,
                            "eyelash vertex penetrated eyeball sphere"
                        );
                    }
                }
                let root = strand.points[0];
                let tip = strand.points[strand.points.len() - 1];
                if strand.zone == GroomZone::UpperEyelashes {
                    upper_count += 1;
                    assert!(
                        tip.y > root.y,
                        "upper eyelash should curl upward (root.y={}, tip.y={})",
                        root.y,
                        tip.y
                    );
                } else {
                    lower_count += 1;
                }
            }
        }
        assert!(upper_count > 0 && lower_count > 0);
    }

    #[test]
    fn scalp_clears_cranial_ellipsoid_and_whorl_swirls() {
        let (center, radius) = test_head();
        let recipe = GroomRecipe::default();
        let groom = AnatomicalGroom::generate(center, radius, &recipe);
        let radii = cranial_radii(radius);
        let whorl_dir = whorl_direction(recipe.whorl_pos_xz);

        let mut crown_swirl_samples = 0_usize;
        for strand in &groom.strands {
            if strand.zone != GroomZone::Scalp {
                continue;
            }
            for &pt in &strand.points {
                let local = pt - center;
                let norm_d2 = (local.x / radii.x).powi(2)
                    + (local.y / radii.y).powi(2)
                    + (local.z / radii.z).powi(2);
                assert!(
                    norm_d2 > 1.0,
                    "scalp point penetrated cranial ellipsoid (d2={norm_d2})"
                );
            }

            let root_local = strand.points[0] - center;
            let root_dir =
                Vec3::new(root_local.x / radii.x, root_local.y / radii.y, root_local.z / radii.z)
                    .normalize_or_zero();
            if root_dir.dot(whorl_dir) > 0.85 {
                let from_whorl = (root_dir - whorl_dir * root_dir.dot(whorl_dir)).normalize_or_zero();
                let step_dir = (strand.points[1] - strand.points[0]).normalize_or_zero();
                let swirl_comp = from_whorl.cross(step_dir).length();
                if swirl_comp > 0.15 {
                    crown_swirl_samples += 1;
                }
            }
        }
        assert!(
            crown_swirl_samples > 0,
            "expected non-zero tangential whorl swirl near crown"
        );
    }

    #[test]
    fn scalp_roots_cover_full_hairline_region() {
        let (center, radius) = test_head();
        let radii = cranial_radii(radius);
        for recipe in [
            GroomRecipe::default(),
            GroomRecipe::short_crop(),
            GroomRecipe::full_beard(),
        ] {
            let groom = AnatomicalGroom::generate(center, radius, &recipe);
            let mut scalp_count = 0_usize;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut front_lower = 0_usize;
            let mut side_lower = 0_usize;
            let mut back_lower = 0_usize;

            for strand in &groom.strands {
                if strand.zone != GroomZone::Scalp {
                    continue;
                }
                scalp_count += 1;
                let local = strand.points[0] - center;
                let dir = Vec3::new(local.x / radii.x, local.y / radii.y, local.z / radii.z)
                    .normalize_or_zero();
                let hl = scalp_hairline_y(dir);
                assert!(
                    dir.y + 0.005 >= hl,
                    "scalp root below hairline: y={}, hairline_y={hl}",
                    dir.y
                );
                min_y = min_y.min(dir.y);
                max_y = max_y.max(dir.y);
                if dir.z > 0.5 && dir.y < 0.65 {
                    front_lower += 1;
                }
                if dir.x.abs() > 0.5 && dir.y < 0.45 {
                    side_lower += 1;
                }
                if dir.z < -0.5 && dir.y < -0.10 {
                    back_lower += 1;
                }
            }

            assert_eq!(scalp_count, recipe.scalp_strand_count);
            assert!(max_y > 0.90, "expected crown roots, got max_y={max_y}");
            assert!(min_y < -0.15, "expected nape roots, got min_y={min_y}");
            assert!(
                front_lower > 10,
                "expected forehead roots, got {front_lower}"
            );
            assert!(
                side_lower > 20,
                "expected temple/side roots, got {side_lower}"
            );
            assert!(
                back_lower > 10,
                "expected lower back roots, got {back_lower}"
            );
        }
    }

    #[test]
    fn short_crop_vs_full_beard_length_ordering() {
        let (center, radius) = test_head();
        let short_recipe = GroomRecipe::short_crop();
        let beard_recipe = GroomRecipe::full_beard();

        assert!(short_recipe.scalp_length_m < beard_recipe.scalp_length_m);
        assert!(short_recipe.stubble_length_m < beard_recipe.stubble_length_m);

        let short_groom = AnatomicalGroom::generate(center, radius, &short_recipe);
        let beard_groom = AnatomicalGroom::generate(center, radius, &beard_recipe);

        assert!(
            mean_zone_length(&short_groom, GroomZone::Scalp)
                < mean_zone_length(&beard_groom, GroomZone::Scalp)
        );
        assert!(
            mean_zone_length(&short_groom, GroomZone::BeardStubble)
                < mean_zone_length(&beard_groom, GroomZone::BeardStubble)
        );
    }

    #[test]
    fn bust_extraction_separates_hair_cap_from_skin_face() {
        let (center, radius) = test_head();
        let radii = cranial_radii(radius);

        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut colors = Vec::new();

        let n = 240_usize;
        for i in 0..n {
            let t = (i as f32 + 0.5) / (n as f32);
            let y = 1.0 - 2.0 * t;
            let radial = (1.0 - y * y).max(0.0).sqrt();
            let theta = GOLDEN_ANGLE * (i as f32);
            let d = Vec3::new(theta.cos() * radial, y, theta.sin() * radial).normalize();
            let pos = center + d * radii * 1.04;
            let nrm = ellipsoid_normal(pos - center, radii);

            let is_expected_hair = d.y > 0.35 || d.z < -0.25;
            let rgb = if is_expected_hair {
                [0.08, 0.06, 0.05]
            } else {
                [0.82, 0.64, 0.52]
            };

            positions.push(pos);
            normals.push(nrm);
            colors.push(rgb);
        }

        let res = extract_groom_from_sculpted_mesh(
            &positions,
            &normals,
            &colors,
            center,
            radius,
            &GroomRecipe::default(),
        );

        assert!(res.hair_vertex_count > 40);
        assert!(res.skin_vertex_count > 40);
        assert_eq!(res.hair_vertex_count + res.skin_vertex_count, n);
        assert_eq!(res.reconstructed_scalp_points.len(), res.hair_vertex_count);
        assert!(res.groom.zone_counts()[usize::from(GroomZone::Scalp.to_u8())] > 0);
        for &pt in &res.reconstructed_scalp_points {
            assert!(pt.is_finite());
        }
    }

    #[test]
    fn fpgm001_binary_round_trip() {
        let (center, radius) = test_head();
        let groom = AnatomicalGroom::generate(center, radius, &GroomRecipe::default());
        let bytes = groom.to_bytes();
        assert!(bytes.starts_with(FPGM_MAGIC));

        let decoded = AnatomicalGroom::from_bytes(&bytes);
        assert!(decoded.is_ok());
        let decoded = match decoded {
            Ok(g) => g,
            Err(e) => panic!("unexpected decode error: {e}"),
        };

        assert_eq!(decoded.color_rgb, groom.color_rgb);
        assert_eq!(decoded.zone_counts(), groom.zone_counts());
        assert_eq!(decoded, groom);
    }

    #[test]
    fn fpgm001_rejects_corrupt_inputs() {
        let base = AnatomicalGroom {
            strands: vec![StrandCurve {
                zone: GroomZone::Scalp,
                points: vec![Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.05, 0.02)],
                root_normal: Vec3::Y,
                radius_root_mm: 0.05,
                radius_tip_mm: 0.01,
            }],
            color_rgb: [0.2, 0.15, 0.1],
        };
        let valid = base.to_bytes();

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(AnatomicalGroom::from_bytes(&bad_magic), Err(GroomBinaryError::BadMagic));

        let mut bad_ver = valid.clone();
        bad_ver[7..11].copy_from_slice(&99_u32.to_le_bytes());
        assert_eq!(
            AnatomicalGroom::from_bytes(&bad_ver),
            Err(GroomBinaryError::UnsupportedVersion(99))
        );

        assert_eq!(
            AnatomicalGroom::from_bytes(&valid[..12]),
            Err(GroomBinaryError::Truncated)
        );
        assert_eq!(
            AnatomicalGroom::from_bytes(&valid[..valid.len() - 4]),
            Err(GroomBinaryError::Truncated)
        );

        let mut trailing = valid.clone();
        trailing.push(0xAA);
        assert_eq!(
            AnatomicalGroom::from_bytes(&trailing),
            Err(GroomBinaryError::TrailingBytes(1))
        );

        let mut bad_zone = valid.clone();
        bad_zone[FPGM_HEADER_LEN] = 99;
        assert_eq!(
            AnatomicalGroom::from_bytes(&bad_zone),
            Err(GroomBinaryError::InvalidZone { strand: 0, zone: 99 })
        );

        let mut bad_color_low = base.clone();
        bad_color_low.color_rgb[0] = -0.05;
        assert_eq!(
            AnatomicalGroom::from_bytes(&bad_color_low.to_bytes()),
            Err(GroomBinaryError::InvalidColor)
        );

        let mut bad_color_high = base.clone();
        bad_color_high.color_rgb[1] = 1.05;
        assert_eq!(
            AnatomicalGroom::from_bytes(&bad_color_high.to_bytes()),
            Err(GroomBinaryError::InvalidColor)
        );

        let mut zero_pts = base.clone();
        zero_pts.strands[0].points.clear();
        assert_eq!(
            AnatomicalGroom::from_bytes(&zero_pts.to_bytes()),
            Err(GroomBinaryError::TooFewPoints { strand: 0, count: 0 })
        );

        let mut one_pt = base.clone();
        one_pt.strands[0].points.truncate(1);
        assert_eq!(
            AnatomicalGroom::from_bytes(&one_pt.to_bytes()),
            Err(GroomBinaryError::TooFewPoints { strand: 0, count: 1 })
        );

        let mut zero_normal = base.clone();
        zero_normal.strands[0].root_normal = Vec3::ZERO;
        assert_eq!(
            AnatomicalGroom::from_bytes(&zero_normal.to_bytes()),
            Err(GroomBinaryError::InvalidNormal { strand: 0 })
        );

        let mut non_unit_normal = base.clone();
        non_unit_normal.strands[0].root_normal = Vec3::new(0.0, 1.2, 0.0);
        assert_eq!(
            AnatomicalGroom::from_bytes(&non_unit_normal.to_bytes()),
            Err(GroomBinaryError::InvalidNormal { strand: 0 })
        );

        let mut inverted_radius = base.clone();
        inverted_radius.strands[0].radius_root_mm = 0.01;
        inverted_radius.strands[0].radius_tip_mm = 0.05;
        assert_eq!(
            AnatomicalGroom::from_bytes(&inverted_radius.to_bytes()),
            Err(GroomBinaryError::InvalidRadius { strand: 0 })
        );

        let mut neg_radius = base.clone();
        neg_radius.strands[0].radius_tip_mm = -0.01;
        assert_eq!(
            AnatomicalGroom::from_bytes(&neg_radius.to_bytes()),
            Err(GroomBinaryError::InvalidRadius { strand: 0 })
        );

        let mut nan_pt = base;
        nan_pt.strands[0].points[1].y = f32::NAN;
        assert_eq!(
            AnatomicalGroom::from_bytes(&nan_pt.to_bytes()),
            Err(GroomBinaryError::NonFiniteFloat)
        );
    }

    #[test]
    fn alembic_curve_schema_json_contains_all_six_zones() {
        let (center, radius) = test_head();
        let groom = AnatomicalGroom::generate(center, radius, &GroomRecipe::default());
        let json = groom.export_alembic_curve_schema_json();

        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"schema\": \"AbcGeom_Curve_v2\""));
        assert!(json.contains("\"storage\": \"Ogawa\""));
        assert!(json.contains("\"format\": \"FPGM001\""));
        assert!(!json.contains("NaN") && !json.contains("inf"));

        let open_braces = json.chars().filter(|&c| c == '{').count();
        let close_braces = json.chars().filter(|&c| c == '}').count();
        assert_eq!(open_braces, close_braces);

        for zone in GroomZone::ALL {
            let needle = format!("\"{}\":", zone.slug());
            assert!(json.contains(&needle), "missing zone key {needle} in JSON");
        }
    }

    #[test]
    fn non_finite_head_params_and_mismatched_bust_slices_safe() {
        let recipe = GroomRecipe::default();
        assert!(AnatomicalGroom::generate(Vec3::NAN, 0.10, &recipe).strands.is_empty());
        assert!(AnatomicalGroom::generate(Vec3::ZERO, f32::NAN, &recipe).strands.is_empty());
        assert!(AnatomicalGroom::generate(Vec3::ZERO, -0.05, &recipe).strands.is_empty());

        let positions = vec![Vec3::new(0.0, 1.75, 0.0), Vec3::NAN];
        let normals = vec![Vec3::Y];
        let colors = vec![[0.1, 0.1, 0.1], [0.9, 0.7, 0.5], [0.2, 0.2, 0.2]];
        let res = extract_groom_from_sculpted_mesh(
            &positions,
            &normals,
            &colors,
            Vec3::new(0.0, 1.65, 0.0),
            0.10,
            &recipe,
        );
        assert_eq!(res.hair_vertex_count + res.skin_vertex_count, 1);
    }
}
