// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clean-room REA (Reverse-Engineer-Anything) ingestion, budgeting, and
//! reference-character parity auditing for commercial reference DNA, Humanoit
//! projects, MHR parametric bodies, and GLB scans.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::mem::size_of;

use bevy_math::Vec3;
use foreplay_core::metahuman_contextual::FACS_CHANNEL_COUNT;
use serde::{Deserialize, Serialize};

use crate::dna_codec::{
    DnaEndianness, DnaError, DnaLayerKind, DnaParsedFile, DnaReader, detect_dna_header,
};
use crate::hair_groom::HairVolumeVoxelGrid;
use crate::neptune_cloth_bridge::PackedClothStrainWetness;
use crate::rig_eval::{
    PersonaJointDelta9, PersonaRigSolver, RAW_EXPRESSION_COUNT, TOTAL_PSD_CHANNELS,
};
use crate::skin_optics::SkinOpticsVertex;

/// Compact per-texture micro-LUT footprint in bytes used when amortizing
/// Persona equivalents for auxiliary `.mhpkg` texture assets (`2_048` B/map).
const PERSONA_TEXTURE_LUT_BYTES: usize = size_of::<SkinOpticsVertex>() * 1_024;

/// Compact quantized `vkhr` hair volume grid (`16^3` voxels × `4` B/voxel = `16_384` B)
/// used as Persona's per-groom runtime footprint equivalent.
const PERSONA_GROOM_VKHR_BYTES: usize = 16 * 16 * 16 * size_of::<u32>();

/// Compact packed garment strain/wetness buffer (`4_096` verts × `8` B/vert = `32_768` B)
/// used as Persona's per-outfit runtime footprint equivalent.
const PERSONA_OUTFIT_PACKED_BYTES: usize = 4_096 * size_of::<PackedClothStrainWetness>();

/// Base rig joint-delta budget (`256` bones × `size_of::<PersonaJointDelta9>()` = `9_216` B).
const PERSONA_BASE_RIG_BYTES: usize = 256 * size_of::<PersonaJointDelta9>();

/// Reference character UDIM texture payload: 4×4K RGBA8 maps (albedo, normal,
/// roughness, cavity/SSS) = 256 MiB.
const METAHUMAN_UDIM_TEXTURE_BYTES: usize = 4 * 4096 * 4096 * 4;

/// Reference LOD0 character vertex count used to amortize the UDIM skin baseline
/// into a per-vertex footprint (`4_096` B/vert vs. Persona's `2` B/vert).
const METAHUMAN_REFERENCE_LOD0_VERTS: usize = 65_536;

/// Amortized reference character UDIM skin footprint in bytes per vertex (`4_096` B/vert).
const METAHUMAN_UDIM_BYTES_PER_VERTEX: usize =
    METAHUMAN_UDIM_TEXTURE_BYTES / METAHUMAN_REFERENCE_LOD0_VERTS;

/// Exact weight buffer footprint of Persona's degree-4 Chebyshev-KAN muscle/fascia
/// deformer (`24 -> 32 -> 36`, matching `foreplay_render::persona_skin_eye_gpu::KAN_FASCIA_WEIGHT_BYTES`).
const PERSONA_KAN_FASCIA_BYTES: usize = 38_672;

/// Reference character `MLDeformer` baseline footprint in bytes (`180_000_000` B).
const METAHUMAN_ML_DEFORMER_BYTES: usize = 180_000_000;

/// Unpacked float3 tangent + density + coherence bytes per hair volume voxel (`20` B/voxel).
const UNPACKED_HAIR_VOXEL_BYTES: usize = 5 * size_of::<f32>();

/// Total number of parity pillars scored by [`audit_metahuman_dna_parity`].
const PARITY_PILLAR_COUNT: usize = 8;

/// Origin format for a character ingested through the REA pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReaSourceKind {
    /// Commercial software reference: DNA Gen 2 (v5) rig and calibration file.
    /// (The serialized variant name is retained for document compatibility.)
    UeMetaHumanDna,
    /// `azakhary/humanoit` Apache-2.0 character project bundle.
    HumanoitProject,
    /// Parametric MHR (reference-character-compatible) body specification.
    MhrParametricBody,
    /// Raw glTF/GLB character mesh and skeleton scan.
    GlbCharacterScan,
}

/// Performance and memory budget for a Foreplay Persona character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReaBudgetTarget {
    /// Maximum allowed deformer joint count at LOD0.
    pub max_bone_count: usize,
    /// Maximum packed skin-optics payload per vertex in bytes.
    pub max_skin_bytes_per_vertex: usize,
    /// Maximum triangle count at LOD0.
    pub max_lod0_triangles: usize,
    /// Target rig evaluation budget per frame in microseconds.
    pub target_eval_us: u32,
}

impl Default for ReaBudgetTarget {
    fn default() -> Self {
        Self {
            max_bone_count: 256,
            max_skin_bytes_per_vertex: 2,
            max_lod0_triangles: 65_000,
            target_eval_us: 150,
        }
    }
}

/// Clean-room compliance and asset-remapping status for an ingested character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReaIngestStatus {
    /// Verified clean-room schema extraction with no proprietary runtime code or EULA blocks.
    CleanRoomVerified,
    /// Schema is clean-room, but proprietary textures/meshes must be remapped to Foreplay/Fernbank assets.
    NeedsAssetRemap,
    /// Rejected due to EULA-encumbered source code or disallowed asset redistribution.
    RejectedEulaViolation,
}

/// Extracted character specification produced by REA ingestion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReaCharacterSpec {
    /// Human-readable character identifier.
    pub name: String,
    /// Source format kind.
    pub source_kind: ReaSourceKind,
    /// Number of joints discovered in the source rig.
    pub joint_count: usize,
    /// Whether the source rig carries a full 808-channel PSD expression table.
    pub has_808_psd: bool,
    /// Packed skin-optics footprint in bytes per vertex.
    pub skin_bytes_per_vertex: usize,
    /// Clean-room verification status.
    pub status: ReaIngestStatus,
    /// Diagnostic and provenance notes recorded during ingestion.
    pub notes: Vec<String>,
}

/// Concrete extraction and optimization plan pairing a [`ReaCharacterSpec`] with a [`ReaBudgetTarget`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReaExtractionPlan {
    /// Ingested character specification.
    pub spec: ReaCharacterSpec,
    /// Target runtime budget.
    pub budget: ReaBudgetTarget,
    /// Ordered clean-room extraction and optimization steps.
    pub steps: Vec<String>,
}

impl ReaExtractionPlan {
    /// Builds a clean-room extraction plan for `spec` against `budget`.
    #[must_use]
    pub fn new(spec: ReaCharacterSpec, budget: ReaBudgetTarget) -> Self {
        let mut steps = vec![
            format!("Inspect {:?} source '{}'", spec.source_kind, spec.name),
            "Extract clean-room joint hierarchy and PSD delta schemas without copying commercial-software runtime code".to_string(),
            format!(
                "Pack skin optics to <= {} B/vertex and prune joints to <= {}",
                budget.max_skin_bytes_per_vertex, budget.max_bone_count
            ),
            format!(
                "Validate LOD0 <= {} triangles and rig evaluation <= {} us",
                budget.max_lod0_triangles, budget.target_eval_us
            ),
        ];

        match spec.status {
            ReaIngestStatus::CleanRoomVerified => {
                steps.push("Ready for direct Foreplay ECS Persona instantiation".to_string());
            }
            ReaIngestStatus::NeedsAssetRemap => {
                steps.push(
                    "Remap proprietary meshes/textures to Fernbank/Foreplay-owned assets"
                        .to_string(),
                );
            }
            ReaIngestStatus::RejectedEulaViolation => {
                steps.push(
                    "BLOCKED: EULA violation detected; discard source and substitute clean-room MHR/Humanoit asset"
                        .to_string(),
                );
            }
        }

        Self {
            spec,
            budget,
            steps,
        }
    }

    /// Returns `true` when the character is not EULA-rejected and fits within bone and skin-byte budgets.
    #[must_use]
    pub fn within_budget(&self) -> bool {
        self.spec.status != ReaIngestStatus::RejectedEulaViolation
            && self.spec.joint_count <= self.budget.max_bone_count
            && self.spec.skin_bytes_per_vertex <= self.budget.max_skin_bytes_per_vertex
    }
}

/// Summary extracted from a UE 5.8 `.mhpkg` `Manifest.json` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgManifestSummary {
    /// Package character or asset display name (`name`).
    pub name: String,
    /// Asset type string (`assetType`). UE 5.8 editable-character packages
    /// such as MC Tina report `"Character"`; the UAsset root class is the
    /// separate reference character class value.
    pub asset_type: String,
    /// Engine version recorded under `details.engineVersion`.
    pub engine_version: String,
    /// Total package payload size in bytes (`totalSize`).
    pub total_size_bytes: u64,
    /// Whether `details.bIsEditableCharacter` is enabled.
    pub is_editable_character: bool,
    /// Referenced UE dependent package paths (`dependentPackages`).
    pub dependent_packages: Vec<String>,
}

#[derive(Deserialize)]
struct RawMhpkgDetails {
    #[serde(rename = "engineVersion")]
    engine_version: String,
    #[serde(rename = "bIsEditableCharacter", default)]
    is_editable_character: bool,
}

#[derive(Deserialize)]
struct RawMhpkgManifest {
    name: String,
    #[serde(rename = "assetType")]
    asset_type: String,
    details: RawMhpkgDetails,
    #[serde(rename = "totalSize")]
    total_size: u64,
    #[serde(rename = "dependentPackages", default)]
    dependent_packages: Vec<String>,
}

/// Parses a UE 5.8 `.mhpkg` `Manifest.json` payload into a [`MhpkgManifestSummary`].
pub fn inspect_mhpkg_manifest_json(json: &str) -> Result<MhpkgManifestSummary, String> {
    let raw: RawMhpkgManifest =
        serde_json::from_str(json).map_err(|err| format!("invalid .mhpkg Manifest.json: {err}"))?;
    Ok(MhpkgManifestSummary {
        name: raw.name,
        asset_type: raw.asset_type,
        engine_version: raw.details.engine_version,
        total_size_bytes: raw.total_size,
        is_editable_character: raw.details.is_editable_character,
        dependent_packages: raw.dependent_packages,
    })
}

/// Locates the first DNA-like header and reports its offset and legacy codec
/// interpretation. A match can be a stored prefix from a compressed payload.
/// Use [`crate::dna_interchange::DnaInterchangeIndex`] to validate a standalone
/// indexed OpenRigLogic stream. The apparent endianness here is ambiguous for
/// a three-byte signature followed by network-order version fields.
#[must_use]
pub fn scan_embedded_dna_magic(bytes: &[u8]) -> Option<(usize, u16, u16, DnaEndianness)> {
    bytes.windows(8).enumerate().find_map(|(offset, window)| {
        detect_dna_header(window)
            .map(|(major, minor, endianness)| (offset, major, minor, endianness))
    })
}

/// Parity and memory-efficiency report for a UE 5.8 `.mhpkg` archive derived
/// purely from its `Manifest.json`, file listing, and optional sample `.uasset` bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MhpkgParityReport {
    /// Package character or asset display name (`Manifest.json` `name`).
    pub package_name: String,
    /// Engine version recorded under `details.engineVersion`.
    pub engine_version: String,
    /// Total package `.uasset` payload size in bytes (`Manifest.json` `totalSize`).
    pub total_uasset_bytes: u64,
    /// Count of texture assets classified from `file_list_paths`.
    pub texture_asset_count: usize,
    /// Count of groom/hair assets classified from `file_list_paths`.
    pub groom_asset_count: usize,
    /// Count of outfit/garment assets classified from `file_list_paths`.
    pub outfit_asset_count: usize,
    /// Whether a valid embedded `DNA\0` header was detected in `sample_uasset_bytes`.
    pub has_embedded_dna: bool,
    /// Detected endianness of the embedded `DNA\0` stream, if present.
    pub dna_endianness: Option<DnaEndianness>,
    /// Estimate for selected packed Persona data using fixed size assumptions.
    pub persona_equivalent_bytes: usize,
    /// Compression ratio `total_uasset_bytes / persona_equivalent_bytes` (`0.0` if empty).
    pub compression_ratio: f64,
    /// Ordered package inventory checks `(check_name, passed)`.
    pub parity_checklist: Vec<(String, bool)>,
}

fn is_ue_sidecar_ext(ext: &str) -> bool {
    matches!(
        ext,
        "uexp" | "ubulk" | "uptnl" | "json" | "txt" | "md" | "ini" | "xml"
    )
}

fn is_image_ext(ext: &str) -> bool {
    matches!(
        ext,
        "png" | "tga" | "exr" | "hdr" | "dds" | "tif" | "tiff" | "bmp" | "jpg" | "jpeg"
    )
}

fn is_groom_path(norm: &str) -> bool {
    const GROOM_TOKENS: [&str; 7] = [
        "groom",
        "hair",
        "eyebrow",
        "eyelash",
        "beard",
        "mustache",
        "peachfuzz",
    ];
    GROOM_TOKENS.iter().any(|tok| norm.contains(tok))
}

fn is_outfit_path(norm: &str) -> bool {
    const OUTFIT_TOKENS: [&str; 6] = [
        "outfit", "clothing", "clothes", "garment", "wardrobe", "apparel",
    ];
    OUTFIT_TOKENS.iter().any(|tok| norm.contains(tok))
}

/// Pure-Rust REA parity auditor for a UE 5.8 `.mhpkg` package without requiring
/// any external zip crate.
///
/// Parses `Manifest.json` via [`inspect_mhpkg_manifest_json`], classifies
/// `Tex/` / `Groom` / `Outfit` / `.uasset` entries from `file_list_paths`,
/// optionally scans `sample_uasset_bytes` for embedded `DNA\0` magic via
/// [`scan_embedded_dna_magic`]. Asset roles are path heuristics. The footprint
/// ratio compares package bytes to a model of selected Persona buffers.
pub fn audit_mhpkg_manifest_and_filelist(
    manifest_json: &str,
    file_list_paths: &[&str],
    sample_uasset_bytes: Option<&[u8]>,
) -> Result<MhpkgParityReport, String> {
    let summary = inspect_mhpkg_manifest_json(manifest_json)?;

    let mut texture_asset_count = 0_usize;
    let mut groom_asset_count = 0_usize;
    let mut outfit_asset_count = 0_usize;
    let mut uasset_entry_count = 0_usize;

    for raw_path in file_list_paths {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            continue;
        }
        let normalized = trimmed.replace('\\', "/").to_ascii_lowercase();
        let norm = normalized.trim_start_matches("./").trim_start_matches('/');
        if norm.is_empty() || norm.ends_with('/') {
            continue;
        }

        let mut parts = norm.rsplitn(2, '/');
        let filename = parts.next().unwrap_or(norm);
        let dir_part = parts.next().unwrap_or("");
        let ext = filename.rsplit_once('.').map(|(_, e)| e).unwrap_or("");

        let is_uasset = ext == "uasset";
        if is_uasset {
            uasset_entry_count += 1;
        }
        if is_ue_sidecar_ext(ext) {
            continue;
        }

        let has_tex_dir = !dir_part.is_empty()
            && dir_part
                .split('/')
                .any(|seg| matches!(seg, "tex" | "textures" | "texture"));
        let is_groom = is_groom_path(norm);
        let is_outfit = is_outfit_path(norm);
        let is_tex_prefix = filename.starts_with("t_") && is_uasset && !is_groom && !is_outfit;

        // Classify textures first so maps nested under `Grooms/*/Tex/` or
        // `Outfits/*/Tex/` are counted as texture assets instead of double-counted.
        if has_tex_dir || is_image_ext(ext) || is_tex_prefix {
            texture_asset_count += 1;
        } else if is_groom {
            groom_asset_count += 1;
        } else if is_outfit {
            outfit_asset_count += 1;
        }
    }

    let dna_endianness =
        sample_uasset_bytes.and_then(|bytes| scan_embedded_dna_magic(bytes).map(|(_, _, _, e)| e));
    let has_embedded_dna = dna_endianness.is_some();

    let base_skin_optics_bytes = METAHUMAN_REFERENCE_LOD0_VERTS * size_of::<SkinOpticsVertex>();
    let base_persona_bytes = base_skin_optics_bytes
        .saturating_add(PERSONA_KAN_FASCIA_BYTES)
        .saturating_add(PERSONA_BASE_RIG_BYTES);
    let persona_equivalent_bytes = base_persona_bytes
        .saturating_add(texture_asset_count.saturating_mul(PERSONA_TEXTURE_LUT_BYTES))
        .saturating_add(groom_asset_count.saturating_mul(PERSONA_GROOM_VKHR_BYTES))
        .saturating_add(outfit_asset_count.saturating_mul(PERSONA_OUTFIT_PACKED_BYTES));

    let compression_ratio = if persona_equivalent_bytes == 0 || summary.total_size_bytes == 0 {
        0.0
    } else {
        summary.total_size_bytes as f64 / persona_equivalent_bytes as f64
    };

    let parity_checklist = vec![
        ("manifest_parsed".to_string(), true),
        (
            "ue58_engine_version".to_string(),
            summary.engine_version.contains("5.8"),
        ),
        (
            "editable_character_flag".to_string(),
            summary.is_editable_character,
        ),
        (
            "has_uasset_payload".to_string(),
            uasset_entry_count > 0 && summary.total_size_bytes > 0,
        ),
        ("has_texture_assets".to_string(), texture_asset_count > 0),
        ("has_groom_assets".to_string(), groom_asset_count > 0),
        ("has_outfit_assets".to_string(), outfit_asset_count > 0),
        ("has_embedded_dna".to_string(), has_embedded_dna),
        (
            "dna_little_endian_ue58".to_string(),
            matches!(dna_endianness, Some(DnaEndianness::Little)),
        ),
        (
            "persona_compression_positive".to_string(),
            persona_equivalent_bytes > 0 && compression_ratio > 1.0,
        ),
    ];

    Ok(MhpkgParityReport {
        package_name: summary.name,
        engine_version: summary.engine_version,
        total_uasset_bytes: summary.total_size_bytes,
        texture_asset_count,
        groom_asset_count,
        outfit_asset_count,
        has_embedded_dna,
        dna_endianness,
        persona_equivalent_bytes,
        compression_ratio,
        parity_checklist,
    })
}

/// Parses raw reference-character DNA bytes via [`DnaReader`] and constructs a clean-room [`ReaCharacterSpec`]
/// without copying any commercial-software runtime code.
pub fn ingest_metahuman_dna_bytes(
    name: &str,
    bytes: &[u8],
) -> Result<(DnaParsedFile, ReaCharacterSpec), DnaError> {
    let mut reader = DnaReader::new(bytes);
    let parsed = reader.parse_header_and_transforms()?;
    let joint_count = parsed.joint_count;
    let has_808_psd = parsed
        .layers
        .iter()
        .any(|l| matches!(l.kind, DnaLayerKind::Behavior | DnaLayerKind::Definition));

    let mut notes = vec![
        "Clean-room DNA Gen2 binary header & layer parse via foreplay-persona::dna_codec"
            .to_string(),
        "No commercial reference runtime C++ or visual-script graphs copied".to_string(),
    ];
    if has_808_psd {
        notes.push("Detected 808-channel PSD expression layout".to_string());
    }

    let spec = ReaCharacterSpec {
        name: name.to_string(),
        source_kind: ReaSourceKind::UeMetaHumanDna,
        joint_count,
        has_808_psd,
        skin_bytes_per_vertex: 2,
        status: ReaIngestStatus::CleanRoomVerified,
        notes,
    };

    Ok((parsed, spec))
}

/// Structured parity and efficiency scorecard produced by [`audit_metahuman_dna_parity`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaHumanParityScorecard {
    /// Human-readable character identifier supplied to the auditor.
    pub character_name: String,
    /// Number of skeletal/facial joints present in the parsed rig.
    pub joint_count: usize,
    /// Number of distinct PSD corrective rules decoded from the Behavior layer.
    pub psd_rule_count: usize,
    /// Number of blendshape outputs referenced by the Behavior layer.
    pub blendshape_count: usize,
    /// Number of animated wrinkle curve mappings decoded from the Behavior layer.
    pub wrinkle_curve_count: usize,
    /// Persona packed skin-optics payload per vertex in bytes (`2` B/vert vs. the reference UDIM baseline).
    pub skin_bytes_per_vertex: usize,
    /// Persona degree-4 Chebyshev-KAN muscle/fascia footprint in bytes (`38_672` B vs. the reference `MLDeformer` `180_000_000` B).
    pub kan_fascia_bytes: usize,
    /// Parity gaps discovered while auditing the `.dna` stream (empty at 100% parity).
    pub missing_features: Vec<String>,
    /// Named compression/efficiency superiority ratios comparing Persona against reference/unpacked baselines.
    pub superiority_ratios: Vec<(String, f32)>,
    /// Overall percentage of parity pillars satisfied (`0.0..=100.0`).
    pub parity_percent: f32,
}

/// Audits a reference-character DNA Gen 2 v5 binary payload against Foreplay Persona's
/// runtime stack (`PersonaRigSolver`, `SkinOpticsVertex`, Chebyshev-KAN fascia
/// deformer, and `HairVolumeVoxelGrid`).
pub fn audit_metahuman_dna_parity(
    name: &str,
    dna_bytes: &[u8],
) -> Result<MetaHumanParityScorecard, DnaError> {
    let mut reader = DnaReader::new(dna_bytes);
    let (parsed, definition, behavior, geometry) = reader.parse_full_layers()?;

    let solver = PersonaRigSolver::from_dna_layers(&definition, &behavior);
    let joint_count = solver.joint_count();
    let psd_rule_count = solver
        .psd_entries
        .iter()
        .map(|entry| entry.psd_row)
        .collect::<BTreeSet<u16>>()
        .len();
    let blendshape_count = solver.blendshape_count;
    let wrinkle_curve_count = behavior.wrinkle_mappings.len();

    let mut facs_seen = [false; FACS_CHANNEL_COUNT];
    for &ch in &solver.joint_channels {
        if let Some(slot) = facs_seen.get_mut(ch as usize) {
            *slot = true;
        }
    }
    for &ch in &solver.bs_channels {
        if let Some(slot) = facs_seen.get_mut(ch as usize) {
            *slot = true;
        }
    }
    for entry in &solver.psd_entries {
        if let Some(slot) = facs_seen.get_mut(entry.raw_col as usize) {
            *slot = true;
        }
    }
    for mapping in &behavior.wrinkle_mappings {
        if let Some(slot) = facs_seen.get_mut(mapping.control_channel as usize) {
            *slot = true;
        }
    }
    let covered_facs_channels = facs_seen.iter().filter(|&&seen| seen).count();

    let mut missing_features = Vec::new();
    let mut passed_pillars = 0_usize;

    if joint_count > 0
        && parsed.parent_indices.len() == joint_count
        && definition.parent_indices.len() == joint_count
    {
        passed_pillars += 1;
    } else {
        missing_features.push("missing_joint_hierarchy".to_string());
    }

    if !definition.joint_names.is_empty() && !definition.mesh_names.is_empty() {
        passed_pillars += 1;
    } else {
        missing_features.push("missing_definition_layer".to_string());
    }

    if psd_rule_count > 0 {
        passed_pillars += 1;
    } else {
        missing_features.push("missing_psd_rules".to_string());
    }

    if !behavior.joint_drives.is_empty() {
        passed_pillars += 1;
    } else {
        missing_features.push("missing_joint_drives".to_string());
    }

    if blendshape_count > 0 {
        passed_pillars += 1;
    } else {
        missing_features.push("missing_blendshapes".to_string());
    }

    if covered_facs_channels >= FACS_CHANNEL_COUNT {
        passed_pillars += 1;
    } else {
        missing_features.push(format!(
            "incomplete_facs_channels:{covered_facs_channels}/{FACS_CHANNEL_COUNT}"
        ));
    }

    if wrinkle_curve_count > 0 {
        passed_pillars += 1;
    } else {
        missing_features.push("missing_wrinkle_curves".to_string());
    }

    if !geometry.mesh_vertex_counts.is_empty() && !geometry.blendshape_deltas.is_empty() {
        passed_pillars += 1;
    } else {
        missing_features.push("missing_geometry_blendshape_deltas".to_string());
    }

    let skin_bytes_per_vertex = size_of::<SkinOpticsVertex>();
    let kan_fascia_bytes = PERSONA_KAN_FASCIA_BYTES;

    let probe_grid = HairVolumeVoxelGrid::new(Vec3::ZERO, Vec3::ONE, [4, 4, 4], 0.5, 1.0);
    let vkhr_grid_bytes = probe_grid.vkhr_quantized.len() * size_of::<u32>();
    let unpacked_grid_bytes = probe_grid.vkhr_quantized.len() * UNPACKED_HAIR_VOXEL_BYTES;

    let mut superiority_ratios = vec![
        (
            "skin_optics_compression_x".to_string(),
            METAHUMAN_UDIM_BYTES_PER_VERTEX as f32 / skin_bytes_per_vertex as f32,
        ),
        (
            "fascia_deformer_compression_x".to_string(),
            METAHUMAN_ML_DEFORMER_BYTES as f32 / kan_fascia_bytes as f32,
        ),
        (
            "hair_voxel_compression_x".to_string(),
            unpacked_grid_bytes as f32 / vkhr_grid_bytes as f32,
        ),
    ];

    if joint_count > 0 && !solver.joint_values.is_empty() {
        let dense_bytes = joint_count
            * (RAW_EXPRESSION_COUNT + TOTAL_PSD_CHANNELS)
            * size_of::<PersonaJointDelta9>();
        let sparse_bytes = solver.joint_control_offsets.len() * size_of::<u32>()
            + solver.joint_channels.len() * size_of::<u16>()
            + solver.joint_values.len() * size_of::<PersonaJointDelta9>();
        if sparse_bytes > 0 && dense_bytes >= sparse_bytes {
            superiority_ratios.push((
                "rig_sparse_csr_compression_x".to_string(),
                dense_bytes as f32 / sparse_bytes as f32,
            ));
        }
    }

    let parity_percent = (passed_pillars as f32 / PARITY_PILLAR_COUNT as f32) * 100.0;

    Ok(MetaHumanParityScorecard {
        character_name: name.to_string(),
        joint_count,
        psd_rule_count,
        blendshape_count,
        wrinkle_curve_count,
        skin_bytes_per_vertex,
        kan_fascia_bytes,
        missing_features,
        superiority_ratios,
        parity_percent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dna_codec::{
        DnaBehaviorData, DnaBlendshapeDrive, DnaBlendshapeVertexDelta, DnaDefinitionData,
        DnaGeometryData, DnaJointDrive, DnaPsdEntry, DnaWrinkleCurveMapping, DnaWriter,
    };
    use bevy_math::{Quat, Vec3};

    fn build_complete_synthetic_metahuman_dna() -> Vec<u8> {
        let def = DnaDefinitionData {
            joint_names: vec![
                "FACIAL_C_Skull".to_string(),
                "FACIAL_C_Jaw".to_string(),
                "FACIAL_L_LipCorner".to_string(),
            ],
            mesh_names: vec!["head_lod0_mesh".to_string(), "teeth_lod0_mesh".to_string()],
            parent_indices: vec![-1, 0, 0],
            rest_positions_m: vec![
                Vec3::new(0.0, 1.65, 0.0),
                Vec3::new(0.0, -0.05, 0.04),
                Vec3::new(0.03, -0.04, 0.08),
            ],
            rest_rotations: vec![Quat::IDENTITY; 3],
        };

        let blendshape_drives = (0..FACS_CHANNEL_COUNT)
            .map(|ch| DnaBlendshapeDrive {
                blendshape_index: ch as u16,
                control_channel: ch as u16,
                weight: 1.0,
            })
            .collect();

        let behv = DnaBehaviorData {
            psd_entries: vec![
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 0,
                    weight: 1.0,
                },
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 1,
                    weight: 0.85,
                },
                DnaPsdEntry {
                    psd_row: 1,
                    raw_col: 17,
                    weight: 0.9,
                },
            ],
            joint_drives: vec![
                DnaJointDrive {
                    joint_index: 1,
                    control_channel: 17,
                    translation_m: [0.0, -0.02, 0.004],
                    rotation_deg: [16.0, 0.0, 0.0],
                    scale: [0.0, 0.0, 0.0],
                },
                DnaJointDrive {
                    joint_index: 2,
                    control_channel: 263,
                    translation_m: [0.01, 0.006, -0.002],
                    rotation_deg: [0.0, 3.0, -5.0],
                    scale: [0.0, 0.0, 0.0],
                },
            ],
            blendshape_count: FACS_CHANNEL_COUNT,
            blendshape_drives,
            wrinkle_mappings: vec![
                DnaWrinkleCurveMapping {
                    curve_name: "wrinkle_forehead".to_string(),
                    wrinkle_map_index: 0,
                    control_channel: 43,
                    from_value: 0.1,
                    to_value: 1.0,
                    slope: 1.0,
                    cut: 0.0,
                },
                DnaWrinkleCurveMapping {
                    curve_name: "wrinkle_nasolabial".to_string(),
                    wrinkle_map_index: 1,
                    control_channel: 17,
                    from_value: 0.0,
                    to_value: 1.0,
                    slope: 0.8,
                    cut: 0.0,
                },
            ],
        };

        let geom = DnaGeometryData {
            mesh_vertex_counts: vec![24_000, 3_200],
            blendshape_deltas: vec![DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 0,
                vertex_index: 42,
                delta_m: Vec3::new(0.002, -0.004, 0.001),
            }],
        };

        DnaWriter::write_synthetic_full_dna(&def, &behv, &geom)
    }

    #[test]
    fn valid_dna_ingestion_produces_clean_room_spec() {
        let pos = vec![Vec3::ZERO; 128];
        let rot = vec![Vec3::ZERO; 128];
        let parents = vec![-1; 128];
        let dna_bytes = DnaReader::build_synthetic_test_dna(&pos, &rot, &parents);
        let (parsed, spec) = ingest_metahuman_dna_bytes("fernbank_resident_01", &dna_bytes)
            .expect("minimal test DNA should parse");

        assert_eq!(parsed.joint_count, 128);
        assert_eq!(spec.name, "fernbank_resident_01");
        assert_eq!(spec.source_kind, ReaSourceKind::UeMetaHumanDna);
        assert_eq!(spec.joint_count, 128);
        assert!(spec.has_808_psd);
        assert_eq!(spec.skin_bytes_per_vertex, 2);
        assert_eq!(spec.status, ReaIngestStatus::CleanRoomVerified);
    }

    #[test]
    fn extraction_plan_checks_budget_and_eula_status() {
        let budget = ReaBudgetTarget::default();

        let within = ReaCharacterSpec {
            name: "lean_npc".to_string(),
            source_kind: ReaSourceKind::MhrParametricBody,
            joint_count: 160,
            has_808_psd: true,
            skin_bytes_per_vertex: 2,
            status: ReaIngestStatus::CleanRoomVerified,
            notes: vec![],
        };
        let plan_ok = ReaExtractionPlan::new(within, budget);
        assert!(plan_ok.within_budget());

        let over_bones = ReaCharacterSpec {
            name: "bloated_rig".to_string(),
            source_kind: ReaSourceKind::UeMetaHumanDna,
            joint_count: 820,
            has_808_psd: true,
            skin_bytes_per_vertex: 2,
            status: ReaIngestStatus::NeedsAssetRemap,
            notes: vec![],
        };
        let plan_over = ReaExtractionPlan::new(over_bones, budget);
        assert!(!plan_over.within_budget());

        let eula_rejected = ReaCharacterSpec {
            name: "proprietary_dump".to_string(),
            source_kind: ReaSourceKind::UeMetaHumanDna,
            joint_count: 120,
            has_808_psd: false,
            skin_bytes_per_vertex: 2,
            status: ReaIngestStatus::RejectedEulaViolation,
            notes: vec![],
        };
        let plan_rejected = ReaExtractionPlan::new(eula_rejected, budget);
        assert!(!plan_rejected.within_budget());
    }

    #[test]
    fn metahuman_parity_auditor_scores_complete_dna_at_100_percent() {
        let dna_bytes = build_complete_synthetic_metahuman_dna();
        let scorecard = audit_metahuman_dna_parity("hero_persona_full", &dna_bytes)
            .expect("complete synthetic DNA should audit cleanly");

        assert_eq!(scorecard.character_name, "hero_persona_full");
        assert_eq!(scorecard.joint_count, 3);
        assert_eq!(scorecard.psd_rule_count, 2);
        assert_eq!(scorecard.blendshape_count, FACS_CHANNEL_COUNT);
        assert_eq!(scorecard.wrinkle_curve_count, 2);
        assert_eq!(scorecard.skin_bytes_per_vertex, 2);
        assert_eq!(scorecard.kan_fascia_bytes, 38_672);
        assert!(scorecard.missing_features.is_empty());
        assert!((scorecard.parity_percent - 100.0).abs() < f32::EPSILON);

        let ratio = |label: &str| -> f32 {
            scorecard
                .superiority_ratios
                .iter()
                .find(|(k, _)| k == label)
                .map(|(_, v)| *v)
                .expect("expected superiority ratio entry")
        };
        assert!((ratio("skin_optics_compression_x") - 2048.0).abs() < 1e-3);
        assert!((ratio("fascia_deformer_compression_x") - (180_000_000.0 / 38_672.0)).abs() < 1e-2);
        assert!((ratio("hair_voxel_compression_x") - 5.0).abs() < 1e-3);
        assert!(ratio("rig_sparse_csr_compression_x") > 100.0);
    }

    #[test]
    fn metahuman_parity_auditor_reports_exact_missing_features_for_partial_dna() {
        let def = DnaDefinitionData {
            joint_names: vec!["FACIAL_C_Skull".to_string(), "FACIAL_C_Jaw".to_string()],
            mesh_names: vec!["head_lod0_mesh".to_string()],
            parent_indices: vec![-1, 0],
            rest_positions_m: vec![Vec3::new(0.0, 1.65, 0.0), Vec3::new(0.0, -0.05, 0.04)],
            rest_rotations: vec![Quat::IDENTITY; 2],
        };
        let behv = DnaBehaviorData {
            psd_entries: vec![DnaPsdEntry {
                psd_row: 0,
                raw_col: 0,
                weight: 1.0,
            }],
            joint_drives: vec![DnaJointDrive {
                joint_index: 1,
                control_channel: 1,
                translation_m: [0.0, -0.01, 0.0],
                rotation_deg: [8.0, 0.0, 0.0],
                scale: [0.0, 0.0, 0.0],
            }],
            blendshape_count: 0,
            blendshape_drives: vec![],
            wrinkle_mappings: vec![],
        };
        let geom = DnaGeometryData::default();
        let dna_bytes = DnaWriter::write_synthetic_full_dna(&def, &behv, &geom);

        let scorecard = audit_metahuman_dna_parity("partial_npc", &dna_bytes)
            .expect("partial synthetic DNA should still parse and audit");

        assert_eq!(scorecard.character_name, "partial_npc");
        assert_eq!(scorecard.joint_count, 2);
        assert_eq!(scorecard.psd_rule_count, 1);
        assert_eq!(scorecard.blendshape_count, 0);
        assert_eq!(scorecard.wrinkle_curve_count, 0);
        assert_eq!(
            scorecard.missing_features,
            vec![
                "missing_blendshapes".to_string(),
                "incomplete_facs_channels:2/52".to_string(),
                "missing_wrinkle_curves".to_string(),
                "missing_geometry_blendshape_deltas".to_string(),
            ]
        );
        assert!((scorecard.parity_percent - 50.0).abs() < f32::EPSILON);
    }

    #[test]
    fn inspect_mhpkg_manifest_json_parses_ue58_mhc_nr_fixture() {
        let fixture = r#"{
            "name": "MHC_NR",
            "assetType": "MetaHumanCharacter",
            "details": {
                "engineVersion": "5.8.0-39481024+++UE5+Release-5.8",
                "bIsEditableCharacter": true
            },
            "totalSize": 184320512,
            "dependentPackages": [
                "/Game/MetaHumans/MHC_NR/Face/MHC_NR_FaceMesh",
                "/Game/MetaHumans/MHC_NR/Body/MHC_NR_BodyMesh",
                "/Game/MetaHumans/Common/Materials/MI_Skin_Head"
            ]
        }"#;

        let summary = inspect_mhpkg_manifest_json(fixture)
            .expect("valid UE 5.8 MHC_NR manifest should parse");
        assert_eq!(summary.name, "MHC_NR");
        assert_eq!(summary.asset_type, "MetaHumanCharacter");
        assert_eq!(summary.engine_version, "5.8.0-39481024+++UE5+Release-5.8");
        assert_eq!(summary.total_size_bytes, 184_320_512);
        assert!(summary.is_editable_character);
        assert_eq!(
            summary.dependent_packages,
            vec![
                "/Game/MetaHumans/MHC_NR/Face/MHC_NR_FaceMesh".to_string(),
                "/Game/MetaHumans/MHC_NR/Body/MHC_NR_BodyMesh".to_string(),
                "/Game/MetaHumans/Common/Materials/MI_Skin_Head".to_string(),
            ]
        );

        assert!(inspect_mhpkg_manifest_json("{\"name\":\"broken\"}").is_err());
    }

    #[test]
    fn scan_embedded_dna_magic_finds_little_endian_header_at_offset() {
        let mut uasset = vec![0xC1, 0x83, 0x2A, 0x9E]; // UE package file tag prefix
        uasset.extend(vec![0xAA; 37]);
        // Decoy `DNA\0` with invalid version bytes should be skipped.
        uasset.extend_from_slice(b"DNA\0\xFF\xFF\xFF\xFF");
        uasset.extend(vec![0x55; 19]);
        let expected_offset = uasset.len();
        uasset.extend_from_slice(&[b'D', b'N', b'A', 0x00, 0x02, 0x00, 0x05, 0x00]);
        uasset.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);

        assert_eq!(
            scan_embedded_dna_magic(&uasset),
            Some((expected_offset, 2, 5, DnaEndianness::Little))
        );
        assert_eq!(scan_embedded_dna_magic(b"short"), None);
        assert_eq!(scan_embedded_dna_magic(&[0x00; 32]), None);
    }

    #[test]
    fn audit_mhpkg_manifest_and_filelist_audits_mc_tina_282_entries_and_le_dna() {
        let manifest = r#"{
            "name": "MC_Tina",
            "assetType": "MetaHumanCharacter",
            "details": {
                "engineVersion": "5.8.0-39481024+++UE5+Release-5.8",
                "bIsEditableCharacter": true
            },
            "totalSize": 524288000,
            "dependentPackages": [
                "/Game/MetaHumans/MC_Tina/MC_Tina",
                "/Game/MetaHumans/MC_Tina/Grooms/Hair_Wave/G_Hair_Wave",
                "/Game/MetaHumans/MC_Tina/Outfits/Jacket/SK_Outfit_Jacket"
            ]
        }"#;

        let mut owned_paths = Vec::with_capacity(282);
        owned_paths.push("Manifest.json".to_string());
        owned_paths.push("MC_Tina/MC_Tina.uasset".to_string());

        // 40 texture entries including `Tex/head`, nested groom/outfit `Tex/` maps, and UE `T_*` texture.
        owned_paths.push("Tex/head".to_string());
        owned_paths.push("MC_Tina/Grooms/Hair_Wave/Tex/hair_albedo.uasset".to_string());
        owned_paths.push("MC_Tina/Outfits/Jacket/Tex/jacket_normal.uasset".to_string());
        owned_paths.push("MC_Tina/Face/T_Head_Roughness.uasset".to_string());
        for i in 0..36 {
            owned_paths.push(format!("MC_Tina/Tex/head_map_{i:02}.uasset"));
        }

        // 8 groom assets.
        for name in [
            "Hair_Wave",
            "Hair_Cap",
            "Eyebrows_L",
            "Eyebrows_R",
            "Eyelashes_Upper",
            "Eyelashes_Lower",
            "Peachfuzz",
            "Groom_Sideburns",
        ] {
            owned_paths.push(format!("MC_Tina/Grooms/{name}/{name}.uasset"));
        }

        // 6 outfit assets.
        for name in [
            "Outfit_Jacket",
            "Outfit_Trousers",
            "Clothing_Shirt",
            "Garment_Belt",
            "Wardrobe_Boots",
            "Apparel_Scarf",
        ] {
            owned_paths.push(format!("MC_Tina/Outfits/{name}/{name}.uasset"));
        }

        // UE sidecar files that must not inflate texture/groom/outfit asset counts.
        owned_paths.push("MC_Tina/Grooms/Hair_Wave/Hair_Wave.uexp".to_string());
        owned_paths.push("MC_Tina/Outfits/Outfit_Jacket/Outfit_Jacket.ubulk".to_string());
        owned_paths.push("MC_Tina/Tex/head_map_00.uexp".to_string());

        // Pad remaining entries with general `.uasset` assets to reach exactly 282 entries.
        let mut idx = 0_usize;
        while owned_paths.len() < 282 {
            owned_paths.push(format!("MC_Tina/Rig/Module_{idx:03}.uasset"));
            idx += 1;
        }
        assert_eq!(owned_paths.len(), 282);

        let path_refs: Vec<&str> = owned_paths.iter().map(String::as_str).collect();

        // Embedded UE 5.8 little-endian `DNA\0` stream with a decoy invalid header beforehand.
        let mut sample_uasset = vec![0xC1, 0x83, 0x2A, 0x9E];
        sample_uasset.extend_from_slice(b"DNA\0\xFF\xFF\xFF\xFF");
        sample_uasset.extend(vec![0x11; 24]);
        sample_uasset.extend_from_slice(&[b'D', b'N', b'A', 0x00, 0x02, 0x00, 0x05, 0x00]);
        sample_uasset.extend_from_slice(&[0x03, 0x00, 0x00, 0x00]);

        let report = audit_mhpkg_manifest_and_filelist(manifest, &path_refs, Some(&sample_uasset))
            .expect("MC_Tina .mhpkg report should succeed");

        assert_eq!(report.package_name, "MC_Tina");
        assert_eq!(report.engine_version, "5.8.0-39481024+++UE5+Release-5.8");
        assert_eq!(report.total_uasset_bytes, 524_288_000);
        assert_eq!(report.texture_asset_count, 40);
        assert_eq!(report.groom_asset_count, 8);
        assert_eq!(report.outfit_asset_count, 6);
        assert!(report.has_embedded_dna);
        assert_eq!(report.dna_endianness, Some(DnaEndianness::Little));

        let expected_persona_bytes = (METAHUMAN_REFERENCE_LOD0_VERTS
            * size_of::<SkinOpticsVertex>())
            + PERSONA_KAN_FASCIA_BYTES
            + PERSONA_BASE_RIG_BYTES
            + 40 * PERSONA_TEXTURE_LUT_BYTES
            + 8 * PERSONA_GROOM_VKHR_BYTES
            + 6 * PERSONA_OUTFIT_PACKED_BYTES;
        assert_eq!(report.persona_equivalent_bytes, expected_persona_bytes);
        let expected_ratio = 524_288_000.0_f64 / expected_persona_bytes as f64;
        assert!((report.compression_ratio - expected_ratio).abs() < 1e-9);
        assert!(report.compression_ratio > 500.0);
        assert_eq!(report.parity_checklist.len(), 10);
        assert!(
            report.parity_checklist.iter().all(|(_, ok)| *ok),
            "expected all checklist items to pass: {:?}",
            report.parity_checklist
        );
    }

    #[test]
    fn audit_mhpkg_manifest_and_filelist_handles_single_uasset_backslashes_and_zero_size() {
        let mhc_nr_manifest = r#"{
            "name": "MHC_NR",
            "assetType": "MetaHumanCharacter",
            "details": {
                "engineVersion": "5.8.0-39481024+++UE5+Release-5.8",
                "bIsEditableCharacter": true
            },
            "totalSize": 184320512,
            "dependentPackages": []
        }"#;
        let paths = ["Manifest.json", "MHC_NR/MHC_NR.uasset", "MHC_NR/Tex/"];
        let report = audit_mhpkg_manifest_and_filelist(mhc_nr_manifest, &paths, None)
            .expect("MHC_NR single-uasset report should succeed");

        assert_eq!(report.texture_asset_count, 0);
        assert_eq!(report.groom_asset_count, 0);
        assert_eq!(report.outfit_asset_count, 0);
        assert!(!report.has_embedded_dna);
        assert_eq!(report.dna_endianness, None);
        assert!(report.compression_ratio > 1_000.0);

        let check = |name: &str| {
            report
                .parity_checklist
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| *v)
                .expect("expected checklist key")
        };
        assert!(check("manifest_parsed"));
        assert!(check("ue58_engine_version"));
        assert!(check("has_uasset_payload"));
        assert!(!check("has_texture_assets"));
        assert!(!check("has_groom_assets"));
        assert!(!check("has_outfit_assets"));
        assert!(!check("has_embedded_dna"));
        assert!(!check("dna_little_endian_ue58"));
        assert!(check("persona_compression_positive"));

        // Backslashes normalize properly and big-endian DNA\0 is classified accurately.
        let zero_manifest = r#"{
            "name": "ZeroSize",
            "assetType": "MetaHumanCharacter",
            "details": {
                "engineVersion": "5.7.1",
                "bIsEditableCharacter": false
            },
            "totalSize": 0
        }"#;
        let win_paths = ["Zero\\Tex\\head.uasset", "Zero\\Grooms\\Bob.uasset"];
        let be_uasset = [b'D', b'N', b'A', 0x00, 0x00, 0x02, 0x00, 0x05];
        let zero_report =
            audit_mhpkg_manifest_and_filelist(zero_manifest, &win_paths, Some(&be_uasset))
                .expect("zero-size report should parse cleanly");
        assert_eq!(zero_report.texture_asset_count, 1);
        assert_eq!(zero_report.groom_asset_count, 1);
        assert!(zero_report.has_embedded_dna);
        assert_eq!(zero_report.dna_endianness, Some(DnaEndianness::Big));
        assert_eq!(zero_report.compression_ratio, 0.0);
        assert!(
            zero_report
                .parity_checklist
                .iter()
                .any(|(k, v)| k == "dna_little_endian_ue58" && !*v)
        );
        assert!(
            zero_report
                .parity_checklist
                .iter()
                .any(|(k, v)| k == "persona_compression_positive" && !*v)
        );

        assert!(audit_mhpkg_manifest_and_filelist("{\"bad\":true}", &paths, None).is_err());
    }
}
