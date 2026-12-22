// SPDX-License-Identifier: MPL-2.0
//! Reusable loader/cache for the validated per-region MatSynth trim-sheet
//! mip-tail contract (`foreplay_ir::trim_mip_tail`) into renderer-ready
//! [`ImportedPbrTextures`].
//!
//! This is the production-facing route for the contract that used to be
//! consumed only by proof binaries. A regular asset/cook loader hands
//! [`TrimMipTailMaterialSet::load`] a `mip_tail_manifest.json` (and, when it
//! wants the full contract binding, the fixture `TrimSheetSpec`); the set:
//!
//! 1. parses `TrimMipTailManifest` with the `foreplay_ir` type and validates it
//!    (`validate_structure`, and `validate_against_spec` when a spec is given);
//! 2. re-reads **every** manifest-referenced PNG and compares byte length,
//!    SHA-256 and PNG dimensions with the contract;
//! 3. decodes all levels of each region's albedo / normal_from_height /
//!    roughness / AO maps with the established channel packing (see below);
//! 4. builds one [`ImportedPbrTextures`] per region from `ImportedImage::new`
//!    plus `ImportedImage::with_mip_levels(levels 1..=max_mip_level)` and the
//!    region's wrap bits as `uv_sampler`.
//!
//! The set is the cache: [`TrimMipTailMaterialSet::material`] returns a clone of
//! the *same* `Arc<ImportedPbrTextures>` every call. The unified renderer keys
//! its `ImportedMaterialCache` by `Arc` pointer address, so passing that Arc
//! into `UnifiedRenderFrameInput::imported_pbr_textures` on later frames reuses
//! the already-uploaded textures and bind group instead of re-uploading. Do not
//! rebuild the set (or the Arc) per frame.
//!
//! Channel packing (same as the existing engine proof):
//! * albedo / normal_from_height: RGB8 -> RGBA8 with alpha 255;
//! * roughness: luma in G, 255 in B (clean metalness; draw metallic factor 0);
//! * ao: luma replicated in R (the shader samples `.r`).
//!
//! This module does not touch the packed 12-region atlas (still 0 px gutter) and
//! performs no new mip generation: every level comes from the validated
//! manifest's own referenced PNG.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_math::{Mat4, Vec3};
use foreplay_ir::trim_mip_tail::{
    TrimMipTailArtifact, TrimMipTailError, TrimMipTailLevel, TrimMipTailManifest,
    TrimMipTailRegion, TrimMipTailValidationReport,
};
use foreplay_ir::trim_sheet::TrimSheetSpec;
use foreplay_render::{
    HardwareDrawItem3D, HardwareVertex3D, ImportedImage, ImportedPbrTextures,
};
use image::GenericImageView;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Counters from re-reading every artifact the manifest references.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrimMipTailFileVerification {
    /// Files whose byte length and SHA-256 matched the manifest.
    pub files_checked: usize,
    /// Files whose decoded PNG dimensions matched the level record.
    pub dimension_checks: usize,
    /// Sum of manifest `bytes` over the checked artifacts.
    pub total_bytes: u64,
}

/// One region's renderer-ready material, owned by a [`TrimMipTailMaterialSet`].
#[derive(Clone, Debug)]
pub struct TrimMipTailMaterial {
    /// `TrimMipTailRegion::region_id`.
    pub region_id: String,
    /// Sampler wrap bits from the contract (U: Repeat when true).
    pub wrap_u: bool,
    /// Sampler wrap bits from the contract (V: Repeat when true).
    pub wrap_v: bool,
    /// Level-0 (base) width in texels.
    pub width: u32,
    /// Level-0 (base) height in texels.
    pub height: u32,
    /// `max_mip_level + 1`; every one of the four maps carries this chain.
    pub mip_level_count: u32,
    /// `(width, height)` per level, in ascending level order from the manifest.
    pub level_dimensions: Vec<(u32, u32)>,
    /// The cached material. Its four maps are all `Some` and each carries the
    /// full `with_mip_levels` chain.
    pub material: Arc<ImportedPbrTextures>,
}

/// Loaded, validated and cached materials for every region of one
/// `TrimMipTailManifest`.
///
/// Hold this set for as long as the materials are drawn: the `Arc`s inside are
/// the identity the unified renderer reuses its GPU textures and bind groups by.
#[derive(Debug)]
pub struct TrimMipTailMaterialSet {
    manifest: TrimMipTailManifest,
    manifest_dir: PathBuf,
    verification: TrimMipTailFileVerification,
    validation_report: Option<TrimMipTailValidationReport>,
    materials: Vec<TrimMipTailMaterial>,
    by_region: BTreeMap<String, usize>,
}

/// Failures from loading the mip-tail contract into renderer materials.
#[derive(Debug, thiserror::Error)]
pub enum TrimMipTailMaterialError {
    #[error("failed to read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse trim mip-tail manifest {path}: {source}")]
    Manifest {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("trim mip-tail contract rejected: {0}")]
    Contract(#[from] TrimMipTailError),
    #[error("trim mip-tail artifact {path}: {reason}")]
    Artifact { path: String, reason: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapRole {
    Albedo,
    NormalFromHeight,
    Roughness,
    Ao,
}

impl MapRole {
    const ALL: [MapRole; 4] = [
        MapRole::Albedo,
        MapRole::NormalFromHeight,
        MapRole::Roughness,
        MapRole::Ao,
    ];

    fn key(self) -> &'static str {
        match self {
            MapRole::Albedo => "albedo",
            MapRole::NormalFromHeight => "normal_from_height",
            MapRole::Roughness => "roughness",
            MapRole::Ao => "ao",
        }
    }

    fn artifact<'a>(self, level: &'a TrimMipTailLevel) -> &'a TrimMipTailArtifact {
        match self {
            MapRole::Albedo => &level.albedo,
            MapRole::NormalFromHeight => &level.normal_from_height,
            MapRole::Roughness => &level.roughness,
            MapRole::Ao => &level.ao,
        }
    }
}

#[derive(Debug)]
struct DecodedLevel {
    width: u32,
    height: u32,
    /// Tightly packed RGBA8 for this level.
    rgba: Vec<u8>,
}

/// SHA-256 of `bytes` as 64 lowercase hex characters.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn read_file(path: &Path) -> Result<Vec<u8>, TrimMipTailMaterialError> {
    fs::read(path).map_err(|source| TrimMipTailMaterialError::Read {
        path: path.to_path_buf(),
        source,
    })
}

fn artifact_error(path: &str, reason: impl Into<String>) -> TrimMipTailMaterialError {
    TrimMipTailMaterialError::Artifact {
        path: path.to_string(),
        reason: reason.into(),
    }
}

/// Read `artifact.path` relative to `manifest_dir` and check its byte length,
/// SHA-256 and PNG dimensions against `level`.
fn read_verified_artifact(
    manifest_dir: &Path,
    level: &TrimMipTailLevel,
    role: MapRole,
    artifact: &TrimMipTailArtifact,
    counters: &mut TrimMipTailFileVerification,
) -> Result<Vec<u8>, TrimMipTailMaterialError> {
    let full_path = manifest_dir.join(&artifact.path);
    let bytes = read_file(&full_path)?;
    if bytes.len() as u64 != artifact.bytes {
        return Err(artifact_error(
            &artifact.path,
            format!(
                "manifest bytes {} != file bytes {}",
                artifact.bytes,
                bytes.len()
            ),
        ));
    }
    let digest = sha256_hex(&bytes);
    if digest != artifact.sha256 {
        return Err(artifact_error(
            &artifact.path,
            format!(
                "sha256 mismatch (manifest {}, file {digest})",
                artifact.sha256
            ),
        ));
    }
    let (width, height) = image::image_dimensions(&full_path).map_err(|error| {
        artifact_error(
            &artifact.path,
            format!(
                "{} mip {}: PNG header not readable: {error}",
                role.key(),
                level.level
            ),
        )
    })?;
    if width != level.width || height != level.height {
        return Err(artifact_error(
            &artifact.path,
            format!(
                "png is {width}x{height}, manifest says {}x{}",
                level.width, level.height
            ),
        ));
    }
    counters.files_checked += 1;
    counters.dimension_checks += 1;
    counters.total_bytes += artifact.bytes;
    Ok(bytes)
}

/// Decode one manifest-referenced level PNG into tightly packed RGBA8 using
/// the established imported-material channel packing (see the module docs).
fn decode_level_payload(
    level: &TrimMipTailLevel,
    role: MapRole,
    artifact: &TrimMipTailArtifact,
    bytes: &[u8],
) -> Result<DecodedLevel, TrimMipTailMaterialError> {
    let image = image::load_from_memory(bytes).map_err(|error| {
        artifact_error(
            &artifact.path,
            format!(
                "{} mip {}: PNG decode failed: {error}",
                role.key(),
                level.level
            ),
        )
    })?;
    let (width, height) = image.dimensions();
    if width != level.width || height != level.height {
        return Err(artifact_error(
            &artifact.path,
            format!(
                "{} mip {}: decoded {width}x{height}, manifest says {}x{}",
                role.key(),
                level.level,
                level.width,
                level.height
            ),
        ));
    }
    let pixel_count = (width as usize) * (height as usize);
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match role {
        MapRole::Albedo | MapRole::NormalFromHeight => {
            for pixel in image.to_rgb8().as_raw().chunks_exact(3) {
                rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
            }
        }
        MapRole::Roughness => {
            for value in image.to_luma8().into_raw() {
                rgba.extend_from_slice(&[0, value, 255, 255]);
            }
        }
        MapRole::Ao => {
            for value in image.to_luma8().into_raw() {
                rgba.extend_from_slice(&[value, value, value, 255]);
            }
        }
    }
    if rgba.len() != pixel_count * 4 {
        return Err(artifact_error(
            &artifact.path,
            format!(
                "{} mip {}: unexpected decoded payload length {}",
                role.key(),
                level.level,
                rgba.len()
            ),
        ));
    }
    Ok(DecodedLevel {
        width,
        height,
        rgba,
    })
}

fn region_sampler(wrap_u: bool, wrap_v: bool) -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        label: Some("trim_mip_tail_material_uv_sampler"),
        address_mode_u: if wrap_u {
            wgpu::AddressMode::Repeat
        } else {
            wgpu::AddressMode::ClampToEdge
        },
        address_mode_v: if wrap_v {
            wgpu::AddressMode::Repeat
        } else {
            wgpu::AddressMode::ClampToEdge
        },
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    }
}

/// Build `ImportedImage` for one map: level 0 base + `with_mip_levels(1..)`.
fn channel_image(
    region_id: &str,
    role: MapRole,
    levels: &[DecodedLevel],
) -> Result<ImportedImage, TrimMipTailMaterialError> {
    let base = levels
        .first()
        .ok_or_else(|| TrimMipTailMaterialError::Artifact {
            path: format!("{region_id}/{}", role.key()),
            reason: "channel has no level-0 payload".to_string(),
        })?;
    let image =
        ImportedImage::new(base.width, base.height, base.rgba.clone()).ok_or_else(|| {
            TrimMipTailMaterialError::Artifact {
                path: format!("{region_id}/{}", role.key()),
                reason: "ImportedImage rejected the level-0 payload".to_string(),
            }
        })?;
    let mip_levels: Vec<Vec<u8>> = levels[1..].iter().map(|level| level.rgba.clone()).collect();
    image
        .with_mip_levels(mip_levels)
        .ok_or_else(|| TrimMipTailMaterialError::Artifact {
            path: format!("{region_id}/{}", role.key()),
            reason: "ImportedImage::with_mip_levels rejected the manifest chain".to_string(),
        })
}

/// Decode every level of every map for one region and build its cached
/// `ImportedPbrTextures`.
fn build_region_material(
    manifest_dir: &Path,
    region: &TrimMipTailRegion,
    counters: &mut TrimMipTailFileVerification,
) -> Result<TrimMipTailMaterial, TrimMipTailMaterialError> {
    let mut albedo = Vec::with_capacity(region.levels.len());
    let mut normal_from_height = Vec::with_capacity(region.levels.len());
    let mut roughness = Vec::with_capacity(region.levels.len());
    let mut ao = Vec::with_capacity(region.levels.len());
    let mut level_dimensions = Vec::with_capacity(region.levels.len());

    for level in &region.levels {
        for role in MapRole::ALL {
            let artifact = role.artifact(level);
            let bytes = read_verified_artifact(manifest_dir, level, role, artifact, counters)?;
            let payload = decode_level_payload(level, role, artifact, &bytes)?;
            if level_dimensions.len() == level.level as usize {
                level_dimensions.push((payload.width, payload.height));
            }
            match role {
                MapRole::Albedo => albedo.push(payload),
                MapRole::NormalFromHeight => normal_from_height.push(payload),
                MapRole::Roughness => roughness.push(payload),
                MapRole::Ao => ao.push(payload),
            }
        }
    }

    let base = region
        .levels
        .first()
        .ok_or_else(|| TrimMipTailMaterialError::Artifact {
            path: region.region_id.clone(),
            reason: "region has no levels".to_string(),
        })?;

    let maps = ImportedPbrTextures {
        albedo: Some(channel_image(&region.region_id, MapRole::Albedo, &albedo)?),
        normal: Some(channel_image(
            &region.region_id,
            MapRole::NormalFromHeight,
            &normal_from_height,
        )?),
        roughness: Some(channel_image(
            &region.region_id,
            MapRole::Roughness,
            &roughness,
        )?),
        ambient_occlusion: Some(channel_image(&region.region_id, MapRole::Ao, &ao)?),
        uv_sampler: Some(region_sampler(region.wrap_u, region.wrap_v)),
    };

    Ok(TrimMipTailMaterial {
        region_id: region.region_id.clone(),
        wrap_u: region.wrap_u,
        wrap_v: region.wrap_v,
        width: base.width,
        height: base.height,
        mip_level_count: region.levels.len() as u32,
        level_dimensions,
        material: Arc::new(maps),
    })
}

/// Re-read every artifact a manifest references (relative to `manifest_dir`)
/// and compare byte length, SHA-256 and PNG dimensions with the contract. Does
/// not decode pixels or build renderer images.
pub fn verify_manifest_artifacts(
    manifest: &TrimMipTailManifest,
    manifest_dir: &Path,
) -> Result<TrimMipTailFileVerification, TrimMipTailMaterialError> {
    let mut counters = TrimMipTailFileVerification::default();
    for region in &manifest.regions {
        for level in &region.levels {
            for role in MapRole::ALL {
                let artifact = role.artifact(level);
                let _ = read_verified_artifact(manifest_dir, level, role, artifact, &mut counters)?;
            }
        }
    }
    Ok(counters)
}

impl TrimMipTailMaterialSet {
    /// Parse a `mip_tail_manifest.json`, validate it, verify every referenced
    /// PNG and build one cached `ImportedPbrTextures` per manifest region.
    ///
    /// With `Some(spec)` the full contract binding runs
    /// (`TrimMipTailManifest::validate_against_spec`); with `None` only the
    /// self-contained `validate_structure` runs. Artifact paths resolve relative
    /// to the manifest's directory.
    pub fn load(
        manifest_path: &Path,
        spec: Option<&TrimSheetSpec>,
    ) -> Result<Self, TrimMipTailMaterialError> {
        let bytes = read_file(manifest_path)?;
        let manifest: TrimMipTailManifest = serde_json::from_slice(&bytes).map_err(|source| {
            TrimMipTailMaterialError::Manifest {
                path: manifest_path.to_path_buf(),
                source,
            }
        })?;
        let manifest_dir = manifest_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        match spec {
            Some(spec) => Self::load_against_spec(manifest, manifest_dir, spec),
            None => Self::from_manifest(manifest, manifest_dir),
        }
    }

    /// Like [`Self::load`] with `Some(spec)`, from an already-parsed manifest.
    pub fn load_against_spec(
        manifest: TrimMipTailManifest,
        manifest_dir: &Path,
        spec: &TrimSheetSpec,
    ) -> Result<Self, TrimMipTailMaterialError> {
        manifest.validate_structure()?;
        let report = manifest.validate_against_spec(spec)?;
        Self::from_validated_manifest(manifest, manifest_dir, Some(report))
    }

    /// Build the set from a parsed manifest and its artifact root, running
    /// `validate_structure` only (no `TrimSheetSpec` binding).
    pub fn from_manifest(
        manifest: TrimMipTailManifest,
        manifest_dir: &Path,
    ) -> Result<Self, TrimMipTailMaterialError> {
        manifest.validate_structure()?;
        Self::from_validated_manifest(manifest, manifest_dir, None)
    }

    fn from_validated_manifest(
        manifest: TrimMipTailManifest,
        manifest_dir: &Path,
        validation_report: Option<TrimMipTailValidationReport>,
    ) -> Result<Self, TrimMipTailMaterialError> {
        let mut verification = TrimMipTailFileVerification::default();
        let mut materials = Vec::with_capacity(manifest.regions.len());
        let mut by_region = BTreeMap::new();
        for region in &manifest.regions {
            let material = build_region_material(manifest_dir, region, &mut verification)?;
            by_region.insert(region.region_id.clone(), materials.len());
            materials.push(material);
        }
        Ok(Self {
            manifest,
            manifest_dir: manifest_dir.to_path_buf(),
            verification,
            validation_report,
            materials,
            by_region,
        })
    }

    /// The parsed, validated contract.
    #[must_use]
    pub fn manifest(&self) -> &TrimMipTailManifest {
        &self.manifest
    }

    /// The directory artifact paths were resolved against.
    #[must_use]
    pub fn manifest_dir(&self) -> &Path {
        &self.manifest_dir
    }

    /// Counters from the full re-read/hash/dimension check done during load.
    #[must_use]
    pub fn verification(&self) -> TrimMipTailFileVerification {
        self.verification
    }

    /// `validate_against_spec` report when the set was loaded with a spec.
    #[must_use]
    pub fn validation_report(&self) -> Option<&TrimMipTailValidationReport> {
        self.validation_report.as_ref()
    }

    /// All region materials in manifest order.
    #[must_use]
    pub fn regions(&self) -> &[TrimMipTailMaterial] {
        &self.materials
    }

    /// One region's cached material descriptor.
    #[must_use]
    pub fn region(&self, region_id: &str) -> Option<&TrimMipTailMaterial> {
        self.by_region
            .get(region_id)
            .and_then(|index| self.materials.get(*index))
    }

    /// The cached material `Arc` for `region_id`; every call returns a clone of
    /// the same allocation (the renderer's material-cache key).
    #[must_use]
    pub fn material(&self, region_id: &str) -> Option<Arc<ImportedPbrTextures>> {
        self.region(region_id)
            .map(|region| Arc::clone(&region.material))
    }

    /// Number of loaded regions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// Whether the manifest carried no regions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }
}

/// World placement of the single textured quad [`TrimMipTailRuntimeAttachment`]
/// contributes to a runtime frame.
///
/// The quad is authored in the local XY plane facing +Z with top-left texture
/// coordinate `(0, 0)` at the top-left vertex (`+Y`), is `width_m` by
/// `height_m`, is rotated about Y by `yaw_radians`, and is translated to
/// `center` (metres). It is an opaque two-triangle quad with white albedo; the
/// selected region's cached `ImportedPbrTextures` supply albedo, normal,
/// roughness and AO. `yaw_radians == 0.0` faces the default proof camera.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrimMipTailQuadPlacement {
    /// World-space quad centre in metres.
    pub center: [f32; 3],
    /// Quad width along local X in metres.
    pub width_m: f32,
    /// Quad height along local Y in metres.
    pub height_m: f32,
    /// Rotation about world Y in radians (0 faces +Z; positive turns toward -X
    /// with `Mat4::from_rotation_y`).
    pub yaw_radians: f32,
}

impl Default for TrimMipTailQuadPlacement {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            width_m: 4.0,
            height_m: 2.0,
            yaw_radians: 0.0,
        }
    }
}

impl TrimMipTailQuadPlacement {
    /// Build the runtime's two-triangle draw item for this placement.
    ///
    /// Four vertices, indices `[0, 1, 2, 0, 2, 3]`, CCW when viewed from +Z,
    /// UV origin top-left. This is pure arithmetic: no texture or loader work.
    #[must_use]
    pub fn draw_item(&self) -> HardwareDrawItem3D {
        let half_width = self.width_m * 0.5;
        let half_height = self.height_m * 0.5;
        let vertices = vec![
            HardwareVertex3D {
                position: [-half_width, -half_height, 0.0],
                uv: [0.0, 1.0],
                normal: [0.0, 0.0, 1.0],
                ..Default::default()
            },
            HardwareVertex3D {
                position: [half_width, -half_height, 0.0],
                uv: [1.0, 1.0],
                normal: [0.0, 0.0, 1.0],
                ..Default::default()
            },
            HardwareVertex3D {
                position: [half_width, half_height, 0.0],
                uv: [1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                ..Default::default()
            },
            HardwareVertex3D {
                position: [-half_width, half_height, 0.0],
                uv: [0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                ..Default::default()
            },
        ];
        HardwareDrawItem3D {
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            model_matrix: Mat4::from_translation(Vec3::from_array(self.center))
                * Mat4::from_rotation_y(self.yaw_radians),
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 1.0,
            metallic: 0.0,
            emission: [0.0, 0.0, 0.0],
            skin_palette_index: None,
            cast_shadows: false,
        }
    }
}

/// Per-attachment counters kept by the runtime's frame-input builder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrimMipTailRuntimeStats {
    /// Frames for which the runtime builder asked the attachment for a draw,
    /// including frames where the attachment was attached but disabled.
    pub frames_considered: u64,
    /// Frames that actually contributed one trim quad to the frame input.
    pub frames_emitted: u64,
    /// Cached `Arc<ImportedPbrTextures>` clones handed to the frame input.
    /// Equal to `frames_emitted`; no loader/hash/decode work is counted here
    /// because none happens on this path.
    pub material_arc_binds: u64,
}

/// One frame's trim contribution: the quad plus a clone of the *same*
/// `Arc<ImportedPbrTextures>` the [`TrimMipTailMaterialSet`] caches.
#[derive(Debug)]
pub struct TrimMipTailRuntimeDraw {
    /// Region selected when the frame was built.
    pub region_id: String,
    /// Runtime-submitted textured two-triangle quad.
    pub draw_item: HardwareDrawItem3D,
    /// Cached material identity (pointer-keyed by the unified imported-material
    /// cache); cloning it does not rebuild or upload anything.
    pub material: Arc<ImportedPbrTextures>,
}

/// Runtime-owned attachment of a loaded [`TrimMipTailMaterialSet`].
///
/// `PlayerRuntime` stores this value across frames. It is disabled and has no
/// selected region on construction, so attaching is inert until the caller
/// selects a region and enables it. [`Self::frame_draw`] does no I/O, hashing,
/// decoding or material rebuild: it selects the already-cached `Arc` and
/// builds four vertices from the placement.
#[derive(Debug)]
pub struct TrimMipTailRuntimeAttachment {
    materials: TrimMipTailMaterialSet,
    selected_region: Option<String>,
    placement: TrimMipTailQuadPlacement,
    enabled: bool,
    stats: TrimMipTailRuntimeStats,
}

impl TrimMipTailRuntimeAttachment {
    /// Attach a loaded set with a world placement. Starts disabled with no
    /// region selected.
    #[must_use]
    pub fn new(materials: TrimMipTailMaterialSet, placement: TrimMipTailQuadPlacement) -> Self {
        Self {
            materials,
            selected_region: None,
            placement,
            enabled: false,
            stats: TrimMipTailRuntimeStats::default(),
        }
    }

    /// Borrow the persistent material set (loader verification stats live here).
    #[must_use]
    pub fn materials(&self) -> &TrimMipTailMaterialSet {
        &self.materials
    }

    /// Consume the attachment and return the original material set.
    #[must_use]
    pub fn into_materials(self) -> TrimMipTailMaterialSet {
        self.materials
    }

    /// Select a region from the loaded set. Returns `false` (leaving any
    /// existing selection unchanged) when the region is not in the set.
    pub fn select_region(&mut self, region_id: &str) -> bool {
        if self.materials.region(region_id).is_some() {
            self.selected_region = Some(region_id.to_owned());
            true
        } else {
            false
        }
    }

    /// Clear the selected region (the attachment stays attached).
    pub fn clear_region_selection(&mut self) {
        self.selected_region = None;
    }

    /// Currently selected region id, if any.
    #[must_use]
    pub fn selected_region(&self) -> Option<&str> {
        self.selected_region.as_deref()
    }

    /// Current world placement of the runtime-owned quad.
    #[must_use]
    pub fn placement(&self) -> TrimMipTailQuadPlacement {
        self.placement
    }

    /// Replace the world placement.
    pub fn set_placement(&mut self, placement: TrimMipTailQuadPlacement) {
        self.placement = placement;
    }

    /// Whether the attachment is enabled to emit a draw.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enable or disable emitting the trim quad. Disabling is reversible and
    /// keeps the set and selection alive, so re-enabling does not reload, hash
    /// or decode files. The renderer's imported-material cache only retains
    /// materials referenced by the most recent frame, so a disabled gap can
    /// cause its GPU bind group to be recreated on re-enable.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Counters from frames this attachment has been asked to build.
    #[must_use]
    pub fn stats(&self) -> TrimMipTailRuntimeStats {
        self.stats
    }

    /// Ask the attachment for this frame's draw. Returns `None` while
    /// disabled, with no selected region, or for a stale selection.
    ///
    /// This clones the set's cached `Arc` (pointer identity preserved, so the
    /// unified renderer's imported-material cache reuses its uploaded textures
    /// and bind group) and calls [`TrimMipTailQuadPlacement::draw_item`]. It
    /// never reads files, hashes artifacts, decodes pixels or rebuilds images.
    pub fn frame_draw(&mut self) -> Option<TrimMipTailRuntimeDraw> {
        self.stats.frames_considered = self.stats.frames_considered.saturating_add(1);
        if !self.enabled {
            return None;
        }
        let region_id = self.selected_region.clone()?;
        let material = self.materials.material(&region_id)?;
        self.stats.frames_emitted = self.stats.frames_emitted.saturating_add(1);
        self.stats.material_arc_binds = self.stats.material_arc_binds.saturating_add(1);
        Some(TrimMipTailRuntimeDraw {
            region_id,
            draw_item: self.placement.draw_item(),
            material,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn committed_manifest_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json")
    }

    fn committed_spec() -> TrimSheetSpec {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/design/matsynth-trim-baseline-fixture/trim_sheet_spec.json");
        serde_json::from_slice(&fs::read(path).expect("read fixture spec"))
            .expect("parse fixture spec")
    }

    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// The committed contract loads through the reusable loader: validated
    /// against the fixture spec, every referenced PNG re-hashed/dimension
    /// checked, all four maps carrying the full 7-level chain, and the same
    /// cached `Arc` handed back on every lookup.
    #[test]
    fn committed_contract_loads_into_cached_materials_for_all_regions() {
        let manifest_path = committed_manifest_path();
        let spec = committed_spec();
        let set = TrimMipTailMaterialSet::load(&manifest_path, Some(&spec))
            .expect("committed contract loads");
        assert_eq!(set.len(), 12);
        assert_eq!(set.verification().files_checked, 336);
        assert_eq!(set.verification().dimension_checks, 336);
        assert_eq!(set.verification().total_bytes, 32_290_254);
        let report = set
            .validation_report()
            .expect("spec-bound validation report");
        assert_eq!(report.region_count, 12);
        assert_eq!(report.level_count, 84);
        assert_eq!(report.artifact_count, 336);
        assert_eq!(report.total_artifact_bytes, 32_290_254);
        assert!(!report.cross_region_gutter_proof_required);
        assert_eq!(report.atlas_gutter_required_px, 0);

        for region in set.regions() {
            let expected = 7_u32;
            assert_eq!(region.mip_level_count, expected, "{}", region.region_id);
            assert_eq!(region.level_dimensions.len(), expected as usize);
            let contract_region = set
                .manifest()
                .regions
                .iter()
                .find(|candidate| candidate.region_id == region.region_id)
                .expect("manifest region");
            let dims: Vec<(u32, u32)> = contract_region
                .levels
                .iter()
                .map(|level| (level.width, level.height))
                .collect();
            assert_eq!(region.level_dimensions, dims);
            assert_eq!((region.width, region.height), dims[0]);

            let maps = &region.material;
            for image in [
                &maps.albedo,
                &maps.normal,
                &maps.roughness,
                &maps.ambient_occlusion,
            ] {
                let image = image.as_ref().expect("all four maps are loaded");
                assert_eq!(image.mip_level_count(), expected);
            }
            assert!(maps.uv_sampler.is_some());
            assert_eq!(region.wrap_u, contract_region.wrap_u);
            assert_eq!(region.wrap_v, contract_region.wrap_v);

            let cached = set.material(&region.region_id).expect("cached material");
            assert!(
                Arc::ptr_eq(&cached, &region.material),
                "{} must hand back the same cached Arc",
                region.region_id
            );
        }
    }

    /// A manifest whose artifact SHA-256 disagrees with the file on disk must
    /// fail closed in the loader (the manifest is structure-valid, so the hash
    /// check is what rejects it).
    #[test]
    fn loader_rejects_artifact_digest_mismatch() {
        let manifest_path = committed_manifest_path();
        let mut manifest: TrimMipTailManifest =
            serde_json::from_slice(&fs::read(&manifest_path).expect("read manifest"))
                .expect("parse manifest");
        manifest.regions[0].levels[0].albedo.sha256 = "0".repeat(64);
        let dir = manifest_path.parent().expect("manifest dir");
        let error = TrimMipTailMaterialSet::from_manifest(manifest, dir)
            .expect_err("tampered digest must be rejected");
        let message = error.to_string();
        assert!(message.contains("sha256 mismatch"), "{message}");
        assert!(message.contains("mip_0_albedo.png"), "{message}");
    }

    #[test]
    fn quad_placement_builds_top_left_uv_two_triangle_quad() {
        let placement = TrimMipTailQuadPlacement {
            center: [1.0, 2.0, -3.0],
            width_m: 4.0,
            height_m: 1.0,
            yaw_radians: 0.0,
        };
        let item = placement.draw_item();
        assert_eq!(item.vertices.len(), 4);
        assert_eq!(item.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(item.vertices[0].uv, [0.0, 1.0]);
        assert_eq!(item.vertices[1].uv, [1.0, 1.0]);
        assert_eq!(item.vertices[2].uv, [1.0, 0.0]);
        assert_eq!(item.vertices[3].uv, [0.0, 0.0]);
        let translated = item.model_matrix.transform_point3(Vec3::ZERO);
        assert_eq!(translated, Vec3::new(1.0, 2.0, -3.0));
        let corner = item
            .model_matrix
            .transform_point3(Vec3::from_array(item.vertices[2].position));
        assert_eq!(corner, Vec3::new(3.0, 2.5, -3.0));
        assert_eq!(item.albedo_color, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(item.metallic, 0.0);
    }

    #[test]
    fn attachment_is_disabled_and_region_selection_is_checked() {
        let manifest_path = committed_manifest_path();
        let spec = committed_spec();
        let set = TrimMipTailMaterialSet::load(&manifest_path, Some(&spec)).expect("loads");
        let manifest_regions: Vec<String> = set
            .regions()
            .iter()
            .map(|region| region.region_id.clone())
            .collect();
        let mut attachment = TrimMipTailRuntimeAttachment::new(set, TrimMipTailQuadPlacement::default());
        assert!(!attachment.is_enabled());
        assert_eq!(attachment.selected_region(), None);
        assert!(attachment.frame_draw().is_none());
        assert!(!attachment.select_region("not-a-loaded-region"));
        assert_eq!(attachment.selected_region(), None);

        let selected = manifest_regions[0].clone();
        assert!(attachment.select_region(&selected));
        assert!(!attachment.is_enabled());
        assert!(attachment.frame_draw().is_none());
        attachment.set_enabled(true);
        let draw = attachment.frame_draw().expect("enabled + selected emits");
        assert_eq!(draw.region_id, selected);
        assert!(
            Arc::ptr_eq(&draw.material, &attachment.materials().region(&selected).unwrap().material),
            "frame draw must bind the set's cached Arc"
        );
        let stats = attachment.stats();
        assert_eq!(stats.frames_considered, 3);
        assert_eq!(stats.frames_emitted, 1);
        assert_eq!(stats.material_arc_binds, 1);

        attachment.set_enabled(false);
        assert!(attachment.frame_draw().is_none());
        assert_eq!(attachment.selected_region(), Some(selected.as_str()));
        attachment.clear_region_selection();
        assert_eq!(attachment.selected_region(), None);
    }
}
