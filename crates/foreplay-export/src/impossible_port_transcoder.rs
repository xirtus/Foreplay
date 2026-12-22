// SPDX-License-Identifier: GPL-3.0-only
//! "Impossible Ports" `200 GB -> 2 GB` Automated Consumer-Hardware Transcoder (`GPL-3.0-only`).
//!
//! Covers Wave 24 (`#241–#252`): takes extreme `200 GB+` / `24 GB`-VRAM AAA game manifests
//! and deterministically transcodes them to fit consumer hardware budgets at `>= 120 FPS`
//! (`<= 8.33 ms/frame`) across:
//! - `SteamDeck_2GB` (`<= 2 GiB` disk, `<= 1.5 GiB` VRAM, `120 FPS`)
//! - `ThinLaptop_4GB` (`<= 4 GiB` disk, `<= 3 GiB` VRAM, `120 FPS`)
//! - `Console_8GB` (`<= 8 GiB` disk, `<= 6 GiB` VRAM, `120 FPS`)
//! - `BrowserWebGpu_128MB` (`<= 128 MiB` stream, `<= 128 MiB` VRAM, `120 FPS`)
//! - `MicroDemo_64KiB` (`<= 65,536` bytes `.fpck-v2` cartridge, `0` texture/WAV bytes, `120 FPS`)
//!
//! Applies five coordinated transforms with iterative budget step-down and semantic
//! importance preservation (`HeroCritical` assets retain `.fntc` neural textures and
//! 12-byte quantized `QemMeshletDag` geometry while `DistantVista`/`FoliageProp` absorb
//! aggressive `AnalyticMathPbrPalette` + `OctahedralImpostor8x8` collapse):
//! 1. **Textures:** `Raw 4K/8K BC7/RGBA` -> `.fntc` Neural Texture Set (`18–36x`) ->
//!    `AnalyticMathPbrPalette` (`0` texture bytes).
//! 2. **Geometry:** `HighPoly` -> `QemMeshletDag` (`12-byte` quantized vertices) +
//!    `OctahedralImpostor8x8` beyond `cutoff_m` (`50x–500x` distant reduction).
//! 3. **Audio:** `Multi-GB PCM/WAV` -> `ZeroSampleModalWaveguidePatch` (`TemperedSteel`,
//!    `WetConcrete`, `HollowWood`, `ShatteredGlass`, `CeramicTile`, `CarbonFiberBoard`).
//! 4. **Animations & Volumetrics:** `Raw Bone Matrices` -> `AclVariableBitrate` (`10x+`) +
//!    `64-byte VAT Crowd Impostors`; `VolumetricVdbCache` -> analytic height-fog/froxel recipe.
//! 5. **Render Pipeline Auto-Config:** `VisBuffer` zero-overdraw + `VRS` (`2x2`/`4x4` peripheral)
//!    + `ForeplaySR` (`50%–77%` internal scale, `67%` canonical handheld -> `120 FPS`).

use foreplay_player::foreplay_render::AnalyticMaterialPreset;
use foreplay_player::foreplay_render::lumen_vsm_hair_volumes::VrsTileRate;
use foreplay_player::{
    MICRO_64KIB_MAX_BYTES, Micro64KiBCartridge, MicroAnalyticPbrEntry, MicroAudioPatch,
    MicroAudioPatchKind, MicroFeelSpecEntry, MicroGeometryRecipe, MicroNodeClass,
    MicroProceduralShape, MicroSceneNode, SurfaceMaterialModalPreset, modal_preset_serde,
};
use serde::{Deserialize, Serialize};

#[path = "rate_distortion.rs"]
mod rate_distortion;
pub use rate_distortion::{
    CausalBundleArtifactKind, CausalBundleAssetOptions, CausalRateDistortionBundle,
    CausalSelectedArtifact, RateDistortionArchive, RateDistortionCandidate, RateDistortionError,
    RateDistortionPackError, RateDistortionSelection, RateDistortionSlab, pack_causal_tier_bundle,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

/// Target consumer hardware budget specification for [`ImpossiblePortTranscoder`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareTargetBudget {
    pub max_disk_bytes: u64,
    pub max_vram_bytes: u64,
    pub max_frame_time_ms: f32,
    pub target_fps: f32,
    pub gpu_tflops: f32,
    pub streaming_working_set_fraction: f32,
}

/// Target consumer hardware profile for "Impossible Ports" `200 GB -> 2 GB` transcoding.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ImpossiblePortTargetProfile {
    /// Steam Deck / Handheld: `<= 2 GiB` disk, `<= 1.5 GiB` VRAM, `>= 120 FPS`.
    SteamDeck_2GB,
    /// Thin & Light Laptop: `<= 4 GiB` disk, `<= 3 GiB` VRAM, `>= 120 FPS`.
    ThinLaptop_4GB,
    /// Modern Console: `<= 8 GiB` disk, `<= 6 GiB` VRAM, `>= 120 FPS`.
    Console_8GB,
    /// Browser WebGPU Stream: `<= 128 MiB` stream, `<= 128 MiB` VRAM, `>= 120 FPS`.
    BrowserWebGpu_128MB,
    /// 64 KiB Procedural Micro-Cartridge (`<= 65,536` bytes, `0` texture/WAV bytes).
    MicroDemo_64KiB,
    /// Custom user-specified hardware budget.
    Custom(HardwareTargetBudget),
}

impl ImpossiblePortTargetProfile {
    /// Resolve the canonical [`HardwareTargetBudget`] for this target profile.
    #[must_use]
    pub const fn budget(self) -> HardwareTargetBudget {
        match self {
            Self::SteamDeck_2GB => HardwareTargetBudget {
                max_disk_bytes: 2 * GIB,
                max_vram_bytes: 1536 * MIB,
                max_frame_time_ms: 8.33,
                target_fps: 120.0,
                gpu_tflops: 1.6,
                streaming_working_set_fraction: 0.65,
            },
            Self::ThinLaptop_4GB => HardwareTargetBudget {
                max_disk_bytes: 4 * GIB,
                max_vram_bytes: 3 * GIB,
                max_frame_time_ms: 8.33,
                target_fps: 120.0,
                gpu_tflops: 3.2,
                streaming_working_set_fraction: 0.62,
            },
            Self::Console_8GB => HardwareTargetBudget {
                max_disk_bytes: 8 * GIB,
                max_vram_bytes: 6 * GIB,
                max_frame_time_ms: 8.33,
                target_fps: 120.0,
                gpu_tflops: 10.3,
                streaming_working_set_fraction: 0.65,
            },
            Self::BrowserWebGpu_128MB => HardwareTargetBudget {
                max_disk_bytes: 128 * MIB,
                max_vram_bytes: 128 * MIB,
                max_frame_time_ms: 8.33,
                target_fps: 120.0,
                gpu_tflops: 2.5,
                streaming_working_set_fraction: 0.85,
            },
            Self::MicroDemo_64KiB => HardwareTargetBudget {
                max_disk_bytes: MICRO_64KIB_MAX_BYTES as u64,
                max_vram_bytes: 16 * MIB,
                max_frame_time_ms: 8.33,
                target_fps: 120.0,
                gpu_tflops: 1.5,
                streaming_working_set_fraction: 1.0,
            },
            Self::Custom(b) => b,
        }
    }

    const fn initial_quality_tier(self) -> TranscodeQualityTier {
        match self {
            Self::Console_8GB | Self::ThinLaptop_4GB | Self::SteamDeck_2GB => {
                TranscodeQualityTier::Tier0UltraPort
            }
            Self::BrowserWebGpu_128MB => TranscodeQualityTier::Tier1Balanced120Fps,
            Self::MicroDemo_64KiB => TranscodeQualityTier::Tier4WebStream128MB,
            Self::Custom(b) => {
                if b.max_disk_bytes <= MICRO_64KIB_MAX_BYTES as u64 {
                    TranscodeQualityTier::Tier4WebStream128MB
                } else {
                    TranscodeQualityTier::Tier0UltraPort
                }
            }
        }
    }
}

/// Classification of raw AAA source assets in a `200 GB+` project manifest.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SourceAaaAssetKind {
    TextureSet4K_8K,
    HighPolyStaticMesh,
    SkinnedHeroCharacter,
    UncompressedWavFoleyBank,
    VolumetricVdbCache,
    CrowdAnimationBank,
}

/// Semantic artist/gameplay importance tag steering budget step-down preservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AssetSemanticImportance {
    HeroCritical = 0,
    WorldArchitecture = 1,
    FoliageProp = 2,
    DistantVista = 3,
    AmbientFoley = 4,
}

/// Single raw AAA asset entry inside a [`SourceAaaManifest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceAaaAssetEntry {
    pub asset_id: String,
    pub kind: SourceAaaAssetKind,
    pub importance: AssetSemanticImportance,
    pub raw_disk_bytes: u64,
    pub raw_vram_bytes: u64,
    pub triangle_count: u64,
    pub cutoff_m: f32,
}

/// Full raw AAA source project manifest fed into [`ImpossiblePortTranscoder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceAaaManifest {
    pub game_title: String,
    pub source_vram_budget_bytes: u64,
    pub entries: Vec<SourceAaaAssetEntry>,
}

impl SourceAaaManifest {
    /// Total raw uncompressed/source disk size in bytes.
    #[must_use]
    pub fn total_raw_disk_bytes(&self) -> u64 {
        self.entries
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.raw_disk_bytes))
    }

    /// Total raw source VRAM footprint in bytes.
    #[must_use]
    pub fn total_raw_vram_bytes(&self) -> u64 {
        self.entries
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.raw_vram_bytes))
    }

    /// Construct a realistic `204 GiB` (`> 200 GiB`) / `24 GiB`-VRAM AAA open-world manifest
    /// covering all 6 asset kinds and all 5 semantic importance classes.
    #[must_use]
    pub fn sample_200gb_aaa_open_world() -> Self {
        Self {
            game_title: "NeonMetropolis200GB".to_string(),
            source_vram_budget_bytes: 24 * GIB,
            entries: vec![
                SourceAaaAssetEntry {
                    asset_id: "hero_protagonist_pbr_8k".into(),
                    kind: SourceAaaAssetKind::TextureSet4K_8K,
                    importance: AssetSemanticImportance::HeroCritical,
                    raw_disk_bytes: 8 * GIB,
                    raw_vram_bytes: 4 * GIB,
                    triangle_count: 0,
                    cutoff_m: 120.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "hero_vehicles_weapons_4k".into(),
                    kind: SourceAaaAssetKind::TextureSet4K_8K,
                    importance: AssetSemanticImportance::HeroCritical,
                    raw_disk_bytes: 4 * GIB,
                    raw_vram_bytes: 2 * GIB,
                    triangle_count: 0,
                    cutoff_m: 120.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "city_megablock_8k_textures".into(),
                    kind: SourceAaaAssetKind::TextureSet4K_8K,
                    importance: AssetSemanticImportance::WorldArchitecture,
                    raw_disk_bytes: 52 * GIB,
                    raw_vram_bytes: 6 * GIB,
                    triangle_count: 0,
                    cutoff_m: 160.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "foliage_biome_4k_atlases".into(),
                    kind: SourceAaaAssetKind::TextureSet4K_8K,
                    importance: AssetSemanticImportance::FoliageProp,
                    raw_disk_bytes: 24 * GIB,
                    raw_vram_bytes: 3 * GIB,
                    triangle_count: 0,
                    cutoff_m: 90.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "horizon_vista_8k_textures".into(),
                    kind: SourceAaaAssetKind::TextureSet4K_8K,
                    importance: AssetSemanticImportance::DistantVista,
                    raw_disk_bytes: 22 * GIB,
                    raw_vram_bytes: 2 * GIB,
                    triangle_count: 0,
                    cutoff_m: 400.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "city_architecture_2m_meshes".into(),
                    kind: SourceAaaAssetKind::HighPolyStaticMesh,
                    importance: AssetSemanticImportance::WorldArchitecture,
                    raw_disk_bytes: 22 * GIB,
                    raw_vram_bytes: 2560 * MIB,
                    triangle_count: 1_800_000_000,
                    cutoff_m: 140.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "forest_foliage_highpoly".into(),
                    kind: SourceAaaAssetKind::HighPolyStaticMesh,
                    importance: AssetSemanticImportance::FoliageProp,
                    raw_disk_bytes: 10 * GIB,
                    raw_vram_bytes: 1280 * MIB,
                    triangle_count: 900_000_000,
                    cutoff_m: 65.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "distant_skyline_meshes".into(),
                    kind: SourceAaaAssetKind::HighPolyStaticMesh,
                    importance: AssetSemanticImportance::DistantVista,
                    raw_disk_bytes: 6 * GIB,
                    raw_vram_bytes: 768 * MIB,
                    triangle_count: 450_000_000,
                    cutoff_m: 300.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "skinned_hero_cast_rigs".into(),
                    kind: SourceAaaAssetKind::SkinnedHeroCharacter,
                    importance: AssetSemanticImportance::HeroCritical,
                    raw_disk_bytes: 8 * GIB,
                    raw_vram_bytes: 1024 * MIB,
                    triangle_count: 64_000_000,
                    cutoff_m: 100.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "combat_impact_wav_bank".into(),
                    kind: SourceAaaAssetKind::UncompressedWavFoleyBank,
                    importance: AssetSemanticImportance::HeroCritical,
                    raw_disk_bytes: 6 * GIB,
                    raw_vram_bytes: 256 * MIB,
                    triangle_count: 0,
                    cutoff_m: 80.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "world_ambience_foley_wav_bank".into(),
                    kind: SourceAaaAssetKind::UncompressedWavFoleyBank,
                    importance: AssetSemanticImportance::AmbientFoley,
                    raw_disk_bytes: 18 * GIB,
                    raw_vram_bytes: 512 * MIB,
                    triangle_count: 0,
                    cutoff_m: 200.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "volumetric_clouds_smoke_vdb".into(),
                    kind: SourceAaaAssetKind::VolumetricVdbCache,
                    importance: AssetSemanticImportance::DistantVista,
                    raw_disk_bytes: 14 * GIB,
                    raw_vram_bytes: 1024 * MIB,
                    triangle_count: 0,
                    cutoff_m: 500.0,
                },
                SourceAaaAssetEntry {
                    asset_id: "pedestrian_crowd_anim_bank".into(),
                    kind: SourceAaaAssetKind::CrowdAnimationBank,
                    importance: AssetSemanticImportance::FoliageProp,
                    raw_disk_bytes: 10 * GIB,
                    raw_vram_bytes: 768 * MIB,
                    triangle_count: 0,
                    cutoff_m: 120.0,
                },
            ],
        }
    }
}

/// Iterative compression & LOD step-down tiers evaluated by [`ImpossiblePortTranscoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TranscodeQualityTier {
    Tier0UltraPort = 0,
    Tier1Balanced120Fps = 1,
    Tier2CompactMobile = 2,
    Tier3AggressiveHandheld = 3,
    Tier4WebStream128MB = 4,
    Tier5Micro64KiB = 5,
}

impl TranscodeQualityTier {
    const ALL_ORDERED: [Self; 6] = [
        Self::Tier0UltraPort,
        Self::Tier1Balanced120Fps,
        Self::Tier2CompactMobile,
        Self::Tier3AggressiveHandheld,
        Self::Tier4WebStream128MB,
        Self::Tier5Micro64KiB,
    ];

    const fn next_step_down(self) -> Option<Self> {
        match self {
            Self::Tier0UltraPort => Some(Self::Tier1Balanced120Fps),
            Self::Tier1Balanced120Fps => Some(Self::Tier2CompactMobile),
            Self::Tier2CompactMobile => Some(Self::Tier3AggressiveHandheld),
            Self::Tier3AggressiveHandheld => Some(Self::Tier4WebStream128MB),
            Self::Tier4WebStream128MB => Some(Self::Tier5Micro64KiB),
            Self::Tier5Micro64KiB => None,
        }
    }

    const fn foreplay_sr_scale(self) -> f32 {
        match self {
            Self::Tier0UltraPort => 0.77,
            Self::Tier1Balanced120Fps
            | Self::Tier2CompactMobile
            | Self::Tier3AggressiveHandheld => 0.67,
            Self::Tier4WebStream128MB => 0.58,
            Self::Tier5Micro64KiB => 0.50,
        }
    }

    const fn vrs_mode(self) -> VrsPeripheralMode {
        match self {
            Self::Tier0UltraPort => VrsPeripheralMode::Vrs2x2Peripheral,
            Self::Tier1Balanced120Fps
            | Self::Tier2CompactMobile
            | Self::Tier3AggressiveHandheld
            | Self::Tier4WebStream128MB
            | Self::Tier5Micro64KiB => VrsPeripheralMode::Vrs2x2And4x4Peripheral,
        }
    }
}

/// Texture transform selected per texture set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextureTranscodeMethod {
    FntcNeuralTextureSet {
        compression_ratio: u32,
        preserve_4k_latents: bool,
    },
    HybridFntcAndAnalyticPbr {
        fntc_ratio: u32,
        analytic_substitution_pct: u8,
    },
    AnalyticMathPbrPalette {
        preset: AnalyticMaterialPreset,
        zero_texture_bytes: bool,
    },
}

/// Geometry transform selected per mesh/character asset.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GeometryTranscodeMethod {
    QemMeshletDag12B {
        qem_ratio: f32,
        vertex_stride_bytes: u8,
    },
    QemMeshletWithOctahedralImpostor8x8 {
        near_qem_ratio: f32,
        impostor_cutoff_m: f32,
        distant_reduction: f32,
    },
    OctahedralImpostor8x8Only {
        impostor_cutoff_m: f32,
        reduction_factor: f32,
    },
    ProceduralSdfMicroRecipe {
        shape: MicroProceduralShape,
    },
}

/// Audio transform replacing uncompressed multi-GB WAV banks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioTranscodeMethod {
    ZeroSampleModalWaveguidePatch {
        #[serde(with = "modal_preset_serde")]
        preset: SurfaceMaterialModalPreset,
        include_transient_exciter: bool,
        zero_wav_sample_bytes: bool,
    },
}

/// Animation / crowd transform selected per character or crowd bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnimTranscodeMethod {
    AclVariableBitrate { ratio: u32 },
    AclAndVatCrowd64B { acl_ratio: u32, vat_ratio: u32 },
    ProceduralVatCrowd64BOnly,
}

/// Volumetric VDB transform selected per FX cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolumetricTranscodeMethod {
    QuantizedSparseFroxel { ratio: u32 },
    AnalyticHeightFogAndBillboardRecipe,
}

/// Chosen transform payload for one [`SourceAaaAssetEntry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AssetTransformDetail {
    Texture(TextureTranscodeMethod),
    Geometry(GeometryTranscodeMethod),
    Audio(AudioTranscodeMethod),
    Animation(AnimTranscodeMethod),
    Volumetric(VolumetricTranscodeMethod),
}

/// Variable Rate Shading peripheral schedule configured on the exported render pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VrsPeripheralMode {
    Disabled,
    Vrs2x2Peripheral,
    Vrs2x2And4x4Peripheral,
}

impl VrsPeripheralMode {
    /// Highest peripheral tile coarsening [`VrsTileRate`] enabled.
    #[must_use]
    pub const fn max_peripheral_tile_rate(self) -> VrsTileRate {
        match self {
            Self::Disabled => VrsTileRate::R1x1,
            Self::Vrs2x2Peripheral => VrsTileRate::R2x2,
            Self::Vrs2x2And4x4Peripheral => VrsTileRate::R4x4,
        }
    }
}

/// Auto-configured 120 FPS render pipeline settings accompanying [`ImpossiblePortPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscodedRenderPipelineConfig {
    pub vis_buffer_zero_overdraw: bool,
    pub vrs_peripheral_mode: VrsPeripheralMode,
    pub foreplay_sr_enabled: bool,
    pub foreplay_sr_internal_scale: f32,
    pub microframe_extrapolation_enabled: bool,
    pub target_fps: f32,
}

/// Per-asset transcode decision recorded in [`ImpossiblePortPlan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscodedAssetDecision {
    pub asset_id: String,
    pub kind: SourceAaaAssetKind,
    pub importance: AssetSemanticImportance,
    pub raw_disk_bytes: u64,
    pub transcoded_disk_bytes: u64,
    pub raw_vram_bytes: u64,
    pub transcoded_vram_bytes: u64,
    pub hero_quality_preserved: bool,
    pub detail: AssetTransformDetail,
}

/// Record of one iterative quality-tier evaluation during budget convergence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualityStepAttempt {
    pub tier: TranscodeQualityTier,
    pub disk_bytes: u64,
    pub peak_vram_bytes: u64,
    pub estimated_frame_time_ms: f32,
    pub accepted: bool,
}

/// Cryptographically/deterministically auditable budget & performance receipt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImpossiblePortReceipt {
    pub game_title: String,
    pub target_profile: ImpossiblePortTargetProfile,
    pub source_total_disk_bytes: u64,
    pub source_total_vram_bytes: u64,
    pub final_disk_bytes: u64,
    pub peak_vram_bytes: u64,
    pub final_texture_disk_bytes: u64,
    pub final_geometry_disk_bytes: u64,
    pub final_audio_disk_bytes: u64,
    pub final_audio_sample_bytes: u64,
    pub final_animation_disk_bytes: u64,
    pub final_volumetric_disk_bytes: u64,
    pub overall_compression_ratio: f64,
    pub vram_compression_ratio: f64,
    pub estimated_frame_time_ms: f32,
    pub estimated_fps: f32,
    pub hero_assets_preserved_count: usize,
    pub impostor_collapsed_assets_count: usize,
    pub modal_audio_synthesized_count: usize,
    pub analytic_pbr_material_count: usize,
    pub fntc_material_count: usize,
    pub budget_verified: bool,
}

/// Complete deterministic "Impossible Ports" transcode plan ready for `foreplay-export`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImpossiblePortPlan {
    pub target_profile: ImpossiblePortTargetProfile,
    pub target_budget: HardwareTargetBudget,
    pub selected_quality_tier: TranscodeQualityTier,
    pub step_down_iterations: u32,
    pub step_down_history: Vec<QualityStepAttempt>,
    pub asset_decisions: Vec<TranscodedAssetDecision>,
    pub render_pipeline: TranscodedRenderPipelineConfig,
    pub receipt: ImpossiblePortReceipt,
    pub micro_cartridge_bytes: Option<Vec<u8>>,
}

use crate::khr_gaussian_spz::ExtFpCausalFieldPayload;
use foreplay_player::FpckV2SlabKind;
use foreplay_polyamour::sop_dag::FhdaAsset;
use foreplay_terrain::moonshots::CompactWorldSeed;

/// Causal artifact bundle inputs wired into [`ImpossiblePortTranscoder::transcode_manifest_with_causal_bundle`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CausalExportBundleInput {
    pub fhda_recipes: Vec<FhdaAsset>,
    pub world_seed: Option<CompactWorldSeed>,
    pub fntc_v2_materials: Vec<Vec<u8>>,
    pub ext_fp_causal_field: Option<ExtFpCausalFieldPayload>,
}

/// Per-artifact packaging summary inside [`ImpossiblePortCausalBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalBundleArtifactSummary {
    pub kind: CausalBundleArtifactKind,
    pub label: String,
    pub slab_id: u32,
    pub encoded_bytes: usize,
    pub dropped_for_budget: bool,
}

/// Complete target-tier `.fpck-v2` export bundle combining `ImpossiblePortPlan` with
/// rate-distortion-selected `.fhda`, `CompactWorldSeed`, `.fntc-v2`, and `EXT_fp_causal_field` slabs.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpossiblePortCausalBundle {
    pub plan: ImpossiblePortPlan,
    pub fpck_v2_bytes: Vec<u8>,
    pub selection: RateDistortionSelection,
    pub artifact_summaries: Vec<CausalBundleArtifactSummary>,
    pub total_bundle_bytes: usize,
    pub fhda_count: usize,
    pub world_seed_bytes: usize,
    pub fntc_v2_bytes: usize,
    pub causal_field_bytes: usize,
}

/// Errors emitted by [`ImpossiblePortTranscoder::transcode_manifest`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TranscodeBudgetError {
    #[error("invalid source manifest: {0}")]
    InvalidManifest(String),

    #[error(
        "target budget exhausted even after maximum step-down: disk={disk_bytes} B (max {max_disk_bytes} B), peak_vram={peak_vram_bytes} B (max {max_vram_bytes} B), frame_ms={frame_ms_x100}e-2"
    )]
    BudgetExhausted {
        disk_bytes: u64,
        max_disk_bytes: u64,
        peak_vram_bytes: u64,
        max_vram_bytes: u64,
        frame_ms_x100: u32,
    },

    #[error("failed to pack 64 KiB micro-cartridge: {0}")]
    MicroCartridgePack(String),
}

/// Automated `200 GB -> 2 GB` "Impossible Ports" consumer-hardware transcoder (`#241–#252`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ImpossiblePortTranscoder;

impl ImpossiblePortTranscoder {
    /// Select one encoded candidate per asset for the target disk budget, including
    /// an explicit allowance for archive headers, alignment, or other fixed costs.
    ///
    /// Candidates in each slice must belong to the same asset. Distortion should
    /// use a common fixed-point scale across assets, with importance already
    /// folded into the scores. This step selects candidates for packaging using
    /// their supplied measurements. Frame time and VRAM have independent gates.
    ///
    /// # Errors
    ///
    /// Returns an error if an asset has no candidates, the budget cannot fit all
    /// assets, or exact optimization exceeds the supplied search-state limit.
    pub fn select_asset_encodings(
        assets: &[&[RateDistortionCandidate]],
        target: ImpossiblePortTargetProfile,
        fixed_bytes: u64,
        state_limit: usize,
    ) -> Result<RateDistortionSelection, RateDistortionError> {
        rate_distortion::select(
            assets,
            target.budget().max_disk_bytes,
            fixed_bytes,
            state_limit,
        )
    }

    /// Select and package one pre-encoded slab per asset as a regular `.fpck-v2`.
    ///
    /// The budget includes the archive header, directory, and each slab's
    /// 64-byte padding. Slab IDs match their zero-based asset indices.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid candidate set, an exhausted byte or
    /// search-state budget, or an archive encoding failure.
    pub fn pack_asset_encodings(
        assets: &[&[RateDistortionSlab<'_>]],
        target: ImpossiblePortTargetProfile,
        state_limit: usize,
    ) -> Result<RateDistortionArchive, RateDistortionPackError> {
        rate_distortion::pack(assets, target.budget().max_disk_bytes, state_limit)
    }

    /// Transcode a raw AAA [`SourceAaaManifest`] into an [`ImpossiblePortPlan`] strictly
    /// satisfying `target_profile`'s disk, peak VRAM, and `<= 8.33 ms` (`>= 120 FPS`) budgets.
    ///
    /// Automatically iterates from high fidelity down through [`TranscodeQualityTier`]s
    /// whenever an attempt exceeds disk, VRAM, or frame-time targets, while preserving
    /// `HeroCritical` visual fidelity ahead of `DistantVista` and `FoliageProp` assets.
    pub fn transcode_manifest(
        manifest: &SourceAaaManifest,
        target_profile: ImpossiblePortTargetProfile,
    ) -> Result<ImpossiblePortPlan, TranscodeBudgetError> {
        if manifest.entries.is_empty() {
            return Err(TranscodeBudgetError::InvalidManifest(
                "manifest contains zero asset entries".into(),
            ));
        }
        let source_total_disk = manifest.total_raw_disk_bytes();
        let source_total_vram = manifest.total_raw_vram_bytes();
        if source_total_disk == 0 {
            return Err(TranscodeBudgetError::InvalidManifest(
                "manifest raw_disk_bytes sums to zero".into(),
            ));
        }

        let target_budget = target_profile.budget();
        if target_budget.max_disk_bytes == 0 || target_budget.max_vram_bytes == 0 {
            return Err(TranscodeBudgetError::InvalidManifest(
                "target budget disk/VRAM limits must be positive".into(),
            ));
        }

        let mut tier_opt = Some(target_profile.initial_quality_tier());
        let mut history = Vec::with_capacity(TranscodeQualityTier::ALL_ORDERED.len());
        let mut last_attempt: Option<EvaluatedTierPass> = None;

        while let Some(tier) = tier_opt {
            let pass = evaluate_tier_pass(
                manifest,
                target_profile,
                target_budget,
                tier,
                source_total_disk,
                source_total_vram,
            )?;

            let fits_disk = pass.receipt.final_disk_bytes <= target_budget.max_disk_bytes;
            let fits_vram = pass.receipt.peak_vram_bytes <= target_budget.max_vram_bytes;
            let fits_frame =
                pass.receipt.estimated_frame_time_ms <= target_budget.max_frame_time_ms;
            let accepted = fits_disk && fits_vram && fits_frame;

            history.push(QualityStepAttempt {
                tier,
                disk_bytes: pass.receipt.final_disk_bytes,
                peak_vram_bytes: pass.receipt.peak_vram_bytes,
                estimated_frame_time_ms: pass.receipt.estimated_frame_time_ms,
                accepted,
            });

            if accepted {
                return Ok(ImpossiblePortPlan {
                    target_profile,
                    target_budget,
                    selected_quality_tier: tier,
                    step_down_iterations: history.len() as u32,
                    step_down_history: history,
                    asset_decisions: pass.decisions,
                    render_pipeline: pass.render_pipeline,
                    receipt: pass.receipt,
                    micro_cartridge_bytes: pass.micro_cartridge_bytes,
                });
            }

            last_attempt = Some(pass);
            // Only enter Tier5Micro64KiB for MicroDemo_64KiB or <= 64 KiB custom budgets.
            tier_opt = match tier.next_step_down() {
                Some(TranscodeQualityTier::Tier5Micro64KiB)
                    if target_budget.max_disk_bytes > MICRO_64KIB_MAX_BYTES as u64 =>
                {
                    None
                }
                other => other,
            };
        }

        let failed = last_attempt.expect("at least one tier pass evaluated");
        Err(TranscodeBudgetError::BudgetExhausted {
            disk_bytes: failed.receipt.final_disk_bytes,
            max_disk_bytes: target_budget.max_disk_bytes,
            peak_vram_bytes: failed.receipt.peak_vram_bytes,
            max_vram_bytes: target_budget.max_vram_bytes,
            frame_ms_x100: (failed.receipt.estimated_frame_time_ms * 100.0).round() as u32,
        })
    }

    /// Transcode `manifest` for `target_profile` and package `.fhda` recipes,
    /// `CompactWorldSeed`, `.fntc-v2` materials, and `EXT_fp_causal_field` payloads via
    /// rate-distortion optimization into a mounted `.fpck-v2` archive.
    ///
    /// Guarantees `MicroDemo_64KiB` stays strictly `<= 65,536` bytes (`0` texture bytes) while
    /// retaining full `.fntc-v2`, `.fhda`, `CompactWorldSeed`, and `EXT_fp_causal_field` slabs
    /// on `SteamDeck_2GB` and `BrowserWebGpu_128MB`.
    pub fn transcode_manifest_with_causal_bundle(
        manifest: &SourceAaaManifest,
        bundle: &CausalExportBundleInput,
        target_profile: ImpossiblePortTargetProfile,
    ) -> Result<ImpossiblePortCausalBundle, TranscodeBudgetError> {
        let plan = Self::transcode_manifest(manifest, target_profile)?;
        let is_micro = matches!(target_profile, ImpossiblePortTargetProfile::MicroDemo_64KiB)
            || target_profile.budget().max_disk_bytes <= MICRO_64KIB_MAX_BYTES as u64;

        enum StoredCandidate {
            Fhda {
                label: String,
                pretty: Vec<u8>,
                compact: Vec<u8>,
            },
            Seed {
                full: Vec<u8>,
                minimal: Vec<u8>,
            },
            FntcV2 {
                label: String,
                full: Vec<u8>,
            },
            CausalField {
                full: Vec<u8>,
                compact: Vec<u8>,
            },
            MicroScene {
                bytes: Vec<u8>,
            },
        }

        let mut storage: Vec<StoredCandidate> = Vec::new();
        for (idx, asset) in bundle.fhda_recipes.iter().enumerate() {
            let pretty = asset
                .to_json()
                .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?
                .into_bytes();
            let compact = serde_json::to_vec(asset)
                .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;
            storage.push(StoredCandidate::Fhda {
                label: format!("fhda:{idx}:{}", asset.name),
                pretty,
                compact,
            });
        }

        if let Some(seed) = &bundle.world_seed {
            let full = seed
                .to_seed_bytes()
                .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;
            let mut stripped = seed.clone();
            stripped.road_splines.clear();
            stripped.river_splines.clear();
            let minimal = stripped
                .to_seed_bytes()
                .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;
            storage.push(StoredCandidate::Seed { full, minimal });
        }

        for (idx, blob) in bundle.fntc_v2_materials.iter().enumerate() {
            storage.push(StoredCandidate::FntcV2 {
                label: format!("fntc_v2:{idx}"),
                full: blob.clone(),
            });
        }

        if let Some(cf) = &bundle.ext_fp_causal_field {
            let full = cf.encode_bytes();
            // Compact causal field for tight budgets: retain response_cards + semantic_codes + bindings,
            // trim heavy 256-atom dense fp16 table to dim=8 deterministic table + active cells.
            let compact_dict =
                foreplay_core::causal_field::LangSplatV2Dict::new_deterministic(8, 1)
                    .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;
            let compact_cf = ExtFpCausalFieldPayload {
                cell_size_m: cf.cell_size_m,
                epoch: cf.epoch,
                chunks: Vec::new(),
                response_cards: cf.response_cards.clone(),
                lang_dict: compact_dict,
                semantic_codes: cf.semantic_codes.clone(),
                cluster_bindings: cf.cluster_bindings.clone(),
            };
            let compact = compact_cf.encode_bytes();
            storage.push(StoredCandidate::CausalField { full, compact });
        }

        if let Some(ref micro_bytes) = plan.micro_cartridge_bytes {
            storage.push(StoredCandidate::MicroScene {
                bytes: micro_bytes.clone(),
            });
        }

        if storage.is_empty() {
            // Ensure at least one valid empty Micro64KiB cartridge slab exists so `.fpck-v2` is non-empty.
            let fallback = Micro64KiBCartridge {
                scene_name: manifest.game_title.chars().take(32).collect(),
                nodes: Vec::new(),
                geometry_recipes: Vec::new(),
                material_palette: Vec::new(),
                audio_patches: Vec::new(),
                feel_specs: Vec::new(),
            }
            .encode_fpck_v2()
            .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;
            storage.push(StoredCandidate::MicroScene { bytes: fallback });
        }

        let mut options = Vec::with_capacity(storage.len());
        for item in &storage {
            match item {
                StoredCandidate::Fhda {
                    label,
                    pretty,
                    compact,
                } => {
                    let mut cands = vec![
                        RateDistortionSlab {
                            kind: CausalBundleArtifactKind::FhdaRecipe.slab_kind(),
                            payload: pretty.as_slice(),
                            distortion: 0,
                        },
                        RateDistortionSlab {
                            kind: CausalBundleArtifactKind::FhdaRecipe.slab_kind(),
                            payload: compact.as_slice(),
                            distortion: 1,
                        },
                    ];
                    if is_micro {
                        cands.push(RateDistortionSlab {
                            kind: CausalBundleArtifactKind::FhdaRecipe.slab_kind(),
                            payload: &[],
                            distortion: 250,
                        });
                    }
                    options.push(CausalBundleAssetOptions {
                        kind: CausalBundleArtifactKind::FhdaRecipe,
                        label: label.as_str(),
                        candidates: cands,
                    });
                }
                StoredCandidate::Seed { full, minimal } => {
                    let mut cands = vec![
                        RateDistortionSlab {
                            kind: CausalBundleArtifactKind::CompactWorldSeed.slab_kind(),
                            payload: full.as_slice(),
                            distortion: 0,
                        },
                        RateDistortionSlab {
                            kind: CausalBundleArtifactKind::CompactWorldSeed.slab_kind(),
                            payload: minimal.as_slice(),
                            distortion: 25,
                        },
                    ];
                    if is_micro {
                        cands.push(RateDistortionSlab {
                            kind: CausalBundleArtifactKind::CompactWorldSeed.slab_kind(),
                            payload: &[],
                            distortion: 300,
                        });
                    }
                    options.push(CausalBundleAssetOptions {
                        kind: CausalBundleArtifactKind::CompactWorldSeed,
                        label: "compact_world_seed",
                        candidates: cands,
                    });
                }
                StoredCandidate::FntcV2 { label, full } => {
                    let mut cands = Vec::new();
                    if !is_micro {
                        cands.push(RateDistortionSlab {
                            kind: CausalBundleArtifactKind::FntcV2Material.slab_kind(),
                            payload: full.as_slice(),
                            distortion: 0,
                        });
                    }
                    cands.push(RateDistortionSlab {
                        kind: CausalBundleArtifactKind::FntcV2Material.slab_kind(),
                        payload: &[],
                        distortion: 500,
                    });
                    options.push(CausalBundleAssetOptions {
                        kind: CausalBundleArtifactKind::FntcV2Material,
                        label: label.as_str(),
                        candidates: cands,
                    });
                }
                StoredCandidate::CausalField { full, compact } => {
                    let mut cands = vec![
                        RateDistortionSlab {
                            kind: CausalBundleArtifactKind::ExtFpCausalField.slab_kind(),
                            payload: full.as_slice(),
                            distortion: 0,
                        },
                        RateDistortionSlab {
                            kind: CausalBundleArtifactKind::ExtFpCausalField.slab_kind(),
                            payload: compact.as_slice(),
                            distortion: 80,
                        },
                    ];
                    if is_micro {
                        cands.push(RateDistortionSlab {
                            kind: CausalBundleArtifactKind::ExtFpCausalField.slab_kind(),
                            payload: &[],
                            distortion: 400,
                        });
                    }
                    options.push(CausalBundleAssetOptions {
                        kind: CausalBundleArtifactKind::ExtFpCausalField,
                        label: "ext_fp_causal_field",
                        candidates: cands,
                    });
                }
                StoredCandidate::MicroScene { bytes } => {
                    options.push(CausalBundleAssetOptions {
                        kind: CausalBundleArtifactKind::MicroCartridgeScene,
                        label: "micro_cartridge_scene",
                        candidates: vec![RateDistortionSlab {
                            kind: FpckV2SlabKind::MicroCartridgeScene,
                            payload: bytes.as_slice(),
                            distortion: 0,
                        }],
                    });
                }
            }
        }

        let packed = pack_causal_tier_bundle(&options, target_profile, 512)
            .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;

        let fpck_v2_bytes = packed.archive.bytes;
        let total_bundle_bytes = fpck_v2_bytes.len();
        if total_bundle_bytes as u64 > target_profile.budget().max_disk_bytes {
            return Err(TranscodeBudgetError::BudgetExhausted {
                disk_bytes: total_bundle_bytes as u64,
                max_disk_bytes: target_profile.budget().max_disk_bytes,
                peak_vram_bytes: plan.receipt.peak_vram_bytes,
                max_vram_bytes: target_profile.budget().max_vram_bytes,
                frame_ms_x100: (plan.receipt.estimated_frame_time_ms * 100.0).round() as u32,
            });
        }

        // Verify zero-copy mount on emitted `.fpck-v2`.
        foreplay_player::FpckV2ZeroCopyView::mount_borrowed(&fpck_v2_bytes)
            .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;

        let mut fhda_count = 0usize;
        let mut world_seed_bytes = 0usize;
        let mut fntc_v2_bytes = 0usize;
        let mut causal_field_bytes = 0usize;
        let mut artifact_summaries = Vec::with_capacity(packed.selected.len());

        for sel in &packed.selected {
            let dropped = sel.payload_bytes == 0;
            match sel.kind {
                CausalBundleArtifactKind::FhdaRecipe => {
                    if !dropped {
                        fhda_count += 1;
                    }
                }
                CausalBundleArtifactKind::CompactWorldSeed => {
                    world_seed_bytes += sel.payload_bytes;
                }
                CausalBundleArtifactKind::FntcV2Material => {
                    fntc_v2_bytes += sel.payload_bytes;
                }
                CausalBundleArtifactKind::ExtFpCausalField => {
                    causal_field_bytes += sel.payload_bytes;
                }
                CausalBundleArtifactKind::MicroCartridgeScene => {}
            }
            artifact_summaries.push(CausalBundleArtifactSummary {
                kind: sel.kind,
                label: sel.label.clone(),
                slab_id: sel.slab_id,
                encoded_bytes: sel.payload_bytes,
                dropped_for_budget: dropped,
            });
        }

        Ok(ImpossiblePortCausalBundle {
            plan,
            fpck_v2_bytes,
            selection: packed.archive.selection,
            artifact_summaries,
            total_bundle_bytes,
            fhda_count,
            world_seed_bytes,
            fntc_v2_bytes,
            causal_field_bytes,
        })
    }
}

struct EvaluatedTierPass {
    decisions: Vec<TranscodedAssetDecision>,
    render_pipeline: TranscodedRenderPipelineConfig,
    receipt: ImpossiblePortReceipt,
    micro_cartridge_bytes: Option<Vec<u8>>,
}

fn evaluate_tier_pass(
    manifest: &SourceAaaManifest,
    target_profile: ImpossiblePortTargetProfile,
    budget: HardwareTargetBudget,
    tier: TranscodeQualityTier,
    source_total_disk: u64,
    source_total_vram: u64,
) -> Result<EvaluatedTierPass, TranscodeBudgetError> {
    if tier == TranscodeQualityTier::Tier5Micro64KiB {
        return evaluate_micro_64kib_pass(
            manifest,
            target_profile,
            budget,
            source_total_disk,
            source_total_vram,
        );
    }

    let mut decisions = Vec::with_capacity(manifest.entries.len());
    let mut final_texture_disk_bytes = 0u64;
    let mut final_geometry_disk_bytes = 0u64;
    let mut final_audio_disk_bytes = 0u64;
    let mut final_audio_sample_bytes = 0u64;
    let mut final_animation_disk_bytes = 0u64;
    let mut final_volumetric_disk_bytes = 0u64;
    let mut sum_transcoded_vram_bytes = 0u64;

    let mut hero_preserved = 0usize;
    let mut impostor_collapsed = 0usize;
    let mut modal_audio_count = 0usize;
    let mut analytic_pbr_count = 0usize;
    let mut fntc_count = 0usize;
    let mut effective_draw_tris = 0.0_f64;

    for entry in &manifest.entries {
        let decision = transcode_single_entry(entry, tier);
        match entry.kind {
            SourceAaaAssetKind::TextureSet4K_8K => {
                final_texture_disk_bytes =
                    final_texture_disk_bytes.saturating_add(decision.transcoded_disk_bytes);
            }
            SourceAaaAssetKind::HighPolyStaticMesh | SourceAaaAssetKind::SkinnedHeroCharacter => {
                final_geometry_disk_bytes =
                    final_geometry_disk_bytes.saturating_add(decision.transcoded_disk_bytes);
            }
            SourceAaaAssetKind::UncompressedWavFoleyBank => {
                final_audio_disk_bytes =
                    final_audio_disk_bytes.saturating_add(decision.transcoded_disk_bytes);
                if let AssetTransformDetail::Audio(
                    AudioTranscodeMethod::ZeroSampleModalWaveguidePatch {
                        zero_wav_sample_bytes,
                        ..
                    },
                ) = decision.detail
                    && !zero_wav_sample_bytes
                {
                    final_audio_sample_bytes =
                        final_audio_sample_bytes.saturating_add(decision.transcoded_disk_bytes);
                }
            }
            SourceAaaAssetKind::CrowdAnimationBank => {
                final_animation_disk_bytes =
                    final_animation_disk_bytes.saturating_add(decision.transcoded_disk_bytes);
            }
            SourceAaaAssetKind::VolumetricVdbCache => {
                final_volumetric_disk_bytes =
                    final_volumetric_disk_bytes.saturating_add(decision.transcoded_disk_bytes);
            }
        }

        if decision.hero_quality_preserved {
            hero_preserved += 1;
        }
        match &decision.detail {
            AssetTransformDetail::Texture(TextureTranscodeMethod::FntcNeuralTextureSet {
                ..
            }) => {
                fntc_count += 1;
            }
            AssetTransformDetail::Texture(TextureTranscodeMethod::HybridFntcAndAnalyticPbr {
                ..
            }) => {
                fntc_count += 1;
                analytic_pbr_count += 1;
            }
            AssetTransformDetail::Texture(TextureTranscodeMethod::AnalyticMathPbrPalette {
                ..
            }) => {
                analytic_pbr_count += 1;
            }
            AssetTransformDetail::Geometry(
                GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                    distant_reduction,
                    ..
                },
            ) => {
                impostor_collapsed += 1;
                effective_draw_tris +=
                    (entry.triangle_count as f64) / f64::from((*distant_reduction).max(1.0));
            }
            AssetTransformDetail::Geometry(
                GeometryTranscodeMethod::OctahedralImpostor8x8Only {
                    reduction_factor, ..
                },
            ) => {
                impostor_collapsed += 1;
                effective_draw_tris +=
                    (entry.triangle_count as f64) / f64::from((*reduction_factor).max(1.0));
            }
            AssetTransformDetail::Geometry(GeometryTranscodeMethod::QemMeshletDag12B {
                qem_ratio,
                ..
            }) => {
                effective_draw_tris +=
                    (entry.triangle_count as f64) / f64::from((*qem_ratio).max(1.0));
            }
            AssetTransformDetail::Audio(_) => {
                modal_audio_count += 1;
            }
            _ => {}
        }

        sum_transcoded_vram_bytes =
            sum_transcoded_vram_bytes.saturating_add(decision.transcoded_vram_bytes);
        decisions.push(decision);
    }

    let final_disk_bytes = final_texture_disk_bytes
        .saturating_add(final_geometry_disk_bytes)
        .saturating_add(final_audio_disk_bytes)
        .saturating_add(final_animation_disk_bytes)
        .saturating_add(final_volumetric_disk_bytes);

    // OutOfCore200GbDirector working-set streaming + TransientVramAliaser VisBuffer heap (~28 MiB).
    let transient_visbuf_heap_bytes = 28 * MIB;
    let peak_vram_bytes = ((sum_transcoded_vram_bytes as f64)
        * f64::from(budget.streaming_working_set_fraction))
    .round() as u64
        + transient_visbuf_heap_bytes;

    let render_pipeline = TranscodedRenderPipelineConfig {
        vis_buffer_zero_overdraw: true,
        vrs_peripheral_mode: tier.vrs_mode(),
        foreplay_sr_enabled: true,
        foreplay_sr_internal_scale: tier.foreplay_sr_scale(),
        microframe_extrapolation_enabled: true,
        target_fps: budget.target_fps,
    };

    let estimated_frame_time_ms =
        estimate_frame_time_ms(budget.gpu_tflops, &render_pipeline, effective_draw_tris);
    let estimated_fps = 1000.0 / estimated_frame_time_ms.max(0.1);

    let overall_compression_ratio = if final_disk_bytes > 0 {
        source_total_disk as f64 / final_disk_bytes as f64
    } else {
        source_total_disk as f64
    };
    let vram_compression_ratio = if peak_vram_bytes > 0 {
        source_total_vram as f64 / peak_vram_bytes as f64
    } else {
        source_total_vram as f64
    };

    let budget_verified = final_disk_bytes <= budget.max_disk_bytes
        && peak_vram_bytes <= budget.max_vram_bytes
        && estimated_frame_time_ms <= budget.max_frame_time_ms;

    let receipt = ImpossiblePortReceipt {
        game_title: manifest.game_title.clone(),
        target_profile,
        source_total_disk_bytes: source_total_disk,
        source_total_vram_bytes: source_total_vram,
        final_disk_bytes,
        peak_vram_bytes,
        final_texture_disk_bytes,
        final_geometry_disk_bytes,
        final_audio_disk_bytes,
        final_audio_sample_bytes,
        final_animation_disk_bytes,
        final_volumetric_disk_bytes,
        overall_compression_ratio,
        vram_compression_ratio,
        estimated_frame_time_ms,
        estimated_fps,
        hero_assets_preserved_count: hero_preserved,
        impostor_collapsed_assets_count: impostor_collapsed,
        modal_audio_synthesized_count: modal_audio_count,
        analytic_pbr_material_count: analytic_pbr_count,
        fntc_material_count: fntc_count,
        budget_verified,
    };

    Ok(EvaluatedTierPass {
        decisions,
        render_pipeline,
        receipt,
        micro_cartridge_bytes: None,
    })
}

fn evaluate_micro_64kib_pass(
    manifest: &SourceAaaManifest,
    target_profile: ImpossiblePortTargetProfile,
    budget: HardwareTargetBudget,
    source_total_disk: u64,
    source_total_vram: u64,
) -> Result<EvaluatedTierPass, TranscodeBudgetError> {
    let mut nodes = Vec::new();
    let mut recipes = Vec::new();
    let mut palette = Vec::new();
    let mut audio_patches = Vec::new();
    let mut decisions = Vec::with_capacity(manifest.entries.len());

    let mut hero_preserved = 0usize;
    let mut impostor_collapsed = 0usize;
    let mut modal_audio_count = 0usize;
    let mut analytic_pbr_count = 0usize;

    // Limit physical node count so encoded `.fpck-v2` stays strictly <= 65,536 bytes even for
    // huge input manifests, while summarizing every asset entry in `decisions`.
    let max_nodes = 48usize;

    for (idx, entry) in manifest.entries.iter().enumerate() {
        let preset = infer_analytic_preset(&entry.asset_id, entry.importance);
        let modal_preset = infer_modal_preset(&entry.asset_id, entry.importance);
        let shape = infer_micro_shape(entry.kind, entry.importance);

        let palette_id = (palette.len() as u8).min(15);
        if palette.len() < 16 {
            palette.push(MicroAnalyticPbrEntry {
                palette_id,
                preset,
                base_color: [0.55, 0.58, 0.62],
                roughness: 0.45,
                metallic: if entry.importance == AssetSemanticImportance::HeroCritical {
                    0.7
                } else {
                    0.1
                },
                clear_coat: 0.25,
            });
        }

        let recipe_id = (recipes.len() as u16 + 1).min(16);
        if recipes.len() < 16 {
            recipes.push(MicroGeometryRecipe {
                recipe_id,
                shape,
                subdivisions: 12,
                half_extents: [2.0, 2.0, 2.0],
                corner_radius: 0.1,
                twist_rad: 0.0,
            });
        }

        let patch_id = (audio_patches.len() as u16).min(15);
        if audio_patches.len() < 16 && entry.kind == SourceAaaAssetKind::UncompressedWavFoleyBank {
            audio_patches.push(MicroAudioPatch {
                patch_id,
                kind: MicroAudioPatchKind::ModalResonator,
                modal_preset,
                frequency_hz: modal_preset.base_frequency_hz(),
                brightness: 0.7,
                decay_seconds: 1.1,
                size_scale: 1.0,
            });
        }

        if nodes.len() < max_nodes {
            let class = match entry.kind {
                SourceAaaAssetKind::SkinnedHeroCharacter => MicroNodeClass::CharacterBody3D,
                SourceAaaAssetKind::UncompressedWavFoleyBank => MicroNodeClass::AudioStreamPlayer3D,
                SourceAaaAssetKind::VolumetricVdbCache => MicroNodeClass::WorldEnvironment,
                _ => MicroNodeClass::MeshInstance3D,
            };
            let short_name: String = entry.asset_id.chars().take(24).collect();
            nodes.push(MicroSceneNode {
                node_index: idx as u16,
                parent_index: None,
                class,
                recipe_id,
                material_id: palette_id,
                audio_patch_id: patch_id,
                position: [(idx as f32) * 4.0, 0.0, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                name: short_name,
            });
        }

        let is_hero = entry.importance == AssetSemanticImportance::HeroCritical;
        if is_hero {
            hero_preserved += 1;
        }

        let detail = match entry.kind {
            SourceAaaAssetKind::TextureSet4K_8K => {
                analytic_pbr_count += 1;
                AssetTransformDetail::Texture(TextureTranscodeMethod::AnalyticMathPbrPalette {
                    preset,
                    zero_texture_bytes: true,
                })
            }
            SourceAaaAssetKind::HighPolyStaticMesh | SourceAaaAssetKind::SkinnedHeroCharacter => {
                impostor_collapsed += 1;
                AssetTransformDetail::Geometry(GeometryTranscodeMethod::ProceduralSdfMicroRecipe {
                    shape,
                })
            }
            SourceAaaAssetKind::UncompressedWavFoleyBank => {
                modal_audio_count += 1;
                AssetTransformDetail::Audio(AudioTranscodeMethod::ZeroSampleModalWaveguidePatch {
                    preset: modal_preset,
                    include_transient_exciter: false,
                    zero_wav_sample_bytes: true,
                })
            }
            SourceAaaAssetKind::CrowdAnimationBank => {
                AssetTransformDetail::Animation(AnimTranscodeMethod::ProceduralVatCrowd64BOnly)
            }
            SourceAaaAssetKind::VolumetricVdbCache => AssetTransformDetail::Volumetric(
                VolumetricTranscodeMethod::AnalyticHeightFogAndBillboardRecipe,
            ),
        };

        decisions.push(TranscodedAssetDecision {
            asset_id: entry.asset_id.clone(),
            kind: entry.kind,
            importance: entry.importance,
            raw_disk_bytes: entry.raw_disk_bytes,
            transcoded_disk_bytes: 0,
            raw_vram_bytes: entry.raw_vram_bytes,
            transcoded_vram_bytes: 256 * 1024,
            hero_quality_preserved: is_hero,
            detail,
        });
    }

    if audio_patches.is_empty() {
        audio_patches.push(MicroAudioPatch {
            patch_id: 0,
            kind: MicroAudioPatchKind::ModalResonator,
            modal_preset: SurfaceMaterialModalPreset::TemperedSteel,
            frequency_hz: 420.0,
            brightness: 0.8,
            decay_seconds: 1.2,
            size_scale: 1.0,
        });
    }

    let cart = Micro64KiBCartridge {
        scene_name: manifest.game_title.chars().take(32).collect(),
        nodes,
        geometry_recipes: recipes,
        material_palette: palette,
        audio_patches,
        feel_specs: vec![
            MicroFeelSpecEntry {
                key: "render.foreplay_sr_scale".into(),
                value: 0.50,
                min: 0.50,
                max: 1.00,
            },
            MicroFeelSpecEntry {
                key: "physics.gravity".into(),
                value: 9.81,
                min: 1.0,
                max: 30.0,
            },
        ],
    };

    let encoded_cartridge = cart
        .encode_fpck_v2()
        .map_err(|e| TranscodeBudgetError::MicroCartridgePack(e.to_string()))?;
    let final_disk_bytes = encoded_cartridge.len() as u64;
    let peak_vram_bytes = 8 * MIB; // Pure procedural SDF + VisBuffer runtime heap

    let render_pipeline = TranscodedRenderPipelineConfig {
        vis_buffer_zero_overdraw: true,
        vrs_peripheral_mode: VrsPeripheralMode::Vrs2x2And4x4Peripheral,
        foreplay_sr_enabled: true,
        foreplay_sr_internal_scale: 0.50,
        microframe_extrapolation_enabled: true,
        target_fps: budget.target_fps,
    };

    let estimated_frame_time_ms =
        estimate_frame_time_ms(budget.gpu_tflops, &render_pipeline, 45_000.0);
    let estimated_fps = 1000.0 / estimated_frame_time_ms.max(0.1);
    let budget_verified = final_disk_bytes <= budget.max_disk_bytes
        && peak_vram_bytes <= budget.max_vram_bytes
        && estimated_frame_time_ms <= budget.max_frame_time_ms;

    let receipt = ImpossiblePortReceipt {
        game_title: manifest.game_title.clone(),
        target_profile,
        source_total_disk_bytes: source_total_disk,
        source_total_vram_bytes: source_total_vram,
        final_disk_bytes,
        peak_vram_bytes,
        final_texture_disk_bytes: 0,
        final_geometry_disk_bytes: final_disk_bytes,
        final_audio_disk_bytes: 0,
        final_audio_sample_bytes: 0,
        final_animation_disk_bytes: 0,
        final_volumetric_disk_bytes: 0,
        overall_compression_ratio: source_total_disk as f64 / (final_disk_bytes.max(1) as f64),
        vram_compression_ratio: source_total_vram as f64 / (peak_vram_bytes.max(1) as f64),
        estimated_frame_time_ms,
        estimated_fps,
        hero_assets_preserved_count: hero_preserved,
        impostor_collapsed_assets_count: impostor_collapsed,
        modal_audio_synthesized_count: modal_audio_count,
        analytic_pbr_material_count: analytic_pbr_count,
        fntc_material_count: 0,
        budget_verified,
    };

    Ok(EvaluatedTierPass {
        decisions,
        render_pipeline,
        receipt,
        micro_cartridge_bytes: Some(encoded_cartridge),
    })
}

fn transcode_single_entry(
    entry: &SourceAaaAssetEntry,
    tier: TranscodeQualityTier,
) -> TranscodedAssetDecision {
    let is_hero = entry.importance == AssetSemanticImportance::HeroCritical;
    let preset = infer_analytic_preset(&entry.asset_id, entry.importance);
    let modal_preset = infer_modal_preset(&entry.asset_id, entry.importance);

    let (disk_bytes, vram_bytes, detail) = match entry.kind {
        SourceAaaAssetKind::TextureSet4K_8K => transcode_texture_entry(entry, tier, preset),
        SourceAaaAssetKind::HighPolyStaticMesh => transcode_static_mesh_entry(entry, tier),
        SourceAaaAssetKind::SkinnedHeroCharacter => transcode_hero_character_entry(entry, tier),
        SourceAaaAssetKind::UncompressedWavFoleyBank => {
            transcode_audio_entry(entry, tier, modal_preset)
        }
        SourceAaaAssetKind::VolumetricVdbCache => transcode_volumetric_entry(entry, tier),
        SourceAaaAssetKind::CrowdAnimationBank => transcode_anim_entry(entry, tier),
    };

    TranscodedAssetDecision {
        asset_id: entry.asset_id.clone(),
        kind: entry.kind,
        importance: entry.importance,
        raw_disk_bytes: entry.raw_disk_bytes,
        transcoded_disk_bytes: disk_bytes,
        raw_vram_bytes: entry.raw_vram_bytes,
        transcoded_vram_bytes: vram_bytes,
        hero_quality_preserved: is_hero,
        detail,
    }
}

fn transcode_texture_entry(
    entry: &SourceAaaAssetEntry,
    tier: TranscodeQualityTier,
    preset: AnalyticMaterialPreset,
) -> (u64, u64, AssetTransformDetail) {
    let (ratio, method) = match (tier, entry.importance) {
        (TranscodeQualityTier::Tier0UltraPort, _) => (
            18.0,
            TextureTranscodeMethod::FntcNeuralTextureSet {
                compression_ratio: 18,
                preserve_4k_latents: true,
            },
        ),
        (TranscodeQualityTier::Tier1Balanced120Fps, AssetSemanticImportance::HeroCritical) => (
            24.0,
            TextureTranscodeMethod::FntcNeuralTextureSet {
                compression_ratio: 24,
                preserve_4k_latents: true,
            },
        ),
        (TranscodeQualityTier::Tier1Balanced120Fps, AssetSemanticImportance::WorldArchitecture) => {
            (
                28.0,
                TextureTranscodeMethod::FntcNeuralTextureSet {
                    compression_ratio: 28,
                    preserve_4k_latents: true,
                },
            )
        }
        (TranscodeQualityTier::Tier1Balanced120Fps, AssetSemanticImportance::FoliageProp) => (
            64.0,
            TextureTranscodeMethod::HybridFntcAndAnalyticPbr {
                fntc_ratio: 32,
                analytic_substitution_pct: 50,
            },
        ),
        (TranscodeQualityTier::Tier1Balanced120Fps, _) => (
            256.0,
            TextureTranscodeMethod::AnalyticMathPbrPalette {
                preset,
                zero_texture_bytes: false,
            },
        ),
        (TranscodeQualityTier::Tier2CompactMobile, AssetSemanticImportance::HeroCritical) => (
            30.0,
            TextureTranscodeMethod::FntcNeuralTextureSet {
                compression_ratio: 30,
                preserve_4k_latents: true,
            },
        ),
        (TranscodeQualityTier::Tier2CompactMobile, AssetSemanticImportance::WorldArchitecture) => (
            90.0,
            TextureTranscodeMethod::HybridFntcAndAnalyticPbr {
                fntc_ratio: 36,
                analytic_substitution_pct: 60,
            },
        ),
        (TranscodeQualityTier::Tier2CompactMobile, AssetSemanticImportance::FoliageProp) => (
            256.0,
            TextureTranscodeMethod::AnalyticMathPbrPalette {
                preset,
                zero_texture_bytes: false,
            },
        ),
        (TranscodeQualityTier::Tier2CompactMobile, _) => (
            0.0,
            TextureTranscodeMethod::AnalyticMathPbrPalette {
                preset,
                zero_texture_bytes: true,
            },
        ),
        (TranscodeQualityTier::Tier3AggressiveHandheld, AssetSemanticImportance::HeroCritical) => (
            36.0,
            TextureTranscodeMethod::FntcNeuralTextureSet {
                compression_ratio: 36,
                preserve_4k_latents: false,
            },
        ),
        (
            TranscodeQualityTier::Tier3AggressiveHandheld,
            AssetSemanticImportance::WorldArchitecture,
        ) => (
            240.0,
            TextureTranscodeMethod::HybridFntcAndAnalyticPbr {
                fntc_ratio: 36,
                analytic_substitution_pct: 85,
            },
        ),
        (TranscodeQualityTier::Tier3AggressiveHandheld, AssetSemanticImportance::FoliageProp) => (
            1_024.0,
            TextureTranscodeMethod::AnalyticMathPbrPalette {
                preset,
                zero_texture_bytes: false,
            },
        ),
        (TranscodeQualityTier::Tier3AggressiveHandheld, _) => (
            0.0,
            TextureTranscodeMethod::AnalyticMathPbrPalette {
                preset,
                zero_texture_bytes: true,
            },
        ),
        (TranscodeQualityTier::Tier4WebStream128MB, AssetSemanticImportance::HeroCritical) => (
            576.0,
            TextureTranscodeMethod::FntcNeuralTextureSet {
                compression_ratio: 36,
                preserve_4k_latents: false,
            },
        ),
        (TranscodeQualityTier::Tier4WebStream128MB, _)
        | (TranscodeQualityTier::Tier5Micro64KiB, _) => (
            0.0,
            TextureTranscodeMethod::AnalyticMathPbrPalette {
                preset,
                zero_texture_bytes: true,
            },
        ),
    };

    let (disk, vram) = if ratio <= 0.0 {
        (0, 0)
    } else {
        (
            scale_bytes(entry.raw_disk_bytes, ratio, 4096),
            scale_bytes(entry.raw_vram_bytes, (ratio * 0.45).max(12.0), 4096),
        )
    };
    (disk, vram, AssetTransformDetail::Texture(method))
}

fn transcode_static_mesh_entry(
    entry: &SourceAaaAssetEntry,
    tier: TranscodeQualityTier,
) -> (u64, u64, AssetTransformDetail) {
    let base_cutoff = entry.cutoff_m.max(20.0);
    let (ratio, method) = match (tier, entry.importance) {
        (TranscodeQualityTier::Tier0UltraPort, AssetSemanticImportance::DistantVista) => (
            60.0,
            GeometryTranscodeMethod::OctahedralImpostor8x8Only {
                impostor_cutoff_m: base_cutoff * 0.8,
                reduction_factor: 60.0,
            },
        ),
        (TranscodeQualityTier::Tier0UltraPort, _) => (
            6.0,
            GeometryTranscodeMethod::QemMeshletDag12B {
                qem_ratio: 6.0,
                vertex_stride_bytes: 12,
            },
        ),
        (TranscodeQualityTier::Tier1Balanced120Fps, AssetSemanticImportance::DistantVista) => (
            250.0,
            GeometryTranscodeMethod::OctahedralImpostor8x8Only {
                impostor_cutoff_m: base_cutoff * 0.65,
                reduction_factor: 250.0,
            },
        ),
        (TranscodeQualityTier::Tier1Balanced120Fps, AssetSemanticImportance::FoliageProp) => (
            50.0,
            GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                near_qem_ratio: 8.0,
                impostor_cutoff_m: (base_cutoff * 0.7).min(65.0),
                distant_reduction: 50.0,
            },
        ),
        (TranscodeQualityTier::Tier1Balanced120Fps, _) => (
            12.0,
            GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                near_qem_ratio: 8.0,
                impostor_cutoff_m: base_cutoff,
                distant_reduction: 12.0,
            },
        ),
        (TranscodeQualityTier::Tier2CompactMobile, AssetSemanticImportance::DistantVista) => (
            400.0,
            GeometryTranscodeMethod::OctahedralImpostor8x8Only {
                impostor_cutoff_m: base_cutoff * 0.5,
                reduction_factor: 400.0,
            },
        ),
        (TranscodeQualityTier::Tier2CompactMobile, AssetSemanticImportance::FoliageProp) => (
            120.0,
            GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                near_qem_ratio: 10.0,
                impostor_cutoff_m: 40.0,
                distant_reduction: 120.0,
            },
        ),
        (TranscodeQualityTier::Tier2CompactMobile, _) => (
            20.0,
            GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                near_qem_ratio: 10.0,
                impostor_cutoff_m: 90.0,
                distant_reduction: 20.0,
            },
        ),
        (TranscodeQualityTier::Tier3AggressiveHandheld, AssetSemanticImportance::DistantVista) => (
            500.0,
            GeometryTranscodeMethod::OctahedralImpostor8x8Only {
                impostor_cutoff_m: 120.0,
                reduction_factor: 500.0,
            },
        ),
        (TranscodeQualityTier::Tier3AggressiveHandheld, AssetSemanticImportance::FoliageProp) => (
            250.0,
            GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                near_qem_ratio: 14.0,
                impostor_cutoff_m: 25.0,
                distant_reduction: 250.0,
            },
        ),
        (TranscodeQualityTier::Tier3AggressiveHandheld, _) => (
            45.0,
            GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                near_qem_ratio: 14.0,
                impostor_cutoff_m: 60.0,
                distant_reduction: 45.0,
            },
        ),
        (TranscodeQualityTier::Tier4WebStream128MB, AssetSemanticImportance::DistantVista)
        | (TranscodeQualityTier::Tier4WebStream128MB, AssetSemanticImportance::FoliageProp) => (
            2_500.0,
            GeometryTranscodeMethod::OctahedralImpostor8x8Only {
                impostor_cutoff_m: 20.0,
                reduction_factor: 2_500.0,
            },
        ),
        (TranscodeQualityTier::Tier4WebStream128MB, _) => (
            600.0,
            GeometryTranscodeMethod::QemMeshletWithOctahedralImpostor8x8 {
                near_qem_ratio: 24.0,
                impostor_cutoff_m: 35.0,
                distant_reduction: 600.0,
            },
        ),
        (TranscodeQualityTier::Tier5Micro64KiB, _) => (
            500_000.0,
            GeometryTranscodeMethod::ProceduralSdfMicroRecipe {
                shape: MicroProceduralShape::SdfRoundedBox,
            },
        ),
    };

    let disk = scale_bytes(entry.raw_disk_bytes, ratio, 1024);
    let vram = scale_bytes(entry.raw_vram_bytes, (ratio * 0.5).max(6.0), 1024);
    (disk, vram, AssetTransformDetail::Geometry(method))
}

fn transcode_hero_character_entry(
    entry: &SourceAaaAssetEntry,
    tier: TranscodeQualityTier,
) -> (u64, u64, AssetTransformDetail) {
    let qem_ratio: f32 = match tier {
        TranscodeQualityTier::Tier0UltraPort => 4.0,
        TranscodeQualityTier::Tier1Balanced120Fps => 10.0,
        TranscodeQualityTier::Tier2CompactMobile => 14.0,
        TranscodeQualityTier::Tier3AggressiveHandheld => 24.0,
        TranscodeQualityTier::Tier4WebStream128MB => 320.0,
        TranscodeQualityTier::Tier5Micro64KiB => 100_000.0,
    };
    let ratio_f64 = f64::from(qem_ratio);
    let disk = scale_bytes(entry.raw_disk_bytes, ratio_f64, 4096);
    let vram = scale_bytes(entry.raw_vram_bytes, (ratio_f64 * 0.5).max(4.0), 4096);
    (
        disk,
        vram,
        AssetTransformDetail::Geometry(GeometryTranscodeMethod::QemMeshletDag12B {
            qem_ratio,
            vertex_stride_bytes: 12,
        }),
    )
}

fn transcode_audio_entry(
    entry: &SourceAaaAssetEntry,
    tier: TranscodeQualityTier,
    preset: SurfaceMaterialModalPreset,
) -> (u64, u64, AssetTransformDetail) {
    let is_hero = entry.importance == AssetSemanticImportance::HeroCritical;
    let (ratio, include_transient, zero_samples) = match tier {
        TranscodeQualityTier::Tier0UltraPort => (1_500.0, is_hero, true),
        TranscodeQualityTier::Tier1Balanced120Fps => (2_500.0, is_hero, true),
        TranscodeQualityTier::Tier2CompactMobile => (5_000.0, is_hero, true),
        TranscodeQualityTier::Tier3AggressiveHandheld => (10_000.0, is_hero, true),
        TranscodeQualityTier::Tier4WebStream128MB | TranscodeQualityTier::Tier5Micro64KiB => {
            (1_000_000.0, false, true)
        }
    };
    let disk = scale_bytes(entry.raw_disk_bytes, ratio, 64);
    let vram = 4096;
    (
        disk,
        vram,
        AssetTransformDetail::Audio(AudioTranscodeMethod::ZeroSampleModalWaveguidePatch {
            preset,
            include_transient_exciter: include_transient,
            zero_wav_sample_bytes: zero_samples,
        }),
    )
}

fn transcode_volumetric_entry(
    entry: &SourceAaaAssetEntry,
    tier: TranscodeQualityTier,
) -> (u64, u64, AssetTransformDetail) {
    let (ratio, method) = match tier {
        TranscodeQualityTier::Tier0UltraPort => (
            24.0,
            VolumetricTranscodeMethod::QuantizedSparseFroxel { ratio: 24 },
        ),
        TranscodeQualityTier::Tier1Balanced120Fps => (
            200.0,
            VolumetricTranscodeMethod::QuantizedSparseFroxel { ratio: 200 },
        ),
        TranscodeQualityTier::Tier2CompactMobile => (
            1_000.0,
            VolumetricTranscodeMethod::AnalyticHeightFogAndBillboardRecipe,
        ),
        TranscodeQualityTier::Tier3AggressiveHandheld => (
            5_000.0,
            VolumetricTranscodeMethod::AnalyticHeightFogAndBillboardRecipe,
        ),
        TranscodeQualityTier::Tier4WebStream128MB | TranscodeQualityTier::Tier5Micro64KiB => (
            1_000_000.0,
            VolumetricTranscodeMethod::AnalyticHeightFogAndBillboardRecipe,
        ),
    };
    let disk = scale_bytes(entry.raw_disk_bytes, ratio, 256);
    let vram = scale_bytes(entry.raw_vram_bytes, ratio.min(2048.0), 4096);
    (disk, vram, AssetTransformDetail::Volumetric(method))
}

fn transcode_anim_entry(
    entry: &SourceAaaAssetEntry,
    tier: TranscodeQualityTier,
) -> (u64, u64, AssetTransformDetail) {
    let (ratio, method) = match tier {
        TranscodeQualityTier::Tier0UltraPort => {
            (10.0, AnimTranscodeMethod::AclVariableBitrate { ratio: 10 })
        }
        TranscodeQualityTier::Tier1Balanced120Fps => (
            40.0,
            AnimTranscodeMethod::AclAndVatCrowd64B {
                acl_ratio: 10,
                vat_ratio: 64,
            },
        ),
        TranscodeQualityTier::Tier2CompactMobile => (
            128.0,
            AnimTranscodeMethod::AclAndVatCrowd64B {
                acl_ratio: 12,
                vat_ratio: 128,
            },
        ),
        TranscodeQualityTier::Tier3AggressiveHandheld => (
            200.0,
            AnimTranscodeMethod::AclAndVatCrowd64B {
                acl_ratio: 14,
                vat_ratio: 200,
            },
        ),
        TranscodeQualityTier::Tier4WebStream128MB | TranscodeQualityTier::Tier5Micro64KiB => {
            (1_200.0, AnimTranscodeMethod::ProceduralVatCrowd64BOnly)
        }
    };
    let disk = scale_bytes(entry.raw_disk_bytes, ratio, 64);
    let vram = scale_bytes(entry.raw_vram_bytes, (ratio * 0.5).max(8.0), 64);
    (disk, vram, AssetTransformDetail::Animation(method))
}

fn scale_bytes(raw: u64, divisor: f64, min_bytes: u64) -> u64 {
    if raw == 0 {
        return 0;
    }
    let scaled = ((raw as f64) / divisor.max(1.0)).ceil() as u64;
    scaled.max(min_bytes).min(raw)
}

fn estimate_frame_time_ms(
    gpu_tflops: f32,
    pipeline: &TranscodedRenderPipelineConfig,
    effective_tris: f64,
) -> f32 {
    // 1080p base pixel shading load scaled by ForeplaySR^2, VRS, and VisBuffer zero-overdraw.
    let base_gpu_factor = (2.0 / gpu_tflops.max(0.5)).clamp(0.25, 2.2);
    let sr_pixel_ratio = pipeline.foreplay_sr_internal_scale * pipeline.foreplay_sr_internal_scale;
    let vrs_ratio = match pipeline.vrs_peripheral_mode {
        VrsPeripheralMode::Disabled => 1.0,
        VrsPeripheralMode::Vrs2x2Peripheral => 0.78,
        VrsPeripheralMode::Vrs2x2And4x4Peripheral => 0.65,
    };
    let visbuf_overdraw = if pipeline.vis_buffer_zero_overdraw {
        1.0
    } else {
        2.4
    };

    // Tri throughput in millions per frame after QEM/impostor culling (~6% visible in frustum).
    let visible_million_tris = ((effective_tris * 0.06) / 1_000_000.0).clamp(0.1, 18.0) as f32;
    let geom_ms = 0.6 + visible_million_tris * 0.14 * base_gpu_factor;
    let shade_ms = 4.8 * sr_pixel_ratio * vrs_ratio * visbuf_overdraw * base_gpu_factor;
    let sr_reconstruct_ms = if pipeline.foreplay_sr_enabled {
        0.55 * base_gpu_factor
    } else {
        0.0
    };
    let microframe_factor = if pipeline.microframe_extrapolation_enabled {
        0.78
    } else {
        1.0
    };

    ((geom_ms + shade_ms + sr_reconstruct_ms) * microframe_factor).clamp(1.2, 33.3)
}

fn infer_analytic_preset(
    asset_id: &str,
    importance: AssetSemanticImportance,
) -> AnalyticMaterialPreset {
    let lower = asset_id.to_ascii_lowercase();
    if lower.contains("foliage") || lower.contains("tree") || lower.contains("leaf") {
        AnalyticMaterialPreset::Foliage
    } else if lower.contains("bark") || lower.contains("wood") {
        AnalyticMaterialPreset::Bark
    } else if lower.contains("asphalt") || lower.contains("road") || lower.contains("city") {
        AnalyticMaterialPreset::Asphalt
    } else if lower.contains("metal")
        || lower.contains("steel")
        || lower.contains("vehicle")
        || importance == AssetSemanticImportance::HeroCritical
    {
        AnalyticMaterialPreset::RustMetal
    } else {
        AnalyticMaterialPreset::Stone
    }
}

fn infer_modal_preset(
    asset_id: &str,
    importance: AssetSemanticImportance,
) -> SurfaceMaterialModalPreset {
    let lower = asset_id.to_ascii_lowercase();
    if lower.contains("wood") || lower.contains("foliage") {
        SurfaceMaterialModalPreset::HollowWood
    } else if lower.contains("glass") {
        SurfaceMaterialModalPreset::ShatteredGlass
    } else if lower.contains("concrete") || lower.contains("city") || lower.contains("ambience") {
        SurfaceMaterialModalPreset::WetConcrete
    } else if importance == AssetSemanticImportance::HeroCritical {
        SurfaceMaterialModalPreset::TemperedSteel
    } else {
        SurfaceMaterialModalPreset::CarbonFiberBoard
    }
}

const fn infer_micro_shape(
    kind: SourceAaaAssetKind,
    importance: AssetSemanticImportance,
) -> MicroProceduralShape {
    match (kind, importance) {
        (SourceAaaAssetKind::SkinnedHeroCharacter, _) => MicroProceduralShape::SdfCapsule,
        (_, AssetSemanticImportance::DistantVista) => MicroProceduralShape::AnalyticTerrainGrid,
        _ => MicroProceduralShape::SdfRoundedBox,
    }
}

// ============================================================================
// Tests (>= 10 comprehensive tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::{FpckV2ZeroCopyView, Micro64KiBCartridge};

    #[test]
    fn steam_deck_2gb_transcodes_200gb_aaa_manifest_under_2gb_and_120fps() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        assert!(manifest.total_raw_disk_bytes() >= 200 * GIB);

        let plan = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::SteamDeck_2GB,
        )
        .expect("SteamDeck_2GB transcode must succeed");

        assert!(plan.receipt.budget_verified);
        assert!(plan.receipt.final_disk_bytes <= 2 * GIB);
        assert!(plan.receipt.peak_vram_bytes <= 1536 * MIB);
        assert!(
            plan.receipt.overall_compression_ratio >= 90.0,
            "expected >= 90x compression, got {:.1}x",
            plan.receipt.overall_compression_ratio
        );
        assert!(plan.receipt.estimated_frame_time_ms <= 8.33);
        assert!(plan.receipt.estimated_fps >= 120.0);
        assert!(plan.render_pipeline.vis_buffer_zero_overdraw);
        assert!(plan.render_pipeline.foreplay_sr_enabled);
        assert!((plan.render_pipeline.foreplay_sr_internal_scale - 0.67).abs() < 1e-4);
    }

    #[test]
    fn browser_webgpu_128mb_transcodes_200gb_manifest_under_128mib() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        let plan = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::BrowserWebGpu_128MB,
        )
        .expect("BrowserWebGpu_128MB transcode must succeed");

        assert!(plan.receipt.budget_verified);
        assert!(plan.receipt.final_disk_bytes <= 128 * MIB);
        assert!(plan.receipt.peak_vram_bytes <= 128 * MIB);
        assert!(plan.receipt.estimated_frame_time_ms <= 8.33);
        assert!(plan.receipt.overall_compression_ratio >= 1_500.0);
    }

    #[test]
    fn micro_demo_64kib_transcodes_200gb_manifest_with_zero_texture_and_wav_sample_bytes() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        let plan = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::MicroDemo_64KiB,
        )
        .expect("MicroDemo_64KiB transcode must succeed");

        assert!(plan.receipt.budget_verified);
        assert!(plan.receipt.final_disk_bytes <= MICRO_64KIB_MAX_BYTES as u64);
        assert_eq!(plan.receipt.final_texture_disk_bytes, 0);
        assert_eq!(plan.receipt.final_audio_sample_bytes, 0);
        assert_eq!(plan.receipt.final_audio_disk_bytes, 0);
        assert_eq!(plan.receipt.fntc_material_count, 0);
        assert!(plan.receipt.analytic_pbr_material_count > 0);
        assert!(plan.receipt.modal_audio_synthesized_count > 0);

        let cart_bytes = plan
            .micro_cartridge_bytes
            .as_ref()
            .expect("micro cartridge payload present");
        assert!(cart_bytes.len() <= MICRO_64KIB_MAX_BYTES);
        let view = FpckV2ZeroCopyView::mount_borrowed(cart_bytes).expect("valid .fpck-v2");
        assert!(view.verify_64_byte_alignment());
        let decoded = Micro64KiBCartridge::decode_from_fpck_v2(cart_bytes).expect("decode");
        assert!(!decoded.nodes.is_empty());
        assert!(!decoded.audio_patches.is_empty());
    }

    #[test]
    fn thin_laptop_4gb_and_console_8gb_profiles_converge_under_budget() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();

        let laptop = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::ThinLaptop_4GB,
        )
        .expect("ThinLaptop_4GB");
        assert!(laptop.receipt.budget_verified);
        assert!(laptop.receipt.final_disk_bytes <= 4 * GIB);
        assert!(laptop.receipt.peak_vram_bytes <= 3 * GIB);
        assert!(laptop.receipt.estimated_frame_time_ms <= 8.33);

        let console = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::Console_8GB,
        )
        .expect("Console_8GB");
        assert!(console.receipt.budget_verified);
        assert!(console.receipt.final_disk_bytes <= 8 * GIB);
        assert!(console.receipt.peak_vram_bytes <= 6 * GIB);
        assert!(console.receipt.estimated_frame_time_ms <= 8.33);
        assert!(console.selected_quality_tier < laptop.selected_quality_tier);
    }

    #[test]
    fn iterative_step_down_records_rejected_passes_before_converging() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        let plan = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::SteamDeck_2GB,
        )
        .expect("converges");

        assert!(plan.step_down_iterations >= 3);
        assert_eq!(
            plan.step_down_history.len(),
            plan.step_down_iterations as usize
        );
        // Earlier iterations exceed Steam Deck 2 GiB and are marked accepted=false.
        assert!(!plan.step_down_history[0].accepted);
        assert!(plan.step_down_history[0].disk_bytes > 2 * GIB);
        // Final iteration is accepted and strictly smaller than first iteration.
        let last = plan.step_down_history.last().unwrap();
        assert!(last.accepted);
        assert!(last.disk_bytes < plan.step_down_history[0].disk_bytes);
    }

    #[test]
    fn hero_critical_assets_preserve_fntc_and_qem_meshlets_while_vistas_collapse() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        let plan = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::SteamDeck_2GB,
        )
        .expect("transcode");

        let hero_tex = plan
            .asset_decisions
            .iter()
            .find(|d| d.asset_id == "hero_protagonist_pbr_8k")
            .expect("hero tex");
        assert!(hero_tex.hero_quality_preserved);
        assert!(matches!(
            hero_tex.detail,
            AssetTransformDetail::Texture(TextureTranscodeMethod::FntcNeuralTextureSet { .. })
        ));

        let hero_mesh = plan
            .asset_decisions
            .iter()
            .find(|d| d.asset_id == "skinned_hero_cast_rigs")
            .expect("hero mesh");
        assert!(hero_mesh.hero_quality_preserved);
        assert!(matches!(
            hero_mesh.detail,
            AssetTransformDetail::Geometry(GeometryTranscodeMethod::QemMeshletDag12B {
                vertex_stride_bytes: 12,
                ..
            })
        ));

        let vista_mesh = plan
            .asset_decisions
            .iter()
            .find(|d| d.asset_id == "distant_skyline_meshes")
            .expect("vista mesh");
        assert!(!vista_mesh.hero_quality_preserved);
        assert!(matches!(
            vista_mesh.detail,
            AssetTransformDetail::Geometry(
                GeometryTranscodeMethod::OctahedralImpostor8x8Only { .. }
            )
        ));
        assert!(
            (vista_mesh.raw_disk_bytes as f64 / vista_mesh.transcoded_disk_bytes as f64) >= 400.0
        );
    }

    #[test]
    fn audio_foley_banks_achieve_over_1000x_reduction_via_modal_waveguides() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        let plan = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::SteamDeck_2GB,
        )
        .expect("transcode");

        let raw_audio: u64 = manifest
            .entries
            .iter()
            .filter(|e| e.kind == SourceAaaAssetKind::UncompressedWavFoleyBank)
            .map(|e| e.raw_disk_bytes)
            .sum();
        assert_eq!(raw_audio, 24 * GIB);
        assert_eq!(plan.receipt.final_audio_sample_bytes, 0);
        assert!(
            (raw_audio as f64 / plan.receipt.final_audio_disk_bytes as f64) >= 1_000.0,
            "audio compression ratio must exceed 1000x"
        );
    }

    #[test]
    fn render_pipeline_auto_config_enables_visbuffer_vrs_and_foreplay_sr() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        for profile in [
            ImpossiblePortTargetProfile::SteamDeck_2GB,
            ImpossiblePortTargetProfile::ThinLaptop_4GB,
            ImpossiblePortTargetProfile::Console_8GB,
            ImpossiblePortTargetProfile::BrowserWebGpu_128MB,
            ImpossiblePortTargetProfile::MicroDemo_64KiB,
        ] {
            let plan = ImpossiblePortTranscoder::transcode_manifest(&manifest, profile)
                .expect("profile must converge");
            assert!(plan.render_pipeline.vis_buffer_zero_overdraw);
            assert!(plan.render_pipeline.foreplay_sr_enabled);
            assert!(plan.render_pipeline.microframe_extrapolation_enabled);
            assert_ne!(
                plan.render_pipeline.vrs_peripheral_mode,
                VrsPeripheralMode::Disabled
            );
            assert_eq!(
                plan.render_pipeline
                    .vrs_peripheral_mode
                    .max_peripheral_tile_rate(),
                VrsTileRate::R4x4
            );
        }
    }

    #[test]
    fn impossibly_tiny_custom_budget_returns_budget_exhausted_error() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        let impossible = ImpossiblePortTargetProfile::Custom(HardwareTargetBudget {
            max_disk_bytes: 128 * 1024, // 128 KiB -> cannot fit Tier4 and Tier5 skipped (> 64 KiB)
            max_vram_bytes: 128 * 1024,
            max_frame_time_ms: 8.33,
            target_fps: 120.0,
            gpu_tflops: 1.6,
            streaming_working_set_fraction: 0.65,
        });
        let err = ImpossiblePortTranscoder::transcode_manifest(&manifest, impossible).unwrap_err();
        assert!(matches!(err, TranscodeBudgetError::BudgetExhausted { .. }));
    }

    #[test]
    fn empty_or_zero_byte_manifest_is_rejected_cleanly() {
        let empty = SourceAaaManifest {
            game_title: "Empty".into(),
            source_vram_budget_bytes: GIB,
            entries: Vec::new(),
        };
        assert!(matches!(
            ImpossiblePortTranscoder::transcode_manifest(
                &empty,
                ImpossiblePortTargetProfile::SteamDeck_2GB
            ),
            Err(TranscodeBudgetError::InvalidManifest(_))
        ));

        let zero_bytes = SourceAaaManifest {
            game_title: "ZeroBytes".into(),
            source_vram_budget_bytes: GIB,
            entries: vec![SourceAaaAssetEntry {
                asset_id: "empty_entry".into(),
                kind: SourceAaaAssetKind::HighPolyStaticMesh,
                importance: AssetSemanticImportance::WorldArchitecture,
                raw_disk_bytes: 0,
                raw_vram_bytes: 0,
                triangle_count: 0,
                cutoff_m: 100.0,
            }],
        };
        assert!(matches!(
            ImpossiblePortTranscoder::transcode_manifest(
                &zero_bytes,
                ImpossiblePortTargetProfile::SteamDeck_2GB
            ),
            Err(TranscodeBudgetError::InvalidManifest(_))
        ));
    }

    #[test]
    fn deterministic_transcoding_produces_bit_identical_plans() {
        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
        let plan_a = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::SteamDeck_2GB,
        )
        .expect("plan_a");
        let plan_b = ImpossiblePortTranscoder::transcode_manifest(
            &manifest,
            ImpossiblePortTargetProfile::SteamDeck_2GB,
        )
        .expect("plan_b");

        assert_eq!(plan_a, plan_b);
    }

    #[test]
    fn causal_bundle_wires_fhda_world_seed_fntc_v2_and_causal_field_into_all_target_tiers() {
        use crate::causal_compiler::{
            CapturedScan, FntcV2Baker, ScanPointSample, ScanToFhdaCompiler, VompPhysGsEstimator,
        };
        use crate::khr_gaussian_spz::ExtFpCausalFieldPayload;
        use foreplay_terrain::moonshots::CompactWorldSeed;

        let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();

        // Compile real `.fhda`, `VoMP` `EXT_fp_causal_field`, `.fntc-v2`, and `CompactWorldSeed`.
        let samples: Vec<ScanPointSample> = (0..32)
            .map(|i| {
                let a = i as f32 * 0.2;
                ScanPointSample {
                    position: [a.cos(), (i as f32) * 0.05, a.sin()],
                    normal: Some([a.cos(), 0.2, a.sin()]),
                    color_rgb: Some([0.52, 0.50, 0.48]),
                    radius: 0.05,
                    roughness_hint: Some(0.55),
                    wetness_hint: Some(0.08),
                    label_hint: Some("granite".into()),
                }
            })
            .collect();
        let scan = CapturedScan::from_point_cloud("TierTestBoulder", samples).unwrap();
        let fhda_res = ScanToFhdaCompiler::default().compile(&scan).unwrap();
        let vomp = VompPhysGsEstimator::default().estimate(&scan).unwrap();
        let cf_payload = ExtFpCausalFieldPayload::from_world_field(
            &vomp.world_field,
            vomp.response_palette.gpu_cards(),
            vomp.lang_dict,
            vomp.semantic_codes,
            vomp.cluster_bindings,
        );

        let w = 64u32;
        let h = 64u32;
        let mut rgba8 = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let mortar = (y % 16) < 2 || (x % 32) < 2;
                rgba8[idx] = if mortar { 64 } else { 148 };
                rgba8[idx + 1] = if mortar { 62 } else { 96 };
                rgba8[idx + 2] = if mortar { 60 } else { 72 };
                rgba8[idx + 3] = 255;
            }
        }
        let fntc_bake = FntcV2Baker::default().bake_rgba8(w, h, &rgba8).unwrap();
        let world_seed = CompactWorldSeed::demo_open_world(2026);

        let bundle_input = CausalExportBundleInput {
            fhda_recipes: vec![fhda_res.asset],
            world_seed: Some(world_seed),
            fntc_v2_materials: vec![fntc_bake.encoded_blob],
            ext_fp_causal_field: Some(cf_payload),
        };

        // 1. SteamDeck_2GB retains all causal artifacts cleanly.
        let deck = ImpossiblePortTranscoder::transcode_manifest_with_causal_bundle(
            &manifest,
            &bundle_input,
            ImpossiblePortTargetProfile::SteamDeck_2GB,
        )
        .expect("SteamDeck_2GB causal bundle");
        assert!(deck.total_bundle_bytes <= 2 * GIB as usize);
        assert_eq!(deck.fhda_count, 1);
        assert!(deck.world_seed_bytes > 0);
        assert!(deck.fntc_v2_bytes > 0);
        assert!(deck.causal_field_bytes > 0);
        assert!(FpckV2ZeroCopyView::mount_borrowed(&deck.fpck_v2_bytes).is_ok());

        // 2. BrowserWebGpu_128MB retains all causal artifacts under 128 MiB.
        let web = ImpossiblePortTranscoder::transcode_manifest_with_causal_bundle(
            &manifest,
            &bundle_input,
            ImpossiblePortTargetProfile::BrowserWebGpu_128MB,
        )
        .expect("BrowserWebGpu_128MB causal bundle");
        assert!(web.total_bundle_bytes <= 128 * MIB as usize);
        assert_eq!(web.fhda_count, 1);
        assert!(web.fntc_v2_bytes > 0);
        assert!(FpckV2ZeroCopyView::mount_borrowed(&web.fpck_v2_bytes).is_ok());

        // 3. MicroDemo_64KiB drops heavy texture blobs and stays strictly <= 65,536 bytes!
        let micro = ImpossiblePortTranscoder::transcode_manifest_with_causal_bundle(
            &manifest,
            &bundle_input,
            ImpossiblePortTargetProfile::MicroDemo_64KiB,
        )
        .expect("MicroDemo_64KiB causal bundle");
        assert!(
            micro.total_bundle_bytes <= MICRO_64KIB_MAX_BYTES,
            "MicroDemo_64KiB bundle {} B > 65,536 B",
            micro.total_bundle_bytes
        );
        assert_eq!(micro.fntc_v2_bytes, 0);
        assert!(FpckV2ZeroCopyView::mount_borrowed(&micro.fpck_v2_bytes).is_ok());
    }
}
