//! `foreplay-persona` (`MPL-2.0`): Lean, ECS-native character creation,
//! deformation, grooming, skin optics, garment, and REA/MetaHuman ingestion
//! system for Foreplay Engine.
//!
//! Combines and upgrades:
//! - UE5 MetaHuman (`RigLogic` DNA Gen 2 v5, 263->808 PSD, `NeuralMorphModel`,
//!   `ContextualAnimation`, `Locomotor` via `foreplay-core::metahuman_contextual`)
//! - `azakhary/humanoit` (MHR Apache-2.0 parametric body, strand hair + card
//!   baking, 2-byte/vertex Separable SSS skin optics, 2D-to-3D pattern sewing)
//! - Foreplay REA (Reverse-Engineer-Anything) clean-room MetaHuman ingestion
//!   and symbolic/packed GPU-first efficiency.

pub mod anatomy;
pub mod anatomy_phenotype;
pub mod base_body;
pub mod body_mhr;
pub mod custom_mesh_conform;
pub mod detail_mesh;
pub mod dna_codec;
pub mod face_detail;
pub mod face_sculpt;
pub mod face_space;
pub mod ecs_components;
pub mod garment_cloth;
pub mod gpu_shaders;
pub mod hair_groom;
pub mod mouth;
pub mod neptune_cloth_bridge;
pub mod rea_ingest;
pub mod rig_eval;
pub mod shape_layers;
pub mod shape_space;
pub mod scalp_hair;
pub mod skin_optics;
pub mod skin_shading;

pub use anatomy_phenotype::{
    SoftTissueModel,
    ANATOMICAL_LANDMARK_COUNT, AgeLifecycleStage, AnatomicalBodySegmentDeformer,
    AnatomicalLandmark, AnatomicalLandmarkSet, AnatomicalPhenotypeParams, BodyBoneSegment,
    BoneSegmentSpec, SOMA_SHAPE_WEIGHT_COUNT, SomaUnifiedBodyAdapter, StarSparseCorrectiveRule,
    StarSparsePoseCorrective,
};
pub use base_body::{BaseBodyOptions, BaseBodySex, PersonaBaseBody};
pub use detail_mesh::PersonaDetailMesh;
pub use shape_layers::{age_weight, apply_age_posture, BodyRecipe, MIN_AGE_YEARS};
pub use shape_space::{
    build_axis_value, preset_coefficients, PersonaShapeSpace, ShapeBlockKind, ShapeSpaceError,
    ShapeSpaceMesh, ShapeTargets, SparseShapeBlock, TapeMeasurements, PRESET_COMPONENTS,
};
pub use face_sculpt::{FaceSculpt, SCULPT_CONTROLS};
pub use scalp_hair::{GrownStrand, HairOpacityMap, HairParams, HairStyle, ScalpHair};
pub use face_space::{
    face_preset, EyeGlobe, FACE_PRESETS, FaceParams, FaceRegions, FaceRig, FaceRigError, HairStrand as FaceHairStrand, IrisColour,
};
pub use body_mhr::{
    BodyMeasurements, ExtremityProfile, PersonaBodyParams, PersonaBodyPreset, PersonaBodySolver,
};
pub use custom_mesh_conform::{
    ConformQualityReport, ConformResult, CustomMeshConformer, CustomMeshInput,
    TopologyConformConfig,
};
pub use dna_codec::{
    DnaBehaviorData, DnaBlendshapeDrive, DnaBlendshapeVertexDelta, DnaCoordinateSpace,
    DnaDefinitionData, DnaError, DnaGeometryData, DnaJointDrive, DnaLayerKind, DnaLayerSummary,
    DnaParsedFile, DnaPsdEntry, DnaReader, DnaWrinkleCurveMapping, DnaWriter, dna_to_foreplay_pose,
    foreplay_to_dna_pose,
};
pub use ecs_components::{
    PersonaArchetype, PersonaDirtyFlags, PersonaExpressionState, PersonaLodTier,
    PersonaSpeechAudioBridge, PersonaToolCommand, evaluate_dirty_personas_system,
};
pub use garment_cloth::{
    GarmentBakeCache, GarmentDrapeSolver, ParametricPatternGrader, PatternPanel2D,
    PersonaBodyCapsuleSpec, SeamEdge,
};
pub use hair_groom::{
    ANY_HAIR_ABI_VERSION, DirichletDeflationResult, DirichletDermalReconstructor,
    FueShinglingPlant, GroomModifierKind, GroomNode, GroomNodeGraph, HairCardAtlas,
    HairCardQuad, HairCardTextureAtlas, HairCurveXpbdAttrs, HairGuideTube, HairLockCluster,
    HairOpticsSheen, HairStrand, HairVolumeVoxelGrid, StrandToCardBaker, densify_hero_strands,
    evaluate_hair_aging_tint, octahedral_decode_dir, octahedral_encode_dir,
};
pub use neptune_cloth_bridge::{
    NeptuneBodyRegion, NeptuneFluidSample, NeptuneWetnessField, PackedClothStrainWetness,
    pack_cloth_strain_wetness_batch,
};
pub use rea_ingest::{
    MetaHumanParityScorecard, MhpkgParityReport, ReaBudgetTarget, ReaCharacterSpec,
    ReaExtractionPlan, ReaIngestStatus, ReaSourceKind, audit_metahuman_dna_parity,
    audit_mhpkg_manifest_and_filelist, ingest_metahuman_dna_bytes,
};
pub use rig_eval::{
    PersonaJointDelta9, PersonaPsdEntry, PersonaRigOutput, PersonaRigSolver,
    ProceduralFaceLandmarks, RAW_EXPRESSION_COUNT, TOTAL_PSD_CHANNELS,
    apply_facs_expressions_procedural, apply_facs_expressions_procedural_with_landmarks,
};
pub use skin_optics::{
    MaleSkinSynthesisParams, MaleTextureUvRegions, PersonaSkinTextureGenerator,
    PersonaSkinTextureOverrides, PhysiologicalSkinState, SkinComplexionParams, SkinOpticsVertex,
    SkinWgslUniforms, pack_skin_optics_vertices, synthesize_male_albedo_and_srmf_overrides,
};
