//! `foreplay-persona` (`MPL-2.0`): Lean, ECS-native character creation,
//! deformation, grooming, skin optics, garment, and clean-room REA
//! reference-character ingestion system for Foreplay Engine.
//!
//! Combines and upgrades:
//! - Reference character format (`RigLogic` DNA Gen 2 v5, 263->808 PSD, `NeuralMorphModel`,
//!   `ContextualAnimation`, `Locomotor` via `foreplay-core::metahuman_contextual`)
//! - `azakhary/humanoit` (MHR Apache-2.0 parametric body, strand hair + card
//!   baking, 2-byte/vertex Separable SSS skin optics, 2D-to-3D pattern sewing)
//! - Foreplay REA (Reverse-Engineer-Anything) clean-room reference-character
//!   ingestion and symbolic/packed GPU-first efficiency.

#![forbid(unsafe_code)]

pub mod aging;
pub mod anatomy;
pub mod anatomy_phenotype;
pub mod fixtures;
pub mod authored_groom;
pub mod authored_groom_attachment;
pub mod body_controls;
pub mod body_controls_base;
pub mod bald;
pub mod beard;
pub mod base_body;
pub mod body_mhr;
pub mod crowd_archetype;
pub mod crowd_lod;
pub mod custom_mesh_conform;
pub mod detail_mesh;
pub mod dna_codec;
pub mod dna_interchange;
pub mod dna_v28;
pub mod dna_v28_ecs;
pub mod dna_v28_eval;
pub mod dna_v28_runtime;
pub mod dna_v28_skin;
pub mod face_anthropometry;
pub mod face_cast;
pub mod face_form;
pub mod face_instinct_bridge;
pub mod face_ideal;
mod face_ideal_cast;
pub mod face_presets;
pub mod face_lifelike;
pub mod face_build;
pub mod face_control;
pub mod face_curves;
pub mod face_sides;
pub mod face_studio;
pub mod face_tissue;
pub mod face_tissue_dynamics;
pub mod finished;
pub mod face_detail;
pub mod face_sculpt;
pub mod face_range;
pub mod skin_near;
pub mod lid_seal;
pub mod lid_shape;
pub mod lip_seal;
pub mod face_space;
pub mod ecs_components;
pub mod face_library;
pub mod garment_cloth;
pub mod garment_contact;
pub mod garment_fit;
pub mod garment_fit_glb;
pub mod garment_sim;
pub(crate) mod gltf_checked;
pub mod contact_correction;
pub mod hair_groom;
pub mod humanoit_macro;
pub mod humanoit_project;
pub mod identity_morph;
pub mod metahuman_dcc;
pub mod mhpkg;
pub mod mhpkg_look;
pub mod mhpkg_material;
pub mod mhpkg_plan;
pub mod mhr_skeleton_limits;
pub mod mhr_static;
pub mod gpu_shaders;
pub mod mouth;
pub mod makeup;
pub mod neptune_cloth_bridge;
pub mod npc_voice;
pub mod people_bridge;
pub mod film;
pub mod person_draft;
pub mod person_looks;
pub mod portrait;
pub mod provider_jobs;
pub mod rea_ingest;
pub mod rig_eval;
pub mod robe;
pub mod runtime_look;
pub mod secondary_motion;
pub mod skin_microdetail;
pub mod skin_optics;
pub mod spectral_optics;
pub mod skin_synthesis;
pub mod skin_synthesis_matsynth;
pub mod society_face_bridge;
pub mod shape_layers;
pub mod shape_space;
pub mod hair_edit;
pub mod haircut;
pub mod scalp_hair;
pub mod skin_shading;

pub use anatomy_phenotype::{
    SoftTissueModel,
    ANATOMICAL_LANDMARK_COUNT, AgeLifecycleStage, AnatomicalBodySegmentDeformer,
    AnatomicalLandmark, AnatomicalLandmarkSet, AnatomicalPhenotypeParams, BodyBoneSegment,
    BoneSegmentSpec, SOMA_SHAPE_WEIGHT_COUNT, SomaUnifiedBodyAdapter, StarSparseCorrectiveRule,
    StarSparsePoseCorrective,
};
pub use body_controls::{
    BODY_CONTROL_SPECS, BODY_CONTROLS_SCHEMA, BODY_MEASUREMENT_SPECS, BodyControlBase,
    BodyControlError, BodyControlEvaluation, BodyControlGroup, BodyControlId, BodyControlRegistry,
    BodyControlSide, BodyControlSpec, BodyControlState, BodyControlSymmetry, BodyControlUnit,
    BodyMeasurementId, BodyMeasurementRegistry, BodyMeasurementSpec, BodyMeasurementValues,
    evaluate_body_controls,
};
pub use base_body::{BaseBodyOptions, BaseBodySex, PersonaBaseBody};
pub use detail_mesh::PersonaDetailMesh;
pub use shape_layers::{age_weight, apply_age_posture, BodyRecipe, MIN_AGE_YEARS};
pub use shape_space::{
    build_axis_value, preset_coefficients, PersonaShapeSpace, ShapeBlockKind, ShapeSpaceError,
    ShapeSpaceMesh, ShapeTargets, SparseShapeBlock, TapeMeasurements, PRESET_COMPONENTS,
};
pub use face_anthropometry::{
    AnthropometryReport, FacialLandmarks, FluctuatingAsymmetry, HARMONY_SLIDERS, HarmonyProfile,
    HarmonySolver, HarmonyTarget, MetricBand, NaturalHairTone, measure_anthropometry,
    solve_harmony_sculpt,
};
pub use face_instinct_bridge::{
    HeldOutBenchmarkReport, LivingFaceTickOutput, LivingPersonaFace, LivingVitalsInput,
    SomaCraftPreset, apply_craft_fallback, benchmark_held_out_identities, face_muscles_to_instinct,
    instinct_to_face_muscles, vitals_to_face_context,
};
pub use face_tissue_dynamics::{
    BiophysicalChromophores, BurleyDiffusionProfile, CORNEA_F0, CORNEA_IOR, CheekJiggleDynamics,
    DynamicWrinkleSummary, KelvinletBrush, KelvinletKind, SPECTRAL_BANDS, StrainSample,
    SurfaceStrainSolver, apply_kelvinlets_into, cornea_f0, cornea_fresnel_schlick, eval_kelvinlet,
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
pub use dna_v28::{
    DnaV28AnimatedMaps, DnaV28Behavior, DnaV28BehaviorSummary, DnaV28BlendShapeChannels,
    DnaV28BlendShapeTarget, DnaV28ConditionalTable, DnaV28Controls, DnaV28CoordinateSystem,
    DnaV28Definition, DnaV28Descriptor, DnaV28DescriptorExt, DnaV28Document, DnaV28Error,
    DnaV28Face, DnaV28Geometry, DnaV28GeometryFingerprint, DnaV28JointBehaviorMetadata,
    DnaV28JointGroup, DnaV28JointRepresentation, DnaV28Joints, DnaV28LodMapping, DnaV28LodSummary,
    DnaV28MeshGeometry, DnaV28MeshSummary, DnaV28MetadataPair, DnaV28PsdMatrix, DnaV28RbfBehavior,
    DnaV28RbfPose, DnaV28RbfPoseExt, DnaV28RbfSolver, DnaV28RotationSequence,
    DnaV28SurjectiveMapping, DnaV28Swing, DnaV28Twist, DnaV28TwistSwingBehavior,
    DnaV28VertexLayout, DnaV28VertexSkinWeights,
};
pub use dna_v28_ecs::{DnaV28Rig, evaluate_dirty_dna_v28_personas_system};
pub use dna_v28_eval::{
    DnaV28Capabilities, DnaV28ControlLayout, DnaV28EvalError, DnaV28EvalPlan, DnaV28EvalScratch,
    DnaV28Evaluation, DnaV28Evaluator,
};
pub use dna_v28_runtime::{
    DnaV28Character, DnaV28CharacterError, evaluation_scratch_to_persona_output_into,
    evaluation_to_persona_output,
};
pub use dna_v28_skin::{
    DnaV28SkinCache, DnaV28SkinError, DnaV28SkinnedGeometry, DnaV28SkinnedMesh,
    neutral_world_matrices, skin_dna_v28, skin_dna_v28_with_cache, to_preview_meters,
};
pub use ecs_components::{
    PersonaArchetype, PersonaDirtyFlags, PersonaExpressionState, PersonaLodTier,
    PersonaSpeechAudioBridge, PersonaToolCommand, evaluate_dirty_personas_system,
};
pub use garment_cloth::{
    CacheProvenance, GarmentBakeCache, GarmentDrapeSolver, ParametricPatternGrader, PatternPanel2D,
    PersonaBodyCapsuleSpec, SeamEdge,
};
pub use garment_contact::{
    ClearanceReport, ClosestPoint, ContactSampling, GarmentContactError, GarmentContactReport,
    GarmentContactSurface, JoinedSkin, JoinedSkinReport, RayParityVote, ShapeReport, SignedClosest,
    WeldedSkin, boundary_vertices, compare_shape, join_open_skins, measure_garment_contact,
    measure_signed_clearance, weld_skin,
};
pub use hair_groom::{
    ANY_HAIR_ABI_VERSION, DirichletDeflationResult, DirichletDermalReconstructor,
    FueShinglingPlant, GroomModifierKind, GroomNode, GroomNodeGraph, HairCardAtlas, HairCardQuad,
    HairCardTextureAtlas, HairCurveXpbdAttrs, HairGuideTube, HairLockCluster, HairOpticsSheen,
    HairStrand, HairVolumeVoxelGrid, StrandToCardBaker, densify_hero_strands,
    evaluate_hair_aging_tint,
    octahedral_decode_dir, octahedral_encode_dir,
};
pub use humanoit_macro::{
    HUMANOIT_BODY_MACRO_COUNT, HUMANOIT_BODY_MACRO_REVISION, HUMANOIT_BODY_MACRO_SCHEMA,
    HUMANOIT_MACRO_SPECS, HUMANOIT_MHR_IDENTITY_INDICES, HUMANOIT_MHR_MODEL_INDICES,
    HumanoitMacroError, HumanoitMacroGroup, HumanoitMacroId, HumanoitMacroSpec, HumanoitMacroState,
    HumanoitMhrMapping,
};
pub use mhpkg::{
    MhpkgArchiveIndex, MhpkgAssetData, MhpkgCharacterDetails, MhpkgDnaLayer, MhpkgDnaStream,
    MhpkgEntry, MhpkgError, MhpkgFileList, MhpkgFileListEntry, MhpkgInspection, MhpkgManifest,
    MhpkgUAssetRecord, MhpkgUAssetSummary, MhpkgVerificationReport, crc32_ieee, inspect_mhpkg,
};
pub use mhpkg_look::{
    AssemblySettings, BlushMakeup, DesiredTextureSourceResolutions, DirectoryPath,
    EyeCorneaProperties, EyeIrisProperties, EyeMakeup, EyeProperties, EyePupilProperties,
    EyeScleraProperties, EyelashesProperties, EyesSettings, FaceEvaluationSettings,
    FoundationMakeup, FrecklesProperties, HeadModelSettings, LipsMakeup, LookAsset,
    LookImportReport, MHPKG_LOOK_SCHEMA, MakeupSettings, MaterialOverrideSet, MhpkgLookError,
    MhpkgLookSpec, RgbaColor, SkinAccent, SkinAccentRegions, SkinProperties, SkinSettings,
    SkinTextureSoftSet, TeethProperties, TextureInfo, TextureMaterialOverrides, ViewportSettings,
};
pub use mhpkg_plan::{
    MhpkgCharacterPlan, MhpkgDnaAssetPlan, MhpkgDnaRole, MhpkgDnaStreamPlan, MhpkgFabGroup,
    MhpkgFabGroupKind, MhpkgGroomBundle, MhpkgIdentityAssetMatch, MhpkgIdentityBundle,
    MhpkgIdentityCategory, MhpkgIdentityError, MhpkgIdentityResolution, MhpkgIdentitySelection,
    MhpkgIdentitySource, MhpkgIdentityUnresolvedItem, MhpkgOutfitBundle, MhpkgTexturePlan,
    MhpkgTextureRole, MhpkgTextureRoleCounts,
};
pub use mhr_skeleton_limits::{
    MhrSkeletonLimitPolicy, SCALE_SHOULDER_WIDTH_MODEL_PARAMETER_INDEX,
    SCALE_SHOULDER_WIDTH_SKELETON_INDEX, SHOULDER_WIDTH_EXTENSION_EVIDENCE,
    SHOULDER_WIDTH_EXTENSION_MAX, SHOULDER_WIDTH_EXTENSION_MIN, SHOULDER_WIDTH_RELEASE_MAX,
    SHOULDER_WIDTH_RELEASE_MIN,
};
pub use mhr_static::{
    MHR_STATIC_IDENTITY_COEFFICIENTS, MHR_STATIC_JOINT_COUNT, MHR_STATIC_MODEL_PARAMETERS,
    MHR_STATIC_SKELETON_COUNT, MHR_STATIC_SKELETON_START, MHR_STATIC_SKIN_INFLUENCES,
    MHR_STATIC_TRIANGLE_COUNT, MHR_STATIC_UV_SPLIT_VERTEX_COUNT, MHR_STATIC_VERTEX_COUNT,
    MhrStaticEvaluation, MhrStaticModel,
};
pub use npc_voice::{
    CrowdMoodSample, Delivery, NpcVoice, SpokenLine, StreamingNpcVoice, Utterance, VisemeSpan,
    VisemeWeights, VoiceCue, When, arpabet_to_viseme_id, compute_rms_envelope,
    cue_phrase_and_timeline, parse_sound_csv_visemes, phone_to_viseme_id, text_to_viseme_timeline,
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
pub use spectral_optics::{
    SPECTRAL_OPTICS_BANDS, SPECTRAL_OPTICS_WAVELENGTHS_NM, SpectralSkinEvaluation,
    SpectralSkinInput, evaluate_spectral_skin, evaluate_spectral_skin_bands,
};
pub use skin_synthesis::{
    PERSONA_SKIN_GENERATOR, PERSONA_SKIN_SURFACE_SCHEMA, PERSONA_SKIN_SYNTHESIS_VERSION,
    PersonaSkinChannel, PersonaSkinChannelManifest, PersonaSkinChannels, PersonaSkinRegion,
    PersonaSkinSurface, PersonaSkinSurfaceManifest, PersonaSkinSurfaceSpec,
    PersonaSkinSynthesisError,
};
pub use skin_synthesis_matsynth::{
    PersonaSkinAlbedoSwatch, PersonaSkinMatsynthError, synthesize_persona_skin_matsynth,
};
