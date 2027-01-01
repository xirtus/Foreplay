//! `foreplay-assets`: `MPL-2.0` Runtime Asset Loaders, Mod-Overlay VFS, and Parity Trace Codec.
//!
//! Designed for both Foreplay runtime games and commercial/private `rustgames` titles
//! without pulling in `GPL-3.0-only` editor or port-host crates:
//! - [`glb`]: Binary `.glb` and embedded JSON `.gltf` loader (`load_glb_or_gltf_bytes`)
//! - [`bvh`]: Bandai Namco / LAFAN1 / CMU / Mixamo `.bvh` parser, FK evaluator,
//!   motion-matching database extractor, and 24-bone Mixamo skeleton mapper
//! - [`mod_vfs`]: `Mudcrab` / `OpenMW` load-order [`ModOverlayVfs`] with `res://` file
//!   overlays, delta-field record overrides, tombstones, and FNV-1a load-order digests
//! - [`oracle_trace`]: Golden-Trace JSONL codec (`encode_trace_jsonl`, `decode_trace_jsonl`)
//!   and frame-accurate parity verifier (`verify_trace_within_tolerance`)
//! - [`mannequins`]: Standard male/female mannequin registry, 54-joint canonical humanoid
//!   skeleton, 6-dialect cross-rig retargeter (`OwnSkinRetargeter`), procedural wardrobe shells,
//!   and `KHR_materials_pbrSpecularGlossiness` material repair.
//! - [`acl_mutable`]: UE 5.9 `ACLPlugin`-class variable-bitrate segment-quantized animation
//!   compression (`AclCompressedClip`, 16-frame direct random access) and `Mutable` runtime
//!   character outfit culling, seam welding, body reshaping, and decal compositing.

pub mod acl_mutable;
pub mod arbor_pack;
pub mod bvh;
pub mod fernbank_cook;
pub mod fernbank_player_rig;
pub mod glb;
pub mod mannequins;
pub mod mod_vfs;
pub mod oracle_trace;
pub mod persona_pack;
pub mod resource_loader;

pub use acl_mutable::*;
pub use arbor_pack::*;

pub use bvh::{
    BvhChannel, BvhClip, BvhError, BvhJoint, MIXAMO_24_BONE_COUNT, MIXAMO_24_BONE_NAMES,
    Mixamo24Mapping, MotionMatchingConfig, MotionPoseFeature, evaluate_frame_world_positions,
    evaluate_frame_world_transforms, extract_motion_matching_database,
    extract_motion_matching_database_auto, extract_motion_matching_database_with_config,
    map_bvh_to_mixamo_24, parse_bvh,
};
pub use glb::{
    GlbAlphaMode, GlbAnimationClip, GlbAnimationProperty, GlbAnimationTrack, GlbInterpolation,
    GlbLoadError, GlbMaterial, GlbMesh, GlbNode, GlbPrimitive, GlbPrimitiveMode, GlbScene, GlbSkin,
    GlbTrackValues, LoadedGlbAsset, load_glb_or_gltf_bytes, parse_glb_from_slice_checked,
    parse_gltf_from_slice_checked, validate_glb_framing,
};
pub use mannequins::*;
pub use mod_vfs::{
    FileOverlayEntry, FileOverlayStatus, ModLayer, ModOverlayVfs, ModVfsError, RecordMutation,
    RecordOverlayStatus, ResolvedModRecord, normalize_res_path,
};
pub use oracle_trace::{
    DivergenceKind, OracleTolerance, OracleTraceError, OracleTraceSample, TraceDivergence,
    TraceVerificationReport, decode_trace_jsonl, encode_trace_jsonl, verify_trace_within_tolerance,
};
pub use persona_pack::{
    FERNBANK_PERSONA_REPLACED_BODY_IDS, MAX_PACK_DNA_V28_BYTES, PERSONA_CLEAN_ROOM_LICENSE,
    PERSONA_PACK_MAGIC, PERSONA_PACK_OLDEST_VERSION, PERSONA_PACK_VERSION, PersonaCookedPack,
    PersonaProvenanceMetadata, cook_persona_pack_from_dna, cook_persona_pack_from_dna_v28,
};
