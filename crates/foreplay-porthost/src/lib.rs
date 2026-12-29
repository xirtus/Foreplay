//! `PortHost` — Clean-room game port hosting (`skate2-rust-port` BYO-ROM + `rustports.org` differential oracle).
//!
//! Provides Godot 4 `.tscn` text importer and exporter, 200-scene conformance corpus,
//! zero-panic endian-aware binary archive reader, `port://` VFS mounts, BYO-ROM validator,
//! world cell streamer, and the multi-frame Differential Oracle.

pub mod archive;
pub mod bvh_mocap;
pub mod conformance;
pub mod gltf_import;
pub mod hyper_93_registry;
pub mod hyper_batch_oracle;
pub mod hyper_oracle_repair;
pub mod oracle;
pub mod recomp_manifest;
pub mod resource_loader;
pub mod static_recomp_hal;
pub mod streaming;
pub mod tres;
pub mod tscn;

pub use archive::{BinaryReadError, BinaryReader, DirectoryPortMount, Endian, SimplePakMount};
pub use bvh_mocap::{
    BvhChannel, BvhClip, BvhError, BvhJoint, MIXAMO_24_BONE_COUNT, MIXAMO_24_BONE_NAMES,
    Mixamo24Mapping, MotionMatchingConfig, MotionPoseFeature, evaluate_frame_world_positions,
    evaluate_frame_world_transforms, extract_motion_matching_database,
    extract_motion_matching_database_with_config, map_bvh_to_mixamo_24, parse_bvh,
};
pub use conformance::{
    ConformanceReport, generate_godot4_conformance_corpus, run_200_tscn_conformance_gate,
};
pub use gltf_import::{
    GlbAnimationClip, GlbAnimationProperty, GlbAnimationTrack, GlbImportError, GlbImportedBundle,
    GlbInterpolation, GlbMaterialData, GlbMeshData, GlbPrimitiveData, GlbSkinData, GlbTrackValues,
    build_sample_rigged_character_glb, import_glb_bytes_to_ir,
};
pub use hyper_93_registry::{
    HYPER_93_AUDIT_MATRIX_SCHEMA_VERSION, HYPER_93_PARITY_REGISTRY, HYPER_93_ROW_COUNT,
    Hyper93AuditMatrix, Hyper93RowAuditEntry, HyperParityRowSpec, RowAuditStatus,
    build_parity_93_audit_matrix, lookup_row_spec, lookup_row_spec_by_name,
    resolve_sheet_to_row_ids,
};
pub use hyper_batch_oracle::{
    BatchDiffTolerance, BatchOracleError, HYPER_BATCH_ORACLE_SCHEMA_VERSION,
    HyperBatchOracleReport, ParityCoverageSummary, TraceComparisonEntry, TraceComparisonStatus,
    compare_trace_directories, compare_trace_maps, load_trace_directory,
    summarize_parity_coverage_readonly, validate_report_output_path,
};
pub use hyper_oracle_repair::{
    ChannelDiagnosis, ChannelKind, CounterSample, DivergenceClass, DivergenceSeries,
    EventFrameDiff, HYPER_ORACLE_REPAIR_SCHEMA_VERSION, KeyAbsenceEntry, ParamAutoRepairConfig,
    ParamAutoRepairReceipt, RepairOp, RepairPatch, RepairVerificationReceipt,
    RepairableTraceHarness, ScalarSample, TagFrameDiff, TraceDiagnosis, apply_trace_repair,
    auto_repair_harness_params, compute_canonical_frame_digest, diagnose_trace_divergence,
    extract_divergence_series, synthesize_and_verify_repair, synthesize_repair_plan,
    verify_closed_loop_repair,
};
pub use oracle::{
    DifferentialReport, FrameDifferentialVerdict, OracleFrameSample, evaluate_trace,
    generate_1000_frame_skater_trace, run_1000_frame_differential_gate,
};
pub use recomp_manifest::{
    BinaryDigest, BinaryVerificationOutcome, BinaryVerificationSpec, DEFAULT_INPUT_HZ,
    DEFAULT_PHYSICS_HZ, DifferentialTraceReport, DigestAlgorithm, FirstDivergence, OracleClock,
    PhysicsPermit, RecompManifest, RecompManifestError, VirtualMountRule, fnv1a_64_hex, sha256_hex,
};
pub use resource_loader::{
    LoadedResource, ResourceLoaderError, ThreadLoadStatus, ThreadedResourceLoader, UidRegistry,
    generate_fnv1a_uid,
};
pub use static_recomp_hal::{
    AotCoverageReport, AotDispatchTable, CpuContextRegs, CustomSvcHandler, DispatchError,
    DispatchOutcome, GuestIsa, GuestPageInfo, GuestPagedMemory, HleServiceError, HleServiceEvent,
    HleServiceRouter, HleSleepResult, LiftedFnEntry, LiftedFnHandler, LiftedFnId, MemoryAccessKind,
    MemoryFault, MemoryRegionTag, PagePermissions, UnliftedTargetRecord, VsyncYield, WxPolicy,
};
pub use streaming::{
    ByoRomWizard, CellCoord, CellStreamDelta, RomSignature, RomValidationResult, WorldCellStreamer,
};
pub use tres::{
    TresExtResource, TresFile, TresHeader, TresParseError, TresResource, TresSubResource,
    TresValue, emit_tres, format_tres_value, parse_tres, parse_tres_value,
};
pub use tscn::{TscnParseError, export_ir_to_tscn, parse_godot_value, parse_tscn_to_ir};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differential_oracle_flags_drift_above_epsilon() {
        let pass = FrameDifferentialVerdict::evaluate(42, 0.0001, 0.0002, 0.001);
        assert!(pass.within_epsilon);

        let drift = FrameDifferentialVerdict::evaluate(43, 0.05, 0.0, 0.001);
        assert!(!drift.within_epsilon);
    }

    #[test]
    fn template_2d_platformer_roundtrip() {
        let tscn = include_str!("../../../templates/2d-platformer/level_01.tscn");
        let ir = parse_tscn_to_ir(tscn).expect("level_01.tscn should parse");
        assert_eq!(ir.name, "Level01");
        assert_eq!(ir.nodes.len(), 9);
        assert_eq!(ir.connections.len(), 1);

        let exported = export_ir_to_tscn(&ir);
        let re_parsed =
            parse_tscn_to_ir(&exported).expect("exported level_01.tscn should re-parse");
        assert_eq!(re_parsed.nodes.len(), ir.nodes.len());
        assert_eq!(re_parsed.connections.len(), ir.connections.len());
    }
}
