//! Standalone native Foreplay Game Engine runtime player library & IPC debug server.

pub mod arbor_showcase;
pub mod asset_profile;
pub mod character_motion;
#[cfg(target_os = "macos")]
pub mod continuum_metal_timing;
pub mod continuum_producer;
pub mod continuum_scene;
pub mod iguazu;
pub mod debug_ipc;
pub mod embedded_pack;
pub mod fernbank_brand;
pub mod fernbank_cloth_vellum;
pub mod fernbank_locomotion;
pub mod fernbank_world_fx;
pub mod fluid_flux_mannequin;
pub mod fluid_flux_pbr;
pub mod fpck_v2_micro;
pub mod gaussian_spray;
pub mod hydration;
pub mod hyper;
pub mod hyper_play;
pub mod instinct_rig;
pub mod living_runtime;
pub mod megawave_runtime;
pub mod nanite_metropolis_runtime;
pub mod oxide_mst;
pub mod persona_runtime;
pub mod ocean_rt;
pub mod polyamour_runtime;
pub mod portable_persona;
pub mod road_neptune;
pub mod rock_water;
pub mod runtime;
pub mod sandbox_wiring;
pub mod showcase;
pub mod sim_bridge;
pub mod society_runtime;
pub mod trim_mip_tail_materials;
pub mod unified_godot_runtime;
pub mod zero_parse_boot;
pub mod zero_parse_pack;

pub use foreplay_eris;
pub use foreplay_platform::HostTarget;
pub use foreplay_render;
pub use fpck_v2_micro::*;

pub use debug_ipc::{
    DebugCommand, DebugEvent, DebugIpcClient, DebugIpcError, DebugIpcServer, DebugNodeSummary,
};
pub use embedded_pack::{
    EMBEDDED_TRAILER_MAGIC_PREFIX, EMBEDDED_TRAILER_MAGIC_SUFFIX, EMBEDDED_TRAILER_SIZE,
    EmbeddedPackError, detect_current_exe_embedded_pack, embed_pack_trailer,
    extract_embedded_pack_from_bytes, extract_embedded_pack_from_path, fnv1a_64,
};
pub use hydration::{
    FIXED_DT_120HZ, FIXED_STEP_HZ, HydratedCombatant, HydratedGameSession, HydrationError,
    SessionTelemetryReceipt,
};
pub use megawave_runtime::{MegawaveCausalEvent, MegawaveTickReceipt, MegawaveWorldRuntime};
pub use polyamour_runtime::{
    LivePolyamourNodeState, LivePolyamourStats, PolyamourRuntimeError, hot_rebuild_node_collider,
    pack_node_id, parse_parametric_modifiers, unpack_node_id,
};
pub use runtime::{PlayerRuntime, PlayerTickSummary};
pub use trim_mip_tail_materials::{
    TrimMipTailFileVerification, TrimMipTailMaterial, TrimMipTailMaterialError,
    TrimMipTailMaterialSet, verify_manifest_artifacts,
};
pub use unified_godot_runtime::{
    CsgLevelBakeReceipt, PckOverlaySummary, UnifiedCharacterSlot, UnifiedEngineRuntime,
    UnifiedGdShaderSlot, UnifiedReplicatedBinding, UnifiedRuntimeConfig, UnifiedRuntimeError,
    UnifiedScratchCapacities, UnifiedTickReceipt,
};
pub use zero_parse_boot::{
    BootMountStrategy, PORTABLE_WGSL_SLAB_ID_OFFSET, UniversalBootReceipt, UniversalImageLoader,
};
pub use zero_parse_pack::{
    CACHE_LINE_ALIGNMENT, SCENE_ENTITY_SOA_RECORD_SIZE, SEXPKG_ZERO_MAGIC, SEXPKG_ZERO_VERSION,
    SceneEntitySoaRecord, VRAM_PAGE_ALIGNMENT, ZERO_PARSE_HEADER_SIZE, ZERO_PARSE_SLAB_ENTRY_SIZE,
    ZeroParseBuildReceipt, ZeroParseError, ZeroParseImageBuilder, ZeroParseImageView,
    ZeroParseSlabEntry, ZeroParseSlabKind,
};

/// Runtime boot mode for `foreplay-player`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlayerBootMode {
    Headless { ticks: u32 },
    EmbeddedFpck,
    ExternalFpck(String),
}
