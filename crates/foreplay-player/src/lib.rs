//! Standalone native Foreplay Game Engine runtime player library & IPC debug server.

pub mod arbor_showcase;
pub mod asset_profile;
pub mod debug_ipc;
pub mod embedded_pack;
pub mod fernbank_brand;
pub mod fernbank_cloth_vellum;
pub mod fernbank_locomotion;
pub mod fernbank_world_fx;
pub mod fluid_flux_mannequin;
pub mod fluid_flux_pbr;
pub mod fpck_v2_micro;
pub mod hydration;
pub mod hyper;
pub mod hyper_play;
pub mod megawave_runtime;
pub mod nanite_metropolis_runtime;
pub mod oxide_mst;
pub mod persona_runtime;
pub mod polyamour_runtime;
pub mod rockforge_walk;
pub mod runtime;
pub mod road_neptune;
pub mod rock_water;
pub mod showcase;
pub mod sim_bridge;
pub mod unified_godot_runtime;
pub mod zero_parse_boot;
pub mod zero_parse_pack;

pub use foreplay_platform::HostTarget;
pub use foreplay_render;
pub use fpck_v2_micro::*;

pub use debug_ipc::{
    DebugCommand, DebugEvent, DebugIpcClient, DebugIpcError, DebugIpcServer, DebugNodeSummary,
};
pub use embedded_pack::{
    detect_current_exe_embedded_pack, embed_pack_trailer, extract_embedded_pack_from_bytes,
    extract_embedded_pack_from_path, fnv1a_64, EmbeddedPackError, EMBEDDED_TRAILER_MAGIC_PREFIX,
    EMBEDDED_TRAILER_MAGIC_SUFFIX, EMBEDDED_TRAILER_SIZE,
};
pub use hydration::{
    HydratedCombatant, HydratedGameSession, HydrationError, SessionTelemetryReceipt,
    FIXED_DT_120HZ, FIXED_STEP_HZ,
};
pub use megawave_runtime::{MegawaveCausalEvent, MegawaveTickReceipt, MegawaveWorldRuntime};
pub use polyamour_runtime::{
    hot_rebuild_node_collider, pack_node_id, parse_parametric_modifiers, unpack_node_id,
    LivePolyamourNodeState, LivePolyamourStats, PolyamourRuntimeError,
};
pub use runtime::{PlayerRuntime, PlayerTickSummary};
pub use unified_godot_runtime::{
    CsgLevelBakeReceipt, PckOverlaySummary, UnifiedCharacterSlot, UnifiedEngineRuntime,
    UnifiedGdShaderSlot, UnifiedReplicatedBinding, UnifiedRuntimeConfig, UnifiedRuntimeError,
    UnifiedScratchCapacities, UnifiedTickReceipt,
};
pub use zero_parse_boot::{
    BootMountStrategy, UniversalBootReceipt, UniversalImageLoader, PORTABLE_WGSL_SLAB_ID_OFFSET,
};
pub use zero_parse_pack::{
    SceneEntitySoaRecord, ZeroParseBuildReceipt, ZeroParseError, ZeroParseImageBuilder,
    ZeroParseImageView, ZeroParseSlabEntry, ZeroParseSlabKind, CACHE_LINE_ALIGNMENT,
    SCENE_ENTITY_SOA_RECORD_SIZE, SEXPKG_ZERO_MAGIC, SEXPKG_ZERO_VERSION, VRAM_PAGE_ALIGNMENT,
    ZERO_PARSE_HEADER_SIZE, ZERO_PARSE_SLAB_ENTRY_SIZE,
};

/// Runtime boot mode for `foreplay-player`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlayerBootMode {
    Headless { ticks: u32 },
    EmbeddedFpck,
    ExternalFpck(String),
}
