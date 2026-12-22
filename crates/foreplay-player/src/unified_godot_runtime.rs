// SPDX-License-Identifier: MPL-2.0
//! Unified Godot-Plus Native Engine Runtime (`UnifiedEngineRuntime`).
//!
//! Connects Foreplay's pure-Rust Godot-Plus subsystems end-to-end inside `foreplay-player`
//! with zero-allocation steady-state per-tick orchestration and zero `unsafe` code:
//! 1. **Streaming Asset VFS & `.pck` Overlay:** Clean-room `GDPC` v2/v3 binary pack parser
//!    mounting into `ModOverlayVfs` -> `ModOverlayResourceSource` -> multi-threaded
//!    `ResourceLoader` DAG (`foreplay-assets`), plus content-hash hot-reload polling.
//! 2. **World Geometry, NavMesh & Crowd Physics:** `CsgTreeNode` boolean evaluation ->
//!    `RapierSpace3D` `TriMesh` colliders + `bake_navmesh` (`NavMesh3D`) -> ORCA
//!    `NavCrowdManager` avoidance -> `CharacterBody3D::move_and_slide_rapier` (`foreplay-core`
//!    + `foreplay-physics`).
//! 3. **Live Multiplayer Sync:** `UdpMultiplayerPeer` OS UDP endpoint bridged into
//!    `SceneMultiplayer` (`@rpc` + `MultiplayerSynchronizer` quantized replication, `foreplay-net`).
//! 4. **Spatial & Interactive Audio:** `AudioStreamInteractive` quantized multi-clip music +
//!    `AcousticReverbZoneBlender` + `AudioServer::mix_spatial_scene` (`foreplay-audio`).
//! 5. **OpenXR Pose Prediction & Input:** `XRServer::process_frame` + `predict_head_world_pose` +
//!    `compute_stereo_views` synced to `InputServer`, audio listener, and camera (`foreplay-platform`).
//! 6. **Unified GPU HDR & `.gdshader` Rendering + GDExtension Host:** `compile_gdshader_material` +
//!    `WgpuRenderDevice::render_scene_unified_hdr` (`foreplay-render`) + `GdExtensionHost`
//!    (`foreplay-gdext`).

use std::net::SocketAddr;
use std::sync::{Arc, RwLock};

use bevy_math::{Mat4, Vec3};
use foreplay_assets::mod_vfs::{ModLayer, ModOverlayVfs, ModVfsError, normalize_res_path};
use foreplay_assets::resource_loader::{
    HotReloadReport, LoadPriority, ModOverlayResourceSource, ResidencyBudget, ResourceGuard,
    ResourceLoadError, ResourceLoader, ResourceLoaderConfig, ResourceSource,
};
use foreplay_audio::{
    AcousticReverbZoneBlender, AudioBusKind, AudioListener3D, AudioServer, AudioStreamInteractive,
    AudioStreamPlayer3D, SpatialSceneMixReport, SpatialSceneSource,
};
use foreplay_core::causal_field::{ClusterProjectionDelta, WorldFieldCell32};
use foreplay_core::csg::{CsgMesh, CsgTreeNode};
use foreplay_core::nav_baker::{NavBakeConfig, NavBakeError, bake_navmesh};
use foreplay_core::nav_crowd::{CrowdAgent, NavCrowdManager, NavMapQuery, NavigationLayers};
use foreplay_core::navigation::NavMesh3D;
use foreplay_gdext::{GDExtensionInitializationFunction, GdExtError, GdExtensionHost};
use foreplay_ir::{IrValue, NodeId};
use foreplay_net::{
    MultiplayerError, NetObjectId, PropertyQuantization, ReplicatedPropertyConfig, ReplicationMode,
    SERVER_PEER_ID, SceneMultiplayer, SceneReplicationConfig, SyncTransmission,
    UdpConnectionStatus, UdpMultiplayerPeer, UdpPollSummary, UdpTransportConfig, UdpTransportError,
};
use foreplay_physics::{
    BodyType, CharacterBody3D, Collider3D, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D,
};
use foreplay_platform::{
    DepthRange, EyeViewProj, InputMap, InputServer, TrackingOrigin, XRPose, XRServer, XrError,
};
use foreplay_render::gaussian_causal_splats::RelightableCausalSplat48;
use foreplay_render::rays_house::RayBackendKind;
use foreplay_render::rays_house::causal_matsynth::{
    CausalMatsynthScene, MatsynthCausalTile, extract_combustion_lights,
};
use foreplay_render::rays_house::denoiser::{ForeplayDenoiserWeights, FprdError};
use foreplay_render::shader::compile_gdshader_to_wgsl;
use foreplay_render::unified_pipeline::UnifiedRayConfig;
use foreplay_render::{
    CompiledWgpuMaterialPipeline, GdShaderDrawItem3D, GdShaderMaterialParams, HardwareDrawItem3D,
    HardwareVertex3D, PerspectiveCamera3D, RenderHardwareError, UnifiedDrawExtras,
    UnifiedPipelineConfig, UnifiedRenderFrameInput, UnifiedRenderFrameOutput, WgpuRenderDevice,
};
use thiserror::Error;

const GDPC_MAGIC: &[u8; 4] = b"GDPC";
const PCK_PACK_FOOTER_MAGIC: &[u8; 4] = b"PACK";
const PCK_V2_HEADER_BYTES: usize = 96;
const PCK_V3_HEADER_BYTES: usize = 104;
const PCK_TRAILER_BYTES: usize = 12;
const PACK_DIR_ENCRYPTED: u32 = 1 << 0;
const PACK_FILE_ENCRYPTED: u32 = 1 << 0;
const PACK_FILE_REMOVAL: u32 = 1 << 1;
const PACK_FILE_SPARSE_DIR: u32 = 1 << 2;

/// Errors raised by [`UnifiedEngineRuntime`].
#[derive(Debug, Error)]
pub enum UnifiedRuntimeError {
    #[error("mod VFS error: {0}")]
    ModVfs(#[from] ModVfsError),
    #[error("resource loader error: {0}")]
    ResourceLoad(#[from] ResourceLoadError),
    #[error(".pck archive error: {0}")]
    PckArchive(String),
    #[error("navigation bake error: {0}")]
    NavBake(#[from] NavBakeError),
    #[error("UDP transport error: {0}")]
    UdpTransport(#[from] UdpTransportError),
    #[error("multiplayer error: {0}")]
    Multiplayer(#[from] MultiplayerError),
    #[error("XR runtime error: {0}")]
    Xr(#[from] XrError),
    #[error("render hardware error: {0}")]
    Render(#[from] RenderHardwareError),
    #[error("GDExtension error: {0}")]
    GdExt(#[from] GdExtError),
    #[error("audio error: {0}")]
    Audio(String),
    #[error("invalid character slot index: {0}")]
    InvalidCharacterSlot(usize),
    #[error(".fprd denoiser weight error: {0}")]
    Fprd(#[from] FprdError),
}

/// Startup configuration for [`UnifiedEngineRuntime`].
#[derive(Clone, Debug)]
pub struct UnifiedRuntimeConfig {
    pub width: u32,
    pub height: u32,
    pub loader_worker_threads: usize,
    pub residency_budget_bytes: usize,
    pub sample_rate_hz: u32,
    pub music_bpm: f64,
    pub beats_per_bar: u32,
    pub audio_block_frames: usize,
    pub xr_lead_time_sec: f32,
    pub gravity: Vec3,
    pub local_peer_id: i32,
    pub sync_camera_to_xr: bool,
    pub preallocate_draw_capacity: usize,
    pub preallocate_character_capacity: usize,
}

impl Default for UnifiedRuntimeConfig {
    fn default() -> Self {
        Self {
            width: 320,
            height: 180,
            loader_worker_threads: 2,
            residency_budget_bytes: 16 * 1024 * 1024,
            sample_rate_hz: 48_000,
            music_bpm: 120.0,
            beats_per_bar: 4,
            audio_block_frames: 800,
            xr_lead_time_sec: 0.011,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            local_peer_id: SERVER_PEER_ID,
            sync_camera_to_xr: false,
            preallocate_draw_capacity: 64,
            preallocate_character_capacity: 32,
        }
    }
}

/// Receipt emitted after mounting a Godot `.pck` v2/v3 archive into `ModOverlayVfs`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PckOverlaySummary {
    pub pack_name: String,
    pub format_version: u32,
    pub engine_version: [u32; 3],
    pub files_mounted: usize,
    pub tombstones_applied: usize,
    pub load_order_digest: u64,
}

/// Receipt emitted after evaluating a [`CsgTreeNode`], installing its physics `TriMesh`,
/// and baking a [`NavMesh3D`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CsgLevelBakeReceipt {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub nav_polygons: usize,
    pub draw_item_index: usize,
}

/// Per-character binding linking a [`NavCrowdManager`] agent, a [`CharacterBody3D`],
/// an optional render draw slot, and an optional spatial audio source.
#[derive(Clone, Debug)]
pub struct UnifiedCharacterSlot {
    pub name: String,
    pub crowd_index: usize,
    pub body: CharacterBody3D,
    pub target_position: Vec3,
    pub move_speed: f32,
    pub gravity_y: f32,
    pub render_item_index: Option<usize>,
    pub sfx_player_index: Option<usize>,
}

/// Binding linking a character slot to a replicated [`SceneMultiplayer`] entity.
#[derive(Clone, Debug)]
pub struct UnifiedReplicatedBinding {
    pub char_index: usize,
    pub object_id: NetObjectId,
    pub authority_peer: i32,
}

/// Binding linking a compiled `.gdshader` material pipeline to a `GdShaderDrawItem3D` slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnifiedGdShaderSlot {
    pub compiled_index: Option<usize>,
    pub draw_item_index: usize,
    pub sync_to_character: Option<usize>,
}

/// Per-tick telemetry returned by [`UnifiedEngineRuntime::step_tick`] (`Copy`, zero allocations).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct UnifiedTickReceipt {
    pub tick: u64,
    pub dt: f32,
    pub elapsed_secs: f32,
    pub character_count: usize,
    pub crowd_agent_count: usize,
    pub audio_frames_mixed: usize,
    pub master_peak_left_db: f32,
    pub master_peak_right_db: f32,
    pub net_datagrams_received: usize,
    pub net_datagrams_sent: usize,
    pub net_sync_packets_sent: usize,
    pub xr_head_position: [f32; 3],
    pub xr_ipd_separation: f32,
}

/// Snapshot of every steady-state buffer capacity owned by [`UnifiedEngineRuntime`].
///
/// Identical capacities across ticks `N..M` prove the runtime orchestrator performs
/// zero heap reallocations during steady-state simulation ticks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnifiedScratchCapacities {
    pub draw_items: usize,
    pub draw_item_extras: usize,
    pub lights: usize,
    pub multimeshes: usize,
    pub gdshader_draws: usize,
    pub music_block: usize,
    pub sfx_wave: usize,
    pub master_out: usize,
    pub replicated_ids: usize,
    pub peer_ids: usize,
    pub sync_tx_scratch: usize,
    pub characters: usize,
    pub crowd_agents: usize,
    pub sfx_players: usize,
}

#[derive(Debug)]
struct UnifiedTickScratch {
    music_block: Vec<[f32; 2]>,
    sfx_wave: Vec<[f32; 2]>,
    master_out: Vec<[f32; 2]>,
    replicated_ids: Vec<NetObjectId>,
    peer_ids: Vec<i32>,
    sync_tx_scratch: Vec<SyncTransmission>,
    last_mix_report: Option<SpatialSceneMixReport>,
    last_poll_summary: Option<UdpPollSummary>,
}

impl UnifiedTickScratch {
    fn new(block_frames: usize, char_cap: usize) -> Self {
        let frames = block_frames.max(64);
        Self {
            music_block: vec![[0.0_f32; 2]; frames],
            sfx_wave: vec![[0.0_f32; 2]; frames],
            master_out: vec![[0.0_f32; 2]; frames],
            replicated_ids: Vec::with_capacity(char_cap),
            peer_ids: Vec::with_capacity(16),
            sync_tx_scratch: Vec::with_capacity(char_cap * 2),
            last_mix_report: None,
            last_poll_summary: None,
        }
    }
}

/// Ray-tracing & pre-tonemap linear-HDR telemetry captured by [`UnifiedEngineRuntime::render_hdr_frame`].
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedRayTelemetry {
    pub width: u32,
    pub height: u32,
    pub rt_shadow_pass_ms: f64,
    pub rt_gi_pass_ms: f64,
    pub denoiser_ms: f64,
    pub rt_backend_used: Option<RayBackendKind>,
    pub rt_vram_bytes: u64,
    pub total_frame_ms: f64,
    pub used_hardware_gpu: bool,
    pub active_lights: u32,
    pub gdshader_draws_executed: u32,
    pub matsynth_tiles_active: usize,
    pub causal_field_cells_active: usize,
    pub causal_combustion_lights: u32,
    pub relightable_splats_active: usize,
    pub denoiser_fprd_loaded: bool,
    pub denoiser_fprd_epochs: u32,
    pub denoiser_fprd_loss: f32,
    /// Pre-tonemap exposure-independent linear HDR `RGBA32F` pixels (`width * height * 4` floats).
    pub hdr_rgba32f: Vec<f32>,
}

impl UnifiedRayTelemetry {
    /// Computes Rec.709 mean linear luminance across [`Self::hdr_rgba32f`].
    #[must_use]
    pub fn mean_linear_luminance(&self) -> f64 {
        let px_count = self.hdr_rgba32f.len() / 4;
        if px_count == 0 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        for px in self.hdr_rgba32f.chunks_exact(4) {
            sum +=
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
        }
        sum / (px_count as f64)
    }

    /// Reads the pre-tonemap linear HDR `[r, g, b, a]` value at pixel `(x, y)`.
    #[must_use]
    pub fn pixel_hdr(&self, x: u32, y: u32) -> Option<[f32; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let base = ((y * self.width + x) * 4) as usize;
        if base + 3 >= self.hdr_rgba32f.len() {
            return None;
        }
        Some([
            self.hdr_rgba32f[base],
            self.hdr_rgba32f[base + 1],
            self.hdr_rgba32f[base + 2],
            self.hdr_rgba32f[base + 3],
        ])
    }
}

/// Complete, reusable Godot-Plus pure-Rust runtime orchestrator inside `foreplay-player`.
pub struct UnifiedEngineRuntime {
    pub mod_vfs: Arc<RwLock<ModOverlayVfs>>,
    pub resource_loader: ResourceLoader,
    pub physics_space: RapierSpace3D,
    pub crowd: NavCrowdManager,
    pub nav_mesh: Option<NavMesh3D>,
    pub characters: Vec<UnifiedCharacterSlot>,
    pub csg_meshes: Vec<(NodeId, CsgMesh)>,
    pub scene_multiplayer: SceneMultiplayer,
    pub net_peer: Option<UdpMultiplayerPeer>,
    pub replicated_bindings: Vec<UnifiedReplicatedBinding>,
    pub audio_server: AudioServer,
    pub interactive_music: AudioStreamInteractive,
    pub reverb_zones: AcousticReverbZoneBlender,
    pub audio_listener: AudioListener3D,
    pub music_player: AudioStreamPlayer3D,
    pub sfx_players: Vec<AudioStreamPlayer3D>,
    pub xr_server: XRServer,
    pub input_server: InputServer,
    pub render_device: WgpuRenderDevice,
    pub render_input: UnifiedRenderFrameInput,
    pub compiled_materials: Vec<CompiledWgpuMaterialPipeline>,
    pub gdshader_slots: Vec<UnifiedGdShaderSlot>,
    pub gdext_host: GdExtensionHost,

    scratch: UnifiedTickScratch,
    tick_count: u64,
    elapsed_secs: f32,
    sample_rate: f32,
    xr_lead_time_sec: f32,
    sync_camera_to_xr: bool,
    last_head_world_pose: XRPose,
    last_stereo_views: [EyeViewProj; 2],
    last_ray_telemetry: Option<UnifiedRayTelemetry>,
    denoiser_weights: Option<ForeplayDenoiserWeights>,
    causal_matsynth: Option<CausalMatsynthScene>,
    causal_combustion_lights: u32,
    relightable_splat_count: usize,
    next_net_object_id: u64,
    next_body_index: u32,
}

impl std::fmt::Debug for UnifiedEngineRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedEngineRuntime")
            .field("tick_count", &self.tick_count)
            .field("elapsed_secs", &self.elapsed_secs)
            .field("characters", &self.characters.len())
            .field("crowd_agents", &self.crowd.agents.len())
            .field("physics_bodies", &self.physics_space.bodies.len())
            .field("compiled_materials", &self.compiled_materials.len())
            .field("gdext_classes", &self.gdext_host.class_db.class_count())
            .finish()
    }
}

impl UnifiedEngineRuntime {
    /// Constructs a new [`UnifiedEngineRuntime`] wiring all Godot-Plus subsystems together.
    pub fn new(config: UnifiedRuntimeConfig) -> Result<Self, UnifiedRuntimeError> {
        let mod_vfs = Arc::new(RwLock::new(ModOverlayVfs::new()));
        let source = Arc::new(ModOverlayResourceSource::new(Arc::clone(&mod_vfs)));
        let loader_cfg = ResourceLoaderConfig {
            worker_threads: config.loader_worker_threads.max(1),
            budget: ResidencyBudget::with_watermarks(
                config.residency_budget_bytes.max(1024),
                config.residency_budget_bytes.max(1024),
                (config.residency_budget_bytes * 3) / 4,
            ),
            default_priority: LoadPriority::High,
        };
        let resource_loader =
            ResourceLoader::with_config(source as Arc<dyn ResourceSource>, loader_cfg);

        let physics_space = RapierSpace3D::with_gravity(config.gravity);
        let crowd = NavCrowdManager::new();

        let sr_u32 = config.sample_rate_hz.clamp(8_000, 192_000);
        let sample_rate = sr_u32 as f32;
        let audio_server = AudioServer::new();
        let interactive_music =
            AudioStreamInteractive::new(sr_u32, config.music_bpm, config.beats_per_bar)
                .map_err(|e| UnifiedRuntimeError::Audio(e.to_string()))?;
        let reverb_zones = AcousticReverbZoneBlender::new(sample_rate);
        let audio_listener = AudioListener3D::default();
        let music_player = AudioStreamPlayer3D::new().with_sample_rate(sample_rate);

        let mut xr_server = XRServer::new();
        xr_server.set_tracking_origin(TrackingOrigin::LocalFloor, Some([4.0, 4.0]));
        let input_server = InputServer::new(InputMap::with_godot_defaults());
        let last_head_world_pose = xr_server.predict_head_world_pose(config.xr_lead_time_sec);
        let last_stereo_views = xr_server.compute_stereo_views(
            config.xr_lead_time_sec,
            0.05,
            500.0,
            DepthRange::ReverseZeroToOne,
        );

        let render_device = WgpuRenderDevice::new_or_fallback();
        let w = config.width.max(1);
        let h = config.height.max(1);
        let mut cam =
            PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 9.0), 60.0, (w as f32) / (h as f32));
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let mut render_input = UnifiedRenderFrameInput::new(w, h, cam);
        render_input
            .draw_items
            .reserve(config.preallocate_draw_capacity);
        render_input
            .draw_item_extras
            .reserve(config.preallocate_draw_capacity);
        render_input.lights.reserve(8);
        render_input.gdshader_draws.reserve(8);
        render_input.config = UnifiedPipelineConfig::default();

        let mut gdext_host = GdExtensionHost::new();
        gdext_host.initialize_all();

        let mut characters = Vec::with_capacity(config.preallocate_character_capacity);
        characters.shrink_to(config.preallocate_character_capacity);
        let sfx_players = Vec::with_capacity(config.preallocate_character_capacity);

        Ok(Self {
            mod_vfs,
            resource_loader,
            physics_space,
            crowd,
            nav_mesh: None,
            characters,
            csg_meshes: Vec::with_capacity(8),
            scene_multiplayer: SceneMultiplayer::new(config.local_peer_id, "/root/World"),
            net_peer: None,
            replicated_bindings: Vec::with_capacity(config.preallocate_character_capacity),
            audio_server,
            interactive_music,
            reverb_zones,
            audio_listener,
            music_player,
            sfx_players,
            xr_server,
            input_server,
            render_device,
            render_input,
            compiled_materials: Vec::new(),
            gdshader_slots: Vec::new(),
            gdext_host,
            scratch: UnifiedTickScratch::new(
                config.audio_block_frames,
                config.preallocate_character_capacity,
            ),
            tick_count: 0,
            elapsed_secs: 0.0,
            sample_rate,
            xr_lead_time_sec: config.xr_lead_time_sec,
            sync_camera_to_xr: config.sync_camera_to_xr,
            last_head_world_pose,
            last_stereo_views,
            last_ray_telemetry: None,
            denoiser_weights: None,
            causal_matsynth: None,
            causal_combustion_lights: 0,
            relightable_splat_count: 0,
            next_net_object_id: 1,
            next_body_index: 100,
        })
    }

    /// Convenience constructor for headless tests & servers with default configuration.
    pub fn new_headless(width: u32, height: u32) -> Result<Self, UnifiedRuntimeError> {
        Self::new(UnifiedRuntimeConfig {
            width,
            height,
            ..Default::default()
        })
    }

    /// Mounts raw Godot `.pck` (`GDPC` v2 or v3) archive bytes (or self-contained executable
    /// with a `PACK`/`GDPC` footer) as an overlay layer inside [`ModOverlayVfs`].
    pub fn mount_pck_bytes(
        &mut self,
        pack_name: &str,
        bytes: &[u8],
    ) -> Result<PckOverlaySummary, UnifiedRuntimeError> {
        let parsed = parse_pck_into_mod_layer(pack_name, bytes)?;
        let digest = {
            let mut vfs = self
                .mod_vfs
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = vfs.layer_mut(pack_name) {
                *existing = parsed.layer;
            } else {
                vfs.push_layer(parsed.layer)?;
            }
            vfs.load_order_digest()
        };

        Ok(PckOverlaySummary {
            pack_name: pack_name.to_owned(),
            format_version: parsed.format_version,
            engine_version: parsed.engine_version,
            files_mounted: parsed.files_mounted,
            tombstones_applied: parsed.tombstones_applied,
            load_order_digest: digest,
        })
    }

    /// Mounts raw asset bytes at `res_path` into a named overlay layer of [`ModOverlayVfs`].
    pub fn mount_asset_bytes(
        &mut self,
        layer_name: &str,
        res_path: &str,
        bytes: Vec<u8>,
    ) -> Result<(), UnifiedRuntimeError> {
        let mut vfs = self
            .mod_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if vfs.layer(layer_name).is_none() {
            vfs.push_layer(ModLayer::new(layer_name))?;
        }
        vfs.insert_file(layer_name, res_path, bytes)?;
        Ok(())
    }

    /// Reads raw bytes for `res_path` from the active [`ModOverlayVfs`].
    #[must_use]
    pub fn read_vfs_bytes(&self, res_path: &str) -> Option<Vec<u8>> {
        let vfs = self
            .mod_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        vfs.resolve_file(res_path).map(<[u8]>::to_vec)
    }

    /// Synchronously loads a resource through the threaded DAG [`ResourceLoader`].
    pub fn load_resource_blocking(
        &self,
        path_or_uid: &str,
        priority: LoadPriority,
    ) -> Result<ResourceGuard, UnifiedRuntimeError> {
        Ok(self.resource_loader.load_blocking(path_or_uid, priority)?)
    }

    /// Polls [`ResourceLoader`] content-hash hot-reload across all resident resources.
    pub fn poll_hot_reload(&self) -> Result<HotReloadReport, UnifiedRuntimeError> {
        Ok(self.resource_loader.poll_hot_reload()?)
    }

    /// Evaluates a [`CsgTreeNode`] boolean hierarchy, registers its watertight `TriMesh`
    /// collider in `RapierSpace3D`, bakes a [`NavMesh3D`], and appends a renderable mesh
    /// item to `render_input`.
    pub fn spawn_csg_level(
        &mut self,
        node_id: NodeId,
        tree: &CsgTreeNode,
        nav_config: &NavBakeConfig,
        color: [f32; 4],
    ) -> Result<CsgLevelBakeReceipt, UnifiedRuntimeError> {
        let mesh = tree.evaluate();
        let vertices_vec3: Vec<Vec3> = mesh.positions.iter().map(|&p| Vec3::from(p)).collect();
        let tri_indices: Vec<[u32; 3]> = mesh
            .indices
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();

        self.physics_space.add_rigid_body(
            node_id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::ZERO,
                ..Default::default()
            },
        );
        self.physics_space.add_collider(
            node_id,
            ShapeConfig3D::TriMesh {
                vertices: vertices_vec3,
                indices: tri_indices,
            },
            0.7,
            0.0,
            1,
            1,
        );

        let nav_geo = mesh.to_nav_geometry();
        let baked = bake_navmesh(&nav_geo, nav_config)?;
        let nav_polygons = baked.nav_mesh.polygons.len();
        self.nav_mesh = Some(baked.nav_mesh);

        let hw_item = csg_mesh_to_hardware_item(&mesh, color, 0.75, 0.0);
        let draw_item_index = self.render_input.draw_items.len();
        self.render_input.draw_items.push(hw_item);
        self.render_input
            .draw_item_extras
            .push(UnifiedDrawExtras::default());

        let vertex_count = mesh.positions.len();
        let triangle_count = mesh.triangle_count();
        self.csg_meshes.push((node_id, mesh));

        Ok(CsgLevelBakeReceipt {
            vertex_count,
            triangle_count,
            nav_polygons,
            draw_item_index,
        })
    }

    /// Computes a layered navigation path across the active baked [`NavMesh3D`].
    #[must_use]
    pub fn find_nav_path(&self, start: Vec3, target: Vec3) -> Option<Vec<Vec3>> {
        let nav = self.nav_mesh.as_ref()?;
        let query = NavMapQuery::new(nav);
        query
            .find_path(start, target, NavigationLayers::LAYER_1)
            .map(|p| p.positions())
    }

    /// Spawns a coordinated [`CrowdAgent`] + [`CharacterBody3D`] + render cube + spatial audio
    /// player slot for unified simulation.
    pub fn spawn_crowd_character(
        &mut self,
        name: impl Into<String>,
        start_pos: Vec3,
        target_pos: Vec3,
        max_speed: f32,
        color: [f32; 4],
    ) -> usize {
        let body_idx = self.next_body_index;
        self.next_body_index = self.next_body_index.saturating_add(1);
        let node_id = NodeId::new(body_idx, 1).expect("non-zero node index");

        let mut agent = CrowdAgent::new(u64::from(body_idx), start_pos, 0.4, max_speed);
        agent.avoidance_enabled = true;
        let crowd_index = self.crowd.add_agent(agent);

        let mut body =
            CharacterBody3D::new(node_id, start_pos, Collider3D::Sphere { radius: 0.45 });
        body.shape_override = Some(ShapeConfig3D::CapsuleY {
            half_height: 0.5,
            radius: 0.4,
        });
        body.floor_snap_length = 0.25;

        let render_item_index = self.render_input.draw_items.len();
        self.render_input
            .draw_items
            .push(HardwareDrawItem3D::new_cube(
                0.85,
                Mat4::from_translation(start_pos),
                color,
                0.4,
                0.0,
            ));
        self.render_input.draw_item_extras.push(UnifiedDrawExtras {
            prev_model_matrix: Some(Mat4::from_translation(start_pos)),
            ..Default::default()
        });

        let sfx_player_index = self.sfx_players.len();
        let mut sfx = AudioStreamPlayer3D::new().with_sample_rate(self.sample_rate);
        sfx.position = start_pos;
        self.sfx_players.push(sfx);

        let char_index = self.characters.len();
        self.characters.push(UnifiedCharacterSlot {
            name: name.into(),
            crowd_index,
            body,
            target_position: target_pos,
            move_speed: max_speed.max(0.0),
            gravity_y: -9.81,
            render_item_index: Some(render_item_index),
            sfx_player_index: Some(sfx_player_index),
        });
        char_index
    }

    /// Updates the navigation target position for character `char_idx`.
    pub fn set_character_target(&mut self, char_idx: usize, target_pos: Vec3) {
        if let Some(ch) = self.characters.get_mut(char_idx) {
            ch.target_position = target_pos;
        }
    }

    /// Binds a non-blocking [`UdpMultiplayerPeer`] server socket.
    pub fn bind_udp_server(
        &mut self,
        bind_addr: SocketAddr,
        cfg: UdpTransportConfig,
    ) -> Result<SocketAddr, UnifiedRuntimeError> {
        let peer = UdpMultiplayerPeer::create_server(bind_addr, cfg)?;
        let local = peer.local_addr()?;
        self.scene_multiplayer = SceneMultiplayer::new(SERVER_PEER_ID, "/root/World");
        self.net_peer = Some(peer);
        Ok(local)
    }

    /// Connects a non-blocking [`UdpMultiplayerPeer`] client socket to `server_addr`.
    pub fn connect_udp_client(
        &mut self,
        bind_addr: SocketAddr,
        server_addr: SocketAddr,
        cfg: UdpTransportConfig,
    ) -> Result<SocketAddr, UnifiedRuntimeError> {
        let peer = UdpMultiplayerPeer::create_client(bind_addr, server_addr, cfg)?;
        let local = peer.local_addr()?;
        self.scene_multiplayer = SceneMultiplayer::new(peer.local_peer_id(), "/root/World");
        self.net_peer = Some(peer);
        Ok(local)
    }

    /// Registers a character slot for quantized [`SceneMultiplayer`] replication.
    pub fn register_replicated_character(
        &mut self,
        char_index: usize,
        authority_peer: i32,
    ) -> Result<NetObjectId, UnifiedRuntimeError> {
        let pos = self
            .characters
            .get(char_index)
            .ok_or(UnifiedRuntimeError::InvalidCharacterSlot(char_index))?
            .body
            .position;

        let mut cfg = SceneReplicationConfig::new();
        cfg.add_property(ReplicatedPropertyConfig::new(
            "position",
            true,
            ReplicationMode::Always,
            PropertyQuantization::QuantizedVec3 {
                min: [-128.0, -128.0, -128.0],
                max: [128.0, 128.0, 128.0],
                bits_per_axis: 16,
            },
        ))?;
        cfg.add_property(ReplicatedPropertyConfig::new(
            "velocity",
            true,
            ReplicationMode::OnChange,
            PropertyQuantization::Exact,
        ))?;

        let scene_path = "res://actors/character.fscn";
        if !self
            .scene_multiplayer
            .spawner
            .is_scene_allowlisted(scene_path)
        {
            self.scene_multiplayer
                .spawner
                .add_spawnable_scene(scene_path, Some(64));
        }

        let obj_arg = IrValue::I64(self.next_net_object_id as i64);
        self.next_net_object_id = self.next_net_object_id.saturating_add(1);

        let spawned = self.scene_multiplayer.spawn_synchronized_entity(
            scene_path,
            authority_peer,
            obj_arg,
            vec![
                ("position".to_owned(), IrValue::Vec3([pos.x, pos.y, pos.z])),
                ("velocity".to_owned(), IrValue::Vec3([0.0, 0.0, 0.0])),
            ],
            Some(cfg),
        )?;

        self.replicated_bindings.push(UnifiedReplicatedBinding {
            char_index,
            object_id: spawned.object_id,
            authority_peer,
        });
        Ok(spawned.object_id)
    }

    /// Compiles a `.gdshader` (resolved from `ModOverlayVfs`/`ResourceLoader` if starting with
    /// `res://` or `uid://`, else treated as inline source), caches its `wgpu::RenderPipeline` via
    /// [`WgpuRenderDevice::compile_gdshader_material`] when hardware GPU is active, and attaches
    /// a live [`GdShaderDrawItem3D`] slot.
    pub fn compile_and_attach_gdshader(
        &mut self,
        res_path_or_source: &str,
        item: HardwareDrawItem3D,
        params: GdShaderMaterialParams,
        sync_to_character: Option<usize>,
    ) -> Result<usize, UnifiedRuntimeError> {
        let source = if res_path_or_source.starts_with("res://")
            || res_path_or_source.starts_with("uid://")
        {
            let guard = self.load_resource_blocking(res_path_or_source, LoadPriority::Critical)?;
            if let Some(txt) = guard.payload.as_text() {
                txt.to_owned()
            } else if let Some(bytes) = guard.payload.as_bytes() {
                String::from_utf8(bytes.to_vec()).map_err(|e| {
                    UnifiedRuntimeError::PckArchive(format!(
                        "shader '{res_path_or_source}' invalid UTF-8: {e}"
                    ))
                })?
            } else {
                return Err(UnifiedRuntimeError::PckArchive(format!(
                    "resource '{res_path_or_source}' has no shader text/bytes payload"
                )));
            }
        } else {
            res_path_or_source.to_owned()
        };

        let compiled_index = if self.render_device.is_hardware_accelerated() {
            let compiled = self.render_device.compile_gdshader_material(
                &source,
                wgpu::TextureFormat::Rgba16Float,
                Some(wgpu::TextureFormat::Depth32Float),
            )?;
            let idx = self.compiled_materials.len();
            self.compiled_materials.push(compiled);
            Some(idx)
        } else {
            let _ = compile_gdshader_to_wgsl(&source).map_err(|e| {
                RenderHardwareError::ShaderCompilation(format!("gdshader compile error: {e}"))
            })?;
            None
        };

        let draw_item_index = self.render_input.gdshader_draws.len();
        self.render_input
            .gdshader_draws
            .push(GdShaderDrawItem3D::from_hardware_item(
                &item, source, params,
            ));
        let slot_idx = self.gdshader_slots.len();
        self.gdshader_slots.push(UnifiedGdShaderSlot {
            compiled_index,
            draw_item_index,
            sync_to_character,
        });
        Ok(slot_idx)
    }

    /// Copies an input SFX stereo waveform into the pre-allocated steady-state SFX scratch buffer.
    pub fn set_sfx_wave_samples(&mut self, samples: &[[f32; 2]]) {
        let len = self.scratch.sfx_wave.len();
        for (idx, dst) in self.scratch.sfx_wave.iter_mut().enumerate() {
            *dst = if samples.is_empty() {
                [0.0, 0.0]
            } else {
                samples[idx % samples.len()]
            };
        }
        let _ = len;
    }

    /// Loads a GDExtension plugin from a C-ABI entry symbol and initializes all 4 levels.
    pub fn load_gdextension_entry(
        &mut self,
        name: &str,
        entry_func: GDExtensionInitializationFunction,
    ) -> Result<(), UnifiedRuntimeError> {
        self.gdext_host.load_plugin_from_entry(name, entry_func)?;
        self.gdext_host.initialize_all();
        Ok(())
    }

    /// Pre-reserves scratch buffers based on current entity counts before entering steady state.
    pub fn prepare_steady_state(&mut self) {
        let char_len = self.characters.len();
        if self.scratch.replicated_ids.capacity() < char_len {
            self.scratch
                .replicated_ids
                .reserve(char_len - self.scratch.replicated_ids.capacity());
        }
        if self.scratch.sync_tx_scratch.capacity() < char_len * 4 {
            self.scratch
                .sync_tx_scratch
                .reserve(char_len * 4 - self.scratch.sync_tx_scratch.capacity());
        }
    }

    /// Executes one deterministic unified simulation tick across XR, Crowd AI, Rapier3D physics,
    /// `SceneMultiplayer` UDP sync, `AudioStreamInteractive` + `AudioServer::mix_spatial_scene`,
    /// and in-place render buffer updates with **zero orchestrator heap allocations**.
    pub fn step_tick(&mut self, dt: f32) -> UnifiedTickReceipt {
        let dt_safe = if dt.is_finite() && dt > 0.0 {
            dt.min(0.1)
        } else {
            1.0 / 60.0
        };
        self.tick_count = self.tick_count.saturating_add(1);
        self.elapsed_secs += dt_safe;

        // 1. XRServer frame update + pose prediction + stereo projection
        self.xr_server
            .process_frame(dt_safe, Some(&mut self.input_server));
        self.last_head_world_pose = self
            .xr_server
            .predict_head_world_pose(self.xr_lead_time_sec);
        self.last_stereo_views = self.xr_server.compute_stereo_views(
            self.xr_lead_time_sec,
            0.05,
            500.0,
            DepthRange::ReverseZeroToOne,
        );
        let head_pos = self.last_head_world_pose.transform.position;
        self.audio_listener.position = Vec3::from(head_pos);
        if self.sync_camera_to_xr {
            self.render_input.camera.position = Vec3::from(head_pos);
        }

        // 2. Crowd AI preferred velocities -> NavCrowdManager ORCA step -> Rapier CharacterBody3D
        for slot in &mut self.characters {
            if let Some(agent) = self.crowd.agents.get_mut(slot.crowd_index) {
                let to_goal = slot.target_position - slot.body.position;
                let flat = Vec3::new(to_goal.x, 0.0, to_goal.z);
                let dist_sq = flat.length_squared();
                agent.position = slot.body.position;
                agent.preferred_velocity = if dist_sq > 0.04 {
                    flat / dist_sq.sqrt() * slot.move_speed
                } else {
                    Vec3::ZERO
                };
            }
        }
        self.crowd.step(dt_safe);

        for slot in &mut self.characters {
            let desired_xz = self
                .crowd
                .agents
                .get(slot.crowd_index)
                .map_or(Vec3::ZERO, |a| a.velocity);
            let vy = if slot.body.is_on_floor() {
                slot.body.velocity.y.max(0.0)
            } else {
                slot.body.velocity.y + slot.gravity_y * dt_safe
            };
            slot.body.velocity = Vec3::new(desired_xz.x, vy, desired_xz.z);
            slot.body
                .move_and_slide_rapier(dt_safe, &mut self.physics_space);

            if let Some(agent) = self.crowd.agents.get_mut(slot.crowd_index) {
                agent.position = slot.body.position;
            }
            if let Some(item_idx) = slot.render_item_index
                && let Some(item) = self.render_input.draw_items.get_mut(item_idx)
            {
                let prev = item.model_matrix;
                item.model_matrix = Mat4::from_translation(slot.body.position);
                if let Some(extra) = self.render_input.draw_item_extras.get_mut(item_idx) {
                    extra.prev_model_matrix = Some(prev);
                }
            }
            if let Some(sfx_idx) = slot.sfx_player_index
                && let Some(player) = self.sfx_players.get_mut(sfx_idx)
            {
                player.position = slot.body.position;
            }
        }
        self.physics_space.step(dt_safe);

        // Sync any dynamic .gdshader transforms attached to characters in place
        for gs in &self.gdshader_slots {
            if let Some(cidx) = gs.sync_to_character
                && let Some(ch) = self.characters.get(cidx)
                && let Some(draw) = self.render_input.gdshader_draws.get_mut(gs.draw_item_index)
            {
                draw.model_matrix = Mat4::from_translation(ch.body.position);
            }
        }

        // 3. UdpMultiplayerPeer + SceneMultiplayer quantized state sync (zero orchestrator alloc)
        let (net_rx, net_tx, sync_sent) = self.step_network_in_place(dt_safe);

        // 4. AudioStreamInteractive + AudioServer::mix_spatial_scene (stack source array, zero alloc)
        let (frames_mixed, peak_l, peak_r) = self.step_audio_in_place();

        // 5. Update render frame metadata in place
        self.render_input.config.time_seconds = self.elapsed_secs;
        self.render_input.config.frame_index = self.tick_count as u32;

        let eye_l = self.last_stereo_views[0].eye_world_pose.position;
        let eye_r = self.last_stereo_views[1].eye_world_pose.position;
        let ipd_sep = ((eye_r[0] - eye_l[0]).powi(2)
            + (eye_r[1] - eye_l[1]).powi(2)
            + (eye_r[2] - eye_l[2]).powi(2))
        .sqrt();

        UnifiedTickReceipt {
            tick: self.tick_count,
            dt: dt_safe,
            elapsed_secs: self.elapsed_secs,
            character_count: self.characters.len(),
            crowd_agent_count: self.crowd.agents.len(),
            audio_frames_mixed: frames_mixed,
            master_peak_left_db: peak_l,
            master_peak_right_db: peak_r,
            net_datagrams_received: net_rx,
            net_datagrams_sent: net_tx,
            net_sync_packets_sent: sync_sent,
            xr_head_position: head_pos,
            xr_ipd_separation: ipd_sep,
        }
    }

    fn step_network_in_place(&mut self, dt_safe: f32) -> (usize, usize, usize) {
        let Some(peer) = self.net_peer.as_mut() else {
            return (0, 0, 0);
        };

        let mut rx = 0usize;
        let mut tx = 0usize;
        if let Ok(report) = peer.poll_into_scene_multiplayer(&mut self.scene_multiplayer) {
            rx = report.poll.datagrams_received;
            tx = report.poll.datagrams_sent;
            self.scratch.last_poll_summary = Some(report.poll);
        }

        if peer.connection_status() != UdpConnectionStatus::Connected {
            return (rx, tx, 0);
        }

        // Push updated character positions into owned synchronizers without allocating Strings
        for binding in &self.replicated_bindings {
            if let Some(ch) = self.characters.get(binding.char_index)
                && let Some(sync) = self
                    .scene_multiplayer
                    .synchronizers
                    .get_mut(&binding.object_id)
                && sync.authority_peer == self.scene_multiplayer.rpc.local_peer_id()
            {
                let p = ch.body.position;
                let v = ch.body.velocity;
                let _ = sync.set_property("position", IrValue::Vec3([p.x, p.y, p.z]));
                let _ = sync.set_property("velocity", IrValue::Vec3([v.x, v.y, v.z]));
            }
        }

        self.scratch.peer_ids.clear();
        for pid in peer.connected_peers() {
            self.scratch.peer_ids.push(pid);
        }

        if self.scratch.peer_ids.is_empty() {
            return (rx, tx, 0);
        }

        let local_peer = self.scene_multiplayer.rpc.local_peer_id();
        self.scratch.sync_tx_scratch.clear();
        for sync in self.scene_multiplayer.synchronizers.values_mut() {
            if sync.authority_peer == local_peer
                && let Ok(mut batch) =
                    sync.step_sync(self.tick_count, f64::from(dt_safe), &self.scratch.peer_ids)
            {
                self.scratch.sync_tx_scratch.append(&mut batch);
            }
        }

        let sync_sent = if self.scratch.sync_tx_scratch.is_empty() {
            0
        } else {
            peer.send_sync_transmissions(&self.scratch.sync_tx_scratch, 0)
                .unwrap_or(0)
        };
        (rx, tx, sync_sent)
    }

    fn step_audio_in_place(&mut self) -> (usize, f32, f32) {
        self.interactive_music
            .render_block(&mut self.scratch.music_block);

        let music_in: &[[f32; 2]] = &self.scratch.music_block;
        let sfx_in: &[[f32; 2]] = &self.scratch.sfx_wave;

        let report = match self.sfx_players.as_mut_slice() {
            [] => {
                let mut sources = [SpatialSceneSource {
                    player: &mut self.music_player,
                    bus: AudioBusKind::Music,
                    input_frames: music_in,
                }];
                self.audio_server.mix_spatial_scene(
                    &self.audio_listener,
                    &mut sources,
                    &mut self.reverb_zones,
                    self.sample_rate,
                    &mut self.scratch.master_out,
                )
            }
            [s0] => {
                let mut sources = [
                    SpatialSceneSource {
                        player: &mut self.music_player,
                        bus: AudioBusKind::Music,
                        input_frames: music_in,
                    },
                    SpatialSceneSource {
                        player: s0,
                        bus: AudioBusKind::Sfx,
                        input_frames: sfx_in,
                    },
                ];
                self.audio_server.mix_spatial_scene(
                    &self.audio_listener,
                    &mut sources,
                    &mut self.reverb_zones,
                    self.sample_rate,
                    &mut self.scratch.master_out,
                )
            }
            [s0, s1, ..] => {
                let mut sources = [
                    SpatialSceneSource {
                        player: &mut self.music_player,
                        bus: AudioBusKind::Music,
                        input_frames: music_in,
                    },
                    SpatialSceneSource {
                        player: s0,
                        bus: AudioBusKind::Sfx,
                        input_frames: sfx_in,
                    },
                    SpatialSceneSource {
                        player: s1,
                        bus: AudioBusKind::Sfx,
                        input_frames: sfx_in,
                    },
                ];
                self.audio_server.mix_spatial_scene(
                    &self.audio_listener,
                    &mut sources,
                    &mut self.reverb_zones,
                    self.sample_rate,
                    &mut self.scratch.master_out,
                )
            }
        };

        let frames_mixed = report.frames_mixed;
        let peak_l = report.master_vu.peak_left_db;
        let peak_r = report.master_vu.peak_right_db;
        self.scratch.last_mix_report = Some(report);
        (frames_mixed, peak_l, peak_r)
    }

    /// Updates the Rays House pipeline configuration on [`Self::render_input`].
    pub fn set_ray_config(&mut self, cfg: UnifiedRayConfig) {
        self.render_input.config.rays = cfg;
    }

    /// Returns the active Rays House pipeline configuration on [`Self::render_input`].
    #[must_use]
    pub const fn ray_config(&self) -> &UnifiedRayConfig {
        &self.render_input.config.rays
    }

    /// Returns the most recent Rays House telemetry and pre-tonemap linear HDR buffer
    /// recorded by [`Self::render_hdr_frame`] or [`Self::step_and_render_hdr`].
    #[must_use]
    pub const fn last_ray_telemetry(&self) -> Option<&UnifiedRayTelemetry> {
        self.last_ray_telemetry.as_ref()
    }

    /// Hot-loads trained INT8 `.fprd` [`ForeplayDenoiserWeights`] directly into the GPU `RayPipeline`.
    pub fn set_denoiser_weights(&mut self, weights: ForeplayDenoiserWeights) {
        self.render_device
            .unified_renderer_mut()
            .ray_pipeline_mut()
            .set_denoiser_weights(&weights);
        self.denoiser_weights = Some(weights);
    }

    /// Decodes a checksum-verified `.fprd` binary payload and loads the trained denoiser weights.
    pub fn load_denoiser_fprd_bytes(
        &mut self,
        bytes: &[u8],
    ) -> Result<&ForeplayDenoiserWeights, UnifiedRuntimeError> {
        let weights = ForeplayDenoiserWeights::from_bytes(bytes)?;
        self.set_denoiser_weights(weights);
        Ok(self
            .denoiser_weights
            .as_ref()
            .expect("denoiser_weights just set"))
    }

    /// Returns the currently loaded `.fprd` [`ForeplayDenoiserWeights`], if any.
    #[must_use]
    pub const fn denoiser_weights(&self) -> Option<&ForeplayDenoiserWeights> {
        self.denoiser_weights.as_ref()
    }

    /// Attaches a complete [`CausalMatsynthScene`] to the GPU `RayPipeline` and computes dynamic
    /// blackbody combustion point light count via [`extract_combustion_lights`].
    pub fn attach_causal_matsynth_scene(&mut self, scene: CausalMatsynthScene) -> u32 {
        let comb_count =
            extract_combustion_lights(&scene.tiles, &scene.cells, &scene.cards).len() as u32;
        self.render_device
            .unified_renderer_mut()
            .ray_pipeline_mut()
            .set_causal_matsynth_scene(scene.clone());
        self.causal_combustion_lights = comb_count;
        self.causal_matsynth = Some(scene);
        comb_count
    }

    /// Convenience helper attaching [`MatsynthCausalTile`]s, [`WorldFieldCell32`]s, and
    /// [`ClusterProjectionDelta`]s to the live GPU `RayPipeline`.
    pub fn attach_causal_matsynth_tiles(
        &mut self,
        tiles: Vec<MatsynthCausalTile>,
        cells: Vec<WorldFieldCell32>,
        deltas: Vec<ClusterProjectionDelta>,
    ) -> u32 {
        self.attach_causal_matsynth_scene(CausalMatsynthScene::new(tiles, cells, deltas))
    }

    /// Returns the currently attached [`CausalMatsynthScene`], if any.
    #[must_use]
    pub const fn causal_matsynth_scene(&self) -> Option<&CausalMatsynthScene> {
        self.causal_matsynth.as_ref()
    }

    /// Attaches live advected [`RelightableCausalSplat48`]s to the GPU `RayPipeline` `Cwbvh8` BVH8.
    pub fn set_relightable_causal_splats(&mut self, splats: Vec<RelightableCausalSplat48>) {
        self.relightable_splat_count = splats.len();
        self.render_device
            .unified_renderer_mut()
            .ray_pipeline_mut()
            .set_relightable_causal_splats(splats);
    }

    /// Executes the unified hardware HDR render pipeline (`WgpuRenderDevice::render_scene_unified_hdr`).
    pub fn render_hdr_frame(&mut self) -> Result<UnifiedRenderFrameOutput, UnifiedRuntimeError> {
        let output = self
            .render_device
            .render_scene_unified_hdr(&self.render_input)?;

        let live_comb = self
            .render_device
            .unified_renderer_mut()
            .ray_pipeline_mut()
            .last_combustion_light_count();
        let matsynth_tiles_active = self.causal_matsynth.as_ref().map_or(0, |s| s.tiles.len());
        let causal_field_cells_active = self.causal_matsynth.as_ref().map_or(0, |s| s.cells.len());
        let causal_combustion_lights = self.causal_combustion_lights.max(live_comb);
        let relightable_splats_active = self.relightable_splat_count;
        let (denoiser_fprd_loaded, denoiser_fprd_epochs, denoiser_fprd_loss) =
            match &self.denoiser_weights {
                Some(w) => (true, w.trained_epochs, w.final_loss),
                None => (false, 0, 0.0),
            };

        match &mut self.last_ray_telemetry {
            Some(prev) => {
                prev.width = output.width;
                prev.height = output.height;
                prev.rt_shadow_pass_ms = output.rt_shadow_pass_ms;
                prev.rt_gi_pass_ms = output.rt_gi_pass_ms;
                prev.denoiser_ms = output.denoiser_ms;
                prev.rt_backend_used = output.rt_backend_used;
                prev.rt_vram_bytes = output.rt_vram_bytes;
                prev.total_frame_ms = output.total_frame_ms;
                prev.used_hardware_gpu = output.used_hardware_gpu;
                prev.active_lights = output.active_lights;
                prev.gdshader_draws_executed = output.gdshader_draws_executed;
                prev.matsynth_tiles_active = matsynth_tiles_active;
                prev.causal_field_cells_active = causal_field_cells_active;
                prev.causal_combustion_lights = causal_combustion_lights;
                prev.relightable_splats_active = relightable_splats_active;
                prev.denoiser_fprd_loaded = denoiser_fprd_loaded;
                prev.denoiser_fprd_epochs = denoiser_fprd_epochs;
                prev.denoiser_fprd_loss = denoiser_fprd_loss;
                prev.hdr_rgba32f.clear();
                prev.hdr_rgba32f.extend_from_slice(&output.hdr_rgba32f);
            }
            None => {
                self.last_ray_telemetry = Some(UnifiedRayTelemetry {
                    width: output.width,
                    height: output.height,
                    rt_shadow_pass_ms: output.rt_shadow_pass_ms,
                    rt_gi_pass_ms: output.rt_gi_pass_ms,
                    denoiser_ms: output.denoiser_ms,
                    rt_backend_used: output.rt_backend_used,
                    rt_vram_bytes: output.rt_vram_bytes,
                    total_frame_ms: output.total_frame_ms,
                    used_hardware_gpu: output.used_hardware_gpu,
                    active_lights: output.active_lights,
                    gdshader_draws_executed: output.gdshader_draws_executed,
                    matsynth_tiles_active,
                    causal_field_cells_active,
                    causal_combustion_lights,
                    relightable_splats_active,
                    denoiser_fprd_loaded,
                    denoiser_fprd_epochs,
                    denoiser_fprd_loss,
                    hdr_rgba32f: output.hdr_rgba32f.clone(),
                });
            }
        }

        Ok(output)
    }

    /// Executes [`Self::step_tick`] followed by [`Self::render_hdr_frame`].
    pub fn step_and_render_hdr(
        &mut self,
        dt: f32,
    ) -> Result<(UnifiedTickReceipt, UnifiedRenderFrameOutput), UnifiedRuntimeError> {
        let receipt = self.step_tick(dt);
        let frame = self.render_hdr_frame()?;
        Ok((receipt, frame))
    }

    /// Captures capacities of every orchestrator buffer for zero-alloc steady-state verification.
    #[must_use]
    pub fn scratch_capacities(&self) -> UnifiedScratchCapacities {
        UnifiedScratchCapacities {
            draw_items: self.render_input.draw_items.capacity(),
            draw_item_extras: self.render_input.draw_item_extras.capacity(),
            lights: self.render_input.lights.capacity(),
            multimeshes: self.render_input.multimeshes.capacity(),
            gdshader_draws: self.render_input.gdshader_draws.capacity(),
            music_block: self.scratch.music_block.capacity(),
            sfx_wave: self.scratch.sfx_wave.capacity(),
            master_out: self.scratch.master_out.capacity(),
            replicated_ids: self.scratch.replicated_ids.capacity(),
            peer_ids: self.scratch.peer_ids.capacity(),
            sync_tx_scratch: self.scratch.sync_tx_scratch.capacity(),
            characters: self.characters.capacity(),
            crowd_agents: self.crowd.agents.capacity(),
            sfx_players: self.sfx_players.capacity(),
        }
    }

    /// Returns the most recent spatial audio mix report.
    #[must_use]
    pub fn last_mix_report(&self) -> Option<&SpatialSceneMixReport> {
        self.scratch.last_mix_report.as_ref()
    }

    /// Returns the most recent mixed master stereo buffer slice.
    #[must_use]
    pub fn last_audio_master_out(&self) -> &[[f32; 2]] {
        &self.scratch.master_out
    }

    /// Returns the most recent predicted stereo XR views `[Left, Right]`.
    #[must_use]
    pub const fn last_stereo_views(&self) -> &[EyeViewProj; 2] {
        &self.last_stereo_views
    }

    /// Returns the most recent predicted world-space XR head pose.
    #[must_use]
    pub const fn last_head_world_pose(&self) -> &XRPose {
        &self.last_head_world_pose
    }

    /// Returns the total simulation ticks stepped so far.
    #[must_use]
    pub const fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Gracefully stops the background [`ResourceLoader`] worker pool.
    pub fn shutdown(&self) {
        self.resource_loader.shutdown();
    }
}

struct ParsedPckLayer {
    layer: ModLayer,
    format_version: u32,
    engine_version: [u32; 3],
    files_mounted: usize,
    tombstones_applied: usize,
}

fn parse_pck_into_mod_layer(
    pack_name: &str,
    bytes: &[u8],
) -> Result<ParsedPckLayer, UnifiedRuntimeError> {
    let (pack_start, pack_end) = if bytes.len() >= 4 && &bytes[0..4] == GDPC_MAGIC {
        (0usize, bytes.len())
    } else if bytes.len() >= PCK_TRAILER_BYTES + PCK_V2_HEADER_BYTES {
        let footer = &bytes[bytes.len() - 4..];
        if footer != PCK_PACK_FOOTER_MAGIC && footer != GDPC_MAGIC {
            return Err(UnifiedRuntimeError::PckArchive(
                "missing GDPC header or PACK/GDPC executable trailer".into(),
            ));
        }
        let size_bytes: [u8; 8] = bytes[bytes.len() - PCK_TRAILER_BYTES..bytes.len() - 4]
            .try_into()
            .map_err(|_| UnifiedRuntimeError::PckArchive("invalid trailer size".into()))?;
        let pck_size = u64::from_le_bytes(size_bytes) as usize;
        let payload_end = bytes.len() - PCK_TRAILER_BYTES;
        if pck_size < PCK_V2_HEADER_BYTES || pck_size > payload_end {
            return Err(UnifiedRuntimeError::PckArchive(
                "embedded trailer size out of bounds".into(),
            ));
        }
        let start = payload_end - pck_size;
        (start, payload_end)
    } else {
        return Err(UnifiedRuntimeError::PckArchive(
            "buffer too small for GDPC .pck archive".into(),
        ));
    };

    let slice = &bytes[pack_start..pack_end];
    let read_u32 = |off: usize| -> Result<u32, UnifiedRuntimeError> {
        let b = slice.get(off..off + 4).ok_or_else(|| {
            UnifiedRuntimeError::PckArchive(format!("unexpected EOF reading u32 at {off}"))
        })?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let read_u64 = |off: usize| -> Result<u64, UnifiedRuntimeError> {
        let b = slice.get(off..off + 8).ok_or_else(|| {
            UnifiedRuntimeError::PckArchive(format!("unexpected EOF reading u64 at {off}"))
        })?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    };

    if slice.get(0..4) != Some(GDPC_MAGIC.as_slice()) {
        return Err(UnifiedRuntimeError::PckArchive("invalid GDPC magic".into()));
    }
    let format_version = read_u32(4)?;
    if format_version != 2 && format_version != 3 {
        return Err(UnifiedRuntimeError::PckArchive(format!(
            "unsupported .pck version {format_version}"
        )));
    }
    let engine_version = [read_u32(8)?, read_u32(12)?, read_u32(16)?];
    let flags = read_u32(20)?;
    if (flags & PACK_DIR_ENCRYPTED) != 0 {
        return Err(UnifiedRuntimeError::PckArchive(
            "encrypted .pck directory is unsupported".into(),
        ));
    }
    let file_base = read_u64(24)?;
    let (dir_offset, header_size) = if format_version == 2 {
        (PCK_V2_HEADER_BYTES as u64, PCK_V2_HEADER_BYTES)
    } else {
        (read_u64(32)?, PCK_V3_HEADER_BYTES)
    };
    if slice.len() < header_size {
        return Err(UnifiedRuntimeError::PckArchive(
            "truncated .pck header".into(),
        ));
    }

    let mut cursor = usize::try_from(dir_offset)
        .map_err(|_| UnifiedRuntimeError::PckArchive("dir_offset overflow".into()))?;
    let file_count = read_u32(cursor)? as usize;
    cursor += 4;

    let mut layer = ModLayer::new(pack_name);
    let mut files_mounted = 0usize;
    let mut tombstones_applied = 0usize;

    for _ in 0..file_count {
        let path_len = read_u32(cursor)? as usize;
        cursor += 4;
        let raw_path = slice.get(cursor..cursor + path_len).ok_or_else(|| {
            UnifiedRuntimeError::PckArchive("unexpected EOF reading entry path".into())
        })?;
        cursor += path_len;
        let trimmed = raw_path
            .iter()
            .position(|&b| b == 0)
            .map_or(raw_path, |z| &raw_path[..z]);
        let path_str = std::str::from_utf8(trimmed)
            .map_err(|_| UnifiedRuntimeError::PckArchive("invalid UTF-8 entry path".into()))?;
        let res_path = normalize_res_path(path_str)?;

        let offset = read_u64(cursor)?;
        cursor += 8;
        let size = read_u64(cursor)?;
        cursor += 8;
        // Skip 16-byte MD5 digest
        if cursor + 16 + 4 > slice.len() {
            return Err(UnifiedRuntimeError::PckArchive(
                "unexpected EOF reading entry metadata".into(),
            ));
        }
        cursor += 16;
        let entry_flags = read_u32(cursor)?;
        cursor += 4;

        if (entry_flags & PACK_FILE_ENCRYPTED) != 0 {
            return Err(UnifiedRuntimeError::PckArchive(format!(
                "encrypted entry '{res_path}' unsupported"
            )));
        }
        if (entry_flags & PACK_FILE_REMOVAL) != 0 {
            layer.tombstone_delete_file(&res_path)?;
            tombstones_applied += 1;
            continue;
        }
        if (entry_flags & PACK_FILE_SPARSE_DIR) != 0 {
            continue;
        }

        let payload = if size == 0 {
            Vec::new()
        } else {
            let abs_off = file_base
                .checked_add(offset)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| UnifiedRuntimeError::PckArchive("entry offset overflow".into()))?;
            let size_usize = usize::try_from(size)
                .map_err(|_| UnifiedRuntimeError::PckArchive("entry size overflow".into()))?;
            let end = abs_off
                .checked_add(size_usize)
                .ok_or_else(|| UnifiedRuntimeError::PckArchive("entry end overflow".into()))?;
            slice
                .get(abs_off..end)
                .ok_or_else(|| {
                    UnifiedRuntimeError::PckArchive(format!(
                        "payload out of bounds for '{res_path}'"
                    ))
                })?
                .to_vec()
        };
        layer.insert_file(&res_path, payload)?;
        files_mounted += 1;
    }

    Ok(ParsedPckLayer {
        layer,
        format_version,
        engine_version,
        files_mounted,
        tombstones_applied,
    })
}

fn csg_mesh_to_hardware_item(
    mesh: &CsgMesh,
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
) -> HardwareDrawItem3D {
    let mut vertices = Vec::with_capacity(mesh.positions.len());
    for (idx, &pos) in mesh.positions.iter().enumerate() {
        let normal = mesh.normals.get(idx).copied().unwrap_or([0.0, 1.0, 0.0]);
        let uv = mesh.uvs.get(idx).copied().unwrap_or([0.0, 0.0]);
        vertices.push(HardwareVertex3D {
            position: pos,
            normal,
            uv,
            color: [1.0, 1.0, 1.0, 1.0],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    HardwareDrawItem3D {
        vertices,
        indices: mesh.indices.clone(),
        model_matrix: Mat4::IDENTITY,
        albedo_color: color,
        roughness,
        metallic,
        emission: [0.0, 0.0, 0.0],
        skin_palette_index: None,
        cast_shadows: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_audio::{
        AcousticReverbZone, ClipSelector, FadeCurveShape, FadeMode, InteractiveClip,
        TransitionFromTime, TransitionRule, TransitionToTime,
    };
    use foreplay_core::csg::{CsgOperation, CsgPrimitive};
    use foreplay_gdext::sample_rust_gdextension_entry;
    use foreplay_ir::{IrNode, IrScene};
    use foreplay_render::multimesh_indirect::{AffineTransform3x4, MultiMesh3D, MultiMeshLodDesc};
    use foreplay_render::volumetric_fog::FogVolumeDesc;
    use foreplay_render::{ClusteredLight3D, GdShaderUniformValue, UnifiedMultiMeshDraw};
    use std::collections::BTreeMap;

    fn build_test_pck_v3(entries: &[(&str, Option<&[u8]>)]) -> Vec<u8> {
        let file_base = 128u64;
        let mut cursor = file_base;
        struct Prep<'a> {
            path_padded: Vec<u8>,
            payload: &'a [u8],
            flags: u32,
            rel_off: u64,
        }
        let mut preps = Vec::with_capacity(entries.len());
        for &(path, payload_opt) in entries {
            let raw = path.strip_prefix("res://").unwrap_or(path).as_bytes();
            let padded_len = (raw.len() + 3) & !3;
            let mut path_padded = vec![0u8; padded_len];
            path_padded[..raw.len()].copy_from_slice(raw);
            let (payload, flags, rel_off) = match payload_opt {
                Some(bytes) => {
                    let off = cursor - file_base;
                    cursor += ((bytes.len() as u64) + 31) & !31;
                    (bytes, 0u32, off)
                }
                None => (&[][..], PACK_FILE_REMOVAL, 0u64),
            };
            preps.push(Prep {
                path_padded,
                payload,
                flags,
                rel_off,
            });
        }
        let dir_offset = cursor;
        let mut out = Vec::new();
        out.extend_from_slice(GDPC_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x02u32.to_le_bytes()); // PACK_REL_FILEBASE
        out.extend_from_slice(&file_base.to_le_bytes());
        out.extend_from_slice(&dir_offset.to_le_bytes());
        out.extend_from_slice(&[0u8; 64]);
        out.resize(file_base as usize, 0);

        for p in &preps {
            if !p.payload.is_empty() {
                let start = (file_base + p.rel_off) as usize;
                out.resize(start, 0);
                out.extend_from_slice(p.payload);
            }
        }
        out.resize(dir_offset as usize, 0);
        out.extend_from_slice(&(preps.len() as u32).to_le_bytes());
        for p in &preps {
            out.extend_from_slice(&(p.path_padded.len() as u32).to_le_bytes());
            out.extend_from_slice(&p.path_padded);
            out.extend_from_slice(&p.rel_off.to_le_bytes());
            out.extend_from_slice(&(p.payload.len() as u64).to_le_bytes());
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&p.flags.to_le_bytes());
        }
        out
    }

    fn build_csg_arena_tree() -> CsgTreeNode {
        let mut root = CsgTreeNode::from_primitive(
            CsgPrimitive::Box {
                size: Vec3::new(14.0, 1.0, 14.0),
            },
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)),
        );
        let pillar = CsgTreeNode::from_primitive(
            CsgPrimitive::Box {
                size: Vec3::new(1.5, 2.0, 1.5),
            },
            Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        )
        .with_operation(CsgOperation::Union);
        root.add_child(pillar);
        root
    }

    #[test]
    fn unified_runtime_pck_overlay_resource_loader_and_csg_nav() {
        let mut rt = UnifiedEngineRuntime::new_headless(128, 128).expect("runtime init");

        let mut base_scene = IrScene::new("BaseArena");
        base_scene.nodes.insert(
            NodeId::new(1, 1).expect("node"),
            IrNode {
                id: NodeId::new(1, 1).expect("node"),
                name: "Marker".into(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::from([("tag".into(), IrValue::String("base".into()))]),
                groups: vec![],
            },
        );
        let mut dlc_scene = base_scene.clone();
        if let Some(n) = dlc_scene.nodes.values_mut().next() {
            n.properties
                .insert("tag".into(), IrValue::String("dlc_override".into()));
        }
        let manifest =
            br#"{"type":"Json","dependencies":["res://scenes/arena.fscn"],"resident_bytes":128}"#;
        let base_pck = build_test_pck_v3(&[
            (
                "res://scenes/arena.fscn",
                Some(base_scene.to_fscn_string().as_bytes()),
            ),
            ("res://manifests/root.json", Some(manifest)),
            ("res://old/deprecated.bin", Some(b"legacy")),
        ]);
        let dlc_pck = build_test_pck_v3(&[
            (
                "res://scenes/arena.fscn",
                Some(dlc_scene.to_fscn_string().as_bytes()),
            ),
            ("res://old/deprecated.bin", None),
        ]);

        let s0 = rt
            .mount_pck_bytes("base.pck", &base_pck)
            .expect("mount base.pck");
        let s1 = rt
            .mount_pck_bytes("dlc.pck", &dlc_pck)
            .expect("mount dlc.pck");
        assert_eq!(s0.files_mounted, 3);
        assert_eq!(s1.files_mounted, 1);
        assert_eq!(s1.tombstones_applied, 1);
        assert!(rt.read_vfs_bytes("res://old/deprecated.bin").is_none());

        let root_guard = rt
            .load_resource_blocking("res://manifests/root.json", LoadPriority::Critical)
            .expect("DAG root load");
        assert_eq!(root_guard.dependencies, vec!["res://scenes/arena.fscn"]);

        let arena_guard = rt
            .load_resource_blocking("res://scenes/arena.fscn", LoadPriority::Critical)
            .expect("DLC scene load");
        let loaded_tag = arena_guard
            .payload
            .as_scene()
            .and_then(|s| s.nodes.values().next())
            .and_then(|n| n.properties.get("tag"));
        assert_eq!(loaded_tag, Some(&IrValue::String("dlc_override".into())));

        let csg = build_csg_arena_tree();
        let bake = rt
            .spawn_csg_level(
                NodeId::new(10, 1).expect("csg node"),
                &csg,
                &NavBakeConfig::default(),
                [0.45, 0.5, 0.55, 1.0],
            )
            .expect("CSG level bake");
        assert!(bake.triangle_count >= 12);
        assert!(bake.nav_polygons >= 1);

        let path = rt
            .find_nav_path(Vec3::new(-4.0, 0.1, 0.0), Vec3::new(4.0, 0.1, 0.0))
            .expect("nav path across baked CSG");
        assert!(path.len() >= 2);
        rt.shutdown();
    }

    #[test]
    fn unified_runtime_headless_multi_tick_zero_alloc_steady_state() {
        let cfg = UnifiedRuntimeConfig {
            width: 160,
            height: 90,
            audio_block_frames: 512,
            xr_lead_time_sec: 0.011,
            preallocate_character_capacity: 8,
            ..Default::default()
        };

        let mut rt = UnifiedEngineRuntime::new(cfg).expect("server runtime");

        // 1. CSG Arena + NavMesh + 2 crossing crowd characters
        let csg = build_csg_arena_tree();
        rt.spawn_csg_level(
            NodeId::new(10, 1).expect("csg"),
            &csg,
            &NavBakeConfig::default(),
            [0.5, 0.5, 0.5, 1.0],
        )
        .expect("csg bake");
        let c0 = rt.spawn_crowd_character(
            "RunnerA",
            Vec3::new(-4.0, 0.9, 0.0),
            Vec3::new(4.0, 0.9, 0.0),
            3.5,
            [0.2, 0.8, 0.9, 1.0],
        );
        let c1 = rt.spawn_crowd_character(
            "RunnerB",
            Vec3::new(4.0, 0.9, 0.2),
            Vec3::new(-4.0, 0.9, 0.2),
            3.5,
            [0.9, 0.3, 0.2, 1.0],
        );

        // 2. Real UDP Loopback Server (inside runtime) + external client peer
        let srv_addr = rt
            .bind_udp_server(
                "127.0.0.1:0".parse().unwrap(),
                UdpTransportConfig::default(),
            )
            .expect("udp server bind");
        let mut cli_peer = UdpMultiplayerPeer::create_client(
            "127.0.0.1:0".parse().unwrap(),
            srv_addr,
            UdpTransportConfig::default(),
        )
        .expect("udp client create");
        let mut cli_scene = SceneMultiplayer::new(2, "/root/World");
        cli_scene
            .spawner
            .add_spawnable_scene("res://actors/character.fscn", Some(64));

        // Handshake before steady-state ticks
        for _ in 0..20 {
            let _ = rt.step_tick(1.0 / 60.0);
            let _ = cli_peer.poll_into_scene_multiplayer(&mut cli_scene);
            if cli_peer.connection_status() == UdpConnectionStatus::Connected
                && rt
                    .net_peer
                    .as_ref()
                    .is_some_and(|p| !p.connected_peers().is_empty())
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(cli_peer.connection_status(), UdpConnectionStatus::Connected);

        let obj0 = rt
            .register_replicated_character(c0, SERVER_PEER_ID)
            .expect("register replicated c0");
        let snap = rt
            .scene_multiplayer
            .spawner
            .encode_late_joiner_snapshot(2, &rt.scene_multiplayer.synchronizers)
            .expect("snapshot");
        let mut sync_tmpl = SceneReplicationConfig::new();
        sync_tmpl
            .add_property(ReplicatedPropertyConfig::new(
                "position",
                true,
                ReplicationMode::Always,
                PropertyQuantization::QuantizedVec3 {
                    min: [-128.0, -128.0, -128.0],
                    max: [128.0, 128.0, 128.0],
                    bits_per_axis: 16,
                },
            ))
            .unwrap();
        sync_tmpl
            .add_property(ReplicatedPropertyConfig::new(
                "velocity",
                true,
                ReplicationMode::OnChange,
                PropertyQuantization::Exact,
            ))
            .unwrap();
        cli_scene
            .join_from_snapshot(SERVER_PEER_ID, &snap, &sync_tmpl)
            .expect("client hydrate");

        // 3. Interactive Music + Spatial Audio ReverbZone + SFX wave
        let stem0: Arc<Vec<[f32; 2]>> = Arc::new(
            (0..8192)
                .map(|i| {
                    let s = (std::f32::consts::TAU * 220.0 * (i as f32) / 48_000.0).sin() * 0.35;
                    [s, s]
                })
                .collect(),
        );
        let stem1: Arc<Vec<[f32; 2]>> = Arc::new(
            (0..8192)
                .map(|i| {
                    let s = (std::f32::consts::TAU * 440.0 * (i as f32) / 48_000.0).sin() * 0.35;
                    [s, s]
                })
                .collect(),
        );
        let clip0 = rt
            .interactive_music
            .add_clip(InteractiveClip::from_buffer("explore", stem0))
            .expect("clip 0");
        let clip1 = rt
            .interactive_music
            .add_clip(InteractiveClip::from_buffer("combat", stem1))
            .expect("clip 1");
        rt.interactive_music.add_transition(
            ClipSelector::Clip(clip0),
            ClipSelector::Clip(clip1),
            TransitionRule {
                from_time: TransitionFromTime::NextBeat,
                to_time: TransitionToTime::Start,
                fade_mode: FadeMode::Cross,
                fade_beats: 0.25,
                fade_curve: FadeCurveShape::EqualPower,
                filler_clip: None,
                hold_previous: false,
            },
        );
        rt.interactive_music.start_clip(clip0).expect("start clip");
        rt.interactive_music
            .switch_to_clip(clip1)
            .expect("schedule switch");
        rt.reverb_zones.smoothing_time_secs = 0.0;
        rt.reverb_zones.add_zone(AcousticReverbZone::sphere(
            "Hall",
            "ReverbHall",
            Vec3::ZERO,
            20.0,
            2.0,
        ));
        let probe_sfx: Vec<[f32; 2]> = (0..512)
            .map(|i| {
                let s = (std::f32::consts::TAU * 660.0 * (i as f32) / 48_000.0).sin() * 0.25;
                [s, s]
            })
            .collect();
        rt.set_sfx_wave_samples(&probe_sfx);

        // 4. XRServer predicted head pose + GDExtension plugin
        rt.xr_server.head_pose.linear_velocity = [1.5, 0.0, 0.0];
        rt.load_gdextension_entry("skate_ext", sample_rust_gdextension_entry)
            .expect("load sample gdext");
        let ext_res = rt
            .gdext_host
            .invoke_extension_method(
                "SkatePhysicsExtensionNode",
                1,
                "apply_kickflip",
                &[IrValue::F64(10.0)],
            )
            .expect("gdext call");
        assert_eq!(ext_res, IrValue::F64(115.0));

        // 5. Warmup + 60-tick steady-state loop verifying ZERO orchestrator capacity growth!
        rt.prepare_steady_state();
        for _ in 0..5 {
            let _ = rt.step_tick(1.0 / 60.0);
            let _ = cli_peer.poll_into_scene_multiplayer(&mut cli_scene);
        }
        let caps_before = rt.scratch_capacities();
        let pos0_start = rt.characters[c0].body.position;
        let pos1_start = rt.characters[c1].body.position;

        let mut last_receipt = None;
        for _ in 0..60 {
            let receipt = rt.step_tick(1.0 / 60.0);
            let _ = cli_peer.poll_into_scene_multiplayer(&mut cli_scene);
            last_receipt = Some(receipt);
        }
        let caps_after = rt.scratch_capacities();
        assert_eq!(
            caps_after, caps_before,
            "Steady-state tick loop must not reallocate any orchestrator buffers"
        );

        let receipt = last_receipt.unwrap();
        assert_eq!(receipt.audio_frames_mixed, 512);
        assert!(receipt.master_peak_left_db > -60.0);
        assert!((receipt.xr_ipd_separation - 0.064).abs() < 1e-3);
        assert!(receipt.xr_head_position[0] > 0.0);
        assert_eq!(rt.interactive_music.current_clip_index(), Some(clip1));

        // Characters moved along X while avoiding collision
        assert!(rt.characters[c0].body.position.x > pos0_start.x + 1.0);
        assert!(rt.characters[c1].body.position.x < pos1_start.x - 1.0);

        // Client synchronizer received quantized position update from server over real UDP
        let synced_pos = cli_scene
            .synchronizers
            .get(&obj0)
            .and_then(|s| s.get_property("position"));
        assert!(
            matches!(synced_pos, Some(IrValue::Vec3([x, _, _])) if *x > pos0_start.x + 0.5),
            "Client must receive replicated position over UDP: {synced_pos:?}"
        );

        let _ = cli_peer.close();
        rt.shutdown();
    }

    #[test]
    fn unified_runtime_metal_gpu_hdr_and_gdshader_pipeline() {
        let mut rt = UnifiedEngineRuntime::new_headless(96, 96).expect("runtime");

        let gdshader_src = r#"
shader_type spatial;
render_mode cull_back, blend_mix, depth_draw_opaque, unshaded;

uniform vec3 tint : source_color = vec3(0.95, 0.15, 0.75);
uniform float boost : hint_range(0.0, 5.0) = 2.0;

void fragment() {
    ALBEDO = tint * boost;
    ALPHA = 1.0;
}
"#;
        rt.mount_asset_bytes(
            "shaders",
            "res://shaders/neon.gdshader",
            gdshader_src.as_bytes().to_vec(),
        )
        .expect("mount gdshader");

        let cidx = rt.spawn_crowd_character(
            "Hero",
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(1.5, 0.5, 0.0),
            2.0,
            [0.2, 0.7, 0.9, 1.0],
        );

        let gd_cube = HardwareDrawItem3D::new_cube(
            1.6,
            Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)),
            [1.0; 4],
            0.3,
            0.0,
        );
        let gd_params = GdShaderMaterialParams::default()
            .with_uniform("tint", GdShaderUniformValue::Vec3([0.1, 0.95, 0.4]))
            .with_uniform("boost", GdShaderUniformValue::Float(2.2));
        let slot_idx = rt
            .compile_and_attach_gdshader(
                "res://shaders/neon.gdshader",
                gd_cube,
                gd_params,
                Some(cidx),
            )
            .expect("compile & attach .gdshader");

        let mut mm = MultiMesh3D::new(2, vec![MultiMeshLodDesc::new(36, 0, 0, 100.0)]);
        mm.set_local_bounds_sphere(Vec3::ZERO, 1.0);
        mm.set_instance(
            0,
            AffineTransform3x4::from_translation(Vec3::new(-1.8, 0.5, 0.0)),
            [0.9, 0.4, 0.1, 1.0],
            [1.5, 0.0, 0.0, 0.0],
        );
        mm.set_instance(
            1,
            AffineTransform3x4::from_translation(Vec3::new(0.0, 0.5, 50.0)), // culled behind cam
            [1.0, 0.0, 0.0, 1.0],
            [0.0; 4],
        );
        rt.render_input
            .multimeshes
            .push(UnifiedMultiMeshDraw::new_cube_instances(1.2, mm));
        rt.render_input.lights.push(ClusteredLight3D::directional(
            [-0.4, -1.0, -0.3],
            [1.0, 0.98, 0.92],
            2.5,
            true,
        ));
        rt.render_input.fog_volumes.push(FogVolumeDesc::box_volume(
            Vec3::ZERO,
            Vec3::splat(6.0),
            0.02,
            [0.5, 0.6, 0.8],
        ));
        rt.render_input.camera = PerspectiveCamera3D::new(Vec3::new(0.0, 2.0, 5.5), 55.0, 1.0);
        rt.render_input
            .camera
            .look_at(Vec3::new(0.5, 0.5, 0.0), Vec3::Y);

        let (_tick1, out1) = rt.step_and_render_hdr(1.0 / 60.0).expect("frame 1");
        let (_tick2, out2) = rt.step_and_render_hdr(1.0 / 60.0).expect("frame 2");
        assert_eq!(out1.width, 96);
        assert_eq!(out1.height, 96);
        assert_eq!(out1.rgba8.len(), 96 * 96 * 4);
        assert_eq!(out2.rgba8.len(), 96 * 96 * 4);
        assert_eq!(out2.multimesh_results.len(), 1);
        assert_eq!(out2.multimesh_results[0].total_visible(), 1);

        if rt.render_device.is_hardware_accelerated() {
            assert!(rt.gdshader_slots[slot_idx].compiled_index.is_some());
            assert_eq!(out2.gdshader_draws_executed, 1);
            assert!(out2.used_hardware_gpu);
            let non_bg = out2
                .rgba8
                .chunks_exact(4)
                .filter(|px| px[0] > 15 || px[1] > 15 || px[2] > 15)
                .count();
            assert!(
                non_bg > 50,
                "Metal unified HDR frame must render visible geometry"
            );
        }

        rt.shutdown();
    }

    #[test]
    fn unified_runtime_ray_config_and_telemetry_metal() {
        let mut rt = UnifiedEngineRuntime::new_headless(64, 64).expect("runtime");
        assert!(!rt.ray_config().any_enabled());
        assert!(rt.last_ray_telemetry().is_none());

        rt.set_ray_config(UnifiedRayConfig {
            enable_rt_shadows: true,
            enable_restir_di: true,
            enable_rt_gi_bounce: true,
            enable_foreplay_denoiser: true,
            enable_foreplay_sr: false,
            backend: RayBackendKind::WgpuRayQuery,
            trace_resolution_scale: 0.5,
            enable_haar_nrc: true,
            enable_restir_pg: false,
            enable_dgf_clusters: true,
        });
        assert!(rt.ray_config().any_enabled());
        assert_eq!(rt.ray_config().backend, RayBackendKind::WgpuRayQuery);

        rt.render_input
            .draw_items
            .push(HardwareDrawItem3D::new_cube(
                1.4,
                Mat4::IDENTITY,
                [0.85, 0.35, 0.2, 1.0],
                0.35,
                0.1,
            ));
        rt.render_input.lights.push(ClusteredLight3D::directional(
            [-0.4, -0.8, -0.3],
            [1.0, 0.96, 0.9],
            3.5,
            true,
        ));
        rt.render_input.camera = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 4.0), 55.0, 1.0);
        rt.render_input.camera.look_at(Vec3::ZERO, Vec3::Y);

        let (_tick, frame) = rt
            .step_and_render_hdr(1.0 / 60.0)
            .expect("render_hdr_frame");
        let telem = rt
            .last_ray_telemetry()
            .expect("last_ray_telemetry populated");
        assert_eq!(telem.width, 64);
        assert_eq!(telem.height, 64);
        assert_eq!(telem.hdr_rgba32f, frame.hdr_rgba32f);
        assert_eq!(telem.rt_shadow_pass_ms, frame.rt_shadow_pass_ms);
        assert_eq!(telem.rt_gi_pass_ms, frame.rt_gi_pass_ms);
        assert_eq!(telem.denoiser_ms, frame.denoiser_ms);
        assert_eq!(telem.rt_backend_used, frame.rt_backend_used);
        assert_eq!(telem.rt_vram_bytes, frame.rt_vram_bytes);
        assert_eq!(telem.active_lights, frame.active_lights);
        assert!(!telem.denoiser_fprd_loaded);
        assert_eq!(telem.matsynth_tiles_active, 0);
        assert!(telem.mean_linear_luminance().is_finite());

        // Wire .fprd denoiser weights + CausalMatsynthTile + ClusterProjectionDelta + RelightableCausalSplat48
        let mut weights = ForeplayDenoiserWeights::bilateral_baseline();
        weights.trained_epochs = 12;
        weights.final_loss = 0.042;
        let fprd_bytes = weights.to_bytes();
        let loaded = rt
            .load_denoiser_fprd_bytes(&fprd_bytes)
            .expect(".fprd bytes load cleanly");
        assert_eq!(loaded.trained_epochs, 12);

        let tile_wet = MatsynthCausalTile::procedural_stone_fissures(
            Vec3::new(-1.0, 0.0, -1.0),
            2.0,
            0,
            foreplay_core::causal_field::ResponseCardId::WetBasalt as u16,
            0,
        );
        let tile_burn = MatsynthCausalTile::procedural_wood_bark(
            Vec3::new(-0.5, 0.0, -0.5),
            1.5,
            1,
            foreplay_core::causal_field::ResponseCardId::CharredWood as u16,
            0,
        );
        let cell_wet =
            WorldFieldCell32::from_unpacked(&foreplay_core::causal_field::WorldFieldCellUnpacked {
                temperature_c: 18.0,
                moisture: 0.9,
                liquid_fraction: 0.85,
                water_depth_m: 0.015,
                response_palette_id: foreplay_core::causal_field::ResponseCardId::WetBasalt as u16,
                ..Default::default()
            });
        let cell_burn =
            WorldFieldCell32::from_unpacked(&foreplay_core::causal_field::WorldFieldCellUnpacked {
                temperature_c: 710.0,
                moisture: 0.02,
                fuel: 0.90,
                carbonization: 0.55,
                response_palette_id: foreplay_core::causal_field::ResponseCardId::CharredWood
                    as u16,
                ..Default::default()
            });
        let comb_count = rt.attach_causal_matsynth_tiles(
            vec![tile_wet, tile_burn],
            vec![cell_wet, cell_burn],
            vec![ClusterProjectionDelta::identity()],
        );
        assert!(
            comb_count >= 1,
            "burning CharredWood cell must emit combustion light"
        );

        let splat = RelightableCausalSplat48::new(
            Vec3::new(0.0, 0.6, 0.0),
            bevy_math::Quat::IDENTITY,
            Vec3::splat(0.12),
            0.85,
            [0.2, 0.55, 0.16],
            Vec3::Y,
            0.45,
            0.0,
            0.1,
            0.0,
            0,
            [0.0; 3],
            0,
            0,
            foreplay_render::gaussian_causal_splats::CausalMaterialKind::Foliage,
        );
        rt.set_relightable_causal_splats(vec![splat]);

        let (_tick2, _frame2) = rt
            .step_and_render_hdr(1.0 / 60.0)
            .expect("render_hdr_frame 2");
        let telem2 = rt.last_ray_telemetry().expect("last_ray_telemetry 2");
        assert!(telem2.denoiser_fprd_loaded);
        assert_eq!(telem2.denoiser_fprd_epochs, 12);
        assert!((telem2.denoiser_fprd_loss - 0.042).abs() < 1e-6);
        assert_eq!(telem2.matsynth_tiles_active, 2);
        assert_eq!(telem2.causal_field_cells_active, 2);
        assert!(telem2.causal_combustion_lights >= 1);
        assert_eq!(telem2.relightable_splats_active, 1);

        if rt.render_device.is_hardware_accelerated() {
            assert!(telem2.used_hardware_gpu);
            assert!(telem2.rt_backend_used.is_some());
            assert!(telem2.rt_vram_bytes > 0);
            assert!(telem2.pixel_hdr(32, 32).is_some());
        }

        rt.shutdown();
    }
}
