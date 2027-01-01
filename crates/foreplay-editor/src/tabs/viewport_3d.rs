//! Interactive 3D Viewport Dock (`foreplay-editor`).
//!
//! Features:
//! - Orbit / Pan / Zoom 3D perspective camera (projected onto `egui::Painter`).
//! - Top Toolbar: Q (Select), W (Move), E (Rotate), R (Scale), Local/Global space,
//!   🧲 Snap toggle (0.5m / 15°), View Mode dropdown, Preview Camera3D toggle.
//! - Top-right 3D Orientation Gizmo (+X, -X, +Y, -Y, +Z, -Z click snapping).
//! - 3D ground plane grid & colored X/Y/Z origin axes.
//! - Wireframe & styled 3D bounding boxes for every node in `active_scene.nodes`.
//! - Interactive Translate, Rotate, and Scale Gizmos dispatching `EditorCommand::SetProperty`.
//! - HUD overlay with live FPS, node count, tick count, workspace, and PIE state.

use crate::ForeplayEditorApp;
use crate::camera::{GizmoAxis, GizmoMode};
use crate::theme::{
    COLOR_ACCENT_BLUE, COLOR_AXIS_X, COLOR_AXIS_Y, COLOR_AXIS_Z, COLOR_BG_DARK, COLOR_BORDER,
    COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_TEXT_NORMAL, COLOR_WARN_YELLOW,
};
use bevy_math::Vec3;
use egui::{Align2, Color32, FontId, Key, PointerButton, Pos2, Rect, Sense, Stroke, Ui, Vec2};
use foreplay_ir::{EditorCommand, IrValue, NodeId};
use foreplay_render::nanite_compressed_visbuf::HwQueueConsumerMode;
use foreplay_render::rays_house::RayBackendKind;
use foreplay_render::unified_pipeline::{
    UnifiedPipelineConfig, UnifiedRayConfig, UnifiedReadbackMode, UnifiedRenderFrameInput,
    UnifiedSceneRenderer,
};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

const CHARACTER_STUDIO_CLEAR: [f32; 4] = [0.003, 0.005, 0.010, 1.0];
const CHARACTER_STUDIO_KEY: [f32; 3] = [-0.60, -0.76, -0.46];
const CHARACTER_STUDIO_KEY_COLOR: [f32; 3] = [1.0, 0.95, 0.90];
const CHARACTER_STUDIO_KEY_ENERGY: f32 = 2.1;

/// 3D Viewport rendering mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode3D {
    LitNormal,
    LitPbrAgx,
    /// Wave D G3b: the editor scene drawn by the persistent, GPU-resident
    /// `HardwareCompressedVisBufRenderer` (compressed clusters → SW visbuf → shade → composite).
    TesseraVisBuf,
    /// Wave J G3s: the editor scene's real cluster DAG (built from the viewport mesh) culled on
    /// the GPU by `NaniteClusterHierarchyCullerGpu` → `HardwareCompressedVisBufRenderer::new_gpu_driven`
    /// (GPU-produced visbuf work items, indirect SW raster). No CPU-selected id list is uploaded.
    TesseraVisBufGpuDriven,
    Unshaded,
    Wireframe,
    Overdraw,
    Collision,
    FoliageLods,
    WindVectors,
}

/// Wave K G3v: opt-in flag for the real editor `TesseraVisBuf` view's mode-2 hardware consumer.
///
/// Set `FOREPLAY_TESSERA_HW_RENDER_PASS=1` (also `true`/`on`/`yes`/`renderpass`) to start
/// [`Viewport3dResidentState::tessera_hw_consumer`] as `HwQueueConsumerMode::RenderPass`.
/// Unset (the default) or any other value keeps the G3j `ComputeFallback` consumer, so a plain
/// editor launch is unchanged. A caller can also set the public field directly.
pub fn tessera_hw_consumer_from_env() -> HwQueueConsumerMode {
    std::env::var("FOREPLAY_TESSERA_HW_RENDER_PASS")
        .map(|value| parse_tessera_hw_consumer_flag(&value))
        .unwrap_or(HwQueueConsumerMode::ComputeFallback)
}

/// Parse a `FOREPLAY_TESSERA_HW_RENDER_PASS` value: the documented truthy spellings select the
/// opt-in `RenderPass` consumer; anything else keeps the default `ComputeFallback`.
pub fn parse_tessera_hw_consumer_flag(value: &str) -> HwQueueConsumerMode {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "renderpass" | "render-pass" | "render_pass" => {
            HwQueueConsumerMode::RenderPass
        }
        _ => HwQueueConsumerMode::ComputeFallback,
    }
}

/// Wave L G3x: opt-in flag for conservative Hi-Z occlusion in the GPU-driven editor view.
///
/// Set `FOREPLAY_TESSERA_GPU_DRIVEN_HIZ=1` (also `true`/`on`/`yes`/`hiz`) to enable it when the
/// persistent [`Viewport3dResidentState::tessera_gpu_driven_view`] is built. Unset (the
/// default) keeps the existing plain hierarchy cull, so a normal editor launch is unchanged.
/// A caller can also call `TesseraGpuDrivenViewState::enable_hiz_occlusion` directly.
pub fn tessera_gpu_driven_hiz_from_env() -> bool {
    std::env::var("FOREPLAY_TESSERA_GPU_DRIVEN_HIZ")
        .map(|value| parse_tessera_gpu_driven_hiz_flag(&value))
        .unwrap_or(false)
}

/// Parse a `FOREPLAY_TESSERA_GPU_DRIVEN_HIZ` value: the documented truthy spellings enable the
/// conservative Hi-Z occlusion path; anything else keeps it off.
pub fn parse_tessera_gpu_driven_hiz_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes" | "hiz"
    )
}

/// Interactive Rays House rendering tier selector for the 3D Editor viewport.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum RaysHouseTier {
    /// Standard clustered Forward+ raster & shadow-atlas baseline.
    OffForwardPlus,
    /// Milestone 1: Hardware/CWBVH8 Ray-Traced Shadows.
    #[default]
    M1RtShadows,
    /// Milestone 2: LightTree (0.125 defensive mixture) + ReSTIR DI.
    M2LightTreeRestirDi,
    /// Milestone 3: Full Rays House (ReSTIR PT+PG + ForeplayDenoiser + Haar-NRC + ForeplaySR + DGF).
    M3FullRaysHouseDenoiserNrc,
}

impl RaysHouseTier {
    pub const ALL: [Self; 4] = [
        Self::OffForwardPlus,
        Self::M1RtShadows,
        Self::M2LightTreeRestirDi,
        Self::M3FullRaysHouseDenoiserNrc,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OffForwardPlus => "Off (Forward+)",
            Self::M1RtShadows => "M1: RT Shadows",
            Self::M2LightTreeRestirDi => "M2: LightTree + ReSTIR DI",
            Self::M3FullRaysHouseDenoiserNrc => "M3: Full Rays House + Denoiser + NRC",
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::OffForwardPlus => "Off (Forward+)",
            Self::M1RtShadows => "M1: RT Shadows",
            Self::M2LightTreeRestirDi => "M2: LightTree+ReSTIR DI",
            Self::M3FullRaysHouseDenoiserNrc => "M3: Full Rays+Denoiser+NRC",
        }
    }

    #[must_use]
    pub fn to_unified_ray_config(self, backend: RayBackendKind) -> UnifiedRayConfig {
        match self {
            Self::OffForwardPlus => UnifiedRayConfig {
                backend,
                ..UnifiedRayConfig::default()
            },
            Self::M1RtShadows => UnifiedRayConfig {
                enable_rt_shadows: true,
                backend,
                trace_resolution_scale: 0.5,
                ..UnifiedRayConfig::default()
            },
            Self::M2LightTreeRestirDi => UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                backend,
                trace_resolution_scale: 0.5,
                ..UnifiedRayConfig::default()
            },
            Self::M3FullRaysHouseDenoiserNrc => UnifiedRayConfig {
                enable_rt_shadows: true,
                enable_restir_di: true,
                enable_rt_gi_bounce: true,
                enable_foreplay_denoiser: true,
                enable_foreplay_sr: true,
                backend,
                trace_resolution_scale: 0.5,
                enable_haar_nrc: true,
                enable_restir_pg: true,
                enable_dgf_clusters: true,
            },
        }
    }
}

/// Persistent GPU-resident state for the 3D Editor viewport.
///
/// Keeps [`UnifiedSceneRenderer`], scene input scratch buffers, and the `egui::TextureHandle`
/// resident across frames so steady-state viewport orbiting/panning incurs zero per-frame
/// GPU or CPU scene-buffer reallocations.
pub struct Viewport3dResidentState {
    pub renderer: UnifiedSceneRenderer,
    pub rays_tier: RaysHouseTier,
    pub ray_backend: RayBackendKind,
    pub ray_query_supported: bool,
    pub frame_input: UnifiedRenderFrameInput,
    workspace_clear_color: [f32; 4],
    pub rgba_scratch: Vec<u8>,
    pub cached_tex: Option<egui::TextureHandle>,
    /// Same-device GPU-resident target for `ViewMode3D::LitPbrAgx` zero-copy presentation.
    pbr_bridge: foreplay_render::ZeroCopyViewportBridge,
    /// Native `egui::TextureId` registered for `pbr_bridge` on the host's `egui_wgpu::Renderer`.
    /// Call [`Self::release_pbr_native_present`] when dropping the `egui::Context` if the host's
    /// `egui_wgpu::Renderer` outlives it, since this state holds no handle to the renderer.
    pbr_native_present_tex: Option<egui::TextureId>,
    /// `(Instance, Device)` that owns [`Self::pbr_native_present_tex`], guarding `free_texture`
    /// against freeing an unrelated ID on a different host renderer after a device swap.
    pbr_native_present_owner: Option<(eframe::wgpu::Instance, eframe::wgpu::Device)>,
    pub last_scene_signature: u64,
    pub last_render_size: [u32; 2],
    pub frame_index: u32,
    pub rt_shadow_pass_ms: f64,
    pub rt_gi_pass_ms: f64,
    pub denoiser_ms: f64,
    pub rt_vram_bytes: u64,
    pub rt_backend_used: Option<RayBackendKind>,
    pub total_frame_ms: f64,
    pub used_hardware_gpu: bool,
    /// Wave D G3b: persistent editor Tessera VisBuf renderer for the current scene/size
    /// (rebuilt only when the draw-item digest or the viewport size changes).
    pub tessera_view: Option<crate::tessera_view::TesseraVisBufViewState>,
    /// Wave K G3v: opt-in mode-2 `hw_cluster_queue` consumer for the `TesseraVisBuf` view.
    /// Default `HwQueueConsumerMode::ComputeFallback`; `RenderPass` selects the G3p real graphics
    /// `RenderPass` consumer for clusters crossing the near plane / over the SW screen-extent
    /// limit. The choice is applied on the next `render_tessera_visbuf_frame*` call and survives
    /// view rebuilds (the persistent view keeps its own mode inside its renderer).
    /// `Viewport3dResidentState::new` initialises it from `FOREPLAY_TESSERA_HW_RENDER_PASS=1`.
    pub tessera_hw_consumer: HwQueueConsumerMode,
    /// egui texture showing the Tessera visbuf composite frame.
    pub tessera_view_tex: Option<egui::TextureHandle>,
    /// Wave E G3c: optional same-device zero-copy present. When a host has registered the
    /// [`crate::tessera_view::TesseraVisBufViewState::composite_texture`] view with an
    /// egui-wgpu renderer that shares the editor's wgpu device, it stores the returned
    /// `egui::TextureId` here. `draw_tessera_visbuf_viewport` then paints that native texture
    /// directly (`render_frame_gpu_only`, no RGBA readback / no `ctx.load_texture`).
    /// Cleared when the persistent renderer is rebuilt (the bridge texture is recreated).
    pub tessera_native_present_tex: Option<egui::TextureId>,
    /// Wave F G3g: a registered native TextureId whose bridge texture was dropped by a rebuild and
    /// must be released (`egui_wgpu::Renderer::free_texture`) before the next registration.
    pub tessera_native_present_stale: Option<egui::TextureId>,
    /// `(Instance, Device)` that owns [`Self::tessera_native_present_tex`] (or its retired
    /// [`Self::tessera_native_present_stale`] binding), guarding `free_texture` against freeing an
    /// unrelated ID on a different host renderer after a device swap.
    pub(crate) tessera_native_present_owner: Option<(eframe::wgpu::Instance, eframe::wgpu::Device)>,
    /// Number of `egui_wgpu::Renderer::register_native_texture` calls for the Tessera bridge.
    pub tessera_native_present_registrations: u32,
    /// Number of stale native registrations released with `free_texture` (view rebuilds).
    pub tessera_native_present_releases: u32,
    /// Last native-present registration error (for example host renderer on another device).
    pub tessera_native_present_error: Option<String>,
    /// Number of times the persistent Tessera renderer was (re)built for this resident state.
    pub tessera_view_builds: u32,
    /// Last Tessera view construction/render error (shown in the viewport when set).
    pub tessera_view_error: Option<String>,
    /// Camera the last Tessera VisBuf frame was rendered with (used by the slice capture to
    /// run the legacy control at the identical camera/aspect).
    pub tessera_last_camera: Option<foreplay_render::PerspectiveCamera3D>,
    /// Wave J G3s: persistent GPU-driven hierarchical Tessera VisBuf view (DAG built from the
    /// actual viewport draw items, GPU hierarchy cull + GPU-produced visbuf work items).
    pub tessera_gpu_driven_view:
        Option<crate::tessera_gpu_driven_view::TesseraGpuDrivenViewState>,
    /// egui texture showing the GPU-driven view frame (CPU fallback when no same-device host is
    /// installed).
    pub tessera_gpu_driven_view_tex: Option<egui::TextureHandle>,
    /// Same-device zero-copy native `egui::TextureId` registered for
    /// [`crate::tessera_gpu_driven_view::TesseraGpuDrivenViewState::composite_texture`].
    pub tessera_gpu_driven_native_present_tex: Option<egui::TextureId>,
    /// Retired GPU-driven native `TextureId` whose bridge texture was dropped by a rebuild and
    /// must be released (`egui_wgpu::Renderer::free_texture`) on the owning host before reuse.
    pub tessera_gpu_driven_native_present_stale: Option<egui::TextureId>,
    /// `(Instance, Device)` that owns [`Self::tessera_gpu_driven_native_present_tex`] (or its
    /// retired [`Self::tessera_gpu_driven_native_present_stale`] binding), guarding `free_texture`
    /// against freeing a foreign ID on another renderer.
    pub(crate) tessera_gpu_driven_native_present_owner:
        Option<(eframe::wgpu::Instance, eframe::wgpu::Device)>,
    /// Number of `register_native_texture` calls for the GPU-driven Tessera bridge.
    pub tessera_gpu_driven_native_present_registrations: u32,
    /// Number of retired GPU-driven native registrations released with `free_texture`.
    pub tessera_gpu_driven_native_present_releases: u32,
    /// Last GPU-driven native-present registration error (for example mismatched host device).
    pub tessera_gpu_driven_native_present_error: Option<String>,
    /// Number of times the persistent GPU-driven view was (re)built for this resident state.
    pub tessera_gpu_driven_view_builds: u32,
    /// Last GPU-driven view construction/render error (shown in the viewport when set).
    pub tessera_gpu_driven_view_error: Option<String>,
    /// Camera the last GPU-driven frame was rendered with.
    pub tessera_gpu_driven_last_camera: Option<foreplay_render::PerspectiveCamera3D>,
}

impl std::fmt::Debug for Viewport3dResidentState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Viewport3dResidentState")
            .field("rays_tier", &self.rays_tier)
            .field("ray_backend", &self.ray_backend)
            .field("ray_query_supported", &self.ray_query_supported)
            .field("last_render_size", &self.last_render_size)
            .field("frame_index", &self.frame_index)
            .field("rt_shadow_pass_ms", &self.rt_shadow_pass_ms)
            .field("rt_gi_pass_ms", &self.rt_gi_pass_ms)
            .field("denoiser_ms", &self.denoiser_ms)
            .field("rt_vram_bytes", &self.rt_vram_bytes)
            .field("rt_backend_used", &self.rt_backend_used)
            .field("used_hardware_gpu", &self.used_hardware_gpu)
            .finish_non_exhaustive()
    }
}

impl Viewport3dResidentState {
    #[must_use]
    pub fn new(render_device: Option<&foreplay_render::WgpuRenderDevice>) -> Self {
        let ray_query_supported =
            render_device.is_some_and(|d| d.hardware_capabilities().has_ray_query);
        let default_backend = if ray_query_supported {
            RayBackendKind::WgpuRayQuery
        } else {
            RayBackendKind::ComputeCwbvh8
        };
        let default_cam =
            foreplay_render::PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 8.0), 60.0, 16.0 / 10.0);
        let mut frame_input = UnifiedRenderFrameInput::new(320, 200, default_cam);
        frame_input.config = Self::base_pipeline_config();
        let workspace_clear_color = frame_input.config.scene.clear_color;

        Self {
            renderer: UnifiedSceneRenderer::new(render_device),
            rays_tier: RaysHouseTier::M1RtShadows,
            ray_backend: default_backend,
            ray_query_supported,
            frame_input,
            workspace_clear_color,
            rgba_scratch: Vec::new(),
            cached_tex: None,
            pbr_bridge: foreplay_render::ZeroCopyViewportBridge::new(),
            pbr_native_present_tex: None,
            pbr_native_present_owner: None,
            last_scene_signature: 0,
            last_render_size: [0, 0],
            frame_index: 0,
            rt_shadow_pass_ms: 0.0,
            rt_gi_pass_ms: 0.0,
            denoiser_ms: 0.0,
            rt_vram_bytes: 0,
            rt_backend_used: None,
            total_frame_ms: 0.0,
            used_hardware_gpu: render_device.is_some_and(|d| d.is_hardware_accelerated()),
            tessera_view: None,
            tessera_hw_consumer: tessera_hw_consumer_from_env(),
            tessera_view_tex: None,
            tessera_native_present_tex: None,
            tessera_native_present_stale: None,
            tessera_native_present_owner: None,
            tessera_native_present_registrations: 0,
            tessera_native_present_releases: 0,
            tessera_native_present_error: None,
            tessera_view_builds: 0,
            tessera_view_error: None,
            tessera_last_camera: None,
            tessera_gpu_driven_view: None,
            tessera_gpu_driven_view_tex: None,
            tessera_gpu_driven_native_present_tex: None,
            tessera_gpu_driven_native_present_stale: None,
            tessera_gpu_driven_native_present_owner: None,
            tessera_gpu_driven_native_present_registrations: 0,
            tessera_gpu_driven_native_present_releases: 0,
            tessera_gpu_driven_native_present_error: None,
            tessera_gpu_driven_view_builds: 0,
            tessera_gpu_driven_view_error: None,
            tessera_gpu_driven_last_camera: None,
        }
    }

    fn base_pipeline_config() -> UnifiedPipelineConfig {
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.scene.gi = foreplay_render::GiEnvironment::minimal_ambient([0.04, 0.05, 0.07], 0.35);
        cfg.scene.shadow.layer_resolution = 512;
        cfg.enable_occlusion_culling = false;
        cfg.enable_multimesh_indirect = false;
        cfg.enable_decals = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg
    }

    pub fn compute_scene_signature(app: &ForeplayEditorApp) -> u64 {
        let mut h = DefaultHasher::new();
        app.session.tree.active_scene.name.hash(&mut h);
        app.command_history_count.hash(&mut h);
        app.viewport_history_revision.hash(&mut h);
        super::terrain_brush::visible_revision(app).hash(&mut h);
        app.rock_cave.visible_epoch(app).hash(&mut h);
        app.world_forge_state
            .hornbeam
            .viewport_revision
            .hash(&mut h);
        app.active_scene_index.hash(&mut h);
        app.persona_sandbox.live.revision.hash(&mut h);
        app.worldcraft.character_studio_lighting.hash(&mut h);
        (app.worldcraft.shell == crate::worldcraft::WorkspaceShell::Worldcraft).hash(&mut h);
        // Keep selection out of the signature for ordinary scene nodes, while preserving
        // invalidation for draw-item paths that still depend on selection.
        selected_flora_tree(app).hash(&mut h);
        let selected_polyamour_node = app.selected_node.filter(|id| {
            app.session
                .tree
                .active_scene
                .nodes
                .get(id)
                .is_some_and(node_uses_active_polyamour_override)
        });
        selected_polyamour_node.hash(&mut h);
        if let Some(drag) = &app.gizmo_drag {
            1u8.hash(&mut h);
            drag.node_id.hash(&mut h);
            drag.prop_key.hash(&mut h);
            match &drag.current_value {
                IrValue::Vec3(v) => {
                    for ch in v {
                        ch.to_bits().hash(&mut h);
                    }
                }
                IrValue::Quat(q) => {
                    for ch in q {
                        ch.to_bits().hash(&mut h);
                    }
                }
                _ => {}
            }
        } else {
            0u8.hash(&mut h);
        }
        app.session.tree.active_scene.nodes.len().hash(&mut h);
        for (&id, node) in &app.session.tree.active_scene.nodes {
            id.hash(&mut h);
            node.class_name.hash(&mut h);
            visible_3d(node).hash(&mut h);
            // Wave L G3w: the procedural mesh primitive + its parameters are scene state too.
            // A parameter edit must invalidate the cached draw-item list exactly like a move.
            if let Some(IrValue::String(primitive)) = node.properties.get("polyamour_primitive") {
                primitive.hash(&mut h);
            }
            // Wave N G3z: the authored-GLB node path is scene state too.
            if let Some(IrValue::String(path)) = node
                .properties
                .get(crate::tessera_authored_glb::TESSERA_AUTHORED_GLB_PROPERTY)
            {
                path.hash(&mut h);
            }
            for key in [
                crate::tessera_gpu_driven_view::TESSERA_GPU_DRIVEN_SPHERE_STACKS_PROPERTY,
                crate::tessera_gpu_driven_view::TESSERA_GPU_DRIVEN_SPHERE_SLICES_PROPERTY,
                crate::tessera_gpu_driven_view::TESSERA_GPU_DRIVEN_SPHERE_RADIUS_PROPERTY,
            ] {
                match node.properties.get(key) {
                    Some(IrValue::I64(value)) => value.hash(&mut h),
                    Some(IrValue::F64(value)) => value.to_bits().hash(&mut h),
                    Some(IrValue::String(value)) => value.hash(&mut h),
                    _ => {}
                }
            }
            if let Some(IrValue::String(recipe)) = node
                .properties
                .get(foreplay_ir::flora_recipe::FLORA_RECIPE_PROPERTY)
            {
                recipe.hash(&mut h);
            }
            if let Some(p) = get_vec3_prop(node, "position") {
                p.x.to_bits().hash(&mut h);
                p.y.to_bits().hash(&mut h);
                p.z.to_bits().hash(&mut h);
            }
            match node.properties.get("rotation") {
                Some(IrValue::Vec3(r)) => {
                    1u8.hash(&mut h);
                    for ch in r {
                        ch.to_bits().hash(&mut h);
                    }
                }
                Some(IrValue::Quat(q)) => {
                    2u8.hash(&mut h);
                    for ch in q {
                        ch.to_bits().hash(&mut h);
                    }
                }
                _ => {}
            }
            if let Some(s) = get_vec3_prop(node, "scale") {
                s.x.to_bits().hash(&mut h);
                s.y.to_bits().hash(&mut h);
                s.z.to_bits().hash(&mut h);
            }
            if let Some(IrValue::Color(c)) = node.properties.get("color") {
                for ch in c {
                    ch.to_bits().hash(&mut h);
                }
            }
        }
        h.finish().max(1)
    }

    fn sync_scene_into_reusable_input(&mut self, app: &ForeplayEditorApp) {
        let sig = Self::compute_scene_signature(app);
        if sig == self.last_scene_signature && !self.frame_input.draw_items.is_empty() {
            return;
        }
        self.last_scene_signature = sig;

        self.frame_input.draw_items.clear();
        self.frame_input.imported_pbr_textures.clear();
        self.frame_input.authored_grooms.clear();
        self.frame_input.lights.clear();

        let is_worldcraft = app.worldcraft.shell == crate::worldcraft::WorkspaceShell::Worldcraft;
        let flora_preview = selected_flora_tree(app);
        for node in app.session.tree.active_scene.nodes.values() {
            if node.class_name == foreplay_ir::road::ROAD_CLASS
                || super::rock_forge::is_terrain_source(app, node)
                || (is_worldcraft && !visible_3d(node))
                || (flora_preview && node.class_name == "Camera3D")
            {
                continue;
            }
            if node.class_name.contains("PointLight") {
                let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::new(0.0, 3.0, 0.0));
                let col = match node.properties.get("color") {
                    Some(IrValue::Color(c)) => [c[0], c[1], c[2]],
                    _ => [1.0, 0.94, 0.86],
                };
                self.frame_input
                    .lights
                    .push(foreplay_render::ClusteredLight3D::point(
                        [pos.x, pos.y, pos.z],
                        col,
                        18.0,
                        24.0,
                        true,
                    ));
                continue;
            }
            if node.class_name.contains("SpotLight") {
                let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::new(0.0, 4.0, 0.0));
                let col = match node.properties.get("color") {
                    Some(IrValue::Color(c)) => [c[0], c[1], c[2]],
                    _ => [1.0, 0.95, 0.88],
                };
                self.frame_input
                    .lights
                    .push(foreplay_render::ClusteredLight3D::spot(
                        [pos.x, pos.y, pos.z],
                        [0.0, -1.0, 0.0],
                        col,
                        22.0,
                        30.0,
                        0.35,
                        0.65,
                        true,
                    ));
                continue;
            }
            if node.class_name.contains("DirectionalLight") {
                let col = match node.properties.get("color") {
                    Some(IrValue::Color(c)) => [c[0], c[1], c[2]],
                    _ => [1.0, 0.95, 0.85],
                };
                self.frame_input
                    .lights
                    .push(foreplay_render::ClusteredLight3D::directional(
                        [-0.5, -1.0, -0.5],
                        col,
                        3.5,
                        true,
                    ));
                continue;
            }
            if crate::worldcraft::persona_sandbox::is_person(node) {
                let transform = bevy_math::Mat4::from_scale_rotation_translation(
                    get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE),
                    node_model_rotation(node),
                    get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO),
                );
                self.frame_input
                    .imported_pbr_textures
                    .resize(self.frame_input.draw_items.len(), None);
                for (item, material) in app.persona_sandbox.draw_textured_items(
                    node,
                    app.active_scene_index,
                    crate::worldcraft::persona_sandbox::active_scene_file(app),
                    transform,
                ) {
                    self.frame_input.draw_items.push(item);
                    self.frame_input.imported_pbr_textures.push(material);
                }
                if let Some(groom) = app
                    .persona_sandbox
                    .clip_preview_frame(node, app.active_scene_index)
                    .and_then(|frame| frame.groom.as_ref())
                {
                    self.frame_input.authored_grooms.push(groom.clone());
                }
                continue;
            }
            self.frame_input
                .draw_items
                .push(resolve_node_hardware_draw_item(app, node));
        }

        if self.frame_input.lights.is_empty() {
            use foreplay_render::ClusteredLight3D;
            if app.worldcraft.character_studio_lighting {
                self.frame_input.lights.extend([
                    ClusteredLight3D::directional(
                        CHARACTER_STUDIO_KEY,
                        CHARACTER_STUDIO_KEY_COLOR,
                        CHARACTER_STUDIO_KEY_ENERGY,
                        false,
                    ),
                    ClusteredLight3D::directional(
                        [0.85, -0.33, -0.46],
                        [0.84, 0.92, 1.0],
                        0.72,
                        false,
                    ),
                    ClusteredLight3D::directional(
                        [-0.15, -0.76, 0.63],
                        [0.91, 0.95, 1.0],
                        0.82,
                        false,
                    ),
                ]);
            } else {
                self.frame_input.lights.push(ClusteredLight3D::directional(
                    [-0.5, -1.0, -0.5],
                    [1.0, 0.95, 0.85],
                    3.5,
                    true,
                ));
            }
        }
    }

    fn prepare_pbr_frame_input(
        &mut self,
        app: &ForeplayEditorApp,
        cam: foreplay_render::PerspectiveCamera3D,
        w: u32,
        h: u32,
        readback_mode: UnifiedReadbackMode,
    ) {
        self.sync_scene_into_reusable_input(app);

        self.frame_input.width = w;
        self.frame_input.height = h;
        self.frame_input.camera = cam;
        self.frame_input.config.frame_index = self.frame_index;
        self.frame_input.config.time_seconds = (app.session.tree.tick_count as f32) / 60.0;
        self.frame_input.config.rays = self.rays_tier.to_unified_ray_config(self.ray_backend);
        let studio = app.worldcraft.character_studio_lighting;
        self.frame_input.config.scene.clear_color = if studio {
            CHARACTER_STUDIO_CLEAR
        } else {
            self.workspace_clear_color
        };
        let screen_space_lighting = !studio && !self.frame_input.config.rays.any_enabled();
        self.frame_input.config.enable_ssgi = screen_space_lighting;
        self.frame_input.config.enable_ssr = screen_space_lighting;
        self.frame_input.config.readback_mode = readback_mode;
    }

    /// Release `pbr_native_present_tex` from `host`'s `egui_wgpu::Renderer` and clear it.
    ///
    /// Frees the texture only when `host` matches the `(Instance, Device)` that registered it,
    /// so a device swap never drops an unrelated `TextureId` from a different renderer.
    /// Teardown note: if the owning `egui::Context` drops while `egui_wgpu::Renderer` stays
    /// alive, the host must call this helper before discarding the context (or drop the renderer),
    /// because `Viewport3dResidentState` holds no handle to `egui_wgpu::Renderer`.
    pub fn release_pbr_native_present(&mut self, host: &eframe::egui_wgpu::RenderState) {
        let owner = self.pbr_native_present_owner.take();
        if let Some(old) = self.pbr_native_present_tex.take()
            && owner
                .as_ref()
                .is_some_and(|(inst, dev)| *inst == host.instance && *dev == host.device)
        {
            host.renderer.write().free_texture(&old);
        }
    }

    /// Execute one unified resident frame directly into `self.pbr_bridge` with zero CPU readback
    /// or `egui::ColorImage` upload when `host` shares the editor's `wgpu::Instance` and `Device`.
    fn render_viewport_frame_zero_copy(
        &mut self,
        app: &ForeplayEditorApp,
        host: &eframe::egui_wgpu::RenderState,
        cam: foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> Option<egui::TextureId> {
        let Some(editor) = app.render_device.as_ref() else {
            self.release_pbr_native_present(host);
            return None;
        };
        let Some(wgpu_device) = editor.device() else {
            self.release_pbr_native_present(host);
            return None;
        };
        if host.instance != *editor.instance() || host.device != *wgpu_device {
            self.release_pbr_native_present(host);
            return None;
        }
        let w = width.max(16);
        let h = height.max(16);
        if self.pbr_bridge.dimensions() != (w, h) || self.pbr_bridge.texture().is_none() {
            // Free the old native binding before `ensure_target` drops its backing texture.
            self.release_pbr_native_present(host);
            self.pbr_bridge.ensure_target(wgpu_device, w, h);
        }
        self.prepare_pbr_frame_input(app, cam, w, h, UnifiedReadbackMode::ZeroCopyGpuOnly);
        let output = self
            .renderer
            .render_frame_zero_copy(
                Some(editor),
                &self.frame_input,
                Some(&mut self.pbr_bridge),
            )
            .ok()?;
        if !output.used_hardware_gpu {
            return None;
        }
        // Validate the view (and register if needed) before committing telemetry or advancing
        // `frame_index`, so a `None` return leaves state clean for the CPU fallback path.
        let view = self.pbr_bridge.texture_view()?;
        let tex_id = if let Some(id) = self.pbr_native_present_tex {
            id
        } else {
            let id = host.renderer.write().register_native_texture(
                &host.device,
                view,
                eframe::wgpu::FilterMode::Linear,
            );
            self.pbr_native_present_tex = Some(id);
            self.pbr_native_present_owner = Some((host.instance.clone(), host.device.clone()));
            id
        };
        self.rt_shadow_pass_ms = output.rt_shadow_pass_ms;
        self.rt_gi_pass_ms = output.rt_gi_pass_ms;
        self.denoiser_ms = output.denoiser_ms;
        self.rt_vram_bytes = output.rt_vram_bytes;
        self.rt_backend_used = output.rt_backend_used;
        self.total_frame_ms = output.total_frame_ms;
        self.used_hardware_gpu = true;
        self.last_render_size = [w, h];
        self.frame_index = self.frame_index.wrapping_add(1);
        Some(tex_id)
    }

    /// Execute one unified resident frame and update `self.rgba_scratch` + live Rays House telemetry.
    pub fn render_viewport_frame(
        &mut self,
        app: &ForeplayEditorApp,
        cam: foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> &[u8] {
        let w = width.max(16);
        let h = height.max(16);
        let expected_len = (w as usize) * (h as usize) * 4;
        let needs_blocking_prime =
            self.last_render_size != [w, h] || self.rgba_scratch.len() != expected_len;

        let readback_mode = if needs_blocking_prime {
            UnifiedReadbackMode::BlockingCapture
        } else {
            UnifiedReadbackMode::AsyncStagingRing
        };
        self.prepare_pbr_frame_input(app, cam, w, h, readback_mode);

        let render_res = self
            .renderer
            .render_frame(app.render_device.as_ref(), &self.frame_input);

        let mut got_frame = false;
        if let Ok(output) = render_res {
            self.rt_shadow_pass_ms = output.rt_shadow_pass_ms;
            self.rt_gi_pass_ms = output.rt_gi_pass_ms;
            self.denoiser_ms = output.denoiser_ms;
            self.rt_vram_bytes = output.rt_vram_bytes;
            self.rt_backend_used = output.rt_backend_used;
            self.total_frame_ms = output.total_frame_ms;
            self.used_hardware_gpu = output.used_hardware_gpu;
            if output.rgba8.len() == expected_len {
                self.rgba_scratch.clear();
                self.rgba_scratch.extend_from_slice(&output.rgba8);
                got_frame = true;
            } else if !needs_blocking_prime && self.rgba_scratch.len() == expected_len {
                // AsyncStagingRing: previous completed frame remains displayed until next ring slot finishes.
                got_frame = true;
            }
        }

        if !got_frame {
            // Backward-compatible software fallback when hardware GPU or async frame isn't ready.
            let studio = app.worldcraft.character_studio_lighting;
            let fallback_meshes = collect_fallback_meshes(app);
            let params = foreplay_render::pbr_gi::PbrViewportParams {
                width: w,
                height: h,
                camera: &cam,
                meshes: &fallback_meshes,
                sun_dir: Vec3::from_array(if studio {
                    CHARACTER_STUDIO_KEY
                } else {
                    [-0.5, -1.0, -0.5]
                })
                .normalize_or_zero(),
                sun_color: if studio {
                    CHARACTER_STUDIO_KEY_COLOR
                } else {
                    [1.0, 0.95, 0.85]
                },
                sun_intensity: if studio {
                    CHARACTER_STUDIO_KEY_ENERGY
                } else {
                    3.5
                },
                sky_color: if studio {
                    [0.018, 0.025, 0.04]
                } else {
                    [0.05, 0.06, 0.08]
                },
                voxel_gi: None,
                radiance_cascade: None,
                selected_mesh_index: None,
                outline_color: [255, 140, 0, 255],
                outline_width: 2,
                enable_shadows: !studio,
            };
            let fb = foreplay_render::pbr_gi::render_shaded_pbr_viewport_rgba8(&params);
            self.rgba_scratch.clear();
            self.rgba_scratch.extend_from_slice(&fb);
            self.used_hardware_gpu = false;
            self.rt_backend_used = None;
        }

        self.last_render_size = [w, h];
        self.frame_index = self.frame_index.wrapping_add(1);
        &self.rgba_scratch
    }

    /// Wave D G3b: render one `ViewMode3D::TesseraVisBuf` frame from the already-synced
    /// `frame_input.draw_items` (the same draw items the legacy unified path consumes).
    ///
    /// The persistent `HardwareCompressedVisBufRenderer` + `ZeroCopyViewportBridge` target is
    /// built exactly once per scene digest / viewport size, then reused: steady-state frames
    /// only call `render_and_composite` (uniform writes + compute passes + GPU copy + composite)
    /// and the separate presentation readback that feeds the editor's egui `TextureHandle`.
    /// Returns `false` and sets [`Self::tessera_view_error`] when the scene cannot be drawn.
    pub fn render_tessera_visbuf_frame(
        &mut self,
        app: &ForeplayEditorApp,
        cam: &foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> bool {
        self.render_tessera_visbuf_frame_impl(app, cam, width, height, false)
    }

    /// Wave E G3c: same draw path **without** the CPU presentation copy. The composed
    /// `ZeroCopyViewportBridge` texture stays GPU-resident for a same-device egui-wgpu present
    /// (`Viewport3dResidentState::tessera_native_present_tex`). No staging buffer, no map_async,
    /// no `device.poll`, no `ctx.load_texture`.
    pub fn render_tessera_visbuf_frame_gpu_only(
        &mut self,
        app: &ForeplayEditorApp,
        cam: &foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> bool {
        self.render_tessera_visbuf_frame_impl(app, cam, width, height, true)
    }

    /// Wave F G3g: a rebuild drops the bridge texture and with it the egui-wgpu native binding.
    /// Remember the old `TextureId` so the same-device host can `free_texture` it at the next
    /// registration (or the next frame's `ensure_native_present_registration`).
    fn retire_tessera_native_present(&mut self) {
        if let Some(old) = self.tessera_native_present_tex.take() {
            self.tessera_native_present_stale = Some(old);
        }
    }

    fn render_tessera_visbuf_frame_impl(
        &mut self,
        app: &ForeplayEditorApp,
        cam: &foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
        gpu_only_present: bool,
    ) -> bool {
        let Some(device) = app.render_device.as_ref() else {
            self.tessera_view_error = Some("no wgpu render device".into());
            return false;
        };
        if device.device().is_none() || device.queue().is_none() {
            self.tessera_view_error = Some("no live wgpu device/queue".into());
            return false;
        }

        let digest = crate::tessera_view::scene_digest(&self.frame_input.draw_items, width, height);
        let rebuild = self.tessera_view.as_ref().map_or(true, |view| {
            view.width != width || view.height != height || view.scene_digest != digest
        });
        if rebuild {
            // The old bridge texture (and any egui-wgpu native texture id that pointed at it) is
            // gone after a rebuild; retire the registration so a same-device host can free it.
            self.retire_tessera_native_present();
            // The scene builder used to reject anything above the legacy 2,048-item payload
            // width. Gate on the actual adapter capacity instead (`max_work_items_for_device`
            // is the same bound `HardwareCompressedVisBufRenderer::new` enforces).
            let max_work_items = device
                .device()
                .map(foreplay_render::nanite_compressed_visbuf::max_work_items_for_device)
                .unwrap_or(0);
            match crate::tessera_view::TesseraVisBufScene::from_draw_items_with_work_item_limit(
                &self.frame_input.draw_items,
                max_work_items,
            ) {
                Ok(scene) => match crate::tessera_view::TesseraVisBufViewState::new(
                    device, &scene, width, height, digest,
                ) {
                    Ok(view) => {
                        self.tessera_view = Some(view);
                        self.tessera_view_builds = self.tessera_view_builds.saturating_add(1);
                        self.tessera_view_error = None;
                    }
                    Err(error) => {
                        self.tessera_view = None;
                        self.tessera_view_error = Some(error);
                        return false;
                    }
                },
                Err(error) => {
                    self.tessera_view = None;
                    self.tessera_view_error = Some(error);
                    return false;
                }
            }
        }

        let lights = self.frame_input.lights.clone();
        self.tessera_last_camera = Some(cam.clone());
        let view_proj = cam.view_projection_matrix();
        let time_sec = (app.session.tree.tick_count as f32) / 60.0;
        // Wave K G3v: keep the persistent view's mode-2 hardware-queue consumer in sync with this
        // state's opt-in configuration. The first frame after a change builds (RenderPass) or
        // drops (ComputeFallback) the consumer resources; later frames reuse them.
        let desired_consumer = self.tessera_hw_consumer;
        let consumer_switch = match self.tessera_view.as_mut() {
            Some(view) if view.hw_queue_consumer() != desired_consumer => {
                view.set_hw_queue_consumer(device, desired_consumer).err()
            }
            Some(_) => None,
            None => return false,
        };
        if let Some(error) = consumer_switch {
            self.tessera_view_error = Some(error);
            return false;
        }
        let Some(view) = self.tessera_view.as_mut() else {
            return false;
        };
        let result = if gpu_only_present {
            view.render_frame_gpu_only(device, view_proj, cam.position, time_sec, &lights)
        } else {
            view.render_frame(device, view_proj, cam.position, time_sec, &lights)
        };
        match result {
            Ok(()) => true,
            Err(error) => {
                self.tessera_view_error = Some(error);
                false
            }
        }
    }

    /// Wave J G3s: one frame of the `ViewMode3D::TesseraVisBufGpuDriven` view.
    ///
    /// Builds the real cluster DAG from the viewport's actual `frame_input.draw_items` (one
    /// shared geometry mesh; one instance per draw item), keeps the persistent
    /// `NaniteClusterHierarchyCullerGpu` + `HardwareCompressedVisBufRenderer` (built with
    /// `new_gpu_driven`, i.e. the GPU produces the visbuf work items from the culler's visible
    /// records — no CPU-selected id list is uploaded), and renders cull + visbuf + composite in
    /// one submission. Rebuilt only when the draw-item digest or viewport size changes.
    pub fn render_tessera_gpu_driven_frame(
        &mut self,
        app: &ForeplayEditorApp,
        cam: &foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> bool {
        self.render_tessera_gpu_driven_frame_impl(app, cam, width, height, false)
    }

    /// Same GPU-driven draw path **without** the CPU presentation copy: the composed
    /// `ZeroCopyViewportBridge` texture stays GPU-resident for a same-device egui-wgpu present
    /// (`Viewport3dResidentState::tessera_gpu_driven_native_present_tex`). No staging buffer,
    /// no `map_async`, no `device.poll`, and no `ctx.load_texture`.
    pub fn render_tessera_gpu_driven_frame_gpu_only(
        &mut self,
        app: &ForeplayEditorApp,
        cam: &foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> bool {
        self.render_tessera_gpu_driven_frame_impl(app, cam, width, height, true)
    }

    /// A rebuild drops the GPU-driven bridge texture and with it the egui-wgpu native binding.
    /// Remember the old `TextureId` BEFORE dropping the old view so the owning same-device host
    /// can `free_texture` it on the next registration.
    fn retire_tessera_gpu_driven_native_present(&mut self) {
        if let Some(old) = self.tessera_gpu_driven_native_present_tex.take() {
            self.tessera_gpu_driven_native_present_stale = Some(old);
        }
    }

    fn render_tessera_gpu_driven_frame_impl(
        &mut self,
        app: &ForeplayEditorApp,
        cam: &foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
        gpu_only_present: bool,
    ) -> bool {
        let Some(device) = app.render_device.as_ref() else {
            self.tessera_gpu_driven_view_error = Some("no wgpu render device".into());
            return false;
        };
        if device.device().is_none() || device.queue().is_none() {
            self.tessera_gpu_driven_view_error = Some("no live wgpu device/queue".into());
            return false;
        }
        let digest =
            crate::tessera_gpu_driven_view::gpu_driven_scene_digest(
                &self.frame_input.draw_items,
                width,
                height,
            );
        let rebuild = self.tessera_gpu_driven_view.as_ref().map_or(true, |view| {
            view.width != width || view.height != height || view.scene_digest != digest
        });
        if rebuild {
            // The old bridge texture (and any egui-wgpu native texture id that pointed at it) is
            // gone after a rebuild; retire the registration BEFORE dropping the old view.
            self.retire_tessera_gpu_driven_native_present();
            match crate::tessera_gpu_driven_view::TesseraGpuDrivenScene::from_draw_items(
                &self.frame_input.draw_items,
            ) {
                Ok(scene) => {
                    match crate::tessera_gpu_driven_view::TesseraGpuDrivenViewState::new(
                        device, scene, width, height, digest,
                    ) {
                        Ok(mut view) => {
                            if tessera_gpu_driven_hiz_from_env() {
                                if let Err(error) = view.enable_hiz_occlusion(device) {
                                    self.tessera_gpu_driven_view = None;
                                    self.tessera_gpu_driven_view_error = Some(error);
                                    return false;
                                }
                            }
                            self.tessera_gpu_driven_view = Some(view);
                            self.tessera_gpu_driven_view_builds =
                                self.tessera_gpu_driven_view_builds.saturating_add(1);
                            self.tessera_gpu_driven_view_error = None;
                        }
                        Err(error) => {
                            self.tessera_gpu_driven_view = None;
                            self.tessera_gpu_driven_view_error = Some(error);
                            return false;
                        }
                    }
                }
                Err(error) => {
                    self.tessera_gpu_driven_view = None;
                    self.tessera_gpu_driven_view_error = Some(error);
                    return false;
                }
            }
        }
        let lights = self.frame_input.lights.clone();
        self.tessera_gpu_driven_last_camera = Some(cam.clone());
        let time_sec = (app.session.tree.tick_count as f32) / 60.0;
        let Some(view) = self.tessera_gpu_driven_view.as_mut() else {
            return false;
        };
        let result = if gpu_only_present {
            view.render_frame_gpu_only(device, cam, time_sec, &lights)
        } else {
            view.render_frame(device, cam, time_sec, &lights)
        };
        match result {
            Ok(_) => true,
            Err(error) => {
                self.tessera_gpu_driven_view_error = Some(error);
                false
            }
        }
    }

    /// Wave D G3b legacy control: one frame of the editor viewport's existing uncompressed
    /// `UnifiedSceneRenderer` path at the caller's camera / dimensions (the same inputs
    /// `draw_pbr_agx_viewport` → `render_viewport_frame` uses), returned with its NDC depth so
    /// the Tessera view receipt can compare coverage/depth from the identical camera.
    ///
    /// This is not the normal view-mode draw path; it is the control measurement used by the
    /// slice capture binary.
    pub fn render_legacy_control_frame(
        &mut self,
        app: &ForeplayEditorApp,
        cam: &foreplay_render::PerspectiveCamera3D,
        width: u32,
        height: u32,
    ) -> Option<ViewportLegacyControlFrame> {
        let w = width.max(16);
        let h = height.max(16);
        let expected_len = (w as usize) * (h as usize) * 4;

        self.sync_scene_into_reusable_input(app);
        self.frame_input.width = w;
        self.frame_input.height = h;
        self.frame_input.camera = cam.clone();
        self.frame_input.config.frame_index = self.frame_index;
        self.frame_input.config.time_seconds = (app.session.tree.tick_count as f32) / 60.0;
        self.frame_input.config.rays = self.rays_tier.to_unified_ray_config(self.ray_backend);
        let studio = app.worldcraft.character_studio_lighting;
        self.frame_input.config.scene.clear_color = if studio {
            CHARACTER_STUDIO_CLEAR
        } else {
            self.workspace_clear_color
        };
        let screen_space_lighting = !studio && !self.frame_input.config.rays.any_enabled();
        self.frame_input.config.enable_ssgi = screen_space_lighting;
        self.frame_input.config.enable_ssr = screen_space_lighting;
        self.frame_input.config.readback_mode = UnifiedReadbackMode::BlockingCapture;

        let output = self
            .renderer
            .render_frame(app.render_device.as_ref(), &self.frame_input)
            .ok()?;
        if output.rgba8.len() != expected_len {
            return None;
        }
        self.rgba_scratch.clear();
        self.rgba_scratch.extend_from_slice(&output.rgba8);
        self.last_render_size = [w, h];
        self.frame_index = self.frame_index.wrapping_add(1);
        Some(ViewportLegacyControlFrame {
            width: w,
            height: h,
            rgba8: output.rgba8,
            depth_ndc: output.depth_ndc,
            used_hardware_gpu: output.used_hardware_gpu,
        })
    }
}

/// One frame from the editor viewport's existing uncompressed `UnifiedSceneRenderer` path
/// (Wave D G3b legacy control), at the same camera and pixel dimensions as the Tessera view.
#[derive(Clone, Debug)]
pub struct ViewportLegacyControlFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub depth_ndc: Vec<f32>,
    pub used_hardware_gpu: bool,
}

fn viewport_resident_handle(
    ctx: &egui::Context,
    render_device: Option<&foreplay_render::WgpuRenderDevice>,
) -> Arc<Mutex<Viewport3dResidentState>> {
    let id = egui::Id::new("foreplay_viewport_3d_resident_state");
    ctx.data_mut(|d| {
        d.get_temp_mut_or_insert_with(id, || {
            Arc::new(Mutex::new(Viewport3dResidentState::new(render_device)))
        })
        .clone()
    })
}

fn with_resident_viewport_state<R>(
    ctx: &egui::Context,
    render_device: Option<&foreplay_render::WgpuRenderDevice>,
    f: impl FnOnce(&mut Viewport3dResidentState) -> R,
) -> R {
    let handle = viewport_resident_handle(ctx, render_device);
    let mut guard = handle
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    f(&mut guard)
}

/// Public accessor for the resident editor 3D viewport state.
///
/// Used by the Wave D G3b `tessera_main_view_capture` example to read the live view-mode
/// output (Tessera VisBuf frame + telemetry) and the legacy control frame from the same
/// `egui::Context` the editor viewport rendered into.
pub fn with_viewport_resident_state<R>(
    ctx: &egui::Context,
    render_device: Option<&foreplay_render::WgpuRenderDevice>,
    f: impl FnOnce(&mut Viewport3dResidentState) -> R,
) -> R {
    with_resident_viewport_state(ctx, render_device, f)
}

/// Use the interactive raster preview for the dedicated Flora authoring workspace.
pub fn configure_flora_workspace_preview(ctx: &egui::Context, app: &ForeplayEditorApp) {
    with_resident_viewport_state(ctx, app.render_device.as_ref(), |state| {
        state.rays_tier = RaysHouseTier::OffForwardPlus;
    });
}

fn collect_fallback_meshes(
    app: &ForeplayEditorApp,
) -> Vec<foreplay_render::pbr_gi::RenderTriangleMesh> {
    let mut meshes: Vec<_> = app
        .session
        .tree
        .active_scene
        .nodes
        .values()
        .filter_map(|node| {
            if super::rock_forge::is_terrain_source(app, node) {
                return None;
            }
            let tri = resolve_node_tri_mesh(app, node)?;
            let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
            let scale = get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE);
            let mat = bevy_math::Mat4::from_scale_rotation_translation(
                scale,
                node_model_rotation(node),
                pos,
            );
            let rock = rock_material_profile(node);
            let (color, roughness) = if let Some(rock) = rock {
                (rock.base_color, rock.roughness)
            } else if let Some(IrValue::Color(c)) = node.properties.get("color") {
                ([c[0], c[1], c[2]], 0.35)
            } else {
                ([0.65, 0.72, 0.85], 0.35)
            };
            Some(foreplay_render::pbr_gi::RenderTriangleMesh::new(
                tri.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
                tri.normals.iter().map(|n| [n.x, n.y, n.z]).collect(),
                tri.indices,
                foreplay_render::pbr_gi::PbrMaterialDesc::dielectric(color, roughness),
                mat,
            ))
        })
        .collect();
    for node in app.session.tree.active_scene.nodes.values() {
        if !visible_3d(node) {
            continue;
        }
        if !crate::worldcraft::persona_sandbox::is_person(node) {
            continue;
        }
        let transform = bevy_math::Mat4::from_scale_rotation_translation(
            get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE),
            node_model_rotation(node),
            get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO),
        );
        meshes.extend(
            app.persona_sandbox
                .draw_items(
                    node,
                    app.active_scene_index,
                    crate::worldcraft::persona_sandbox::active_scene_file(app),
                    transform,
                )
                .into_iter()
                .map(|item| {
                    let color_sum = item.vertices.iter().fold(Vec3::ZERO, |sum, vertex| {
                        let [r, g, b, _] = vertex.color;
                        sum + Vec3::new(r, g, b)
                    });
                    let color = color_sum / item.vertices.len().max(1) as f32;
                    foreplay_render::pbr_gi::RenderTriangleMesh::new(
                        item.vertices.iter().map(|v| v.position).collect(),
                        item.vertices.iter().map(|v| v.normal).collect(),
                        item.indices,
                        foreplay_render::pbr_gi::PbrMaterialDesc::dielectric(
                            color.to_array(),
                            item.roughness,
                        ),
                        item.model_matrix,
                    )
                }),
        );
    }
    meshes
}

fn studio_toolbar(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        if ui.button("Add rock").clicked() {
            super::rock_forge::insert_rock(app);
        }
        ui.separator();
        // Gizmo Mode buttons
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Select, "🔍 Select [Q]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Select;
        }
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Translate, "✥ Move [W]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Translate;
        }
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Rotate, "⟳ Rotate [E]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Rotate;
        }
        if ui
            .selectable_label(app.gizmo_mode == GizmoMode::Scale, "⤢ Scale [R]")
            .clicked()
        {
            app.gizmo_mode = GizmoMode::Scale;
        }

        ui.separator();

        // Local / Global coordinate space toggle
        let space_label = if app.is_local_transform {
            "📦 Local"
        } else {
            "🌐 Global"
        };
        if ui
            .button(space_label)
            .on_hover_text("Toggle between Local and Global transform space")
            .clicked()
        {
            app.is_local_transform = !app.is_local_transform;
        }

        // Snap toggle
        let snap_label = if app.snap_enabled {
            "🧲 Snap ON (0.5m / 15°)"
        } else {
            "🧲 Snap OFF"
        };
        let snap_color = if app.snap_enabled {
            COLOR_SUCCESS_GREEN
        } else {
            COLOR_TEXT_MUTED
        };
        if ui
            .button(egui::RichText::new(snap_label).color(snap_color))
            .on_hover_text("Toggle grid and angle snapping")
            .clicked()
        {
            app.snap_enabled = !app.snap_enabled;
        }

        ui.separator();

        egui::ComboBox::from_id_salt("view_mode_3d_combo")
            .selected_text(
                VIEW_MODES
                    .iter()
                    .find(|(mode, _)| *mode == app.view_mode_3d)
                    .map(|(_, label)| *label)
                    .unwrap_or("View"),
            )
            .show_ui(ui, |ui| choose_view_mode(app, ui));
        rays_house_controls(app, ui);
        camera_options(app, ui);
    });
}

fn rays_house_controls(app: &ForeplayEditorApp, ui: &mut Ui) {
    let (mut tier, mut backend, rq_supported) =
        with_resident_viewport_state(ui.ctx(), app.render_device.as_ref(), |st| {
            (st.rays_tier, st.ray_backend, st.ray_query_supported)
        });

    let prev_tier = tier;
    egui::ComboBox::from_id_salt("rays_house_tier_combo")
        .selected_text(tier.short_label())
        .show_ui(ui, |ui| {
            for t in RaysHouseTier::ALL {
                ui.selectable_value(&mut tier, t, t.label());
            }
        })
        .response
        .on_hover_text("Select Rays House rendering tier (Forward+ vs M1/M2/M3 RT)");

    let prev_backend = backend;
    let backend_label = match backend {
        RayBackendKind::WgpuRayQuery => {
            if rq_supported {
                "WgpuRayQuery"
            } else {
                "WgpuRayQuery (CWBVH8 Fallback)"
            }
        }
        RayBackendKind::ComputeCwbvh8 => "ComputeCwbvh8",
        RayBackendKind::SexOsSatin => "SexOsSatin",
    };
    egui::ComboBox::from_id_salt("rays_house_backend_combo")
        .selected_text(backend_label)
        .show_ui(ui, |ui| {
            ui.selectable_value(
                &mut backend,
                RayBackendKind::WgpuRayQuery,
                if rq_supported {
                    "WgpuRayQuery (Hardware RT)"
                } else {
                    "WgpuRayQuery (Auto-Fallback CWBVH8)"
                },
            );
            ui.selectable_value(
                &mut backend,
                RayBackendKind::ComputeCwbvh8,
                "ComputeCwbvh8 (Portable Compute)",
            );
        })
        .response
        .on_hover_text("Select hardware ray-tracing backend");

    if tier != prev_tier || backend != prev_backend {
        with_resident_viewport_state(ui.ctx(), app.render_device.as_ref(), |st| {
            st.rays_tier = tier;
            st.ray_backend = backend;
        });
    }
}

const VIEW_MODES: &[(ViewMode3D, &str)] = &[
    (ViewMode3D::LitNormal, "Lit Normal"),
    (ViewMode3D::LitPbrAgx, "Lit PBR AgX Filmic"),
    (ViewMode3D::TesseraVisBuf, "Tessera VisBuf (GPU compressed)"),
    (
        ViewMode3D::TesseraVisBufGpuDriven,
        "Tessera VisBuf (GPU-driven hierarchy)",
    ),
    (ViewMode3D::Unshaded, "Unshaded"),
    (ViewMode3D::Wireframe, "Wireframe"),
    (ViewMode3D::Overdraw, "Overdraw (Software-OMM)"),
    (ViewMode3D::Collision, "Collision Shapes"),
    (ViewMode3D::FoliageLods, "Foliage LODs (LOD0/1/2/3DGS)"),
    (ViewMode3D::WindVectors, "LBM Wind Vectors"),
];

fn choose_view_mode(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let prev = app.view_mode_3d;
    for &(mode, name) in VIEW_MODES {
        ui.selectable_value(&mut app.view_mode_3d, mode, name);
    }
    if app.view_mode_3d != prev {
        app.worldcraft.lenses.overdraw = app.view_mode_3d == ViewMode3D::Overdraw;
        app.worldcraft.lenses.foliage_lods = app.view_mode_3d == ViewMode3D::FoliageLods;
        app.worldcraft.lenses.wind_vectors = app.view_mode_3d == ViewMode3D::WindVectors;
    }
}

fn camera_options(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.toggle_value(&mut app.preview_camera, "Preview Camera");
    if ui.button("Reset Camera").clicked() {
        app.camera_3d = Default::default();
    }
    let hardware = app
        .render_device
        .as_ref()
        .is_some_and(|d| d.is_hardware_accelerated());
    let (color, label) = if hardware {
        (COLOR_SUCCESS_GREEN, "wgpu Hardware")
    } else {
        (COLOR_WARN_YELLOW, "wgpu Fallback")
    };
    ui.colored_label(color, label)
        .on_hover_text(format!("Graphics Adapter: {}", app.adapter_summary()));
}

/// Same controls as the docked viewport, collected under Worldcraft's View menu.
pub(crate) fn view_options(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    choose_view_mode(app, ui);
    ui.separator();
    rays_house_controls(app, ui);
    ui.separator();
    ui.checkbox(
        &mut app.worldcraft.lenses.foliage_lods,
        "Foliage LODs (LOD0/1/2/3DGS)",
    );
    ui.checkbox(&mut app.worldcraft.lenses.wind_vectors, "LBM Wind Vectors");
    ui.checkbox(&mut app.worldcraft.lenses.overdraw, "Software-OMM Overdraw");
    ui.separator();
    ui.checkbox(&mut app.worldcraft.viewport_stats, "Viewport statistics");
    ui.checkbox(
        &mut app.worldcraft.character_studio_lighting,
        "Character studio lighting",
    );
    ui.checkbox(&mut app.worldcraft.origin_axes, "World origin axes");
    ui.checkbox(&mut app.worldcraft.orientation_axes, "Orientation gizmo");
    ui.checkbox(&mut app.worldcraft.all_object_labels, "All object names");
    ui.checkbox(&mut app.godot_gizmos.enabled, "Godot 3D Gizmos");
    camera_options(app, ui);
}

pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    let worldcraft = app.worldcraft.shell == crate::worldcraft::WorkspaceShell::Worldcraft;
    if !worldcraft {
        studio_toolbar(app, ui);
        if ui
            .selectable_label(app.road_tool.is_open(), "Draw road")
            .clicked()
        {
            crate::worldcraft::road_tool::begin(app);
        }
        crate::worldcraft::road_tool::controls(app, ui);
    }

    // Editing a property, prompt or script must not also switch tools.
    if !ui.ctx().egui_wants_keyboard_input()
        && app.active_modal.is_none()
        && !egui::Popup::is_any_open(ui.ctx())
    {
        for (key, mode) in [
            (Key::Q, GizmoMode::Select),
            (Key::W, GizmoMode::Translate),
            (Key::E, GizmoMode::Rotate),
            (Key::R, GizmoMode::Scale),
        ] {
            if ui.input(|i| i.modifiers.is_none() && i.key_pressed(key)) {
                app.gizmo_mode = mode;
            }
        }
    }

    // Allocate entire remaining viewport area
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    // Draw background
    let bg_color = match app.view_mode_3d {
        ViewMode3D::Overdraw => Color32::from_rgb(0x0a, 0x0c, 0x10),
        _ => COLOR_BG_DARK,
    };
    painter.rect_filled(rect, 0.0, bg_color);

    // Handle Camera Controls (macOS 120Hz Trackpad & Mouse Ergonomics)
    let dragged_cam =
        response.dragged_by(PointerButton::Secondary) || response.dragged_by(PointerButton::Middle);
    let hovered = response.hovered();
    if dragged_cam || hovered {
        let (shift, cmd_or_ctrl, pinch, scroll_delta) = ui.input(|i| {
            (
                i.modifiers.shift,
                i.modifiers.command || i.modifiers.ctrl,
                if hovered { i.zoom_delta() } else { 1.0 },
                if hovered {
                    i.smooth_scroll_delta
                } else {
                    Vec2::ZERO
                },
            )
        });
        if dragged_cam {
            if shift {
                app.camera_3d.pan(response.drag_delta());
            } else {
                app.camera_3d.orbit(response.drag_delta());
            }
        }

        if hovered {
            // Trackpad pinch-to-zoom gesture
            if (pinch - 1.0).abs() > 0.001 {
                app.camera_3d.zoom(1.0 / pinch);
            }

            // Smooth two-finger scroll-pan & wheel zoom
            if scroll_delta != Vec2::ZERO && !response.dragged() {
                if cmd_or_ctrl {
                    let factor = 1.0 - scroll_delta.y * 0.002;
                    app.camera_3d.zoom(factor);
                } else if shift {
                    app.camera_3d.pan(scroll_delta * 0.5);
                } else {
                    app.camera_3d.orbit(scroll_delta * 0.4);
                }
            }
        }
    }

    // 0. Render PBR Shaded AgX rasterizer if active
    if app.view_mode_3d == ViewMode3D::LitPbrAgx {
        draw_pbr_agx_viewport(app, &painter, rect);
    }
    // 0b. Wave D G3b: alternative view mode drawn by the persistent GPU Tessera visbuf renderer.
    if app.view_mode_3d == ViewMode3D::TesseraVisBuf {
        draw_tessera_visbuf_viewport(app, &painter, rect);
    }
    // 0c. Wave J G3s: GPU-driven hierarchical VisBuf view (DAG cull + GPU-produced work items).
    if app.view_mode_3d == ViewMode3D::TesseraVisBufGpuDriven {
        draw_tessera_gpu_driven_viewport(app, &painter, rect);
    }

    // 1. Draw 3D Ground Grid (Y = 0)
    if !matches!(
        app.view_mode_3d,
        ViewMode3D::Overdraw
            | ViewMode3D::LitPbrAgx
            | ViewMode3D::TesseraVisBuf
            | ViewMode3D::TesseraVisBufGpuDriven
    ) {
        draw_ground_grid(&painter, &app.camera_3d, rect);
    }

    if app.worldcraft.origin_axes {
        draw_origin_axes(&painter, &app.camera_3d, rect);
    }

    // Keep the orientation control clear of the active ribbon and drawer. The docked
    // Studio viewport retains its original top-right placement.
    let canvas = if worldcraft {
        crate::worldcraft::canvas_bounds(app, ui.ctx().content_rect()).intersect(rect)
    } else {
        rect
    };
    let mut gizmo_bounds = canvas;
    if worldcraft {
        let console_clearance = if app.worldcraft.cmd_bar_open {
            108.0
        } else {
            0.0
        };
        gizmo_bounds.min.y = (canvas.bottom() - console_clearance - 108.0).max(canvas.top());
    }
    let show_axes = !worldcraft
        || (app.worldcraft.orientation_axes && canvas.width() >= 102.0 && canvas.height() >= 102.0);
    let over_axes = show_axes
        && response
            .hover_pos()
            .is_some_and(|p| orientation_rect(gizmo_bounds).contains(p));
    let road_active = app.road_tool.is_open();
    let road_clicked = crate::worldcraft::road_tool::show_canvas(
        app, ui, &painter, &response, rect, canvas, over_axes,
    );
    let brush_blocked =
        over_axes || app.active_modal.is_some() || egui::Popup::is_any_open(ui.ctx());
    let brush_active = super::terrain_brush::show_viewport(
        app,
        ui,
        &painter,
        &response,
        rect,
        canvas,
        brush_blocked,
    );
    let clicked = response.clicked_by(PointerButton::Primary);
    let hovered = if worldcraft
        && !over_axes
        && app.active_modal.is_none()
        && !egui::Popup::is_any_open(ui.ctx())
    {
        response.hover_pos().and_then(|mouse| {
            pick_scene_node(
                app,
                rect,
                mouse,
                clicked
                    && matches!(
                        app.view_mode_3d,
                        ViewMode3D::LitPbrAgx | ViewMode3D::TesseraVisBuf | ViewMode3D::TesseraVisBufGpuDriven
                    ),
            )
        })
    } else {
        None
    };
    if worldcraft
        && !road_active
        && !road_clicked
        && !brush_active
        && !over_axes
        && app.active_modal.is_none()
        && (app.worldcraft.mode == crate::worldcraft::WorldcraftMode::SelectTransform
            || app.worldcraft.receiver_source.is_some())
        && clicked
        && !egui::Popup::is_any_open(ui.ctx())
    {
        crate::worldcraft::select_or_pick(app, hovered);
    }

    if worldcraft
        && !road_active
        && !brush_active
        && let Some(source) = app.worldcraft.receiver_source
        && let Some(node) = app.session.tree.active_scene.nodes.get(&source)
        && let Some(from) = app
            .camera_3d
            .project(get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO), rect)
        && let Some(to) = response.hover_pos()
        && !over_axes
    {
        let valid = hovered.is_some_and(|id| id != source);
        let color = if valid {
            COLOR_SUCCESS_GREEN
        } else {
            COLOR_ACCENT_BLUE
        };
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        painter.arrow(from, to - from, Stroke::new(1.5, color));
        painter.circle_stroke(to, 8.0, Stroke::new(1.5, color));
    }
    // Worldcraft uses one persistent name pill for the selection. Reveal other names
    // on hover, with an explicit View option to keep every label on screen.
    for (&id, node) in &app.session.tree.active_scene.nodes {
        if node.class_name == foreplay_ir::road::ROAD_CLASS
            || node.class_name == foreplay_ir::terrain_recipe::TERRAIN_RECIPE_CLASS
            || super::rock_forge::is_terrain_source(app, node)
        {
            continue;
        }
        if worldcraft && !visible_3d(node) {
            continue;
        }
        let pos = effective_vec3_prop(app, node, "position", Vec3::ZERO);
        let scale = effective_vec3_prop(app, node, "scale", Vec3::ONE);
        let selected = app.selected_node == Some(id);
        let name = (!worldcraft
            || (selected && app.worldcraft.quad_viewport)
            || (!selected && (app.worldcraft.all_object_labels || hovered == Some(id))))
        .then_some(node.name.as_str());
        if matches!(
            app.view_mode_3d,
            ViewMode3D::LitPbrAgx | ViewMode3D::TesseraVisBuf | ViewMode3D::TesseraVisBufGpuDriven
        ) && (!selected
            || app.play_in_editor_running
            || crate::worldcraft::persona_sandbox::is_person(node))
        {
            if let Some(name) = name
                && let Some(label) = app
                    .camera_3d
                    .project(pos + Vec3::Y * (scale.y * 0.56), rect)
            {
                painter.text(
                    label,
                    Align2::CENTER_BOTTOM,
                    name,
                    FontId::proportional(12.0),
                    Color32::WHITE,
                );
            }
            continue;
        }
        draw_node_box(
            &painter,
            &app.camera_3d,
            rect,
            pos,
            scale,
            name,
            selected,
            app.view_mode_3d,
            &node.class_name,
        );
    }

    if app.view_mode_3d == ViewMode3D::FoliageLods || app.worldcraft.lenses.foliage_lods {
        draw_foliage_lod_lens(
            &painter,
            &app.camera_3d,
            rect,
            &app.session.tree.active_scene,
        );
    }
    if app.view_mode_3d == ViewMode3D::WindVectors || app.worldcraft.lenses.wind_vectors {
        draw_wind_curl_lens(
            &painter,
            &app.camera_3d,
            rect,
            &app.session.tree.active_scene,
            app.session.tree.tick_count,
        );
    }
    if app.view_mode_3d == ViewMode3D::Overdraw || app.worldcraft.lenses.overdraw {
        draw_omm_overdraw_lens(
            &painter,
            &app.camera_3d,
            rect,
            &app.session.tree.active_scene,
        );
    }

    let gizmo_drag_consumed = road_active
        || brush_active
        || crate::godot_gizmos::draw_viewport_3d_overlays(app, &painter, rect, &response);

    if !gizmo_drag_consumed
        && let Some(selected_id) = app.selected_node
        && (!worldcraft || app.worldcraft.receiver_source.is_none())
        && app.gizmo_mode != GizmoMode::Select
        && let Some(node) = app.session.tree.active_scene.nodes.get(&selected_id)
        && node.class_name != foreplay_ir::road::ROAD_CLASS
        && (!worldcraft || visible_3d(node))
    {
        let node = node.clone();
        handle_gizmo_interaction(app, rect, &response, &painter, selected_id, &node);
    }
    if show_axes {
        draw_orientation_gizmo(&painter, gizmo_bounds, &mut app.camera_3d, &response);
    }
    if !worldcraft || app.worldcraft.viewport_stats {
        let mut bounds = canvas;
        if worldcraft {
            bounds.min.y += 52.0;
        }
        draw_hud_overlay(&painter, bounds, app);
    }
    if !app.worldcraft.character_studio_lighting || app.worldcraft.viewport_stats {
        draw_rays_house_status_bar(&painter, canvas, app);
    }
}

fn visible_3d(node: &foreplay_ir::IrNode) -> bool {
    !matches!(node.properties.get("visible"), Some(IrValue::Bool(false)))
        && !matches!(node.properties.get("position"), Some(IrValue::Vec2(_)))
}

/// Use the displayed Persona geometry for a deliberate click. Hover and other
/// scene nodes use the inexpensive proxy boxes.
fn pick_scene_node(
    app: &ForeplayEditorApp,
    rect: Rect,
    mouse: Pos2,
    select: bool,
) -> Option<NodeId> {
    let cam = app.camera_3d;
    let xy = (mouse - rect.center()) * (2.0 * (cam.fov_y * 0.5).tan() / rect.height().max(1.0));
    let direction = cam.forward() + cam.right() * xy.x - cam.up() * xy.y;
    let eye = cam.eye();
    app.session
        .tree
        .active_scene
        .nodes
        .iter()
        .filter(|(_, node)| {
            visible_3d(node)
                && node.class_name != foreplay_ir::road::ROAD_CLASS
                && node.class_name != foreplay_ir::terrain_recipe::TERRAIN_RECIPE_CLASS
                && !super::rock_forge::is_terrain_source(app, node)
        })
        .filter_map(|(&id, node)| {
            let position = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
            let scale = get_vec3_prop(node, "scale").unwrap_or(Vec3::ONE);
            let near = if select && crate::worldcraft::persona_sandbox::is_person(node) {
                let transform = bevy_math::Mat4::from_scale_rotation_translation(
                    scale,
                    node_model_rotation(node),
                    position,
                );
                let items = app.persona_sandbox.draw_textured_items(
                    node,
                    app.active_scene_index,
                    crate::worldcraft::persona_sandbox::active_scene_file(app),
                    transform,
                );
                items
                    .iter()
                    .filter_map(|(item, _)| pick_persona_mesh(item, eye, direction))
                    .min_by(f32::total_cmp)?
            } else {
                pick_proxy_box(
                    eye - position,
                    direction,
                    (scale * 0.5).max(Vec3::splat(0.1)),
                )?
            };
            Some((near, id))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
        .map(|(_, id)| id)
}

fn pick_proxy_box(origin: Vec3, direction: Vec3, half: Vec3) -> Option<f32> {
    let mut near: f32 = 0.15;
    let mut far = f32::INFINITY;
    for axis in 0..3 {
        if direction[axis].abs() < 1e-6 {
            if origin[axis].abs() > half[axis] {
                return None;
            }
            continue;
        }
        let a = (-half[axis] - origin[axis]) / direction[axis];
        let b = (half[axis] - origin[axis]) / direction[axis];
        near = near.max(a.min(b));
        far = far.min(a.max(b));
        if far < near {
            return None;
        }
    }
    Some(near)
}

fn pick_persona_mesh(
    item: &foreplay_render::HardwareDrawItem3D,
    eye: Vec3,
    direction: Vec3,
) -> Option<f32> {
    use foreplay_polyamour::{Ray3D, ray_triangle_intersect};

    let determinant = item.model_matrix.determinant();
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let inverse = item.model_matrix.inverse();
    // Leave the transformed direction unnormalized so the hit parameter
    // stays comparable with intersections in scene coordinates.
    let ray = Ray3D {
        origin: inverse.transform_point3(eye),
        direction: inverse.transform_vector3(direction),
    };
    item.indices
        .chunks_exact(3)
        .filter_map(|indices| {
            let vertex = |index| {
                item.vertices
                    .get(index as usize)
                    .map(|v| Vec3::from_array(v.position))
            };
            let hit = ray_triangle_intersect(
                ray,
                vertex(indices[0])?,
                vertex(indices[1])?,
                vertex(indices[2])?,
            )?;
            (hit >= 0.15).then_some(hit)
        })
        .min_by(f32::total_cmp)
}

fn draw_ground_grid(painter: &egui::Painter, camera: &crate::camera::Camera3D, rect: Rect) {
    let grid_size = 14.0;
    let step = 2.0;
    let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(60, 68, 80, 100));

    let mut x = -grid_size;
    while x <= grid_size {
        let p1 = Vec3::new(x, 0.0, -grid_size);
        let p2 = Vec3::new(x, 0.0, grid_size);
        if let (Some(s1), Some(s2)) = (camera.project(p1, rect), camera.project(p2, rect)) {
            painter.line_segment([s1, s2], stroke);
        }
        x += step;
    }

    let mut z = -grid_size;
    while z <= grid_size {
        let p1 = Vec3::new(-grid_size, 0.0, z);
        let p2 = Vec3::new(grid_size, 0.0, z);
        if let (Some(s1), Some(s2)) = (camera.project(p1, rect), camera.project(p2, rect)) {
            painter.line_segment([s1, s2], stroke);
        }
        z += step;
    }
}

fn draw_origin_axes(painter: &egui::Painter, camera: &crate::camera::Camera3D, rect: Rect) {
    let origin = Vec3::ZERO;
    let Some(o_2d) = camera.project(origin, rect) else {
        return;
    };

    let len = 2.0;
    let x_pt = camera.project(Vec3::new(len, 0.0, 0.0), rect);
    let y_pt = camera.project(Vec3::new(0.0, len, 0.0), rect);
    let z_pt = camera.project(Vec3::new(0.0, 0.0, len), rect);

    if let Some(x_2d) = x_pt {
        painter.line_segment([o_2d, x_2d], Stroke::new(2.0, COLOR_AXIS_X));
        painter.text(
            x_2d,
            Align2::LEFT_CENTER,
            "X",
            FontId::proportional(11.0),
            COLOR_AXIS_X,
        );
    }
    if let Some(y_2d) = y_pt {
        painter.line_segment([o_2d, y_2d], Stroke::new(2.0, COLOR_AXIS_Y));
        painter.text(
            y_2d,
            Align2::CENTER_BOTTOM,
            "Y",
            FontId::proportional(11.0),
            COLOR_AXIS_Y,
        );
    }
    if let Some(z_2d) = z_pt {
        painter.line_segment([o_2d, z_2d], Stroke::new(2.0, COLOR_AXIS_Z));
        painter.text(
            z_2d,
            Align2::LEFT_CENTER,
            "Z",
            FontId::proportional(11.0),
            COLOR_AXIS_Z,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_node_box(
    painter: &egui::Painter,
    camera: &crate::camera::Camera3D,
    rect: Rect,
    pos: Vec3,
    scale: Vec3,
    name: Option<&str>,
    is_selected: bool,
    view_mode: ViewMode3D,
    class_name: &str,
) {
    let hx = (scale.x * 0.5).max(0.1);
    let hy = (scale.y * 0.5).max(0.1);
    let hz = (scale.z * 0.5).max(0.1);

    // 8 box vertices
    let v = [
        pos + Vec3::new(-hx, -hy, -hz), // 0: ---
        pos + Vec3::new(hx, -hy, -hz),  // 1: +--
        pos + Vec3::new(hx, hy, -hz),   // 2: ++-
        pos + Vec3::new(-hx, hy, -hz),  // 3: -+-
        pos + Vec3::new(-hx, -hy, hz),  // 4: --+
        pos + Vec3::new(hx, -hy, hz),   // 5: +-+
        pos + Vec3::new(hx, hy, hz),    // 6: +++
        pos + Vec3::new(-hx, hy, hz),   // 7: -++
    ];

    let mut screen_pts = [None; 8];
    for i in 0..8 {
        screen_pts[i] = camera.project(v[i], rect);
    }

    let stroke = match view_mode {
        ViewMode3D::Collision
            if class_name.contains("Body") || class_name.contains("Collision") =>
        {
            Stroke::new(2.0, Color32::from_rgb(0x4e, 0xc9, 0xb0))
        }
        ViewMode3D::Overdraw => {
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 120, 60, 160))
        }
        _ if is_selected => Stroke::new(2.2, COLOR_WARN_YELLOW),
        _ => Stroke::new(1.0, Color32::from_rgb(100, 150, 190)),
    };

    // 12 edges
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0), // back face
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4), // front face
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7), // connecting
    ];

    for (a, b) in edges {
        if let (Some(pa), Some(pb)) = (screen_pts[a], screen_pts[b]) {
            painter.line_segment([pa, pb], stroke);
        }
    }

    // Name tag above the box
    if let Some(name) = name
        && let Some(top_center_2d) = camera.project(pos + Vec3::new(0.0, hy + 0.3, 0.0), rect)
    {
        let tag_color = if is_selected {
            COLOR_WARN_YELLOW
        } else {
            COLOR_TEXT_NORMAL
        };
        painter.text(
            top_center_2d,
            Align2::CENTER_BOTTOM,
            name,
            FontId::proportional(12.0),
            tag_color,
        );
    }
}

fn handle_gizmo_interaction(
    app: &mut ForeplayEditorApp,
    rect: Rect,
    response: &egui::Response,
    painter: &egui::Painter,
    node_id: NodeId,
    node: &foreplay_ir::IrNode,
) {
    let pos = effective_vec3_prop(app, node, "position", Vec3::ZERO);

    let Some(origin_2d) = app.camera_3d.project(pos, rect) else {
        if !response.dragged_by(PointerButton::Primary) {
            finish_gizmo_drag(app);
        }
        return;
    };

    let axis_len = 2.4;
    let x_pt = app.camera_3d.project(pos + Vec3::X * axis_len, rect);
    let y_pt = app.camera_3d.project(pos + Vec3::Y * axis_len, rect);
    let z_pt = app.camera_3d.project(pos + Vec3::Z * axis_len, rect);

    let is_translating = app.gizmo_mode == GizmoMode::Translate;
    let is_scaling = app.gizmo_mode == GizmoMode::Scale;
    let is_rotating = app.gizmo_mode == GizmoMode::Rotate;
    let active_axis = app
        .gizmo_drag
        .as_ref()
        .filter(|d| d.node_id == node_id)
        .map(|d| d.axis)
        .unwrap_or(GizmoAxis::None);

    if is_rotating {
        // Draw 3 orthogonal rotation rings
        draw_rotation_ring(
            painter,
            &app.camera_3d,
            rect,
            pos,
            axis_len,
            GizmoAxis::X,
            if active_axis == GizmoAxis::X {
                COLOR_WARN_YELLOW
            } else {
                COLOR_AXIS_X
            },
        );
        draw_rotation_ring(
            painter,
            &app.camera_3d,
            rect,
            pos,
            axis_len,
            GizmoAxis::Y,
            if active_axis == GizmoAxis::Y {
                COLOR_WARN_YELLOW
            } else {
                COLOR_AXIS_Y
            },
        );
        draw_rotation_ring(
            painter,
            &app.camera_3d,
            rect,
            pos,
            axis_len,
            GizmoAxis::Z,
            if active_axis == GizmoAxis::Z {
                COLOR_WARN_YELLOW
            } else {
                COLOR_AXIS_Z
            },
        );
    } else {
        // Draw translation/scale lines and handles
        if let Some(x_2d) = x_pt {
            let color = if active_axis == GizmoAxis::X {
                COLOR_WARN_YELLOW
            } else {
                COLOR_AXIS_X
            };
            painter.line_segment([origin_2d, x_2d], Stroke::new(3.0, color));
            if is_translating {
                painter.circle_filled(x_2d, 6.0, color);
            } else if is_scaling {
                painter.rect_filled(
                    Rect::from_center_size(x_2d, Vec2::splat(10.0)),
                    1.0,
                    color,
                );
            }
        }

        if let Some(y_2d) = y_pt {
            let color = if active_axis == GizmoAxis::Y {
                COLOR_WARN_YELLOW
            } else {
                COLOR_AXIS_Y
            };
            painter.line_segment([origin_2d, y_2d], Stroke::new(3.0, color));
            if is_translating {
                painter.circle_filled(y_2d, 6.0, color);
            } else if is_scaling {
                painter.rect_filled(
                    Rect::from_center_size(y_2d, Vec2::splat(10.0)),
                    1.0,
                    color,
                );
            }
        }

        if let Some(z_2d) = z_pt {
            let color = if active_axis == GizmoAxis::Z {
                COLOR_WARN_YELLOW
            } else {
                COLOR_AXIS_Z
            };
            painter.line_segment([origin_2d, z_2d], Stroke::new(3.0, color));
            if is_translating {
                painter.circle_filled(z_2d, 6.0, color);
            } else if is_scaling {
                painter.rect_filled(
                    Rect::from_center_size(z_2d, Vec2::splat(10.0)),
                    1.0,
                    color,
                );
            }
        }
    }

    // Lock axis + drag_start_value on drag start, preview during drag, and emit ONE
    // coalesced EditorCommand::SetProperty on drag release.
    let dragging = response.dragged_by(PointerButton::Primary);
    if dragging {
        let should_begin = app
            .gizmo_drag
            .as_ref()
            .is_none_or(|d| d.node_id != node_id || d.mode != app.gizmo_mode);
        if should_begin {
            let pointer_pos = response
                .interact_pointer_pos()
                .or_else(|| response.hover_pos())
                .unwrap_or(origin_2d);
            let chosen_axis = pick_nearest_gizmo_axis(pointer_pos, x_pt, y_pt, z_pt);
            begin_gizmo_drag(app, node_id, node, chosen_axis, pointer_pos);
        }

        let delta = response.drag_delta();
        if delta.length_sq() > 0.0 {
            update_gizmo_drag(app, delta);
        }
    } else if response.drag_stopped_by(PointerButton::Primary) || app.gizmo_drag.is_some() {
        finish_gizmo_drag(app);
    }
}

pub(crate) fn pick_nearest_gizmo_axis(
    pointer_pos: Pos2,
    x_pt: Option<Pos2>,
    y_pt: Option<Pos2>,
    z_pt: Option<Pos2>,
) -> GizmoAxis {
    let dist_x = x_pt.map_or(f32::MAX, |p| p.distance(pointer_pos));
    let dist_y = y_pt.map_or(f32::MAX, |p| p.distance(pointer_pos));
    let dist_z = z_pt.map_or(f32::MAX, |p| p.distance(pointer_pos));

    if dist_x <= dist_y && dist_x <= dist_z {
        GizmoAxis::X
    } else if dist_y <= dist_z {
        GizmoAxis::Y
    } else {
        GizmoAxis::Z
    }
}

pub(crate) fn begin_gizmo_drag(
    app: &mut ForeplayEditorApp,
    node_id: NodeId,
    node: &foreplay_ir::IrNode,
    axis: GizmoAxis,
    start_mouse_pos: Pos2,
) {
    let (prop_key, default_vec) = match app.gizmo_mode {
        GizmoMode::Translate => ("position", Vec3::ZERO),
        GizmoMode::Rotate => ("rotation", Vec3::ZERO),
        GizmoMode::Scale => ("scale", Vec3::ONE),
        GizmoMode::Select => return,
    };
    let original_property = node.properties.get(prop_key).cloned();
    let initial_value = match &original_property {
        Some(IrValue::Vec3(v)) => IrValue::Vec3(*v),
        Some(IrValue::Quat(q)) if app.gizmo_mode == GizmoMode::Rotate => IrValue::Quat(*q),
        _ => IrValue::Vec3(default_vec.to_array()),
    };
    app.gizmo_drag = Some(crate::camera::GizmoDragState {
        node_id,
        axis,
        mode: app.gizmo_mode,
        prop_key,
        start_mouse_pos,
        initial_value: initial_value.clone(),
        original_property,
        current_value: initial_value,
        accumulated_delta: Vec2::ZERO,
    });
}

pub(crate) fn update_gizmo_drag(app: &mut ForeplayEditorApp, delta: Vec2) {
    let snap_enabled = app.snap_enabled;
    let snap_translate = app.snap_step_translate;
    let snap_rotate_deg = app.snap_step_rotate_deg;
    let Some(drag) = app.gizmo_drag.as_mut() else {
        return;
    };
    drag.accumulated_delta += delta;
    let total = drag.accumulated_delta;

    match drag.mode {
        GizmoMode::Translate => {
            if let IrValue::Vec3(start) = drag.initial_value {
                let mut new_pos = Vec3::from_array(start);
                match drag.axis {
                    GizmoAxis::X => new_pos.x += total.x * 0.04,
                    GizmoAxis::Y => new_pos.y -= total.y * 0.04,
                    GizmoAxis::Z => new_pos.z += (total.x + total.y) * 0.04,
                    GizmoAxis::None => {}
                }
                if snap_enabled && snap_translate > 0.0 {
                    new_pos.x = (new_pos.x / snap_translate).round() * snap_translate;
                    new_pos.y = (new_pos.y / snap_translate).round() * snap_translate;
                    new_pos.z = (new_pos.z / snap_translate).round() * snap_translate;
                }
                drag.current_value = IrValue::Vec3(new_pos.to_array());
            }
        }
        GizmoMode::Rotate => {
            let angle_delta = (total.x - total.y) * 0.02;
            match drag.initial_value {
                IrValue::Vec3(start) => {
                    let mut new_rot = Vec3::from_array(start);
                    match drag.axis {
                        GizmoAxis::X => new_rot.x += angle_delta,
                        GizmoAxis::Y => new_rot.y += angle_delta,
                        GizmoAxis::Z => new_rot.z += angle_delta,
                        GizmoAxis::None => {}
                    }
                    if snap_enabled && snap_rotate_deg > 0.0 {
                        let snap_rad = snap_rotate_deg.to_radians();
                        new_rot.x = (new_rot.x / snap_rad).round() * snap_rad;
                        new_rot.y = (new_rot.y / snap_rad).round() * snap_rad;
                        new_rot.z = (new_rot.z / snap_rad).round() * snap_rad;
                    }
                    drag.current_value = IrValue::Vec3(new_rot.to_array());
                }
                IrValue::Quat(start) => {
                    let base = bevy_math::Quat::from_array(start).normalize();
                    let snapped = if snap_enabled && snap_rotate_deg > 0.0 {
                        let snap_rad = snap_rotate_deg.to_radians();
                        (angle_delta / snap_rad).round() * snap_rad
                    } else {
                        angle_delta
                    };
                    let axis_vec = match drag.axis {
                        GizmoAxis::X => Vec3::X,
                        GizmoAxis::Y => Vec3::Y,
                        GizmoAxis::Z => Vec3::Z,
                        GizmoAxis::None => Vec3::Y,
                    };
                    let updated = (bevy_math::Quat::from_axis_angle(axis_vec, snapped) * base)
                        .normalize();
                    drag.current_value = IrValue::Quat(updated.to_array());
                }
                _ => {}
            }
        }
        GizmoMode::Scale => {
            if let IrValue::Vec3(start) = drag.initial_value {
                let mut new_scale = Vec3::from_array(start);
                let step = (total.x - total.y) * 0.035;
                match drag.axis {
                    GizmoAxis::X => new_scale.x = (new_scale.x + step).max(0.1),
                    GizmoAxis::Y => new_scale.y = (new_scale.y + step).max(0.1),
                    GizmoAxis::Z => new_scale.z = (new_scale.z + step).max(0.1),
                    GizmoAxis::None => {}
                }
                drag.current_value = IrValue::Vec3(new_scale.to_array());
            }
        }
        GizmoMode::Select => {}
    }
}

pub(crate) fn finish_gizmo_drag(app: &mut ForeplayEditorApp) -> bool {
    let Some(drag) = app.gizmo_drag.take() else {
        return false;
    };
    if drag.current_value == drag.initial_value {
        return false;
    }
    app.execute_command(EditorCommand::SetProperty {
        node_id: drag.node_id,
        key: drag.prop_key.into(),
        old_value: drag.original_property,
        new_value: Some(drag.current_value),
    });
    true
}

fn effective_vec3_prop(
    app: &ForeplayEditorApp,
    node: &foreplay_ir::IrNode,
    key: &str,
    default: Vec3,
) -> Vec3 {
    if let Some(drag) = &app.gizmo_drag
        && drag.node_id == node.id
        && drag.prop_key == key
        && let IrValue::Vec3(v) = drag.current_value
    {
        return Vec3::from_array(v);
    }
    get_vec3_prop(node, key).unwrap_or(default)
}

fn effective_node_rotation(app: &ForeplayEditorApp, node: &foreplay_ir::IrNode) -> bevy_math::Quat {
    if let Some(drag) = &app.gizmo_drag
        && drag.node_id == node.id
        && drag.prop_key == "rotation"
    {
        match drag.current_value {
            IrValue::Quat(value) => {
                let rotation = bevy_math::Quat::from_array(value);
                if rotation.is_finite() && rotation.length_squared() > 1e-8 {
                    return rotation.normalize();
                }
            }
            IrValue::Vec3([x, y, z]) if x.is_finite() && y.is_finite() && z.is_finite() => {
                return bevy_math::Quat::from_euler(bevy_math::EulerRot::XYZ, x, y, z);
            }
            _ => {}
        }
    }
    node_model_rotation(node)
}

fn draw_rotation_ring(
    painter: &egui::Painter,
    camera: &crate::camera::Camera3D,
    rect: Rect,
    center: Vec3,
    radius: f32,
    axis: GizmoAxis,
    color: Color32,
) {
    let segments = 24;
    let step = std::f32::consts::TAU / segments as f32;
    let mut prev_pt: Option<Pos2> = None;

    for i in 0..=segments {
        let angle = i as f32 * step;
        let pt = match axis {
            GizmoAxis::X => center + Vec3::new(0.0, angle.cos() * radius, angle.sin() * radius),
            GizmoAxis::Y => center + Vec3::new(angle.cos() * radius, 0.0, angle.sin() * radius),
            GizmoAxis::Z => center + Vec3::new(angle.cos() * radius, angle.sin() * radius, 0.0),
            GizmoAxis::None => center,
        };

        if let Some(screen_pt) = camera.project(pt, rect) {
            if let Some(prev) = prev_pt {
                painter.line_segment([prev, screen_pt], Stroke::new(2.5, color));
            }
            prev_pt = Some(screen_pt);
        } else {
            prev_pt = None;
        }
    }
}

fn orientation_rect(rect: Rect) -> Rect {
    Rect::from_min_size(
        Pos2::new(rect.max.x - 94.0, rect.min.y + 14.0),
        Vec2::splat(80.0),
    )
}

fn draw_orientation_gizmo(
    painter: &egui::Painter,
    rect: Rect,
    camera: &mut crate::camera::Camera3D,
    response: &egui::Response,
) {
    let gizmo_rect = orientation_rect(rect);
    painter.rect_filled(
        gizmo_rect,
        6.0,
        Color32::from_rgba_unmultiplied(22, 25, 32, 210),
    );
    painter.rect_stroke(
        gizmo_rect,
        6.0,
        Stroke::new(1.0, COLOR_BORDER),
        egui::StrokeKind::Inside,
    );

    let center = gizmo_rect.center();
    let arm_len = 26.0;

    let cam_fwd = camera.forward();
    let cam_right = camera.right();
    let cam_up = camera.up();

    let axes = [
        (Vec3::X, "X", COLOR_AXIS_X, 0.0, 0.0),
        (
            -Vec3::X,
            "-X",
            Color32::from_rgb(180, 70, 70),
            std::f32::consts::PI,
            0.0,
        ),
        (Vec3::Y, "Y", COLOR_AXIS_Y, 0.0, 1.45),
        (-Vec3::Y, "-Y", Color32::from_rgb(70, 180, 70), 0.0, -1.45),
        (Vec3::Z, "Z", COLOR_AXIS_Z, std::f32::consts::FRAC_PI_2, 0.0),
        (
            -Vec3::Z,
            "-Z",
            Color32::from_rgb(70, 70, 180),
            -std::f32::consts::FRAC_PI_2,
            0.0,
        ),
    ];

    let mouse_pos = response.hover_pos();
    let clicked = response.clicked_by(PointerButton::Primary);

    for (dir, label, color, yaw, pitch) in axes {
        let sx = dir.dot(cam_right) * arm_len;
        let sy = -dir.dot(cam_up) * arm_len;
        let depth = dir.dot(cam_fwd);

        let pt = center + Vec2::new(sx, sy);
        let alpha = if depth > 0.0 { 255 } else { 120 };
        let draw_color = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha);

        painter.line_segment([center, pt], Stroke::new(2.0, draw_color));
        let handle_rect = Rect::from_center_size(pt, Vec2::splat(14.0));
        painter.circle_filled(pt, 6.0, draw_color);

        if let Some(mp) = mouse_pos
            && handle_rect.contains(mp)
            && clicked
        {
            camera.align_cardinal(yaw, pitch);
        }

        if depth >= -0.2 {
            painter.text(
                pt,
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(9.0),
                Color32::WHITE,
            );
        }
    }
}

fn draw_hud_overlay(painter: &egui::Painter, rect: Rect, app: &ForeplayEditorApp) {
    let hud_rect = Rect::from_min_size(rect.min + Vec2::new(12.0, 12.0), Vec2::new(280.0, 116.0));
    painter.rect_filled(
        hud_rect,
        4.0,
        Color32::from_rgba_unmultiplied(26, 29, 36, 220),
    );
    painter.rect_stroke(
        hud_rect,
        4.0,
        Stroke::new(1.0, COLOR_BORDER),
        egui::StrokeKind::Inside,
    );

    let entity_count = app.session.tree.ir_to_entity.len();
    let tick_count = app.session.tree.tick_count;
    let pie_status = if app.play_in_editor_running {
        if app.play_in_editor_paused {
            "[PAUSED]"
        } else {
            "[PLAYING]"
        }
    } else {
        "[STOPPED]"
    };

    let text_x = hud_rect.min.x + 8.0;
    let mut text_y = hud_rect.min.y + 8.0;

    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("Foreplay 3D Viewport | FPS: {:.1}", app.fps),
        FontId::proportional(12.0),
        COLOR_ACCENT_BLUE,
    );
    text_y += 18.0;

    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("Entities: {entity_count} | World Ticks: {tick_count}"),
        FontId::proportional(11.0),
        COLOR_TEXT_NORMAL,
    );
    text_y += 16.0;

    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("Workspace: {:?} | PIE: {pie_status}", app.active_workspace),
        FontId::proportional(11.0),
        if app.play_in_editor_running {
            COLOR_SUCCESS_GREEN
        } else {
            COLOR_TEXT_MUTED
        },
    );
    text_y += 16.0;

    let snap_str = if app.snap_enabled { "ON" } else { "OFF" };
    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!(
            "Mode: {:?} | Snap: {snap_str} | View: {:?}",
            app.gizmo_mode, app.view_mode_3d
        ),
        FontId::proportional(10.0),
        COLOR_WARN_YELLOW,
    );
    text_y += 16.0;

    let adapter_summary = app.adapter_summary();
    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        format!("GPU: {adapter_summary}"),
        FontId::proportional(9.5),
        COLOR_TEXT_MUTED,
    );
    text_y += 14.0;

    let bridge_status = if app.is_zero_copy_viewport_active() {
        "ZeroCopyBridge: Hardware wgpu RGBA8 ✓"
    } else {
        "ZeroCopyBridge: Painter Fallback"
    };
    painter.text(
        Pos2::new(text_x, text_y),
        Align2::LEFT_TOP,
        bridge_status,
        FontId::proportional(9.0),
        COLOR_SUCCESS_GREEN,
    );
}

fn draw_rays_house_status_bar(painter: &egui::Painter, rect: Rect, app: &ForeplayEditorApp) {
    let (tier, configured_backend, used_backend, shadow_ms, gi_ms, denoiser_ms, vram_bytes, hw_gpu) =
        with_resident_viewport_state(painter.ctx(), app.render_device.as_ref(), |st| {
            (
                st.rays_tier,
                st.ray_backend,
                st.rt_backend_used,
                st.rt_shadow_pass_ms,
                st.rt_gi_pass_ms,
                st.denoiser_ms,
                st.rt_vram_bytes,
                st.used_hardware_gpu,
            )
        });

    let bar_h = 22.0;
    let bar_rect = Rect::from_min_max(
        Pos2::new(rect.min.x + 8.0, (rect.max.y - bar_h - 8.0).max(rect.min.y)),
        Pos2::new(
            (rect.max.x - 8.0).max(rect.min.x + 120.0),
            (rect.max.y - 8.0).max(rect.min.y + bar_h),
        ),
    );
    painter.rect_filled(
        bar_rect,
        4.0,
        Color32::from_rgba_unmultiplied(16, 19, 25, 224),
    );
    painter.rect_stroke(
        bar_rect,
        4.0,
        Stroke::new(1.0, COLOR_BORDER),
        egui::StrokeKind::Inside,
    );

    let backend_label = match used_backend.unwrap_or(configured_backend) {
        RayBackendKind::WgpuRayQuery => "WgpuRayQuery",
        RayBackendKind::ComputeCwbvh8 => "ComputeCwbvh8",
        RayBackendKind::SexOsSatin => "SexOsSatin",
    };
    let vram_mib = (vram_bytes as f64) / (1024.0 * 1024.0);
    let mode_tag = if app.view_mode_3d == ViewMode3D::LitPbrAgx {
        if hw_gpu { "Unified-GPU" } else { "Unified-SW" }
    } else if app.view_mode_3d == ViewMode3D::TesseraVisBuf {
        "Tessera-VisBuf"
    } else if app.view_mode_3d == ViewMode3D::TesseraVisBufGpuDriven {
        "Tessera-VisBuf-GPU-driven"
    } else {
        "Standby"
    };
    let status_text = format!(
        "Rays House [{}] ({mode_tag} · {backend_label}) | rt_shadow: {shadow_ms:.2} ms | rt_gi: {gi_ms:.2} ms | denoiser: {denoiser_ms:.2} ms | rt_vram: {vram_mib:.2} MiB ({vram_bytes} B)",
        tier.short_label(),
    );
    let color = if tier == RaysHouseTier::OffForwardPlus {
        COLOR_TEXT_MUTED
    } else if hw_gpu {
        COLOR_SUCCESS_GREEN
    } else {
        COLOR_WARN_YELLOW
    };
    painter.text(
        Pos2::new(bar_rect.min.x + 8.0, bar_rect.center().y),
        Align2::LEFT_CENTER,
        status_text,
        FontId::proportional(10.0),
        color,
    );
}

/// Resolves a scene node's actual evaluated [`foreplay_polyamour::TriangulatedMesh`]
/// from its persisted Polyamour sculpt/COW mesh, `SopDag`, `GeoDetail`, `PackedGeoPayload`,
/// `RockForge`, `Arbor`, or `polyamour_primitive` handle (returning `None` only when the
/// node has no specialized geometry handle and should use its box proxy).
pub fn resolve_node_tri_mesh(
    app: &ForeplayEditorApp,
    node: &foreplay_ir::IrNode,
) -> Option<foreplay_polyamour::TriangulatedMesh> {
    if let Some(recipe) = app.world_forge_state.hornbeam.preview_recipe(node) {
        return super::hornbeam::triangulate(&recipe);
    }
    if node.class_name == foreplay_ir::terrain_recipe::TERRAIN_RECIPE_CLASS {
        return super::terrain_brush::preview_mesh(app, node)
            .or_else(|| app.rock_cave.preview_mesh(app, node.id))
            .or_else(|| app.rock_cave.committed_mesh(app, node))
            .or_else(|| super::rock_terrain::committed_mesh(node));
    }
    if super::rock_forge::is_rock(node) {
        let binding = foreplay_ir::rock_recipe::RockRecipeBinding::from_node(node).ok()?;
        return app
            .rock_authoring
            .committed_mesh(&binding.recipe)
            .ok()
            .map(|mesh| mesh.triangles.clone());
    }

    // Wave L G3w: the 1M displaced sphere is a real procedural scene primitive. It is resolved
    // here (before the `selected_node` Polyamour shortcut below) so it works whether the node is
    // selected or not, and it is regenerated from the persisted parameters on every scene sync.
    if let Some((stacks, slices, radius)) =
        crate::tessera_gpu_driven_view::tessera_gpu_driven_sphere_params_from_node(node)
    {
        return Some(
            crate::tessera_gpu_driven_view::tessera_gpu_driven_displaced_sphere_tri_mesh(
                stacks, slices, radius,
            ),
        );
    }

    // Wave N G3z: an authored GLB node stores only its path; the normal scene sync loads and
    // merges the triangle primitives into the same `TriangulatedMesh` contract used above.
    if let Some(path) = crate::tessera_authored_glb::tessera_authored_glb_node_path(node) {
        if let Ok((mesh, _stats)) =
            crate::tessera_authored_glb::tessera_authored_glb_tri_mesh(path)
        {
            return Some(mesh);
        }
    }

    if app.selected_node == Some(node.id) && node_uses_active_polyamour_override(node) {
        return Some(
            crate::tabs::polyamour_model::evaluate_active_polyamour_mesh(app)
                .mesh
                .triangulate(),
        );
    }

    if let Some(IrValue::String(json)) = node.properties.get("polyamour_sculpt_mesh_json")
        && let Ok(snap) =
            serde_json::from_str::<crate::tabs::polyamour_model::SculptMeshSnapshot>(json)
    {
        let mesh = snap.to_polymesh();
        if !mesh.positions.is_empty() && !mesh.faces.is_empty() {
            return Some(mesh.triangulate());
        }
    }

    if let Some(IrValue::String(json)) = node.properties.get("sop_dag_json")
        && let Ok(dag) = serde_json::from_str::<foreplay_polyamour::SopDag>(json)
        && let Ok(geo) = dag.cook(
            &mut foreplay_polyamour::SopCache::new(),
            &[],
            &foreplay_polyamour::WrangleEvalContext::default(),
        )
    {
        let tri = geo.to_triangulated_mesh();
        if !tri.positions.is_empty() && !tri.indices.is_empty() {
            return Some(tri);
        }
    }

    if let Some(IrValue::String(json)) = node.properties.get("polyamour_geo_detail_json")
        && let Ok(geo) = serde_json::from_str::<foreplay_polyamour::GeoDetail>(json)
    {
        let tri = geo.to_triangulated_mesh();
        if !tri.positions.is_empty() && !tri.indices.is_empty() {
            return Some(tri);
        }
    }

    if let Some(IrValue::String(json)) = node.properties.get("polyamour_packed_geo_json")
        && let Ok(packed) = serde_json::from_str::<foreplay_polyamour::PackedGeoPayload>(json)
        && let Some(geo) = packed.geo.as_deref()
    {
        let tri = geo.to_triangulated_mesh();
        if !tri.positions.is_empty() && !tri.indices.is_empty() {
            return Some(tri);
        }
    }

    if node.class_name == "PackedGeometry" || node.properties.contains_key("packed_geo_label") {
        let inner_geo = foreplay_polyamour::GeoDetail::from_polymesh(
            &foreplay_polyamour::primitive_ico_sphere(0.85, 1),
        );
        let label = match node.properties.get("packed_geo_label") {
            Some(IrValue::String(s)) => s.clone(),
            _ => node.name.clone(),
        };
        let mut container = foreplay_polyamour::GeoDetail::new();
        container.add_packed_primitive(foreplay_polyamour::PackedGeoPayload {
            kind: foreplay_polyamour::PackedGeoKind::Geometry,
            label,
            disk_path: None,
            fragment_id: 0,
            position: [0.0, 0.0, 0.0],
            orient: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            geo: Some(std::sync::Arc::new(inner_geo)),
        });
        if let Some(payload) = container.packed_payloads.first()
            && let Some(inner) = payload.geo.as_deref()
        {
            let tri = inner.to_triangulated_mesh();
            if !tri.positions.is_empty() && !tri.indices.is_empty() {
                return Some(tri);
            }
        }
    }

    if node.class_name == "ArborStandTree3D"
        || node.class_name == "GenesisEpochStand3D"
        || node.properties.contains_key("species")
        || node.properties.contains_key("flora_archetype")
    {
        let species_str = match node.properties.get("species") {
            Some(IrValue::String(s)) => s.to_lowercase(),
            _ => String::new(),
        };
        let archetype = if species_str.contains("pine") || species_str.contains("conifer") {
            foreplay_core::arbor::FloraArchetype::ConiferTree
        } else if species_str.contains("palm") {
            foreplay_core::arbor::FloraArchetype::PalmFrond
        } else if species_str.contains("shrub") {
            foreplay_core::arbor::FloraArchetype::ShrubMultiStem
        } else {
            foreplay_core::arbor::FloraArchetype::BroadleafTree
        };
        let mut genome = foreplay_core::arbor::FloraGenome::default();
        genome.archetype = archetype;
        let seed = match node.properties.get("seed") {
            Some(IrValue::I64(v)) => (*v).max(1) as u64,
            _ => u64::from(node.id.index).max(1),
        };
        let arbor_out = foreplay_core::arbor::ArborGenerator::generate(
            &genome,
            &foreplay_core::arbor::PlanetEnvelope::default(),
            0.85,
            None,
            seed,
        );
        let mut positions = Vec::with_capacity(
            arbor_out.bark_mesh.positions.len() + arbor_out.canopy_mesh.positions.len(),
        );
        let mut normals = Vec::with_capacity(positions.capacity());
        let mut uvs = Vec::with_capacity(positions.capacity());
        let mut indices = Vec::with_capacity(
            arbor_out.bark_mesh.indices.len() + arbor_out.canopy_mesh.indices.len(),
        );
        for ((p, n), uv) in arbor_out
            .bark_mesh
            .positions
            .iter()
            .zip(arbor_out.bark_mesh.normals.iter())
            .zip(arbor_out.bark_mesh.uvs.iter())
        {
            positions.push(Vec3::new(p[0], p[1], p[2]));
            normals.push(Vec3::new(n[0], n[1], n[2]));
            uvs.push(*uv);
        }
        indices.extend_from_slice(&arbor_out.bark_mesh.indices);
        let canopy_offset = positions.len() as u32;
        for ((p, n), uv) in arbor_out
            .canopy_mesh
            .positions
            .iter()
            .zip(arbor_out.canopy_mesh.normals.iter())
            .zip(arbor_out.canopy_mesh.uvs.iter())
        {
            positions.push(Vec3::new(p[0], p[1], p[2]));
            normals.push(Vec3::new(n[0], n[1], n[2]));
            uvs.push(*uv);
        }
        indices.extend(
            arbor_out
                .canopy_mesh
                .indices
                .iter()
                .map(|i| i + canopy_offset),
        );
        if !positions.is_empty() && !indices.is_empty() {
            return Some(foreplay_polyamour::TriangulatedMesh {
                positions,
                normals,
                uvs,
                indices,
                material_slots: Vec::new(),
            });
        }
    }

    if let Some(IrValue::String(prim)) = node.properties.get("polyamour_primitive") {
        let mesh = match prim.to_lowercase().as_str() {
            "sphere" | "uvsphere" => foreplay_polyamour::primitive_uv_sphere(1.0, 12, 8),
            "icosphere" => foreplay_polyamour::primitive_ico_sphere(1.0, 1),
            "cylinder" => foreplay_polyamour::primitive_cylinder(1.0, 2.0, 12),
            "cone" => foreplay_polyamour::primitive_cone(1.0, 2.0, 12),
            "torus" => foreplay_polyamour::primitive_torus(2.0, 0.5, 12, 8),
            "quarterpipe" => foreplay_polyamour::primitive_quarterpipe(2.0, 4.0, 6),
            "stairset" | "stairs" => foreplay_polyamour::primitive_stair_set(3.0, 2.0, 3.0, 4),
            "plane" => foreplay_polyamour::primitive_plane(4.0),
            "grid" => foreplay_polyamour::primitive_grid(10.0, 10.0, 4, 4),
            _ => foreplay_polyamour::primitive_cube(2.0),
        };
        return Some(mesh.triangulate());
    }

    None
}

/// Resolves a scene node into a real hardware-ready [`foreplay_render::HardwareDrawItem3D`],
/// converting resolved [`foreplay_polyamour::TriangulatedMesh`] buffers instead of emitting a
/// hardcoded unit cube when real `PolyMesh`, `GeoDetail`, `PackedGeometry`, `RockForge`, or
/// `Arbor` geometry exists.
pub fn resolve_node_hardware_draw_item(
    app: &ForeplayEditorApp,
    node: &foreplay_ir::IrNode,
) -> foreplay_render::HardwareDrawItem3D {
    let pos = effective_vec3_prop(app, node, "position", Vec3::ZERO);
    let scale = effective_vec3_prop(app, node, "scale", Vec3::ONE);
    let rock = rock_material_profile(node);
    let (color, roughness) = if let Some(rock) = rock {
        let [r, g, b] = rock.base_color;
        ([r, g, b, 1.0], rock.roughness)
    } else if let Some(IrValue::Color(c)) = node.properties.get("color") {
        ([c[0], c[1], c[2], c[3]], 0.35)
    } else {
        ([0.37, 0.51, 1.0, 1.0], 0.35)
    };
    let model_matrix = bevy_math::Mat4::from_scale_rotation_translation(
        scale,
        effective_node_rotation(app, node),
        pos,
    );
    if let Some(recipe) = app.world_forge_state.hornbeam.preview_recipe(node)
        && let Some(draw_item) = super::hornbeam::draw_item(
            &recipe,
            model_matrix,
            app.world_forge_state.hornbeam.preview_patch(node).as_ref(),
        )
    {
        return draw_item;
    }
    if let Ok(binding) = foreplay_ir::rock_recipe::RockRecipeBinding::from_node(node)
        && let Ok(mesh) = app.rock_authoring.committed_mesh(&binding.recipe)
    {
        let material =
            foreplay_render::rays_house::causal_matsynth::rock_material::RockMaterial::from_recipe(
                &binding.recipe,
            );
        let tri = &mesh.triangles;
        let mut roughness_sum = 0.0;
        let vertices = tri
            .positions
            .iter()
            .enumerate()
            .map(|(index, &position)| {
                let sample =
                    super::rock_forge::sample_material(&material, position, mesh.masks[index]);
                roughness_sum += sample.roughness;
                let [r, g, b] = sample.albedo;
                foreplay_render::HardwareVertex3D {
                    position: position.to_array(),
                    normal: tri.normals[index].to_array(),
                    uv: tri.uvs[index],
                    color: [r, g, b, 1.0],
                    ..Default::default()
                }
            })
            .collect::<Vec<_>>();
        let mut indices = tri.indices.clone();
        if scale.x.signum() * scale.y.signum() * scale.z.signum() < 0.0 {
            for triangle in indices.chunks_exact_mut(3) {
                triangle.swap(1, 2);
            }
        }
        return foreplay_render::HardwareDrawItem3D {
            roughness: roughness_sum / vertices.len() as f32,
            vertices,
            indices,
            model_matrix,
            albedo_color: [1.0; 4],
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: true,
        };
    }

    if let Some(tri) = resolve_node_tri_mesh(app, node)
        && !tri.positions.is_empty()
        && !tri.indices.is_empty()
    {
        let vertices = tri
            .positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let n = tri.normals.get(i).copied().unwrap_or(Vec3::Y);
                let uv = tri.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                foreplay_render::HardwareVertex3D {
                    position: [p.x, p.y, p.z],
                    normal: [n.x, n.y, n.z],
                    uv,
                    color,
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                }
            })
            .collect();
        return foreplay_render::HardwareDrawItem3D {
            vertices,
            indices: tri.indices,
            model_matrix,
            albedo_color: color,
            roughness,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: true,
        };
    }

    foreplay_render::HardwareDrawItem3D::new_cube(1.0, model_matrix, color, roughness, 0.0)
}

fn rock_material_profile(
    node: &foreplay_ir::IrNode,
) -> Option<foreplay_ir::rock_finish::RockMaterialProfile> {
    let binding = foreplay_ir::rock_recipe::RockRecipeBinding::from_node(node).ok()?;
    Some(foreplay_ir::rock_finish::RockMaterialProfile::from_recipe(
        &binding.recipe,
    ))
}

pub(crate) fn node_model_rotation(node: &foreplay_ir::IrNode) -> bevy_math::Quat {
    match node.properties.get("rotation") {
        Some(IrValue::Quat(value)) => {
            let rotation = bevy_math::Quat::from_array(*value);
            if rotation.is_finite() && rotation.length_squared() > 1e-8 {
                return rotation.normalize();
            }
        }
        Some(IrValue::Vec3([x, y, z])) if x.is_finite() && y.is_finite() && z.is_finite() => {
            return bevy_math::Quat::from_euler(bevy_math::EulerRot::XYZ, *x, *y, *z);
        }
        _ => {}
    }
    bevy_math::Quat::IDENTITY
}

fn get_vec3_prop(node: &foreplay_ir::IrNode, key: &str) -> Option<Vec3> {
    match node.properties.get(key) {
        Some(IrValue::Vec3(v)) => Some(Vec3::new(v[0], v[1], v[2])),
        _ => None,
    }
}

fn node_uses_active_polyamour_override(node: &foreplay_ir::IrNode) -> bool {
    node.properties.contains_key("polyamour_sculpt_mesh_json")
        || node.properties.contains_key("sop_dag_json")
        || node.properties.contains_key("polyamour_geo_detail_json")
        || node.properties.contains_key("polyamour_primitive")
        || node.properties.contains_key("polyamour_ops")
        || node.properties.contains_key("polyamour_polyops_v2")
}

fn selected_flora_tree(app: &ForeplayEditorApp) -> bool {
    app.selected_node
        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
        .is_some_and(|node| node.class_name == foreplay_ir::flora_recipe::FLORA_TREE_CLASS)
}

pub(crate) fn pbr_viewport_size(
    app: &ForeplayEditorApp,
    rect: Rect,
    pixels_per_point: f32,
) -> (u32, u32) {
    let selected_person = app
        .selected_node
        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
        .is_some_and(crate::worldcraft::persona_sandbox::is_person);
    let hardware = app
        .render_device
        .as_ref()
        .is_some_and(|device| device.is_hardware_accelerated());
    let (max_width, max_height, pixel_scale) = if selected_person && hardware {
        (1120.0, 720.0, pixels_per_point)
    } else if selected_flora_tree(app) {
        (864.0, 624.0, 1.0)
    } else {
        return (
            (rect.width().round() as u32).clamp(160, 480),
            (rect.height().round() as u32).clamp(100, 300),
        );
    };
    let scale = (max_width / rect.width().max(1.0))
        .min(max_height / rect.height().max(1.0))
        .min(pixel_scale);
    (
        ((rect.width() * scale).round() as u32).max(160),
        ((rect.height() * scale).round() as u32).max(100),
    )
}

fn draw_pbr_agx_viewport(app: &mut ForeplayEditorApp, painter: &egui::Painter, rect: Rect) {
    let forward = app.camera_3d.forward();
    let rot = bevy_math::Quat::from_rotation_arc(Vec3::NEG_Z, forward);
    let cam = foreplay_render::PerspectiveCamera3D {
        position: app.camera_3d.eye(),
        rotation: rot,
        fov_y_radians: app.camera_3d.fov_y,
        aspect_ratio: (rect.width() / rect.height().max(1.0)).clamp(0.1, 10.0),
        near: 0.1,
        far: 1000.0,
    };

    let ctx = painter.ctx().clone();
    let (pbr_w, pbr_h) = pbr_viewport_size(app, rect, ctx.pixels_per_point());

    let host = app.tessera_egui_wgpu_host.clone();
    let tex_id = with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
        if let Some(host) = host.as_ref()
            && let Some(native_id) =
                state.render_viewport_frame_zero_copy(app, host, cam, pbr_w, pbr_h)
        {
            return native_id;
        }
        let rgba = state.render_viewport_frame(app, cam, pbr_w, pbr_h);
        let color_img =
            egui::ColorImage::from_rgba_unmultiplied([pbr_w as usize, pbr_h as usize], rgba);
        let tex = match &mut state.cached_tex {
            Some(existing) if existing.size() == [pbr_w as usize, pbr_h as usize] => {
                existing.set(color_img, egui::TextureOptions::LINEAR);
                existing
            }
            slot => {
                let handle =
                    ctx.load_texture("viewport_pbr_agx", color_img, egui::TextureOptions::LINEAR);
                *slot = Some(handle);
                slot.as_ref().expect("viewport texture handle initialized")
            }
        };
        tex.id()
    });

    painter.image(
        tex_id,
        rect,
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
}

/// Wave D G3b: editor 3D viewport `ViewMode3D::TesseraVisBuf` view mode.
///
/// Draws the same scene `draw_items` the legacy `UnifiedSceneRenderer` receives through the
/// persistent `HardwareCompressedVisBufRenderer` (built once per scene/size), composited into a
/// `ZeroCopyViewportBridge` `Rgba8Unorm` target. The composed pixels are then uploaded to an
/// egui `TextureHandle` — the editor's existing presentation route (a CPU presentation copy,
/// labelled in the receipt; not the GPU zero-copy present).
///
/// Wave E G3c: the render target width is padded to a multiple of 64 for the visbuf GPU
/// texture copy. The projection now uses that padded target's aspect (`width / height`) and the
/// padded columns are cropped back out when the texture is painted (`uv`). Before this the camera
/// aspect stayed the unpadded `480 / 300 = 1.6` while the frame and the legacy control were
/// `512 x 300 = 1.7067`, giving the false mask IoU 0.9314 (the mesh/raster path never differed).
///
/// When a host has registered the bridge texture view with an egui-wgpu renderer that shares the
/// editor's wgpu device (`Viewport3dResidentState::tessera_native_present_tex`), the view paints
/// that native texture id directly: no RGBA copy to the CPU and no egui `TextureHandle` upload.
fn draw_tessera_visbuf_viewport(app: &mut ForeplayEditorApp, painter: &egui::Painter, rect: Rect) {
    let ctx = painter.ctx().clone();
    let (raw_w, raw_h) = pbr_viewport_size(app, rect, ctx.pixels_per_point());
    let raw_w = raw_w.max(1);
    let raw_h = raw_h.max(1);
    // HardwareCompressedVisBufRenderer requires width * 4 % 256 == 0 (width multiple of 64).
    let width = raw_w.max(64).div_ceil(64) * 64;
    let height = raw_h;
    // Padded columns are cropped out on present (centred), so the on-screen framing is the same
    // as the unpadded rect had. Only the projection aspect changes to match the padded target.
    let pad_x = width.saturating_sub(raw_w) as f32;
    let uv = Rect::from_min_max(
        Pos2::new(0.5 * pad_x / width as f32, 0.0),
        Pos2::new(1.0 - 0.5 * pad_x / width as f32, 1.0),
    );
    let forward = app.camera_3d.forward();
    let rot = bevy_math::Quat::from_rotation_arc(Vec3::NEG_Z, forward);
    let cam = foreplay_render::PerspectiveCamera3D {
        position: app.camera_3d.eye(),
        rotation: rot,
        fov_y_radians: app.camera_3d.fov_y,
        aspect_ratio: width as f32 / height as f32,
        near: 0.1,
        far: 1000.0,
    };

    // Wave F G3g: the stock eframe host installs its egui-wgpu render state on the app when it
    // shares the editor's wgpu device (`install_tessera_egui_wgpu_host`). Cloning the state is
    // cheap (Arc handles) and avoids borrowing `app` through the resident-state closure.
    let host = app.tessera_egui_wgpu_host.clone();
    let tex_id = with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
        state.sync_scene_into_reusable_input(app);
        // Same-device zero-copy present path (including frame 0 and resize/rebuild): build or
        // reuse the persistent view and composite directly into its bridge texture with ZERO CPU
        // readback, then register (and retire any stale binding) on `host.renderer`.
        if let Some(host) = host.as_ref() {
            if crate::tessera_eframe_host::host_matches_render_device(
                host,
                app.render_device.as_ref(),
            ) {
                if !state.render_tessera_visbuf_frame_gpu_only(app, &cam, width, height) {
                    crate::tessera_eframe_host::ensure_native_present_registration(
                        state,
                        host,
                        app.render_device.as_ref(),
                    );
                    return None;
                }
                if crate::tessera_eframe_host::ensure_native_present_registration(
                    state,
                    host,
                    app.render_device.as_ref(),
                ) && let Some(native_id) = state.tessera_native_present_tex
                {
                    return Some(native_id);
                }
            } else {
                // Record the device mismatch without freeing foreign bindings, then fall back to
                // the CPU presentation copy below.
                crate::tessera_eframe_host::ensure_native_present_registration(
                    state,
                    host,
                    app.render_device.as_ref(),
                );
            }
        }
        // Wave E G3c manual zero-copy hook (no host installed, e.g. a capture harness registered
        // `composite_texture()` externally and wrote `tessera_native_present_tex`). Only take it
        // while the persistent view is current for this digest/size: a rebuild would drop the
        // texture the manual TextureId points at.
        let digest =
            crate::tessera_view::scene_digest(&state.frame_input.draw_items, width, height);
        let view_current = state.tessera_view.as_ref().is_some_and(|view| {
            view.width == width && view.height == height && view.scene_digest == digest
        });
        if view_current && host.is_none() {
            if let Some(native_id) = state.tessera_native_present_tex {
                if state.render_tessera_visbuf_frame_gpu_only(app, &cam, width, height)
                    && state.tessera_native_present_tex.is_some()
                {
                    return Some(native_id);
                }
            }
        }
        if !state.render_tessera_visbuf_frame(app, &cam, width, height) {
            return None;
        }
        let view = state.tessera_view.as_ref()?;
        let color_img = egui::ColorImage::from_rgba_unmultiplied(
            [view.width as usize, view.height as usize],
            &view.last_frame_rgba,
        );
        let tex = match &mut state.tessera_view_tex {
            Some(existing) if existing.size() == [view.width as usize, view.height as usize] => {
                existing.set(color_img, egui::TextureOptions::LINEAR);
                existing
            }
            slot => {
                let handle = ctx.load_texture(
                    "viewport_tessera_visbuf",
                    color_img,
                    egui::TextureOptions::LINEAR,
                );
                *slot = Some(handle);
                slot.as_ref()
                    .expect("tessera viewport texture handle initialized")
            }
        };
        Some(tex.id())
    });

    if let Some(tex_id) = tex_id {
        painter.image(tex_id, rect, uv, Color32::WHITE);
    } else {
        let error = with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
            state.tessera_view_error.clone()
        });
        if let Some(error) = error {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                format!("Tessera VisBuf unavailable: {error}"),
                FontId::proportional(12.0),
                Color32::from_rgb(255, 128, 128),
            );
        }
    }
}

/// Wave J G3s: editor 3D viewport `ViewMode3D::TesseraVisBufGpuDriven` view mode.
///
/// The same padding / aspect / centred-UV crop as the `TesseraVisBuf` view: the viewport target
/// width is padded to a multiple of 64 for the visbuf GPU copy and the projection uses the
/// padded target aspect. The persistent view is built from the viewport's actual draw items:
/// real cluster DAG → GPU hierarchy cull → GPU-produced visbuf work items → indirect raster →
/// shade → composite. When a same-device `egui_wgpu::RenderState` host is installed on the app,
/// every frame (including frame 0 and rebuilds) renders GPU-only into `ZeroCopyViewportBridge`
/// and presents its registered native `egui::TextureId` zero-copy; headless or mismatched hosts
/// fall back to the CPU presentation copy (`ColorImage` → egui `TextureHandle`).
fn draw_tessera_gpu_driven_viewport(app: &mut ForeplayEditorApp, painter: &egui::Painter, rect: Rect) {
    let ctx = painter.ctx().clone();
    let (raw_w, raw_h) = pbr_viewport_size(app, rect, ctx.pixels_per_point());
    let raw_w = raw_w.max(1);
    let raw_h = raw_h.max(1);
    let width = raw_w.max(64).div_ceil(64) * 64;
    let height = raw_h;
    let pad_x = width.saturating_sub(raw_w) as f32;
    let uv = Rect::from_min_max(
        Pos2::new(0.5 * pad_x / width as f32, 0.0),
        Pos2::new(1.0 - 0.5 * pad_x / width as f32, 1.0),
    );
    let forward = app.camera_3d.forward();
    let rot = bevy_math::Quat::from_rotation_arc(Vec3::NEG_Z, forward);
    let cam = foreplay_render::PerspectiveCamera3D {
        position: app.camera_3d.eye(),
        rotation: rot,
        fov_y_radians: app.camera_3d.fov_y,
        aspect_ratio: width as f32 / height as f32,
        near: 0.1,
        far: 1000.0,
    };
    let host = app.tessera_egui_wgpu_host.clone();
    let tex_id = with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
        state.sync_scene_into_reusable_input(app);
        // Same-device zero-copy present path (including frame 0 and resize/rebuild): build or
        // reuse the persistent GPU-driven view and composite directly into its bridge texture with
        // ZERO CPU readback, then register (and retire any stale binding) on `host.renderer`.
        if let Some(host) = host.as_ref() {
            if crate::tessera_eframe_host::host_matches_render_device(
                host,
                app.render_device.as_ref(),
            ) {
                if !state.render_tessera_gpu_driven_frame_gpu_only(app, &cam, width, height) {
                    crate::tessera_eframe_host::ensure_gpu_driven_native_present_registration(
                        state,
                        host,
                        app.render_device.as_ref(),
                    );
                    return None;
                }
                if crate::tessera_eframe_host::ensure_gpu_driven_native_present_registration(
                    state,
                    host,
                    app.render_device.as_ref(),
                ) && let Some(native_id) = state.tessera_gpu_driven_native_present_tex
                {
                    return Some(native_id);
                }
            } else {
                // Record the device mismatch without freeing foreign bindings, then fall back to
                // the CPU presentation copy below.
                crate::tessera_eframe_host::ensure_gpu_driven_native_present_registration(
                    state,
                    host,
                    app.render_device.as_ref(),
                );
            }
        }
        // Manual zero-copy hook when no host is installed (mirrors `draw_tessera_visbuf_viewport`).
        let digest = crate::tessera_gpu_driven_view::gpu_driven_scene_digest(
            &state.frame_input.draw_items,
            width,
            height,
        );
        let view_current = state.tessera_gpu_driven_view.as_ref().is_some_and(|view| {
            view.width == width && view.height == height && view.scene_digest == digest
        });
        if view_current && host.is_none() {
            if let Some(native_id) = state.tessera_gpu_driven_native_present_tex {
                if state.render_tessera_gpu_driven_frame_gpu_only(app, &cam, width, height)
                    && state.tessera_gpu_driven_native_present_tex.is_some()
                {
                    return Some(native_id);
                }
            }
        }
        if !state.render_tessera_gpu_driven_frame(app, &cam, width, height) {
            return None;
        }
        let view = state.tessera_gpu_driven_view.as_ref()?;
        let color_img = egui::ColorImage::from_rgba_unmultiplied(
            [view.width as usize, view.height as usize],
            &view.last_frame_rgba,
        );
        let tex = match &mut state.tessera_gpu_driven_view_tex {
            Some(existing) if existing.size() == [view.width as usize, view.height as usize] => {
                existing.set(color_img, egui::TextureOptions::LINEAR);
                existing
            }
            slot => {
                let handle = ctx.load_texture(
                    "viewport_tessera_visbuf_gpu_driven",
                    color_img,
                    egui::TextureOptions::LINEAR,
                );
                *slot = Some(handle);
                slot.as_ref()
                    .expect("tessera gpu-driven viewport texture handle initialized")
            }
        };
        Some(tex.id())
    });
    if let Some(tex_id) = tex_id {
        painter.image(tex_id, rect, uv, Color32::WHITE);
    } else {
        let error = with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
            state.tessera_gpu_driven_view_error.clone()
        });
        if let Some(error) = error {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                format!("Tessera GPU-driven VisBuf unavailable: {error}"),
                FontId::proportional(12.0),
                Color32::from_rgb(255, 128, 128),
            );
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FoliageLodTier {
    Lod0HermiteLoopBlinn,
    Lod1QemMeshlet,
    Lod2OctahedralImpostor,
    Splat3Dgs,
}

fn classify_foliage_lod(distance_m: f32) -> (FoliageLodTier, &'static str, Color32) {
    if distance_m < 18.0 {
        (
            FoliageLodTier::Lod0HermiteLoopBlinn,
            "LOD0",
            Color32::from_rgb(0x10, 0xb9, 0x81),
        )
    } else if distance_m < 48.0 {
        (
            FoliageLodTier::Lod1QemMeshlet,
            "LOD1",
            Color32::from_rgb(0x38, 0xbd, 0xf8),
        )
    } else if distance_m < 110.0 {
        (
            FoliageLodTier::Lod2OctahedralImpostor,
            "LOD2",
            Color32::from_rgb(0xf5, 0x9e, 0x0b),
        )
    } else {
        (
            FoliageLodTier::Splat3Dgs,
            "3DGS",
            Color32::from_rgb(0xec, 0x48, 0x99),
        )
    }
}

fn is_botanical_node(node: &foreplay_ir::IrNode) -> bool {
    node.class_name == foreplay_ir::flora_recipe::FLORA_TREE_CLASS
        || node.class_name.contains("Botanical")
        || node.class_name.contains("Arbor")
        || node.groups.iter().any(|g| {
            g.contains("botanical")
                || g.contains("foliage")
                || g.contains("arbor")
                || g.contains("forest")
        })
}

fn draw_foliage_lod_lens(
    painter: &egui::Painter,
    camera: &crate::camera::Camera3D,
    rect: Rect,
    scene: &foreplay_ir::IrScene,
) {
    let eye = camera.eye();
    let mut counts = [0u32; 4];
    for node in scene.nodes.values() {
        if !visible_3d(node) {
            continue;
        }
        let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
        let dist = eye.distance(pos);
        let (tier, label, color) = classify_foliage_lod(dist);
        match tier {
            FoliageLodTier::Lod0HermiteLoopBlinn => counts[0] += 1,
            FoliageLodTier::Lod1QemMeshlet => counts[1] += 1,
            FoliageLodTier::Lod2OctahedralImpostor => counts[2] += 1,
            FoliageLodTier::Splat3Dgs => counts[3] += 1,
        }
        if !is_botanical_node(node) && scene.nodes.len() > 16 {
            continue;
        }
        if let Some(screen) = camera.project(pos + Vec3::new(0.0, 1.4, 0.0), rect) {
            painter.circle_stroke(screen, 10.0, Stroke::new(1.8, color));
            painter.text(
                screen + Vec2::new(0.0, -13.0),
                Align2::CENTER_BOTTOM,
                format!("{label} ({dist:.0}m)"),
                FontId::proportional(10.0),
                color,
            );
        }
    }
    let badge_pos = Pos2::new(rect.right() - 12.0, rect.bottom() - 12.0);
    painter.text(
        badge_pos,
        Align2::RIGHT_BOTTOM,
        format!(
            "Foliage LODs | LOD0:{} LOD1:{} LOD2:{} 3DGS:{}",
            counts[0], counts[1], counts[2], counts[3]
        ),
        FontId::proportional(11.0),
        Color32::from_rgb(0x10, 0xb9, 0x81),
    );
}

fn draw_wind_curl_lens(
    painter: &egui::Painter,
    camera: &crate::camera::Camera3D,
    rect: Rect,
    scene: &foreplay_ir::IrScene,
    tick: u64,
) {
    let phase = (tick as f32) * 0.04;
    let center = camera.target;
    for ix in -2..=2 {
        for iz in -2..=2 {
            let p = Vec3::new(center.x + ix as f32 * 4.5, 1.5, center.z + iz as f32 * 4.5);
            let curl_x = 1.6 * (p.z * 0.18 + phase).cos() + 2.2;
            let curl_z = 1.4 * (p.x * 0.18 - phase * 0.7).sin() + 0.8;
            let curl_y = 0.25 * ((p.x + p.z) * 0.2 + phase).sin();
            let tip = p + Vec3::new(curl_x, curl_y, curl_z) * 0.65;
            if let (Some(a), Some(b)) = (camera.project(p, rect), camera.project(tip, rect)) {
                let speed = (curl_x * curl_x + curl_z * curl_z).sqrt();
                let color = if speed > 3.0 {
                    Color32::from_rgb(0x34, 0xd3, 0x99)
                } else {
                    Color32::from_rgb(0x38, 0xbd, 0xf8)
                };
                painter.arrow(a, b - a, Stroke::new(1.5, color));
            }
        }
    }
    for node in scene.nodes.values() {
        if !visible_3d(node) {
            continue;
        }
        if let Some(IrValue::Vec3(w)) = node.properties.get("wind_velocity") {
            let p = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO) + Vec3::Y * 2.0;
            let tip = p + Vec3::from_array(*w) * 0.5;
            if let (Some(a), Some(b)) = (camera.project(p, rect), camera.project(tip, rect)) {
                painter.arrow(
                    a,
                    b - a,
                    Stroke::new(2.0, Color32::from_rgb(0xfb, 0xbf, 0x24)),
                );
            }
        }
    }
    painter.text(
        Pos2::new(rect.right() - 12.0, rect.bottom() - 28.0),
        Align2::RIGHT_BOTTOM,
        "LBM Wind Curl Vector Field",
        FontId::proportional(11.0),
        Color32::from_rgb(0x38, 0xbd, 0xf8),
    );
}

fn draw_omm_overdraw_lens(
    painter: &egui::Painter,
    camera: &crate::camera::Camera3D,
    rect: Rect,
    scene: &foreplay_ir::IrScene,
) {
    let mut max_layers = 0u32;
    for node in scene.nodes.values() {
        if !visible_3d(node) {
            continue;
        }
        let pos = get_vec3_prop(node, "position").unwrap_or(Vec3::ZERO);
        let cards = match node.properties.get("leaf_card_count") {
            Some(IrValue::I64(c)) => (*c).max(0) as u32,
            _ => 0,
        };
        let layers = if cards > 0 {
            (cards / 64).clamp(1, 8)
        } else if is_botanical_node(node) {
            3
        } else {
            1
        };
        max_layers = max_layers.max(layers);
        if let Some(screen) = camera.project(pos, rect) {
            let heat = match layers {
                0..=1 => Color32::from_rgba_unmultiplied(40, 180, 220, 75),
                2..=3 => Color32::from_rgba_unmultiplied(245, 180, 40, 110),
                _ => Color32::from_rgba_unmultiplied(255, 70, 70, 145),
            };
            painter.circle_filled(screen, 12.0 + layers as f32 * 2.5, heat);
            painter.text(
                screen,
                Align2::CENTER_CENTER,
                format!("{}x", layers),
                FontId::proportional(10.0),
                Color32::WHITE,
            );
        }
    }
    painter.text(
        Pos2::new(rect.right() - 12.0, rect.bottom() - 44.0),
        Align2::RIGHT_BOTTOM,
        format!("Software-OMM Overdraw (peak {max_layers}x)"),
        FontId::proportional(11.0),
        Color32::from_rgb(0xff, 0x6b, 0x6b),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_personas_proxy_box_cannot_steal_a_click_from_a_visible_person() {
        use std::{
            borrow::Cow,
            time::{SystemTime, UNIX_EPOCH},
        };

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("foreplay-pick-person-{stamp}.glb"));
        let json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.15,-0.4,0],"max":[0.15,0.4,0]}]}"#;
        let vertices = [-0.15_f32, -0.4, 0.0, 0.15, -0.4, 0.0, 0.0, 0.4, 0.0];
        let glb = gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Borrowed(json),
            bin: Some(Cow::Owned(
                vertices.into_iter().flat_map(f32::to_le_bytes).collect(),
            )),
        };
        std::fs::write(&path, glb.to_vec().unwrap()).unwrap();

        let mut app = ForeplayEditorApp::new("Persona surface selection");
        let near = crate::worldcraft::persona_sandbox::add_person(&mut app, &path).unwrap();
        let far = crate::worldcraft::persona_sandbox::add_person(&mut app, &path).unwrap();
        for (id, position) in [(near, [0.0, 0.89, 0.7]), (far, [0.52, 0.89, 0.0])] {
            let old_value = app.session.tree.active_scene.nodes[&id]
                .properties
                .get("position")
                .cloned();
            app.execute_command(EditorCommand::SetProperty {
                node_id: id,
                key: "position".into(),
                old_value,
                new_value: Some(IrValue::Vec3(position)),
            });
        }
        app.camera_3d = crate::camera::Camera3D {
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.0,
            distance: 3.0,
            target: Vec3::new(0.0, 0.89, 0.0),
            ..crate::camera::Camera3D::default()
        };
        let canvas = Rect::from_min_size(Pos2::ZERO, egui::vec2(720.0, 480.0));
        let near_screen = app
            .camera_3d
            .project(Vec3::new(0.0, 0.89, 0.7), canvas)
            .unwrap();
        let far_screen = app
            .camera_3d
            .project(Vec3::new(0.52, 0.89, 0.0), canvas)
            .unwrap();
        assert_eq!(pick_scene_node(&app, canvas, far_screen, false), Some(near));
        assert_eq!(pick_scene_node(&app, canvas, far_screen, true), Some(far));
        assert_eq!(pick_scene_node(&app, canvas, near_screen, true), Some(near));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn foliage_wind_and_overdraw_lenses_render_headlessly() {
        let mut app = ForeplayEditorApp::new("ViewportLensesTest");
        app.populate_starter_scene();
        app.worldcraft.lenses.foliage_lods = true;
        app.worldcraft.lenses.wind_vectors = true;
        app.worldcraft.lenses.overdraw = true;

        for mode in [
            ViewMode3D::FoliageLods,
            ViewMode3D::WindVectors,
            ViewMode3D::Overdraw,
        ] {
            app.view_mode_3d = mode;
            let out = app.run_headless_frame([1280.0, 720.0]);
            assert!(!out.shapes.is_empty(), "mode {mode:?} should render shapes");
        }
    }

    #[test]
    fn viewport_3d_resolves_real_polymesh_geodetail_packed_rockforge_and_arbor_handles() {
        let mut app = ForeplayEditorApp::new("ViewportResolveRealMeshes");
        let root_id = app.session.tree.active_scene.nodes.keys().next().copied();
        let make_id = |app: &ForeplayEditorApp, offset: u32| foreplay_ir::NodeId {
            index: app
                .session
                .tree
                .active_scene
                .nodes
                .keys()
                .map(|id| id.index)
                .max()
                .unwrap_or(0)
                + offset,
            generation: std::num::NonZeroU32::MIN,
        };

        // 1. PolyMesh (UvSphere)
        let sphere_id = make_id(&app, 1);
        let mut sphere_node = foreplay_ir::IrNode {
            id: sphere_id,
            name: "SphereNode".into(),
            class_name: "MeshInstance3D".into(),
            parent: root_id,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        sphere_node.properties.insert(
            "polyamour_primitive".into(),
            IrValue::String("Sphere".into()),
        );
        app.execute_command(EditorCommand::InsertNode { node: sphere_node });

        // 2. GeoDetail
        let geo_id = make_id(&app, 1);
        let mut geo_node = foreplay_ir::IrNode {
            id: geo_id,
            name: "GeoNode".into(),
            class_name: "MeshInstance3D".into(),
            parent: root_id,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        let geo = foreplay_polyamour::GeoDetail::from_polymesh(
            &foreplay_polyamour::primitive_torus(2.0, 0.5, 10, 6),
        );
        geo_node.properties.insert(
            "polyamour_geo_detail_json".into(),
            IrValue::String(serde_json::to_string(&geo).unwrap()),
        );
        app.execute_command(EditorCommand::InsertNode { node: geo_node });

        // 3. PackedGeometry
        let packed_id = make_id(&app, 1);
        let mut packed_node = foreplay_ir::IrNode {
            id: packed_id,
            name: "PackedBoulder".into(),
            class_name: "PackedGeometry".into(),
            parent: root_id,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        packed_node.properties.insert(
            "packed_geo_label".into(),
            IrValue::String("GraniteCluster".into()),
        );
        app.execute_command(EditorCommand::InsertNode { node: packed_node });

        // 4. RockForge
        let rock_id = make_id(&app, 1);
        let mut rock_node = foreplay_ir::IrNode {
            id: rock_id,
            name: "BasaltColumn".into(),
            class_name: "RockForgeNode".into(),
            parent: root_id,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        rock_node.properties.insert(
            "rock_archetype".into(),
            IrValue::String("columnar_basalt".into()),
        );
        app.execute_command(EditorCommand::InsertNode { node: rock_node });

        // 5. Arbor
        let arbor_id = make_id(&app, 1);
        let mut arbor_node = foreplay_ir::IrNode {
            id: arbor_id,
            name: "OakStand".into(),
            class_name: "ArborStandTree3D".into(),
            parent: root_id,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        arbor_node
            .properties
            .insert("species".into(), IrValue::String("UrbanStreetOak".into()));
        app.execute_command(EditorCommand::InsertNode { node: arbor_node });

        for id in [sphere_id, geo_id, packed_id, rock_id, arbor_id] {
            let node = app.session.tree.active_scene.nodes.get(&id).unwrap();
            let item = resolve_node_hardware_draw_item(&app, node);
            assert!(
                item.vertices.len() > 24 && item.indices.len() > 36,
                "node '{}' must resolve real geometry instead of the 24v/36i unit cube (got {}v/{}i)",
                node.name,
                item.vertices.len(),
                item.indices.len()
            );
        }

        app.view_mode_3d = ViewMode3D::LitPbrAgx;
        let out = app.run_headless_frame([1280.0, 720.0]);
        assert!(!out.shapes.is_empty());
    }

    #[test]
    fn unified_scene_renderer_viewport_tiers_and_steady_state_reuse() {
        let mut app = ForeplayEditorApp::new("UnifiedViewportResidentTest");
        app.populate_starter_scene();
        app.view_mode_3d = ViewMode3D::LitPbrAgx;

        let cam =
            foreplay_render::PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 8.0), 60.0, 16.0 / 10.0);
        let mut state = Viewport3dResidentState::new(app.render_device.as_ref());

        for tier in RaysHouseTier::ALL {
            for backend in [RayBackendKind::WgpuRayQuery, RayBackendKind::ComputeCwbvh8] {
                state.rays_tier = tier;
                state.ray_backend = backend;
                let len = state.render_viewport_frame(&app, cam, 160, 100).len();
                assert_eq!(len, 160 * 100 * 4);
                assert!(state.rt_shadow_pass_ms.is_finite() && state.rt_shadow_pass_ms >= 0.0);
                assert!(state.rt_gi_pass_ms.is_finite() && state.rt_gi_pass_ms >= 0.0);
                assert!(state.denoiser_ms.is_finite() && state.denoiser_ms >= 0.0);
            }
        }

        // Steady-state camera orbit must reuse buffers with 0 additional scene buffer creations
        state.rays_tier = RaysHouseTier::M3FullRaysHouseDenoiserNrc;
        let _ = state.render_viewport_frame(&app, cam, 160, 100);
        let alloc_after_warmup = state.renderer.gpu_alloc_metrics();
        for step in 0..3 {
            let mut moved_cam = cam;
            moved_cam.position.x += (step as f32 + 1.0) * 0.25;
            let len = state.render_viewport_frame(&app, moved_cam, 160, 100).len();
            assert_eq!(len, 160 * 100 * 4);
        }
        let alloc_steady = state.renderer.gpu_alloc_metrics();
        assert_eq!(
            alloc_steady.buffers_created, alloc_after_warmup.buffers_created,
            "steady-state camera orbit must not allocate GPU buffers"
        );

        // Software fallback when no hardware GPU device is present
        app.render_device = None;
        let mut sw_state = Viewport3dResidentState::new(None);
        let sw_rgba = sw_state.render_viewport_frame(&app, cam, 160, 100);
        assert_eq!(sw_rgba.len(), 160 * 100 * 4);
        assert!(!sw_state.used_hardware_gpu);
    }

    #[test]
    fn tessera_visbuf_view_mode_renders_persistent_editor_view_frame() {
        let mut app = ForeplayEditorApp::new("TesseraVisBufViewportTest");
        if !app
            .render_device
            .as_ref()
            .is_some_and(|d| d.is_hardware_accelerated())
        {
            eprintln!("skipping: no hardware wgpu adapter for the Tessera VisBuf view-mode test");
            return;
        }
        app.set_workspace(crate::EditorWorkspace::Workspace3D);
        let make_id = |app: &ForeplayEditorApp, offset: u32| foreplay_ir::NodeId {
            index: app
                .session
                .tree
                .active_scene
                .nodes
                .keys()
                .map(|id| id.index)
                .max()
                .unwrap_or(0)
                + offset,
            generation: std::num::NonZeroU32::MIN,
        };
        let sphere_id = make_id(&app, 1);
        let mut sphere_node = foreplay_ir::IrNode {
            id: sphere_id,
            name: "TesseraViewModeSphere".into(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        sphere_node.properties.insert(
            "polyamour_primitive".into(),
            IrValue::String("Sphere".into()),
        );
        app.execute_command(EditorCommand::InsertNode { node: sphere_node });
        app.camera_3d = crate::camera::Camera3D {
            yaw: -0.62,
            pitch: 0.30,
            distance: 3.5,
            target: Vec3::new(0.0, 0.0, 0.0),
            fov_y: 52.0_f32.to_radians(),
        };
        app.view_mode_3d = ViewMode3D::TesseraVisBuf;

        // One egui Context for all frames: the resident viewport state and the persistent
        // HardwareCompressedVisBufRenderer must survive across frames.
        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0));
        for step in 0..4u32 {
            let input = egui::RawInput {
                screen_rect: Some(rect),
                time: Some(f64::from(step) / 60.0),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.render_ui(ui));
            // No egui_wgpu renderer here: acknowledge the texture deltas explicitly (same as
            // `run_headless_frame`), otherwise epaint asserts on an unapplied delta.
            output.textures_delta.clear();
        }

        let (builds, view_facts, error) =
            with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
                (
                    state.tessera_view_builds,
                    state.tessera_view.as_ref().map(|view| {
                        (
                            view.frames_rendered,
                            view.presentation_readbacks,
                            view.width,
                            view.height,
                            view.last_frame_rgba.len(),
                            view.dispatch_counts(),
                            view.counts,
                        )
                    }),
                    state.tessera_view_error.clone(),
                )
            });
        assert_eq!(
            builds, 1,
            "the persistent Tessera renderer must be built once across egui frames (error: {error:?})"
        );
        let (frames, presentation, width, height, len, dispatch, counts) =
            view_facts.expect("the editor viewport must render a Tessera VisBuf frame");
        assert!(
            frames >= 4,
            "expected a frame per editor frame, got {frames}"
        );
        assert_eq!(presentation, frames);
        assert_eq!(len, (width * height * 4) as usize);
        assert_eq!(
            width % 64,
            0,
            "visbuf output width must stay 64-pixel aligned"
        );
        assert!(
            counts.triangles > 100,
            "sphere scene triangles: {}",
            counts.triangles
        );
        assert_eq!(dispatch.raster_workgroups[0], counts.clusters as u32);
        assert_eq!(
            (dispatch.composite_vertices, dispatch.composite_instances),
            (3, 1)
        );
        let has_tex = with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
            state.tessera_view_tex.is_some()
        });
        assert!(
            has_tex,
            "the view-mode frame must be uploaded to an egui texture"
        );

        // The very same CPU scene drives the legacy UnifiedSceneRenderer at the same camera
        // and size (coverage sanity only; full receipt lives in the capture example).
        let legacy = {
            let device = app.render_device.as_ref().expect("hw device");
            with_resident_viewport_state(&ctx, Some(device), |state| {
                state.rays_tier = RaysHouseTier::OffForwardPlus;
                state.tessera_last_camera.clone().and_then(|camera| {
                    state.render_legacy_control_frame(&app, &camera, width, height)
                })
            })
        };
        let legacy = legacy.expect("legacy unified control frame");
        assert!(legacy.used_hardware_gpu);
        assert_eq!(legacy.rgba8.len(), (width * height * 4) as usize);

        // Wave E G3c regression guard: the 512-wide visbuf target is projected with the padded
        // target aspect (`width / height`), not the unpadded 480/300 rect aspect. Before that
        // fix the Wave D capture measured mask IoU 0.9314 / depth p95 9.08e-4.
        let snapshot = {
            let device = app.render_device.as_ref().expect("hw device");
            with_resident_viewport_state(&ctx, Some(device), |state| {
                state
                    .tessera_view
                    .as_ref()
                    .map(|view| view.verification_snapshot(device))
            })
        }
        .expect("tessera view")
        .expect("verification snapshot");
        let mut both = 0usize;
        let mut union = 0usize;
        let mut diffs: Vec<f32> = Vec::new();
        for i in 0..(width as usize * height as usize) {
            let vis = snapshot.depth_bits[i] != 0;
            let leg = legacy.depth_ndc.get(i).is_some_and(|d| d.is_finite() && *d < 0.99999);
            if vis && leg {
                both += 1;
                let ours = 1.0 - f32::from_bits(snapshot.depth_bits[i]);
                diffs.push((ours as f64 - legacy.depth_ndc[i] as f64).abs() as f32);
            }
            if vis || leg {
                union += 1;
            }
        }
        diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let iou = both as f64 / union as f64;
        let p95 = diffs[((both as f64 * 0.95).floor() as usize).min(both - 1)];
        eprintln!("tessera visbuf vs legacy: mask_iou={iou:.5} depth_p95={p95:.6}");
        assert!(iou >= 0.995, "visbuf / legacy mask IoU regressed: {iou}");
        assert!(p95 <= 5.0e-4, "visbuf / legacy depth p95 regressed: {p95}");
    }

    #[test]
    fn tessera_gpu_driven_view_mode_renders_dag_cull_from_editor_mesh() {
        let mut app = ForeplayEditorApp::new("TesseraGpuDrivenViewportTest");
        if !app
            .render_device
            .as_ref()
            .is_some_and(|d| d.is_hardware_accelerated())
        {
            eprintln!(
                "skipping: no hardware wgpu adapter for the GPU-driven Tessera view-mode test"
            );
            return;
        }
        app.set_workspace(crate::EditorWorkspace::Workspace3D);
        let make_id = |app: &ForeplayEditorApp, offset: u32| foreplay_ir::NodeId {
            index: app
                .session
                .tree
                .active_scene
                .nodes
                .keys()
                .map(|id| id.index)
                .max()
                .unwrap_or(0)
                + offset,
            generation: std::num::NonZeroU32::MIN,
        };
        let sphere_id = make_id(&app, 1);
        let mut sphere_node = foreplay_ir::IrNode {
            id: sphere_id,
            name: "TesseraGpuDrivenViewModeSphere".into(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        sphere_node.properties.insert(
            "polyamour_primitive".into(),
            IrValue::String("Sphere".into()),
        );
        app.execute_command(EditorCommand::InsertNode { node: sphere_node });
        app.camera_3d = crate::camera::Camera3D {
            yaw: -0.62,
            pitch: 0.30,
            distance: 3.5,
            target: Vec3::new(0.0, 0.0, 0.0),
            fov_y: 52.0_f32.to_radians(),
        };
        app.view_mode_3d = ViewMode3D::TesseraVisBufGpuDriven;

        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0));
        for step in 0..4u32 {
            let input = egui::RawInput {
                screen_rect: Some(rect),
                time: Some(f64::from(step) / 60.0),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.render_ui(ui));
            output.textures_delta.clear();
        }

        let facts = with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
            let view = state.tessera_gpu_driven_view.as_ref()?;
            Some((
                state.tessera_gpu_driven_view_builds,
                state.tessera_gpu_driven_view_error.clone(),
                state.tessera_gpu_driven_view_tex.is_some(),
                view.frames_rendered,
                view.presentation_readbacks,
                view.width,
                view.height,
                view.last_frame_rgba.len(),
                view.dispatch_counts(),
                view.counts.clone(),
                view.cull_dispatch_count(),
                view.prepare_dispatch_count(),
                view.total_compute_dispatches(),
                view.is_gpu_driven(),
                view.validation_creation_error.clone(),
                view.validation_render_error.clone(),
            ))
        });
        let (
            builds,
            error,
            has_tex,
            frames,
            presentation,
            width,
            height,
            len,
            dispatch,
            counts,
            cull_dispatches,
            prepare_dispatches,
            total_compute,
            gpu_driven,
            creation_error,
            render_error,
        ) = facts.expect("the editor viewport must render a GPU-driven Tessera VisBuf frame");
        assert_eq!(
            builds, 1,
            "the persistent GPU-driven view must be built once across egui frames (error: {error:?})"
        );
        assert!(error.is_none(), "GPU-driven view error: {error:?}");
        assert!(creation_error.is_none(), "{creation_error:?}");
        assert!(render_error.is_none(), "{render_error:?}");
        assert!(has_tex, "the GPU-driven frame must be uploaded to an egui texture");
        assert!(frames >= 4, "expected a frame per editor frame, got {frames}");
        assert_eq!(presentation, frames);
        assert_eq!(len, (width * height * 4) as usize);
        assert_eq!(width % 64, 0);
        assert!(gpu_driven);
        assert!(dispatch.raster_indirect, "SW raster must be GPU-count indirect");
        assert_eq!(counts.draw_items, 1);
        assert_eq!(counts.instances, 1);
        assert!(counts.source_triangles > 100);
        assert!(counts.dag_clusters >= 1);
        assert!(counts.dag_lod_count >= 1);
        assert_eq!(total_compute, cull_dispatches + prepare_dispatches + 6);

        let (cull, produced, snapshot) =
            with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
                let device = app.render_device.as_ref().expect("hw device");
                let view = state
                    .tessera_gpu_driven_view
                    .as_ref()
                    .expect("GPU-driven view");
                (
                    view.verification_cull_readback(device)
                        .expect("cull readback"),
                    view.verification_work_items(device)
                        .expect("produced work items readback"),
                    view.verification_snapshot(device)
                        .expect("frame readback"),
                )
            });
        assert_eq!(cull.overflow, 0);
        assert_eq!(produced.overflow, 0);
        assert!(cull.selected_count > 0, "hierarchy cull selected nothing");
        assert!(cull.selected_count <= counts.dag_clusters as u32);
        assert_eq!(produced.selected_count, cull.selected_count);
        assert_eq!(produced.produced_count, cull.selected_count);
        assert_eq!(produced.raster_dispatch, [cull.selected_count, 1, 1]);
        assert_eq!(
            produced.raster_dispatch[0] as usize,
            cull.selected.len()
        );
        for i in 0..cull.selected_count as usize {
            let draw = &cull.selected[i];
            let item = &produced.work_items[i];
            assert_eq!(item.instance_id, draw.instance_index);
            assert_eq!(item.cluster_id, draw.cluster_index);
            assert_eq!(item.const_attr_mask, 0);
        }
        assert!(snapshot.covered_pixel_count() > 0);
        assert_eq!(
            snapshot.routing_counters.sw_clusters_count,
            cull.selected_count
        );
        assert_eq!(
            snapshot.routing_counters.sw_triangles_count as u64,
            cull.selected_triangles()
        );
        assert_eq!(
            snapshot.routing_counters.hw_clusters_count, 0,
            "this capture has no mode-2 hardware-queue clusters"
        );
    }

    /// Wave L G3w: the procedural displaced sphere is a normal persistent `IrScene` node. Its
    /// draw item is produced by the real viewport scene sync (never injected into
    /// `frame_input.draw_items`), survives a tick on every UI frame, and survives an explicit
    /// cache wipe + node selection. A small 40x48 parameter set keeps the DAG build cheap here;
    /// the 1M default is covered by the ignored test below and the G3w capture example.
    #[test]
    fn tessera_gpu_driven_scene_node_survives_scene_sync_and_ticks() {
        let mut app = ForeplayEditorApp::new("TesseraGpuDrivenSceneNodeTest");
        if !app
            .render_device
            .as_ref()
            .is_some_and(|d| d.is_hardware_accelerated())
        {
            eprintln!(
                "skipping: no hardware wgpu adapter for the GPU-driven scene-node sync test"
            );
            return;
        }
        app.set_workspace(crate::EditorWorkspace::Workspace3D);
        app.selected_node = None;
        app.view_mode_3d = ViewMode3D::TesseraVisBufGpuDriven;
        app.camera_3d = crate::camera::Camera3D {
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.0,
            distance: 58.041,
            target: Vec3::ZERO,
            fov_y: 15.0_f32.to_radians(),
        };
        let (stacks, slices) = (40usize, 48usize);
        let expected_triangles = (stacks - 1) * 2 * slices;
        let node_id = NodeId::new(1, 1).expect("node id");
        let node = crate::tessera_gpu_driven_view::tessera_gpu_driven_displaced_sphere_node(
            node_id,
            "TesseraSceneNodeSphere",
            stacks,
            slices,
            5.0,
        );
        app.execute_command(EditorCommand::InsertNode { node });

        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let mut signatures = Vec::new();
        let mut ticks = Vec::new();
        for step in 0..3u32 {
            if step > 0 {
                app.session.verify_headless_ticks(1);
            }
            let input = egui::RawInput {
                screen_rect: Some(rect),
                time: Some(f64::from(step) / 60.0),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.render_ui(ui));
            output.textures_delta.clear();
            let (signature, items, builds, frames, tick) =
                with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
                    (
                        state.last_scene_signature,
                        state.frame_input.draw_items.len(),
                        state.tessera_gpu_driven_view_builds,
                        state
                            .tessera_gpu_driven_view
                            .as_ref()
                            .map_or(0, |view| view.frames_rendered),
                        app.session.tree.tick_count,
                    )
                });
            signatures.push(signature);
            ticks.push(tick);
            assert_eq!(
                items, 1,
                "the scene node must produce exactly one draw item on every sync"
            );
            assert_eq!(
                builds, 1,
                "tick-driven scene sync must not rebuild the persistent view"
            );
            assert_eq!(frames, u64::from(step + 1));
        }
        assert_eq!(ticks, vec![0, 1, 2]);
        assert!(
            signatures.windows(2).all(|pair| pair[0] == pair[1]),
            "idle ticks without scene edits must preserve the geometry signature: {signatures:?}"
        );
        let (counts, digest, error) =
            with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
                let view = state
                    .tessera_gpu_driven_view
                    .as_ref()
                    .expect("GPU-driven view from the scene node");
                (
                    view.counts.clone(),
                    view.scene_digest,
                    state.tessera_gpu_driven_view_error.clone(),
                )
            });
        assert!(error.is_none(), "GPU-driven view error: {error:?}");
        assert_eq!(counts.draw_items, 1);
        assert_eq!(counts.source_triangles, expected_triangles);

        // The old Wave K capture injected frame_input.draw_items after a prime frame. Drop that
        // cached list and select the node; the next ticked UI frame must rebuild the very same
        // draw item from the scene node (and keep the persistent view because the digest is equal).
        with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
            state.frame_input.draw_items.clear();
        });
        app.selected_node = Some(node_id);
        app.session.verify_headless_ticks(1);
        let input = egui::RawInput {
            screen_rect: Some(rect),
            time: Some(3.0 / 60.0),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| app.render_ui(ui));
        output.textures_delta.clear();
        let (items, builds, frames, error, digest_after) =
            with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
                (
                    state.frame_input.draw_items.len(),
                    state.tessera_gpu_driven_view_builds,
                    state
                        .tessera_gpu_driven_view
                        .as_ref()
                        .map_or(0, |view| view.frames_rendered),
                    state.tessera_gpu_driven_view_error.clone(),
                    state
                        .tessera_gpu_driven_view
                        .as_ref()
                        .map_or(0, |view| view.scene_digest),
                )
            });
        assert_eq!(
            items, 1,
            "a ticked sync after a wiped cache must regenerate the draw item from the scene node"
        );
        assert_eq!(builds, 1, "the rebuilt draw item has the same digest");
        assert_eq!(frames, 4);
        assert_eq!(digest_after, digest);
        assert!(error.is_none(), "GPU-driven view error after resync: {error:?}");
    }

    /// Wave L G3w: the full 700x720x5.0 persistent scene node through the real editor UI path.
    /// Ignored because the first frame builds the 20,971-cluster DAG + 45.9 MB identity pool
    /// (release ~5 s). Run with:
    /// `cargo test --release -p foreplay-editor --lib gpu_driven_1m_scene_node -- --ignored --test-threads=1`
    #[test]
    #[ignore = "1M DAG build: run with --release --ignored"]
    fn tessera_gpu_driven_1m_scene_node_survives_tick_and_resync() {
        let mut app = ForeplayEditorApp::new("TesseraGpuDriven1MSceneNodeTest");
        if !app
            .render_device
            .as_ref()
            .is_some_and(|d| d.is_hardware_accelerated())
        {
            eprintln!("skipping: no hardware wgpu adapter for the 1M scene-node sync test");
            return;
        }
        app.set_workspace(crate::EditorWorkspace::Workspace3D);
        app.selected_node = None;
        app.view_mode_3d = ViewMode3D::TesseraVisBufGpuDriven;
        app.camera_3d = crate::camera::Camera3D {
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.0,
            distance: 58.041,
            target: Vec3::ZERO,
            fov_y: 15.0_f32.to_radians(),
        };
        let node_id = NodeId::new(1, 1).expect("node id");
        let node = crate::tessera_gpu_driven_view::tessera_gpu_driven_1m_scene_node(node_id);
        let expected_scene_bytes = node
            .properties
            .iter()
            .map(|(key, _)| key.len())
            .sum::<usize>();
        assert!(
            expected_scene_bytes < 256,
            "the persistent scene node must be parameters-only, not mesh data"
        );
        app.execute_command(EditorCommand::InsertNode { node });
        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let mut last_signature = 0u64;
        for (step, tick_before_frame) in [(0u32, false), (1u32, true)].into_iter() {
            if tick_before_frame {
                app.session.verify_headless_ticks(1);
            }
            let input = egui::RawInput {
                screen_rect: Some(rect),
                time: Some(f64::from(step) / 60.0),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.render_ui(ui));
            output.textures_delta.clear();
            let (signature, items, builds, error) =
                with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
                    (
                        state.last_scene_signature,
                        state.frame_input.draw_items.len(),
                        state.tessera_gpu_driven_view_builds,
                        state.tessera_gpu_driven_view_error.clone(),
                    )
                });
            assert_eq!(items, 1);
            assert!(error.is_none(), "GPU-driven view error: {error:?}");
            assert_eq!(builds, 1, "tick-driven scene sync must not rebuild the 1M view");
            if tick_before_frame {
                assert_eq!(
                    signature, last_signature,
                    "an idle tick without scene edits must not invalidate the cached geometry signature"
                );
            }
            last_signature = signature;
        }
        let (counts, frames) =
            with_resident_viewport_state(&ctx, app.render_device.as_ref(), |state| {
                let view = state
                    .tessera_gpu_driven_view
                    .as_ref()
                    .expect("1M GPU-driven view");
                (view.counts.clone(), view.frames_rendered)
            });
        assert_eq!(counts.draw_items, 1);
        assert_eq!(counts.source_vertices, 505_421);
        assert_eq!(counts.source_triangles, 1_006_560);
        assert_eq!(counts.dag_clusters, 20_971);
        assert_eq!(counts.dag_lod_count, 4);
        assert_eq!(frames, 2);
    }

    /// Wave K G3v: the opt-in env-flag parser only turns the documented truthy spellings into
    /// `RenderPass`; everything else (including unset) stays on the default `ComputeFallback`.
    #[test]
    fn tessera_hw_render_pass_flag_is_opt_in() {
        for truthy in [
            "1",
            "true",
            "TRUE",
            "on",
            "yes",
            "renderpass",
            " RenderPass ",
        ] {
            assert_eq!(
                parse_tessera_hw_consumer_flag(truthy),
                HwQueueConsumerMode::RenderPass,
                "{truthy:?}"
            );
        }
        for falsy in ["", "0", "false", "off", "no", "compute-fallback", "2"] {
            assert_eq!(
                parse_tessera_hw_consumer_flag(falsy),
                HwQueueConsumerMode::ComputeFallback,
                "{falsy:?}"
            );
        }
    }

    /// Wave K G3v: the real editor `TesseraVisBuf` view applies
    /// `Viewport3dResidentState::tessera_hw_consumer` on its next frame, uses the graphics
    /// RenderPass consumer for the mode-2 `hw_cluster_queue` (a large ground-plane node's
    /// triangles exceed the SW extent limit), keeps one persistent view, and toggles back to the
    /// default compute fallback without a rebuild.
    #[test]
    fn tessera_visbuf_view_mode_applies_opt_in_render_pass_consumer() {
        let mut app = ForeplayEditorApp::new("TesseraRenderPassViewportTest");
        if !app
            .render_device
            .as_ref()
            .is_some_and(|d| d.is_hardware_accelerated())
        {
            eprintln!(
                "skipping: no hardware wgpu adapter for the Tessera RenderPass view-mode test"
            );
            return;
        }
        app.set_workspace(crate::EditorWorkspace::Workspace3D);
        for (name, primitive, position, scale) in [
            (
                "TesseraRenderPassViewModeSphere",
                "Sphere",
                [0.0f32; 3],
                [1.0f32; 3],
            ),
            (
                "TesseraRenderPassViewModeGroundPlane",
                "Plane",
                [0.0f32, -1.05, 0.0],
                [3.0f32, 1.0, 3.0],
            ),
        ] {
            let id = foreplay_ir::NodeId {
                index: app
                    .session
                    .tree
                    .active_scene
                    .nodes
                    .keys()
                    .map(|id| id.index)
                    .max()
                    .unwrap_or(0)
                    + 1,
                generation: std::num::NonZeroU32::MIN,
            };
            let mut node = foreplay_ir::IrNode {
                id,
                name: name.into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: std::collections::BTreeMap::new(),
                groups: Vec::new(),
            };
            node.properties.insert(
                "polyamour_primitive".into(),
                IrValue::String(primitive.into()),
            );
            node.properties
                .insert("position".into(), IrValue::Vec3(position));
            node.properties.insert("scale".into(), IrValue::Vec3(scale));
            app.execute_command(EditorCommand::InsertNode { node });
        }
        app.camera_3d = crate::camera::Camera3D {
            yaw: -0.62,
            pitch: 0.30,
            distance: 3.5,
            target: Vec3::new(0.0, 0.0, 0.0),
            fov_y: 52.0_f32.to_radians(),
        };
        app.view_mode_3d = ViewMode3D::TesseraVisBuf;

        let ctx = egui::Context::default();
        // Opt in BEFORE the first frame: the view is built inside that frame's viewport draw.
        with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            state.tessera_hw_consumer = HwQueueConsumerMode::RenderPass;
        });
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let mut run_frame = |app: &mut ForeplayEditorApp, step: u32| {
            let input = egui::RawInput {
                screen_rect: Some(rect),
                time: Some(f64::from(step) / 60.0),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.render_ui(ui));
            output.textures_delta.clear();
        };
        for step in 0..3u32 {
            run_frame(&mut app, step);
        }

        let device = app.render_device.as_ref().expect("hw device");
        let (consumer, dispatch, snapshot, builds) =
            with_resident_viewport_state(&ctx, Some(device), |state| {
                let view = state.tessera_view.as_ref()?;
                let snapshot = view.verification_snapshot(device).ok()?;
                Some((
                    view.hw_queue_consumer(),
                    view.dispatch_counts(),
                    snapshot,
                    state.tessera_view_builds,
                ))
            })
            .expect("editor viewport must render a Tessera VisBuf frame");
        assert_eq!(builds, 1, "one persistent view across frames");
        assert_eq!(consumer, HwQueueConsumerMode::RenderPass);
        assert!(dispatch.hw_render_pass_indirect);
        assert_eq!(dispatch.hw_render_pass_draw_indirect_calls, 1);
        assert!(!dispatch.hw_fallback_indirect);
        assert!(dispatch.raster_workgroups[0] >= 1);
        assert_eq!(snapshot.hw_consumer, HwQueueConsumerMode::RenderPass);
        assert!(
            snapshot.routing_counters.hw_clusters_count > 0,
            "the ground-plane triangles should be routed to the mode-2 queue"
        );
        assert!(
            snapshot.hw_queue_counters.clusters_consumed > 0,
            "the RenderPass consumer must consume the queue"
        );
        assert!(snapshot.hw_queue_counters.triangles_rasterized > 0);
        assert!(snapshot.hw_indirect_args.instance_count > 0);
        assert_eq!(
            snapshot.hw_fallback_dispatch,
            [0, 0, 0],
            "no compute fallback dispatch when RenderPass is selected"
        );

        // Toggle back to the default consumer through the same per-state flag: the persistent
        // view (same build count) must now dispatch the compute fallback instead.
        with_viewport_resident_state(&ctx, Some(device), |state| {
            state.tessera_hw_consumer = HwQueueConsumerMode::ComputeFallback;
        });
        run_frame(&mut app, 3);
        let device = app.render_device.as_ref().expect("hw device");
        let (consumer, dispatch, snapshot, builds) =
            with_resident_viewport_state(&ctx, Some(device), |state| {
                let view = state.tessera_view.as_ref()?;
                let snapshot = view.verification_snapshot(device).ok()?;
                Some((
                    view.hw_queue_consumer(),
                    view.dispatch_counts(),
                    snapshot,
                    state.tessera_view_builds,
                ))
            })
            .expect("editor viewport must render a Tessera VisBuf frame");
        assert_eq!(
            builds, 1,
            "consumer toggle must not rebuild the persistent view"
        );
        assert_eq!(consumer, HwQueueConsumerMode::ComputeFallback);
        assert!(dispatch.hw_fallback_indirect);
        assert!(!dispatch.hw_render_pass_indirect);
        assert_eq!(snapshot.hw_consumer, HwQueueConsumerMode::ComputeFallback);
        assert!(snapshot.hw_queue_counters.clusters_consumed > 0);
        assert!(snapshot.hw_fallback_dispatch[0] > 0);
    }
}
