// SPDX-License-Identifier: GPL-3.0-only
//! Wave D G3b — the editor 3D viewport's **Tessera VisBuf** view mode.
//!
//! This is the editor-side glue between the real 3D viewport scene
//! ([`crate::tabs::viewport_3d::Viewport3dResidentState::frame_input`], whose
//! `draw_items` are the same `HardwareDrawItem3D` list the uncompressed
//! `UnifiedSceneRenderer` consumes) and the persistent, GPU-resident
//! `HardwareCompressedVisBufRenderer` built in Wave C.
//!
//! It is driven from `viewport_3d::draw_tessera_visbuf_viewport` when the user selects
//! [`crate::tabs::viewport_3d::ViewMode3D::TesseraVisBuf`] in the editor view-mode combo:
//!
//! * the scene's `HardwareDrawItem3D`s are chunked into attribute-bearing
//!   `PackedClusterPool` clusters (≤128 tris / ≤256 verts each) and one
//!   `GpuVisBufInstance` per draw item;
//! * **one** `HardwareCompressedVisBufRenderer` + `ZeroCopyViewportBridge` target is built for a
//!   given scene digest/viewport size and kept in [`crate::tabs::viewport_3d::Viewport3dResidentState`]
//!   across frames (rebuilt only when the scene/geometry or the viewport size changes);
//! * the steady-state frame is `render_and_composite` into the bridge's `Rgba8Unorm` view —
//!   the same draw path as Wave C (uniform writes, four compute passes, GPU copy to the output
//!   texture, fullscreen composite), with **no staging buffer and no map_async** in the draw path;
//! * the editor's egui `TextureHandle` display path still needs the composed pixels on the CPU.
//!   That is an explicit, separately-counted *presentation* copy
//!   ([`TesseraVisBufViewState::presentation_readbacks`]) made after the draw submission, exactly
//!   like the editor's existing `UnifiedSceneRenderer::render_frame` → `ctx.load_texture` route.
//!   It is **not** a zero-copy present: eframe's egui-wgpu renderer owns a different wgpu device
//!   than the editor's `WgpuRenderDevice`, so a `ZeroCopyViewportBridge` texture cannot be
//!   registered with it (see the slice README for the exact blocker).
//!   A host whose egui-wgpu renderer *does* share the editor's wgpu device can instead call
//!   [`TesseraVisBufViewState::render_frame_gpu_only`] and paint the bridge texture through
//!   `egui_wgpu::Renderer::register_native_texture` (`Viewport3dResidentState::tessera_native_present_tex`).
//!   That path makes no presentation copy and is counted separately as
//!   [`TesseraVisBufViewState::zero_copy_present_frames`].
//!
//! `HardwareCompressedVisBufRenderer::read_back_frame` is **verification-only** and is exposed as
//! [`TesseraVisBufViewState::verification_snapshot`] for the receipt binary; it is never called
//! from the view-mode draw path.
//!
//! Wave K G3v: the mode-2 `hw_cluster_queue` consumer (clusters crossing the near plane or
//! exceeding `TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX`) defaults to the G3j
//! `HwQueueConsumerMode::ComputeFallback`, exactly as before. Call
//! [`TesseraVisBufViewState::enable_hw_render_pass`] /
//! [`TesseraVisBufViewState::set_hw_queue_consumer`] to opt in to the G3p real graphics
//! `RenderPass` consumer for this persistent view. The draw path is unchanged: the RenderPass
//! consumer is chosen inside `HardwareCompressedVisBufRenderer::render_and_composite`.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use bevy_math::{Mat4, Vec3};
use eframe::wgpu;
use foreplay_render::gpu_visbuf_3dgs_sr::{GpuVisBufInstance, GpuVisBufVertex};
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, MAX_CODEC_CLUSTER_TRIS, MAX_CODEC_CLUSTER_VERTS,
    PackedClusterPool,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuCompressedClusterWorkItem,
    HardwareCompressedVisBufDispatchCounts, HardwareCompressedVisBufRenderer, HwQueueConsumerMode,
    MAT_DEFAULT, MAX_COMPRESSED_WORK_ITEMS, MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE,
    max_work_items_for_device,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, HardwareLightType, WgpuRenderDevice,
    ZeroCopyViewportBridge,
};

/// Wave C's proof clamped the SW rasterizer at 120 px screen extent; that is the maximum the
/// fixed-point rasterizer accepts safely, so the editor view uses the same value.
pub const TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX: f32 = 120.0;

/// Fixed exposure used by the editor view (the Wave C proof used 1.35).
pub const TESSERA_VISBUF_EXPOSURE: f32 = 1.35;

/// What the editor's `HardwareDrawItem3D` list became after cluster chunking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TesseraVisBufSceneCounts {
    /// Input `HardwareDrawItem3D`s (non-empty ones become one instance each).
    pub draw_items: usize,
    /// `GpuVisBufInstance`s uploaded for the visbuf renderer.
    pub instances: usize,
    /// Compressed clusters = compressed `PackedClusterPool` headers = work items.
    pub clusters: usize,
    /// Triangles chunked into clusters.
    pub triangles: usize,
    /// Vertices across all clusters (same vertex is duplicated at cluster boundaries).
    pub cluster_vertices: usize,
    /// Input vertices before chunking.
    pub source_vertices: usize,
}

/// Compressed-visibility scene built from the editor viewport's draw items.
pub struct TesseraVisBufScene {
    pub pool: PackedClusterPool,
    pub work_items: Vec<GpuCompressedClusterWorkItem>,
    pub instances: Vec<GpuVisBufInstance>,
    pub counts: TesseraVisBufSceneCounts,
}

impl TesseraVisBufScene {
    /// Chunk every draw item into `PackedClusterPool` clusters bound to a per-item instance.
    ///
    /// This mirrors the Wave C proof chunker (`ClusterVertexProfile::Full12B`, constant
    /// `MAT_DEFAULT` override, ≤128 triangles and ≤256 unique vertices per cluster, one instance
    /// per draw item carrying that item's `model_matrix`/albedo/roughness/metallic/emission).
    /// It fails closed when there is nothing to draw — it never silently drops geometry.
    ///
    /// There is **no fixed 2,048-item cap**: the scene builder accepts any work list up to the
    /// renderer's absolute dispatch capacity. The adapter-derived capacity
    /// ([`max_work_items_for_device`]) is enforced when the persistent renderer is built by
    /// [`TesseraVisBufViewState::new`]; callers that already hold a device can fail earlier with
    /// [`Self::from_draw_items_with_work_item_limit`].
    pub fn from_draw_items(items: &[HardwareDrawItem3D]) -> Result<Self, String> {
        Self::from_draw_items_with_work_item_limit(items, MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE)
    }

    /// [`Self::from_draw_items`] with an explicit caller-chosen work-item limit (for example
    /// [`max_work_items_for_device`] for the wgpu device the renderer will be built on).
    ///
    /// Lists above `max_work_items` are rejected (never truncated); `max_work_items` is clamped to
    /// [`MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE`].
    pub fn from_draw_items_with_work_item_limit(
        items: &[HardwareDrawItem3D],
        max_work_items: usize,
    ) -> Result<Self, String> {
        let work_item_limit = max_work_items.min(MAX_COMPRESSED_WORK_ITEMS_ABSOLUTE);
        let mut pool = PackedClusterPool::new();
        let mut work_items: Vec<GpuCompressedClusterWorkItem> = Vec::new();
        let mut instances: Vec<GpuVisBufInstance> = Vec::new();
        let mut counts = TesseraVisBufSceneCounts::default();

        for item in items {
            if item.vertices.is_empty() || item.indices.len() < 3 {
                continue;
            }
            let instance_id = instances.len() as u32;
            instances.push(GpuVisBufInstance {
                model: item.model_matrix.to_cols_array_2d(),
                albedo_roughness: [
                    item.albedo_color[0],
                    item.albedo_color[1],
                    item.albedo_color[2],
                    item.roughness.max(0.0),
                ],
                emissive_metallic: [
                    item.emission[0],
                    item.emission[1],
                    item.emission[2],
                    item.metallic,
                ],
                material_params: [0, MAT_DEFAULT, 0, 0],
            });
            counts.draw_items += 1;
            counts.source_vertices += item.vertices.len();

            let mut local_map: HashMap<u32, u8> = HashMap::new();
            let mut local_verts: Vec<GpuVisBufVertex> = Vec::new();
            let mut local_tris: Vec<[u8; 3]> = Vec::new();

            // closure cannot capture `pool`/`work_items`/`counts` mutably while the loop also
            // borrows them, so the flush is a small inline fn.
            fn flush(
                pool: &mut PackedClusterPool,
                work_items: &mut Vec<GpuCompressedClusterWorkItem>,
                counts: &mut TesseraVisBufSceneCounts,
                instance_id: u32,
                local_map: &mut HashMap<u32, u8>,
                local_verts: &mut Vec<GpuVisBufVertex>,
                local_tris: &mut Vec<[u8; 3]>,
            ) -> Result<(), String> {
                if local_tris.is_empty() {
                    return Ok(());
                }
                let cluster = pool
                    .push_cluster(
                        local_verts,
                        local_tris,
                        ClusterEncodeOptions {
                            profile: ClusterVertexProfile::Full12B,
                            global_grid_snap: None,
                        },
                    )
                    .map_err(|e| format!("push_cluster failed: {e:?}"))?;
                work_items.push(
                    GpuCompressedClusterWorkItem::new(instance_id, cluster as u32)
                        .with_const_material(MAT_DEFAULT),
                );
                counts.clusters += 1;
                counts.cluster_vertices += local_verts.len();
                local_map.clear();
                local_verts.clear();
                local_tris.clear();
                Ok(())
            }

            for tri in item.indices.chunks_exact(3) {
                if tri.iter().any(|&i| (i as usize) >= item.vertices.len()) {
                    // ignore malformed index triples instead of reading out of bounds
                    continue;
                }
                let mut new_unique = 0usize;
                for &vi in tri {
                    if !local_map.contains_key(&vi) {
                        new_unique += 1;
                    }
                }
                if !local_tris.is_empty()
                    && (local_tris.len() >= MAX_CODEC_CLUSTER_TRIS
                        || local_verts.len() + new_unique > MAX_CODEC_CLUSTER_VERTS)
                {
                    flush(
                        &mut pool,
                        &mut work_items,
                        &mut counts,
                        instance_id,
                        &mut local_map,
                        &mut local_verts,
                        &mut local_tris,
                    )?;
                }
                let mut local_tri = [0u8; 3];
                for (slot, &vi) in tri.iter().enumerate() {
                    let local_index = if let Some(&existing) = local_map.get(&vi) {
                        existing
                    } else {
                        let idx = local_verts.len();
                        if idx >= MAX_CODEC_CLUSTER_VERTS {
                            return Err(format!(
                                "cluster vertex overflow while chunking draw item ({idx} vertices)"
                            ));
                        }
                        let v = &item.vertices[vi as usize];
                        local_verts.push(GpuVisBufVertex::new(v.position, v.normal, v.uv));
                        local_map.insert(vi, idx as u8);
                        idx as u8
                    };
                    local_tri[slot] = local_index;
                }
                local_tris.push(local_tri);
                counts.triangles += 1;
            }
            flush(
                &mut pool,
                &mut work_items,
                &mut counts,
                instance_id,
                &mut local_map,
                &mut local_verts,
                &mut local_tris,
            )?;
        }

        counts.instances = instances.len();
        if work_items.is_empty() {
            return Err("Tessera VisBuf view: the viewport scene has no drawable geometry".into());
        }
        if work_items.len() > work_item_limit {
            return Err(format!(
                "Tessera VisBuf view: {} compressed work items exceed the work-item limit ({work_item_limit})",
                work_items.len()
            ));
        }
        Ok(Self {
            pool,
            work_items,
            instances,
            counts,
        })
    }
}

/// Digest of the editor viewport draw-item list + viewport size, used to decide when the
/// persistent `HardwareCompressedVisBufRenderer` must be rebuilt.
///
/// This hashes only CPU-side scene data that is already resident in
/// `UnifiedRenderFrameInput::draw_items`; it is not a GPU readback.
pub fn scene_digest(draw_items: &[HardwareDrawItem3D], width: u32, height: u32) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    width.hash(&mut h);
    height.hash(&mut h);
    draw_items.len().hash(&mut h);
    for item in draw_items {
        item.vertices.len().hash(&mut h);
        item.indices.len().hash(&mut h);
        for v in &item.vertices {
            for c in v.position {
                c.to_bits().hash(&mut h);
            }
            for c in v.normal {
                c.to_bits().hash(&mut h);
            }
            for c in v.uv {
                c.to_bits().hash(&mut h);
            }
        }
        for i in &item.indices {
            i.hash(&mut h);
        }
        for c in item.model_matrix.to_cols_array() {
            c.to_bits().hash(&mut h);
        }
        for c in item.albedo_color {
            c.to_bits().hash(&mut h);
        }
        item.roughness.to_bits().hash(&mut h);
        item.metallic.to_bits().hash(&mut h);
        for c in item.emission {
            c.to_bits().hash(&mut h);
        }
    }
    h.finish().max(1)
}

/// Persistent editor-view owner: one `HardwareCompressedVisBufRenderer` + the editor's
/// `ZeroCopyViewportBridge` target texture for the current scene/size.
pub struct TesseraVisBufViewState {
    pub width: u32,
    pub height: u32,
    /// [`scene_digest`] of the scene/size this renderer was built for.
    pub scene_digest: u64,
    pub counts: TesseraVisBufSceneCounts,
    renderer: HardwareCompressedVisBufRenderer,
    bridge: ZeroCopyViewportBridge,
    /// Persistent staging buffer `(width, height, padded_bytes_per_row, buffer)` reused across
    /// fallback CPU presentation readbacks to avoid per-frame `device.create_buffer` churn.
    readback_staging: Option<(u32, u32, u32, wgpu::Buffer)>,
    /// Frames submitted through [`Self::render_frame`] since construction.
    pub frames_rendered: u64,
    /// Copy of the composed bridge texture made after the draw submission so the editor's egui
    /// `TextureHandle` can show it (the existing editor presentation route; NOT the draw path).
    pub presentation_readbacks: u64,
    /// Frames rendered with [`Self::render_frame_gpu_only`] — composited into the bridge texture,
    /// presented by reference from a same-device egui-wgpu renderer, no RGBA copy to the CPU.
    pub zero_copy_present_frames: u64,
    /// Last frame's composed RGBA8 (row 0 = top), i.e. what the editor view texture shows.
    pub last_frame_rgba: Vec<u8>,
    pub last_dispatch: HardwareCompressedVisBufDispatchCounts,
    pub last_submit_ms: f64,
    /// Adapter name the renderer was built with (`None` when no adapter info is available).
    pub adapter_name: String,
    /// Wave E G3c wgpu error-scope instrumentation: was the construction scope popped?
    pub validation_creation_checked: bool,
    /// First wgpu `Validation` error reported while constructing the renderer / bridge target.
    pub validation_creation_error: Option<String>,
    /// Number of per-frame `Validation` error scopes popped around `render_and_composite`.
    pub validation_render_scopes: u64,
    /// Last wgpu `Validation` error reported by a per-frame render scope (`None` = clean).
    pub validation_render_error: Option<String>,
    /// Enable the per-frame `Validation` error scope (off by default: popping the scope waits for
    /// the device, so it is a capture/verification cost, not a steady-state default).
    validation_scope_enabled: bool,
}

impl TesseraVisBufViewState {
    /// Build the persistent renderer for `scene` at `width` × `height` (width must be a multiple
    /// of 64: the visbuf GPU texture copy is 256-byte row aligned).
    pub fn new(
        device: &WgpuRenderDevice,
        scene: &TesseraVisBufScene,
        width: u32,
        height: u32,
        scene_digest: u64,
    ) -> Result<Self, String> {
        let (Some(wgpu_device), Some(_queue)) = (device.device(), device.queue()) else {
            return Err("Tessera VisBuf view: no live wgpu device/queue".into());
        };
        // Wave E G3c: wgpu Validation error scope around renderer + bridge target creation.
        let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let renderer_result = HardwareCompressedVisBufRenderer::new(
            wgpu_device,
            width,
            height,
            &scene.pool,
            &scene.work_items,
            &scene.instances,
        );
        // The editor's existing GPU viewport texture type; the same view the Wave C slice said
        // should be passed to `render_and_composite`.
        let mut bridge = ZeroCopyViewportBridge::new();
        bridge.ensure_target(wgpu_device, width, height);
        let creation_error = pollster::block_on(scope.pop());
        let renderer = renderer_result
            .map_err(|e| format!("HardwareCompressedVisBufRenderer::new failed: {e:?}"))?;
        if let Some(error) = creation_error {
            return Err(format!(
                "Tessera VisBuf view: wgpu validation error during creation: {error}"
            ));
        }
        let adapter_name = device
            .adapter()
            .map(|a| a.get_info().name)
            .unwrap_or_else(|| "unknown adapter".into());
        let last_dispatch = renderer.dispatch_counts();
        Ok(Self {
            width,
            height,
            scene_digest,
            counts: scene.counts,
            renderer,
            bridge,
            readback_staging: None,
            frames_rendered: 0,
            presentation_readbacks: 0,
            zero_copy_present_frames: 0,
            last_frame_rgba: Vec::new(),
            last_dispatch,
            last_submit_ms: 0.0,
            adapter_name,
            validation_creation_checked: true,
            validation_creation_error: None,
            validation_render_scopes: 0,
            validation_render_error: None,
            validation_scope_enabled: false,
        })
    }

    /// Enable/disable the per-frame wgpu `Validation` error scope. Disabled by default because
    /// popping a scope waits for the device; capture/verification code enables it explicitly.
    pub fn set_validation_scope(&mut self, enabled: bool) {
        self.validation_scope_enabled = enabled;
    }

    #[must_use]
    pub fn validation_scope_enabled(&self) -> bool {
        self.validation_scope_enabled
    }

    /// The GPU-resident composed view texture (editor `ZeroCopyViewportBridge` target).
    #[must_use]
    pub fn composite_texture(&self) -> Option<&wgpu::Texture> {
        self.bridge.texture()
    }

    /// Actual dispatch/draw counts of the last `render_frame` (from the renderer's fixed scene
    /// and viewport size).
    #[must_use]
    pub fn dispatch_counts(&self) -> HardwareCompressedVisBufDispatchCounts {
        self.renderer.dispatch_counts()
    }

    /// Wave K G3v: the mode-2 `hw_cluster_queue` consumer this view is currently configured with.
    /// `ComputeFallback` (the default) leaves all existing view behavior unchanged; `RenderPass`
    /// is the opt-in real graphics consumer.
    #[must_use]
    pub fn hw_queue_consumer(&self) -> HwQueueConsumerMode {
        self.renderer.hw_queue_consumer()
    }

    /// Wave K G3v: opt in to the G3p real graphics `RenderPass` consumer for mode-2 clusters
    /// (near-plane crossing / screen extent over the SW limit). Equivalent to
    /// [`Self::set_hw_queue_consumer`] with `HwQueueConsumerMode::RenderPass`.
    pub fn enable_hw_render_pass(&mut self, device: &WgpuRenderDevice) -> Result<(), String> {
        self.set_hw_queue_consumer(device, HwQueueConsumerMode::RenderPass)
    }

    /// Wave K G3v: switch back to the default G3j `ComputeFallback` consumer (the mode-2 oracle).
    pub fn disable_hw_render_pass(&mut self) {
        self.renderer.disable_hw_render_pass();
        self.last_dispatch = self.renderer.dispatch_counts();
    }

    /// Wave K G3v: select the mode-2 `hw_cluster_queue` consumer for this persistent view.
    ///
    /// The default constructor leaves the renderer on `ComputeFallback`, so existing view
    /// behavior and pixels are unchanged. Selecting `RenderPass` builds the graphics RenderPass
    /// pipeline, its merge pipeline and their attachments **once**; steady-state frames after
    /// that perform no allocation (the same `render_and_composite` / `render_frame_gpu_only`
    /// draw path is used). The one-time build is wrapped in a wgpu `Validation` error scope.
    pub fn set_hw_queue_consumer(
        &mut self,
        device: &WgpuRenderDevice,
        mode: HwQueueConsumerMode,
    ) -> Result<(), String> {
        match mode {
            HwQueueConsumerMode::ComputeFallback => {
                self.renderer.disable_hw_render_pass();
            }
            HwQueueConsumerMode::RenderPass => {
                let Some(wgpu_device) = device.device() else {
                    return Err("Tessera VisBuf view: no live wgpu device".into());
                };
                let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
                self.renderer.enable_hw_render_pass(wgpu_device);
                if let Some(error) = pollster::block_on(scope.pop()) {
                    self.renderer.disable_hw_render_pass();
                    self.last_dispatch = self.renderer.dispatch_counts();
                    return Err(format!(
                        "Tessera VisBuf view: wgpu validation error enabling the RenderPass \
                         consumer: {error}"
                    ));
                }
            }
        }
        self.last_dispatch = self.renderer.dispatch_counts();
        Ok(())
    }

    /// [`Self::new`] followed by selecting the mode-2 hardware-queue consumer
    /// (opt-in; see [`Self::set_hw_queue_consumer`]).
    pub fn new_with_hw_consumer(
        device: &WgpuRenderDevice,
        scene: &TesseraVisBufScene,
        width: u32,
        height: u32,
        scene_digest: u64,
        hw_consumer: HwQueueConsumerMode,
    ) -> Result<Self, String> {
        let mut state = Self::new(device, scene, width, height, scene_digest)?;
        state.set_hw_queue_consumer(device, hw_consumer)?;
        Ok(state)
    }

    /// Compressed-vs-uncompressed geometry accounting of the scene uploaded at construction.
    #[must_use]
    pub fn vram_stats(
        &self,
    ) -> &foreplay_render::nanite_compressed_visbuf::CompressedVisBufVramStats {
        self.renderer.vram_stats()
    }

    fn shade_config(
        camera_pos: Vec3,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> CompressedVisBufShadeConfig {
        let mut cfg = CompressedVisBufShadeConfig {
            camera_pos,
            time_sec,
            exposure: TESSERA_VISBUF_EXPOSURE,
            ..Default::default()
        };
        if let Some(light) = lights
            .iter()
            .find(|l| matches!(l.light_type, HardwareLightType::Directional))
        {
            // `ClusteredLight3D::direction` is the direction the light travels; the visbuf shade
            // config wants the direction *toward* the sun.
            let toward_sun = -Vec3::from_array(light.direction);
            if toward_sun.length_squared() > 1e-12 {
                cfg.sun_dir = toward_sun.normalize();
            }
            cfg.sun_color = Vec3::from_array(light.color);
            cfg.sun_intensity = light.energy.max(0.0);
        }
        cfg
    }

    /// The draw submission shared by both presentation routes: `render_and_composite` into the
    /// bridge target. When validation scope instrumentation is enabled, it wraps this call in a
    /// wgpu `Validation` error scope and returns `Err` on the first reported error.
    fn submit_draw(
        &mut self,
        device: &WgpuRenderDevice,
        view_proj: Mat4,
        camera_pos: Vec3,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> Result<(), String> {
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera VisBuf view: no live wgpu device/queue".into());
        };
        let target_view = self
            .bridge
            .texture_view()
            .ok_or("Tessera VisBuf view: bridge target not allocated")?;
        let raster_config = SwRasterConfig {
            max_sw_raster_extent_px: TESSERA_VISBUF_MAX_SW_RASTER_EXTENT_PX,
            ..SwRasterConfig::default()
        };
        let shade_config = Self::shade_config(camera_pos, time_sec, lights);
        let validation_scope = if self.validation_scope_enabled {
            Some(wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation))
        } else {
            None
        };
        let started = std::time::Instant::now();
        self.renderer.render_and_composite(
            wgpu_device,
            queue,
            target_view,
            view_proj,
            &raster_config,
            &shade_config,
            &[],
        );
        self.last_submit_ms = started.elapsed().as_secs_f64() * 1000.0;
        if let Some(scope) = validation_scope {
            let error = pollster::block_on(scope.pop());
            self.validation_render_scopes += 1;
            if let Some(error) = error {
                self.validation_render_error = Some(error.to_string());
                return Err(format!(
                    "Tessera VisBuf view: wgpu validation error during render: {error}"
                ));
            }
        }
        self.last_dispatch = self.renderer.dispatch_counts();
        Ok(())
    }

    /// One steady-state editor view frame: `render_and_composite` into the bridge target, then
    /// the explicitly separate presentation copy for the egui `TextureHandle`.
    pub fn render_frame(
        &mut self,
        device: &WgpuRenderDevice,
        view_proj: Mat4,
        camera_pos: Vec3,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> Result<(), String> {
        self.submit_draw(device, view_proj, camera_pos, time_sec, lights)?;
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera VisBuf view: no live wgpu device/queue".into());
        };
        // ---- presentation copy (NOT the draw path) --------------------------------
        // egui's TextureHandle needs bytes on the CPU; this is the editor's existing display
        // route for every viewport mode. It runs after `render_and_composite` submitted, and
        // is counted separately from the draw path (which has no staging/map_async at all).
        let texture = self
            .bridge
            .texture()
            .ok_or("Tessera VisBuf view: bridge target texture missing")?;
        read_texture_rgba8(
            wgpu_device,
            queue,
            texture,
            self.width,
            self.height,
            &mut self.readback_staging,
            &mut self.last_frame_rgba,
        )?;
        self.presentation_readbacks += 1;
        self.frames_rendered += 1;
        Ok(())
    }

    /// Same draw path **without** the presentation copy: the composed bridge texture is left
    /// GPU-resident for a same-device zero-copy egui-wgpu present
    /// (`egui_wgpu::Renderer::register_native_texture`). No staging buffer, no `map_async`, no
    /// `device.poll` and no egui `TextureHandle` upload happen here.
    pub fn render_frame_gpu_only(
        &mut self,
        device: &WgpuRenderDevice,
        view_proj: Mat4,
        camera_pos: Vec3,
        time_sec: f32,
        lights: &[ClusteredLight3D],
    ) -> Result<(), String> {
        self.submit_draw(device, view_proj, camera_pos, time_sec, lights)?;
        self.frames_rendered += 1;
        self.zero_copy_present_frames += 1;
        Ok(())
    }

    /// **Verification-only** CPU snapshot (depth/payload/routing counters) of the last draw.
    /// Never called from the view-mode draw path; used only by the receipt binary.
    pub fn verification_snapshot(
        &self,
        device: &WgpuRenderDevice,
    ) -> Result<CompressedVisBufFrameOutput, String> {
        let (Some(wgpu_device), Some(queue)) = (device.device(), device.queue()) else {
            return Err("Tessera VisBuf view: no live wgpu device/queue".into());
        };
        self.renderer
            .read_back_frame(wgpu_device, queue)
            .map_err(|e| format!("HardwareCompressedVisBufRenderer::read_back_frame failed: {e:?}"))
    }
}

/// Read the composed `Rgba8Unorm` target back for the editor's egui texture upload.
///
/// Reuses `staging_cache` across fallback frames whenever `(width, height, padded_bpr)` matches so
/// repeated CPU presentation readbacks avoid per-frame `device.create_buffer` churn.
fn read_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    staging_cache: &mut Option<(u32, u32, u32, wgpu::Buffer)>,
    out_rgba: &mut Vec<u8>,
) -> Result<(), String> {
    let unpadded_bpr = width * 4;
    let padded_bpr = unpadded_bpr.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let reuse = staging_cache
        .as_ref()
        .is_some_and(|(w, h, bpr, _)| *w == width && *h == height && *bpr == padded_bpr);
    if !reuse {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tessera_editor_view_presentation_staging"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *staging_cache = Some((width, height, padded_bpr, buf));
    }
    let read_result = (|| -> Result<(), String> {
        let staging = &staging_cache
            .as_ref()
            .expect("presentation staging buffer initialized")
            .3;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tessera_editor_view_presentation_readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("Tessera VisBuf presentation copy poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("Tessera VisBuf presentation copy map channel closed: {e}"))?
            .map_err(|e| format!("Tessera VisBuf presentation copy map failed: {e:?}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Tessera VisBuf presentation copy mapped range failed: {e:?}"))?;
        let bytes: &[u8] = &mapped;
        let expected_len = (unpadded_bpr as usize) * (height as usize);
        out_rgba.clear();
        if padded_bpr == unpadded_bpr {
            out_rgba.extend_from_slice(bytes);
        } else {
            out_rgba.reserve(expected_len);
            for row in bytes.chunks_exact(padded_bpr as usize) {
                out_rgba.extend_from_slice(&row[..unpadded_bpr as usize]);
            }
        }
        drop(mapped);
        staging.unmap();
        Ok(())
    })();
    if let Err(err) = read_result {
        *staging_cache = None;
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_render::PerspectiveCamera3D;

    fn cube_item(translation: Vec3) -> HardwareDrawItem3D {
        HardwareDrawItem3D::new_cube(
            1.6,
            Mat4::from_translation(translation),
            [0.62, 0.52, 0.40, 1.0],
            0.72,
            0.0,
        )
    }

    fn hardware_device_or_skip() -> Option<WgpuRenderDevice> {
        let device = WgpuRenderDevice::new_or_fallback();
        let info = device.adapter()?.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            eprintln!("skipping: only a CPU wgpu adapter is available");
            return None;
        }
        Some(device)
    }

    #[test]
    fn draws_items_are_chunked_into_bounded_clusters_bound_to_instances() {
        let items = vec![cube_item(Vec3::ZERO), cube_item(Vec3::new(3.0, 0.0, 0.0))];
        let scene = TesseraVisBufScene::from_draw_items(&items).expect("scene builds");
        assert_eq!(scene.counts.draw_items, 2);
        assert_eq!(scene.counts.instances, 2);
        assert_eq!(scene.instances.len(), 2);
        assert_eq!(scene.counts.source_vertices, items[0].vertices.len() * 2);
        assert_eq!(scene.counts.triangles, items[0].indices.len() / 3 * 2);
        assert!(scene.counts.clusters >= 1);
        assert_eq!(scene.counts.clusters, scene.work_items.len());
        assert_eq!(scene.pool.headers.len(), scene.counts.clusters);
        assert_eq!(
            scene.instances[1].model,
            Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)).to_cols_array_2d()
        );
        // Every work item references a valid instance and a valid pool cluster.
        for item in &scene.work_items {
            assert!(item.cluster_id < scene.pool.headers.len() as u32);
            assert!(item.instance_id < scene.instances.len() as u32);
        }
        assert!(
            scene
                .pool
                .headers
                .iter()
                .all(|h| h.triangle_count() as usize <= MAX_CODEC_CLUSTER_TRIS)
        );
    }

    /// `count` separate draw items that each become exactly one single-triangle cluster. Fanned
    /// out over a small patch around the origin so a camera can see the whole list.
    fn many_single_triangle_items(count: usize) -> Vec<HardwareDrawItem3D> {
        let mut many = Vec::with_capacity(count);
        for i in 0..count {
            let x = ((i % 64) as f32 - 32.0) * 0.05;
            let y = ((i / 64) as f32 - 16.0) * 0.05;
            let mut item = cube_item(Vec3::new(x, y, 0.0));
            // keep only one triangle per item so each becomes exactly one cluster
            item.indices.truncate(3);
            many.push(item);
        }
        many
    }

    #[test]
    fn empty_scenes_fail_closed_instead_of_dropping_geometry() {
        let empty_draw_items: Vec<HardwareDrawItem3D> = Vec::new();
        assert!(TesseraVisBufScene::from_draw_items(&empty_draw_items).is_err());

        let mut zero_index_item = cube_item(Vec3::ZERO);
        zero_index_item.indices.clear();
        assert!(TesseraVisBufScene::from_draw_items(&[zero_index_item]).is_err());
    }

    /// Wave G G3i: the editor scene guard no longer rejects at the legacy 2,048-item payload
    /// width. It accepts a scene above 2,048 items (the renderer's caller-sized work list), and
    /// only an explicitly requested limit (the adapter capacity at the viewport call site) can
    /// reject — never silently truncate.
    #[test]
    fn work_item_guard_accepts_more_than_the_legacy_2048_payload_width() {
        let count = MAX_COMPRESSED_WORK_ITEMS + 8; // 2,056 > 2,048
        let many = many_single_triangle_items(count);

        // An explicit limit is still enforced (and reported), so the old fail-closed contract is
        // available to callers that pass the adapter-derived capacity.
        let err = TesseraVisBufScene::from_draw_items_with_work_item_limit(
            &many,
            MAX_COMPRESSED_WORK_ITEMS,
        )
        .err()
        .expect("an explicit 2,048-item limit must still reject 2,056 items");
        assert!(err.contains("work-item limit (2048)"), "{err}");

        // The default scene builder is no longer capped at 2,048.
        let scene = TesseraVisBufScene::from_draw_items(&many)
            .expect("2,056 work items accepted after the 2048 guard was lifted");
        assert_eq!(scene.counts.clusters, count);
        assert_eq!(scene.work_items.len(), count);
        assert_eq!(scene.pool.headers.len(), count);
        assert_eq!(scene.counts.triangles, count);
        assert_eq!(scene.counts.draw_items, count);
        assert!(scene.work_items.iter().all(|w| w.cluster_id < count as u32));
        assert!(
            scene
                .work_items
                .iter()
                .all(|w| w.instance_id < scene.instances.len() as u32)
        );
    }

    /// The editor's per-view guard now follows what the device can actually bind: on a hardware
    /// adapter a 2,056-item scene builds and the persistent renderer dispatches 2,056 raster
    /// workgroups (the legacy 2,048 ceiling is gone from the editor call site too).
    #[test]
    fn view_state_dispatches_more_than_2048_work_items() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let wgpu_device = device.device().expect("hardware device");
        let adapter_limit = max_work_items_for_device(wgpu_device);
        let count = MAX_COMPRESSED_WORK_ITEMS + 8;
        assert!(
            adapter_limit >= count,
            "adapter work-item capacity {adapter_limit} < {count}"
        );

        let many = many_single_triangle_items(count);
        let scene = TesseraVisBufScene::from_draw_items_with_work_item_limit(&many, adapter_limit)
            .expect("adapter-capacity scene builds");
        assert_eq!(scene.counts.clusters, count);
        let digest = scene_digest(&many, 128, 128);
        let mut state = TesseraVisBufViewState::new(&device, &scene, 128, 128, digest)
            .expect("persistent >2048-work-item renderer builds");
        assert_eq!(
            state.dispatch_counts().raster_workgroups,
            [count as u32, 1, 1]
        );

        let cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.6, 4.0), 55.0, 1.0);
        let vp = cam.view_projection_matrix();
        state
            .render_frame(&device, vp, cam.position, 0.0, &[])
            .expect(">2048-work-item editor frame renders");
        let snapshot = state.verification_snapshot(&device).unwrap();
        assert_eq!(snapshot.routing_counters.sw_clusters_count as usize, count);
        assert_eq!(snapshot.work_item_indices.len(), 128 * 128);
        assert!(snapshot.covered_pixel_count() > 0);
        // The authoritative per-pixel work-item index is present for every covered pixel.
        let covered = snapshot
            .depth_bits
            .iter()
            .zip(snapshot.work_item_indices.iter())
            .filter(|(d, _)| **d != 0)
            .count();
        assert_eq!(covered, snapshot.covered_pixel_count());
        assert!(
            snapshot
                .depth_bits
                .iter()
                .zip(snapshot.work_item_indices.iter())
                .all(|(&d, &wi)| (d == 0) == (wi == u32::MAX))
        );
    }

    #[test]
    fn view_state_is_persistent_and_dispatches_the_compressed_visbuf_path() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let item = cube_item(Vec3::ZERO);
        let scene = TesseraVisBufScene::from_draw_items(std::slice::from_ref(&item)).unwrap();
        let digest = scene_digest(std::slice::from_ref(&item), 256, 192);
        let mut state = TesseraVisBufViewState::new(&device, &scene, 256, 192, digest).unwrap();

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.6, 4.0), 55.0, 256.0 / 192.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let vp = cam.view_projection_matrix();
        for frame in 0..3 {
            state
                .render_frame(&device, vp, cam.position, frame as f32 / 60.0, &[])
                .expect("steady-state render frame");
            assert_eq!(state.frames_rendered, frame + 1);
            assert_eq!(state.presentation_readbacks, frame + 1);
            assert_eq!(state.last_frame_rgba.len(), 256 * 192 * 4);
        }

        // The same persistent renderer served all three frames (no rebuild in this object).
        let d = state.dispatch_counts();
        assert_eq!(d.raster_workgroups, [scene.counts.clusters as u32, 1, 1]);
        assert_eq!(d.finalize_workgroups, [1, 1, 1]);
        assert_eq!(
            d.clear_workgroups,
            [(256 * 192usize).div_ceil(64) as u32, 1, 1]
        );
        assert_eq!(
            d.shade_workgroups,
            [256u32.div_ceil(8), 192u32.div_ceil(8), 1]
        );
        assert_eq!((d.composite_vertices, d.composite_instances), (3, 1));

        // `render()` has no staging/map_async; only the presentation copy does. The composed
        // frame must carry non-background pixels (a black frame would mean nothing was drawn).
        let nonzero_pixels = state
            .last_frame_rgba
            .chunks_exact(4)
            .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
            .count();
        assert!(nonzero_pixels > 0, "Tessera visbuf view frame was empty");

        // Verification-only snapshot of the same last frame (not part of the draw path).
        let snapshot = state.verification_snapshot(&device).unwrap();
        assert!(snapshot.covered_pixel_count() > 0);
        assert_eq!(
            snapshot.routing_counters.sw_triangles_count as usize,
            scene.counts.triangles
        );
        assert_eq!(
            snapshot.routing_counters.sw_clusters_count as usize,
            scene.counts.clusters
        );
    }

    /// A cube whose model matrix scales it up so its triangles exceed the editor's 120 px SW
    /// raster extent limit -> routed to the mode-2 `hw_cluster_queue`.
    fn scaled_cube_item(scale: f32) -> HardwareDrawItem3D {
        let mut item = cube_item(Vec3::ZERO);
        item.model_matrix = Mat4::from_scale(Vec3::splat(scale));
        item
    }

    /// Wave K G3v: the view state defaults to the G3j compute fallback; opting in to the G3p
    /// graphics RenderPass consumer actually consumes the mode-2 queue for a scene whose
    /// triangles exceed the SW extent limit, and both consumers agree on the visible result.
    #[test]
    fn view_state_hw_render_pass_consumer_is_opt_in_and_matches_compute_fallback() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let item = scaled_cube_item(4.0);
        let scene = TesseraVisBufScene::from_draw_items(std::slice::from_ref(&item)).unwrap();
        let digest = scene_digest(std::slice::from_ref(&item), 256, 192);
        let cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.6, 4.0), 55.0, 256.0 / 192.0);
        let vp = cam.view_projection_matrix();

        let mut state = TesseraVisBufViewState::new(&device, &scene, 256, 192, digest).unwrap();
        assert_eq!(
            state.hw_queue_consumer(),
            HwQueueConsumerMode::ComputeFallback
        );
        state
            .render_frame(&device, vp, cam.position, 0.0, &[])
            .expect("fallback frame");
        let fb_dispatch = state.dispatch_counts();
        assert!(fb_dispatch.hw_fallback_indirect);
        assert!(!fb_dispatch.hw_render_pass_indirect);
        let fb = state.verification_snapshot(&device).unwrap();
        assert_eq!(fb.hw_consumer, HwQueueConsumerMode::ComputeFallback);
        assert!(
            fb.routing_counters.hw_clusters_count > 0,
            "scaled cube should be mode-2 routed"
        );
        assert!(fb.hw_queue_counters.clusters_consumed > 0);
        assert!(
            fb.hw_fallback_dispatch[0] > 0,
            "compute fallback should have been dispatched"
        );

        state
            .enable_hw_render_pass(&device)
            .expect("enable RenderPass consumer");
        assert_eq!(state.hw_queue_consumer(), HwQueueConsumerMode::RenderPass);
        state
            .render_frame(&device, vp, cam.position, 0.0, &[])
            .expect("render pass frame");
        let rp_dispatch = state.dispatch_counts();
        assert!(rp_dispatch.hw_render_pass_indirect);
        assert_eq!(rp_dispatch.hw_render_pass_draw_indirect_calls, 1);
        assert!(!rp_dispatch.hw_fallback_indirect);
        let rp = state.verification_snapshot(&device).unwrap();
        assert_eq!(rp.hw_consumer, HwQueueConsumerMode::RenderPass);
        assert_eq!(rp.hw_fallback_dispatch, [0, 0, 0]);
        assert!(rp.hw_queue_counters.clusters_consumed > 0);
        assert!(rp.hw_queue_counters.triangles_rasterized > 0);
        assert!(rp.hw_indirect_args.instance_count > 0);
        assert_eq!(rp.routing_counters, fb.routing_counters);
        assert_eq!(rp.hw_cluster_queue, fb.hw_cluster_queue);
        assert_eq!(rp.hw_indirect_args, fb.hw_indirect_args);

        // Per-pixel equivalence (tolerances of the G3p proof): a boundary pixel may differ
        // (hardware top-left coverage vs per-pixel ray test); interior pixels must agree on
        // payload and work-item identity, and depth only within a tiny tolerance.
        let n = 256 * 192;
        let (mut both, mut only_rp, mut only_fb, mut payload_eq, mut wi_eq) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut max_depth = 0.0f32;
        for i in 0..n {
            let a = rp.depth_bits[i] != 0;
            let b = fb.depth_bits[i] != 0;
            match (a, b) {
                (true, true) => {
                    both += 1;
                    if rp.payloads[i] == fb.payloads[i] {
                        payload_eq += 1;
                    }
                    if rp.work_item_indices[i] == fb.work_item_indices[i] {
                        wi_eq += 1;
                    }
                    let da = 1.0 - f32::from_bits(rp.depth_bits[i]);
                    let db = 1.0 - f32::from_bits(fb.depth_bits[i]);
                    max_depth = max_depth.max((da - db).abs());
                }
                (true, false) => only_rp += 1,
                (false, true) => only_fb += 1,
                (false, false) => {}
            }
        }
        assert!(
            both > n / 8,
            "both consumers must cover the scaled cube: {both}/{n}"
        );
        assert_eq!(rp.covered_pixel_count(), both + only_rp);
        assert_eq!(fb.covered_pixel_count(), both + only_fb);
        assert!(
            only_rp <= 4 && only_fb <= 4,
            "consumer boundary difference too large: only_rp={only_rp} only_fb={only_fb}"
        );
        assert_eq!(
            payload_eq, both,
            "payload identity must agree on common pixels"
        );
        assert_eq!(
            wi_eq, both,
            "work-item identity must agree on common pixels"
        );
        assert!(
            max_depth < 1.0e-4,
            "depth difference too large: {max_depth}"
        );

        // Opt back out: the persistent view returns to the compute fallback consumer.
        state.disable_hw_render_pass();
        assert_eq!(
            state.hw_queue_consumer(),
            HwQueueConsumerMode::ComputeFallback
        );
        state
            .render_frame(&device, vp, cam.position, 0.0, &[])
            .unwrap();
        assert!(state.dispatch_counts().hw_fallback_indirect);
        assert_eq!(
            state.verification_snapshot(&device).unwrap().hw_consumer,
            HwQueueConsumerMode::ComputeFallback
        );
    }

    /// Wave K G3v: enabling RenderPass on a view with no mode-2 clusters (small cube below the
    /// 120 px SW extent limit) must change no pixel: the two consumers are bit-identical.
    #[test]
    fn view_state_render_pass_without_mode2_clusters_is_bit_identical() {
        let Some(device) = hardware_device_or_skip() else {
            return;
        };
        let item = cube_item(Vec3::ZERO);
        let scene = TesseraVisBufScene::from_draw_items(std::slice::from_ref(&item)).unwrap();
        let digest = scene_digest(std::slice::from_ref(&item), 256, 192);
        let cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.6, 4.0), 55.0, 256.0 / 192.0);
        let vp = cam.view_projection_matrix();
        let mut fallback = TesseraVisBufViewState::new(&device, &scene, 256, 192, digest).unwrap();
        let mut render_pass = TesseraVisBufViewState::new_with_hw_consumer(
            &device,
            &scene,
            256,
            192,
            digest,
            HwQueueConsumerMode::RenderPass,
        )
        .unwrap();
        assert_eq!(
            render_pass.hw_queue_consumer(),
            HwQueueConsumerMode::RenderPass
        );
        fallback
            .render_frame(&device, vp, cam.position, 0.0, &[])
            .unwrap();
        render_pass
            .render_frame(&device, vp, cam.position, 0.0, &[])
            .unwrap();
        assert!(render_pass.dispatch_counts().hw_render_pass_indirect);
        assert!(!render_pass.dispatch_counts().hw_fallback_indirect);
        let fb = fallback.verification_snapshot(&device).unwrap();
        let rp = render_pass.verification_snapshot(&device).unwrap();
        assert_eq!(
            rp.routing_counters.hw_clusters_count, 0,
            "small cube must not be mode-2 routed"
        );
        assert_eq!(rp.hw_queue_counters.clusters_consumed, 0);
        assert_eq!(rp.hw_consumer, HwQueueConsumerMode::RenderPass);
        assert_eq!(fb.hw_consumer, HwQueueConsumerMode::ComputeFallback);
        assert_eq!(rp.rgba8, fb.rgba8);
        assert_eq!(rp.depth_bits, fb.depth_bits);
        assert_eq!(rp.payloads, fb.payloads);
        assert_eq!(rp.work_item_indices, fb.work_item_indices);
        assert_eq!(rp.hw_indirect_args, fb.hw_indirect_args);
        assert_eq!(rp.hw_cluster_queue, fb.hw_cluster_queue);
    }
}
