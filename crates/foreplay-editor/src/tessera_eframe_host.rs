// SPDX-License-Identifier: GPL-3.0-only
//! Wave F G3g — the stock `eframe` host shares the editor's `wgpu` device/queue with the Tessera
//! VisBuf bridge, so the composed view can be presented zero-copy instead of via the labelled
//! CPU presentation copy.
//!
//! # The device handoff
//!
//! [`ForeplayEditorApp::from_scene`] already owns a `WgpuRenderDevice` (its own adapter, device
//! and queue) before `eframe::run_native` is called. `eframe::egui_wgpu` accepts an existing setup
//! through [`egui_wgpu::WgpuSetup::Existing`] — its public, safe API:
//! [`existing_device_wgpu_configuration`] builds that configuration from the editor's device, so
//! the stock host's `RenderState.instance/adapter/device/queue` are the *same* wgpu handles as
//! `app.render_device`'s (no second device, no cross-device texture sharing).
//!
//! The editor entry point (`src/main.rs`) installs the resulting
//! `CreationContext::wgpu_render_state` with
//! [`ForeplayEditorApp::install_tessera_egui_wgpu_host`]. From then on
//! `draw_tessera_visbuf_viewport` (in `tabs::viewport_3d`) calls
//! [`ensure_native_present_registration`]:
//!
//! * once the persistent [`crate::tessera_view::TesseraVisBufViewState`] exists, its composed
//!   `ZeroCopyViewportBridge` texture view is registered with
//!   `egui_wgpu::Renderer::register_native_texture` (the one registration per view);
//! * the next frames paint that `egui::TextureId` directly and call
//!   `render_tessera_visbuf_frame_gpu_only` → `render_and_composite` only — no
//!   `read_texture_rgba8`, no egui `TextureHandle` upload;
//! * if the persistent view is rebuilt (scene digest / viewport size change) the old `TextureId`
//!   is retired (`free_texture`) and the next frame registers the new bridge texture.
//!
//! A host that does not install a render state (headless tests, the capture examples that
//! register manually) keeps the Wave D/E CPU presentation copy and its counters.
//!
//! # What is and is not verified
//!
//! The deterministic host test in this module builds an `egui_wgpu::Renderer` on the editor's own
//! wgpu device, installs it as a same-device host, runs the real editor UI frames
//! (`egui::Context::run_ui` → `ForeplayEditorApp::render_ui` → the production
//! `ViewMode3D::TesseraVisBuf` draw) and counts the presentation route: the first frame does the
//! one CPU presentation copy + native registration, every following frame is zero-copy.
//!
//! It does **not** open an actual eframe window (headless host): the `WgpuSetup::Existing`
//! handoff is exercised structurally, the window surface/`begin_pass` path is not. A real eframe
//! window screenshot + frame timing remains an on-device check (see
//! `docs/design/tessera-eframe-host-v1/README.md`).
//!
//! # Platform note
//!
//! The editor's `WgpuRenderDevice::new_or_fallback` creates its instance with
//! `wgpu::Instance::default()` (no display handle), which is fine on macOS/Metal, Windows/DX12
//! and most Linux Vulkan setups. Some configurations (eframe documents Wayland with GLES) need an
//! instance created with a display handle; there this handoff may not yield a surface-compatible
//! instance, and the editor would need to create its instance with the winit display handle
//! (`WgpuSetupCreateNew::from_display_handle` equivalent) before the handoff. Not verified here.

use eframe::egui_wgpu;
use foreplay_render::WgpuRenderDevice;

use crate::ForeplayEditorApp;
use crate::tabs::viewport_3d::Viewport3dResidentState;

/// Build eframe's `WgpuConfiguration` that reuses the editor's **existing**
/// `WgpuRenderDevice` instance/adapter/device/queue (`WgpuSetup::Existing`).
///
/// Returns `None` when the editor has no live wgpu device (software fallback), in which case the
/// caller should leave eframe's default configuration in place (eframe then creates its own
/// device; the Tessera view has no GPU device anyway).
#[must_use]
pub fn existing_device_wgpu_configuration(
    device: &WgpuRenderDevice,
) -> Option<egui_wgpu::WgpuConfiguration> {
    let adapter = device.adapter()?.clone();
    let device_handle = device.device()?.clone();
    let queue = device.queue()?.clone();
    let instance = device.instance().clone();
    Some(egui_wgpu::WgpuConfiguration {
        wgpu_setup: egui_wgpu::WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting {
            instance,
            adapter,
            device: device_handle,
            queue,
        }),
        ..Default::default()
    })
}

impl ForeplayEditorApp {
    /// Install the stock host's `egui_wgpu::RenderState` so the editor's Tessera VisBuf view mode
    /// can register its composed bridge texture with that renderer and present it zero-copy.
    ///
    /// Fails when the host renderer's `device` is **not** the editor's wgpu device (then the
    /// bridge texture cannot be shared safely) or when the editor has no live wgpu device. On
    /// failure nothing is changed and the viewport keeps the CPU presentation copy. The check
    /// requires the same `wgpu::Instance` (Arc-address identity) as well as the same
    /// `wgpu::Device`: `wgpu::Device`'s `PartialEq` compares backend device ids, which are only
    /// unique inside one instance (two separately created instances both number their first
    /// device `0`).
    ///
    /// In the stock eframe entry point this is called from the `run_native` creator closure with
    /// `cc.wgpu_render_state` (see `src/main.rs`); the state is only accepted when the eframe
    /// setup was built with [`existing_device_wgpu_configuration`].
    pub fn install_tessera_egui_wgpu_host(
        &mut self,
        host: &egui_wgpu::RenderState,
    ) -> Result<(), String> {
        let editor = self
            .render_device
            .as_ref()
            .ok_or_else(|| "editor has no wgpu device".to_string())?;
        let device = editor
            .device()
            .ok_or_else(|| "editor has no live wgpu device".to_string())?;
        // `wgpu::Device`'s PartialEq compares the backend device id, which is only unique inside
        // one `wgpu::Instance` (two separately created instances both number their first device
        // `0`). Requiring the same Instance (Arc-address equality in wgpu) as well makes this a
        // real same-device check. For the stock host both come from the editor's own
        // `WgpuRenderDevice` via `WgpuSetup::Existing`.
        if host.instance != *editor.instance() || host.device != *device {
            return Err(
                "the egui-wgpu host renderer is not on the editor's wgpu device; the Tessera \
                 bridge texture cannot be shared across devices, CPU presentation stays active"
                    .into(),
            );
        }
        self.tessera_egui_wgpu_host = Some(host.clone());
        Ok(())
    }
}

/// Make sure the current Tessera bridge texture is registered with a same-device egui-wgpu host.
///
/// Called by `draw_tessera_visbuf_viewport` before and after the frame's draw:
/// * returns `true` when [`Viewport3dResidentState::tessera_native_present_tex`] is a valid
///   registration for the current persistent view;
/// * registers the bridge texture view once the view exists (`register_native_texture`), and
///   frees a stale registration left by a view rebuild (the view's `composite_texture()` changed);
/// * returns `false` when no view exists yet, the device is not the editor's, or the host is not
///   installed (the caller then falls back to the CPU presentation copy).
pub fn ensure_native_present_registration(
    state: &mut Viewport3dResidentState,
    host: &egui_wgpu::RenderState,
    render_device: Option<&WgpuRenderDevice>,
) -> bool {
    let Some(editor) = render_device else {
        state.tessera_native_present_error =
            Some("editor has no live wgpu device for the Tessera native texture registration".into());
        return false;
    };
    let Some(editor_device) = editor.device() else {
        state.tessera_native_present_error =
            Some("editor has no live wgpu device for the Tessera native texture registration".into());
        return false;
    };
    if host.instance != *editor.instance() || host.device != *editor_device {
        state.tessera_native_present_error = Some(
            "egui-wgpu host renderer is not on the editor's wgpu device; CPU presentation copy \
             remains active"
                .into(),
        );
        return false;
    }
    if state.tessera_native_present_tex.is_some() {
        return true;
    }
    let Some(texture) = state
        .tessera_view
        .as_ref()
        .and_then(|view| view.composite_texture())
    else {
        return false;
    };
    let texture_view = texture.create_view(&eframe::wgpu::TextureViewDescriptor::default());
    let mut renderer = host.renderer.write();
    if let Some(old) = state.tessera_native_present_stale.take() {
        // The old bridge texture was dropped on rebuild; drop the egui-wgpu binding for it.
        renderer.free_texture(&old);
        state.tessera_native_present_releases =
            state.tessera_native_present_releases.saturating_add(1);
    }
    let id = renderer.register_native_texture(
        &host.device,
        &texture_view,
        eframe::wgpu::FilterMode::Linear,
    );
    drop(renderer);
    state.tessera_native_present_tex = Some(id);
    state.tessera_native_present_registrations =
        state.tessera_native_present_registrations.saturating_add(1);
    state.tessera_native_present_error = None;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::EditorWorkspace;
    use crate::tabs::viewport_3d::ViewMode3D;
    use crate::tabs::viewport_3d::with_viewport_resident_state;
    use bevy_math::Vec3;
    use eframe::egui;
    use eframe::wgpu;
    use foreplay_ir::{EditorCommand, IrNode, IrValue};

    /// A manual same-device `egui_wgpu::RenderState`: the renderer is built on the **editor's**
    /// device/queue and the state is structurally the eframe one (same public fields).
    fn same_device_render_state(device: &WgpuRenderDevice) -> egui_wgpu::RenderState {
        let wgpu_device = device.device().expect("editor wgpu device").clone();
        let queue = device.queue().expect("editor wgpu queue").clone();
        let adapter = device.adapter().expect("editor wgpu adapter").clone();
        let instance = device.instance().clone();
        let target_format = wgpu::TextureFormat::Rgba8Unorm;
        let renderer = egui_wgpu::Renderer::new(&wgpu_device, target_format, Default::default());
        egui_wgpu::RenderState {
            adapter: adapter.clone(),
            available_adapters: vec![adapter],
            instance,
            device: wgpu_device,
            queue,
            target_format,
            renderer: Arc::new(egui::epaint::mutex::RwLock::new(renderer)),
            surface_config: egui_wgpu::SurfaceConfig::HIGH_THROUGHPUT,
        }
    }

    fn add_sphere_node(app: &mut ForeplayEditorApp) {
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
        let mut node = IrNode {
            id,
            name: "TesseraEframeHostSphere".into(),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        };
        node.properties.insert(
            "polyamour_primitive".into(),
            IrValue::String("Sphere".into()),
        );
        app.execute_command(EditorCommand::InsertNode { node });
    }

    /// Offscreen target for the whole editor UI, using the same `RenderState.renderer` the
    /// editor's viewport path registers the native texture with.
    struct OffscreenUi {
        target: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    }

    impl OffscreenUi {
        fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("tessera_eframe_host_test_ui_target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            Self {
                target,
                view,
                width,
                height,
            }
        }

        /// One real editor UI frame through the production `render_ui`, rasterized offscreen.
        fn frame(
            &self,
            ctx: &egui::Context,
            app: &mut ForeplayEditorApp,
            state: &egui_wgpu::RenderState,
            step: u32,
        ) -> Result<(), String> {
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [self.width, self.height],
                pixels_per_point: 1.0,
            };
            let rect =
                egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(self.width as f32, self.height as f32));
            let input = egui::RawInput {
                screen_rect: Some(rect),
                time: Some(f64::from(step) / 60.0),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| app.render_ui(ui));
            {
                let mut renderer = state.renderer.write();
                for (id, deltas) in out.textures_delta.set.drain() {
                    for delta in deltas {
                        renderer.update_texture(&state.device, &state.queue, id, &delta);
                    }
                }
            }
            out.textures_delta.clear();
            let jobs = ctx.tessellate(out.shapes, screen.pixels_per_point);
            let mut encoder = state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("tessera_eframe_host_test_ui_encoder"),
                });
            let mut renderer = state.renderer.write();
            let extra = renderer.update_buffers(
                &state.device,
                &state.queue,
                &mut encoder,
                &jobs,
                &screen,
            );
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tessera_eframe_host_test_ui_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
            }
            drop(renderer);
            state
                .queue
                .submit(extra.into_iter().chain([encoder.finish()]));
            Ok(())
        }

        fn read_back(&self, state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
            let row_bytes = (self.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let readback = state.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tessera_eframe_host_test_ui_readback"),
                size: u64::from(self.height) * u64::from(row_bytes),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("tessera_eframe_host_test_ui_readback_encoder"),
                });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.target,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row_bytes),
                        rows_per_image: Some(self.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            state.queue.submit(Some(encoder.finish()));
            let slice = readback.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            state
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| format!("readback poll failed: {e:?}"))?;
            receiver
                .recv()
                .map_err(|e| format!("readback channel closed: {e}"))?
                .map_err(|e| format!("readback map failed: {e:?}"))?;
            let rgba = slice
                .get_mapped_range()
                .map_err(|e| format!("readback mapped range failed: {e:?}"))?
                .chunks_exact(row_bytes as usize)
                .flat_map(|row| row[..self.width as usize * 4].iter().copied())
                .collect();
            readback.unmap();
            Ok(rgba)
        }
    }

    #[test]
    fn stock_host_same_device_registration_measures_zero_copy_frames() {
        let mut app = ForeplayEditorApp::new("TesseraEframeHostTest");
        let Some(editor_gpu) = app.render_device.as_ref() else {
            eprintln!("skipping: editor has no wgpu device");
            return;
        };
        if editor_gpu
            .adapter()
            .map_or(true, |a| a.get_info().device_type == wgpu::DeviceType::Cpu)
        {
            eprintln!("skipping: only a CPU wgpu adapter is available");
            return;
        }
        app.set_workspace(EditorWorkspace::Workspace3D);
        add_sphere_node(&mut app);
        app.camera_3d = crate::camera::Camera3D {
            yaw: -0.62,
            pitch: 0.30,
            distance: 3.5,
            target: Vec3::new(0.0, 0.0, 0.0),
            fov_y: 52.0_f32.to_radians(),
        };
        app.view_mode_3d = ViewMode3D::TesseraVisBuf;

        let host = {
            let editor_gpu = app.render_device.as_ref().expect("editor has wgpu device");
            same_device_render_state(editor_gpu)
        };
        {
            let editor_device = app
                .render_device
                .as_ref()
                .and_then(|d| d.device())
                .expect("editor device")
                .clone();
            assert_eq!(
                host.device, editor_device,
                "the host renderer must be built on the editor's own device"
            );
        }
        app.install_tessera_egui_wgpu_host(&host)
            .expect("same-device host installs");
        assert!(app.tessera_egui_wgpu_host.is_some());

        // A renderer built on a different device (its own instance) must be rejected and must not
        // clear the working host. (`wgpu::Device` PartialEq alone is not enough here: device ids
        // are only unique within one instance, so the install checks the instance identity too.)
        let other_device = WgpuRenderDevice::new_or_fallback();
        if other_device.device().is_some() {
            let wrong = same_device_render_state(&other_device);
            assert!(
                app.install_tessera_egui_wgpu_host(&wrong).is_err(),
                "a renderer on another wgpu device must be rejected"
            );
            assert!(app.tessera_egui_wgpu_host.is_some());
        }

        let ctx = egui::Context::default();
        crate::worldcraft::install_icons(&ctx);
        let (width, height) = (1280u32, 720u32);
        let ui = OffscreenUi::new(&host.device, width, height);
        let frames = 4u32;

        for step in 0..frames {
            ui.frame(&ctx, &mut app, &host, step)
                .expect("headless editor UI frame renders");
        }

        let facts = with_viewport_resident_state(&ctx, app.render_device.as_ref(), |state| {
            let view = state.tessera_view.as_ref()?;
            Some((
                state.tessera_view_builds,
                view.frames_rendered,
                view.presentation_readbacks,
                view.zero_copy_present_frames,
                state.tessera_native_present_tex.is_some(),
                state.tessera_native_present_registrations,
                state.tessera_native_present_releases,
                state.tessera_native_present_error.clone(),
            ))
        })
        .expect("the editor viewport must have built a Tessera VisBuf view");
        let (
            builds,
            frames_rendered,
            presentation_readbacks,
            zero_copy_present_frames,
            has_native_tex,
            registrations,
            releases,
            native_error,
        ) = facts;

        eprintln!(
            "tessera eframe host: builds={builds} frames={frames_rendered} \
             presentation_readbacks={presentation_readbacks} \
             zero_copy_present_frames={zero_copy_present_frames} registrations={registrations}"
        );
        assert_eq!(builds, 1, "one persistent Tessera view across the 4 frames");
        assert_eq!(frames_rendered, frames as u64);
        assert_eq!(
            presentation_readbacks, 1,
            "only the first frame (view creation/registration) uses the CPU copy"
        );
        assert_eq!(
            zero_copy_present_frames,
            u64::from(frames - 1),
            "every frame after the registration is zero-copy"
        );
        assert!(has_native_tex, "the bridge texture was registered natively");
        assert_eq!(registrations, 1);
        assert_eq!(releases, 0);
        assert_eq!(native_error, None);

        // The native texture is actually painted in the whole-editor UI: the final offscreen
        // screenshot must contain the rendered viewport (non-black / non-background pixels).
        let rgba = ui.read_back(&host).expect("read back the final editor UI frame");
        assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);
        let non_dark = rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 24 || px[1] > 24 || px[2] > 24)
            .count();
        assert!(
            non_dark > 10_000,
            "final same-device UI screenshot has too few lit pixels: {non_dark}"
        );
    }
}
