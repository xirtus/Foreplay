//! Foreplay Game Engine Editor Executable (`foreplay-editor` / `Foreplay`).
//!
//! Smart dual-mode entrypoint:
//! - Desktop App Launch (when invoked as `Foreplay` inside macOS `Foreplay.app` or Linux AppDir,
//!   or when `--gui` / `FOREPLAY_GUI=1` is passed): Launches the native desktop `eframe` IDE window
//!   with embedded Studio Obsidian & Chroma app icon, Wayland/X11 `app_id`, and optional project or scene file open.
//! - `--new-game DIR [NAME]` or `Game.fpproject` opens the game launcher. Add `--gui` to edit and run.
//! - CLI / CI Smoke Mode (default when invoked as `foreplay-editor` without `--gui`, or whenever
//!   `--headless` / `--smoke-test` is passed): Executes full headless verification across all 8 IDE workspaces,
//!   7 bottom docks, and 5 modal dialogs, and exits 0 cleanly.

mod persona_entry;

use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use bevy_math::Vec3;
use egui_dock::{DockState, NodeIndex};
use foreplay_editor::bottom_panel::BottomPanelTab;
use foreplay_editor::modals::ActiveModal;
use foreplay_editor::tabs::{EditorTab, viewport_3d::ViewMode3D};
use foreplay_editor::worldcraft::WorkspaceShell;
use foreplay_editor::{EditorWorkspace, ForeplayEditorApp};
use foreplay_ir::{IrScene, IrValue, flora_recipe::FloraRecipe};

/// Synthesizes the 64x64 RGBA8 "Studio Obsidian & Chroma" window/dock icon.
fn build_studio_icon_rgba64() -> egui::IconData {
    let size: usize = 64;
    let mut rgba = vec![0u8; size * size * 4];
    let center = (size as f32 - 1.0) * 0.5;

    for y in 0..size {
        for x in 0..size {
            let fx = x as f32;
            let fy = y as f32;
            let dx = (fx - center).abs();
            let dy = (fy - center).abs();

            // Squircle superellipse mask (macOS / modern Linux icon silhouette)
            let nx = dx / 29.5;
            let ny = dy / 29.5;
            let r4 = nx.powi(4) + ny.powi(4);
            if r4 > 1.0 {
                continue;
            }
            let edge_aa = ((1.0 - r4) * 14.0).clamp(0.0, 1.0);

            // Deep Studio Obsidian base (#0D0F14 -> #171B26 radial glow)
            let radial = ((fx - center).hypot(fy - center) / 32.0).clamp(0.0, 1.0);
            let mut r = 13.0 + (1.0 - radial) * 16.0;
            let mut g = 15.0 + (1.0 - radial) * 20.0;
            let mut b = 20.0 + (1.0 - radial) * 32.0;

            // Subtle jewel-chroma border rim
            if r4 > 0.82 {
                let rim = ((r4 - 0.82) / 0.18).clamp(0.0, 1.0);
                let angle = (fy - center).atan2(fx - center);
                let cyan_mix = (angle.cos() * 0.5 + 0.5).clamp(0.0, 1.0);
                r += rim * (56.0 * cyan_mix + 236.0 * (1.0 - cyan_mix));
                g += rim * (189.0 * cyan_mix + 72.0 * (1.0 - cyan_mix));
                b += rim * (248.0 * cyan_mix + 153.0 * (1.0 - cyan_mix));
            }

            // Stylized Chroma Play-Prism triangle in the center
            let px = (fx - 22.0) / 23.0;
            let py = (fy - center) / 18.0;
            if (0.0..=1.0).contains(&px) && py.abs() <= (1.0 - px * 0.92) {
                let t = px.clamp(0.0, 1.0);
                let v = (py * 0.5 + 0.5).clamp(0.0, 1.0);
                // Gradient: Electric Cyan (#38BDF8) -> Vivid Violet (#A855F7) -> Warm Amber (#F59E0B)
                r = 56.0 * (1.0 - t) + 168.0 * t + 70.0 * v * t;
                g = 189.0 * (1.0 - t) + 85.0 * t + 65.0 * (1.0 - v);
                b = 248.0 * (1.0 - t * 0.65) + 40.0 * (1.0 - v);
            }

            let idx = (y * size + x) * 4;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = (edge_aa * 255.0) as u8;
        }
    }

    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

fn should_launch_desktop_gui(args: &[String], persona_entry: bool) -> bool {
    if args
        .iter()
        .any(|a| a == "--headless" || a == "--smoke-test")
    {
        return false;
    }
    if persona_entry
        || args
            .iter()
            .any(|a| a == "--gui" || a == "--flora-workspace")
    {
        return true;
    }
    if env::var("FOREPLAY_GUI")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return true;
    }
    // When packaged as macOS `Foreplay.app/Contents/MacOS/Foreplay` or Linux desktop binary `Foreplay`,
    // double-clicking launches the binary without CLI flags — open the Studio GUI automatically!
    if let Ok(exe_path) = env::current_exe() {
        let path_str = exe_path.to_string_lossy();
        if path_str.contains(".app/Contents/MacOS/") {
            return true;
        }
        if let Some(stem) = exe_path.file_stem().and_then(|s| s.to_str())
            && stem.eq_ignore_ascii_case("foreplay")
        {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------------------------
// Wave I G3o — real eframe window capture of the same-device Tessera VisBuf zero-copy present.
//
// `FOREPLAY_VIEW_MODE_3D` selects the 3D viewport mode the desktop editor opens in (for example
// `tessera-visbuf`). `FOREPLAY_WINDOW_CAPTURE_DIR` turns on a one-shot window probe: once the
// real eframe window has presented at least N TesseraVisBuf frames through the installed
// same-device egui-wgpu host, the probe asks eframe for a screenshot of the window's presented
// surface (`ViewportCommand::Screenshot` -> egui-wgpu surface readback -> `Event::Screenshot`),
// writes the PNG + a JSON receipt and closes the window. No OS screen-recording permission and
// no private API is used: this is the normal eframe/wgpu window render path.
//
// Only active when those environment variables are set; a normal `--gui` launch is unchanged.
// ---------------------------------------------------------------------------------------------

fn parse_view_mode_3d(value: &str) -> Result<ViewMode3D, String> {
    let key: String = value
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match key.as_str() {
        "litnormal" => Ok(ViewMode3D::LitNormal),
        "litpbragx" | "pbr" | "agx" => Ok(ViewMode3D::LitPbrAgx),
        "tessera" | "tesseravisbuf" | "visbuf" => Ok(ViewMode3D::TesseraVisBuf),
        "tesseradag" | "tesseragpudriven" | "tesseravisbufgpudriven" | "gpudriven" => {
            Ok(ViewMode3D::TesseraVisBufGpuDriven)
        }
        "unshaded" => Ok(ViewMode3D::Unshaded),
        "wireframe" => Ok(ViewMode3D::Wireframe),
        "overdraw" => Ok(ViewMode3D::Overdraw),
        "collision" => Ok(ViewMode3D::Collision),
        "foliagelods" => Ok(ViewMode3D::FoliageLods),
        "windvectors" => Ok(ViewMode3D::WindVectors),
        _ => Err(format!(
            "unknown 3D view mode {value:?}; expected one of lit-normal, lit-pbr-agx, \
             tessera-visbuf, tessera-gpu-driven, unshaded, wireframe, overdraw, collision, \
             foliage-lods, wind-vectors"
        )),
    }
}

fn view_mode_3d_from_env() -> Result<Option<ViewMode3D>, String> {
    match env::var("FOREPLAY_VIEW_MODE_3D") {
        Ok(value) if !value.trim().is_empty() => Ok(Some(parse_view_mode_3d(&value)?)),
        _ => Ok(None),
    }
}

/// Wave I G3o retry: which deterministic probe scene the window capture adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowCaptureScene {
    /// The original gate-style scene: one Polyamour Sphere + the Wave E/F camera.
    GateSphere,
    /// Wave L G3w's persistent 1M-triangle displaced sphere (`700 x 720`, radius 5.0 m) with
    /// the 1M proof camera, for the GPU-driven VisBuf window capture.
    Tessera1m,
}

fn parse_window_capture_scene(value: &str) -> Result<WindowCaptureScene, String> {
    let key: String = value
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match key.as_str() {
        "gate" | "gatesphere" | "sphere" => Ok(WindowCaptureScene::GateSphere),
        "tessera1m" | "tessera1msphere" | "1m" | "million"
        | "tesseradisplacedsphere1m" | "displacedsphere1m" => Ok(WindowCaptureScene::Tessera1m),
        _ => Err(format!(
            "unknown FOREPLAY_WINDOW_CAPTURE_SCENE {value:?}; expected gate-sphere or tessera-1m"
        )),
    }
}

#[derive(Clone)]
struct WindowCaptureConfig {
    dir: std::path::PathBuf,
    zero_copy_frames: u64,
    timeout: std::time::Duration,
    hold: std::time::Duration,
    scene: WindowCaptureScene,
}

fn window_capture_config_from_env() -> Result<Option<WindowCaptureConfig>, String> {
    let dir = match env::var_os("FOREPLAY_WINDOW_CAPTURE_DIR") {
        Some(value) if !value.is_empty() => std::path::PathBuf::from(value),
        _ => return Ok(None),
    };
    let number = |name: &str, default: u64| -> Result<u64, String> {
        match env::var(name) {
            Ok(value) if !value.trim().is_empty() => value
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{name} must be an unsigned integer, got {value:?}")),
            _ => Ok(default),
        }
    };
    Ok(Some(WindowCaptureConfig {
        dir,
        zero_copy_frames: number("FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES", 3)?.max(1),
        timeout: std::time::Duration::from_millis(
            number("FOREPLAY_WINDOW_CAPTURE_TIMEOUT_MS", 60_000)?.max(1_000),
        ),
        hold: std::time::Duration::from_millis(number("FOREPLAY_WINDOW_CAPTURE_HOLD_MS", 0)?),
        scene: match env::var("FOREPLAY_WINDOW_CAPTURE_SCENE") {
            Ok(value) if !value.trim().is_empty() => parse_window_capture_scene(&value)?,
            _ => WindowCaptureScene::GateSphere,
        },
    }))
}

struct WindowCaptureOutcome {
    ok: bool,
    message: String,
}

/// Counts `wgpu::CurrentSurfaceTexture` outcomes reported to eframe's
/// `WgpuConfiguration::on_surface_status` callback in the real window. The callback is only
/// called for non-success outcomes (`Occluded`, `Outdated`, `Lost`, …).
#[derive(Default)]
struct SurfaceStatusTally {
    occluded: u64,
    other: u64,
    last: Option<String>,
}

/// Counters/facts read once per presented editor frame from the resident viewport state and the
/// installed eframe host render state.
#[derive(Clone)]
struct WindowHostSnapshot {
    adapter_name: String,
    adapter_backend: String,
    adapter_device_type: String,
    target_format: String,
    host_installed: bool,
    instance_same: bool,
    adapter_same: bool,
    device_same: bool,
    queue_same: bool,
    tessera_view_builds: u32,
    view_available: bool,
    frames_rendered: u64,
    presentation_readbacks: u64,
    zero_copy_present_frames: u64,
    view_width: u32,
    view_height: u32,
    scene_digest: u64,
    native_present_tex_set: bool,
    registrations: u32,
    releases: u32,
    native_present_error: Option<String>,
    tessera_view_error: Option<String>,
    scene_counts: Option<serde_json::Value>,
    dispatch_counts: Option<serde_json::Value>,
    last_submit_ms: f64,
    view_adapter_name: String,
    vram: Option<serde_json::Value>,
    validation_render_scopes: u64,
    validation_render_error: Option<String>,
    // Wave J G3s / Wave L G3w GPU-driven VisBuf view (ViewMode3D::TesseraVisBufGpuDriven).
    gpu_driven_view_available: bool,
    gpu_driven_view_builds: u32,
    gpu_driven_view_width: u32,
    gpu_driven_view_height: u32,
    gpu_driven_frames_rendered: u64,
    gpu_driven_presentation_readbacks: u64,
    gpu_driven_draw_only_frames: u64,
    gpu_driven_view_error: Option<String>,
    gpu_driven_tex_set: bool,
    gpu_driven_native_present_tex_set: bool,
    gpu_driven_native_present_registrations: u32,
    gpu_driven_native_present_releases: u32,
    gpu_driven_native_present_error: Option<String>,
    gpu_driven_scene_counts: Option<serde_json::Value>,
    gpu_driven_dispatch_counts: Option<serde_json::Value>,
    gpu_driven_validation_render_scopes: u64,
    gpu_driven_validation_render_error: Option<String>,
    gpu_driven_validation_creation_error: Option<String>,
}

fn snapshot_window_host_state(
    ctx: &egui::Context,
    app: &ForeplayEditorApp,
) -> WindowHostSnapshot {
    let adapter_info = app
        .render_device
        .as_ref()
        .and_then(|device| device.adapter())
        .map(|adapter| adapter.get_info());
    let (host_installed, instance_same, adapter_same, device_same, queue_same) =
        match (app.tessera_egui_wgpu_host.as_ref(), app.render_device.as_ref()) {
            (Some(host), Some(editor)) => (
                true,
                host.instance == *editor.instance(),
                editor.adapter().is_some_and(|a| host.adapter == *a),
                editor.device().is_some_and(|d| host.device == *d),
                editor.queue().is_some_and(|q| host.queue == *q),
            ),
            _ => (false, false, false, false, false),
        };
    foreplay_editor::tabs::viewport_3d::with_viewport_resident_state(
        ctx,
        app.render_device.as_ref(),
        |state| {
            let view = state.tessera_view.as_ref();
            let gd = state.tessera_gpu_driven_view.as_ref();
            let dispatch = view.map(|v| v.dispatch_counts());
            let vram = view.map(|v| v.vram_stats());
            WindowHostSnapshot {
                adapter_name: adapter_info
                    .as_ref()
                    .map(|info| info.name.clone())
                    .unwrap_or_default(),
                adapter_backend: adapter_info
                    .as_ref()
                    .map(|info| format!("{:?}", info.backend))
                    .unwrap_or_default(),
                adapter_device_type: adapter_info
                    .as_ref()
                    .map(|info| format!("{:?}", info.device_type))
                    .unwrap_or_default(),
                target_format: app
                    .tessera_egui_wgpu_host
                    .as_ref()
                    .map(|host| format!("{:?}", host.target_format))
                    .unwrap_or_default(),
                host_installed,
                instance_same,
                adapter_same,
                device_same,
                queue_same,
                tessera_view_builds: state.tessera_view_builds,
                view_available: view.is_some(),
                frames_rendered: view.map_or(0, |v| v.frames_rendered),
                presentation_readbacks: view.map_or(0, |v| v.presentation_readbacks),
                zero_copy_present_frames: view.map_or(0, |v| v.zero_copy_present_frames),
                view_width: view.map_or(0, |v| v.width),
                view_height: view.map_or(0, |v| v.height),
                scene_digest: view.map_or(0, |v| v.scene_digest),
                native_present_tex_set: state.tessera_native_present_tex.is_some(),
                registrations: state.tessera_native_present_registrations,
                releases: state.tessera_native_present_releases,
                native_present_error: state.tessera_native_present_error.clone(),
                tessera_view_error: state.tessera_view_error.clone(),
                scene_counts: view.map(|v| {
                    serde_json::json!({
                        "draw_items": v.counts.draw_items,
                        "instances": v.counts.instances,
                        "clusters": v.counts.clusters,
                        "triangles": v.counts.triangles,
                        "cluster_vertices": v.counts.cluster_vertices,
                        "source_vertices": v.counts.source_vertices,
                    })
                }),
                dispatch_counts: dispatch.map(|d| {
                    serde_json::json!({
                        "clear_workgroups": d.clear_workgroups,
                        "raster_workgroups": d.raster_workgroups,
                        "finalize_workgroups": d.finalize_workgroups,
                        "shade_workgroups": d.shade_workgroups,
                        "composite_vertices": d.composite_vertices,
                        "composite_instances": d.composite_instances,
                        "hw_fallback_indirect": d.hw_fallback_indirect,
                    })
                }),
                last_submit_ms: view.map_or(0.0, |v| v.last_submit_ms),
                view_adapter_name: view.map_or_else(String::new, |v| v.adapter_name.clone()),
                vram: vram.map(|s| {
                    serde_json::json!({
                        "uncompressed_vertex_buffer_bytes": s.uncompressed_vertex_buffer_bytes,
                        "compressed_geometry_bytes": s.compressed_geometry_bytes,
                        "equivalent_uncompressed_bytes": s.equivalent_uncompressed_bytes,
                        "compression_ratio": s.compression_ratio,
                    })
                }),
                validation_render_scopes: view.map_or(0, |v| v.validation_render_scopes),
                validation_render_error: view.and_then(|v| v.validation_render_error.clone()),
                gpu_driven_view_available: gd.is_some(),
                gpu_driven_view_builds: state.tessera_gpu_driven_view_builds,
                gpu_driven_view_width: gd.map_or(0, |v| v.width),
                gpu_driven_view_height: gd.map_or(0, |v| v.height),
                gpu_driven_frames_rendered: gd.map_or(0, |v| v.frames_rendered),
                gpu_driven_presentation_readbacks: gd.map_or(0, |v| v.presentation_readbacks),
                gpu_driven_draw_only_frames: gd.map_or(0, |v| v.draw_only_frames),
                gpu_driven_view_error: state.tessera_gpu_driven_view_error.clone(),
                gpu_driven_tex_set: state.tessera_gpu_driven_view_tex.is_some(),
                gpu_driven_native_present_tex_set: state
                    .tessera_gpu_driven_native_present_tex
                    .is_some(),
                gpu_driven_native_present_registrations: state
                    .tessera_gpu_driven_native_present_registrations,
                gpu_driven_native_present_releases: state
                    .tessera_gpu_driven_native_present_releases,
                gpu_driven_native_present_error: state
                    .tessera_gpu_driven_native_present_error
                    .clone(),
                gpu_driven_scene_counts: gd.map(|v| {
                    serde_json::json!({
                        "draw_items": v.counts.draw_items,
                        "instances": v.counts.instances,
                        "source_vertices": v.counts.source_vertices,
                        "source_triangles": v.counts.source_triangles,
                        "dag_clusters": v.counts.dag_clusters,
                        "dag_lod_count": v.counts.dag_lod_count,
                        "dag_clusters_per_lod": v.counts.dag_clusters_per_lod,
                        "dag_triangles_per_lod": v.counts.dag_triangles_per_lod,
                        "dag_total_cluster_triangles": v.counts.dag_total_cluster_triangles,
                        "dag_edges": v.counts.dag_edges,
                        "dag_roots": v.counts.dag_roots,
                        "dag_leaves": v.counts.dag_leaves,
                    })
                }),
                gpu_driven_dispatch_counts: gd.map(|v| {
                    let d = &v.last_dispatch;
                    serde_json::json!({
                        "clear_workgroups": d.clear_workgroups,
                        "raster_workgroups": d.raster_workgroups,
                        "finalize_workgroups": d.finalize_workgroups,
                        "shade_workgroups": d.shade_workgroups,
                        "composite_vertices": d.composite_vertices,
                        "composite_instances": d.composite_instances,
                        "hw_fallback_indirect": d.hw_fallback_indirect,
                        "hw_render_pass_indirect": d.hw_render_pass_indirect,
                        "hw_render_pass_draw_indirect_calls": d.hw_render_pass_draw_indirect_calls,
                        "raster_indirect": d.raster_indirect,
                    })
                }),
                gpu_driven_validation_render_scopes: gd.map_or(0, |v| v.validation_render_scopes),
                gpu_driven_validation_render_error: gd
                    .and_then(|v| v.validation_render_error.clone()),
                gpu_driven_validation_creation_error: gd
                    .and_then(|v| v.validation_creation_error.clone()),
            }
        },
    )
}

/// Deterministic probe scene for the window probe.
///
/// - `GateSphere`: one real Polyamour sphere and the camera used by the Wave E/F captures, so
///   the actual window's TesseraVisBuf view has geometry.
/// - `Tessera1m`: Wave L G3w's persistent 1M-triangle displaced sphere, inserted as a normal
///   `IrScene` `MeshInstance3D` node through `EditorCommand::InsertNode` (parameters only, no
///   mesh arrays), with the 1M proof's camera (yaw π/2, distance 58.041, fov 15°).
fn add_tessera_window_capture_scene(app: &mut ForeplayEditorApp, scene: WindowCaptureScene) {
    use foreplay_ir::{EditorCommand, IrNode, NodeId};
    if scene == WindowCaptureScene::Tessera1m {
        // The GPU-driven hierarchical culler traverses ONE ClusteredMesh per view (multi-mesh
        // hierarchy traversal is not implemented: a second distinct geometry is rejected with
        // "draw item N has different geometry than draw item 0"). The starter scene contains
        // several meshes, so the 1M capture starts from an empty active scene exactly like the
        // Wave L G3w 1M example (ForeplayEditorApp::new -> IrScene::new) and then adds only the
        // persistent 1M displaced-sphere node through EditorCommand::InsertNode.
        app.session.tree.active_scene = IrScene::new("Tessera 1M Window Capture");
        app.selected_node = None;
    }
    let id = NodeId {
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
    let node = match scene {
        WindowCaptureScene::GateSphere => {
            let mut node = IrNode {
                id,
                name: "TesseraWindowCaptureSphere".into(),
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
            node
        }
        WindowCaptureScene::Tessera1m => {
            foreplay_editor::tessera_gpu_driven_view::tessera_gpu_driven_1m_scene_node(id)
        }
    };
    app.execute_command(EditorCommand::InsertNode { node });
    app.selected_node = None;
    app.set_workspace(EditorWorkspace::Workspace3D);
    app.camera_3d = match scene {
        WindowCaptureScene::GateSphere => foreplay_editor::camera::Camera3D {
            yaw: -0.62,
            pitch: 0.30,
            distance: 3.5,
            target: Vec3::ZERO,
            fov_y: 52.0_f32.to_radians(),
        },
        WindowCaptureScene::Tessera1m => foreplay_editor::camera::Camera3D {
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.0,
            distance: 58.041,
            target: Vec3::ZERO,
            fov_y: 15.0_f32.to_radians(),
        },
    };
}

struct ScreenShotFacts {
    file_name: String,
    width: u32,
    height: u32,
    bytes: usize,
    lit_pixels: usize,
    non_black_pixels: usize,
    distinct_colors: usize,
    mean_rgb: [f64; 3],
}

/// Wraps `ForeplayEditorApp` inside the real `eframe::run_native` window. When the capture env
/// is set it drives the one-shot window screenshot probe; otherwise it is a pass-through.
struct WindowProbeApp {
    inner: ForeplayEditorApp,
    capture: Option<WindowCaptureConfig>,
    outcome: Arc<std::sync::Mutex<Option<WindowCaptureOutcome>>>,
    surface_status: Arc<std::sync::Mutex<SurfaceStatusTally>>,
    started: std::time::Instant,
    ui_passes: u64,
    logic_calls: u64,
    verbose: bool,
    window_info: Option<serde_json::Value>,
    history: Vec<serde_json::Value>,
    requested_snapshot: Option<WindowHostSnapshot>,
    requested_at_pass: u64,
    requested_at_ms: f64,
    screenshot_received_ms: Option<f64>,
    received_at_pass: u64,
    close_at: Option<std::time::Instant>,
    close_sent: bool,
    finished: bool,
    status: &'static str,
    receipt_path: Option<std::path::PathBuf>,
}

impl WindowProbeApp {
    fn new(
        inner: ForeplayEditorApp,
        capture: Option<WindowCaptureConfig>,
        outcome: Arc<std::sync::Mutex<Option<WindowCaptureOutcome>>>,
        surface_status: Arc<std::sync::Mutex<SurfaceStatusTally>>,
    ) -> Self {
        Self {
            inner,
            capture,
            outcome,
            surface_status,
            started: std::time::Instant::now(),
            ui_passes: 0,
            logic_calls: 0,
            verbose: env::var_os("FOREPLAY_WINDOW_CAPTURE_VERBOSE").is_some(),
            window_info: None,
            history: Vec::new(),
            requested_snapshot: None,
            requested_at_pass: 0,
            requested_at_ms: 0.0,
            screenshot_received_ms: None,
            received_at_pass: 0,
            close_at: None,
            close_sent: false,
            finished: false,
            status: "running",
            receipt_path: None,
        }
    }

    fn set_outcome(&self, ok: bool, message: String) {
        let mut guard = self
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(WindowCaptureOutcome { ok, message });
    }

    fn record_window_info(&mut self, frame: &eframe::Frame) {
        let Some(window) = frame.winit_window() else {
            return;
        };
        let inner = window.inner_size();
        let outer = window.outer_size();
        let monitor = window.current_monitor();
        self.window_info = Some(serde_json::json!({
            "title": window.title(),
            "inner_size_px": [inner.width, inner.height],
            "outer_size_px": [outer.width, outer.height],
            "scale_factor": window.scale_factor(),
            "is_visible": window.is_visible(),
            "monitor": monitor.as_ref().map(|m| serde_json::json!({
                "name": m.name(),
                "size_px": [m.size().width, m.size().height],
                "scale_factor": m.scale_factor(),
            })),
        }));
    }

    fn base_receipt(
        &self,
        snapshot: &WindowHostSnapshot,
        cfg: &WindowCaptureConfig,
    ) -> serde_json::Value {
        let surface_status = self
            .surface_status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let surface_status_json = serde_json::json!({
            "acquire_occluded_calls": surface_status.occluded,
            "acquire_other_status_calls": surface_status.other,
            "last_non_success_status": surface_status.last,
        });
        let host_same = snapshot.instance_same
            && snapshot.adapter_same
            && snapshot.device_same
            && snapshot.queue_same;
        let captured = self.status == "captured";
        let gpu_driven_mode = self.inner.view_mode_3d == ViewMode3D::TesseraVisBufGpuDriven;
        let gpu_driven_zero_copy_active = snapshot.host_installed
            && host_same
            && snapshot.gpu_driven_native_present_tex_set
            && snapshot.gpu_driven_draw_only_frames > 0
            && snapshot.gpu_driven_presentation_readbacks == 0;
        let zero_copy_verified = captured
            && snapshot.host_installed
            && host_same
            && if gpu_driven_mode {
                gpu_driven_zero_copy_active
            } else {
                snapshot.native_present_tex_set && snapshot.zero_copy_present_frames > 0
            };
        let gpu_driven_presented =
            snapshot.gpu_driven_native_present_tex_set || snapshot.gpu_driven_tex_set;
        let gpu_driven_captured = captured
            && gpu_driven_mode
            && snapshot.gpu_driven_frames_rendered > 0
            && gpu_driven_presented;
        let gpu_driven_scene_triangles = snapshot
            .gpu_driven_scene_counts
            .as_ref()
            .and_then(|counts| counts.get("source_triangles"))
            .and_then(|triangles| triangles.as_u64());
        let gpu_driven_1m_scene = cfg.scene == WindowCaptureScene::Tessera1m
            && gpu_driven_scene_triangles.is_some_and(|triangles| triangles >= 1_006_560);
        let gpu_driven_1m_captured = gpu_driven_captured && gpu_driven_1m_scene;
        let occluded_calls = surface_status.occluded;
        let mut limitations: Vec<String> = Vec::new();
        if captured {
            limitations.push("Captured by eframe/egui-wgpu's own in-window screenshot: egui::ViewportCommand::Screenshot -> egui-wgpu readback of the rendered window surface texture, delivered as egui::Event::Screenshot; not an OS-level desktop screenshot.".to_string());
            limitations.push(format!("capture_host.surface_status.acquire_occluded_calls={occluded_calls} counts every non-success surface acquire observed during this run (for example the first frames before the capture window was frontmost). The capture only commits after a successful surface acquire and a delivered screenshot."));
            limitations.push("Counters are per editor UI pass (egui may run more than one pass per presented window frame); they show the production draw path was reached, not a timing measurement.".to_string());
            if gpu_driven_mode {
                if gpu_driven_zero_copy_active {
                    limitations.push("ViewMode3D::TesseraVisBufGpuDriven presents through the same-device egui-wgpu native TextureId zero-copy bridge (0 CPU presentation readbacks).".to_string());
                } else {
                    limitations.push("ViewMode3D::TesseraVisBufGpuDriven fell back to the editor's CPU presentation copy (composite texture -> ColorImage -> egui TextureHandle) instead of the same-device zero-copy bridge.".to_string());
                }
                limitations.push("The GPU-driven scene is an empty active IrScene plus one persistent MeshInstance3D node inserted with EditorCommand::InsertNode (polyamour_primitive=tessera_displaced_sphere, 700x720, radius 5.0); the starter scene was cleared because the hierarchical culler traverses one shared ClusteredMesh per view (a second distinct geometry is rejected). No frame_input.draw_items injection. Not a general scene or a timing measurement; t01_closed remains false.".to_string());
            } else {
                limitations.push("Only ViewMode3D::TesseraVisBuf with the gate-style Polyamour sphere scene is exercised; the 1M GPU-driven window capture is a separate receipt.".to_string());
            }
            limitations.push("The window was launched from a background terminal session; no interactive user input (menu/drag/focus) was given to the window.".to_string());
        } else if gpu_driven_mode {
            limitations.push(format!("TIMEOUT: no egui::Event::Screenshot arrived within the window capture timeout (surface_status.acquire_occluded_calls={occluded_calls}). This run does not verify any presented-frame capture."));
            limitations.push("t01_closed remains false.".to_string());
        } else {
            limitations.push(format!("TIMEOUT: no egui::Event::Screenshot arrived within the window capture timeout (surface_status.acquire_occluded_calls={occluded_calls}). A non-zero count means wgpu reported Occluded/other non-success surface acquires and egui-wgpu skipped the paint/present; g3o_actual_eframe_window_zero_copy_verified is false."));
            limitations.push("When a screenshot is captured it is eframe's own in-window screenshot (egui-wgpu readback of the rendered window surface texture), not an OS-level desktop screenshot.".to_string());
            limitations.push("Counters are per editor UI pass; they show the production draw path was reached, not a timing measurement.".to_string());
            limitations.push("Only ViewMode3D::TesseraVisBuf with the gate-style Polyamour sphere scene is exercised in this receipt. t01_closed remains false.".to_string());
        }
        serde_json::json!({
            "schema": "foreplay.tessera_eframe_window.v1",
            "date": "2026-12-22",
            "mode": if gpu_driven_mode {
                "ENGINE R&D / Track X / Wave I G3o retry + Wave J G3s/Wave L G3w (actual eframe window, ViewMode3D::TesseraVisBufGpuDriven, persistent 1M displaced sphere)"
            } else {
                "ENGINE R&D / Track X convergence / Wave I G3o (actual eframe window, same-device Tessera VisBuf zero-copy present)"
            },
            "status": self.status,
            "elapsed_ms": self.started.elapsed().as_secs_f64() * 1000.0,
            "adapter": {
                "device_adapter_name": snapshot.adapter_name,
                "backend": snapshot.adapter_backend,
                "device_type": snapshot.adapter_device_type,
                "tessera_view_adapter_name": snapshot.view_adapter_name,
                "window_surface_target_format": snapshot.target_format,
            },
            "capture_host": {
                "actual_eframe_window": self.ui_passes > 0 && self.window_info.is_some(),
                "eframe_run_native": true,
                "window": self.window_info,
                "egui_ui_passes_in_window": self.ui_passes,
                "capture_env": {
                    "FOREPLAY_VIEW_MODE_3D": format!("{:?}", self.inner.view_mode_3d),
                    "FOREPLAY_WINDOW_CAPTURE_DIR": cfg.dir.to_string_lossy(),
                    "FOREPLAY_WINDOW_CAPTURE_ZERO_COPY_FRAMES": cfg.zero_copy_frames,
                    "FOREPLAY_WINDOW_CAPTURE_TIMEOUT_MS": cfg.timeout.as_millis() as u64,
                    "FOREPLAY_WINDOW_CAPTURE_HOLD_MS": cfg.hold.as_millis() as u64,
                    "FOREPLAY_WINDOW_CAPTURE_SCENE": match cfg.scene {
                        WindowCaptureScene::GateSphere => "gate-sphere",
                        WindowCaptureScene::Tessera1m => "tessera-1m",
                    },
                },
                "screenshot_requested_at_ui_pass": if self.requested_snapshot.is_some() { Some(self.requested_at_pass) } else { None },
                "screenshot_requested_at_ms": if self.requested_snapshot.is_some() { Some(self.requested_at_ms) } else { None },
                "screenshot_received_at_ui_pass": if self.screenshot_received_ms.is_some() { Some(self.received_at_pass) } else { None },
                "screenshot_received_at_ms": self.screenshot_received_ms,
                "requested_snapshot_present": self.requested_snapshot.is_some(),
                "screenshot_method": "egui::ViewportCommand::Screenshot -> eframe/egui-wgpu captures the window's rendered swapchain texture (output_frame.texture, after the egui render pass, before queue.present) and returns it as egui::Event::Screenshot { image: Arc<ColorImage> } on a later frame",
                "os_screen_recording_used": false,
                "surface_status": surface_status_json,
            },
            "handoff": {
                "setup_kind": "Existing",
                "instance_same": snapshot.instance_same,
                "adapter_same": snapshot.adapter_same,
                "device_same": snapshot.device_same,
                "queue_same": snapshot.queue_same,
                "host_install_ok": snapshot.host_installed,
                "where": "crates/foreplay-editor/src/main.rs: native_options.wgpu_options = existing_device_wgpu_configuration(app.render_device); app.install_tessera_egui_wgpu_host(cc.wgpu_render_state)",
            },
            "zero_copy": {
                "host_install_ok": snapshot.host_installed,
                "same_device_host": host_same,
                "registered_native_texture": snapshot.native_present_tex_set,
                "registrations": snapshot.registrations,
                "stale_registrations_released": snapshot.releases,
                "native_present_error": snapshot.native_present_error,
                "cpu_presentation_frames": snapshot.presentation_readbacks,
                "zero_copy_present_frames": snapshot.zero_copy_present_frames,
                "tessera_frames_rendered": snapshot.frames_rendered,
                "tessera_renderer_builds": snapshot.tessera_view_builds,
                "validation_render_scopes": snapshot.validation_render_scopes,
                "validation_render_error": snapshot.validation_render_error,
                "basis": "in the real eframe window: every editor UI pass reaching ViewMode3D::TesseraVisBuf after the first does render_and_composite only (render_tessera_visbuf_frame_gpu_only) and paints the egui-wgpu native TextureId registered for the same-device host; the first pass does the single labelled CPU presentation copy + register_native_texture",
            },
            "tessera_view": {
                "available": snapshot.view_available,
                "width": snapshot.view_width,
                "height": snapshot.view_height,
                "scene_digest": snapshot.scene_digest,
                "scene_counts": snapshot.scene_counts,
                "dispatch_counts": snapshot.dispatch_counts,
                "last_submit_ms": snapshot.last_submit_ms,
                "vram": snapshot.vram,
                "error": snapshot.tessera_view_error,
            },
            "gpu_driven_view": {
                "view_mode": "ViewMode3D::TesseraVisBufGpuDriven",
                "available": snapshot.gpu_driven_view_available,
                "builds": snapshot.gpu_driven_view_builds,
                "width": snapshot.gpu_driven_view_width,
                "height": snapshot.gpu_driven_view_height,
                "frames_rendered": snapshot.gpu_driven_frames_rendered,
                "presentation_readbacks": snapshot.gpu_driven_presentation_readbacks,
                "draw_only_frames": snapshot.gpu_driven_draw_only_frames,
                "texture_handle_set": snapshot.gpu_driven_tex_set,
                "registered_native_texture": snapshot.gpu_driven_native_present_tex_set,
                "native_present_registrations": snapshot.gpu_driven_native_present_registrations,
                "native_present_releases": snapshot.gpu_driven_native_present_releases,
                "native_present_error": snapshot.gpu_driven_native_present_error,
                "error": snapshot.gpu_driven_view_error,
                "scene_counts": snapshot.gpu_driven_scene_counts,
                "source_triangles": gpu_driven_scene_triangles,
                "dispatch_counts": snapshot.gpu_driven_dispatch_counts,
                "validation_render_scopes": snapshot.gpu_driven_validation_render_scopes,
                "validation_render_error": snapshot.gpu_driven_validation_render_error,
                "validation_creation_error": snapshot.gpu_driven_validation_creation_error,
                "basis": if gpu_driven_zero_copy_active {
                    "production editor UI passes in the real eframe window reaching ViewMode3D::TesseraVisBufGpuDriven: sync_scene_into_reusable_input -> render_tessera_gpu_driven_frame_gpu_only (cluster DAG cull + GPU-produced visbuf work items + indirect raster/shade/composite) -> same-device egui-wgpu native TextureId zero-copy present (0 CPU readbacks)."
                } else {
                    "production editor UI passes in the real eframe window reaching ViewMode3D::TesseraVisBufGpuDriven: sync_scene_into_reusable_input -> render_tessera_gpu_driven_frame (cluster DAG cull + GPU-produced visbuf work items + indirect raster/shade/composite) -> CPU presentation fallback."
                }
            },
            "frame_history": self.history,
            "gate_flags": {
                "g3o_actual_eframe_window_opened": self.ui_passes > 0 && self.window_info.is_some(),
                "g3o_same_device_host_installed_in_window": snapshot.host_installed && host_same,
                "g3o_actual_eframe_window_zero_copy_verified": zero_copy_verified,
                "g3o_window_screenshot_captured": screenshot_facts_present(&self.status),
                "g3o_actual_eframe_window_gpu_driven_view_rendered": snapshot.gpu_driven_frames_rendered > 0,
                "g3o_actual_eframe_window_gpu_driven_screenshot_captured": gpu_driven_captured,
                "g3o_gpu_driven_1m_scene_present_in_window": gpu_driven_1m_scene,
                "g3o_gpu_driven_1m_window_captured": gpu_driven_1m_captured,
                "t01_closed": false,
                "ta_closed_for_gate_capture_wave_e": true,
            },
            "limitations": limitations,
        })
    }

    fn write_failure_receipt(&mut self, ctx: &egui::Context, cfg: &WindowCaptureConfig) {
        let snapshot = snapshot_window_host_state(ctx, &self.inner);
        if self.status == "running" {
            self.status = "timeout";
        }
        let receipt = self.base_receipt(&snapshot, cfg);
        if std::fs::create_dir_all(&cfg.dir).is_ok() {
            let path = cfg.dir.join("receipt.json");
            if let Ok(bytes) = serde_json::to_vec_pretty(&receipt) {
                let _ = std::fs::write(&path, bytes);
                self.receipt_path = Some(path);
            }
        }
        eprintln!(
            "Tessera eframe window capture: TIMEOUT after {:.1}s (ui_passes={}, zero_copy={}, view_available={})",
            self.started.elapsed().as_secs_f64(),
            self.ui_passes,
            snapshot.zero_copy_present_frames,
            snapshot.view_available
        );
    }

    /// Consume a pending `Event::Screenshot` (delivered by eframe/egui-wgpu on a later frame),
    /// save the PNG + receipt and schedule the window close (after the optional hold).
    fn poll_capture_events(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let Some(cfg) = self.capture.clone() else {
            return;
        };
        self.record_window_info(frame);
        if self.finished {
            return;
        }
        let screenshot = ctx.input(|input| {
            input.events.iter().find_map(|event| match event {
                egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
                _ => None,
            })
        });
        if let Some(image) = screenshot {
            self.received_at_pass = self.ui_passes;
            self.screenshot_received_ms = Some(self.started.elapsed().as_secs_f64() * 1000.0);
            let snapshot = self
                .requested_snapshot
                .clone()
                .unwrap_or_else(|| snapshot_window_host_state(ctx, &self.inner));
            match self.write_screenshot(&image, &cfg) {
                Ok(facts) => {
                    self.status = "captured";
                    let message = if self.inner.view_mode_3d == ViewMode3D::TesseraVisBufGpuDriven {
                        format!(
                            "Tessera eframe window capture: {}x{} PNG ({} bytes, {} lit pixels) at {}/{}, mode=TesseraVisBufGpuDriven gpu_driven_frames_rendered={}, gpu_driven_presentation_readbacks={}, source_triangles={:?}, gpu_driven_view_builds={}",
                            facts.width,
                            facts.height,
                            facts.bytes,
                            facts.lit_pixels,
                            cfg.dir.display(),
                            facts.file_name,
                            snapshot.gpu_driven_frames_rendered,
                            snapshot.gpu_driven_presentation_readbacks,
                            snapshot.gpu_driven_scene_counts.as_ref().and_then(|counts| counts.get("source_triangles")),
                            snapshot.gpu_driven_view_builds
                        )
                    } else {
                        format!(
                            "Tessera eframe window capture: {}x{} PNG ({} bytes, {} lit pixels) at {}/{}, zero_copy_present_frames={}, presentation_readbacks={}, registrations={}",
                            facts.width,
                            facts.height,
                            facts.bytes,
                            facts.lit_pixels,
                            cfg.dir.display(),
                            facts.file_name,
                            snapshot.zero_copy_present_frames,
                            snapshot.presentation_readbacks,
                            snapshot.registrations
                        )
                    };
                    eprintln!("{message}");
                    self.set_outcome(true, message);
                    self.finished = true;
                    self.close_at = Some(std::time::Instant::now() + cfg.hold);
                    self.write_receipt_with_screenshot(&snapshot, &cfg, &facts);
                }
                Err(error) => {
                    self.status = "screenshot_write_failed";
                    let message = format!("Tessera eframe window capture failed: {error}");
                    eprintln!("{message}");
                    self.set_outcome(false, message);
                    self.finished = true;
                    self.close_at = Some(std::time::Instant::now());
                    self.write_failure_receipt(ctx, &cfg);
                }
            }
        }
    }

    fn write_screenshot(
        &self,
        image: &egui::ColorImage,
        cfg: &WindowCaptureConfig,
    ) -> Result<ScreenShotFacts, String> {
        std::fs::create_dir_all(&cfg.dir)
            .map_err(|e| format!("create_dir_all({}): {e}", cfg.dir.display()))?;
        let [w, h] = image.size;
        let mut rgba = Vec::with_capacity(w.saturating_mul(h).saturating_mul(4));
        for px in &image.pixels {
            rgba.extend_from_slice(&px.to_array());
        }
        let mut distinct = std::collections::HashSet::with_capacity(1 << 16);
        let mut lit = 0usize;
        let mut non_black = 0usize;
        let mut sum = [0u64; 3];
        for px in rgba.chunks_exact(4) {
            if px[0] > 24 || px[1] > 24 || px[2] > 24 {
                lit += 1;
            }
            if px[0] != 0 || px[1] != 0 || px[2] != 0 {
                non_black += 1;
            }
            sum[0] += u64::from(px[0]);
            sum[1] += u64::from(px[1]);
            sum[2] += u64::from(px[2]);
            distinct.insert(u32::from_le_bytes([px[0], px[1], px[2], 0]));
        }
        let pixels = (w * h).max(1) as f64;
        let file_name = "eframe_window_screenshot.png".to_string();
        let png_path = cfg.dir.join(&file_name);
        image::RgbaImage::from_raw(w as u32, h as u32, rgba)
            .ok_or_else(|| "screenshot has inconsistent RGBA dimensions".to_string())?
            .save(&png_path)
            .map_err(|e| format!("save {}: {e}", png_path.display()))?;
        let facts = ScreenShotFacts {
            file_name,
            width: w as u32,
            height: h as u32,
            bytes: std::fs::metadata(&png_path).map(|m| m.len()).unwrap_or(0) as usize,
            lit_pixels: lit,
            non_black_pixels: non_black,
            distinct_colors: distinct.len(),
            mean_rgb: [sum[0] as f64 / pixels, sum[1] as f64 / pixels, sum[2] as f64 / pixels],
        };
        Ok(facts)
    }

    fn write_receipt_with_screenshot(
        &self,
        snapshot: &WindowHostSnapshot,
        cfg: &WindowCaptureConfig,
        facts: &ScreenShotFacts,
    ) {
        let mut receipt = self.base_receipt(snapshot, cfg);
        if let Some(host) = receipt.get_mut("capture_host") {
            host["screenshot"] = serde_json::json!({
                "file_name": facts.file_name,
                "width": facts.width,
                "height": facts.height,
                "png_bytes": facts.bytes,
                "lit_pixels_rgb_gt_24": facts.lit_pixels,
                "non_black_pixels": facts.non_black_pixels,
                "distinct_rgb_colors": facts.distinct_colors,
                "mean_rgb": facts.mean_rgb,
            });
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(&receipt) {
            let path = cfg.dir.join("receipt.json");
            if std::fs::write(&path, bytes).is_ok() {
                eprintln!("Tessera eframe window capture: receipt {}", path.display());
            }
        }
    }

    fn after_ui(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.record_window_info(frame);
        let Some(cfg) = self.capture.clone() else {
            return;
        };
        self.ui_passes += 1;
        if self.ui_passes == 1 {
            // A window created by a background terminal process can be created behind the
            // frontmost window; wgpu then reports the surface as Occluded. Request focus for
            // the capture window so it is frontmost and actually drawable.
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }
        let snapshot = snapshot_window_host_state(ctx, &self.inner);
        let elapsed_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        if self.verbose && (self.ui_passes <= 20 || self.ui_passes % 100 == 0) {
            let viewport_visible = ctx.input(|input| input.viewport().visible());
            let viewport_occluded = ctx.input(|input| input.viewport().occluded);
            let window_visible = self
                .window_info
                .as_ref()
                .and_then(|info| info.get("is_visible"))
                .cloned()
                .unwrap_or(serde_json::Value::Null);
            eprintln!(
                "[tessera-window] after_ui pass={} elapsed_ms={:.0} zero_copy={} readbacks={} native={} finished={} close_sent={} requested={} viewport_visible={viewport_visible:?} occluded={viewport_occluded:?} window_visible={window_visible}",
                self.ui_passes,
                elapsed_ms,
                snapshot.zero_copy_present_frames,
                snapshot.presentation_readbacks,
                snapshot.native_present_tex_set,
                self.finished,
                self.close_sent,
                self.requested_snapshot.is_some()
            );
        }
        if self.history.len() < 128 {
            self.history.push(serde_json::json!({
                "ui_pass": self.ui_passes,
                "elapsed_ms": elapsed_ms,
                "tessera_renderer_builds": snapshot.tessera_view_builds,
                "tessera_frames_rendered": snapshot.frames_rendered,
                "presentation_readbacks": snapshot.presentation_readbacks,
                "zero_copy_present_frames": snapshot.zero_copy_present_frames,
                "native_present_tex_set": snapshot.native_present_tex_set,
                "view_size": [snapshot.view_width, snapshot.view_height],
                "tessera_view_error": snapshot.tessera_view_error,
                "native_present_error": snapshot.native_present_error,
                "gpu_driven_view_builds": snapshot.gpu_driven_view_builds,
                "gpu_driven_frames_rendered": snapshot.gpu_driven_frames_rendered,
                "gpu_driven_presentation_readbacks": snapshot.gpu_driven_presentation_readbacks,
                "gpu_driven_draw_only_frames": snapshot.gpu_driven_draw_only_frames,
                "gpu_driven_texture_handle_set": snapshot.gpu_driven_tex_set,
                "gpu_driven_native_present_tex_set": snapshot.gpu_driven_native_present_tex_set,
                "gpu_driven_view_error": snapshot.gpu_driven_view_error,
            }));
        }
        let gpu_driven_mode = self.inner.view_mode_3d == ViewMode3D::TesseraVisBufGpuDriven;
        let gpu_driven_host_same = snapshot.host_installed
            && snapshot.instance_same
            && snapshot.adapter_same
            && snapshot.device_same
            && snapshot.queue_same;
        let capture_ready = if gpu_driven_mode {
            let presented = if gpu_driven_host_same {
                snapshot.gpu_driven_native_present_tex_set
                    && snapshot.gpu_driven_draw_only_frames >= cfg.zero_copy_frames
            } else {
                snapshot.gpu_driven_tex_set
            };
            snapshot.gpu_driven_view_builds > 0
                && presented
                && snapshot.gpu_driven_frames_rendered >= cfg.zero_copy_frames
                && snapshot.gpu_driven_view_error.is_none()
        } else {
            snapshot.host_installed
                && snapshot.native_present_tex_set
                && snapshot.zero_copy_present_frames >= cfg.zero_copy_frames
        };
        if !self.finished && self.requested_snapshot.is_none() && capture_ready {
            self.requested_snapshot = Some(snapshot.clone());
            self.requested_at_pass = self.ui_passes;
            self.requested_at_ms = elapsed_ms;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            eprintln!(
                "Tessera eframe window capture: requested window screenshot at ui_pass={} mode={} zero_copy_present_frames={} gpu_driven_frames_rendered={} presentation_readbacks={} view={}x{}",
                self.ui_passes,
                if gpu_driven_mode { "TesseraVisBufGpuDriven" } else { "TesseraVisBuf" },
                snapshot.zero_copy_present_frames,
                snapshot.gpu_driven_frames_rendered,
                if gpu_driven_mode {
                    snapshot.gpu_driven_presentation_readbacks
                } else {
                    snapshot.presentation_readbacks
                },
                if gpu_driven_mode { snapshot.gpu_driven_view_width } else { snapshot.view_width },
                if gpu_driven_mode { snapshot.gpu_driven_view_height } else { snapshot.view_height }
            );
        }
        if self.requested_snapshot.is_some()
            && !self.finished
            && let Some(device) = self.inner.render_device.as_ref().and_then(|d| d.device())
        {
            // egui-wgpu's window screenshot reads the rendered surface back through a
            // `map_async` buffer mapping. Drive wgpu's poll here so the async mapping callback
            // (which requests the repaint that delivers `Event::Screenshot`) can complete while
            // the winit event loop is otherwise idle.
            if let Err(error) = device.poll(eframe::wgpu::PollType::Poll)
                && self.verbose
            {
                eprintln!("[tessera-window] wgpu poll error: {error:?}");
            }
        }
        if !self.finished && self.started.elapsed() > cfg.timeout {
            self.write_failure_receipt(ctx, &cfg);
            self.finished = true;
            self.close_sent = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            self.set_outcome(
                false,
                format!(
                    "Tessera eframe window capture timed out after {:.1}s (ui_passes={}, zero_copy={})",
                    self.started.elapsed().as_secs_f64(),
                    self.ui_passes,
                    snapshot.zero_copy_present_frames
                ),
            );
            // The Close command is delivered on the next frame: keep repainting so the window
            // actually closes after a timeout.
            ctx.request_repaint();
            return;
        }
        if let Some(close_at) = self.close_at
            && !self.close_sent
            && std::time::Instant::now() >= close_at
        {
            self.close_sent = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        // Keep frames coming even after Close was sent: the Close command is only delivered on
        // the next frame, and stopping repaints here would leave the window open forever.
        ctx.request_repaint();
    }
}

fn screenshot_facts_present(status: &str) -> bool {
    status == "captured"
}

impl eframe::App for WindowProbeApp {
    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.inner.logic(ctx, frame);
        if let Some(cfg) = self.capture.clone() {
            self.logic_calls += 1;
            if self.verbose && (self.logic_calls <= 20 || self.logic_calls % 100 == 0) {
                eprintln!(
                    "[tessera-window] logic #{} elapsed_ms={:.0} ui_passes={} finished={} close_sent={} requested={}",
                    self.logic_calls,
                    self.started.elapsed().as_secs_f64() * 1000.0,
                    self.ui_passes,
                    self.finished,
                    self.close_sent,
                    self.requested_snapshot.is_some()
                );
            }
            self.poll_capture_events(ctx, frame);
            if !self.finished && self.started.elapsed() > cfg.timeout {
                let snapshot = snapshot_window_host_state(ctx, &self.inner);
                self.write_failure_receipt(ctx, &cfg);
                self.finished = true;
                self.close_sent = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                self.set_outcome(
                    false,
                    format!(
                        "Tessera eframe window capture timed out after {:.1}s (ui_passes={}, zero_copy={})",
                        self.started.elapsed().as_secs_f64(),
                        self.ui_passes,
                        snapshot.zero_copy_present_frames
                    ),
                );
            } else if let Some(close_at) = self.close_at
                && !self.close_sent
                && std::time::Instant::now() >= close_at
            {
                self.close_sent = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            ctx.request_repaint();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.inner.ui(ui, frame);
        self.after_ui(ui.ctx(), frame);
    }
}

fn open_flora_workspace(path: &Path) -> Result<ForeplayEditorApp, std::io::Error> {
    let scene = IrScene::from_fscn_str(&fs::read_to_string(path)?)
        .map_err(|error| std::io::Error::other(format!("Invalid Flora scene: {error:?}")))?;
    let (id, recipe, position, scale) = scene
        .nodes
        .values()
        .find_map(|node| {
            let recipe = FloraRecipe::from_node(node).ok()??;
            let vector = |key, fallback| match node.properties.get(key) {
                Some(IrValue::Vec3(value)) => Vec3::from_array(*value),
                _ => fallback,
            };
            Some((
                node.id,
                recipe,
                vector("position", Vec3::ZERO),
                vector("scale", Vec3::ONE),
            ))
        })
        .ok_or_else(|| std::io::Error::other("The scene needs a Flora tree with a valid recipe"))?;
    let mut app = ForeplayEditorApp::from_scene(scene, Some(path.to_string_lossy().into_owned()));
    app.selected_node = Some(id);
    app.worldcraft.shell = WorkspaceShell::StudioObsidian;
    app.bottom_panel_state.is_expanded = false;
    app.view_mode_3d = ViewMode3D::LitPbrAgx;
    app.camera_3d.target = position + Vec3::Y * (recipe.height_m * scale.y * 0.51);
    app.camera_3d.distance = (recipe.height_m * scale.y.abs())
        .max(2.0 * recipe.crown_radius_m * scale.abs().max_element())
        * 1.38;
    app.camera_3d.pitch = 0.12;
    let mut docks = DockState::new(vec![EditorTab::Viewport3D]);
    docks.main_surface_mut().split_right(
        NodeIndex::root(),
        0.67,
        vec![EditorTab::WorldForge, EditorTab::Inspector],
    );
    app.dock_state = docks;
    Ok(app)
}

/// Removes `--strand-budget N` from `args` and returns N.
///
/// `None` keeps the Studio authored-groom default (20,000 sampled curves).
/// `Some(0)` renders the groomless reference; `Some(68005)` draws every
/// pinned curve in the same camera. The flag is consumed before the
/// `--persona-source` positional arity check.
fn extract_strand_budget_flag(args: &mut Vec<String>) -> Result<Option<usize>, String> {
    let Some(position) = args.iter().position(|arg| arg == "--strand-budget") else {
        return Ok(None);
    };
    let value = args
        .get(position + 1)
        .ok_or_else(|| "--strand-budget needs a non-negative integer".to_string())?;
    let budget = value
        .parse::<usize>()
        .map_err(|_| format!("--strand-budget needs a non-negative integer, got {value:?}"))?;
    args.drain(position..position + 2);
    Ok(Some(budget))
}

/// Removes a valueless presence flag (e.g. `--hair-self-shadow`) from `args`.
fn extract_presence_flag(args: &mut Vec<String>, flag: &str) -> bool {
    if let Some(position) = args.iter().position(|arg| arg == flag) {
        args.remove(position);
        true
    } else {
        false
    }
}

/// Round 9/10 authored-groom look: restores the legacy capture hashes.
fn hair_legacy_look() -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    // Shared with the Player legacy look (AuthoredGroomLook::LEGACY).
    let legacy = foreplay_persona::authored_groom::AuthoredGroomLook::LEGACY;
    foreplay_editor::persona_studio::PersonaSourceHairLook {
        melanin: Some(legacy.melanin),
        pheomelanin_redness: Some(legacy.pheomelanin_redness),
        roughness_longitudinal: Some(legacy.roughness_longitudinal),
        roughness_azimuthal: Some(legacy.roughness_azimuthal),
        cuticle_tilt_rad: Some(legacy.cuticle_tilt_rad),
        dual_lobe_gain: Some(legacy.specular_scale),
        tint_rgb: Some(legacy.tint_rgb),
        dual_scatter_scale: Some(legacy.dual_scatter_scale),
        shadow_strength: None,
        shadow_fill: None,
        shadow_fill_chroma: None,
        shadow_normalize: None,
        hero_subdivisions: None,
    }
}

/// Round 12 default look: the previous default, reproducible with
/// `--hair-round12-look` after Round 14 changed the default tint/redness.
fn hair_round12_look() -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    shared_hair_look(foreplay_persona::authored_groom::AuthoredGroomLook::ROUND12)
}

/// Round 14 default look (before the Round-15 dual-scatter pass).
fn hair_round14_look() -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    shared_hair_look(foreplay_persona::authored_groom::AuthoredGroomLook::ROUND14)
}

fn shared_hair_look(
    shared: foreplay_persona::authored_groom::AuthoredGroomLook,
) -> foreplay_editor::persona_studio::PersonaSourceHairLook {
    foreplay_editor::persona_studio::PersonaSourceHairLook {
        melanin: Some(shared.melanin),
        pheomelanin_redness: Some(shared.pheomelanin_redness),
        roughness_longitudinal: Some(shared.roughness_longitudinal),
        roughness_azimuthal: Some(shared.roughness_azimuthal),
        cuticle_tilt_rad: Some(shared.cuticle_tilt_rad),
        dual_lobe_gain: Some(shared.specular_scale),
        tint_rgb: Some(shared.tint_rgb),
        dual_scatter_scale: Some(shared.dual_scatter_scale),
        shadow_strength: None,
        shadow_fill: None,
        shadow_fill_chroma: None,
        shadow_normalize: None,
        hero_subdivisions: None,
    }
}

/// Removes `--flag VALUE` from `args` and returns VALUE.
fn extract_value_flag(args: &mut Vec<String>, flag: &str) -> Result<Option<String>, String> {
    let Some(position) = args.iter().position(|arg| arg == flag) else {
        return Ok(None);
    };
    let value = args
        .get(position + 1)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value"))?;
    args.drain(position..position + 2);
    Ok(Some(value))
}

/// Parses `--hair-look melanin=0.8,redness=0.2,rough_long=0.22,rough_az=0.34,tilt=0.058,gain=1.15,tint=1/0.85/0.72`.
fn parse_hair_look(
    raw: &str,
) -> Result<foreplay_editor::persona_studio::PersonaSourceHairLook, String> {
    let mut look = foreplay_editor::persona_studio::PersonaSourceHairLook::default();
    for part in raw.split(',') {
        let (key, value) = part
            .split_once('=')
            .ok_or_else(|| format!("--hair-look expects key=value, got {part:?}"))?;
        if key == "subdiv" {
            let n: u32 = value
                .parse()
                .map_err(|_| format!("--hair-look subdiv needs 1..=4, got {value:?}"))?;
            if !(1..=4).contains(&n) {
                return Err(format!("--hair-look subdiv must be 1..=4, got {n}"));
            }
            look.hero_subdivisions = Some(n);
            continue;
        }
        if key == "tint" {
            // Round 14 hue calibration: r/g/b separated by `/` (commas split key=value pairs).
            let channels: Vec<&str> = value.split('/').collect();
            if channels.len() != 3 {
                return Err(format!("--hair-look tint needs r/g/b, got {value:?}"));
            }
            let mut rgb = [0.0_f32; 3];
            for (index, channel) in channels.iter().enumerate() {
                let value: f32 = channel.parse().map_err(|_| {
                    format!("--hair-look tint channel needs a number, got {channel:?}")
                })?;
                if !value.is_finite() || value < 0.0 {
                    return Err(format!(
                        "--hair-look tint needs finite non-negative channels"
                    ));
                }
                rgb[index] = value;
            }
            look.tint_rgb = Some(rgb);
            continue;
        }
        let value: f32 = value
            .parse()
            .map_err(|_| format!("--hair-look {key:?} needs a finite number, got {value:?}"))?;
        if !value.is_finite() {
            return Err(format!("--hair-look {key:?} needs a finite number"));
        }
        match key {
            "melanin" => look.melanin = Some(value),
            "redness" => look.pheomelanin_redness = Some(value),
            "rough_long" => look.roughness_longitudinal = Some(value),
            "rough_az" => look.roughness_azimuthal = Some(value),
            "tilt" => look.cuticle_tilt_rad = Some(value),
            "gain" => look.dual_lobe_gain = Some(value),
            "dual" => look.dual_scatter_scale = Some(value),
            "shadow_strength" => look.shadow_strength = Some(value),
            "shadow_fill" => look.shadow_fill = Some(value),
            "shadow_chroma" => look.shadow_fill_chroma = Some(value),
            "shadow_normalize" => look.shadow_normalize = Some(value),
            other => return Err(format!("unknown --hair-look key {other:?}")),
        }
    }
    Ok(look)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = env::args().collect();
    let strand_budget = extract_strand_budget_flag(&mut args)?;
    let hair_self_shadow = extract_presence_flag(&mut args, "--hair-self-shadow");
    let hair_vertex_colour = extract_value_flag(&mut args, "--hair-vertex-colour")?;
    let legacy_look = extract_presence_flag(&mut args, "--hair-legacy-look");
    let round12_look = extract_presence_flag(&mut args, "--hair-round12-look");
    let round14_look = extract_presence_flag(&mut args, "--hair-round14-look");
    let hair_look_arg = extract_value_flag(&mut args, "--hair-look")?;
    let hair_look = if legacy_look {
        hair_legacy_look()
    } else if round12_look {
        hair_round12_look()
    } else if round14_look {
        hair_round14_look()
    } else {
        match hair_look_arg {
            Some(raw) => parse_hair_look(&raw)?,
            None => foreplay_editor::persona_studio::PersonaSourceHairLook::default(),
        }
    };
    let executable = env::current_exe().ok();
    let persona_entry = persona_entry::requested(&args, executable.as_deref());
    if args
        .get(1)
        .is_some_and(|arg| arg == "--persona-export-portable")
    {
        let [_, _, scene_path, folder] = args.as_slice() else {
            return Err(
                "Usage: foreplay-editor --persona-export-portable SCENE.fscn NEW_FOLDER".into(),
            );
        };
        let scene_path = Path::new(scene_path).canonicalize()?;
        let scene = foreplay_ir::IrScene::from_fscn_str(&fs::read_to_string(&scene_path)?)
            .map_err(|error| std::io::Error::other(format!("Invalid Foreplay scene: {error:?}")))?;
        let app =
            ForeplayEditorApp::from_scene(scene, Some(scene_path.to_string_lossy().into_owned()));
        let output = app
            .export_portable_persona_scene(Path::new(folder))
            .map_err(std::io::Error::other)?;
        println!("{}", output.display());
        return Ok(());
    }
    if args.get(1).is_some_and(|arg| arg == "--persona-mcp") {
        let default = foreplay_editor::persona_live_protocol::COMMAND_PORT;
        let port = args
            .get(2)
            .map(|port| port.parse())
            .transpose()?
            .unwrap_or(default);
        foreplay_editor::persona_live_protocol::serve_mcp(port)?;
        return Ok(());
    }

    if args.get(1).is_some_and(|arg| arg == "--persona-source") {
        use foreplay_editor::persona_studio::{
            PersonaSourceAngle, PersonaSourceHair,
            inspect_character_source_comparison_with_strand_budget,
        };

        const USAGE: &str = "Usage: foreplay-editor --persona-source INPUT [NEW_PREVIEW.png [studio|front|profile [head [cards|cards:FRAME|legacy|strands|groom|groom:FRAME|perform:FRAME|clip:neck|clip:forearm|clip:wardrobe]]]] [--strand-budget N] [--hair-self-shadow] [--hair-vertex-colour FILE] [--hair-look k=v,...] [--hair-round12-look] [--hair-round14-look] [--hair-legacy-look]";
        let [_, _, source, optional @ ..] = args.as_slice() else {
            return Err(USAGE.into());
        };
        if optional.len() > 4 {
            return Err(USAGE.into());
        }
        let angle = match optional.get(1).map(String::as_str) {
            None | Some("studio") => PersonaSourceAngle::Studio,
            Some("front") => PersonaSourceAngle::Front,
            Some("profile") => PersonaSourceAngle::Profile,
            _ => return Err(USAGE.into()),
        };
        let focus_head = match optional.get(2).map(String::as_str) {
            None => false,
            Some("head") => true,
            _ => return Err(USAGE.into()),
        };
        let hair = match optional.get(3).map(String::as_str) {
            None | Some("cards") => PersonaSourceHair::Cards,
            Some("legacy") => PersonaSourceHair::LegacyCutout,
            Some("strands") => PersonaSourceHair::StrandDetail,
            Some("groom") => PersonaSourceHair::VolumetricGroom { frame: None },
            Some(mode) if mode.starts_with("cards:") => PersonaSourceHair::CardsTurn {
                frame: mode[6..].parse().map_err(|_| USAGE)?,
            },
            Some(mode) if mode.starts_with("groom:") => PersonaSourceHair::VolumetricGroom {
                frame: Some(mode[6..].parse().map_err(|_| USAGE)?),
            },
            Some(mode) if mode.starts_with("perform:") => PersonaSourceHair::FacialPerformance {
                frame: mode[8..].parse().map_err(|_| USAGE)?,
            },
            Some("clip:neck") => PersonaSourceHair::VolumetricGroomClip {
                clip: "Persona neck check",
                time: 0.6,
            },
            Some("clip:forearm") => PersonaSourceHair::VolumetricGroomClip {
                clip: "Persona forearm check",
                time: 0.6,
            },
            Some("clip:wardrobe") => PersonaSourceHair::VolumetricGroomClip {
                clip: "Persona wardrobe fit check",
                time: 0.5,
            },
            _ => return Err(USAGE.into()),
        };
        let capture_started = std::time::Instant::now();
        let details = inspect_character_source_comparison_with_strand_budget(
            Path::new(source),
            optional.first().map(Path::new),
            angle,
            focus_head,
            hair,
            strand_budget,
            hair_self_shadow,
            hair_vertex_colour.as_deref().map(Path::new),
            hair_look,
        )
        .map_err(std::io::Error::other)?;
        for line in details {
            println!("{line}");
        }
        println!(
            "Capture wall · {:.1} ms",
            capture_started.elapsed().as_secs_f64() * 1000.0
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!(
            "{} v{} ({}/{})",
            if persona_entry {
                "Persona Studio"
            } else {
                "Foreplay Game Engine"
            },
            env!("CARGO_PKG_VERSION"),
            env::consts::OS,
            env::consts::ARCH
        );
        return Ok(());
    }

    let launch_gui = should_launch_desktop_gui(&args, persona_entry);
    let persona_studio = launch_gui
        .then(|| env::var("FOREPLAY_PERSONA_STUDIO_ID").ok())
        .flatten()
        .filter(|id| !id.is_empty())
        .or_else(|| (launch_gui && persona_entry).then(|| persona_entry::APP_ID.to_owned()));

    let new_game = extract_value_flag(&mut args, "--new-game")?;
    let inputs = args.iter().skip(1).filter(|arg| !arg.starts_with('-'));
    let game_file = inputs.clone().map(Path::new).find(|p| {
        p.extension().is_some_and(|ext| ext == "fpproject")
            || p.join("Game.fpproject").is_file()
    });
    let flora_workspace = args.iter().any(|arg| arg == "--flora-workspace");
    let project_file = inputs.clone().map(Path::new).find(|path| {
        path.extension()
            .is_some_and(|extension| extension == "foreplay")
    });
    let fresh_sandbox = new_game.is_none()
        && game_file.is_none()
        && project_file.is_none()
        && !flora_workspace
        && !inputs
            .clone()
            .any(|path| path.ends_with(".fscn") || path.ends_with(".tscn"));
    let mut app = if new_game.is_some() || game_file.is_some() {
        let mut app = ForeplayEditorApp::from_scene(IrScene::new("Untitled"), None);
        let state = &mut app.project_manager_state;
        if let Some(dir) = new_game {
            let path = Path::new(&dir);
            if dir.starts_with('-') || inputs.clone().count() > 1 {
                return Err("Usage: foreplay-editor --new-game DIR [NAME]".into());
            }
            let name = inputs.clone().next().map(String::as_str)
                .or_else(|| path.file_name()?.to_str())
                .ok_or("Provide a game name")?;
            state.create_game(path, name)?;
        } else if let Some(path) = game_file {
            state.open_game(path)?;
        }
        app.active_modal = Some(ActiveModal::ProjectManager);
        app
    } else if flora_workspace {
        let path = inputs
            .clone()
            .map(Path::new)
            .find(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "fscn")
            })
            .ok_or_else(|| std::io::Error::other("--flora-workspace requires a .fscn scene"))?;
        open_flora_workspace(path)?
    } else if let Some(path) = project_file {
        let project = foreplay_ir::ProjectSettingsIr::from_toml_str(&fs::read_to_string(path)?)
            .map_err(std::io::Error::other)?;
        let scene_path = project
            .main_scene_path(path)
            .map_err(std::io::Error::other)?;
        let scene = foreplay_ir::IrScene::from_fscn_str(&fs::read_to_string(&scene_path)?)
            .map_err(|error| {
                std::io::Error::other(format!("Invalid Foreplay project scene: {error:?}"))
            })?;
        let mut app =
            ForeplayEditorApp::from_scene(scene, Some(scene_path.to_string_lossy().into_owned()));
        app.project_settings_state.app_name = project.name;
        app.project_settings_state.main_scene_path = project.main_scene;
        app.project_settings_state.physics_ticks_per_sec = project.physics_ticks_per_second;
        app.project_settings_state.window_width = project.window_width;
        app.project_settings_state.window_height = project.window_height;
        app
    } else if let Some(path) = inputs.clone().map(Path::new).find(|path| {
        path.extension()
            .is_some_and(|extension| extension == "fscn")
    }) {
        let path = path.canonicalize()?;
        let scene = foreplay_ir::IrScene::from_fscn_str(&fs::read_to_string(&path)?)
            .map_err(|error| std::io::Error::other(format!("Invalid Foreplay scene: {error:?}")))?;
        let mut app =
            ForeplayEditorApp::from_scene(scene, Some(path.to_string_lossy().into_owned()));
        app.focus_first_sandbox_person();
        app
    } else if fresh_sandbox && launch_gui && persona_studio.is_none()
        && env::var_os("FOREPLAY_WINDOW_CAPTURE_DIR").is_none() {
        let mut app = ForeplayEditorApp::from_scene(IrScene::new("Untitled"), None);
        app.active_modal = Some(ActiveModal::ProjectManager);
        app
    } else if fresh_sandbox && persona_studio.is_some() {
        ForeplayEditorApp::from_scene(IrScene::new("Persona Studio"), None)
    } else {
        let mut app = ForeplayEditorApp::new("ForeplayParkDemo");
        app.populate_starter_scene();
        // Preserve direct scene opening from Finder, desktop file associations and CLI.
        for arg in inputs {
            if let Ok(contents) = fs::read_to_string(arg) {
                if arg.ends_with(".tscn")
                    && let Ok(scene) = foreplay_porthost::parse_tscn_to_ir(&contents)
                {
                    app.session.tree.active_scene = scene;
                }
            }
        }
        app
    };

    if launch_gui {
        if fresh_sandbox {
            app.view_mode_3d = ViewMode3D::LitPbrAgx;
            app.worldcraft.symbolic = false;
            app.worldcraft.lenses.nav_flow_lanes = false;
            app.selected_node = None;
        }
        // Wave I G3o: optional env hooks for the real eframe window probe. A plain `--gui` launch
        // is unaffected (both env vars unset -> the wrapper below is a pass-through).
        let window_capture =
            window_capture_config_from_env().map_err(std::io::Error::other)?;
        let env_view_mode = view_mode_3d_from_env().map_err(std::io::Error::other)?;
        if let Some(mode) = env_view_mode {
            app.view_mode_3d = mode;
        }
        if let Some(capture) = window_capture.as_ref() {
            // Deterministic probe scene: the gate-style Polyamour sphere by default, or Wave L
            // G3w's persistent 1M displaced sphere for the GPU-driven VisBuf window capture.
            add_tessera_window_capture_scene(&mut app, capture.scene);
            if env_view_mode.is_none() {
                app.view_mode_3d = match capture.scene {
                    WindowCaptureScene::GateSphere => ViewMode3D::TesseraVisBuf,
                    WindowCaptureScene::Tessera1m => ViewMode3D::TesseraVisBufGpuDriven,
                };
            }
        }
        let starter = env::var("FOREPLAY_PERSONA_CHARACTER")
            .ok()
            .filter(|path| !path.trim().is_empty())
            .or_else(|| {
                let starter =
                    persona_entry::embedded_starter(executable.as_deref()?, persona_entry)?;
                Some(starter.to_string_lossy().into_owned())
            });
        app.set_sandbox_person_source(starter.unwrap_or_default());
        if let Some(folder) = env::var_os("FOREPLAY_PERSONA_LIBRARY") {
            app.set_sandbox_character_library(folder.into());
        }
        if persona_studio.is_some() && !flora_workspace {
            app.worldcraft.origin_axes = false;
            app.worldcraft.character_studio_lighting = true;
            if fresh_sandbox {
                app.worldcraft.outliner_open = false;
                app.start_sandbox_character_workspace();
            } else {
                app.focus_first_sandbox_person();
            }
        }
        let configured_port = |name, default| {
            env::var(name)
                .ok()
                .and_then(|value| value.parse::<u16>().ok())
                .filter(|&port| port != 0)
                .unwrap_or(default)
        };
        app.set_sandbox_persona_ports(
            configured_port(
                "FOREPLAY_PERSONA_OSC_PORT",
                foreplay_editor::persona_live_protocol::OSC_PORT,
            ),
            configured_port(
                "FOREPLAY_PERSONA_MCP_PORT",
                foreplay_editor::persona_live_protocol::COMMAND_PORT,
            ),
        );
        if persona_entry || env::var("FOREPLAY_PERSONA_LIVE").as_deref() == Ok("1") {
            app.enable_sandbox_live_controls();
        }
        let icon = Arc::new(build_studio_icon_rgba64());
        let window_title = if persona_studio.is_some() && !flora_workspace {
            "Persona Studio"
        } else if app.active_modal == Some(ActiveModal::ProjectManager) {
            "Foreplay Project Manager"
        } else if fresh_sandbox {
            "Foreplay Sandbox"
        } else {
            "Foreplay Game Engine — v1.1.0 (Studio Obsidian & Chroma Pro IDE)"
        };
        println!(
            "Launching {window_title} ({}/{})...",
            env::consts::OS,
            env::consts::ARCH
        );
        let mut native_options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_app_id(if flora_workspace {
                    "dev.sexos.foreplay.flora"
                } else {
                    persona_studio.as_deref().unwrap_or("dev.sexos.foreplay")
                })
                .with_inner_size([1440.0, 900.0])
                .with_min_inner_size([960.0, 600.0])
                .with_icon(icon)
                .with_title(window_title),
            ..Default::default()
        };
        if window_capture.is_some() {
            // A window created by a background terminal launch can sit behind the frontmost app;
            // wgpu then reports its surface as Occluded and egui-wgpu skips every paint. Keep the
            // capture window above other windows so it is actually drawable.
            native_options.viewport = native_options.viewport.with_always_on_top();
        }
        // Wave F G3g: hand the editor's own wgpu instance/adapter/device/queue to eframe through
        // its public `WgpuSetup::Existing` (no second device). The stock host's egui-wgpu
        // renderer then shares the wgpu device that owns the Tessera VisBuf bridge texture, so
        // the viewport can present it zero-copy (`install_tessera_egui_wgpu_host` below).
        // Without this eframe creates a second device and Tessera only has the CPU copy route.
        let surface_status: Arc<std::sync::Mutex<SurfaceStatusTally>> =
            Arc::new(std::sync::Mutex::new(SurfaceStatusTally::default()));
        if let Some(mut wgpu_config) = app.render_device.as_ref().and_then(
            foreplay_editor::tessera_eframe_host::existing_device_wgpu_configuration,
        ) {
            // Wave I G3o: observe the swapchain acquire outcome in the real window (the default
            // egui-wgpu callback is called only for non-Success outcomes; Occluded means it skips
            // the paint/present for that frame). We tally it and delegate to the default action.
            let base_status = Arc::clone(&wgpu_config.on_surface_status);
            let tally = Arc::clone(&surface_status);
            wgpu_config.on_surface_status = Arc::new(move |status| {
                let mut guard = tally
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let first = match status {
                    eframe::wgpu::CurrentSurfaceTexture::Occluded => {
                        guard.occluded += 1;
                        guard.occluded == 1
                    }
                    _ => {
                        guard.other += 1;
                        guard.other == 1
                    }
                };
                guard.last = Some(format!("{status:?}"));
                drop(guard);
                if first {
                    eprintln!(
                        "eframe surface acquire non-success status: {status:?} (egui-wgpu default handling uses its SurfaceErrorAction)"
                    );
                }
                base_status(status)
            });
            native_options.wgpu_options = wgpu_config;
        }
        let window_capture_outcome: Arc<std::sync::Mutex<Option<WindowCaptureOutcome>>> =
            Arc::new(std::sync::Mutex::new(None));
        let window_capture_for_closure = window_capture.clone();
        let outcome_for_closure = Arc::clone(&window_capture_outcome);
        let surface_status_for_closure = Arc::clone(&surface_status);

        eframe::run_native(
            window_title,
            native_options,
            Box::new(move |cc| {
                foreplay_editor::worldcraft::install_icons(&cc.egui_ctx);
                // The eframe render state now uses the editor's device when the handoff above
                // succeeded; install it so draw_tessera_visbuf_viewport registers the bridge
                // texture view and skips the CPU presentation copy. On a device mismatch the
                // install fails and the labelled CPU presentation path remains active.
                if let Some(render_state) = cc.wgpu_render_state.as_ref() {
                    match app.install_tessera_egui_wgpu_host(render_state) {
                        Ok(()) => eprintln!(
                            "Tessera zero-copy present: stock eframe host shares the editor wgpu device"
                        ),
                        Err(error) => eprintln!(
                            "Tessera zero-copy present unavailable ({error}); CPU presentation copy stays active"
                        ),
                    }
                }
                if fresh_sandbox || flora_workspace {
                    foreplay_editor::tabs::viewport_3d::configure_flora_workspace_preview(
                        &cc.egui_ctx,
                        &app,
                    );
                }
                Ok(Box::new(WindowProbeApp::new(
                    app,
                    window_capture_for_closure,
                    outcome_for_closure,
                    surface_status_for_closure,
                )))
            }),
        )?;
        if let Some(outcome) = window_capture_outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            if !outcome.ok {
                return Err(std::io::Error::other(outcome.message).into());
            }
            println!("{}", outcome.message);
        }
    } else {
        if let Some(path) = app.project_manager_state.game_path() {
            println!("Game project: {}", path.display());
            println!("GPU: {}", app.adapter_summary());
            if app.run_headless_frame([960.0, 600.0]).shapes.is_empty() {
                return Err("Project launcher produced no UI".into());
            }
            return Ok(());
        }
        println!("Foreplay Game Engine Editor v1.1.0 (Headless Smoke Verification)");
        println!(
            "Project: '{}' | Nodes: {}",
            app.session.tree.active_scene.name,
            app.session.tree.active_scene.nodes.len()
        );
        println!("Active Theme: {:?}", app.theme_preset);

        // Select each shell explicitly. The Worldcraft default would otherwise
        // render the same viewport for every Studio tab in this smoke pass.
        use foreplay_editor::worldcraft::{StudioTrayTab, WorkspaceShell, WorldcraftMode};
        app.worldcraft.shell = WorkspaceShell::Worldcraft;
        for symbolic in [true, false] {
            app.worldcraft.symbolic = symbolic;
            for mode in WorldcraftMode::ALL {
                app.worldcraft.mode = mode;
                assert!(!app.run_headless_frame([960.0, 600.0]).shapes.is_empty());
            }
            for tab in StudioTrayTab::ALL {
                app.worldcraft.active_tray = Some(tab);
                assert!(!app.run_headless_frame([1440.0, 900.0]).shapes.is_empty());
            }
            app.worldcraft.active_tray = None;
            println!(
                "  ✓ Worldcraft modes and drawers in {}",
                if symbolic {
                    "symbols"
                } else {
                    "expanded labels"
                }
            );
        }
        app.worldcraft.shell = WorkspaceShell::StudioObsidian;
        // 1. Verify all 8 workspaces
        println!(
            "\n[1/3] Verifying 8 IDE Workspaces (3D, 2D, Model, Script, Three.js, Atlas, Port Diff, AssetLib):"
        );
        let workspaces = [
            EditorWorkspace::Workspace3D,
            EditorWorkspace::Workspace2D,
            EditorWorkspace::ModelPolyamour,
            EditorWorkspace::Script,
            EditorWorkspace::ThreeJsWeb,
            EditorWorkspace::AtlasGraph,
            EditorWorkspace::PortDiff,
            EditorWorkspace::AssetLib,
        ];

        for ws in workspaces {
            app.set_workspace(ws);
            let mut output = app.run_headless_frame([1280.0, 720.0]);
            let shapes_count = output.shapes.len();
            assert!(
                shapes_count > 0,
                "Workspace {ws:?} produced 0 shapes in headless frame"
            );
            println!("  ✓ Workspace {ws:?}: {shapes_count} clipped paint shapes rendered cleanly");
            output.textures_delta.clear();
        }

        // 2. Verify all 7 bottom panel tabs
        println!("\n[2/3] Verifying Bottom Panel Docks:");
        let bottom_tabs = [
            BottomPanelTab::Output,
            BottomPanelTab::Debugger,
            BottomPanelTab::AudioMixer,
            BottomPanelTab::Animation,
            BottomPanelTab::ShaderEditor,
            BottomPanelTab::TileMap,
            BottomPanelTab::AiHarness,
        ];

        for tab in bottom_tabs {
            app.bottom_panel_state.is_expanded = true;
            app.bottom_panel_state.active_tab = tab;
            let mut output = app.run_headless_frame([1280.0, 720.0]);
            let shapes_count = output.shapes.len();
            assert!(
                shapes_count > 0,
                "Bottom tab {tab:?} produced 0 shapes in headless frame"
            );
            println!(
                "  ✓ Bottom Dock {tab:?}: {shapes_count} clipped paint shapes rendered cleanly"
            );
            output.textures_delta.clear();
        }

        // 3. Verify all 5 active modals
        println!("\n[3/3] Verifying Modal Dialogs:");
        let modals = [
            ActiveModal::ProjectManager,
            ActiveModal::ProjectSettings,
            ActiveModal::ExportProject,
            ActiveModal::CommandPalette,
            ActiveModal::CreateNodeDialog,
        ];

        for modal in modals {
            app.active_modal = Some(modal);
            let mut output = app.run_headless_frame([1280.0, 720.0]);
            let shapes_count = output.shapes.len();
            assert!(
                shapes_count > 0,
                "Modal {modal:?} produced 0 shapes in headless frame"
            );
            println!("  ✓ Modal {modal:?}: {shapes_count} clipped paint shapes rendered cleanly");
            output.textures_delta.clear();
        }

        app.active_modal = None;
        println!(
            "\nHeadless smoke verification: 100% PASS across all 8 IDE workspaces, 7 bottom docks, and 5 modals."
        );
    }

    Ok(())
}

#[cfg(test)]
mod strand_budget_flag_tests {
    use super::extract_strand_budget_flag;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn strand_budget_flag_is_consumed_and_parsed() {
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
            "front",
            "head",
            "--strand-budget",
            "68005",
        ]);
        assert_eq!(
            extract_strand_budget_flag(&mut parsed).unwrap(),
            Some(68_005)
        );
        assert_eq!(parsed.len(), 6);
        assert_eq!(&parsed[1..3], ["--persona-source", "Tina.persona.json"]);
        assert!(!parsed.iter().any(|arg| arg == "--strand-budget"));
    }

    #[test]
    fn strand_budget_absent_keeps_the_studio_default() {
        let mut parsed = args(&["foreplay-editor", "--persona-source", "Tina.persona.json"]);
        assert_eq!(extract_strand_budget_flag(&mut parsed).unwrap(), None);
        assert_eq!(parsed.len(), 3);
    }

    #[test]
    fn strand_budget_zero_is_the_groomless_reference() {
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
            "--strand-budget",
            "0",
        ]);
        assert_eq!(extract_strand_budget_flag(&mut parsed).unwrap(), Some(0));
        assert_eq!(parsed.len(), 4);
    }

    #[test]
    fn strand_budget_rejects_missing_or_invalid_values() {
        let mut missing = args(&[
            "foreplay-editor",
            "--persona-source",
            "a",
            "--strand-budget",
        ]);
        assert!(extract_strand_budget_flag(&mut missing).is_err());
        let mut invalid = args(&[
            "foreplay-editor",
            "--persona-source",
            "a",
            "--strand-budget",
            "lots",
        ]);
        assert!(extract_strand_budget_flag(&mut invalid).is_err());
        let mut negative = args(&[
            "foreplay-editor",
            "--persona-source",
            "a",
            "--strand-budget",
            "-1",
        ]);
        assert!(extract_strand_budget_flag(&mut negative).is_err());
    }
}

#[cfg(test)]
mod hair_self_shadow_flag_tests {
    use super::extract_presence_flag;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn hair_self_shadow_flag_is_valueless_and_consumed() {
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
            "--hair-self-shadow",
        ]);
        assert!(extract_presence_flag(&mut parsed, "--hair-self-shadow"));
        assert_eq!(parsed.len(), 4);
        assert!(!parsed.iter().any(|arg| arg == "--hair-self-shadow"));
        assert!(!extract_presence_flag(&mut parsed, "--hair-self-shadow"));
    }

    #[test]
    fn h06_self_shadow_stays_opt_in_by_default() {
        // Round 23 decision: H06 is not the default (brightness/cost); the
        // presence flag must be off unless explicitly asked, and the default
        // look carries no shadow overrides.
        let mut parsed = args(&[
            "foreplay-editor",
            "--persona-source",
            "Tina.persona.json",
            "out.png",
        ]);
        assert!(!extract_presence_flag(&mut parsed, "--hair-self-shadow"));
        let look = foreplay_editor::persona_studio::PersonaSourceHairLook::default();
        assert_eq!(look.shadow_strength, None);
        assert_eq!(look.shadow_fill, None);
        assert_eq!(look.shadow_fill_chroma, None);
        assert_eq!(look.shadow_normalize, None);
    }
}

#[cfg(test)]
mod hair_look_flag_tests {
    use super::{extract_value_flag, parse_hair_look};

    #[test]
    fn hair_look_parses_all_six_fields_and_rejects_unknown_keys() {
        let look = parse_hair_look(
            "melanin=0.7,redness=0.12,rough_long=0.4,rough_az=0.55,tilt=0.1,gain=0.5",
        )
        .unwrap();
        assert_eq!(look.melanin, Some(0.7));
        assert_eq!(look.pheomelanin_redness, Some(0.12));
        assert_eq!(look.roughness_longitudinal, Some(0.4));
        assert_eq!(look.roughness_azimuthal, Some(0.55));
        assert_eq!(look.cuticle_tilt_rad, Some(0.1));
        assert_eq!(look.dual_lobe_gain, Some(0.5));
        assert_eq!(
            parse_hair_look("dual=1.5").unwrap().dual_scatter_scale,
            Some(1.5)
        );
        let shadow = parse_hair_look("shadow_strength=0.5,shadow_fill=3.0").unwrap();
        assert_eq!(shadow.shadow_strength, Some(0.5));
        assert_eq!(shadow.shadow_fill, Some(3.0));
        assert_eq!(
            parse_hair_look("shadow_chroma=0.5")
                .unwrap()
                .shadow_fill_chroma,
            Some(0.5)
        );
        assert_eq!(
            parse_hair_look("subdiv=1").unwrap().hero_subdivisions,
            Some(1)
        );
        assert!(parse_hair_look("subdiv=0").is_err());
        assert!(parse_hair_look("subdiv=5").is_err());
        let tinted = parse_hair_look("tint=1/0.85/0.72").unwrap();
        assert_eq!(tinted.tint_rgb, Some([1.0, 0.85, 0.72]));
        assert!(parse_hair_look("tint=1/0.85").is_err());
        assert!(parse_hair_look("tint=1/NaN/0.72").is_err());
        assert!(parse_hair_look("tint=1/-0.2/0.72").is_err());
        assert!(parse_hair_look("nope=1").is_err());
        assert!(parse_hair_look("melanin=NaN").is_err());
        let mut parsed = ["foreplay-editor", "--hair-look", "gain=0.5"]
            .iter()
            .map(|item| (*item).to_string())
            .collect::<Vec<_>>();
        assert_eq!(
            extract_value_flag(&mut parsed, "--hair-look")
                .unwrap()
                .as_deref(),
            Some("gain=0.5")
        );
        assert_eq!(parsed.len(), 1);
    }
}

#[cfg(test)]
mod hair_legacy_look_tests {
    use super::{hair_legacy_look, hair_round12_look, hair_round14_look};

    #[test]
    fn legacy_hair_look_restores_the_round10_fields() {
        let look = hair_legacy_look();
        assert_eq!(look.melanin, Some(0.83));
        assert_eq!(look.pheomelanin_redness, Some(0.24));
        assert_eq!(look.roughness_longitudinal, Some(0.22));
        assert_eq!(look.roughness_azimuthal, Some(0.34));
        assert_eq!(look.cuticle_tilt_rad, Some(0.058));
        assert_eq!(look.dual_lobe_gain, Some(1.15));
    }

    #[test]
    fn round14_look_restores_pre_dual_scatter_default_fields() {
        let look = hair_round14_look();
        assert_eq!(look.melanin, Some(0.83));
        assert_eq!(look.pheomelanin_redness, Some(0.60));
        assert_eq!(look.roughness_longitudinal, Some(0.55));
        assert_eq!(look.roughness_azimuthal, Some(0.75));
        assert_eq!(look.tint_rgb, Some([1.0, 0.85, 0.72]));
        assert_eq!(look.dual_scatter_scale, Some(1.0));
    }

    #[test]
    fn round12_look_restores_previous_default_fields() {
        let look = hair_round12_look();
        assert_eq!(look.melanin, Some(0.83));
        assert_eq!(look.pheomelanin_redness, Some(0.24));
        assert_eq!(look.roughness_longitudinal, Some(0.55));
        assert_eq!(look.roughness_azimuthal, Some(0.75));
        assert_eq!(look.cuticle_tilt_rad, Some(0.058));
        assert_eq!(look.dual_lobe_gain, Some(1.15));
        assert_eq!(look.tint_rgb, Some([1.0, 1.0, 1.0]));
    }
}

#[cfg(test)]
mod tessera_window_view_mode_tests {
    use super::{WindowCaptureScene, parse_view_mode_3d, parse_window_capture_scene};
    use foreplay_editor::tabs::viewport_3d::ViewMode3D;

    #[test]
    fn tessera_window_view_mode_names_parse() {
        for name in ["tessera-visbuf", "TesseraVisBuf", "tessera_visbuf", "visbuf"] {
            assert_eq!(parse_view_mode_3d(name).unwrap(), ViewMode3D::TesseraVisBuf);
        }
        assert_eq!(
            parse_view_mode_3d("lit-pbr-agx").unwrap(),
            ViewMode3D::LitPbrAgx
        );
        assert!(parse_view_mode_3d("nope").is_err());
    }

    #[test]
    fn tessera_window_capture_scene_names_parse() {
        assert_eq!(
            parse_window_capture_scene("gate-sphere").unwrap(),
            WindowCaptureScene::GateSphere
        );
        assert_eq!(
            parse_window_capture_scene("sphere").unwrap(),
            WindowCaptureScene::GateSphere
        );
        assert_eq!(
            parse_window_capture_scene("tessera-1m").unwrap(),
            WindowCaptureScene::Tessera1m
        );
        assert!(parse_window_capture_scene("nope").is_err());
    }
}
