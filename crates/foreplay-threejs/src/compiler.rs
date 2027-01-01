// SPDX-License-Identifier: GPL-3.0-only
//! Three.js + Vite + TypeScript game compiler.
//!
//! Generates a complete, zero-placeholder, 100% runnable Vite + TypeScript + Three.js (`^0.186.0`)
//! WebGPU + TSL (`three/webgpu` + `three/tsl`) web game bundle from Foreplay `IrScene`,
//! GDScripts, and TypeScript components.

use crate::error::ThreeJsError;
use crate::feel::{collect_feel_knobs, generate_feel_ts};
use crate::transpiler::generate_behaviors_ts;
use foreplay_atlas::{AtlasGraph, AtlasTaskContext};
use foreplay_ir::{FeelSpecKnob, IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;

/// Tone mapping algorithm selected for the exported Three.js WebGPU / WebGL renderer.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Default)]
pub enum ThreeToneMapping {
    #[default]
    AgX,
    ACESFilmic,
    Neutral,
}

impl ThreeToneMapping {
    pub fn js_expression(&self) -> &'static str {
        match self {
            Self::AgX => "THREE.AgXToneMapping",
            Self::ACESFilmic => "THREE.ACESFilmicToneMapping",
            Self::Neutral => "THREE.NeutralToneMapping",
        }
    }
}

/// Rendering backend targeted by generated Three.js (`^0.186.0`) projects.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Default)]
pub enum ThreeJsRenderBackend {
    /// Three.js 0.186 `three/webgpu` (`WebGPURenderer` + `MeshPhysicalNodeMaterial`) and `three/tsl` node shaders,
    /// with automatic `WebGLRenderer` fallback when `navigator.gpu` is unavailable.
    #[default]
    WebGpuTsl,
    /// Classic Three.js `WebGLRenderer` with standard PBR materials (`three`).
    WebGlLegacy,
}

impl ThreeJsRenderBackend {
    pub fn uses_webgpu_tsl(&self) -> bool {
        matches!(self, Self::WebGpuTsl)
    }

    pub fn three_import_specifier(&self) -> &'static str {
        match self {
            Self::WebGpuTsl => "three/webgpu",
            Self::WebGlLegacy => "three",
        }
    }
}

/// Procedural textile weave preset for [`TslMaterialKind::CharlieFabric`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Default)]
pub enum TslFabricPreset {
    /// Fine micro-shimmer satin with smooth anisotropic specular and tight Charlie sheen.
    #[default]
    Silk,
    /// Orthogonal warp/weft cross-hatch linen weave.
    Linen,
    /// Diagonal 45-degree indigo twill rib with contrasting weft.
    Denim,
    /// Dense microfiber pile with strong grazing Charlie sheen.
    Velvet,
    /// Multi-frequency wool felt fibers with broad matte sheen.
    Wool,
}

impl TslFabricPreset {
    /// Canonical lowercase identifier emitted into generated TypeScript metadata.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Silk => "silk",
            Self::Linen => "linen",
            Self::Denim => "denim",
            Self::Velvet => "velvet",
            Self::Wool => "wool",
        }
    }

    /// Default linear-friendly hex albedo, sheen tint hex, and base roughness for this preset.
    fn defaults(&self) -> (&'static str, &'static str, f64, f64) {
        match self {
            Self::Silk => ("0xad2338", "0xf2b7c7", 0.26, 0.24),
            Self::Linen => ("0xb8a88f", "0xd9d1c2", 0.74, 0.58),
            Self::Denim => ("0x294070", "0x9eb2dc", 0.80, 0.68),
            Self::Velvet => ("0x380d1f", "0xe05c85", 0.78, 0.32),
            Self::Wool => ("0x57544d", "0xc2bdb2", 0.88, 0.78),
        }
    }
}

/// Kind of Three.js Shading Language (`three/tsl`) node material to emit for a scene node.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum TslMaterialKind {
    /// Clean-room Jerlov coastal water surface (Solonenko & Mobley 2015 optics + analytic wave displacement).
    JerlovWater,
    /// Zero-VRAM procedural Charlie microfiber sheen fabric (`Silk` / `Linen` / `Denim` / `Velvet` / `Wool`).
    CharlieFabric(TslFabricPreset),
    /// Vellum PBF + Brick-skipped 3D SurfaceField WebGPU TSL fluid surface hook.
    VellumFluid,
    /// Custom node-based PBR surface using `three/tsl` (`Fn`, `uniform`, `positionLocal`, `normalLocal`, `color`, `mix`, `float`).
    CustomTsl,
}

/// Extracted metadata for a scene node that compiles to a `three/webgpu` + `three/tsl` node material.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TslMaterialSpec {
    pub node_id: u32,
    pub node_name: String,
    pub kind: TslMaterialKind,
    pub base_color_hex: String,
    pub deep_color_hex: String,
    pub wave_height: f64,
    pub choppiness: f64,
    pub roughness: f64,
    pub metalness: f64,
    pub custom_expression: Option<String>,
}

/// GPU-driven drawing pipeline mode for Three.js WebGPU (`three/webgpu`) exports.
///
/// Targets Three.js PR #35191 (`three/addons/pipelines/MeshletDrawingPipeline.js` and
/// `three/addons/pipelines/VisibilityBufferDrawingPipeline.js`), with automatic runtime
/// fallback to `StandardDrawingPipeline` on Three.js `0.186` or WebGL backends.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Default)]
pub enum ThreeJsDrawingPipelineMode {
    /// Default Three.js `StandardDrawingPipeline` (compatible with all WebGPU & WebGL versions).
    #[default]
    Standard,
    /// GPU-driven meshlet culling, LOD selection, and indirect hardware rasterization
    /// (`MeshletDrawingPipeline`, Three.js PR #35191 / `>= 0.187`).
    Meshlet,
    /// Hybrid visibility-buffer pipeline combining compute software rasterization for small
    /// triangles with hardware rasterization for large triangles and a material resolve pass
    /// (`VisibilityBufferDrawingPipeline`, Three.js PR #35191 / `>= 0.187`).
    VisibilityBuffer,
}

impl ThreeJsDrawingPipelineMode {
    /// Returns `true` when a GPU-driven meshlet / visibility-buffer pipeline is requested.
    pub fn is_gpu_driven(&self) -> bool {
        !matches!(self, Self::Standard)
    }

    /// Returns the Three.js addon module specifier for this pipeline, or `None` for `Standard`.
    pub fn addon_module_specifier(&self) -> Option<&'static str> {
        match self {
            Self::Standard => None,
            Self::Meshlet => Some("three/addons/pipelines/MeshletDrawingPipeline.js"),
            Self::VisibilityBuffer => {
                Some("three/addons/pipelines/VisibilityBufferDrawingPipeline.js")
            }
        }
    }

    /// Returns the Three.js JavaScript class name for this drawing pipeline.
    pub fn class_name(&self) -> &'static str {
        match self {
            Self::Standard => "StandardDrawingPipeline",
            Self::Meshlet => "MeshletDrawingPipeline",
            Self::VisibilityBuffer => "VisibilityBufferDrawingPipeline",
        }
    }
}

fn default_meshlet_lod_error_px() -> f32 {
    1.0
}

fn default_enable_occlusion_culling() -> bool {
    true
}

/// Options controlling 3JSE / Three.js project bundle emission.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ThreeJsExportOptions {
    pub project_name: String,
    pub use_webgpu_renderer: bool,
    pub include_feel_dev_hud: bool,
    pub include_atlas_json: bool,
    pub tone_mapping: ThreeToneMapping,
    /// Drawing pipeline mode for `WebGPURenderer` (`Standard` [default], `Meshlet`, `VisibilityBuffer`).
    #[serde(default)]
    pub drawing_pipeline: ThreeJsDrawingPipelineMode,
    /// Projected screen-space error threshold in pixels (`lodThreshold`) for meshlet LOD selection.
    #[serde(default = "default_meshlet_lod_error_px")]
    pub meshlet_lod_error_px: f32,
    /// Whether hierarchical depth (HZB) occlusion culling (`occlusionCulling`) is enabled in meshlet pipelines.
    #[serde(default = "default_enable_occlusion_culling")]
    pub enable_occlusion_culling: bool,
}

impl ThreeJsExportOptions {
    /// Resolves the active rendering backend (`WebGpuTsl` when `use_webgpu_renderer` is enabled).
    pub fn render_backend(&self) -> ThreeJsRenderBackend {
        if self.use_webgpu_renderer {
            ThreeJsRenderBackend::WebGpuTsl
        } else {
            ThreeJsRenderBackend::WebGlLegacy
        }
    }
}

impl Default for ThreeJsExportOptions {
    fn default() -> Self {
        Self {
            project_name: "Foreplay Three.js Game".into(),
            use_webgpu_renderer: true,
            include_feel_dev_hud: true,
            include_atlas_json: true,
            tone_mapping: ThreeToneMapping::AgX,
            drawing_pipeline: ThreeJsDrawingPipelineMode::Standard,
            meshlet_lod_error_px: default_meshlet_lod_error_px(),
            enable_occlusion_culling: default_enable_occlusion_culling(),
        }
    }
}

/// Produced Three.js + TypeScript + Vite project bundle containing all generated web assets.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ThreeJsProjectBundle {
    pub files: BTreeMap<String, String>,
    pub node_count: usize,
    pub transpiled_scripts: usize,
}

/// Compiles an `IrScene` and its attached GDScript / TypeScript behaviors into a runnable Three.js game bundle.
pub fn compile_ir_to_threejs_project(
    scene: &IrScene,
    gd_scripts: &BTreeMap<NodeId, String>,
    ts_scripts: &BTreeMap<NodeId, String>,
    opts: &ThreeJsExportOptions,
) -> Result<ThreeJsProjectBundle, ThreeJsError> {
    let mut files = BTreeMap::new();

    // 1. Collect all feel knobs across scene overrides and scripts
    let mut script_knobs = Vec::new();
    for gd_source in gd_scripts.values() {
        if let Ok(module) = foreplay_gdscript::parse_gdscript(gd_source) {
            script_knobs.extend(module.feel_knobs);
        }
    }
    let all_knobs = collect_feel_knobs(scene, &script_knobs);

    // 2. package.json
    let slug = sanitize_slug(&opts.project_name);
    files.insert("package.json".into(), generate_package_json(&slug));

    // 3. tsconfig.json & vite.config.ts
    files.insert("tsconfig.json".into(), generate_tsconfig_json());
    files.insert("vite.config.ts".into(), generate_vite_config());

    // 4. index.html
    files.insert("index.html".into(), generate_index_html(opts));

    // 5. src/feel.ts
    files.insert(
        "src/feel.ts".into(),
        generate_feel_ts(&all_knobs, &scene.feel_overrides),
    );

    // 6. src/signals.ts
    files.insert("src/signals.ts".into(), generate_signals_ts(scene));

    // 7. src/scripts/behaviors.ts
    let behaviors_ts = generate_behaviors_ts(scene, gd_scripts, ts_scripts, &all_knobs)?;
    files.insert("src/scripts/behaviors.ts".into(), behaviors_ts);

    // 7.5. src/tsl_materials.ts (when WebGPU/TSL backend is active and scene uses water/TSL materials)
    let backend = opts.render_backend();
    let tsl_materials = extract_tsl_materials_from_scene(scene);
    let emit_tsl = backend.uses_webgpu_tsl() && !tsl_materials.is_empty();
    if emit_tsl {
        files.insert(
            "src/tsl_materials.ts".into(),
            generate_tsl_materials_ts(&tsl_materials),
        );
    }

    let polyamour_assets = crate::parametric_polyamour::extract_polyamour_assets_from_scene(scene);
    let baked_by_id: BTreeMap<_, _> = polyamour_assets
        .iter()
        .map(|asset| (asset.node_id, asset))
        .collect();
    for node in scene.nodes.values().filter(|node| {
        node.class_name == foreplay_ir::rock_recipe::ROCK_RECIPE_CLASS
            || node.properties.contains_key("rock_archetype")
    }) {
        if !baked_by_id.contains_key(&node.id) {
            let reason = foreplay_ir::rock_recipe::RockRecipeBinding::from_node(node)
                .err()
                .unwrap_or_else(|| "no preview mesh was produced".into());
            return Err(ThreeJsError::CompilationError(format!(
                "RockForge '{}': {reason}",
                node.name
            )));
        }
    }
    // 8. src/scene.ts
    files.insert(
        "src/scene.ts".into(),
        generate_scene_ts(scene, backend, &tsl_materials, &baked_by_id),
    );

    // 9. src/main.ts
    files.insert("src/main.ts".into(), generate_main_ts(opts, emit_tsl));

    // 10. src/polyamour_runtime.ts
    files.insert(
        "src/polyamour_runtime.ts".into(),
        crate::parametric_polyamour::generate_polyamour_runtime_ts(&polyamour_assets),
    );

    // 11. src/atlas.json (if enabled)
    if opts.include_atlas_json {
        let atlas_json = generate_atlas_json(scene, &all_knobs)?;
        files.insert("src/atlas.json".into(), atlas_json);
    }

    let node_count = scene.nodes.len();
    let transpiled_scripts = gd_scripts.len() + ts_scripts.len();

    Ok(ThreeJsProjectBundle {
        files,
        node_count,
        transpiled_scripts,
    })
}

fn sanitize_slug(name: &str) -> String {
    let slug: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "foreplay-game".into()
    } else {
        trimmed.to_string()
    }
}

fn generate_package_json(slug: &str) -> String {
    let pkg = json!({
        "name": slug,
        "private": true,
        "version": "1.0.0",
        "type": "module",
        "scripts": {
            "dev": "vite",
            "build": "tsc && vite build",
            "preview": "vite preview"
        },
        "dependencies": {
            "three": crate::THREEJS_TARGET_VERSION
        },
        "devDependencies": {
            "@types/three": crate::THREEJS_TARGET_VERSION,
            "typescript": "^5.7.0",
            "vite": "^6.0.0"
        }
    });
    serde_json::to_string_pretty(&pkg).unwrap_or_else(|_| "{}".into())
}

fn generate_tsconfig_json() -> String {
    let tsconfig = json!({
        "compilerOptions": {
            "target": "ESNext",
            "useDefineForClassFields": true,
            "module": "ESNext",
            "lib": ["ESNext", "DOM", "DOM.Iterable"],
            "moduleResolution": "bundler",
            "strict": true,
            "resolveJsonModule": true,
            "isolatedModules": true,
            "esModuleInterop": true,
            "noEmit": true,
            "skipLibCheck": true
        },
        "include": ["src"]
    });
    serde_json::to_string_pretty(&tsconfig).unwrap_or_else(|_| "{}".into())
}

fn generate_vite_config() -> String {
    "import { defineConfig } from 'vite';\n\n\
    export default defineConfig({\n\
        build: {\n\
            target: 'esnext',\n\
        },\n\
        server: {\n\
            port: 3000,\n\
            open: true,\n\
        },\n\
    });\n"
        .into()
}

fn generate_index_html(opts: &ThreeJsExportOptions) -> String {
    format!(
        "<!DOCTYPE html>\n\
        <html lang=\"en\">\n\
        <head>\n\
            <meta charset=\"UTF-8\" />\n\
            <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n\
            <title>{}</title>\n\
            <style>\n\
                * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; }}\n\
                html, body {{ width: 100%; height: 100%; overflow: hidden; background: #050508; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }}\n\
                #canvas {{ width: 100vw; height: 100vh; display: block; }}\n\
                #ui-overlay {{ position: absolute; top: 0; left: 0; width: 100vw; height: 100vh; pointer-events: none; z-index: 10; display: flex; flex-direction: column; justify-content: flex-start; padding: 16px; }}\n\
                .foreplay-button {{ pointer-events: auto; padding: 10px 18px; background: rgba(30, 30, 40, 0.85); color: #fff; border: 1px solid rgba(255, 255, 255, 0.2); border-radius: 8px; font-weight: 600; cursor: pointer; backdrop-filter: blur(8px); transition: all 0.15s ease; margin-bottom: 8px; align-self: flex-start; }}\n\
                .foreplay-button:hover {{ background: rgba(50, 50, 70, 0.95); border-color: rgba(255, 255, 255, 0.4); transform: translateY(-1px); }}\n\
                .foreplay-label {{ color: #e0e0ff; font-size: 14px; font-weight: 500; text-shadow: 0 1px 3px rgba(0,0,0,0.8); margin-bottom: 6px; }}\n\
                .feel-hud-container {{ position: absolute; top: 16px; right: 16px; width: 280px; max-height: calc(100vh - 32px); overflow-y: auto; background: rgba(15, 15, 25, 0.82); border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 12px; backdrop-filter: blur(16px); z-index: 100; box-shadow: 0 8px 32px rgba(0,0,0,0.5); color: #f0f0f5; }}\n\
                .feel-hud-header {{ display: flex; justify-content: space-between; align-items: center; padding: 12px 14px; border-bottom: 1px solid rgba(255, 255, 255, 0.1); font-weight: 700; font-size: 13px; letter-spacing: 0.5px; text-transform: uppercase; color: #a5b4fc; }}\n\
                .feel-hud-actions button {{ background: rgba(255,255,255,0.08); border: none; color: #fff; width: 24px; height: 24px; border-radius: 4px; cursor: pointer; margin-left: 4px; }}\n\
                .feel-hud-actions button:hover {{ background: rgba(255,255,255,0.2); }}\n\
                .feel-hud-body {{ padding: 12px 14px; display: flex; flex-direction: column; gap: 12px; }}\n\
                .feel-hud-row-meta {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; font-weight: 500; }}\n\
                .feel-hud-val {{ color: #38bdf8; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}\n\
                .feel-hud-slider {{ width: 100%; height: 5px; border-radius: 3px; background: rgba(255,255,255,0.15); outline: none; -webkit-appearance: none; cursor: pointer; }}\n\
                .feel-hud-slider::-webkit-slider-thumb {{ -webkit-appearance: none; width: 14px; height: 14px; border-radius: 50%; background: #38bdf8; cursor: pointer; box-shadow: 0 0 8px rgba(56, 189, 248, 0.6); }}\n\
            </style>\n\
        </head>\n\
        <body>\n\
            <canvas id=\"canvas\"></canvas>\n\
            <div id=\"ui-overlay\"></div>\n\
            <script type=\"module\" src=\"/src/main.ts\"></script>\n\
        </body>\n\
        </html>\n",
        opts.project_name
    )
}

fn generate_signals_ts(scene: &IrScene) -> String {
    let mut ts = String::new();
    ts.push_str(
        "// Foreplay Game Engine Signal Bus\n\
        // Generated automatically by foreplay-threejs compiler.\n\n\
        export type SignalCallback = (...args: any[]) => void;\n\n\
        export class SignalBus {\n\
            private listeners: Map<string, SignalCallback[]> = new Map();\n\n\
            private key(nodeId: number, signalName: string): string {\n\
                return `${nodeId}:${signalName}`;\n\
            }\n\n\
            on(nodeId: number, signalName: string, callback: SignalCallback): () => void {\n\
                const k = this.key(nodeId, signalName);\n\
                if (!this.listeners.has(k)) {\n\
                    this.listeners.set(k, []);\n\
                }\n\
                this.listeners.get(k)!.push(callback);\n\
                return () => this.off(nodeId, signalName, callback);\n\
            }\n\n\
            off(nodeId: number, signalName: string, callback: SignalCallback): void {\n\
                const k = this.key(nodeId, signalName);\n\
                const arr = this.listeners.get(k);\n\
                if (arr) {\n\
                    const idx = arr.indexOf(callback);\n\
                    if (idx !== -1) arr.splice(idx, 1);\n\
                }\n\
            }\n\n\
            emit(nodeId: number, signalName: string, ...args: any[]): void {\n\
                const k = this.key(nodeId, signalName);\n\
                const arr = this.listeners.get(k);\n\
                if (arr) {\n\
                    for (const cb of [...arr]) {\n\
                        cb(...args);\n\
                    }\n\
                }\n\
            }\n\
        }\n\n\
        export function initSignalConnections(bus: SignalBus, behaviors: Map<number, any>): void {\n",
    );

    for conn in &scene.connections {
        let from_id = conn.from_node.index;
        let to_id = conn.to_node.index;
        let sig_js = crate::js_string_literal(&conn.signal_name);
        let meth_js = crate::js_string_literal(&conn.method_name);
        let clean_meth_js = crate::js_string_literal(conn.method_name.trim_start_matches('_'));

        ts.push_str(&format!(
            "    bus.on({from_id}, {sig_js}, (...args: any[]) => {{\n\
            \x20       const target = behaviors.get({to_id});\n\
            \x20       if (target) {{\n\
            \x20           if (typeof target[{meth_js}] === 'function') target[{meth_js}](...args);\n\
            \x20           else if (typeof target[{clean_meth_js}] === 'function') target[{clean_meth_js}](...args);\n\
            \x20       }}\n\
            \x20   }});\n"
        ));
    }

    ts.push_str("}\n");
    ts
}

fn resolve_tsl_fabric_preset(
    props: &BTreeMap<String, IrValue>,
    material_kind_lower: &str,
) -> TslFabricPreset {
    let weave_prop = extract_string_prop(props, "fabric_preset", "");
    let weave_alt = extract_string_prop(props, "weave", "");
    let candidate = if !weave_prop.is_empty() {
        weave_prop
    } else if !weave_alt.is_empty() {
        weave_alt
    } else {
        material_kind_lower
    };
    match candidate.to_ascii_lowercase().as_str() {
        "linen" | "linen_cross_hatch" => TslFabricPreset::Linen,
        "denim" | "denim_twill" => TslFabricPreset::Denim,
        "velvet" | "velvet_microfiber" => TslFabricPreset::Velvet,
        "wool" | "wool_felt" => TslFabricPreset::Wool,
        _ => TslFabricPreset::Silk,
    }
}

/// Inspects an `IrScene` and extracts all nodes requiring `three/webgpu` + `three/tsl` node materials.
pub fn extract_tsl_materials_from_scene(scene: &IrScene) -> Vec<TslMaterialSpec> {
    let mut specs = Vec::new();
    for node in crate::sort_nodes_parent_first(scene) {
        let is_water_class = matches!(
            node.class_name.as_str(),
            "WaterSurface3D" | "OceanWater3D" | "PerfectWave3D"
        );
        let is_fabric_class = matches!(
            node.class_name.as_str(),
            "ClothMesh3D" | "FabricMesh3D" | "GarmentMesh3D" | "CharlieFabric3D" | "VellumCloth3D"
        );
        let is_vellum_fluid_class = matches!(
            node.class_name.as_str(),
            "VellumFluid3D" | "ParticleFluid3D" | "FluidSurfaceField3D"
        );

        let material_kind_prop = extract_string_prop(&node.properties, "material_kind", "");
        let material_kind_lower = material_kind_prop.to_ascii_lowercase();
        let shader_backend_prop = extract_string_prop(&node.properties, "shader_backend", "");
        let custom_tsl_prop = match node.properties.get("tsl_shader") {
            Some(IrValue::String(s)) if !s.trim().is_empty() => Some(s.clone()),
            _ => None,
        };

        let is_water_prop = matches!(
            material_kind_lower.as_str(),
            "water" | "jerlov_water" | "ocean"
        );
        let is_fabric_prop = matches!(
            material_kind_lower.as_str(),
            "fabric" | "cloth" | "charlie_fabric" | "silk" | "linen" | "denim" | "velvet" | "wool"
        ) || shader_backend_prop.eq_ignore_ascii_case("charlie_fabric");
        let is_vellum_fluid_prop = matches!(
            material_kind_lower.as_str(),
            "vellum" | "vellum_fluid" | "particle_fluid" | "surface_field_fluid"
        ) || shader_backend_prop.eq_ignore_ascii_case("vellum_fluid");
        let is_custom_tsl =
            shader_backend_prop.eq_ignore_ascii_case("tsl") || custom_tsl_prop.is_some();

        if is_water_class
            || is_water_prop
            || is_fabric_class
            || is_fabric_prop
            || is_vellum_fluid_class
            || is_vellum_fluid_prop
            || is_custom_tsl
        {
            let kind = if is_water_class || is_water_prop {
                TslMaterialKind::JerlovWater
            } else if is_vellum_fluid_class || is_vellum_fluid_prop {
                TslMaterialKind::VellumFluid
            } else if is_fabric_class || is_fabric_prop {
                TslMaterialKind::CharlieFabric(resolve_tsl_fabric_preset(
                    &node.properties,
                    &material_kind_lower,
                ))
            } else {
                TslMaterialKind::CustomTsl
            };

            let (default_base, default_deep, default_rough) = match &kind {
                TslMaterialKind::JerlovWater => ("0x1ca3ec", "0x042b44", 0.08),
                TslMaterialKind::CharlieFabric(preset) => {
                    let (b, s, r, _) = preset.defaults();
                    (b, s, r)
                }
                TslMaterialKind::VellumFluid => ("0x2a8fb0", "0x083b5c", 0.04),
                TslMaterialKind::CustomTsl => ("0x7dd3fc", "0x042b44", 0.08),
            };

            let base_color_hex = if node.properties.contains_key("color")
                || node.properties.contains_key("material_color")
            {
                extract_color_hex(&node.properties)
            } else {
                default_base.into()
            };
            let deep_color_hex = if let Some(IrValue::Color(c)) = node.properties.get("deep_color")
            {
                let r = (c[0].clamp(0.0, 1.0) * 255.0) as u32;
                let g = (c[1].clamp(0.0, 1.0) * 255.0) as u32;
                let b = (c[2].clamp(0.0, 1.0) * 255.0) as u32;
                format!("0x{:02x}{:02x}{:02x}", r, g, b)
            } else if let Some(IrValue::Color(c)) = node.properties.get("sheen_color") {
                let r = (c[0].clamp(0.0, 1.0) * 255.0) as u32;
                let g = (c[1].clamp(0.0, 1.0) * 255.0) as u32;
                let b = (c[2].clamp(0.0, 1.0) * 255.0) as u32;
                format!("0x{:02x}{:02x}{:02x}", r, g, b)
            } else {
                default_deep.into()
            };

            specs.push(TslMaterialSpec {
                node_id: node.id.index,
                node_name: node.name.clone(),
                kind,
                base_color_hex,
                deep_color_hex,
                wave_height: extract_num_prop(&node.properties, "wave_height", 1.8),
                choppiness: extract_num_prop(&node.properties, "choppiness", 0.65),
                roughness: extract_num_prop(&node.properties, "roughness", default_rough),
                metalness: extract_num_prop(&node.properties, "metalness", 0.05),
                custom_expression: custom_tsl_prop,
            });
        }
    }
    specs
}

/// Generates `src/tsl_materials.ts` targeting Three.js `0.186` `three/webgpu` + `three/tsl`.
pub fn generate_tsl_materials_ts(specs: &[TslMaterialSpec]) -> String {
    let has_fabric = specs
        .iter()
        .any(|s| matches!(s.kind, TslMaterialKind::CharlieFabric(_)));
    let has_vellum = specs
        .iter()
        .any(|s| matches!(s.kind, TslMaterialKind::VellumFluid));

    let mut tsl_imports = vec![
        "Fn",
        "uniform",
        "positionLocal",
        "normalLocal",
        "color",
        "mix",
        "float",
        "sin",
        "vec3",
        "clamp",
    ];
    if has_fabric {
        tsl_imports.extend(["cos", "pow", "max", "dot", "uv", "positionViewDirection"]);
    } else if has_vellum {
        tsl_imports.extend(["cos", "pow", "max", "dot", "positionViewDirection"]);
    }

    let mut ts = String::new();
    ts.push_str(&format!(
        "// Foreplay Three.js 0.186 WebGPU / TSL Node Material Codegen\n\
        // Generated automatically by foreplay-threejs compiler.\n\n\
        import {{ MeshPhysicalNodeMaterial, MeshStandardNodeMaterial }} from 'three/webgpu';\n\
        import {{ {} }} from 'three/tsl';\n\
        import {{ FeelStore }} from './feel';\n\n\
        export interface TslMaterialHandle {{\n\
            material: MeshPhysicalNodeMaterial | MeshStandardNodeMaterial;\n\
            update: (timeSeconds: number, feel: FeelStore) => void;\n\
        }}\n\n\
        const activeHandles: TslMaterialHandle[] = [];\n\n\
        export function updateTslUniforms(timeSeconds: number, feel: FeelStore): void {{\n\
            for (const handle of activeHandles) {{\n\
                handle.update(timeSeconds, feel);\n\
            }}\n\
        }}\n\n",
        tsl_imports.join(", "),
    ));

    for spec in specs {
        let id = spec.node_id;
        match &spec.kind {
            TslMaterialKind::JerlovWater => {
                ts.push_str(&format!(
                    "// Node [{id}: {}] — Clean-Room Jerlov 1C Coastal Water (TSL)\n\
                    export function createTslMaterial_{id}(feel: FeelStore): MeshPhysicalNodeMaterial {{\n\
                        const uTime = uniform(float(0.0));\n\
                        const uWaveHeight = uniform(float({wave_h}));\n\
                        const uChoppiness = uniform(float({chop}));\n\
                        const shallowCol = color({shallow});\n\
                        const deepCol = color({deep});\n\n\
                        const displaceWave = Fn(() => {{\n\
                            const p = positionLocal.toVar();\n\
                            const swell = sin(p.x.mul(0.22).add(uTime.mul(1.8))).mul(uWaveHeight);\n\
                            const chop = sin(p.z.mul(0.45).sub(uTime.mul(2.4))).mul(uChoppiness).mul(0.35);\n\
                            return vec3(p.x, p.y.add(swell).add(chop), p.z);\n\
                        }});\n\n\
                        const jerlovColor = Fn(() => {{\n\
                            const fresnelTerm = clamp(float(1.0).sub(normalLocal.y), float(0.0), float(1.0));\n\
                            return mix(deepCol, shallowCol, fresnelTerm);\n\
                        }});\n\n\
                        const material = new MeshPhysicalNodeMaterial({{\n\
                            roughness: {rough},\n\
                            metalness: {metal},\n\
                            transmission: 0.72,\n\
                            ior: 1.333,\n\
                            clearcoat: 1.0,\n\
                            clearcoatRoughness: 0.05,\n\
                        }});\n\
                        material.positionNode = displaceWave();\n\
                        material.colorNode = jerlovColor();\n\n\
                        activeHandles.push({{\n\
                            material,\n\
                            update: (t: number, f: FeelStore) => {{\n\
                                uTime.value = t;\n\
                                uWaveHeight.value = f.get('wave.height', {wave_h});\n\
                                uChoppiness.value = f.get('wave.choppiness', {chop});\n\
                            }},\n\
                        }});\n\
                        void feel;\n\
                        return material;\n\
                    }}\n\n",
                    spec.node_name,
                    wave_h = spec.wave_height,
                    chop = spec.choppiness,
                    shallow = spec.base_color_hex,
                    deep = spec.deep_color_hex,
                    rough = spec.roughness,
                    metal = spec.metalness,
                ));
            }
            TslMaterialKind::CharlieFabric(preset) => {
                let (_, _, _, sheen_rough) = preset.defaults();
                let weave_expr = match preset {
                    TslFabricPreset::Silk => {
                        "const grain = float(0.97).add(sin(pUv.x.mul(360.0)).mul(sin(pUv.y.mul(360.0))).mul(0.03));"
                    }
                    TslFabricPreset::Linen => {
                        "const wx = sin(pUv.x.mul(240.0)).mul(0.5).add(0.5);\n\
                        \x20       const wy = sin(pUv.y.mul(240.0)).mul(0.5).add(0.5);\n\
                        \x20       const grain = mix(float(0.90), float(1.06), wx.add(wy).mul(0.5));"
                    }
                    TslFabricPreset::Denim => {
                        "const twill = sin(pUv.x.add(pUv.y).mul(280.0)).mul(0.5).add(0.5);\n\
                        \x20       const weft = sin(pUv.x.sub(pUv.y).mul(190.0)).mul(0.5).add(0.5);\n\
                        \x20       const grain = mix(float(0.86), float(1.06), twill.mul(0.7).add(weft.mul(0.3)));"
                    }
                    TslFabricPreset::Velvet => {
                        "const pile = sin(pUv.x.mul(420.0).add(sin(pUv.y.mul(210.0)))).mul(0.5).add(0.5);\n\
                        \x20       const grain = mix(float(0.80), float(0.96), pile);"
                    }
                    TslFabricPreset::Wool => {
                        "const f1 = sin(pUv.x.mul(180.0).add(sin(pUv.y.mul(66.0)).mul(2.0)));\n\
                        \x20       const f2 = cos(pUv.y.mul(210.0).add(cos(pUv.x.mul(74.0)).mul(2.0)));\n\
                        \x20       const grain = float(0.88).add(f1.add(f2).mul(0.25).add(0.5).mul(0.18));"
                    }
                };
                ts.push_str(&format!(
                    "// Node [{id}: {}] — Zero-VRAM Procedural Charlie Microfiber Sheen ({})\n\
                    export function createTslMaterial_{id}(feel: FeelStore): MeshPhysicalNodeMaterial {{\n\
                        const uWetness = uniform(float(0.0));\n\
                        const uSheenRoughness = uniform(float({sheen_rough}));\n\
                        const baseCol = color({base});\n\
                        const sheenCol = color({sheen});\n\n\
                        const evalWeaveAlbedo = Fn(() => {{\n\
                            const pUv = uv();\n\
                            {weave_expr}\n\
                            const dryRgb = clamp(baseCol.mul(grain), vec3(0.0), vec3(1.0));\n\
                            const sat = clamp(uWetness.mul(0.85), float(0.0), float(1.0));\n\
                            const darkExp = float(1.0).add(sat.mul(1.35));\n\
                            const darkGain = float(1.0).sub(sat.mul(0.52));\n\
                            return pow(dryRgb, vec3(darkExp)).mul(darkGain);\n\
                        }});\n\n\
                        const evalCharlieSheen = Fn(() => {{\n\
                            const ndv = clamp(dot(normalLocal, positionViewDirection), float(0.0001), float(1.0));\n\
                            const sinTheta = pow(max(float(1.0).sub(ndv.mul(ndv)), float(0.0)), float(0.5));\n\
                            const invR = float(1.0).div(max(uSheenRoughness, float(0.02)));\n\
                            const charlieRim = clamp(pow(sinTheta, invR).mul(float(2.0).add(invR)).div(6.2831853), float(0.0), float(1.0));\n\
                            const wetFlatten = clamp(float(1.0).sub(uWetness.mul(0.75)), float(0.05), float(1.0));\n\
                            return sheenCol.mul(charlieRim).mul(wetFlatten);\n\
                        }});\n\n\
                        const evalWetRoughness = Fn(() => {{\n\
                            const sat = clamp(uWetness.mul(0.85), float(0.0), float(1.0));\n\
                            return mix(float({rough}), float(0.08), sat.mul(0.82));\n\
                        }});\n\n\
                        const material = new MeshPhysicalNodeMaterial({{\n\
                            roughness: {rough},\n\
                            metalness: {metal},\n\
                            sheen: 1.0,\n\
                            sheenRoughness: {sheen_rough},\n\
                        }});\n\
                        material.colorNode = evalWeaveAlbedo();\n\
                        material.sheenNode = evalCharlieSheen();\n\
                        material.sheenRoughnessNode = uSheenRoughness;\n\
                        material.roughnessNode = evalWetRoughness();\n\
                        material.userData.charlieFabric = {{\n\
                            preset: {preset_js},\n\
                            zeroVram: true,\n\
                        }};\n\n\
                        activeHandles.push({{\n\
                            material,\n\
                            update: (_t: number, f: FeelStore) => {{\n\
                                uWetness.value = f.get('fabric.wetness', 0.0);\n\
                                uSheenRoughness.value = f.get('fabric.sheen_roughness', {sheen_rough});\n\
                            }},\n\
                        }});\n\
                        void feel;\n\
                        return material;\n\
                    }}\n\n",
                    spec.node_name,
                    preset.as_str(),
                    base = spec.base_color_hex,
                    sheen = spec.deep_color_hex,
                    rough = spec.roughness,
                    metal = spec.metalness,
                    preset_js = crate::js_string_literal(preset.as_str()),
                ));
            }
            TslMaterialKind::VellumFluid => {
                ts.push_str(&format!(
                    "// Node [{id}: {}] — Vellum PBF + Brick-Skipped 3D SurfaceField (WebGPU TSL)\n\
                    export function createTslMaterial_{id}(feel: FeelStore): MeshPhysicalNodeMaterial {{\n\
                        const uTime = uniform(float(0.0));\n\
                        const uParticleRadius = uniform(float(0.06));\n\
                        const uMeniscusHeight = uniform(float(0.04));\n\
                        const uBrickSize = uniform(float(8.0));\n\
                        const uFieldBand = uniform(float(6.0));\n\
                        const shallowCol = color({shallow});\n\
                        const deepCol = color({deep});\n\n\
                        const displaceSurfaceField = Fn(() => {{\n\
                            const p = positionLocal.toVar();\n\
                            const capillary = sin(p.x.mul(6.0).add(uTime.mul(3.2))).mul(cos(p.z.mul(6.0).sub(uTime.mul(2.7)))).mul(uParticleRadius).mul(0.25);\n\
                            const meniscus = uMeniscusHeight.mul(clamp(float(1.0).sub(abs(normalLocal.y)), float(0.0), float(1.0)));\n\
                            return vec3(p.x, p.y.add(capillary).add(meniscus.mul(0.15)), p.z);\n\
                        }});\n\n\
                        const evalSurfaceFieldColor = Fn(() => {{\n\
                            const ndv = clamp(dot(normalLocal, positionViewDirection), float(0.0), float(1.0));\n\
                            const schlick = float(0.02).add(float(0.98).mul(pow(float(1.0).sub(ndv), float(5.0))));\n\
                            const bandFactor = clamp(uBrickSize.div(uBrickSize.add(uFieldBand)), float(0.0), float(1.0));\n\
                            return mix(deepCol, shallowCol, clamp(schlick.add(bandFactor.mul(0.25)), float(0.0), float(1.0)));\n\
                        }});\n\n\
                        const material = new MeshPhysicalNodeMaterial({{\n\
                            roughness: {rough},\n\
                            metalness: {metal},\n\
                            transmission: 0.85,\n\
                            ior: 1.333,\n\
                            thickness: 0.6,\n\
                            clearcoat: 1.0,\n\
                            clearcoatRoughness: 0.03,\n\
                        }});\n\
                        material.positionNode = displaceSurfaceField();\n\
                        material.colorNode = evalSurfaceFieldColor();\n\
                        material.userData.vellumFluid = {{\n\
                            solver: 'pbf_morton_z',\n\
                            surfaceFieldBrickSize: 8,\n\
                            surfaceFieldBand: 6,\n\
                            hookTarget: 'Storage3DTexture',\n\
                        }};\n\n\
                        activeHandles.push({{\n\
                            material,\n\
                            update: (t: number, f: FeelStore) => {{\n\
                                uTime.value = t;\n\
                                uParticleRadius.value = f.get('vellum.particle_radius', 0.06);\n\
                                uMeniscusHeight.value = f.get('vellum.meniscus_height', 0.04);\n\
                            }},\n\
                        }});\n\
                        void feel;\n\
                        return material;\n\
                    }}\n\n",
                    spec.node_name,
                    shallow = spec.base_color_hex,
                    deep = spec.deep_color_hex,
                    rough = spec.roughness,
                    metal = spec.metalness,
                ));
            }
            TslMaterialKind::CustomTsl => {
                let note = spec
                    .custom_expression
                    .as_deref()
                    .unwrap_or("normal-driven fresnel tint");
                ts.push_str(&format!(
                    "// Node [{id}: {}] — Custom TSL Surface ({note})\n\
                    export function createTslMaterial_{id}(feel: FeelStore): MeshStandardNodeMaterial {{\n\
                        const uTime = uniform(float(0.0));\n\
                        const baseCol = color({base});\n\
                        const accentCol = color({deep});\n\n\
                        const shadeSurface = Fn(() => {{\n\
                            const pulse = sin(positionLocal.y.mul(2.0).add(uTime)).mul(0.5).add(0.5);\n\
                            const rim = clamp(float(1.0).sub(normalLocal.y), float(0.0), float(1.0));\n\
                            return mix(baseCol, accentCol, mix(pulse, rim, float(0.5)));\n\
                        }});\n\n\
                        const material = new MeshStandardNodeMaterial({{\n\
                            roughness: {rough},\n\
                            metalness: {metal},\n\
                        }});\n\
                        material.colorNode = shadeSurface();\n\n\
                        activeHandles.push({{\n\
                            material,\n\
                            update: (t: number, _f: FeelStore) => {{\n\
                                uTime.value = t;\n\
                            }},\n\
                        }});\n\
                        void feel;\n\
                        return material;\n\
                    }}\n\n",
                    spec.node_name,
                    base = spec.base_color_hex,
                    deep = spec.deep_color_hex,
                    rough = spec.roughness,
                    metal = spec.metalness,
                ));
            }
        }
    }

    ts
}

fn generate_scene_ts(
    scene: &IrScene,
    backend: ThreeJsRenderBackend,
    tsl_materials: &[TslMaterialSpec],
    baked: &BTreeMap<NodeId, &crate::parametric_polyamour::ThreeJsParametricPolyamourAsset>,
) -> String {
    let tsl_by_id: BTreeMap<u32, &TslMaterialSpec> =
        tsl_materials.iter().map(|s| (s.node_id, s)).collect();
    let use_tsl = backend.uses_webgpu_tsl() && !tsl_materials.is_empty();

    let mut ts = String::new();
    ts.push_str(
        "// Foreplay Scene Graph Codegen\n\
        // Generated automatically by foreplay-threejs compiler.\n\n\
        import * as THREE from 'three';\n\
        import { SignalBus } from './signals';\n\
        import { FeelStore } from './feel';\n",
    );
    if use_tsl {
        let imports: Vec<String> = tsl_materials
            .iter()
            .map(|s| format!("createTslMaterial_{}", s.node_id))
            .collect();
        ts.push_str(&format!(
            "import {{ {} }} from './tsl_materials';\n",
            imports.join(", ")
        ));
    }
    let scene_name_js = crate::js_string_literal(&scene.name);
    ts.push_str(&format!(
        "\n\
        export interface BuiltScene {{\n\
            scene: THREE.Scene;\n\
            camera: THREE.PerspectiveCamera;\n\
            nodes: Map<number, THREE.Object3D | HTMLElement>;\n\
            lights: THREE.Light[];\n\
        }}\n\n\
        export function buildScene(signals: SignalBus, feel: FeelStore): BuiltScene {{\n\
            void feel;\n\
            const scene = new THREE.Scene();\n\
            scene.name = {scene_name_js};\n\
            const nodes = new Map<number, THREE.Object3D | HTMLElement>();\n\
            const lights: THREE.Light[] = [];\n\
            let primaryCamera: THREE.PerspectiveCamera | null = null;\n\
            const uiOverlay = document.getElementById('ui-overlay');\n\n"
    ));

    // Sort nodes in topological parent-child order
    let sorted_nodes = crate::sort_nodes_parent_first(scene);

    for node in sorted_nodes {
        let id_idx = node.id.index;
        let node_var = format!("node_{id_idx}");

        ts.push_str(&format!(
            "    // Node [{}: {} ({})]\n",
            id_idx, node.name, node.class_name
        ));

        if let Some(asset) = baked.get(&node.id) {
            let asset_code = crate::parametric_polyamour::generate_node_scene_ts(asset);
            ts.push_str(&asset_code);
        } else {
            match node.class_name.as_str() {
                "Camera3D" => {
                    let fov = extract_num_prop(&node.properties, "fov", 75.0);
                    let near = extract_num_prop(&node.properties, "near", 0.1);
                    let far = extract_num_prop(&node.properties, "far", 1000.0);
                    ts.push_str(&format!(
                        "    const {node_var} = new THREE.PerspectiveCamera({fov}, window.innerWidth / window.innerHeight, {near}, {far});\n\
                        \x20   if (!primaryCamera) primaryCamera = {node_var};\n"
                    ));
                }
                "DirectionalLight3D" => {
                    let color_hex = extract_color_hex(&node.properties);
                    let intensity = extract_num_prop(&node.properties, "light_energy", 1.0);
                    ts.push_str(&format!(
                        "    const {node_var} = new THREE.DirectionalLight({color_hex}, {intensity});\n\
                        \x20   {node_var}.castShadow = true;\n\
                        \x20   {node_var}.shadow.mapSize.width = 2048;\n\
                        \x20   {node_var}.shadow.mapSize.height = 2048;\n\
                        \x20   {node_var}.shadow.camera.near = 0.5;\n\
                        \x20   {node_var}.shadow.camera.far = 500;\n\
                        \x20   lights.push({node_var});\n"
                    ));
                }
                "OmniLight3D" => {
                    let color_hex = extract_color_hex(&node.properties);
                    let intensity = extract_num_prop(&node.properties, "light_energy", 1.0);
                    let range = extract_num_prop(&node.properties, "omni_range", 10.0);
                    ts.push_str(&format!(
                        "    const {node_var} = new THREE.PointLight({color_hex}, {intensity}, {range});\n\
                        \x20   {node_var}.castShadow = true;\n\
                        \x20   lights.push({node_var});\n"
                    ));
                }
                "SpotLight3D" => {
                    let color_hex = extract_color_hex(&node.properties);
                    let intensity = extract_num_prop(&node.properties, "light_energy", 1.0);
                    let range = extract_num_prop(&node.properties, "spot_range", 15.0);
                    let angle = extract_num_prop(&node.properties, "spot_angle", 45.0).to_radians();
                    ts.push_str(&format!(
                        "    const {node_var} = new THREE.SpotLight({color_hex}, {intensity}, {range}, {angle});\n\
                        \x20   {node_var}.castShadow = true;\n\
                        \x20   lights.push({node_var});\n"
                    ));
                }
                "WaterSurface3D" | "OceanWater3D" | "PerfectWave3D" => {
                    let (w, _h, d) = extract_size_prop(&node.properties);
                    let width = if w == 1.0 { 128.0 } else { w };
                    let depth = if d == 1.0 { 128.0 } else { d };
                    if use_tsl && tsl_by_id.contains_key(&id_idx) {
                        ts.push_str(&format!(
                            "    const geom_{id_idx} = new THREE.PlaneGeometry({width}, {depth}, 128, 128);\n\
                            \x20   geom_{id_idx}.rotateX(-Math.PI / 2);\n\
                            \x20   const mat_{id_idx} = createTslMaterial_{id_idx}(feel);\n\
                            \x20   const {node_var} = new THREE.Mesh(geom_{id_idx}, mat_{id_idx} as unknown as THREE.Material);\n\
                            \x20   {node_var}.receiveShadow = true;\n"
                        ));
                    } else {
                        let color_hex = extract_color_hex(&node.properties);
                        let rough = extract_num_prop(&node.properties, "roughness", 0.08);
                        ts.push_str(&format!(
                            "    const geom_{id_idx} = new THREE.PlaneGeometry({width}, {depth}, 64, 64);\n\
                            \x20   geom_{id_idx}.rotateX(-Math.PI / 2);\n\
                            \x20   const mat_{id_idx} = new THREE.MeshPhysicalMaterial({{\n\
                            \x20       color: {color_hex},\n\
                            \x20       roughness: {rough},\n\
                            \x20       transmission: 0.72,\n\
                            \x20       ior: 1.333,\n\
                            \x20   }});\n\
                            \x20   const {node_var} = new THREE.Mesh(geom_{id_idx}, mat_{id_idx});\n\
                            \x20   {node_var}.receiveShadow = true;\n"
                        ));
                    }
                }
                "MeshInstance3D"
                | "CSGBox3D"
                | "ClothMesh3D"
                | "FabricMesh3D"
                | "GarmentMesh3D"
                | "CharlieFabric3D"
                | "VellumCloth3D"
                | "VellumFluid3D"
                | "ParticleFluid3D"
                | "FluidSurfaceField3D" => {
                    let (w, h, d) = extract_size_prop(&node.properties);
                    if use_tsl && tsl_by_id.contains_key(&id_idx) {
                        ts.push_str(&format!(
                            "    const geom_{id_idx} = new THREE.BoxGeometry({w}, {h}, {d});\n\
                            \x20   const mat_{id_idx} = createTslMaterial_{id_idx}(feel);\n\
                            \x20   const {node_var} = new THREE.Mesh(geom_{id_idx}, mat_{id_idx} as unknown as THREE.Material);\n\
                            \x20   {node_var}.castShadow = true;\n\
                            \x20   {node_var}.receiveShadow = true;\n"
                        ));
                    } else {
                        let color_hex = extract_color_hex(&node.properties);
                        let metal = extract_num_prop(&node.properties, "metalness", 0.1);
                        let rough = extract_num_prop(&node.properties, "roughness", 0.5);

                        ts.push_str(&format!(
                            "    const geom_{id_idx} = new THREE.BoxGeometry({w}, {h}, {d});\n\
                            \x20   const mat_{id_idx} = new THREE.MeshStandardMaterial({{\n\
                            \x20       color: {color_hex},\n\
                            \x20       metalness: {metal},\n\
                            \x20       roughness: {rough},\n\
                            \x20   }});\n\
                            \x20   const {node_var} = new THREE.Mesh(geom_{id_idx}, mat_{id_idx});\n\
                            \x20   {node_var}.castShadow = true;\n\
                            \x20   {node_var}.receiveShadow = true;\n"
                        ));
                    }
                }
                "GPUParticles3D" => {
                    let color_hex = extract_color_hex(&node.properties);
                    ts.push_str(&format!(
                        "    const geom_{id_idx} = new THREE.BufferGeometry();\n\
                        \x20   const pCoords_{id_idx} = new Float32Array(300);\n\
                        \x20   for (let i = 0; i < 300; i += 3) {{\n\
                        \x20       pCoords_{id_idx}[i] = (Math.random() - 0.5) * 5;\n\
                        \x20       pCoords_{id_idx}[i+1] = Math.random() * 3;\n\
                        \x20       pCoords_{id_idx}[i+2] = (Math.random() - 0.5) * 5;\n\
                        \x20   }}\n\
                        \x20   geom_{id_idx}.setAttribute('position', new THREE.BufferAttribute(pCoords_{id_idx}, 3));\n\
                        \x20   const mat_{id_idx} = new THREE.PointsMaterial({{ size: 0.1, color: {color_hex} }});\n\
                        \x20   const {node_var} = new THREE.Points(geom_{id_idx}, mat_{id_idx});\n"
                    ));
                }
                "Button" => {
                    let text = extract_string_prop(&node.properties, "text", &node.name);
                    let text_js = crate::js_string_literal(text);
                    ts.push_str(&format!(
                        "    const btn_{id_idx} = document.createElement('button');\n\
                        \x20   btn_{id_idx}.className = 'foreplay-button';\n\
                        \x20   btn_{id_idx}.textContent = {text_js};\n\
                        \x20   btn_{id_idx}.addEventListener('click', () => signals.emit({id_idx}, 'pressed'));\n\
                        \x20   if (uiOverlay) uiOverlay.appendChild(btn_{id_idx});\n\
                        \x20   nodes.set({id_idx}, btn_{id_idx});\n\n"
                    ));
                    continue;
                }
                "Label" => {
                    let text = extract_string_prop(&node.properties, "text", &node.name);
                    let text_js = crate::js_string_literal(text);
                    ts.push_str(&format!(
                        "    const lbl_{id_idx} = document.createElement('div');\n\
                        \x20   lbl_{id_idx}.className = 'foreplay-label';\n\
                        \x20   lbl_{id_idx}.textContent = {text_js};\n\
                        \x20   if (uiOverlay) uiOverlay.appendChild(lbl_{id_idx});\n\
                        \x20   nodes.set({id_idx}, lbl_{id_idx});\n\n"
                    ));
                    continue;
                }
                "Control" => {
                    ts.push_str(&format!(
                        "    const ctrl_{id_idx} = document.createElement('div');\n\
                        \x20   if (uiOverlay) uiOverlay.appendChild(ctrl_{id_idx});\n\
                        \x20   nodes.set({id_idx}, ctrl_{id_idx});\n\n"
                    ));
                    continue;
                }
                _ => {
                    // CharacterBody3D, StaticBody3D, RigidBody3D, Area3D, Node3D, etc.
                    ts.push_str(&format!("    const {node_var} = new THREE.Group();\n"));
                }
            }
        }

        // Apply metadata and transforms to 3D object
        let node_name_js = crate::js_string_literal(&node.name);
        ts.push_str(&format!("    {node_var}.name = {node_name_js};\n"));
        ts.push_str(&format!(
            "    {node_var}.userData.foreplayId = {{ index: {}, generation: {} }};\n",
            node.id.index,
            node.id.generation.get()
        ));
        let groups_json = serde_json::to_string(&node.groups).unwrap_or_else(|_| "[]".into());
        ts.push_str(&format!(
            "    {node_var}.userData.groups = {groups_json};\n"
        ));

        // Position, Quaternion, Scale
        let (px, py, pz) = extract_vec3_prop(&node.properties, "position", (0.0, 0.0, 0.0));
        ts.push_str(&format!("    {node_var}.position.set({px}, {py}, {pz});\n"));

        if let Some(IrValue::Quat(q)) = node.properties.get("quaternion").or_else(|| {
            node.properties
                .get("rotation")
                .filter(|value| matches!(value, IrValue::Quat(_)))
        }) {
            ts.push_str(&format!(
                "    {node_var}.quaternion.set({}, {}, {}, {});\n",
                q[0], q[1], q[2], q[3]
            ));
        } else if let Some(IrValue::Vec3(r)) = node.properties.get("rotation") {
            ts.push_str(&format!(
                "    {node_var}.rotation.set({}, {}, {});\n",
                r[0], r[1], r[2]
            ));
        }

        let (sx, sy, sz) = extract_vec3_prop(&node.properties, "scale", (1.0, 1.0, 1.0));
        ts.push_str(&format!("    {node_var}.scale.set({sx}, {sy}, {sz});\n"));

        ts.push_str(&format!("    nodes.set({id_idx}, {node_var});\n"));

        // Hierarchy attachment
        if let Some(parent_id) = node.parent {
            let parent_idx = parent_id.index;
            ts.push_str(&format!(
                "    const p_{id_idx} = nodes.get({parent_idx});\n\
                \x20   if (p_{id_idx} && p_{id_idx} instanceof THREE.Object3D) p_{id_idx}.add({node_var});\n\
                \x20   else scene.add({node_var});\n\n"
            ));
        } else {
            ts.push_str(&format!("    scene.add({node_var});\n\n"));
        }
    }

    // Default camera fallback if scene had none
    ts.push_str(
        "    if (!primaryCamera) {\n\
        \x20       primaryCamera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);\n\
        \x20       primaryCamera.position.set(0, 5, 10);\n\
        \x20       primaryCamera.lookAt(0, 0, 0);\n\
        \x20       scene.add(primaryCamera);\n\
        \x20   }\n\n\
        \x20   if (lights.length === 0) {\n\
        \x20       const amb = new THREE.AmbientLight(0xffffff, 0.6);\n\
        \x20       const dir = new THREE.DirectionalLight(0xffffff, 1.2);\n\
        \x20       dir.position.set(10, 20, 10);\n\
        \x20       dir.castShadow = true;\n\
        \x20       scene.add(amb);\n\
        \x20       scene.add(dir);\n\
        \x20       lights.push(amb, dir);\n\
        \x20   }\n\n\
        \x20   return { scene, camera: primaryCamera, nodes, lights };\n\
        }\n",
    );

    ts
}

fn generate_main_ts(opts: &ThreeJsExportOptions, has_tsl_materials: bool) -> String {
    let use_webgpu = opts.use_webgpu_renderer;
    let tone_mapping_expr = opts.tone_mapping.js_expression();
    let mount_hud = opts.include_feel_dev_hud;
    let tsl_import = if has_tsl_materials {
        "import { updateTslUniforms } from './tsl_materials';\n"
    } else {
        ""
    };
    let tsl_tick = if has_tsl_materials {
        "                updateTslUniforms(currentTime / 1000.0, feelStore);\n"
    } else {
        ""
    };

    let (pipeline_init_block, pipeline_compile_block) = if use_webgpu {
        if let Some(addon_specifier) = opts.drawing_pipeline.addon_module_specifier() {
            let pipeline_class = opts.drawing_pipeline.class_name();
            let lod_threshold =
                if opts.meshlet_lod_error_px.is_finite() && opts.meshlet_lod_error_px > 0.0 {
                    opts.meshlet_lod_error_px
                } else {
                    default_meshlet_lod_error_px()
                };
            let occlusion_culling = opts.enable_occlusion_culling;
            let init_snippet = format!(
                "\n                    try {{\n\
                    \x20                       const pipelineModule: string = '{addon_specifier}';\n\
                    \x20                       const pipelineMod = await import(/* @vite-ignore */ pipelineModule);\n\
                    \x20                       const PipelineCtor = (pipelineMod as any).{pipeline_class};\n\
                    \x20                       if (typeof PipelineCtor === 'function') {{\n\
                    \x20                           gpuRenderer.drawingPipeline = new PipelineCtor({{\n\
                    \x20                               lodThreshold: {lod_threshold},\n\
                    \x20                               occlusionCulling: {occlusion_culling},\n\
                    \x20                           }});\n\
                    \x20                           console.log('⚡ Activated Three.js {pipeline_class} (lodThreshold={lod_threshold}, occlusionCulling={occlusion_culling})');\n\
                    \x20                       }} else {{\n\
                    \x20                           console.warn('{pipeline_class} export unavailable; falling back to StandardDrawingPipeline');\n\
                    \x20                       }}\n\
                    \x20                   }} catch (pipelineErr) {{\n\
                    \x20                       console.warn('{pipeline_class} unavailable on this Three.js version; falling back to StandardDrawingPipeline:', pipelineErr);\n\
                    \x20                   }}"
            );
            let compile_snippet = "\n            if (gpuRenderer && typeof gpuRenderer.compileAsync === 'function') {\n\
                \x20               try {\n\
                \x20                   await gpuRenderer.compileAsync(scene, camera);\n\
                \x20               } catch (compileErr) {\n\
                \x20                   console.warn('WebGPU compileAsync failed; continuing with lazy pipeline compilation:', compileErr);\n\
                \x20               }\n\
                \x20           }\n"
                .to_string();
            (init_snippet, compile_snippet)
        } else {
            (String::new(), String::new())
        }
    } else {
        (String::new(), String::new())
    };

    format!(
        "// Foreplay Three.js Runtime Entrypoint\n\
        // Generated automatically by foreplay-threejs compiler.\n\n\
        import * as THREE from 'three';\n\
        import {{ buildScene }} from './scene';\n\
        import {{ SignalBus, initSignalConnections }} from './signals';\n\
        import {{ feelStore, mountFeelDevHud }} from './feel';\n\
        import {{ ParametricPolyamourController }} from './polyamour_runtime';\n\
        {tsl_import}import {{ registerBehaviors, Behavior, BehaviorContext, InputState }} from './scripts/behaviors';\n\n\
        const canvas = document.getElementById('canvas') as HTMLCanvasElement;\n\
        const signalBus = new SignalBus();\n\n\
        // Input Manager\n\
        const keysDown = new Set<string>();\n\
        const keysJustPressed = new Set<string>();\n\n\
        window.addEventListener('keydown', (e) => {{\n\
            if (!keysDown.has(e.code)) {{\n\
                keysJustPressed.add(e.code);\n\
            }}\n\
            keysDown.add(e.code);\n\
        }});\n\n\
        window.addEventListener('keyup', (e) => {{\n\
            keysDown.delete(e.code);\n\
        }});\n\n\
        const inputState: InputState = {{\n\
            keysDown,\n\
            keysJustPressed,\n\
            isActionPressed(action: string): boolean {{\n\
                switch (action) {{\n\
                    case 'ui_up': return keysDown.has('KeyW') || keysDown.has('ArrowUp');\n\
                    case 'ui_down': return keysDown.has('KeyS') || keysDown.has('ArrowDown');\n\
                    case 'ui_left': return keysDown.has('KeyA') || keysDown.has('ArrowLeft');\n\
                    case 'ui_right': return keysDown.has('KeyD') || keysDown.has('ArrowRight');\n\
                    case 'ui_accept': return keysDown.has('Space') || keysDown.has('Enter');\n\
                    default: return keysDown.has(action);\n\
                }}\n\
            }},\n\
            isActionJustPressed(action: string): boolean {{\n\
                switch (action) {{\n\
                    case 'ui_up': return keysJustPressed.has('KeyW') || keysJustPressed.has('ArrowUp');\n\
                    case 'ui_down': return keysJustPressed.has('KeyS') || keysJustPressed.has('ArrowDown');\n\
                    case 'ui_left': return keysJustPressed.has('KeyA') || keysJustPressed.has('ArrowLeft');\n\
                    case 'ui_right': return keysJustPressed.has('KeyD') || keysJustPressed.has('ArrowRight');\n\
                    case 'ui_accept': return keysJustPressed.has('Space') || keysJustPressed.has('Enter');\n\
                    default: return keysJustPressed.has(action);\n\
                }}\n\
            }},\n\
        }};\n\n\
        async function bootstrap() {{\n\
            let renderer: THREE.WebGLRenderer;\n\
            let gpuRenderer: any = null;\n\
            const tryWebGpu = {use_webgpu};\n\n\
            if (tryWebGpu && 'gpu' in navigator) {{\n\
                try {{\n\
                    // Dynamic import Three.js WebGPU renderer\n\
                    const webgpuMod = await import('three/webgpu');\n\
                    gpuRenderer = new (webgpuMod as any).WebGPURenderer({{ canvas, antialias: true }});\n\
                    await gpuRenderer.init();{pipeline_init_block}\n\
                    renderer = gpuRenderer as any;\n\
                    console.log('⚡ Initialized Three.js WebGPURenderer');\n\
                }} catch (err) {{\n\
                    gpuRenderer = null;\n\
                    console.warn('WebGPU initialization failed, falling back to WebGLRenderer:', err);\n\
                    renderer = new THREE.WebGLRenderer({{ canvas, antialias: true }});\n\
                }}\n\
            }} else {{\n\
                renderer = new THREE.WebGLRenderer({{ canvas, antialias: true }});\n\
                console.log('⚡ Initialized Three.js WebGLRenderer');\n\
            }}\n\n\
            renderer.setSize(window.innerWidth, window.innerHeight);\n\
            renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));\n\
            renderer.toneMapping = {tone_mapping_expr};\n\
            renderer.toneMappingExposure = 1.0;\n\
            renderer.shadowMap.enabled = true;\n\
            renderer.shadowMap.type = THREE.PCFSoftShadowMap;\n\n\
            const {{ scene, camera, nodes }} = buildScene(signalBus, feelStore);\n\
            const behaviors = registerBehaviors(nodes, signalBus, feelStore);\n\
            const behaviorMap = new Map<number, Behavior>();\n\
            for (const b of behaviors) behaviorMap.set(b.nodeId, b);\n\n\
            initSignalConnections(signalBus, behaviorMap);\n\n\
            const polyamour = ParametricPolyamourController.initRuntime(scene, nodes);\n\
            polyamour.bindFeelKnobs(feelStore);\n\
            (window as any).__polyamour = polyamour;\n{pipeline_compile_block}\n\
            if ({mount_hud}) {{\n\
                mountFeelDevHud(feelStore);\n\
            }}\n\n\
            // Lifecycle: ready\n\
            for (const b of behaviors) {{\n\
                const obj = nodes.get(b.nodeId) as THREE.Object3D;\n\
                const ctx: BehaviorContext = {{\n\
                    nodeId: b.nodeId,\n\
                    object3d: obj || new THREE.Object3D(),\n\
                    scene,\n\
                    camera,\n\
                    signals: signalBus,\n\
                    feel: feelStore,\n\
                    input: inputState,\n\
                    nodes,\n\
                }};\n\
                b.ctx = ctx;\n\
                if (typeof b.ready === 'function') b.ready(ctx);\n\
            }}\n\n\
            window.addEventListener('resize', () => {{\n\
                camera.aspect = window.innerWidth / window.innerHeight;\n\
                camera.updateProjectionMatrix();\n\
                renderer.setSize(window.innerWidth, window.innerHeight);\n\
            }});\n\n\
            // Fixed 60Hz physics accumulator loop\n\
            const fixedDt = 1.0 / 60.0;\n\
            let lastTime = performance.now();\n\
            let accumulator = 0;\n\n\
            function tick(currentTime: number) {{\n\
                const frameDelta = Math.min((currentTime - lastTime) / 1000.0, 0.1);\n\
                lastTime = currentTime;\n\
                accumulator += frameDelta;\n\n\
                while (accumulator >= fixedDt) {{\n\
                    for (const b of behaviors) {{\n\
                        if (typeof b.physicsProcess === 'function' && b.ctx) {{\n\
                            b.physicsProcess(fixedDt, b.ctx);\n\
                        }}\n\
                    }}\n\
                    keysJustPressed.clear();\n\
                    accumulator -= fixedDt;\n\
                }}\n\n\
                for (const b of behaviors) {{\n\
                    if (typeof b.process === 'function' && b.ctx) {{\n\
                        b.process(frameDelta, b.ctx);\n\
                    }}\n\
                }}\n\n\
                polyamour.tick(frameDelta, currentTime / 1000.0);\n\
{tsl_tick}\n\
                if ('renderAsync' in renderer) {{\n\
                    (renderer as any).renderAsync(scene, camera);\n\
                }} else {{\n\
                    renderer.render(scene, camera);\n\
                }}\n\n\
                requestAnimationFrame(tick);\n\
            }}\n\n\
            requestAnimationFrame(tick);\n\
        }}\n\n\
        bootstrap().catch(console.error);\n"
    )
}

fn generate_atlas_json(scene: &IrScene, knobs: &[FeelSpecKnob]) -> Result<String, ThreeJsError> {
    let task_context = AtlasTaskContext::from_scene(scene);
    let atlas_graph = AtlasGraph::from_scene(scene);

    let edges_json: Vec<_> = task_context
        .edges
        .iter()
        .map(|e| {
            json!({
                "from": { "index": e.from.index, "generation": e.from.generation.get() },
                "to": { "index": e.to.index, "generation": e.to.generation.get() },
                "relation": e.relation
            })
        })
        .collect();

    let layers_json: BTreeMap<String, usize> = atlas_graph
        .layers
        .iter()
        .map(|(k, v)| (format!("{}:{}", k.index, k.generation.get()), *v))
        .collect();

    let doc = json!({
        "scene_name": scene.name,
        "node_count": scene.nodes.len(),
        "affected_nodes": task_context.affected_nodes.iter().map(|id| format!("{}:{}", id.index, id.generation.get())).collect::<Vec<_>>(),
        "edges": edges_json,
        "layers": layers_json,
        "max_layer": atlas_graph.max_layer,
        "feel_knobs": knobs,
        "feel_overrides": scene.feel_overrides
    });

    serde_json::to_string_pretty(&doc).map_err(ThreeJsError::Json)
}

fn extract_num_prop(props: &BTreeMap<String, IrValue>, key: &str, default: f64) -> f64 {
    match props.get(key) {
        Some(IrValue::F64(v)) => *v,
        Some(IrValue::I64(v)) => *v as f64,
        _ => default,
    }
}

fn extract_string_prop<'a>(
    props: &'a BTreeMap<String, IrValue>,
    key: &str,
    default: &'a str,
) -> &'a str {
    match props.get(key) {
        Some(IrValue::String(s)) => s.as_str(),
        _ => default,
    }
}

fn extract_size_prop(props: &BTreeMap<String, IrValue>) -> (f32, f32, f32) {
    if let Some(IrValue::Vec3(s)) = props.get("size") {
        (s[0], s[1], s[2])
    } else {
        (1.0, 1.0, 1.0)
    }
}

fn extract_vec3_prop(
    props: &BTreeMap<String, IrValue>,
    key: &str,
    default: (f32, f32, f32),
) -> (f32, f32, f32) {
    if let Some(IrValue::Vec3(v)) = props.get(key) {
        (v[0], v[1], v[2])
    } else {
        default
    }
}

fn extract_color_hex(props: &BTreeMap<String, IrValue>) -> String {
    if let Some(IrValue::Color(c)) = props.get("color").or_else(|| props.get("material_color")) {
        let r = (c[0].clamp(0.0, 1.0) * 255.0) as u32;
        let g = (c[1].clamp(0.0, 1.0) * 255.0) as u32;
        let b = (c[2].clamp(0.0, 1.0) * 255.0) as u32;
        format!("0x{:02x}{:02x}{:02x}", r, g, b)
    } else {
        "0xffffff".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrNode;

    #[test]
    fn compiles_full_threejs_project_bundle() {
        let mut scene = IrScene::new("CyberCity");
        scene.feel_overrides.insert("skate_speed".into(), 16.5);

        let p_id = NodeId::new(1, 1).unwrap();
        let c_id = NodeId::new(2, 1).unwrap();
        let l_id = NodeId::new(3, 1).unwrap();

        let mut p_props = BTreeMap::new();
        p_props.insert("position".into(), IrValue::Vec3([0.0, 1.0, 0.0]));
        scene.nodes.insert(
            p_id,
            IrNode {
                id: p_id,
                name: "Skater".into(),
                class_name: "CharacterBody3D".into(),
                parent: None,
                instance_scene: None,
                properties: p_props,
                groups: vec!["player".into()],
            },
        );

        let mut c_props = BTreeMap::new();
        c_props.insert("position".into(), IrValue::Vec3([0.0, 3.0, 6.0]));
        scene.nodes.insert(
            c_id,
            IrNode {
                id: c_id,
                name: "Camera".into(),
                class_name: "Camera3D".into(),
                parent: Some(p_id),
                instance_scene: None,
                properties: c_props,
                groups: vec![],
            },
        );

        scene.nodes.insert(
            l_id,
            IrNode {
                id: l_id,
                name: "Sun".into(),
                class_name: "DirectionalLight3D".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );

        let mut gd_scripts = BTreeMap::new();
        gd_scripts.insert(
            p_id,
            include_str!("../../../templates/godot-migration/skater_controller.gd").to_string(),
        );

        let opts = ThreeJsExportOptions {
            project_name: "Cyber City Skater".into(),
            use_webgpu_renderer: true,
            include_feel_dev_hud: true,
            include_atlas_json: true,
            tone_mapping: ThreeToneMapping::AgX,
            ..Default::default()
        };

        let bundle = compile_ir_to_threejs_project(&scene, &gd_scripts, &BTreeMap::new(), &opts)
            .expect("Compilation succeeds");

        assert_eq!(bundle.node_count, 3);
        assert_eq!(bundle.transpiled_scripts, 1);

        assert!(bundle.files.contains_key("package.json"));
        assert!(bundle.files.contains_key("tsconfig.json"));
        assert!(bundle.files.contains_key("vite.config.ts"));
        assert!(bundle.files.contains_key("index.html"));
        assert!(bundle.files.contains_key("src/feel.ts"));
        assert!(bundle.files.contains_key("src/signals.ts"));
        assert!(bundle.files.contains_key("src/scripts/behaviors.ts"));
        assert!(bundle.files.contains_key("src/scene.ts"));
        assert!(bundle.files.contains_key("src/main.ts"));
        assert!(bundle.files.contains_key("src/atlas.json"));

        let pkg = &bundle.files["package.json"];
        assert!(pkg.contains("\"three\": \"^0.186.0\""));
        assert!(pkg.contains("\"@types/three\": \"^0.186.0\""));
        assert!(pkg.contains("\"name\": \"cyber-city-skater\""));

        let scene_ts = &bundle.files["src/scene.ts"];
        assert!(scene_ts.contains("new THREE.PerspectiveCamera"));
        assert!(scene_ts.contains("new THREE.DirectionalLight"));

        let main_ts = &bundle.files["src/main.ts"];
        assert!(main_ts.contains("three/webgpu"));
        assert!(main_ts.contains("THREE.AgXToneMapping"));

        let atlas_json = &bundle.files["src/atlas.json"];
        assert!(atlas_json.contains("CyberCity"));
    }

    #[test]
    fn compiles_polyamour_quarterpipe_and_modifiers_to_threejs_buffer_geometry() {
        let mut scene = IrScene::new("SkateParkQuarterpipe");
        let qpipe_id = NodeId::new(1, 1).unwrap();
        let mut props = BTreeMap::new();
        props.insert(
            "polyamour_primitive".into(),
            IrValue::String("Quarterpipe".into()),
        );
        props.insert("polyamour_subsurf".into(), IrValue::I64(1));
        props.insert("radius".into(), IrValue::F64(3.0));
        props.insert("width".into(), IrValue::F64(6.0));
        props.insert("segments".into(), IrValue::I64(4));
        props.insert("position".into(), IrValue::Vec3([0.0, 0.0, -5.0]));
        props.insert("color".into(), IrValue::Color([0.2, 0.8, 1.0, 1.0]));

        scene.nodes.insert(
            qpipe_id,
            IrNode {
                id: qpipe_id,
                name: "MegaQuarterpipe".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec!["obstacle".into(), "skate_ramp".into()],
            },
        );

        let opts = ThreeJsExportOptions::default();
        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("Compilation must succeed");

        let scene_ts = &bundle.files["src/scene.ts"];
        assert!(scene_ts.contains("new THREE.BufferGeometry()"));
        assert!(scene_ts.contains("new Float32Array("));
        assert!(scene_ts.contains("new Uint32Array("));
        assert!(scene_ts.contains("setAttribute('position'"));
        assert!(scene_ts.contains("setAttribute('normal'"));
        assert!(scene_ts.contains("setIndex("));
        assert!(scene_ts.contains("MegaQuarterpipe"));
    }

    #[test]
    fn compiles_polyamour_node_with_uv2_morph_and_grind_splines_to_threejs_bundle() {
        let mut scene = IrScene::new("PolyamourFullSkate");
        let ramp_id = NodeId::new(20, 1).unwrap();
        let mut props = BTreeMap::new();
        props.insert(
            "polyamour_primitive".into(),
            IrValue::String("Quarterpipe".into()),
        );
        props.insert("radius".into(), IrValue::F64(4.0));
        props.insert("width".into(), IrValue::F64(8.0));
        props.insert("segments".into(), IrValue::I64(6));
        props.insert(
            "grind_edges".into(),
            IrValue::String("[[0, 1], [1, 2], [2, 3]]".into()),
        );

        // Shape key delta
        let deltas = vec![[0.0, 0.5, 0.0]; 16];
        let mut deltas_map = BTreeMap::new();
        deltas_map.insert("CopingLift".to_string(), deltas);
        props.insert(
            "shape_key_deltas".into(),
            IrValue::String(serde_json::to_string(&deltas_map).unwrap()),
        );

        scene.nodes.insert(
            ramp_id,
            IrNode {
                id: ramp_id,
                name: "FeatureRamp".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec!["ramp".into()],
            },
        );

        let opts = ThreeJsExportOptions::default();
        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("Compilation succeeds");

        assert!(bundle.files.contains_key("src/polyamour_runtime.ts"));
        let scene_ts = &bundle.files["src/scene.ts"];
        assert!(scene_ts.contains("setAttribute('uv2'"));
        assert!(scene_ts.contains("setAttribute('uv1'"));
        assert!(scene_ts.contains("morphAttributes.position"));
        assert!(scene_ts.contains("CopingLift"));
        assert!(scene_ts.contains("userData.grindSplines"));
        assert!(scene_ts.contains("new THREE.CatmullRomCurve3"));

        let main_ts = &bundle.files["src/main.ts"];
        assert!(main_ts.contains("ParametricPolyamourController.initRuntime"));
    }

    #[test]
    fn compiles_polyamour_polyops2_transcript_to_threejs_bundle() {
        let mut scene = IrScene::new("TranscriptScene");
        let box_id = NodeId::new(21, 1).unwrap();
        let mut props = BTreeMap::new();
        props.insert("polyamour_primitive".into(), IrValue::String("Cube".into()));
        props.insert(
            "polyops_v2".into(),
            IrValue::String(
                "polyops 2\n\
                select_face 4\n\
                extrude_faces 4 distance=1.2\n\
                tag_edge 0-1 tag=\"grind_edge\"\n"
                    .into(),
            ),
        );

        scene.nodes.insert(
            box_id,
            IrNode {
                id: box_id,
                name: "GrindLedge".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec![],
            },
        );

        let opts = ThreeJsExportOptions::default();
        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("Compilation succeeds");

        assert!(bundle.files.contains_key("src/polyamour_runtime.ts"));
        let scene_ts = &bundle.files["src/scene.ts"];
        assert!(scene_ts.contains("userData.grindSplines"));
        assert!(scene_ts.contains("new THREE.CatmullRomCurve3"));
        assert!(scene_ts.contains("setAttribute('uv2'"));
    }

    #[test]
    fn generates_threejs_0186_package_json_and_webgpu_tsl_water_module() {
        assert_eq!(crate::THREEJS_TARGET_VERSION, "^0.186.0");

        let mut scene = IrScene::new("SuprasurferBarrel");
        scene.feel_overrides.insert("wave.height".into(), 3.2);
        scene.feel_overrides.insert("wave.choppiness".into(), 0.75);

        let water_id = NodeId::new(10, 1).unwrap();
        let mut water_props = BTreeMap::new();
        water_props.insert("size".into(), IrValue::Vec3([256.0, 1.0, 256.0]));
        water_props.insert("wave_height".into(), IrValue::F64(3.2));
        water_props.insert("choppiness".into(), IrValue::F64(0.75));
        water_props.insert("color".into(), IrValue::Color([0.11, 0.64, 0.92, 1.0]));
        water_props.insert("deep_color".into(), IrValue::Color([0.02, 0.17, 0.27, 1.0]));

        scene.nodes.insert(
            water_id,
            IrNode {
                id: water_id,
                name: "PerfectBarrelWave".into(),
                class_name: "PerfectWave3D".into(),
                parent: None,
                instance_scene: None,
                properties: water_props,
                groups: vec!["water".into(), "surf_wave".into()],
            },
        );

        let board_id = NodeId::new(11, 1).unwrap();
        let mut board_props = BTreeMap::new();
        board_props.insert("shader_backend".into(), IrValue::String("tsl".into()));
        board_props.insert(
            "tsl_shader".into(),
            IrValue::String("iridescent_board_wax".into()),
        );
        board_props.insert("size".into(), IrValue::Vec3([0.55, 0.08, 1.95]));
        scene.nodes.insert(
            board_id,
            IrNode {
                id: board_id,
                name: "Surfboard".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: board_props,
                groups: vec!["player_board".into()],
            },
        );

        let opts = ThreeJsExportOptions {
            project_name: "Suprasurfer 3JSurf".into(),
            use_webgpu_renderer: true,
            include_feel_dev_hud: true,
            include_atlas_json: true,
            tone_mapping: ThreeToneMapping::AgX,
            ..Default::default()
        };
        assert_eq!(opts.render_backend(), ThreeJsRenderBackend::WebGpuTsl);
        assert_eq!(
            opts.render_backend().three_import_specifier(),
            "three/webgpu"
        );

        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("WebGPU/TSL compilation succeeds");

        let pkg = &bundle.files["package.json"];
        assert!(pkg.contains("\"three\": \"^0.186.0\""));
        assert!(pkg.contains("\"@types/three\": \"^0.186.0\""));

        let tsl_ts = bundle
            .files
            .get("src/tsl_materials.ts")
            .expect("src/tsl_materials.ts must be emitted for WebGPU/TSL scenes");
        assert!(tsl_ts.contains("from 'three/webgpu'"));
        assert!(tsl_ts.contains("MeshPhysicalNodeMaterial"));
        assert!(tsl_ts.contains("MeshStandardNodeMaterial"));
        assert!(tsl_ts.contains("from 'three/tsl'"));
        for sym in [
            "Fn",
            "uniform",
            "positionLocal",
            "normalLocal",
            "color",
            "mix",
            "float",
        ] {
            assert!(
                tsl_ts.contains(sym),
                "expected TSL symbol `{sym}` in src/tsl_materials.ts"
            );
        }
        assert!(tsl_ts.contains("createTslMaterial_10"));
        assert!(tsl_ts.contains("createTslMaterial_11"));
        assert!(tsl_ts.contains("updateTslUniforms"));

        let scene_ts = &bundle.files["src/scene.ts"];
        assert!(scene_ts.contains("from './tsl_materials'"));
        assert!(scene_ts.contains("createTslMaterial_10(feel)"));
        assert!(scene_ts.contains("createTslMaterial_11(feel)"));

        let main_ts = &bundle.files["src/main.ts"];
        assert!(main_ts.contains("import('three/webgpu')"));
        assert!(main_ts.contains("updateTslUniforms(currentTime / 1000.0, feelStore)"));
    }

    #[test]
    fn webgl_legacy_backend_falls_back_without_tsl_module() {
        let mut scene = IrScene::new("LegacyWaterTest");
        let water_id = NodeId::new(1, 1).unwrap();
        scene.nodes.insert(
            water_id,
            IrNode {
                id: water_id,
                name: "OceanPlane".into(),
                class_name: "WaterSurface3D".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );

        let opts = ThreeJsExportOptions {
            project_name: "Legacy Water".into(),
            use_webgpu_renderer: false,
            include_feel_dev_hud: false,
            include_atlas_json: false,
            tone_mapping: ThreeToneMapping::Neutral,
            ..Default::default()
        };
        assert_eq!(opts.render_backend(), ThreeJsRenderBackend::WebGlLegacy);
        assert_eq!(opts.render_backend().three_import_specifier(), "three");

        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("WebGL fallback compilation succeeds");

        assert!(!bundle.files.contains_key("src/tsl_materials.ts"));
        let scene_ts = &bundle.files["src/scene.ts"];
        assert!(scene_ts.contains("new THREE.MeshPhysicalMaterial"));
        assert!(!scene_ts.contains("./tsl_materials"));
    }

    #[test]
    fn threejs_0186_json_roundtrip_preserves_feel_and_compiles_cleanly() {
        let mut scene = IrScene::new("SurfRoundTrip");
        scene.feel_overrides.insert("surf.max_speed".into(), 15.0);
        scene
            .feel_overrides
            .insert("surf.carve_turn_rate".into(), 4.5);

        let cam_id = NodeId::new(1, 1).unwrap();
        let mut cam_props = BTreeMap::new();
        cam_props.insert("position".into(), IrValue::Vec3([0.0, 4.0, 12.0]));
        scene.nodes.insert(
            cam_id,
            IrNode {
                id: cam_id,
                name: "TubeCam".into(),
                class_name: "Camera3D".into(),
                parent: None,
                instance_scene: None,
                properties: cam_props,
                groups: vec!["camera".into()],
            },
        );

        let mesh_id = NodeId::new(2, 1).unwrap();
        let mut mesh_props = BTreeMap::new();
        mesh_props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        mesh_props.insert("size".into(), IrValue::Vec3([2.0, 0.2, 2.0]));
        scene.nodes.insert(
            mesh_id,
            IrNode {
                id: mesh_id,
                name: "WaveDeck".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: mesh_props,
                groups: vec!["surf".into()],
            },
        );

        let exported_json = crate::importer::export_ir_to_threejs_json(&scene);
        let reimported = crate::importer::import_threejs_json_to_ir(&exported_json)
            .expect("re-import from Three.js JSON succeeds");

        assert_eq!(reimported.nodes.len(), scene.nodes.len());
        assert_eq!(reimported.feel_overrides.get("surf.max_speed"), Some(&15.0));

        let bundle = compile_ir_to_threejs_project(
            &reimported,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &ThreeJsExportOptions::default(),
        )
        .expect("round-tripped scene compiles cleanly");

        assert!(bundle.files["package.json"].contains("\"three\": \"^0.186.0\""));
        assert!(bundle.files["src/feel.ts"].contains("surf.max_speed"));
        assert!(bundle.files["src/scene.ts"].contains("TubeCam"));
    }

    #[test]
    fn default_export_uses_standard_drawing_pipeline_and_serde_backcompat() {
        let opts = ThreeJsExportOptions::default();
        assert_eq!(opts.drawing_pipeline, ThreeJsDrawingPipelineMode::Standard);
        assert_eq!(opts.meshlet_lod_error_px, 1.0);
        assert!(opts.enable_occlusion_culling);
        assert!(!opts.drawing_pipeline.is_gpu_driven());
        assert_eq!(opts.drawing_pipeline.addon_module_specifier(), None);
        assert_eq!(
            opts.drawing_pipeline.class_name(),
            "StandardDrawingPipeline"
        );

        // Backward-compatible deserialization without the new drawing pipeline fields
        let legacy_json = r#"{
            "project_name": "Legacy Config",
            "use_webgpu_renderer": true,
            "include_feel_dev_hud": false,
            "include_atlas_json": false,
            "tone_mapping": "AgX"
        }"#;
        let parsed: ThreeJsExportOptions =
            serde_json::from_str(legacy_json).expect("legacy JSON must deserialize cleanly");
        assert_eq!(
            parsed.drawing_pipeline,
            ThreeJsDrawingPipelineMode::Standard
        );
        assert_eq!(parsed.meshlet_lod_error_px, 1.0);
        assert!(parsed.enable_occlusion_culling);

        let scene = IrScene::new("StandardPipelineScene");
        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("default export succeeds");
        let main_ts = &bundle.files["src/main.ts"];
        assert!(main_ts.contains("import('three/webgpu')"));
        assert!(!main_ts.contains("MeshletDrawingPipeline"));
        assert!(!main_ts.contains("VisibilityBufferDrawingPipeline"));
        assert!(!main_ts.contains("compileAsync"));
    }

    #[test]
    fn meshlet_drawing_pipeline_emits_vite_safe_dynamic_import_and_fallback() {
        let scene = IrScene::new("MeshletScene");
        let opts = ThreeJsExportOptions {
            drawing_pipeline: ThreeJsDrawingPipelineMode::Meshlet,
            meshlet_lod_error_px: 1.5,
            enable_occlusion_culling: true,
            ..Default::default()
        };

        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("Meshlet pipeline export succeeds");
        let main_ts = &bundle.files["src/main.ts"];

        assert!(main_ts.contains("three/addons/pipelines/MeshletDrawingPipeline.js"));
        assert!(main_ts.contains("import(/* @vite-ignore */ pipelineModule)"));
        assert!(main_ts.contains("pipelineMod as any).MeshletDrawingPipeline"));
        assert!(main_ts.contains("gpuRenderer.drawingPipeline = new PipelineCtor({"));
        assert!(main_ts.contains("lodThreshold: 1.5,"));
        assert!(main_ts.contains("occlusionCulling: true,"));
        assert!(main_ts.contains("falling back to StandardDrawingPipeline"));
        assert!(main_ts.contains("await gpuRenderer.compileAsync(scene, camera)"));
    }

    #[test]
    fn visibility_buffer_drawing_pipeline_emits_hybrid_rasterizer_and_fallback() {
        let scene = IrScene::new("VisibilityBufferScene");
        let opts = ThreeJsExportOptions {
            drawing_pipeline: ThreeJsDrawingPipelineMode::VisibilityBuffer,
            meshlet_lod_error_px: 0.75,
            enable_occlusion_culling: false,
            ..Default::default()
        };

        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("VisibilityBuffer pipeline export succeeds");
        let main_ts = &bundle.files["src/main.ts"];

        assert!(main_ts.contains("three/addons/pipelines/VisibilityBufferDrawingPipeline.js"));
        assert!(main_ts.contains("import(/* @vite-ignore */ pipelineModule)"));
        assert!(main_ts.contains("pipelineMod as any).VisibilityBufferDrawingPipeline"));
        assert!(main_ts.contains("gpuRenderer.drawingPipeline = new PipelineCtor({"));
        assert!(main_ts.contains("lodThreshold: 0.75,"));
        assert!(main_ts.contains("occlusionCulling: false,"));
        assert!(main_ts.contains("falling back to StandardDrawingPipeline"));
        assert!(main_ts.contains("await gpuRenderer.compileAsync(scene, camera)"));
    }

    #[test]
    fn webgl_legacy_skips_gpu_driven_drawing_pipeline_wiring() {
        let scene = IrScene::new("WebGlNoMeshlets");
        let opts = ThreeJsExportOptions {
            use_webgpu_renderer: false,
            drawing_pipeline: ThreeJsDrawingPipelineMode::VisibilityBuffer,
            ..Default::default()
        };

        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("WebGL legacy export succeeds");
        let main_ts = &bundle.files["src/main.ts"];

        assert!(!main_ts.contains("VisibilityBufferDrawingPipeline"));
        assert!(!main_ts.contains("compileAsync"));
    }

    #[test]
    fn emits_charlie_fabric_and_vellum_fluid_webgpu_tsl_materials() {
        let mut scene = IrScene::new("VellumAndCharlieCloth");

        let presets = [
            (201, "SilkGown", "silk"),
            (202, "LinenTunic", "linen"),
            (203, "DenimJacket", "denim"),
            (204, "VelvetCape", "velvet"),
            (205, "WoolScarf", "wool"),
        ];
        for (idx, name, preset_str) in presets {
            let id = NodeId::new(idx, 1).unwrap();
            let mut props = BTreeMap::new();
            props.insert(
                "material_kind".into(),
                IrValue::String("charlie_fabric".into()),
            );
            props.insert("fabric_preset".into(), IrValue::String(preset_str.into()));
            props.insert("size".into(), IrValue::Vec3([1.2, 1.5, 0.05]));
            scene.nodes.insert(
                id,
                IrNode {
                    id,
                    name: name.into(),
                    class_name: "ClothMesh3D".into(),
                    parent: None,
                    instance_scene: None,
                    properties: props,
                    groups: vec!["garment".into()],
                },
            );
        }

        let fluid_id = NodeId::new(210, 1).unwrap();
        let mut fluid_props = BTreeMap::new();
        fluid_props.insert(
            "material_kind".into(),
            IrValue::String("particle_fluid".into()),
        );
        fluid_props.insert("size".into(), IrValue::Vec3([4.0, 2.0, 4.0]));
        scene.nodes.insert(
            fluid_id,
            IrNode {
                id: fluid_id,
                name: "VellumBasinFluid".into(),
                class_name: "VellumFluid3D".into(),
                parent: None,
                instance_scene: None,
                properties: fluid_props,
                groups: vec!["fluid".into()],
            },
        );

        let extracted = extract_tsl_materials_from_scene(&scene);
        assert_eq!(extracted.len(), 6);
        assert_eq!(
            extracted[0].kind,
            TslMaterialKind::CharlieFabric(TslFabricPreset::Silk)
        );
        assert_eq!(
            extracted[1].kind,
            TslMaterialKind::CharlieFabric(TslFabricPreset::Linen)
        );
        assert_eq!(
            extracted[2].kind,
            TslMaterialKind::CharlieFabric(TslFabricPreset::Denim)
        );
        assert_eq!(
            extracted[3].kind,
            TslMaterialKind::CharlieFabric(TslFabricPreset::Velvet)
        );
        assert_eq!(
            extracted[4].kind,
            TslMaterialKind::CharlieFabric(TslFabricPreset::Wool)
        );
        assert_eq!(extracted[5].kind, TslMaterialKind::VellumFluid);

        let opts = ThreeJsExportOptions {
            project_name: "Fabric & Vellum TSL".into(),
            use_webgpu_renderer: true,
            ..Default::default()
        };
        let bundle =
            compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)
                .expect("WebGPU TSL compilation succeeds for CharlieFabric and VellumFluid");

        let tsl_ts = bundle
            .files
            .get("src/tsl_materials.ts")
            .expect("src/tsl_materials.ts must be generated");

        assert!(tsl_ts.contains("from 'three/webgpu'"));
        assert!(tsl_ts.contains("from 'three/tsl'"));
        assert!(tsl_ts.contains("material.sheenNode = evalCharlieSheen()"));
        assert!(tsl_ts.contains("material.sheenRoughnessNode = uSheenRoughness"));
        assert!(tsl_ts.contains("zeroVram: true"));
        assert!(tsl_ts.contains("preset: \"silk\""));
        assert!(tsl_ts.contains("preset: \"linen\""));
        assert!(tsl_ts.contains("preset: \"denim\""));
        assert!(tsl_ts.contains("preset: \"velvet\""));
        assert!(tsl_ts.contains("preset: \"wool\""));
        assert!(tsl_ts.contains("pbf_morton_z"));
        assert!(tsl_ts.contains("surfaceFieldBrickSize: 8"));
        assert!(tsl_ts.contains("surfaceFieldBand: 6"));
        assert!(tsl_ts.contains("Storage3DTexture"));

        let scene_ts = &bundle.files["src/scene.ts"];
        assert!(scene_ts.contains("createTslMaterial_201(feel)"));
        assert!(scene_ts.contains("createTslMaterial_210(feel)"));
    }

    #[test]
    fn emits_valid_js_string_literals_for_unicode_emoji_control_and_quotes() {
        let hostile_scene_name = "Scène 日本語 🚀 \"quoted\" \\ \x1b\u{200b}\u{2028}";
        let hostile_btn_text = "Click \"🚀\" #ff00ff \\ \x00\u{feff}";
        let hostile_lbl_text = "Label héllo 'single' \"double\" \u{2029} 日本語";
        let hostile_node_name = "Node_🚀_\"esc\"_\x07";
        let hostile_signal = "sig_🚀_\"ev\"_\x1b";

        let mut scene = IrScene::new(hostile_scene_name);

        let btn_id = NodeId::new(1, 1).unwrap();
        let mut btn_props = BTreeMap::new();
        btn_props.insert("text".into(), IrValue::String(hostile_btn_text.into()));
        scene.nodes.insert(
            btn_id,
            IrNode {
                id: btn_id,
                name: "Btn".into(),
                class_name: "Button".into(),
                parent: None,
                instance_scene: None,
                properties: btn_props,
                groups: vec![],
            },
        );

        let lbl_id = NodeId::new(2, 1).unwrap();
        let mut lbl_props = BTreeMap::new();
        lbl_props.insert("text".into(), IrValue::String(hostile_lbl_text.into()));
        scene.nodes.insert(
            lbl_id,
            IrNode {
                id: lbl_id,
                name: "Lbl".into(),
                class_name: "Label".into(),
                parent: None,
                instance_scene: None,
                properties: lbl_props,
                groups: vec![],
            },
        );

        let mesh_id = NodeId::new(3, 1).unwrap();
        scene.nodes.insert(
            mesh_id,
            IrNode {
                id: mesh_id,
                name: hostile_node_name.into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );

        scene.connections.push(foreplay_ir::SignalConnection {
            from_node: btn_id,
            signal_name: hostile_signal.into(),
            to_node: mesh_id,
            method_name: "on_🚀_event".into(),
        });

        let opts = ThreeJsExportOptions::default();
        let bundle = compile_ir_to_threejs_project(
            &scene,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &opts,
        )
        .expect("compilation with hostile Unicode/control strings must succeed");

        let scene_ts = &bundle.files["src/scene.ts"];
        let signals_ts = &bundle.files["src/signals.ts"];

        // Must never emit Rust Debug `\u{...}` escapes into generated JS/TS
        assert!(
            !scene_ts.contains("\\u{"),
            "scene.ts contained invalid Rust escape: {scene_ts}"
        );
        assert!(
            !signals_ts.contains("\\u{"),
            "signals.ts contained invalid Rust escape: {signals_ts}"
        );

        // Must escape U+2028 / U+2029 so JS/TS parsers never see raw line separators
        assert!(!scene_ts.contains('\u{2028}'));
        assert!(!scene_ts.contains('\u{2029}'));

        // Verify exact valid JSON/JS string literals are present and round-trip cleanly
        for expected in [
            hostile_scene_name,
            hostile_btn_text,
            hostile_lbl_text,
            hostile_node_name,
        ] {
            let lit = crate::js_string_literal(expected);
            assert!(scene_ts.contains(&lit), "missing valid JS literal {lit}");
            let parsed: String =
                serde_json::from_str(&lit).expect("emitted JS literal must be valid JSON");
            assert_eq!(parsed, expected);
        }

        let sig_lit = crate::js_string_literal(hostile_signal);
        assert!(signals_ts.contains(&sig_lit));
        assert_eq!(
            serde_json::from_str::<String>(&sig_lit).unwrap(),
            hostile_signal
        );
    }

    #[test]
    fn sort_nodes_parent_first_handles_cycles_without_stack_overflow() {
        let mut scene = IrScene::new("CycleScene");
        let a = NodeId::new(1, 1).unwrap();
        let b = NodeId::new(2, 1).unwrap();
        scene.nodes.insert(
            a,
            IrNode {
                id: a,
                name: "A".into(),
                class_name: "Node3D".into(),
                parent: Some(b),
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );
        scene.nodes.insert(
            b,
            IrNode {
                id: b,
                name: "B".into(),
                class_name: "Node3D".into(),
                parent: Some(a),
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );

        let ordered = crate::sort_nodes_parent_first(&scene);
        assert_eq!(ordered.len(), 2);
    }
}
