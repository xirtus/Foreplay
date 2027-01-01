//! `foreplay-threejs` — 3JSE-compatible Three.js (`WebGPURenderer` + `three/tsl` + `WebGLRenderer` + Vite + TypeScript)
//! game project compiler and bidirectional `THREE.Object3D` / `3jse.scene.json` scene importer.

pub mod arbor_webgpu;
pub mod compiler;
pub mod error;
pub mod feel;
pub mod godot_extensions;
pub mod importer;
pub mod parametric_polyamour;
pub mod transpiler;

pub use arbor_webgpu::{
    CoverageMipFlags, LIGHT_FIELD_KAN_MAX_BYTES, LightFieldKan2KiBSpec,
    SEEDTHREE_IMPOSTOR_EXTENSION, SEEDTHREE_RUNTIME_LICENSE, SeedThreeFoliageMaterialSpec,
    SeedThreeImpostorExtension, TwigLengthScaledMetadata, enrich_gltf_json_with_seedthree,
    export_ir_with_seedthree_gltf_json, extract_seedthree_specs_from_scene,
    generate_light_field_kan_2kib_wgsl, generate_seedthree_dome_normal_blend_wgsl,
    generate_seedthree_foliage_tsl_ts, import_seedthree_gltf_to_ir,
};

pub use compiler::{
    ThreeJsDrawingPipelineMode, ThreeJsExportOptions, ThreeJsProjectBundle, ThreeJsRenderBackend,
    ThreeToneMapping, TslMaterialKind, TslMaterialSpec, compile_ir_to_threejs_project,
    extract_tsl_materials_from_scene, generate_tsl_materials_ts,
};
pub use error::ThreeJsError;
pub use feel::{collect_feel_knobs, generate_feel_ts};
pub use godot_extensions::{
    Curve3DPointSpec, Curve3DSpec, DecalExtensionSpec, FogExtensionMode, FogExtensionSpec,
    FogVolumeShapeKind, GdShaderMaterialSpec, GdShaderUniformKind, GdShaderUniformSpec,
    GodotLightExtensionSpec, GodotLightKind, GodotThreeExtensionBundle, GpuParticles3DSpec,
    MultiMesh3DSpec, MultiMeshInstanceRecord, ParticleEmissionShapeSpec, PathFollow3DSpec,
    PathFollowRotationMode, ReflectionProbeSpec, ThreeMaterialTarget, TweenEaseKind, TweenStepSpec,
    TweenTimelineSpec, TweenTransitionKind, compile_ir_with_godot_extensions_to_threejs_project,
    compute_csm_split_ratios, export_ir_to_gltf_json, export_ir_with_extensions_to_threejs_json,
    extract_godot_extensions_from_scene, generate_godot_extensions_ts,
    import_threejs_or_gltf_to_ir, map_gdshader_to_threejs_material,
};
pub use importer::{MAX_SCENE_DEPTH, export_ir_to_threejs_json, import_threejs_json_to_ir};
pub use parametric_polyamour::{
    BakedPolyamourAsset, ThreeJsParametricPolyamourAsset, extract_polyamour_assets_from_scene,
    generate_polyamour_runtime_ts,
};
pub use transpiler::{generate_behaviors_ts, transpile_gdscript_to_ts};

/// Default Three.js npm semver targeted by generated 3JSE web projects.
pub const THREEJS_TARGET_VERSION: &str = "^0.186.0";

/// Maximum JSON container (`{`/`[`) nesting depth accepted before invoking `serde_json::from_str`.
///
/// Guards against stack overflow in unoptimized debug builds where `serde_json::Value`
/// deserialization frames can exhaust a 2 MiB thread stack before `serde_json`'s 128-level
/// recursion limit fires.
pub(crate) const MAX_JSON_NESTING_DEPTH: usize = 64;

/// Single-pass, zero-allocation JSON container nesting depth check (string- & escape-aware).
pub(crate) fn validate_json_nesting_depth(
    json_str: &str,
    max_depth: usize,
) -> Result<(), ThreeJsError> {
    let bytes = json_str.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut depth: usize = 0;

    while i < len {
        let b = bytes[i];
        if b == b'"' {
            i += 1;
            while i < len {
                let cur = bytes[i];
                if cur == b'\\' {
                    i = (i + 2).min(len);
                } else if cur == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'{' || b == b'[' {
            depth += 1;
            if depth > max_depth {
                return Err(ThreeJsError::InvalidScene(format!(
                    "JSON nesting depth exceeds maximum allowed depth of {max_depth}"
                )));
            }
        } else if b == b'}' || b == b']' {
            depth = depth.saturating_sub(1);
        }
        i += 1;
    }

    Ok(())
}

/// Serializes a Rust string as a valid JavaScript / TypeScript / JSON string literal.
///
/// Uses `serde_json::to_string` (never Rust `Debug` `{:?}`, which emits invalid Rust-only
/// `\u{...}` escapes in JS/JSON) and additionally escapes U+2028 / U+2029 line and
/// paragraph separators for universal JS/TS parser compatibility.
pub(crate) fn js_string_literal(s: &str) -> String {
    let json = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    if json.as_bytes().contains(&0xE2)
        && (json.contains('\u{2028}') || json.contains('\u{2029}'))
    {
        json.replace('\u{2028}', "\\u2028")
            .replace('\u{2029}', "\\u2029")
    } else {
        json
    }
}

/// Collision-free, `checked_add`-guarded `NodeId` allocator for scene importers.
///
/// Never panics or wraps on `u32::MAX`; returns `Err(ThreeJsError::InvalidScene)` if
/// the `u32` index space is exhausted.
pub(crate) struct NodeIdAllocator {
    next_id: Option<u32>,
    used: std::collections::BTreeSet<foreplay_ir::NodeId>,
}

impl NodeIdAllocator {
    pub(crate) fn new() -> Self {
        Self {
            next_id: Some(1),
            used: std::collections::BTreeSet::new(),
        }
    }

    pub(crate) fn from_existing(ids: impl IntoIterator<Item = foreplay_ir::NodeId>) -> Self {
        let mut alloc = Self::new();
        for id in ids {
            alloc.register_explicit(id);
        }
        alloc
    }

    pub(crate) fn register_explicit(&mut self, id: foreplay_ir::NodeId) {
        self.used.insert(id);
        if self.next_id.is_some_and(|cur| id.index >= cur) {
            self.next_id = id.index.checked_add(1);
        }
    }

    pub(crate) fn alloc_fresh(&mut self) -> Result<foreplay_ir::NodeId, ThreeJsError> {
        loop {
            let idx = self.next_id.ok_or_else(|| {
                ThreeJsError::InvalidScene("NodeId index space exhausted (u32::MAX)".into())
            })?;
            self.next_id = idx.checked_add(1);
            let candidate = foreplay_ir::NodeId::new(idx, 1).ok_or_else(|| {
                ThreeJsError::InvalidScene("Failed to construct NodeId".into())
            })?;
            if self.used.insert(candidate) {
                return Ok(candidate);
            }
        }
    }
}

/// Iterative, cycle-safe topological sort placing parent nodes before children.
pub(crate) fn sort_nodes_parent_first(scene: &foreplay_ir::IrScene) -> Vec<&foreplay_ir::IrNode> {
    let mut result = Vec::with_capacity(scene.nodes.len());
    let mut visited = std::collections::BTreeSet::new();
    let mut on_stack = std::collections::BTreeSet::new();
    let mut stack: Vec<(foreplay_ir::NodeId, bool)> = Vec::new();

    for &start_id in scene.nodes.keys() {
        if visited.contains(&start_id) {
            continue;
        }
        stack.push((start_id, false));
        while let Some((node_id, expanded)) = stack.pop() {
            if visited.contains(&node_id) {
                continue;
            }
            if expanded {
                on_stack.remove(&node_id);
                if visited.insert(node_id)
                    && let Some(node) = scene.nodes.get(&node_id)
                {
                    result.push(node);
                }
            } else if let Some(node) = scene.nodes.get(&node_id) {
                on_stack.insert(node_id);
                stack.push((node_id, true));
                if let Some(parent) = node.parent
                    && scene.nodes.contains_key(&parent)
                    && !visited.contains(&parent)
                    && !on_stack.contains(&parent)
                {
                    stack.push((parent, false));
                }
            }
        }
    }

    result
}
