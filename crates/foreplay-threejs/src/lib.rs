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
    SeedThreeImpostorExtension, TwigLengthScaledMetadata, export_ir_with_seedthree_gltf_json,
    extract_seedthree_specs_from_scene, generate_light_field_kan_2kib_wgsl,
    generate_seedthree_dome_normal_blend_wgsl, generate_seedthree_foliage_tsl_ts,
    import_seedthree_gltf_to_ir,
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
    PathFollowRotationMode, ReflectionProbeSpec, ThreeMaterialTarget, TweenEaseKind,
    TweenStepSpec, TweenTimelineSpec, TweenTransitionKind,
    compile_ir_with_godot_extensions_to_threejs_project, compute_csm_split_ratios,
    export_ir_to_gltf_json, export_ir_with_extensions_to_threejs_json,
    extract_godot_extensions_from_scene, generate_godot_extensions_ts,
    import_threejs_or_gltf_to_ir, map_gdshader_to_threejs_material,
};
pub use importer::{export_ir_to_threejs_json, import_threejs_json_to_ir};
pub use parametric_polyamour::{
    BakedPolyamourAsset, ThreeJsParametricPolyamourAsset, extract_polyamour_assets_from_scene,
    generate_polyamour_runtime_ts,
};
pub use transpiler::{generate_behaviors_ts, transpile_gdscript_to_ts};

/// Default Three.js npm semver targeted by generated 3JSE web projects.
pub const THREEJS_TARGET_VERSION: &str = "^0.186.0";
