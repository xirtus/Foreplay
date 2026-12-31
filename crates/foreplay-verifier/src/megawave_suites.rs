// SPDX-License-Identifier: GPL-3.0-only
//! Megawave Adversarial Verifier Suites (`crates/foreplay-verifier/src/megawave_suites.rs`).
//!
//! Independent, zero-excuse `proptest`, WGSL/Naga, boundary, math-invariant, GPU/CPU parity,
//! and license-hygiene verification across ALL Megawave subsystems (Invariants 1–14):
//!
//! 1. **License Boundary, Zero `todo!()`/`unimplemented!()`, & Syscall Hygiene:**
//!    - Scans EVERY `crates/*/Cargo.toml` and asserts zero `MPL-2.0` crates depend directly or
//!      transitively on any `GPL-3.0-only` crate (or `LGPL` / `pyhelios`).
//!    - Scans all Megawave modules across `foreplay-core`, `foreplay-polyamour`,
//!      `foreplay-terrain`, `foreplay-flora`, `foreplay-physics`, `foreplay-audio`,
//!      `foreplay-gameplay`, `foreplay-sim`, `foreplay-net`,
//!      `foreplay-render::{tessera, continuum, gaussian_causal_splats, bobbin_jit, nanite_vsm_sparse_sdf, ntc, gen2_moonshots}`,
//!      `foreplay-atlas`, `foreplay-export`, and `foreplay-harness` for ZERO `todo!()` /
//!      `unimplemented!()` and ZERO unauthorized raw POSIX/libc syscalls outside `foreplay-platform`.
//! 2. **`GeoDetail` + `AttrInterpRule` + `SopDag` 256-bit `MerkleHash` & `boolean_csg` Manifoldness:**
//!    - Arbitrary topologies, `PAGE_SIZE = 1024` CoW constant-page collapse, DAG cycle rejection,
//!      deterministic 256-bit Merkle caching, and watertight zero-boundary-edge CSG outputs.
//! 3. **`WrangleVM` E-Graph (`M-003`) Equivalence, Naga WGSL & Reverse-Mode Autodiff:**
//!    - Equivalence across algebraic/trig rewrites, `wgpu::naga` WGSL parse+validate, and
//!      reverse-mode VJP vs central finite differences.
//! 4. **`GpuSparseSdfTree` (`576 B` brick) & `RockForge` Strata/Cascade:**
//!    - HDDA convergence, CSG carve bounds & latency, `HDDA_RAYMARCH_WGSL` /
//!      `NANITE_SPARSE_SDF_WGSL` Naga validation, and `Boulder -> Talus -> Scree -> RiverPebble`
//!      + `HeightDelta` finite bounds.
//! 5. **`Terrain3D` `PackedTerrainControl32` + `PolyCopGpu` + `MicroReliefWaveletUpscaler`:**
//!    - Bijective `5|5|8|4|3|3|1|1|1|1` pack/unpack, `SparseRegionGrid` cave `hole` sync,
//!      `PolyCopGpu::new_offline` Naga validation, and `< 64 KiB` wavelet weights.
//! 6. **`Tessera` `DgfBlock128` + `.fntc-v2` + `TensorTrainBtf6D` + `Bobbin M-028` Futamura:**
//!    - `128 B` block, `<= 3.5 B/tri`, `SSIM >= 0.985`, `>= 15x` compression, `< 120 KiB` TT-BTF,
//!      dead-branch elimination, and Naga WGSL validation across all 5 Futamura material kernels.
//! 7. **`Continuum` (`AVBD`, `BSplineCloth`, `ChronosEmitter64`, `VortonRing64`, `VPFM`, `< 32 KB` `ML_VOLUME_UPRES_WGSL`, `tinyNeDO v3` `26.8 KB`):**
//!    - `AVBD` `10,000:1` stiffness ratios & Coulomb friction stick/slip, `BSplineClothPatch`
//!      $C^1$ upsample exactness, Naga validation, and live GPU execution where available.
//! 8. **`CausalField` + `SurfaceResponse` + Zero-WAV Audio + `foreplay-sim` + `foreplay-net` Moonshot 8:**
//!    - `WorldFieldCell32` round-trip, `< 40 KB/s` @ `20 Hz` + packet-drop/reorder bit-exact
//!      digest parity, Zero-WAV 48 kHz finite samples, `foreplay-sim` `>= 10,000 ticks/sec`,
//!      `RelightableCausalSplat48` `KHR_spz` `10-10-10-2` quat round-trip + GPU 4-pass LSD radix
//!      sort parity.
//! 9. **`KHR_gaussian_splatting` SPZ + `EXT_fp_causal_field` + `ScanToFhdaCompiler` (`< 4 KiB`) + `MicroDemo_64KiB` (`<= 65,536 B`) + `GlassBoxTransactionEngine` 1-Click Undo:**
//!    - End-to-end GLB/SPZ/CausalField round-trip, `.fhda` `< 4 KiB` inverse compilation,
//!      `<= 65,536 B` micro-cartridge budget, and atomic 1-click rollback.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Mat3, Quat, Vec2, Vec3};
use foreplay_atlas::diegetic_mcp_director::{
    GlassBoxTransactionEngine, GlassBoxWorkspaceState, InsideOutBubbleIntent, SopPatchAction,
    SopPatchNodeRef,
};
use foreplay_audio::fluid_flux_audio::{FluidAudioConfig, FluidFluxSpatialAudio};
use foreplay_audio::klank_canopy::{
    AcousticCanopyProxy, CanopyCwbvh8, CanopyWindDrive, KlankCanopySynth, trace_canopy_rays_causal,
};
use foreplay_audio::modal_graph::{AudioMaterialSurface, ModalAudioGraph};
use foreplay_audio::spatial3d::AudioListener3D;
use foreplay_core::causal_field::{
    ActiveTier, CausalClusterBinding16, ClusterProjectionDelta, FieldCellCoord, LangSplatV2Dict,
    PhysTalkCommand, ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
    WorldFieldCellUnpacked,
};
use foreplay_core::rock_forge::{
    RockArchetype, RockCascadeConfig, RockCascadeTier, RockForgeConfig, RockForgeGenerator,
    TerrainSampleInput, apply_height_deltas_to_grid, generate_rock_cascade,
};
use foreplay_export::causal_compiler::{
    BeamSearchConfig, CapturedScan, FntcV2Baker, MAX_FHDA_RECIPE_BYTES, ScanPointSample,
    ScanToFhdaCompiler, decode_fntc_v2_blob,
};
use foreplay_export::impossible_port_transcoder::{
    CausalExportBundleInput, ImpossiblePortTargetProfile, ImpossiblePortTranscoder,
    SourceAaaManifest,
};
use foreplay_export::khr_gaussian_spz::{
    ExtFpCausalFieldPayload, GaussianSplatSource, KhrGaussianGlbExporter, NanoGsPruneConfig,
    SpzQuantConfig,
};
use foreplay_flora::splat::RelightableFloraSplat48;
use foreplay_gameplay::surface::{
    ContactKind, ContactPatch, SurfaceResponse, apply_contact_to_world_field_with_palette,
};
use foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId};
use foreplay_net::causal_delta_sync::{
    CausalClientReplicator, CausalNetReplicator, CausalReceiveOutcome, CausalSyncConfig,
    DEFAULT_MAX_BYTES_PER_SEC,
};
use foreplay_net::iris_quantized::ReplicationCameraView;
use foreplay_physics::avbd::{
    AvbdConfig, AvbdDistanceConstraint, AvbdNode, AvbdRigidAttachConstraint, AvbdRigidBody,
    AvbdStiffness, AvbdWorld,
};
use foreplay_physics::bspline_cloth::BSplineClothPatch;
use foreplay_physics::neural_deform::{TinyNedoDeformSolver, TinyNedoV3Weights};
use foreplay_polyamour::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, PAGE_SIZE, PagedColumn,
};
use foreplay_polyamour::mesh::HalfEdgeMesh;
use foreplay_polyamour::ops::{BooleanOp, boolean_csg};
use foreplay_polyamour::primitives::primitive_cube;
use foreplay_polyamour::sop_dag::{
    FhdaAsset, MerkleHash, SopCache, SopDag, SopError, SopOp, SopPrimitiveKind,
};
use foreplay_polyamour::sparse_sdf::{
    GpuSdfLeafBrick8 as PolySdfLeafBrick8, GpuSdfRootTile as PolySdfRootTile,
    GpuSparseSdfTree as PolySparseSdfTree, HDDA_RAYMARCH_WGSL, vdb_from_polygons,
};
use foreplay_polyamour::wrangle_vm::{CompiledWrangle, WrangleEvalContext};
use foreplay_render::bobbin_jit::{
    BOBBIN_FUTAMURA_TEMPLATE_WGSL, BobbinLiveSpecializer, BobbinMaterialKernelKind,
    FutamuraSpecializationKey, FutamuraTierFlags, ShaderSpecializationKey,
};
use foreplay_render::continuum::{
    ContinuumWorld, ML_VOLUME_UPRES_WGSL, ML_VOLUME_UPRES_WORKGROUP_BUDGET_BYTES,
    ML_VOLUME_UPRES_WORKGROUP_BYTES, MlVolumeUpresConfig, MlVolumeUpresGpu, MlVolumeUpresWeights,
    NPS_SURFACE_FIELD_WGSL, VPFM_ADVECT_WGSL, VpfmAdvectUniforms, VpfmParticle96,
    ml_volume_upres_cpu, step_vpfm_particles_cpu,
};
use foreplay_render::fluid_houdini_upgrade::ViscosityPreset;
use foreplay_render::gaussian_causal_splats::{
    CAUSAL_GAUSSIAN_SPLATS_WGSL, CausalMaterialKind, RelightableCausalSplat48,
    RelightableCausalSplatPipeline, SPLATS_LSD_RADIX_WGSL, SPLATS_RELIGHT_WGSL,
    SplatCameraUniforms, SplatRelightUniforms, advect_relightable_splats_with_clusters_cpu,
    bin_and_raster_causal_splats_cpu, pack_quat_spz_10_10_10_2, project_relightable_splats_cpu,
    unpack_quat_spz_10_10_10_2,
};
use foreplay_render::gen2_moonshots::{ChronosEmitter64, VortonFluidField, VortonRing64};
use foreplay_render::nanite_vsm_sparse_sdf::{
    GpuSparseSdfCarveUniforms, GpuSparseSdfTree as RenderSparseSdfTree, NANITE_SPARSE_SDF_WGSL,
    SparseSdfCarveKind, carve_sparse_sdf_cpu, quantize_sdf_snorm8,
};
use foreplay_render::ntc::{
    FNTC_V2_HYBRID_DECODE_WGSL, TT_BTF_6D_RESOLVE_WGSL, TT_BTF_MAX_BYTES, TensorTrainBtf6D,
};
use foreplay_render::sexos_gpu::ForeplaySatinStage;
use foreplay_render::tessera::{
    DGF128_VISBUF_DECODE_WGSL, DgfBlock128, DgfBlockPool, DielectricMedium, NestedDielectricStack,
    TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL,
};
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};
use foreplay_sim::causal_ecs::CausalEcsWorld;
use foreplay_terrain::clipmap::{
    PackedTerrainControl32, SparseRegionGrid, TERRAIN_CLIPMAP_PBR_WGSL, UnpackedTerrainControl,
};
use foreplay_terrain::field::HeightField;
use foreplay_terrain::moonshots::{MICRO_RELIEF_UPSAMPLE_WGSL, MicroReliefWaveletUpscaler};
use foreplay_terrain::poly_cop::PolyCopGpu;
use proptest::prelude::*;
use proptest::test_runner::{Config as ProptestConfig, TestRunner};
use wgpu::naga::front::wgsl as naga_wgsl;
use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::VerificationReceipt;

// ============================================================================
// Shared Naga & Workspace Helpers
// ============================================================================

/// Validates WGSL source through `wgpu::naga` parser + full `Validator`.
fn validate_wgsl_naga_caps(
    label: &str,
    wgsl: &str,
    caps: Capabilities,
) -> Result<Vec<String>, String> {
    let module = naga_wgsl::parse_str(wgsl).map_err(|e| {
        format!(
            "Naga parse failed for '{label}':\n{}",
            e.emit_to_string(wgsl)
        )
    })?;
    Validator::new(ValidationFlags::all(), caps)
        .validate(&module)
        .map_err(|e| {
            format!(
                "Naga validation failed for '{label}':\n{}",
                e.emit_to_string(wgsl)
            )
        })?;
    Ok(module
        .entry_points
        .iter()
        .map(|ep| ep.name.clone())
        .collect())
}

fn validate_wgsl_naga(label: &str, wgsl: &str) -> Result<Vec<String>, String> {
    validate_wgsl_naga_caps(label, wgsl, Capabilities::empty())
}

fn workspace_root() -> Result<PathBuf, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "unable to resolve workspace root".to_string())
}

/// Strips `//` line comments, `/* ... */` block comments, and string literals (`"..."`, `r#"..."#`)
/// so source audits never false-positive on doc comments or diagnostic message literals, while
/// keeping every real Rust token intact.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut block_depth = 0usize;

    while i < len {
        if block_depth > 0 {
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }

        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }

        // Raw string literal: r#"..."# or r"..."
        if bytes[i] == b'r' {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while j < len && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < len && bytes[j] == b'"' && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()) {
                j += 1;
                out.push_str("\"\"");
                while j < len {
                    if bytes[j] == b'"' {
                        let mut k = 0usize;
                        while k < hashes && j + 1 + k < len && bytes[j + 1 + k] == b'#' {
                            k += 1;
                        }
                        if k == hashes {
                            j += 1 + hashes;
                            break;
                        }
                    }
                    if bytes[j] == b'\n' {
                        out.push('\n');
                    }
                    j += 1;
                }
                i = j;
                continue;
            }
        }

        if bytes[i] == b'"' {
            out.push_str("\"\"");
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }

        if let Some(ch) = src[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn contains_identifier_prefix(source: &str, prefix: &str) -> bool {
    source.match_indices(prefix).any(|(index, _)| {
        source[..index]
            .chars()
            .next_back()
            .is_none_or(|ch| ch.is_ascii() && !ch.is_ascii_alphanumeric() && ch != '_')
    })
}

/// Truncates `src` before the first `#[cfg(test)]` module so production code is audited
/// independently of unit test helpers (e.g. test-only `std::os::unix::fs::symlink`).
fn production_slice(src: &str) -> &str {
    src.split("#[cfg(test)]").next().unwrap_or(src)
}

#[derive(Clone, Debug)]
struct CrateManifestInfo {
    name: String,
    license: String,
    runtime_deps: Vec<String>,
    raw_toml: String,
}

fn parse_crate_manifest(cargo_toml: &Path) -> Result<CrateManifestInfo, String> {
    let raw = fs::read_to_string(cargo_toml)
        .map_err(|e| format!("failed to read {}: {e}", cargo_toml.display()))?;
    let mut name = String::new();
    let mut license = String::new();
    let mut section = String::new();
    let mut runtime_deps = Vec::new();
    let mut optional_deps = BTreeSet::new();
    let mut default_features = Vec::new();
    let mut feature_enables = BTreeMap::<String, Vec<String>>::new();

    for raw_line in raw.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line
                .trim_matches(|c| c == '[' || c == ']')
                .trim()
                .to_string();
            continue;
        }
        if let Some((k_raw, v_raw)) = line.split_once('=') {
            let k = k_raw.trim();
            let v = v_raw.trim().trim_matches('"');
            if section == "package" {
                if k == "name" {
                    name = v.to_string();
                } else if k == "license" {
                    license = v.to_string();
                }
            } else if section == "features" {
                let items: Vec<String> = v
                    .trim_matches(|c| c == '[' || c == ']')
                    .split(',')
                    .map(|s| s.trim().trim_matches('"').to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if k == "default" {
                    default_features = items;
                } else {
                    feature_enables.insert(k.trim_matches('"').to_string(), items);
                }
            } else if section == "dependencies"
                || section == "build-dependencies"
                || (section.starts_with("target.") && section.ends_with(".dependencies"))
            {
                let dep_name = k.trim_matches('"').to_string();
                if v_raw.replace(' ', "").contains("optional=true") {
                    optional_deps.insert(dep_name.clone());
                }
                runtime_deps.push(dep_name);
            }
        }
    }

    let mut default_enabled_deps = BTreeSet::new();
    let mut stack = default_features;
    let mut seen_features = BTreeSet::new();
    while let Some(item) = stack.pop() {
        if let Some(dep) = item.strip_prefix("dep:") {
            default_enabled_deps.insert(dep.to_string());
            continue;
        }
        if seen_features.insert(item.clone()) {
            default_enabled_deps.insert(item.clone());
            if let Some(children) = feature_enables.get(&item) {
                stack.extend(children.iter().cloned());
            }
        }
    }
    runtime_deps.retain(|d| !optional_deps.contains(d) || default_enabled_deps.contains(d));

    Ok(CrateManifestInfo {
        name,
        license,
        runtime_deps,
        raw_toml: raw,
    })
}

fn collect_rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            collect_rust_files(&p, out)?;
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
    Ok(())
}

// ============================================================================
// Suite 1: MPL-2.0 vs GPL-3.0-only Transitive Boundary + Zero todo!() + Syscall Hygiene
// ============================================================================

/// Scans EVERY `crates/*/Cargo.toml` in the workspace for direct AND transitive `MPL-2.0` ->
/// `GPL-3.0-only` violations (plus `LGPL` / `pyhelios`), and scans all Megawave modules for
/// zero `todo!()` / `unimplemented!()` and zero unauthorized raw POSIX/libc syscalls outside
/// `foreplay-platform`.
pub fn audit_megawave_license_stub_and_syscall_hygiene() -> Result<usize, String> {
    let root = workspace_root()?;
    let crates_dir = root.join("crates");
    let mut manifests: BTreeMap<String, CrateManifestInfo> = BTreeMap::new();

    let entries = fs::read_dir(&crates_dir)
        .map_err(|e| format!("failed to read {}: {e}", crates_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let cargo_toml = entry.path().join("Cargo.toml");
        if !cargo_toml.is_file() {
            continue;
        }
        let info = parse_crate_manifest(&cargo_toml)?;
        if info.name.is_empty() {
            return Err(format!("missing package.name in {}", cargo_toml.display()));
        }
        manifests.insert(info.name.clone(), info);
    }

    if manifests.len() < 28 {
        return Err(format!(
            "expected at least 28 workspace crates, found {}",
            manifests.len()
        ));
    }

    // 1. Transitive MPL-2.0 -> GPL-3.0-only / LGPL closure audit.
    let mut mpl_count = 0usize;
    let mut gpl_count = 0usize;
    for (crate_name, info) in &manifests {
        let lower = info.raw_toml.to_ascii_lowercase();
        if lower.contains("lgpl") || lower.contains("pyhelios") {
            return Err(format!(
                "LGPL/pyhelios dependency found in {crate_name}/Cargo.toml"
            ));
        }
        if info.license == "GPL-3.0-only" {
            gpl_count += 1;
            continue;
        }
        if !crate::wave5_suites::is_mpl_runtime_license(&info.license) {
            return Err(format!(
                "unexpected license '{}' in {crate_name}/Cargo.toml",
                info.license
            ));
        }
        mpl_count += 1;

        // BFS over transitive runtime dependencies of this MPL-2.0 crate.
        let mut queue: VecDeque<String> = info.runtime_deps.iter().cloned().collect();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        while let Some(dep) = queue.pop_front() {
            if !visited.insert(dep.clone()) {
                continue;
            }
            if let Some(dep_info) = manifests.get(&dep) {
                if dep_info.license == "GPL-3.0-only" {
                    return Err(format!(
                        "MPL-2.0 crate '{crate_name}' depends (directly or transitively) on GPL-3.0-only crate '{dep}'"
                    ));
                }
                for next in &dep_info.runtime_deps {
                    queue.push_back(next.clone());
                }
            }
        }
    }

    if mpl_count < 21 || gpl_count < 7 {
        return Err(format!(
            "unexpected license counts: mpl={mpl_count}, gpl={gpl_count}"
        ));
    }

    // 2. Scan all Megawave modules for ZERO `todo!()` / `unimplemented!()` and ZERO raw POSIX/libc syscalls.
    let megawave_files: [&str; 29] = [
        "crates/foreplay-core/src/causal_field.rs",
        "crates/foreplay-core/src/rock_forge.rs",
        "crates/foreplay-polyamour/src/geo_detail.rs",
        "crates/foreplay-polyamour/src/wrangle_vm.rs",
        "crates/foreplay-polyamour/src/sop_dag.rs",
        "crates/foreplay-polyamour/src/sparse_sdf.rs",
        "crates/foreplay-terrain/src/clipmap.rs",
        "crates/foreplay-terrain/src/poly_cop.rs",
        "crates/foreplay-terrain/src/moonshots.rs",
        "crates/foreplay-terrain/src/gpu_pool.rs",
        "crates/foreplay-physics/src/avbd.rs",
        "crates/foreplay-physics/src/bspline_cloth.rs",
        "crates/foreplay-physics/src/neural_deform.rs",
        "crates/foreplay-audio/src/modal_graph.rs",
        "crates/foreplay-audio/src/fluid_flux_audio.rs",
        "crates/foreplay-audio/src/klank_canopy.rs",
        "crates/foreplay-sim/src/causal_ecs.rs",
        "crates/foreplay-net/src/causal_delta_sync.rs",
        "crates/foreplay-render/src/tessera.rs",
        "crates/foreplay-render/src/continuum.rs",
        "crates/foreplay-render/src/gaussian_causal_splats.rs",
        "crates/foreplay-render/src/bobbin_jit.rs",
        "crates/foreplay-render/src/nanite_vsm_sparse_sdf.rs",
        "crates/foreplay-render/src/ntc.rs",
        "crates/foreplay-render/src/gen2_moonshots.rs",
        "crates/foreplay-atlas/src/diegetic_mcp_director.rs",
        "crates/foreplay-export/src/causal_compiler.rs",
        "crates/foreplay-export/src/khr_gaussian_spz.rs",
        "crates/foreplay-harness/src/poly_mcp.rs",
    ];

    let mut all_scan_paths: Vec<PathBuf> = megawave_files.iter().map(|p| root.join(p)).collect();
    collect_rust_files(&root.join("crates/foreplay-flora/src"), &mut all_scan_paths)?;
    collect_rust_files(
        &root.join("crates/foreplay-gameplay/src"),
        &mut all_scan_paths,
    )?;

    let forbidden_stubs = ["todo!(", "unimplemented!("];
    let forbidden_syscalls = ["libc::", "nix::", "syscall(", "std::os::unix::"];

    let mut scanned = manifests.len();
    for path in &all_scan_paths {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let prod = production_slice(&raw);
        let cleaned = strip_comments_and_strings(prod);
        for pat in forbidden_stubs {
            if cleaned.contains(pat) {
                return Err(format!(
                    "stub macro `{pat}` found in Megawave module {}",
                    path.display()
                ));
            }
        }
        for pat in forbidden_syscalls {
            if contains_identifier_prefix(&cleaned, pat) {
                return Err(format!(
                    "unauthorized POSIX/libc call `{pat}` outside foreplay-platform in {}",
                    path.display()
                ));
            }
        }
        scanned += 1;
    }

    // Also scan every non-platform, non-verifier crate's production source for `libc::` / `nix::`.
    for crate_name in manifests.keys() {
        if crate_name == "foreplay-platform" || crate_name == "foreplay-verifier" {
            continue;
        }
        let src_dir = crates_dir.join(crate_name).join("src");
        if !src_dir.is_dir() {
            continue;
        }
        let mut crate_files = Vec::new();
        collect_rust_files(&src_dir, &mut crate_files)?;
        for f in crate_files {
            let raw = fs::read_to_string(&f)
                .map_err(|e| format!("failed to read {}: {e}", f.display()))?;
            let prod = production_slice(&raw);
            let cleaned = strip_comments_and_strings(prod);
            for pat in ["libc::", "nix::"] {
                if contains_identifier_prefix(&cleaned, pat) {
                    return Err(format!(
                        "unauthorized `{pat}` outside foreplay-platform in {}",
                        f.display()
                    ));
                }
            }
        }
    }

    Ok(scanned)
}

pub fn verify_megawave_license_and_hygiene_suite() -> VerificationReceipt {
    match audit_megawave_license_stub_and_syscall_hygiene() {
        Ok(cases) => VerificationReceipt {
            suite_name: "megawave_license_stub_syscall_hygiene".into(),
            cases_executed: cases,
            invariants_held: true,
        },
        Err(e) => {
            eprintln!("Megawave Suite 1 (License/Hygiene) failed: {e}");
            VerificationReceipt {
                suite_name: "megawave_license_stub_syscall_hygiene".into(),
                cases_executed: 1,
                invariants_held: false,
            }
        }
    }
}

// ============================================================================
// Suite 2: GeoDetail + AttrInterpRule + SopDag MerkleHash & boolean_csg
// ============================================================================

fn check_geodetail_and_sop_dag_case(
    num_points: usize,
    offset: [f32; 3],
    csg_shift: [f32; 3],
    csg_op_idx: u8,
) -> Result<(), String> {
    // 1. GeoDetail CoW constant-page collapse (`PAGE_SIZE = 1024`) + AttrInterpRule coverage.
    let n_pts = num_points.max(PAGE_SIZE + 64);
    let col = PagedColumn::new(n_pts, 42.0_f32);
    if col.page_count() != n_pts.div_ceil(PAGE_SIZE) {
        return Err("PagedColumn page_count mismatch".into());
    }
    if col.constant_page_count() != col.page_count() {
        return Err("initial PagedColumn must have all constant pages".into());
    }

    // Clone shares pages O(1); writing index 5 triggers CoW only on page 0.
    let mut cow_clone = col.clone();
    cow_clone.set(5, 99.0_f32);
    if (col.get(5).unwrap_or(0.0) - 42.0).abs() > 1e-6 {
        return Err("PagedColumn CoW mutation leaked to original".into());
    }
    if cow_clone.pages[0].is_constant() {
        return Err("mutated page 0 should become Dense".into());
    }
    if !cow_clone.pages[1].is_constant() {
        return Err("untouched page 1 should remain Constant".into());
    }
    // Restore and collapse back to Constant.
    cow_clone.set(5, 42.0_f32);
    let active_p0 = cow_clone.len().min(PAGE_SIZE);
    cow_clone.pages[0].try_collapse(active_p0);
    if !cow_clone.pages[0].is_constant() {
        return Err("PagedColumn page 0 failed to collapse back to Constant".into());
    }

    let mut geo = GeoDetail::new();
    let rules = [
        ("r_lerp", AttrType::F32, AttrInterpRule::Lerp),
        ("r_bary", AttrType::Vec3, AttrInterpRule::Barycentric),
        ("r_copy", AttrType::I32, AttrInterpRule::CopyParent),
        ("r_max", AttrType::F32, AttrInterpRule::Max),
        ("r_or", AttrType::U32, AttrInterpRule::OrBitmask),
        ("r_norm", AttrType::Vec3, AttrInterpRule::RecomputeNormal),
    ];
    for (name, ty, rule) in rules {
        geo.ensure_attr(AttrDomain::Point, name, ty, rule);
        if geo.get_attr_interp_rule(AttrDomain::Point, name) != rule {
            return Err(format!("AttrInterpRule mismatch for {name}"));
        }
    }
    let p0 = geo.add_point(Vec3::new(offset[0], offset[1], offset[2]));
    let p1 = geo.add_point(Vec3::new(offset[0] + 1.0, offset[1], offset[2]));
    let p2 = geo.add_point(Vec3::new(offset[0], offset[1] + 1.0, offset[2]));
    let _prim = geo.add_polygon(
        &[p0, p1, p2],
        &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        None,
        0,
        true,
    );
    if geo.point_count != 3 || geo.prim_count != 1 {
        return Err("GeoDetail point/prim counts incorrect".into());
    }
    if let Some(AttrColumn::Vec3(c)) = geo.point_attrs.get("P") {
        if c.len() != 3 {
            return Err("P column length mismatch".into());
        }
    } else {
        return Err("missing P Vec3 column".into());
    }

    // 2. SopDag cycle rejection + 256-bit MerkleHash + SopCache hits.
    let mut dag = SopDag::new();
    let cube_id = dag.add_node(
        "cube",
        SopOp::PrimitiveGen {
            kind: SopPrimitiveKind::Cube,
            size: [2.0, 2.0, 2.0],
            segments: 1,
            rings: 1,
        },
    );
    let xform_id = dag.add_node(
        "xform",
        SopOp::Transform {
            translate: offset,
            rotate_deg: [0.0, 15.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
    );
    let wrangle_id = dag.add_node(
        "wrangle",
        SopOp::AttrWrangle {
            domain: AttrDomain::Point,
            code: "@P.y = @P.y + 0.5;".into(),
        },
    );
    dag.connect(cube_id, 0, xform_id, 0)
        .map_err(|e| format!("SopDag connect cube->xform failed: {e}"))?;
    dag.connect(xform_id, 0, wrangle_id, 0)
        .map_err(|e| format!("SopDag connect xform->wrangle failed: {e}"))?;
    dag.set_display_node(wrangle_id)
        .map_err(|e| format!("set_display_node failed: {e}"))?;

    // Reject self-cycle and multi-hop cycle.
    if !matches!(
        dag.connect(wrangle_id, 0, cube_id, 0),
        Err(SopError::CycleDetected { .. })
    ) {
        return Err("SopDag failed to reject multi-hop cycle wrangle->cube".into());
    }
    if !matches!(
        dag.connect(xform_id, 0, xform_id, 0),
        Err(SopError::CycleDetected { .. })
    ) {
        return Err("SopDag failed to reject self-cycle".into());
    }

    let h1 = dag
        .node_merkle_hash(wrangle_id, &[])
        .map_err(|e| format!("node_merkle_hash failed: {e}"))?;
    let h2 = dag
        .node_merkle_hash(wrangle_id, &[])
        .map_err(|e| format!("node_merkle_hash second call failed: {e}"))?;
    if h1 != h2 || h1 == MerkleHash::ZERO {
        return Err("256-bit MerkleHash must be deterministic and non-zero".into());
    }

    let mut cache = SopCache::new();
    let ctx = WrangleEvalContext::default();
    let cooked1 = dag
        .cook(&mut cache, &[], &ctx)
        .map_err(|e| format!("SopDag cook 1 failed: {e}"))?;
    let hits_before = cache.hits;
    let cooked2 = dag
        .cook(&mut cache, &[], &ctx)
        .map_err(|e| format!("SopDag cook 2 failed: {e}"))?;
    if cache.hits <= hits_before {
        return Err("SopCache failed to record cache hit on identical cook".into());
    }
    if cooked1.point_count != cooked2.point_count || cooked1.point_count == 0 {
        return Err("SopDag cached cook diverged".into());
    }

    // 3. boolean_csg watertight zero-boundary-edge manifoldness.
    let a = primitive_cube(2.0);
    let mut b = primitive_cube(2.0);
    for p in &mut b.positions {
        *p += Vec3::new(
            csg_shift[0].clamp(-1.4, 1.4),
            csg_shift[1].clamp(-1.4, 1.4),
            csg_shift[2].clamp(-1.4, 1.4),
        );
    }
    let op = match csg_op_idx % 3 {
        0 => BooleanOp::Union,
        1 => BooleanOp::Difference,
        _ => BooleanOp::Intersect,
    };
    let out = boolean_csg(&a, &b, op);
    if out.faces.is_empty() {
        return Err(format!("boolean_csg ({op:?}) produced empty mesh"));
    }
    let he = HalfEdgeMesh::from_polymesh(&out);
    if !he.is_manifold() || !he.boundary_edges().is_empty() {
        return Err(format!(
            "boolean_csg ({op:?}) not watertight 2-manifold: manifold={}, boundary_edges={}",
            he.is_manifold(),
            he.boundary_edges().len()
        ));
    }

    Ok(())
}

pub fn verify_megawave_geodetail_sop_csg_suite() -> VerificationReceipt {
    let mut runner = TestRunner::new(ProptestConfig::with_cases(24));
    let strat = (
        PAGE_SIZE + 1..PAGE_SIZE * 2 + 128,
        [-5.0_f32..5.0, -5.0_f32..5.0, -5.0_f32..5.0],
        [-1.2_f32..1.2, -1.2_f32..1.2, -1.2_f32..1.2],
        0_u8..3,
    );
    let cases_executed = Cell::new(0);
    let res = runner.run(&strat, |(pts, off, shift, op)| {
        cases_executed.set(cases_executed.get() + 1);
        check_geodetail_and_sop_dag_case(pts, off, shift, op).map_err(TestCaseError::fail)
    });
    if let Err(error) = &res {
        eprintln!("Megawave GeoDetail/SOP/CSG property failed: {error}");
    }
    VerificationReceipt {
        suite_name: "megawave_geodetail_sop_dag_csg_manifold".into(),
        cases_executed: cases_executed.get(),
        invariants_held: res.is_ok(),
    }
}

// ============================================================================
// Suite 3: WrangleVM E-Graph (M-003) Equivalence, Naga WGSL & Reverse-Mode Autodiff
// ============================================================================

fn check_wrangle_vm_case(
    px: f32,
    py: f32,
    pz: f32,
    moisture: f32,
    k: f32,
    bias: f32,
) -> Result<(), String> {
    let mut geo_opt = GeoDetail::new();
    geo_opt.ensure_attr(
        AttrDomain::Point,
        "moisture",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );
    geo_opt.ensure_attr(
        AttrDomain::Point,
        "N",
        AttrType::Vec3,
        AttrInterpRule::RecomputeNormal,
    );
    let pt = geo_opt.add_point(Vec3::new(px, py, pz));
    if let Some(AttrColumn::F32(c)) = geo_opt.point_attrs.get_mut("moisture") {
        c.set(pt as usize, moisture);
    }
    if let Some(AttrColumn::Vec3(c)) = geo_opt.point_attrs.get_mut("N") {
        c.set(pt as usize, [0.0, 1.0, 0.0]);
    }
    let mut geo_ref = geo_opt.clone();

    // Equivalent expressions with algebraic & trig identities (`sin^2 + cos^2 = 1`, `x * 1 + 0 = x`)
    let src_opt = r#"
        float gain = $k;
        float offset = $bias;
        float unit_trig = sin(@P.x) * sin(@P.x) + cos(@P.x) * cos(@P.x);
        @P.y = (@P.y * 1.0 + 0.0) * unit_trig + gain * (@moisture + 0.5) + offset * 0.25 + @N.y * 0.5;
    "#;
    let src_raw = r#"
        float gain = $k;
        float offset = $bias;
        @P.y = @P.y + gain * (@moisture + 0.5) + offset * 0.25 + @N.y * 0.5;
    "#;

    let compiled_opt = CompiledWrangle::compile(src_opt, AttrDomain::Point)
        .map_err(|e| format!("Wrangle compile opt failed: {e:?}"))?;
    let compiled_raw = CompiledWrangle::compile(src_raw, AttrDomain::Point)
        .map_err(|e| format!("Wrangle compile raw failed: {e:?}"))?;

    if compiled_opt.ir.egraph_unions == 0 {
        return Err("expected M-003 EGraph to record algebraic/trig unions".into());
    }

    let mut params = BTreeMap::new();
    params.insert("k".to_string(), k);
    params.insert("bias".to_string(), bias);
    let ctx = WrangleEvalContext {
        params,
        time: 0.25,
        seed: 7,
    };
    compiled_opt
        .execute(&mut geo_opt, &ctx)
        .map_err(|e| format!("execute opt failed: {e:?}"))?;
    compiled_raw
        .execute(&mut geo_ref, &ctx)
        .map_err(|e| format!("execute raw failed: {e:?}"))?;

    let y_opt = geo_opt.point_position(0).y;
    let y_ref = geo_ref.point_position(0).y;
    if !y_opt.is_finite() || (y_opt - y_ref).abs() > 1e-4 {
        return Err(format!(
            "EGraph optimization changed semantics: opt={y_opt}, ref={y_ref}"
        ));
    }

    // WGSL emission must parse and validate cleanly with Naga.
    let wgsl = compiled_opt.to_wgsl();
    let _eps = validate_wgsl_naga("wrangle_vm_opt", &wgsl)?;

    // Reverse-mode VJP gradients must match central finite differences.
    let src_diff = r#"
        float gain = $k;
        float offset = $bias;
        @P.y = @P.y + gain * gain * (@moisture + 1.0) + sin(offset) * 0.5 + @P.x * gain;
    "#;
    let diff_compiled = CompiledWrangle::compile(src_diff, AttrDomain::Point)
        .map_err(|e| format!("Wrangle compile diff failed: {e:?}"))?;
    let diff_wgsl = diff_compiled.to_wgsl();
    let _eps2 = validate_wgsl_naga("wrangle_vm_diff", &diff_wgsl)?;

    let p_names = ["k", "bias"];
    let p_vals = [k, bias];
    let (val, grads) = diff_compiled
        .eval_with_gradients(&geo_ref, &p_names, &p_vals, "P", 1, 0, 0.25)
        .map_err(|e| format!("eval_with_gradients failed: {e:?}"))?;
    if !val.is_finite() {
        return Err("autodiff primal value non-finite".into());
    }
    let h = 1e-3_f32;
    for i in 0..p_names.len() {
        let mut vp = p_vals;
        let mut vm = p_vals;
        vp[i] += h;
        vm[i] -= h;
        let (fp, _) = diff_compiled
            .eval_with_gradients(&geo_ref, &p_names, &vp, "P", 1, 0, 0.25)
            .map_err(|e| format!("fd +h failed: {e:?}"))?;
        let (fm, _) = diff_compiled
            .eval_with_gradients(&geo_ref, &p_names, &vm, "P", 1, 0, 0.25)
            .map_err(|e| format!("fd -h failed: {e:?}"))?;
        let fd = (fp - fm) / (2.0 * h);
        if !grads[i].is_finite() || (grads[i] - fd).abs() > 5e-3 {
            return Err(format!(
                "VJP gradient mismatch for {}: vjp={}, fd={}",
                p_names[i], grads[i], fd
            ));
        }
    }

    Ok(())
}

pub fn verify_megawave_wrangle_egraph_naga_autodiff_suite() -> VerificationReceipt {
    let mut runner = TestRunner::new(ProptestConfig::with_cases(32));
    let strat = (
        -4.0_f32..4.0,
        -4.0_f32..4.0,
        -4.0_f32..4.0,
        0.0_f32..1.0,
        -2.5_f32..2.5,
        -2.0_f32..2.0,
    );
    let cases_executed = Cell::new(0);
    let res = runner.run(&strat, |(px, py, pz, moist, k, bias)| {
        cases_executed.set(cases_executed.get() + 1);
        check_wrangle_vm_case(px, py, pz, moist, k, bias).map_err(TestCaseError::fail)
    });
    VerificationReceipt {
        suite_name: "megawave_wrangle_egraph_naga_autodiff".into(),
        cases_executed: cases_executed.get(),
        invariants_held: res.is_ok(),
    }
}

// ============================================================================
// Suite 4: GpuSparseSdfTree (576 B brick) & RockForge Strata/Cascade
// ============================================================================

fn check_sparse_sdf_and_rock_forge_case(seed: u64, carve_r: f32, slope: f32) -> Result<(), String> {
    if size_of::<PolySdfLeafBrick8>() != 576 {
        return Err(format!(
            "Polyamour GpuSdfLeafBrick8 size != 576 B, got {}",
            size_of::<PolySdfLeafBrick8>()
        ));
    }
    if size_of::<PolySdfRootTile>() != 288 {
        return Err(format!(
            "Polyamour GpuSdfRootTile size != 288 B, got {}",
            size_of::<PolySdfRootTile>()
        ));
    }

    // Build a cube polygon GeoDetail -> sparse SDF -> HDDA raycast convergence.
    let mut dag = SopDag::new();
    let cube = dag.add_node(
        "sdf_cube",
        SopOp::PrimitiveGen {
            kind: SopPrimitiveKind::Cube,
            size: [2.0, 2.0, 2.0],
            segments: 1,
            rings: 1,
        },
    );
    let _ = dag.set_display_node(cube);
    let mut cache = SopCache::new();
    let geo = dag
        .cook(&mut cache, &[], &WrangleEvalContext::default())
        .map_err(|e| format!("cook cube failed: {e:?}"))?;

    let mut tree: PolySparseSdfTree = vdb_from_polygons(&geo, 0.2, 2.5);
    if tree.leaf_bricks.is_empty() {
        return Err("vdb_from_polygons produced zero leaf bricks".into());
    }

    // HDDA raycast from outside +X towards cube center at origin (cube face at x = +1.0).
    let hit = tree
        .hdda_raycast(Vec3::new(3.0, 0.0, 0.0), Vec3::NEG_X, 6.0)
        .ok_or_else(|| "HDDA raycast missed unit cube".to_string())?;
    if !hit.distance.is_finite() || (hit.position.x - 1.0).abs() > 0.35 || hit.steps == 0 {
        return Err(format!(
            "HDDA convergence error: pos={:?}, dist={}, steps={}",
            hit.position, hit.distance, hit.steps
        ));
    }

    // Single-brick CSG carve latency & narrow-band bounds check.
    let t0 = Instant::now();
    let first_brick = tree.brick_coords[0];
    let _ = tree.carve_sphere_in_brick(first_brick, Vec3::ZERO, carve_r);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if elapsed_ms > 25.0 {
        return Err(format!(
            "single-brick CSG carve too slow: {elapsed_ms:.3} ms"
        ));
    }

    // Also test render-side RenderSparseSdfTree + carve_sparse_sdf_cpu + both WGSL shaders with Naga.
    let mut r_tree = RenderSparseSdfTree::new([-2.0, -2.0, -2.0], [2, 2, 2], 0.25, 0.75);
    let b_idx = r_tree
        .allocate_brick(0, 0, 0, -0.25)
        .ok_or("failed to allocate render SDF brick")?;
    let brick = &mut r_tree.leaf_bricks[b_idx as usize];
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                brick.set_voxel_i8(x, y, z, quantize_sdf_snorm8(-0.25, 0.75));
            }
        }
    }
    let uniforms = GpuSparseSdfCarveUniforms::sphere(
        &r_tree,
        SparseSdfCarveKind::SubtractSphere,
        [-1.0, -1.0, -1.0],
        carve_r,
    );
    let stats = carve_sparse_sdf_cpu(&mut r_tree, &uniforms);
    if stats.bricks_tested == 0 {
        return Err("carve_sparse_sdf_cpu tested 0 bricks".into());
    }
    for b in &r_tree.leaf_bricks {
        for &w in &b.sdf_snorm8 {
            for lane in 0..4 {
                let q = ((w >> (lane * 8)) & 0xFF) as u8 as i8;
                if !(-127..=127).contains(&q) {
                    return Err(format!("carved SDF snorm8 out of bounds: {q}"));
                }
            }
        }
    }

    // RockForge strata & hierarchical cascade (Boulder -> Talus -> Scree -> RiverPebble + HeightDelta).
    let cfg = RockForgeConfig::preset(RockArchetype::LayeredSandstone, 1.5, 1.2, seed);
    let forged =
        RockForgeGenerator::build(&cfg).map_err(|e| format!("RockForge build failed: {e}"))?;
    let pieces = RockForgeGenerator::fracture_voronoi_pieces(&cfg)
        .map_err(|e| format!("RockForge fracture failed: {e}"))?;
    if forged.vertices.is_empty() || pieces.is_empty() {
        return Err("RockForgeGenerator produced empty strata/fracture output".into());
    }

    let cascade_cfg = RockCascadeConfig {
        bounds_min_xz: [-16.0, -16.0],
        bounds_max_xz: [16.0, 16.0],
        sample_step_m: 4.0,
        cliff_slope_min_rad: 0.35,
        river_flow_threshold: 6.0,
        seed,
        ..Default::default()
    };
    let cascade = generate_rock_cascade(&cascade_cfg, |x, z| {
        if z > 4.0 {
            // River channel -> RiverPebble
            TerrainSampleInput {
                height_m: 1.0,
                normal: Vec3::Y,
                slope_rad: 0.05,
                curvature: -0.2,
                flow_accum: 12.0,
                moisture: 0.9,
            }
        } else {
            // Cliff -> slope transition -> Boulder, Talus, Scree + HeightDelta
            let local_slope = if x < 0.0 { slope } else { 0.15 };
            TerrainSampleInput {
                height_m: (10.0 - x * 0.4).max(0.0),
                normal: Vec3::new(0.6, 0.8, 0.1).normalize(),
                slope_rad: local_slope,
                curvature: 0.1,
                flow_accum: 1.0,
                moisture: 0.3,
            }
        }
    });

    let has_boulder = cascade
        .rocks
        .iter()
        .any(|r| r.tier == RockCascadeTier::Boulder);
    let has_pebble = cascade
        .rocks
        .iter()
        .any(|r| r.tier == RockCascadeTier::RiverPebble);
    let has_talus_or_scree = cascade
        .rocks
        .iter()
        .any(|r| matches!(r.tier, RockCascadeTier::Talus | RockCascadeTier::Scree));
    if !has_boulder || !has_pebble || !has_talus_or_scree {
        return Err("RockCascade missing expected hierarchical tiers".into());
    }
    if cascade.height_deltas.is_empty() {
        return Err("RockCascade produced zero HeightDelta soil skirts".into());
    }
    for d in &cascade.height_deltas {
        if !d.x.is_finite()
            || !d.z.is_finite()
            || !d.radius_m.is_finite()
            || !d.delta_y_m.is_finite()
            || d.radius_m <= 0.0
        {
            return Err(format!("non-finite or invalid HeightDelta: {d:?}"));
        }
    }
    let mut heights = vec![5.0_f32; 32 * 32];
    apply_height_deltas_to_grid(
        &mut heights,
        32,
        32,
        [-16.0, -16.0],
        1.0,
        &cascade.height_deltas,
    );
    if !heights.iter().all(|h| h.is_finite()) {
        return Err("apply_height_deltas_to_grid produced non-finite terrain height".into());
    }

    Ok(())
}

pub fn verify_megawave_sparse_sdf_and_rock_forge_suite() -> VerificationReceipt {
    let mut invariants_held = true;
    let cases_executed = Cell::new(0);

    for (label, wgsl) in [
        ("HDDA_RAYMARCH_WGSL", HDDA_RAYMARCH_WGSL),
        ("NANITE_SPARSE_SDF_WGSL", NANITE_SPARSE_SDF_WGSL),
    ] {
        cases_executed.set(cases_executed.get() + 1);
        if let Err(e) = validate_wgsl_naga(label, wgsl) {
            eprintln!("Megawave Suite 4 WGSL failure: {e}");
            invariants_held = false;
        }
    }

    let mut runner = TestRunner::new(ProptestConfig::with_cases(16));
    let strat = (1_u64..10_000, 0.2_f32..1.5, 0.45_f32..1.1);
    let res = runner.run(&strat, |(seed, carve_r, slope)| {
        cases_executed.set(cases_executed.get() + 1);
        check_sparse_sdf_and_rock_forge_case(seed, carve_r, slope).map_err(TestCaseError::fail)
    });
    if let Err(error) = res {
        eprintln!("Megawave Suite 4 RockForge/SDF property failed: {error}");
        invariants_held = false;
    }

    VerificationReceipt {
        suite_name: "megawave_sparse_sdf_576b_and_rock_forge".into(),
        cases_executed: cases_executed.get(),
        invariants_held,
    }
}

// ============================================================================
// Suite 5: Terrain3D PackedTerrainControl32 + PolyCopGpu + MicroReliefWaveletUpscaler
// ============================================================================

pub fn verify_megawave_terrain3d_polycop_wavelet_suite() -> VerificationReceipt {
    let cases_executed = Cell::new(0);
    let mut invariants_held = true;

    // 1. PackedTerrainControl32 bitfield bijection (5|5|8|4|3|3|1|1|1|1 = 32 bits).
    let mut runner = TestRunner::new(ProptestConfig::with_cases(128));
    let strat = (
        0_u8..32,
        0_u8..32,
        0_u8..=255,
        0_u8..16,
        0_u8..8,
        0_u8..8,
        any::<bool>(),
        any::<bool>(),
        any::<bool>(),
        any::<bool>(),
    );
    let res = runner.run(
        &strat,
        |(
            base_id,
            overlay_id,
            blend,
            uv_rot,
            uv_scale,
            slope_or_wet,
            hole,
            nav,
            auto_shader,
            reserved,
        )| {
            cases_executed.set(cases_executed.get() + 1);
            let unpacked = UnpackedTerrainControl {
                base_id,
                overlay_id,
                blend,
                uv_rot,
                uv_scale,
                slope_or_wet,
                hole,
                nav,
                auto_shader,
                reserved,
            };
            let packed = PackedTerrainControl32::pack(unpacked);
            let round = packed.unpack();
            prop_assert_eq!(round, unpacked);
            prop_assert_eq!(packed.base_id(), base_id);
            prop_assert_eq!(packed.overlay_id(), overlay_id);
            prop_assert_eq!(packed.blend_u8(), blend);
            prop_assert_eq!(packed.uv_rot(), uv_rot);
            prop_assert_eq!(packed.uv_scale(), uv_scale);
            prop_assert_eq!(packed.slope_or_wet(), slope_or_wet);
            prop_assert_eq!(packed.is_hole(), hole);
            prop_assert_eq!(packed.is_nav(), nav);
            prop_assert_eq!(packed.is_auto_shader(), auto_shader);
            prop_assert_eq!(packed.is_reserved(), reserved);
            Ok(())
        },
    );
    if res.is_err() {
        invariants_held = false;
    }

    // 2. SparseRegionGrid cave hole sync with RenderSparseSdfTree.
    cases_executed.set(cases_executed.get() + 1);
    match SparseRegionGrid::new(16, 1.0) {
        Ok(mut grid) => {
            let hf = HeightField::from_data(16, 16, Vec2::ZERO, 1.0, vec![2.0; 16 * 16])
                .expect("valid fixed terrain fixture");
            if let Err(e) = grid.insert_region_from_heightfield([0, 0], &hf, None) {
                eprintln!("Megawave Suite 5 insert_region failed: {e}");
                invariants_held = false;
            } else {
                let mut sdf = RenderSparseSdfTree::new([0.0, 0.0, 0.0], [2, 2, 2], 1.0, 3.0);
                let portal = Vec3::new(4.0, 2.0, 4.0);
                // Bake the opening and its surrounding solid so the control sample exercises
                // intact rock in a neighboring tile.
                sdf.populate_from_analytical_sdf(|p| 1.5 - p.distance(portal));
                let carved = grid.carve_cave_portal_from_sdf_tree(&sdf, 0.1);
                if carved == 0 {
                    eprintln!("Megawave Suite 5 carve_cave_portal_from_sdf_tree carved 0 texels");
                    invariants_held = false;
                }
                if grid.sample_height_with_holes(Vec2::new(4.0, 4.0)).is_some() {
                    eprintln!("Megawave Suite 5 expected None at cave portal hole");
                    invariants_held = false;
                }
                if grid
                    .sample_height_with_holes(Vec2::new(12.0, 12.0))
                    .is_none()
                {
                    eprintln!("Megawave Suite 5 expected valid height outside cave portal");
                    invariants_held = false;
                }
            }
        }
        Err(e) => {
            eprintln!("Megawave Suite 5 SparseRegionGrid::new failed: {e}");
            invariants_held = false;
        }
    }

    // 3. PolyCopGpu offline Naga validation + Terrain/Wavelet WGSL Naga validation + < 64 KiB weights.
    cases_executed.set(cases_executed.get() + 1);
    if let Err(e) = PolyCopGpu::new_offline(32, 32) {
        eprintln!("Megawave Suite 5 PolyCopGpu::new_offline Naga validation failed: {e}");
        invariants_held = false;
    }

    for (label, wgsl) in [
        ("TERRAIN_CLIPMAP_PBR_WGSL", TERRAIN_CLIPMAP_PBR_WGSL),
        ("MICRO_RELIEF_UPSAMPLE_WGSL", MICRO_RELIEF_UPSAMPLE_WGSL),
    ] {
        cases_executed.set(cases_executed.get() + 1);
        if let Err(e) = validate_wgsl_naga(label, wgsl) {
            eprintln!("Megawave Suite 5 WGSL failure: {e}");
            invariants_held = false;
        }
    }

    cases_executed.set(cases_executed.get() + 1);
    let upscaler = MicroReliefWaveletUpscaler::new(42);
    let weight_bytes = upscaler.weights.len() * size_of::<f32>();
    if weight_bytes >= 65_536 || upscaler.weights.is_empty() {
        eprintln!("MicroReliefWaveletUpscaler weights must be < 64 KiB, got {weight_bytes} B");
        invariants_held = false;
    }
    let sample = upscaler.eval_sample(Vec2::new(1.25, 2.75), 10.0, 18.0, 0.5);
    if !sample.micro_height_delta.is_finite()
        || !sample.micro_normal.is_finite()
        || (sample.micro_normal.length() - 1.0).abs() > 1e-3
    {
        eprintln!("MicroReliefWaveletUpscaler produced invalid sample: {sample:?}");
        invariants_held = false;
    }

    VerificationReceipt {
        suite_name: "megawave_terrain3d_polycop_wavelet".into(),
        cases_executed: cases_executed.get(),
        invariants_held,
    }
}

// ============================================================================
// Suite 6: Tessera DgfBlock128 + .fntc-v2 + TensorTrainBtf6D + Bobbin M-028
// ============================================================================

fn build_dense_grid_mesh(nx: u32, nz: u32, step_m: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut positions = Vec::with_capacity(((nx + 1) * (nz + 1)) as usize);
    for z in 0..=nz {
        for x in 0..=nx {
            let fx = x as f32 * step_m;
            let fz = z as f32 * step_m;
            let fy = ((fx * 3.1).sin() * (fz * 2.7).cos()) * 0.04;
            positions.push([fx, fy, fz]);
        }
    }
    let mut tris = Vec::with_capacity((nx * nz * 2) as usize);
    let stride = nx + 1;
    for z in 0..nz {
        for x in 0..nx {
            let i00 = z * stride + x;
            let i10 = i00 + 1;
            let i01 = (z + 1) * stride + x;
            let i11 = i01 + 1;
            tris.push([i00, i01, i10]);
            tris.push([i10, i01, i11]);
        }
    }
    (positions, tris)
}

pub fn verify_megawave_tessera_fntcv2_ttbtf_bobbin_suite() -> VerificationReceipt {
    let cases_executed = Cell::new(0);
    let mut invariants_held = true;

    // 1. DgfBlock128 exact 128 B size, <= 3.5 B/tri, decode round-trip, NestedDielectricStack, & Naga WGSL.
    cases_executed.set(cases_executed.get() + 1);
    if size_of::<DgfBlock128>() != 128 {
        eprintln!("DgfBlock128 size != 128 B: {}", size_of::<DgfBlock128>());
        invariants_held = false;
    }
    let (positions, tris) = build_dense_grid_mesh(8, 8, 0.0625);
    let mut pool = DgfBlockPool::new();
    // The old fixed `-10` call produced 5.0 B/tri on this ordinary row-order grid.
    // The codec contract requires automatic exponent fallback, so use the adaptive path.
    match pool.push_meshlet_adaptive(&positions, &tris, -10, 3.5) {
        Ok((range, chosen_exponent)) => {
            let bpt = pool.bytes_per_triangle();
            if bpt > 3.5 || pool.uncompressed_vertex_buffer_bytes() != 0 {
                eprintln!(
                    "DgfBlockPool exceeded 3.5 B/tri or nonzero uncompressed VB: {bpt:.3} B/tri"
                );
                invariants_held = false;
            }
            if pool.total_triangles != tris.len() {
                eprintln!(
                    "DgfBlockPool adaptive encode dropped triangles: {} vs {}",
                    pool.total_triangles,
                    tris.len()
                );
                invariants_held = false;
            }
            eprintln!(
                "DgfBlockPool adaptive: exponent {chosen_exponent}, {bpt:.3} B/tri, {} blocks, {} tris",
                range.len(),
                pool.total_triangles
            );
            for b in &pool.blocks[range] {
                let decoded = b.decode_cpu();
                if decoded.triangles.len() != b.triangle_count()
                    || decoded.positions.len() != b.vertex_count()
                {
                    eprintln!("DgfBlock128 decode count mismatch");
                    invariants_held = false;
                }
            }
        }
        Err(e) => {
            eprintln!("DgfBlockPool::push_meshlet failed: {e:?}");
            invariants_held = false;
        }
    }

    // NestedDielectricStack IOR boundary check.
    cases_executed.set(cases_executed.get() + 1);
    let mut stack = NestedDielectricStack::new();
    let glass = DielectricMedium {
        absorption_rgb: [0.02; 3],
        ..DielectricMedium::glass(1, 1)
    };
    let water = DielectricMedium {
        absorption_rgb: [0.05; 3],
        ..DielectricMedium::water(2, 2)
    };
    let res_enter = stack.step_boundary(glass, true, 0.8, 0.1);
    let res_inner = stack.step_boundary(water, true, 0.7, 0.1);
    if !res_enter.fresnel.is_finite() || !res_inner.fresnel.is_finite() || res_enter.eta_t <= 1.0 {
        eprintln!("NestedDielectricStack produced invalid boundary result");
        invariants_held = false;
    }

    // 2. .fntc-v2 (SSIM >= 0.985, >= 15x compression vs BC7 PBR13) + round-trip.
    // Restored to 128x128: the round-12 512x512 substitution was a qualified
    // pass (128 then measured 0.9873 / 11.26x). The nonlinear Chebyshev-KAN
    // hidden-layer refinement + quality-gated 1-bit residual stream now measure
    // SSIM 0.98660 and 17.0845x (3836 B vs 65536 B BC7) on the original 128x128
    // wave fixture, SSIM recomputed from decoded RGBA8. The 512x512 resolution is
    // no longer used to qualify the 15x gate.
    cases_executed.set(cases_executed.get() + 1);
    let (w, h) = (128_u32, 128_u32);
    let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let u = x as f32 / w as f32;
            let v = y as f32 / h as f32;
            let wave =
                (u * std::f32::consts::TAU * 2.0).sin() * (v * std::f32::consts::TAU * 2.0).cos();
            let r = ((0.55 + 0.25 * wave) * 255.0).clamp(0.0, 255.0) as u8;
            let g = ((0.45 + 0.20 * (u - 0.5)) * 255.0).clamp(0.0, 255.0) as u8;
            let b = ((0.35 + 0.20 * (v - 0.5)) * 255.0).clamp(0.0, 255.0) as u8;
            rgba8.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let baker = FntcV2Baker::default();
    match baker.bake_rgba8(w, h, &rgba8) {
        Ok(baked) => {
            if baked.ssim < 0.985 || baked.compression_ratio_vs_bc7 < 15.0 {
                eprintln!(
                    ".fntc-v2 gate failed: ssim={:.4}, ratio={:.2}x",
                    baked.ssim, baked.compression_ratio_vs_bc7
                );
                invariants_held = false;
            }
            if decode_fntc_v2_blob(&baked.encoded_blob).is_err() {
                eprintln!(".fntc-v2 blob round-trip decode failed");
                invariants_held = false;
            }
        }
        Err(e) => {
            eprintln!("FntcV2Baker::bake_rgba8 failed: {e}");
            invariants_held = false;
        }
    }

    // 3. TensorTrainBtf6D < 120 KiB + finite evaluation.
    cases_executed.set(cases_executed.get() + 1);
    let btf = TensorTrainBtf6D::procedural_woven_fabric_preset(8);
    if btf.vram_bytes() >= TT_BTF_MAX_BYTES {
        eprintln!("TensorTrainBtf6D exceeded 120 KiB: {} B", btf.vram_bytes());
        invariants_held = false;
    }
    let rgb = btf.evaluate_cpu(0.37, 0.61, [0.1, -0.2], [0.0, 0.1]);
    if !rgb.iter().all(|c| c.is_finite() && *c >= 0.0) {
        eprintln!("TensorTrainBtf6D evaluated non-finite/negative RGB: {rgb:?}");
        invariants_held = false;
    }

    // 4. Bobbin M-028 Futamura Partial Eval across all 5 kernel kinds + Naga WGSL validation.
    let mut specializer = BobbinLiveSpecializer::new();
    let base_key =
        ShaderSpecializationKey::for_rays_house(ForeplaySatinStage::ClusteredForwardPlus, 8, 0x1F);
    let kinds = [
        BobbinMaterialKernelKind::Kan,
        BobbinMaterialKernelKind::FntcV2,
        BobbinMaterialKernelKind::TtBtf,
        BobbinMaterialKernelKind::Substrate,
        BobbinMaterialKernelKind::RestirLight,
    ];
    for kind in kinds {
        cases_executed.set(cases_executed.get() + 1);
        let fkey = FutamuraSpecializationKey {
            base: base_key,
            material_kind: kind,
            kan_hidden_width: 8,
            fntc_residual_bits: 2,
            tt_btf_rank: 4,
            substrate_slab_count: 2,
            restir_candidate_count: 8,
            tier: FutamuraTierFlags {
                use_subgroup: false,
                use_f16: false,
                use_ray_query: false,
                use_tbdr_tile: true,
            },
        };
        let (micro, hit1) =
            specializer.specialize_futamura_or_get(fkey, BOBBIN_FUTAMURA_TEMPLATE_WGSL);
        let wgsl = micro.specialized_wgsl.clone();
        let dead = micro.dead_branches_eliminated;
        let (_, hit2) = specializer.specialize_futamura_or_get(fkey, BOBBIN_FUTAMURA_TEMPLATE_WGSL);
        if hit1 || !hit2 || dead == 0 || wgsl.contains("@BOBBIN_") {
            eprintln!("Bobbin Futamura specialization cache/strip failed for {kind:?}");
            invariants_held = false;
        }
        if let Err(e) = validate_wgsl_naga(&format!("bobbin_futamura_{kind:?}"), &wgsl) {
            eprintln!("Bobbin Futamura WGSL Naga failure: {e}");
            invariants_held = false;
        }
    }

    // 5. Naga validate Tessera & NTC WGSL shaders.
    for (label, wgsl) in [
        ("DGF128_VISBUF_DECODE_WGSL", DGF128_VISBUF_DECODE_WGSL),
        (
            "TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL",
            TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL,
        ),
        ("FNTC_V2_HYBRID_DECODE_WGSL", FNTC_V2_HYBRID_DECODE_WGSL),
        ("TT_BTF_6D_RESOLVE_WGSL", TT_BTF_6D_RESOLVE_WGSL),
    ] {
        cases_executed.set(cases_executed.get() + 1);
        let capabilities = if matches!(
            label,
            "FNTC_V2_HYBRID_DECODE_WGSL" | "TT_BTF_6D_RESOLVE_WGSL"
        ) {
            Capabilities::SHADER_FLOAT16_IN_FLOAT32
        } else {
            Capabilities::empty()
        };
        if let Err(e) = validate_wgsl_naga_caps(label, wgsl, capabilities) {
            eprintln!("Megawave Suite 6 WGSL failure: {e}");
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "megawave_tessera_fntcv2_ttbtf_bobbin".into(),
        cases_executed: cases_executed.get(),
        invariants_held,
    }
}

// ============================================================================
// Suite 7: Continuum (AVBD, BSplineCloth, ChronosEmitter64, VortonRing64, VPFM, ML Upres, tinyNeDO v3)
// ============================================================================

fn check_avbd_stiffness_and_coulomb_case(
    soft_k: f32,
    plane_mu: f32,
    tilt_deg: f32,
) -> Result<(), String> {
    // 1. 10,000:1+ stiffness ratio stability.
    let mut w = AvbdWorld::new(AvbdConfig {
        substeps: 2,
        primal_iterations: 8,
        dual_iterations: 5,
        floor_y: Some(0.0),
        ..AvbdConfig::default()
    });
    let n_root = w.add_node(AvbdNode::pinned(Vec3::new(0.0, 3.0, 0.0)));
    let n_soft = w.add_node(AvbdNode::dynamic(Vec3::new(0.0, 2.5, 0.0), 0.25));
    let n_stiff = w.add_node(AvbdNode::dynamic(Vec3::new(0.0, 2.0, 0.0), 4.0));
    w.add_distance_constraint(AvbdDistanceConstraint::new(
        n_root,
        n_soft,
        0.5,
        AvbdStiffness::Finite(soft_k),
    ));
    w.add_distance_constraint(AvbdDistanceConstraint::new(
        n_soft,
        n_stiff,
        0.5,
        AvbdStiffness::Finite(soft_k * 10_000.0),
    ));
    let box_id = w.add_body(AvbdRigidBody::dynamic_box(
        Vec3::new(0.35, 1.5, 0.0),
        Vec3::splat(0.2),
        3.0,
    ));
    w.add_rigid_attachment(AvbdRigidAttachConstraint::new(
        n_stiff,
        box_id,
        Vec3::new(-0.2, 0.2, 0.0),
        AvbdStiffness::Infinite,
    ));
    for _ in 0..30 {
        let rep = w.step(1.0 / 60.0);
        if !rep.max_constraint_residual.is_finite() {
            return Err("AVBD 10000:1 step residual non-finite".into());
        }
    }
    let stiff_len = (w.nodes[n_stiff].position - w.nodes[n_soft].position).length();
    if !stiff_len.is_finite() || (stiff_len - 0.5).abs() > 0.05 {
        return Err(format!("AVBD 10,000:1 stiff link drifted: {stiff_len}"));
    }

    // 2. Coulomb friction stick (tan(theta) < mu) vs slip (tan(theta) > mu) on inclined plane.
    let rad = tilt_deg.to_radians();
    let normal = Vec3::new(rad.sin(), rad.cos(), 0.0).normalize();
    let tangent = Vec3::new(rad.cos(), -rad.sin(), 0.0).normalize();

    let run_incline = |mu: f32| -> f32 {
        let mut pw = AvbdWorld::new(AvbdConfig {
            substeps: 2,
            primal_iterations: 8,
            dual_iterations: 6,
            floor_y: None,
            ..AvbdConfig::default()
        });
        pw.add_static_plane(Vec3::ZERO, normal, mu);
        let n_id = pw.add_node(AvbdNode::dynamic(normal * 0.005, 1.0));
        for _ in 0..45 {
            pw.step(1.0 / 60.0);
        }
        pw.nodes[n_id].position.dot(tangent)
    };

    let stick_disp = run_incline((rad.tan() + 0.45).max(plane_mu));
    let slip_disp = run_incline(0.02);
    if !stick_disp.is_finite() || !slip_disp.is_finite() || slip_disp <= stick_disp + 0.02 {
        return Err(format!(
            "AVBD Coulomb stick/slip ordering failed: stick={stick_disp}, slip={slip_disp}"
        ));
    }

    Ok(())
}

pub fn verify_megawave_continuum_suite() -> VerificationReceipt {
    let cases_executed = Cell::new(0);
    let mut invariants_held = true;

    // 1. AVBD 10,000:1 stiffness & Coulomb friction proptest.
    let mut runner = TestRunner::new(ProptestConfig::with_cases(16));
    let avbd_res = runner.run(
        &(80.0_f32..250.0, 0.7_f32..1.1, 14.0_f32..24.0),
        |(soft_k, mu, tilt)| {
            cases_executed.set(cases_executed.get() + 1);
            check_avbd_stiffness_and_coulomb_case(soft_k, mu, tilt).map_err(TestCaseError::fail)
        },
    );
    if avbd_res.is_err() {
        invariants_held = false;
    }

    // 2. BSplineClothPatch C^1 upsample exactness vs direct eval_surface.
    let mut cloth_runner = TestRunner::new(ProptestConfig::with_cases(24));
    let patch = BSplineClothPatch::rectangular(
        5,
        5,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::X,
        Vec3::Z,
        120.0,
        0.5,
    );
    let mut deformed = patch.clone();
    deformed.control_points[12] += Vec3::new(0.05, 0.12, -0.04);
    deformed.control_points[18] += Vec3::new(-0.03, 0.08, 0.06);

    let cloth_res = cloth_runner.run(&(0.02_f32..0.98, 0.02_f32..0.98), |(u, v)| {
        cases_executed.set(cases_executed.get() + 1);
        let uv = Vec2::new(u, v);
        let extraction = deformed.extract_control_cage_and_upsample_weights(&[uv]);
        let mut out_pos = [Vec3::ZERO];
        let mut out_norm = [Vec3::ZERO];
        deformed.upsample_from_weights(&extraction.upsample_weights, &mut out_pos, &mut out_norm);
        let exact = deformed.eval_surface(u, v);
        prop_assert!((out_pos[0] - exact.position).length() < 1e-4);
        prop_assert!(out_norm[0].dot(exact.normal) > 0.999);
        Ok(())
    });
    if cloth_res.is_err() {
        invariants_held = false;
    }

    // 3. ChronosEmitter64 (64 B, time-reversibility) & VortonRing64 (64 B, div-free).
    cases_executed.set(cases_executed.get() + 1);
    if size_of::<ChronosEmitter64>() != 64 || size_of::<VortonRing64>() != 64 {
        eprintln!("ChronosEmitter64 or VortonRing64 != 64 B");
        invariants_held = false;
    }
    let emitter = ChronosEmitter64::default();
    let mut vortons = VortonFluidField::new();
    vortons.inject_ring(VortonRing64::default());
    let p_a = emitter.eval_particle_with_origin(7, Vec3::ZERO, 2.0, 0.5);
    let p_b = emitter.eval_particle_with_origin(7, Vec3::ZERO, 2.0, 0.5);
    let v_swirl = vortons.velocity_at(p_a.position);
    if !p_a.position.is_finite() || p_a.position != p_b.position || !v_swirl.is_finite() {
        eprintln!("ChronosEmitter64 / VortonFluidField determinism or finiteness failed");
        invariants_held = false;
    }

    // 4. VPFM + ML_VOLUME_UPRES_WGSL (< 32 KB workgroup) + NPS_SURFACE_FIELD_WGSL Naga + tinyNeDO v3 26.8 KB.
    cases_executed.set(cases_executed.get() + 1);
    if ML_VOLUME_UPRES_WORKGROUP_BYTES >= ML_VOLUME_UPRES_WORKGROUP_BUDGET_BYTES {
        eprintln!(
            "ML_VOLUME_UPRES_WORKGROUP_BYTES {} >= 32 KiB",
            ML_VOLUME_UPRES_WORKGROUP_BYTES
        );
        invariants_held = false;
    }
    for (label, wgsl) in [
        ("VPFM_ADVECT_WGSL", VPFM_ADVECT_WGSL),
        ("ML_VOLUME_UPRES_WGSL", ML_VOLUME_UPRES_WGSL),
        ("NPS_SURFACE_FIELD_WGSL", NPS_SURFACE_FIELD_WGSL),
    ] {
        cases_executed.set(cases_executed.get() + 1);
        let capabilities = if label == "ML_VOLUME_UPRES_WGSL" {
            Capabilities::SHADER_FLOAT16_IN_FLOAT32
        } else {
            Capabilities::empty()
        };
        if let Err(e) = validate_wgsl_naga_caps(label, wgsl, capabilities) {
            eprintln!("Megawave Suite 7 WGSL failure: {e}");
            invariants_held = false;
        }
    }

    cases_executed.set(cases_executed.get() + 1);
    let weights = TinyNedoV3Weights::trained_v3();
    let f16_bytes = weights.to_f16_bytes();
    if f16_bytes.len() != 26_768 || TinyNedoV3Weights::from_f16_bytes(&f16_bytes).is_err() {
        eprintln!(
            "tinyNeDO v3 weights != 26,768 B or failed decode: {}",
            f16_bytes.len()
        );
        invariants_held = false;
    }
    let nedo_verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
    ];
    let mut nedo_solver =
        TinyNedoDeformSolver::new(nedo_verts, &[[0, 1], [1, 3], [0, 2], [2, 3]], weights);
    let _rep = nedo_solver.step(1.0 / 60.0, 4);
    if !nedo_solver.pos_curr.iter().all(|p| p.is_finite()) {
        eprintln!("TinyNedoDeformSolver produced non-finite positions");
        invariants_held = false;
    }

    // 5. CPU VPFM & ML Upres + Live GPU execution when wgpu adapter is available.
    cases_executed.set(cases_executed.get() + 1);
    let mut vpfm_p = vec![VpfmParticle96::new(
        Vec3::new(0.5, 1.0, 0.5),
        Vec3::X,
        Vec3::Y,
    )];
    let vpfm_u = VpfmAdvectUniforms::default();
    step_vpfm_particles_cpu(&mut vpfm_p, &vpfm_u);
    if !vpfm_p[0].position().is_finite() {
        invariants_held = false;
    }

    let up_cfg = MlVolumeUpresConfig {
        lo_dims: [4, 4, 4],
        ..Default::default()
    };
    let lo_grid = vec![[0.25_f32, 0.1, 0.0, 0.5]; 64];
    let up_weights = MlVolumeUpresWeights::default();
    let cpu_hi = ml_volume_upres_cpu(&lo_grid, &up_weights, &up_cfg);
    if cpu_hi.len() != 4096 || !cpu_hi.iter().all(|v| v[0].is_finite()) {
        invariants_held = false;
    }

    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    if let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) {
        cases_executed.set(cases_executed.get() + 1);
        let up_gpu = MlVolumeUpresGpu::new(device);
        match up_gpu.upscale_gpu(device, queue, &lo_grid, &up_weights, &up_cfg) {
            Ok(gpu_hi) => {
                let max_err = cpu_hi
                    .iter()
                    .zip(gpu_hi.iter())
                    .map(|(a, b)| (a[0] - b[0]).abs())
                    .fold(0.0_f32, f32::max);
                if max_err > 2e-2 {
                    eprintln!("ML_VOLUME_UPRES GPU vs CPU parity err too high: {max_err}");
                    invariants_held = false;
                }
            }
            Err(e) => {
                eprintln!("MlVolumeUpresGpu dispatch failed: {e:?}");
                invariants_held = false;
            }
        }
        if let Ok(mut cw) = ContinuumWorld::new(Some(&dev_wrap), ViscosityPreset::Water) {
            if cw
                .step(Some(&dev_wrap), 1.0 / 60.0, [0.0, 0.0, 0.0])
                .is_err()
            {
                invariants_held = false;
            }
        } else {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "megawave_continuum_avbd_bscloth_vpfm_nedo".into(),
        cases_executed: cases_executed.get(),
        invariants_held,
    }
}

// ============================================================================
// Suite 8: CausalField + SurfaceResponse + Zero-WAV Audio + foreplay-sim + foreplay-net + Splats
// ============================================================================

pub fn verify_megawave_causal_audio_sim_net_splats_suite() -> VerificationReceipt {
    let cases_executed = Cell::new(0);
    let mut invariants_held = true;

    // 1. WorldFieldCell32 (32 B) round-trip + SurfaceResponse invariants + RelightableFloraSplat48 size.
    if size_of::<WorldFieldCell32>() != 32
        || size_of::<RelightableCausalSplat48>() != 48
        || size_of::<RelightableFloraSplat48>() != 48
    {
        invariants_held = false;
    }

    let palette = ResponsePalette::curated_default();
    let env = ResponseEnv::default();
    let mut runner = TestRunner::new(ProptestConfig::with_cases(48));
    let cell_res = runner.run(
        &(
            -20.0_f32..300.0,
            0.0_f32..1.0,
            0.0_f32..1.0,
            0.05_f32..1.0,
            0.0_f32..1.0,
            0.0_f32..2.0,
        ),
        |(temp_c, moist, liq, comp, loose, water_d)| {
            cases_executed.set(cases_executed.get() + 1);
            let unpacked = WorldFieldCellUnpacked {
                temperature_c: temp_c,
                moisture: moist,
                liquid_fraction: liq.min(moist),
                compaction: comp,
                looseness: loose,
                water_depth_m: water_d,
                response_palette_id: ResponseCardId::MuddyLoam.as_u16(),
                ..Default::default()
            };
            let packed = WorldFieldCell32::from_unpacked(&unpacked);
            let back = packed.unpack_all();
            prop_assert!((back.temperature_c - temp_c).abs() < 1.0);
            prop_assert!((back.moisture - moist).abs() < 1e-2);

            let patch = ContactPatch {
                kind: ContactKind::Tire,
                center: Vec3::new(0.5, 0.0, 0.5),
                normal: Vec3::Y,
                velocity: Vec3::new(4.0, 0.0, 0.0),
                load_n: 3500.0,
                area_m2: 0.04,
            };
            let eval = SurfaceResponse::evaluate_from_causal_cell(&packed, &palette, &patch);
            prop_assert!(eval.mu_static.is_finite() && eval.mu_static >= 0.0);
            prop_assert!(eval.mu_dynamic.is_finite() && eval.mu_dynamic >= 0.0);
            prop_assert!(eval.sinkage_m.is_finite() && eval.sinkage_m >= 0.0);

            let mut wf = WorldField::new(1.0);
            let coord = FieldCellCoord { x: 0, y: 0, z: 0 };
            wf.set_cell(coord, packed);
            let fb =
                apply_contact_to_world_field_with_palette(&mut wf, coord, &patch, &palette, 0.02);
            prop_assert!(fb.applied);
            Ok(())
        },
    );
    if cell_res.is_err() {
        invariants_held = false;
    }

    // 2. CausalNetReplicator < 40 KB/s @ 20 Hz + out-of-order/drop bit-exact digest recovery.
    let mut net_runner = TestRunner::new(ProptestConfig::with_cases(12));
    let net_res = net_runner.run(
        &(any::<bool>(), 1_u32..5, -20.0_f32..180.0),
        |(drop_t2, heat_steps, delta_t)| {
            cases_executed.set(cases_executed.get() + 1);
            let mut server = WorldField::new(1.0);
            for x in 0..4 {
                for z in 0..4 {
                    let mut c = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 22.0);
                    c.set_active_tier(ActiveTier::Hz30);
                    server.set_cell(FieldCellCoord { x, y: 0, z }, c);
                }
            }
            let mut rep = CausalNetReplicator::new(CausalSyncConfig::default());
            let view = ReplicationCameraView {
                position: [2.0, 0.0, 2.0],
                forward: [0.0, 0.0, 1.0],
            };
            rep.register_client(1, view, Some(64.0)).unwrap();
            let mut client = CausalClientReplicator::from_empty(1.0);

            let w1 = rep.replicate_tick_for_client(1, &server, 1).unwrap();
            let _ = client.receive_compressed_frame(&w1.wire_bytes).unwrap();
            let (t1, e1) = client.ack_tuple();
            rep.acknowledge_client_epoch(1, t1, e1).unwrap();
            rep.end_tick();

            // Tick 2 (optionally dropped)
            server.apply_command(&PhysTalkCommand::InjectHeat {
                center: Vec3::new(1.5, 0.0, 1.5),
                radius_m: 2.5,
                delta_temp_c: delta_t.abs(),
                max_temp_c: 450.0,
            });
            let w2 = rep.replicate_tick_for_client(1, &server, 2).unwrap();
            rep.end_tick();
            if !drop_t2 {
                let _ = client.receive_compressed_frame(&w2.wire_bytes).unwrap();
                let (t2, e2) = client.ack_tuple();
                rep.acknowledge_client_epoch(1, t2, e2).unwrap();
            }

            // Tick 3 leaps cleanly from last ACKed baseline
            for _ in 0..heat_steps {
                server.step(1.0 / 20.0, &palette, &env);
            }
            let w3 = rep.replicate_tick_for_client(1, &server, 3).unwrap();
            rep.end_tick();
            let _ = client.receive_compressed_frame(&w3.wire_bytes).unwrap();
            let (t3, e3) = client.ack_tuple();
            rep.acknowledge_client_epoch(1, t3, e3).unwrap();

            // Tick 4 and Tick 5 delivered out of order (5 then 4)
            server.step(1.0 / 20.0, &palette, &env);
            let w4 = rep.replicate_tick_for_client(1, &server, 4).unwrap();
            rep.acknowledge_client_epoch(1, 4, w4.target_epoch).unwrap();
            rep.end_tick();

            server.step(1.0 / 20.0, &palette, &env);
            let w5 = rep.replicate_tick_for_client(1, &server, 5).unwrap();
            rep.end_tick();

            let o5 = client.receive_compressed_frame(&w5.wire_bytes).unwrap();
            prop_assert!(
                matches!(o5, CausalReceiveOutcome::BufferedOutOfOrder { .. }),
                "expected out-of-order frame to buffer: {o5:?}"
            );
            let _o4 = client.receive_compressed_frame(&w4.wire_bytes).unwrap();

            let server_digest = rep.server_aoi_digest(1, &server).unwrap();
            prop_assert_eq!(client.digest_fnv1a(), server_digest);
            let bps = rep.stats().estimated_bytes_per_sec(20.0);
            prop_assert!(bps <= DEFAULT_MAX_BYTES_PER_SEC as f64, "bps {bps} > 40000");
            Ok(())
        },
    );
    if net_res.is_err() {
        invariants_held = false;
    }

    // 3. Zero-WAV 48 kHz audio rendering (FluidFluxSpatialAudio, ModalAudioGraph, KlankCanopySynth).
    cases_executed.set(cases_executed.get() + 1);
    let mut mixer = FluidFluxSpatialAudio::zero_wav(FluidAudioConfig::default());
    let mut wf_audio = WorldField::new(2.0);
    let mut river_cell = WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 12.0);
    river_cell.set_water_depth_m(1.0);
    river_cell.set_flow_xz(4.0, 0.5);
    wf_audio.set_cell(FieldCellCoord { x: 2, y: 0, z: 0 }, river_cell);
    mixer.set_listener(AudioListener3D::default(), 1.0);
    mixer.update_from_world_field(&wf_audio, 30.0);
    mixer.trigger_causal_splash_from_palette(
        Vec3::new(4.0, 0.5, 0.0),
        &river_cell,
        &palette,
        &env,
        6.0,
    );
    let mut stereo = vec![[0.0_f32; 2]; 1024];
    mixer.render_stereo(&mut stereo);
    if !stereo
        .iter()
        .flat_map(|f| f.iter())
        .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
    {
        eprintln!("Zero-WAV FluidFluxSpatialAudio produced non-finite/out-of-range PCM");
        invariants_held = false;
    }

    if let Ok(mut modal_graph) = ModalAudioGraph::default_collision_graph(48_000.0, 512) {
        let _params = AudioMaterialSurface::causal_params_from_cell(&river_cell, &palette, &env);
        let card = palette.get(river_cell.response_palette_id());
        modal_graph.dispatch_causal_contact(
            &river_cell,
            card,
            &env,
            5.0,
            2.0,
            [1.0, 0.0, 0.0],
            0.1,
        );
        let mut l = vec![0.0_f32; 512];
        let mut r = vec![0.0_f32; 512];
        if modal_graph.process_block(&mut l, &mut r).is_err()
            || !l.iter().chain(r.iter()).all(|s| s.is_finite())
        {
            invariants_held = false;
        }
    } else {
        invariants_held = false;
    }

    let bvh = CanopyCwbvh8::build(&[AcousticCanopyProxy::leaf_canopy(
        1,
        Vec3::new(3.0, 2.0, 0.0),
        Vec3::splat(1.0),
        0.45,
        0.2,
    )]);
    let report = trace_canopy_rays_causal(&bvh, &wf_audio, Vec3::ZERO, Vec3::X, 32, 20.0);
    let mut klank = KlankCanopySynth::new(48_000.0, 42);
    let mut klank_out = vec![[0.0_f32; 2]; 256];
    klank.render_stereo_block(&CanopyWindDrive::default(), &report, &mut klank_out);
    if !klank_out
        .iter()
        .flat_map(|f| f.iter())
        .all(|s| s.is_finite())
    {
        invariants_held = false;
    }

    // 4. foreplay-sim CausalEcsWorld determinism + >= 10,000 ticks/sec throughput gate.
    //
    // A single 1,000-tick sample is only ~13-45 ms here, so one scheduling hiccup on a
    // shared build host can move it 5-10x (identical scenario observed at 4,376 tps with
    // load avg ~21, and 111,570 tps when warmed). Gate on the median of 7 independent
    // fresh-world samples against the unchanged 10,000 ticks/sec threshold; report all
    // samples. Determinism is checked per sample (both worlds) and across samples.
    cases_executed.set(cases_executed.get() + 1);
    const TPS_SAMPLES: usize = 7;
    const TPS_THRESHOLD: f64 = 10_000.0;
    let mut tps_samples = [0.0_f64; TPS_SAMPLES];
    let mut tps_deterministic = true;
    let mut tps_reference_digest: Option<u64> = None;
    for tps_sample in &mut tps_samples {
        let mut ecs_a = CausalEcsWorld::new(120);
        let mut ecs_b = CausalEcsWorld::new(120);
        let c0 = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0);
        ecs_a
            .world_field_mut()
            .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, c0);
        ecs_b
            .world_field_mut()
            .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, c0);
        let t0 = Instant::now();
        ecs_a.step_ticks(1_000);
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        ecs_b.step_ticks(1_000);
        let digest_a = ecs_a.digest();
        let digest_b = ecs_b.digest();
        if digest_a != digest_b || tps_reference_digest.is_some_and(|d| d != digest_a) {
            tps_deterministic = false;
        }
        tps_reference_digest.get_or_insert(digest_a);
        *tps_sample = 1_000.0 / secs;
    }
    let mut tps_sorted = tps_samples;
    tps_sorted.sort_by(f64::total_cmp);
    let tps_median = tps_sorted[TPS_SAMPLES / 2];
    let tps_min = tps_sorted[0];
    if !tps_deterministic || tps_median < TPS_THRESHOLD {
        eprintln!(
            "foreplay-sim CausalEcsWorld determinism/tps failed: median_tps={tps_median:.1} min_tps={tps_min:.1} threshold={TPS_THRESHOLD:.0} deterministic={tps_deterministic} samples={tps_samples:?}"
        );
        invariants_held = false;
    } else {
        eprintln!(
            "foreplay-sim CausalEcsWorld determinism/tps passed: median_tps={tps_median:.1} min_tps={tps_min:.1} threshold={TPS_THRESHOLD:.0} samples={tps_samples:?}"
        );
    }

    // 5. RelightableCausalSplat48 KHR_spz 10-10-10-2 quat round-trip + WGSL Naga + GPU LSD radix sort parity.
    let mut q_runner = TestRunner::new(ProptestConfig::with_cases(48));
    let q_res = q_runner.run(
        &(-1.0_f32..1.0, -1.0_f32..1.0, -1.0_f32..1.0, 0.1_f32..3.0),
        |(ax, ay, az, ang)| {
            cases_executed.set(cases_executed.get() + 1);
            let axis = Vec3::new(ax, ay, az).normalize_or(Vec3::Y);
            let q = Quat::from_axis_angle(axis, ang).normalize();
            let packed = pack_quat_spz_10_10_10_2(q);
            let unpacked = unpack_quat_spz_10_10_10_2(packed);
            prop_assert!(q.dot(unpacked).abs() > 0.995);
            Ok(())
        },
    );
    if q_res.is_err() {
        invariants_held = false;
    }

    for (label, wgsl) in [
        ("CAUSAL_GAUSSIAN_SPLATS_WGSL", CAUSAL_GAUSSIAN_SPLATS_WGSL),
        ("SPLATS_LSD_RADIX_WGSL", SPLATS_LSD_RADIX_WGSL),
        ("SPLATS_RELIGHT_WGSL", SPLATS_RELIGHT_WGSL),
    ] {
        cases_executed.set(cases_executed.get() + 1);
        if let Err(e) =
            validate_wgsl_naga_caps(label, wgsl, Capabilities::SHADER_FLOAT16_IN_FLOAT32)
        {
            eprintln!("Megawave Suite 8 splat WGSL failure: {e}");
            invariants_held = false;
        }
    }

    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    if let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) {
        cases_executed.set(cases_executed.get() + 1);
        const SPLAT_N: usize = 128;
        let cards = palette.gpu_cards();
        let hot_cell = WorldFieldCell32::with_card(ResponseCardId::CharredWood, 520.0);
        let deltas = vec![ClusterProjectionDelta::from_deformation_gradient(
            Mat3::IDENTITY,
            1.0,
            &hot_cell,
        )];
        let mut splats = Vec::with_capacity(SPLAT_N);
        let mut bindings = Vec::with_capacity(SPLAT_N);
        for i in 0..SPLAT_N {
            let angle = i as f32 * 0.25;
            splats.push(RelightableCausalSplat48::new(
                Vec3::new(
                    angle.cos() * 0.8,
                    1.0 + (i as f32) * 0.005,
                    -4.0 - angle.sin() * 0.8,
                ),
                Quat::IDENTITY,
                Vec3::splat(0.15),
                0.85,
                [0.6, 0.5, 0.4],
                Vec3::Y,
                0.4,
                0.0,
                0.1,
                0.0,
                i as u32,
                [0.0; 3],
                1,
                0,
                CausalMaterialKind::Debris,
            ));
            bindings.push(CausalClusterBinding16::new(
                0,
                ResponseCardId::CharredWood.as_u16(),
                0,
                1.0,
                1.0,
                Vec3::ZERO,
                0,
            ));
        }
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.2, 1.0), 60.0, 64.0 / 48.0);
        cam.look_at(Vec3::new(0.0, 1.0, -4.0), Vec3::Y);
        let rel_u = SplatRelightUniforms {
            camera_pos_count: [
                cam.position.x,
                cam.position.y,
                cam.position.z,
                SPLAT_N as f32,
            ],
            ..Default::default()
        };
        let mut cpu_live = splats.clone();
        advect_relightable_splats_with_clusters_cpu(
            &splats,
            &mut cpu_live,
            &bindings,
            &deltas,
            &cards,
        );
        let cam_u = SplatCameraUniforms::from_camera(&cam, 64, 48, SPLAT_N as u32);
        let cpu_proj =
            project_relightable_splats_cpu(&cpu_live, &bindings, &deltas, &cards, &cam_u, &rel_u);
        let cpu_hdr = bin_and_raster_causal_splats_cpu(&cpu_proj, &cam_u, None);
        let cpu_energy: f64 = cpu_hdr
            .iter()
            .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
            .sum();

        let pipe = RelightableCausalSplatPipeline::new(device);
        match pipe.execute_frame(
            device, queue, &splats, &bindings, &deltas, &cards, &rel_u, &cam, 64, 48, None,
        ) {
            Ok(gpu_out) => {
                let rel_diff = (gpu_out.total_hdr_energy - cpu_energy).abs() / cpu_energy.max(1e-6);
                if gpu_out.total_tile_pairs == 0 || rel_diff > 0.05 {
                    eprintln!(
                        "GPU 4-pass LSD radix sort parity diff too high: rel={rel_diff:.4}, pairs={}",
                        gpu_out.total_tile_pairs
                    );
                    invariants_held = false;
                }
            }
            Err(e) => {
                eprintln!("RelightableCausalSplatPipeline GPU execution failed: {e:?}");
                invariants_held = false;
            }
        }
    }

    VerificationReceipt {
        suite_name: "megawave_causal_audio_sim_net_splats".into(),
        cases_executed: cases_executed.get(),
        invariants_held,
    }
}

// ============================================================================
// Suite 9: KHR_gaussian_splatting SPZ + EXT_fp_causal_field + ScanToFhda + MicroDemo_64KiB + GlassBox Undo
// ============================================================================

pub fn verify_megawave_spz_fhda_micro64k_glassbox_suite() -> VerificationReceipt {
    let cases_executed = Cell::new(0);
    let mut invariants_held = true;

    // 1. KHR_gaussian_splatting SPZ + EXT_fp_causal_field GLB export/import round-trip.
    cases_executed.set(cases_executed.get() + 1);
    let mut wf = WorldField::new(1.0);
    wf.set_cell(
        FieldCellCoord { x: 1, y: 0, z: 2 },
        WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 14.0),
    );
    let palette = ResponsePalette::curated_default();
    let dict = LangSplatV2Dict::new_deterministic(32, 7).expect("dict");
    let codes = vec![dict.encode_dense(&[0.5; 32])];
    let bindings = vec![CausalClusterBinding16::new(
        0,
        ResponseCardId::WetBasalt.as_u16(),
        0,
        1.0,
        1.0,
        Vec3::ZERO,
        0,
    )];
    let cf_payload = ExtFpCausalFieldPayload::from_world_field(
        &wf,
        palette.gpu_cards().to_vec(),
        dict,
        codes,
        bindings,
    );

    let splats: Vec<GaussianSplatSource> = (0..64)
        .map(|i| {
            let t = i as f32 * 0.1;
            GaussianSplatSource {
                position: [t.cos(), 0.5 + t * 0.05, t.sin()],
                scale: [0.08, 0.08, 0.08],
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                sh_dc_rgb: [0.4, 0.6, 0.8],
                cluster_id: 0,
                opacity: 0.9,
            }
        })
        .collect();
    let exporter = KhrGaussianGlbExporter {
        prune_config: NanoGsPruneConfig::default(),
        spz_config: SpzQuantConfig::default(),
    };
    let (glb_bytes, receipt) = exporter.export_glb("megawave_test", &splats, &cf_payload);
    match KhrGaussianGlbExporter::import_glb(&glb_bytes) {
        Ok(imported) => {
            if imported.splats.len() != receipt.exported_splat_count
                || imported
                    .causal_field
                    .to_world_field()
                    .populated_cell_count()
                    != 1
            {
                eprintln!("KHR_gaussian_splatting SPZ / EXT_fp_causal_field round-trip mismatch");
                invariants_held = false;
            }
        }
        Err(e) => {
            eprintln!("KhrGaussianGlbExporter::import_glb failed: {e:?}");
            invariants_held = false;
        }
    }

    // 2. ScanToFhdaCompiler (< 4 KiB .fhda JSON asset).
    cases_executed.set(cases_executed.get() + 1);
    let mut scan_pts = Vec::with_capacity(64);
    for i in 0..64 {
        let a = i as f32 * (std::f32::consts::TAU / 64.0);
        let y = ((i % 8) as f32) * 0.2;
        scan_pts.push(ScanPointSample {
            position: [a.cos() * 1.1, y, a.sin() * 1.1],
            normal: Some([a.cos(), 0.2, a.sin()]),
            color_rgb: Some([0.45, 0.42, 0.40]),
            radius: 0.08,
            roughness_hint: Some(0.75),
            wetness_hint: Some(0.1),
            label_hint: Some("granite".into()),
        });
    }
    if let Ok(scan) = CapturedScan::from_point_cloud("boulder_scan", scan_pts) {
        let compiler = ScanToFhdaCompiler::new(BeamSearchConfig::default());
        match compiler.compile(&scan) {
            Ok(res) => {
                if res.fhda_bytes > MAX_FHDA_RECIPE_BYTES || res.fhda_bytes >= 4096 {
                    eprintln!(
                        "ScanToFhdaCompiler .fhda exceeded 4 KiB: {} B",
                        res.fhda_bytes
                    );
                    invariants_held = false;
                }
                if FhdaAsset::from_json(&res.fhda_json).is_err() {
                    eprintln!("ScanToFhdaCompiler emitted invalid FhdaAsset JSON");
                    invariants_held = false;
                }
            }
            Err(e) => {
                eprintln!("ScanToFhdaCompiler::compile failed: {e}");
                invariants_held = false;
            }
        }
    } else {
        invariants_held = false;
    }

    // 3. MicroDemo_64KiB (<= 65,536 B cartridge, 0 texture/WAV bytes).
    cases_executed.set(cases_executed.get() + 1);
    let manifest = SourceAaaManifest::sample_200gb_aaa_open_world();
    let bundle_in = CausalExportBundleInput::default();
    match ImpossiblePortTranscoder::transcode_manifest_with_causal_bundle(
        &manifest,
        &bundle_in,
        ImpossiblePortTargetProfile::MicroDemo_64KiB,
    ) {
        Ok(out) => {
            let micro_len = out.fpck_v2_bytes.len();
            if micro_len > 65_536 || micro_len == 0 || out.plan.receipt.final_disk_bytes > 65_536 {
                eprintln!("MicroDemo_64KiB exceeded 65,536 B: archive={micro_len}");
                invariants_held = false;
            }
        }
        Err(e) => {
            eprintln!("MicroDemo_64KiB transcode failed: {e:?}");
            invariants_held = false;
        }
    }

    // 4. GlassBoxTransactionEngine 1-click atomic rollback across IrScene + GlassBoxWorkspaceState.
    cases_executed.set(cases_executed.get() + 1);
    let mut scene = IrScene::new("megawave glassbox");
    let root_id = NodeId::new(1, 1).expect("valid fixture node id");
    EditorCommand::InsertNode {
        node: IrNode {
            id: root_id,
            name: "Root".into(),
            class_name: "Node3D".into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::from([("label".into(), IrValue::String("Initial".into()))]),
            groups: Vec::new(),
        },
    }
    .apply(&mut scene)
    .expect("valid fixture root");
    let mut ws = GlassBoxWorkspaceState::default();
    let orig_scene = scene.clone();
    let orig_wf = ws.world_field.clone();

    let mut engine = GlassBoxTransactionEngine::new();
    let sop_intent = InsideOutBubbleIntent::SopGraphPatch {
        target_scene_node: Some(root_id),
        graph_name: "hero_rock".into(),
        initial_dag: None,
        actions: vec![
            SopPatchAction::AddNode {
                temp_key: "cube".into(),
                name: "base_cube".into(),
                op: SopOp::PrimitiveGen {
                    kind: SopPrimitiveKind::Cube,
                    size: [1.0, 1.0, 1.0],
                    segments: 1,
                    rings: 1,
                },
            },
            SopPatchAction::SetFlags {
                target: SopPatchNodeRef::Added("cube".into()),
                display: Some(true),
                template: None,
                bypass: None,
                lock: None,
            },
        ],
        spreadsheet_slice: None,
    };
    let wrangle_intent = InsideOutBubbleIntent::WrangleCompileAndRun {
        target_scene_node: Some(root_id),
        wrangle_name: "uplift".into(),
        domain: AttrDomain::Point,
        source_code: "@P.y = @P.y + $h;".into(),
        params: BTreeMap::from([("h".into(), 1.5)]),
        previous_params: BTreeMap::new(),
        time: 0.0,
        seed: 1,
        validate_wgsl_with_naga: true,
        preview_geo: None,
    };
    let result = engine
        .execute_intent(&mut scene, &mut ws, &sop_intent)
        .and_then(|_| engine.execute_intent(&mut scene, &mut ws, &wrangle_intent));
    if let Err(error) = result {
        eprintln!("GlassBoxTransactionEngine::execute_intent failed: {error:?}");
        invariants_held = false;
    } else {
        if !ws.sop_dags.contains_key("hero_rock") {
            invariants_held = false;
        }
        // Rollback wrangle, then rollback sop_graph_patch -> exact initial state restored!
        let _ = engine.rollback_last(&mut scene, &mut ws);
        let _ = engine.rollback_last(&mut scene, &mut ws);
        if scene != orig_scene || ws.world_field != orig_wf || !ws.sop_dags.is_empty() {
            eprintln!("GlassBoxTransactionEngine 1-click undo failed to restore exact state");
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "megawave_spz_fhda_micro64k_glassbox".into(),
        cases_executed: cases_executed.get(),
        invariants_held,
    }
}

/// Executes all 9 Megawave adversarial verification suites (Invariants 1–14).
#[must_use]
pub fn run_megawave_suites() -> Vec<VerificationReceipt> {
    vec![
        verify_megawave_license_and_hygiene_suite(),
        verify_megawave_geodetail_sop_csg_suite(),
        verify_megawave_wrangle_egraph_naga_autodiff_suite(),
        verify_megawave_sparse_sdf_and_rock_forge_suite(),
        verify_megawave_terrain3d_polycop_wavelet_suite(),
        verify_megawave_tessera_fntcv2_ttbtf_bobbin_suite(),
        verify_megawave_continuum_suite(),
        verify_megawave_causal_audio_sim_net_splats_suite(),
        verify_megawave_spz_fhda_micro64k_glassbox_suite(),
    ]
}

// ============================================================================
// Direct `cargo test -- megawave` Adversarial & `proptest!` Entry Points
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn megawave_hygiene_uses_full_identifier_boundaries() {
        assert!(contains_identifier_prefix("use nix::sys::socket;", "nix::"));
        assert!(contains_identifier_prefix(
            "::nix::unistd::getpid()",
            "nix::"
        ));
        assert!(contains_identifier_prefix(
            "unsafe { libc::ioctl(fd) }",
            "libc::"
        ));
        assert!(!contains_identifier_prefix(
            "use std::os::unix::fs::OpenOptionsExt;",
            "nix::"
        ));
        assert!(!contains_identifier_prefix(
            "use imported_libc::ffi;",
            "libc::"
        ));
        assert!(!contains_identifier_prefix("some_syscall(fd)", "syscall("));
    }

    #[test]
    fn megawave_all_nine_suites_pass_100_percent() {
        let receipts = run_megawave_suites();
        assert_eq!(receipts.len(), 9);
        let failed: Vec<_> = receipts
            .iter()
            .filter(|receipt| !receipt.invariants_held || receipt.cases_executed == 0)
            .map(|receipt| receipt.suite_name.as_str())
            .collect();
        assert!(
            failed.is_empty(),
            "Megawave invariant failures: {}",
            failed.join(", ")
        );
    }

    #[test]
    fn megawave_rockforge_and_sparse_sdf() {
        let receipt = verify_megawave_sparse_sdf_and_rock_forge_suite();
        assert!(receipt.invariants_held);
        assert!(receipt.cases_executed >= 18);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn megawave_prop_packed_terrain_control32_bijection(
            base_id in 0_u8..32,
            overlay_id in 0_u8..32,
            blend in 0_u8..=255,
            uv_rot in 0_u8..16,
            uv_scale in 0_u8..8,
            slope_or_wet in 0_u8..8,
            hole in any::<bool>(),
            nav in any::<bool>(),
            auto_shader in any::<bool>(),
            reserved in any::<bool>(),
        ) {
            let u = UnpackedTerrainControl {
                base_id,
                overlay_id,
                blend,
                uv_rot,
                uv_scale,
                slope_or_wet,
                hole,
                nav,
                auto_shader,
                reserved,
            };
            let packed = PackedTerrainControl32::pack(u);
            prop_assert_eq!(packed.unpack(), u);
        }

        #[test]
        fn megawave_prop_wrangle_egraph_naga_and_autodiff(
            px in -3.0_f32..3.0,
            py in -3.0_f32..3.0,
            moist in 0.0_f32..1.0,
            k in -2.0_f32..2.0,
            bias in -1.5_f32..1.5,
        ) {
            check_wrangle_vm_case(px, py, 0.5, moist, k, bias)
                .map_err(TestCaseError::fail)?;
        }

        #[test]
        fn megawave_prop_spz_10_10_10_2_quat_roundtrip(
            ax in -1.0_f32..1.0,
            ay in -1.0_f32..1.0,
            az in -1.0_f32..1.0,
            ang in 0.05_f32..3.1,
        ) {
            let q = Quat::from_axis_angle(Vec3::new(ax, ay, az).normalize_or(Vec3::Y), ang).normalize();
            let packed = pack_quat_spz_10_10_10_2(q);
            let unpacked = unpack_quat_spz_10_10_10_2(packed);
            prop_assert!(q.dot(unpacked).abs() > 0.995);
        }

        #[test]
        fn megawave_prop_geodetail_sop_and_csg_manifold(
            pts in PAGE_SIZE + 1..PAGE_SIZE + 256,
            ox in -3.0_f32..3.0,
            sx in -1.1_f32..1.1,
            op in 0_u8..3,
        ) {
            check_geodetail_and_sop_dag_case(pts, [ox, 0.0, 0.0], [sx, 0.1, -0.1], op)
                .map_err(TestCaseError::fail)?;
        }
    }
}
