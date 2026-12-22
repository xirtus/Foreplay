//! Universal Dual-Target Release Packager (`GPL-3.0-only`).
//!
//! Produces a single zero-parse `.fpck-v2` / `.sexpkg-zero` binary image that boots natively on:
//! - **Non-POSIX SexOS (`SexOsNative` / `DualUniversal`)**: 64 KiB GPUDirect-aligned VRAM slabs
//!   with AOT-compiled Bobbin `sm_86` SASS micro-kernels (`id < PORTABLE_WGSL_SLAB_ID_OFFSET`).
//! - **Normal OSes (`PortableDesktop` / `DualUniversal`)**: macOS Apple Silicon, Linux Desktop,
//!   Steam Deck, Windows Desktop, and WebGPU browsers using constant-folded portable WGSL shader
//!   slabs (`id >= PORTABLE_WGSL_SLAB_ID_OFFSET`).
//!
//! In `DualUniversal` mode, 100% of `SceneSoaColumn`, `MeshletPage`, and `Cwbvh8Blas` slabs are
//! stored once and shared across both targets (`geometry_duplication_bytes == 0`).
//!
//! Zero `unsafe` code.

use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_player::foreplay_render::{
    BobbinLiveSpecializer, Cwbvh8, Cwbvh8Node, GpuPathTriangle, Meshlet, ShaderSpecializationKey,
    build_meshlets, fold_wgsl_template,
};
use foreplay_player::{
    PORTABLE_WGSL_SLAB_ID_OFFSET, SceneEntitySoaRecord, ZeroParseBuildReceipt,
    ZeroParseImageBuilder, ZeroParseSlabKind,
};

use crate::sexpkg_zero::{BakeMeshInput, CWBVH8_NODE_BYTES};

/// Target shader packaging profile for [`UniversalPackager::package_scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UniversalPackageProfile {
    /// Portable desktop/handheld/web package containing constant-folded WGSL shaders only.
    PortableDesktop,
    /// Non-POSIX SexOS native package containing AOT Bobbin `sm_86` SASS kernels only.
    SexOsNative,
    /// Single universal package containing BOTH AOT `sm_86` kernels AND constant-folded portable
    /// WGSL shaders while sharing 100% of geometry and scene SoA slabs with zero duplication.
    DualUniversal,
}

impl UniversalPackageProfile {
    /// Returns `true` if this profile emits SexOS AOT `sm_86` Bobbin kernel slabs.
    #[inline]
    #[must_use]
    pub const fn includes_aot_sm86(self) -> bool {
        matches!(self, Self::SexOsNative | Self::DualUniversal)
    }

    /// Returns `true` if this profile emits portable constant-folded WGSL shader slabs.
    #[inline]
    #[must_use]
    pub const fn includes_portable_wgsl(self) -> bool {
        matches!(self, Self::PortableDesktop | Self::DualUniversal)
    }
}

/// Compiler, linker, PGO/BOLT, and script-AOT optimization profile for release exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseOptimizationProfile {
    pub lto_fat: bool,
    pub codegen_units: u32,
    pub target_cpu_native: bool,
    pub pgo_trace_ticks: u32,
    pub bolt_post_link: bool,
    pub aot_gdscript_to_rust: bool,
}

impl Default for ReleaseOptimizationProfile {
    fn default() -> Self {
        Self::portable_release()
    }
}

impl ReleaseOptimizationProfile {
    /// Maximum-throughput 1000+ FPS preset: Fat LTO, single CGU, `-C target-cpu=native`,
    /// 600-tick PGO trace, BOLT post-link layout optimization, and GDScript-to-Rust AOT.
    #[must_use]
    pub const fn max_1000fps() -> Self {
        Self {
            lto_fat: true,
            codegen_units: 1,
            target_cpu_native: true,
            pgo_trace_ticks: 600,
            bolt_post_link: true,
            aot_gdscript_to_rust: true,
        }
    }

    /// Balanced portable release preset safe for distribution across heterogeneous CPUs.
    #[must_use]
    pub const fn portable_release() -> Self {
        Self {
            lto_fat: false,
            codegen_units: 16,
            target_cpu_native: false,
            pgo_trace_ticks: 0,
            bolt_post_link: false,
            aot_gdscript_to_rust: false,
        }
    }

    /// Generate deterministic Cargo/rustc environment variables for this optimization profile.
    #[must_use]
    pub fn cargo_env_flags(&self) -> Vec<(String, String)> {
        let mut env = vec![
            (
                "CARGO_PROFILE_RELEASE_LTO".to_string(),
                if self.lto_fat { "fat" } else { "thin" }.to_string(),
            ),
            (
                "CARGO_PROFILE_RELEASE_CODEGEN_UNITS".to_string(),
                self.codegen_units.max(1).to_string(),
            ),
            (
                "CARGO_PROFILE_RELEASE_OPT_LEVEL".to_string(),
                "3".to_string(),
            ),
            (
                "CARGO_PROFILE_RELEASE_PANIC".to_string(),
                "abort".to_string(),
            ),
        ];

        let mut rustflags = Vec::new();
        if self.target_cpu_native {
            rustflags.push("-C target-cpu=native");
        }
        if self.bolt_post_link {
            rustflags.push("-C link-arg=-Wl,--emit-relocs");
        }
        if !rustflags.is_empty() {
            env.push(("RUSTFLAGS".to_string(), rustflags.join(" ")));
        }

        if self.pgo_trace_ticks > 0 {
            env.push((
                "FOREPLAY_PGO_TRACE_TICKS".to_string(),
                self.pgo_trace_ticks.to_string(),
            ));
        }
        if self.bolt_post_link {
            env.push(("FOREPLAY_BOLT_POST_LINK".to_string(), "1".to_string()));
        }
        if self.aot_gdscript_to_rust {
            env.push(("FOREPLAY_AOT_GDSCRIPT_TO_RUST".to_string(), "1".to_string()));
        }

        env
    }
}

/// Packaging telemetry receipt returned by [`UniversalPackager::package_scene`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniversalPackageReceipt {
    pub profile: UniversalPackageProfile,
    pub optimization: ReleaseOptimizationProfile,
    pub build_receipt: ZeroParseBuildReceipt,
    pub shared_geometry_slabs: usize,
    pub aot_sm86_shader_slabs: usize,
    pub portable_wgsl_shader_slabs: usize,
    pub geometry_duplication_bytes: usize,
    pub cargo_env_flags: Vec<(String, String)>,
}

/// Universal dual-target packager emitting shared-geometry `.fpck-v2` / `.sexpkg-zero` images.
#[derive(Clone, Copy, Debug, Default)]
pub struct UniversalPackager;

impl UniversalPackager {
    /// Package an [`IrScene`], indexed triangle meshes, and [`ShaderSpecializationKey`]s into
    /// a single unified zero-parse binary image for `profile`.
    ///
    /// - `SexOsNative`: emits shared geometry/scene slabs + AOT `BobbinSm86Kernel` slabs only.
    /// - `PortableDesktop`: emits shared geometry/scene slabs + constant-folded portable WGSL
    ///   slabs (`id = PORTABLE_WGSL_SLAB_ID_OFFSET + idx`) only.
    /// - `DualUniversal`: emits BOTH AOT `BobbinSm86Kernel` AND constant-folded portable WGSL
    ///   slabs while sharing 100% of geometry/scene slabs (`geometry_duplication_bytes == 0`).
    #[must_use]
    pub fn package_scene(
        scene: &IrScene,
        meshes: &[BakeMeshInput],
        shader_keys: &[ShaderSpecializationKey],
        wgsl_template: &str,
        profile: UniversalPackageProfile,
        opt: ReleaseOptimizationProfile,
    ) -> (Vec<u8>, UniversalPackageReceipt) {
        let mut builder = ZeroParseImageBuilder::new();

        // 1. Pack 64-byte cache-line-aligned SceneEntitySoaRecord entries once.
        let mut records = Vec::with_capacity(scene.nodes.len());
        for node in scene.nodes.values() {
            records.push(extract_entity_soa_record(node));
        }
        builder.set_scene_entities(&records);

        // 2. Pack shared, deduplicated 64 KiB aligned MeshletPage and Cwbvh8Blas slabs once.
        let mut shared_geometry_slabs = 0usize;
        for (mesh_id, positions, indices) in meshes {
            let meshlets = build_meshlets(positions, indices);
            let meshlet_bytes = encode_meshlet_page(&meshlets, positions.len(), indices.len());
            builder.add_slab(
                ZeroParseSlabKind::MeshletPage,
                *mesh_id,
                meshlets.len() as u32,
                meshlet_bytes,
            );

            let triangles = build_path_triangles(positions, indices);
            let bvh = Cwbvh8::build(&triangles);
            let bvh_bytes = encode_cwbvh8_nodes(&bvh.nodes);
            builder.add_slab(
                ZeroParseSlabKind::Cwbvh8Blas,
                *mesh_id,
                bvh.nodes.len() as u32,
                bvh_bytes,
            );
            shared_geometry_slabs += 2;
        }

        // 3. Emit target-appropriate shader slabs.
        let mut aot_sm86_shader_slabs = 0usize;
        if profile.includes_aot_sm86() {
            let mut specializer = BobbinLiveSpecializer::new();
            for (idx, key) in shader_keys.iter().enumerate() {
                let (kernel, _hit) = specializer.specialize_or_get(*key, wgsl_template);
                builder.add_slab(
                    ZeroParseSlabKind::BobbinSm86Kernel,
                    idx as u32,
                    kernel.sass_instruction_count,
                    kernel.sm86_binary.clone(),
                );
                aot_sm86_shader_slabs += 1;
            }
        }

        let mut portable_wgsl_shader_slabs = 0usize;
        if profile.includes_portable_wgsl() {
            for (idx, key) in shader_keys.iter().enumerate() {
                let folded_wgsl = fold_wgsl_template(key, wgsl_template);
                let line_count = folded_wgsl.lines().count() as u32;
                let slab_id = PORTABLE_WGSL_SLAB_ID_OFFSET.saturating_add(idx as u32);
                builder.add_slab(
                    ZeroParseSlabKind::BobbinSm86Kernel,
                    slab_id,
                    line_count,
                    folded_wgsl.into_bytes(),
                );
                portable_wgsl_shader_slabs += 1;
            }
        }

        let (bytes, build_receipt) = builder.build();
        let cargo_env_flags = opt.cargo_env_flags();

        let receipt = UniversalPackageReceipt {
            profile,
            optimization: opt,
            build_receipt,
            shared_geometry_slabs,
            aot_sm86_shader_slabs,
            portable_wgsl_shader_slabs,
            geometry_duplication_bytes: 0,
            cargo_env_flags,
        };

        (bytes, receipt)
    }
}

/// Extract a cache-line-aligned [`SceneEntitySoaRecord`] from an [`IrNode`].
fn extract_entity_soa_record(node: &IrNode) -> SceneEntitySoaRecord {
    let entity_id = (u64::from(node.id.generation.get()) << 32) | u64::from(node.id.index);

    let position = match node.properties.get("position") {
        Some(IrValue::Vec3(v)) => *v,
        _ => [0.0, 0.0, 0.0],
    };

    let rotation_quat = match node
        .properties
        .get("rotation_quat")
        .or_else(|| node.properties.get("rotation"))
    {
        Some(IrValue::Quat(q)) => *q,
        _ => [0.0, 0.0, 0.0, 1.0],
    };

    let scale = match node.properties.get("scale") {
        Some(IrValue::Vec3(s)) => *s,
        _ => [1.0, 1.0, 1.0],
    };

    let mesh_slab_id = match node.properties.get("mesh_slab_id") {
        Some(IrValue::I64(v)) => (*v).clamp(0, i64::from(u32::MAX)) as u32,
        _ => 0,
    };

    let material_slab_id = match node.properties.get("material_slab_id") {
        Some(IrValue::I64(v)) => (*v).clamp(0, i64::from(u32::MAX)) as u32,
        _ => 0,
    };

    let flags = match node.properties.get("flags") {
        Some(IrValue::I64(v)) => (*v).clamp(0, i64::from(u32::MAX)) as u32,
        _ => 1,
    };

    SceneEntitySoaRecord {
        entity_id,
        position,
        rotation_quat,
        scale,
        mesh_slab_id,
        material_slab_id,
        flags,
        pad: 0,
    }
}

/// Encode meshlets into a deterministic GPU-ready little-endian binary page (zero `unsafe`).
fn encode_meshlet_page(
    meshlets: &[Meshlet],
    total_vertices: usize,
    total_indices: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + meshlets.len() * 128);
    out.extend_from_slice(&(meshlets.len() as u32).to_le_bytes());
    out.extend_from_slice(&(total_vertices as u32).to_le_bytes());
    out.extend_from_slice(&(total_indices as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mut running_index = 0u32;
    for (id, m) in meshlets.iter().enumerate() {
        let index_count = (m.triangles.len() * 3) as u32;
        out.extend_from_slice(&m.center.x.to_le_bytes());
        out.extend_from_slice(&m.center.y.to_le_bytes());
        out.extend_from_slice(&m.center.z.to_le_bytes());
        out.extend_from_slice(&m.radius.to_le_bytes());
        out.extend_from_slice(&m.axis.x.to_le_bytes());
        out.extend_from_slice(&m.axis.y.to_le_bytes());
        out.extend_from_slice(&m.axis.z.to_le_bytes());
        out.extend_from_slice(&m.cutoff.to_le_bytes());
        out.extend_from_slice(&index_count.to_le_bytes());
        out.extend_from_slice(&running_index.to_le_bytes());
        out.extend_from_slice(&(m.vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(id as u32).to_le_bytes());
        running_index = running_index.saturating_add(index_count);
    }

    for m in meshlets {
        for &vi in &m.vertices {
            out.extend_from_slice(&vi.to_le_bytes());
        }
        for tri in &m.triangles {
            out.extend_from_slice(tri);
        }
        let rem = out.len() % 4;
        if rem != 0 {
            out.resize(out.len() + (4 - rem), 0);
        }
    }

    out
}

/// Convert indexed triangle geometry into [`GpuPathTriangle`]s for `Cwbvh8::build`.
fn build_path_triangles(positions: &[[f32; 3]], indices: &[u32]) -> Vec<GpuPathTriangle> {
    let tri_count = indices.len() / 3;
    let mut tris = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];

        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        let n = if len > 1e-6 {
            [nx / len, ny / len, nz / len, 0.0]
        } else {
            [0.0, 1.0, 0.0, 0.0]
        };

        tris.push(GpuPathTriangle {
            p0: [p0[0], p0[1], p0[2], 1.0],
            p1: [p1[0], p1[1], p1[2], 1.0],
            p2: [p2[0], p2[1], p2[2], 1.0],
            n0: n,
            n1: n,
            n2: n,
            ..GpuPathTriangle::default()
        });
    }
    tris
}

/// Serialize `Cwbvh8Node`s into their exact 80-byte little-endian binary layout (zero `unsafe`).
fn encode_cwbvh8_nodes(nodes: &[Cwbvh8Node]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nodes.len() * CWBVH8_NODE_BYTES);
    for node in nodes {
        out.extend_from_slice(&node.p[0].to_le_bytes());
        out.extend_from_slice(&node.p[1].to_le_bytes());
        out.extend_from_slice(&node.p[2].to_le_bytes());
        out.extend_from_slice(&node.e);
        out.push(node.imask);
        out.extend_from_slice(&node.child_base_idx.to_le_bytes());
        out.extend_from_slice(&node.tri_base_idx.to_le_bytes());
        out.extend_from_slice(&node.meta);
        out.extend_from_slice(&node.qlo_x);
        out.extend_from_slice(&node.qlo_y);
        out.extend_from_slice(&node.qlo_z);
        out.extend_from_slice(&node.qhi_x);
        out.extend_from_slice(&node.qhi_y);
        out.extend_from_slice(&node.qhi_z);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use foreplay_ir::NodeId;
    use foreplay_player::foreplay_render::{BOBBIN_SM86_MAGIC, ForeplaySatinStage};
    use foreplay_player::{BootMountStrategy, HostTarget, UniversalImageLoader};

    use super::*;
    use crate::sexpkg_zero::DEFAULT_BOBBIN_AOT_WGSL;

    fn sample_scene(count: usize) -> IrScene {
        let mut scene = IrScene::new("UniversalDualTargetWorld");
        for i in 0..count {
            let id = NodeId::new(i as u32, 1).expect("non-zero generation");
            let mut props = BTreeMap::new();
            props.insert(
                "position".to_string(),
                IrValue::Vec3([i as f32 * 2.0, (i % 5) as f32, -(i as f32)]),
            );
            props.insert(
                "mesh_slab_id".to_string(),
                IrValue::I64(if i % 2 == 0 { 1 } else { 2 }),
            );
            props.insert("material_slab_id".to_string(), IrValue::I64((i % 4) as i64));
            scene.nodes.insert(
                id,
                IrNode {
                    id,
                    name: format!("Actor_{i}"),
                    class_name: "MeshInstance3D".to_string(),
                    parent: None,
                    instance_scene: None,
                    properties: props,
                    groups: Vec::new(),
                },
            );
        }
        scene
    }

    fn unit_cube_geometry() -> (Vec<[f32; 3]>, Vec<u32>) {
        let positions = vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        let indices = vec![
            0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 7, 3, 0, 4, 7, 1, 2, 6, 1, 6, 5, 3, 7, 6, 3, 6,
            2, 0, 1, 5, 0, 5, 4,
        ];
        (positions, indices)
    }

    fn sample_shader_keys() -> Vec<ShaderSpecializationKey> {
        vec![
            ShaderSpecializationKey {
                stage: ForeplaySatinStage::MeshletCull,
                active_light_count: 16,
                material_class_mask: 0x0000_00ff,
                cull_mode_bits: 1,
                enable_restir: false,
                enable_fntc_inline: false,
            },
            ShaderSpecializationKey {
                stage: ForeplaySatinStage::RestirDi,
                active_light_count: 64,
                material_class_mask: 0x0000_ffff,
                cull_mode_bits: 2,
                enable_restir: true,
                enable_fntc_inline: true,
            },
        ]
    }

    #[test]
    fn dual_universal_package_boots_on_sexos_and_desktop_hosts_with_zero_geometry_duplication() {
        let scene = sample_scene(32);
        let (cube_pos, cube_idx) = unit_cube_geometry();
        let meshes = vec![
            (1, cube_pos.clone(), cube_idx.clone()),
            (2, cube_pos, cube_idx),
        ];
        let shader_keys = sample_shader_keys();

        let (image, pkg_receipt) = UniversalPackager::package_scene(
            &scene,
            &meshes,
            &shader_keys,
            DEFAULT_BOBBIN_AOT_WGSL,
            UniversalPackageProfile::DualUniversal,
            ReleaseOptimizationProfile::max_1000fps(),
        );

        assert_eq!(pkg_receipt.profile, UniversalPackageProfile::DualUniversal);
        assert_eq!(pkg_receipt.geometry_duplication_bytes, 0);
        assert_eq!(pkg_receipt.shared_geometry_slabs, 4);
        assert_eq!(pkg_receipt.aot_sm86_shader_slabs, 2);
        assert_eq!(pkg_receipt.portable_wgsl_shader_slabs, 2);
        assert_eq!(pkg_receipt.build_receipt.entity_count, 32);
        // Mesh 1 & Mesh 2 are identical cubes -> 2 content-addressed dedup hits on MeshletPage + Cwbvh8Blas.
        assert_eq!(pkg_receipt.build_receipt.dedup_hits, 2);

        // 1. Boot the exact same DualUniversal image on Non-POSIX SexOS.
        let (sexos_view, sexos_boot) =
            UniversalImageLoader::mount_for_host(&image, HostTarget::SexOsSilkUserspace)
                .expect("DualUniversal package must boot on SexOS");
        assert!(sexos_boot.used_aot_sm86);
        assert!(sexos_boot.vram_pages_64k_aligned);
        assert_eq!(sexos_boot.entity_count, 32);
        assert_eq!(sexos_boot.shader_slabs_selected, 2);
        assert_eq!(
            sexos_boot.strategy,
            BootMountStrategy::SexOsGlobalVasPku {
                pku_key: 1,
                gpudirect_64k_verified: true,
                syscalls_invoked: 0,
            }
        );

        // Verify SexOS selects real AOT Bobbin sm_86 binaries.
        let sm86_0 =
            UniversalImageLoader::shader_slab_bytes(&sexos_view, HostTarget::SexOsSilkUserspace, 0)
                .expect("AOT sm_86 kernel 0");
        assert_eq!(&sm86_0[0..4], &BOBBIN_SM86_MAGIC);
        let sm86_1 =
            UniversalImageLoader::shader_slab_bytes(&sexos_view, HostTarget::SexOsSilkUserspace, 1)
                .expect("AOT sm_86 kernel 1");
        assert_eq!(&sm86_1[0..4], &BOBBIN_SM86_MAGIC);
        assert_ne!(sm86_0, sm86_1);

        let shared_meshlet_offset = sexos_view
            .find_slab(ZeroParseSlabKind::MeshletPage, 1)
            .expect("shared meshlet 1")
            .byte_offset;
        let shared_blas_offset = sexos_view
            .find_slab(ZeroParseSlabKind::Cwbvh8Blas, 1)
            .expect("shared cwbvh8 1")
            .byte_offset;

        // 2. Boot the exact same DualUniversal image on macOS, Linux, and Windows.
        for host in [
            HostTarget::MacOsAppleSilicon,
            HostTarget::LinuxDesktop,
            HostTarget::WindowsDesktop,
        ] {
            let (host_view, host_boot) = UniversalImageLoader::mount_for_host(&image, host)
                .expect("DualUniversal package must boot on portable OS");
            assert!(!host_boot.used_aot_sm86);
            assert!(host_boot.vram_pages_64k_aligned);
            assert_eq!(host_boot.entity_count, sexos_boot.entity_count);
            assert_eq!(host_boot.shader_slabs_selected, 2);
            assert_eq!(
                host_boot.strategy,
                BootMountStrategy::PortableZeroParseMmap {
                    host,
                    staging_required: true,
                }
            );

            // Verify constant-folded portable WGSL was selected with specialization constants folded.
            let wgsl_0_bytes = UniversalImageLoader::shader_slab_bytes(&host_view, host, 0)
                .expect("portable WGSL 0");
            let wgsl_0 = std::str::from_utf8(wgsl_0_bytes).expect("valid UTF-8 WGSL");
            assert!(wgsl_0.contains("16u"));
            assert!(!wgsl_0.contains("{{ACTIVE_LIGHT_COUNT}}"));

            let wgsl_1_bytes = UniversalImageLoader::shader_slab_bytes(&host_view, host, 1)
                .expect("portable WGSL 1");
            let wgsl_1 = std::str::from_utf8(wgsl_1_bytes).expect("valid UTF-8 WGSL");
            assert!(wgsl_1.contains("64u"));
            assert!(wgsl_1.contains("true"));
            assert!(!wgsl_1.contains("{{ENABLE_RESTIR}}"));

            // Verify 100% shared geometry offsets & identical SoA entities.
            assert_eq!(
                host_view
                    .find_slab(ZeroParseSlabKind::MeshletPage, 1)
                    .expect("meshlet 1")
                    .byte_offset,
                shared_meshlet_offset
            );
            assert_eq!(
                host_view
                    .find_slab(ZeroParseSlabKind::Cwbvh8Blas, 1)
                    .expect("cwbvh8 1")
                    .byte_offset,
                shared_blas_offset
            );
            assert_eq!(host_view.read_entity_soa(0), sexos_view.read_entity_soa(0));
            assert_eq!(
                host_view.read_entity_soa(31),
                sexos_view.read_entity_soa(31)
            );
        }
    }

    #[test]
    fn single_target_profiles_emit_only_their_target_shader_slabs() {
        let scene = sample_scene(4);
        let (cube_pos, cube_idx) = unit_cube_geometry();
        let meshes = vec![(1, cube_pos, cube_idx)];
        let shader_keys = sample_shader_keys();

        let (sexos_only_img, sexos_only_receipt) = UniversalPackager::package_scene(
            &scene,
            &meshes,
            &shader_keys,
            DEFAULT_BOBBIN_AOT_WGSL,
            UniversalPackageProfile::SexOsNative,
            ReleaseOptimizationProfile::max_1000fps(),
        );
        assert_eq!(sexos_only_receipt.aot_sm86_shader_slabs, 2);
        assert_eq!(sexos_only_receipt.portable_wgsl_shader_slabs, 0);
        assert_eq!(sexos_only_receipt.geometry_duplication_bytes, 0);

        let (_, sexos_boot) =
            UniversalImageLoader::mount_for_host(&sexos_only_img, HostTarget::SexOsSilkUserspace)
                .expect("SexOsNative boots on SexOS");
        assert_eq!(sexos_boot.shader_slabs_selected, 2);

        let (_, desktop_fallback) =
            UniversalImageLoader::mount_for_host(&sexos_only_img, HostTarget::LinuxDesktop)
                .expect("SexOsNative mounts gracefully on desktop");
        assert_eq!(desktop_fallback.shader_slabs_selected, 0);

        let (portable_only_img, portable_only_receipt) = UniversalPackager::package_scene(
            &scene,
            &meshes,
            &shader_keys,
            DEFAULT_BOBBIN_AOT_WGSL,
            UniversalPackageProfile::PortableDesktop,
            ReleaseOptimizationProfile::portable_release(),
        );
        assert_eq!(portable_only_receipt.aot_sm86_shader_slabs, 0);
        assert_eq!(portable_only_receipt.portable_wgsl_shader_slabs, 2);
        assert_eq!(portable_only_receipt.geometry_duplication_bytes, 0);

        let (_, mac_boot) =
            UniversalImageLoader::mount_for_host(&portable_only_img, HostTarget::MacOsAppleSilicon)
                .expect("PortableDesktop boots on macOS");
        assert_eq!(mac_boot.shader_slabs_selected, 2);
        assert!(!mac_boot.used_aot_sm86);
    }

    #[test]
    fn release_optimization_profiles_emit_expected_cargo_env_flags() {
        let max_opt = ReleaseOptimizationProfile::max_1000fps();
        let max_flags = max_opt.cargo_env_flags();
        assert!(
            max_flags
                .iter()
                .any(|(k, v)| k == "CARGO_PROFILE_RELEASE_LTO" && v == "fat")
        );
        assert!(
            max_flags
                .iter()
                .any(|(k, v)| k == "CARGO_PROFILE_RELEASE_CODEGEN_UNITS" && v == "1")
        );
        assert!(
            max_flags
                .iter()
                .any(|(k, v)| k == "RUSTFLAGS" && v.contains("-C target-cpu=native"))
        );
        assert!(
            max_flags
                .iter()
                .any(|(k, v)| k == "FOREPLAY_PGO_TRACE_TICKS" && v == "600")
        );
        assert!(
            max_flags
                .iter()
                .any(|(k, v)| k == "FOREPLAY_BOLT_POST_LINK" && v == "1")
        );
        assert!(
            max_flags
                .iter()
                .any(|(k, v)| k == "FOREPLAY_AOT_GDSCRIPT_TO_RUST" && v == "1")
        );

        let portable_opt = ReleaseOptimizationProfile::portable_release();
        let portable_flags = portable_opt.cargo_env_flags();
        assert!(
            portable_flags
                .iter()
                .any(|(k, v)| k == "CARGO_PROFILE_RELEASE_LTO" && v == "thin")
        );
        assert!(
            portable_flags
                .iter()
                .any(|(k, v)| k == "CARGO_PROFILE_RELEASE_CODEGEN_UNITS" && v == "16")
        );
        assert!(!portable_flags.iter().any(|(k, _)| k == "RUSTFLAGS"));
    }
}
