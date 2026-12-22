//! `.sexpkg-zero` / `.fpck-v2` Build-Time VRAM-Native Asset Baker (`GPL-3.0-only`).
//!
//! Bakes an `IrScene`, indexed triangle meshes, and Bobbin `ShaderSpecializationKey`s at export
//! time into a single zero-parse binary image (`ZeroParseImageBuilder`) containing:
//! - 64-byte cache-line-aligned `SceneSoaColumn` entity records (`SceneEntitySoaRecord`).
//! - 64 KiB GPUDirect-aligned `MeshletPage` slabs (`foreplay_render::build_meshlets`).
//! - 64 KiB GPUDirect-aligned 80-byte-per-node `Cwbvh8Blas` slabs (`foreplay_render::Cwbvh8::build`).
//! - 64 KiB GPUDirect-aligned AOT-compiled `BobbinSm86Kernel` micro-kernels
//!   (`foreplay_render::BobbinLiveSpecializer`).

use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_player::foreplay_render::{
    BobbinLiveSpecializer, Cwbvh8, Cwbvh8Node, GpuPathTriangle, Meshlet, ShaderSpecializationKey,
    build_meshlets,
};
use foreplay_player::{
    SceneEntitySoaRecord, ZeroParseBuildReceipt, ZeroParseImageBuilder, ZeroParseSlabKind,
};

/// Exact byte size of one serialized `Cwbvh8Node` (Ylitie et al. 2017).
pub const CWBVH8_NODE_BYTES: usize = 80;

/// Indexed triangle mesh input `(mesh_id, positions, indices)` for [`SexPkgZeroBaker::bake`].
pub type BakeMeshInput = (u32, Vec<[f32; 3]>, Vec<u32>);

/// Default WGSL template constant-folded by `BobbinLiveSpecializer` during AOT bake.
pub const DEFAULT_BOBBIN_AOT_WGSL: &str = r#"
const ACTIVE_LIGHTS: u32 = {{ACTIVE_LIGHT_COUNT}};
const MATERIAL_MASK: u32 = {{MATERIAL_CLASS_MASK}};
const CULL_BITS: u32 = {{CULL_MODE_BITS}};
const USE_RESTIR: bool = {{ENABLE_RESTIR}};
const USE_FNTC: bool = {{ENABLE_FNTC_INLINE}};

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= ACTIVE_LIGHTS && !USE_RESTIR && !USE_FNTC && MATERIAL_MASK == 0u && CULL_BITS == 0u) {
        return;
    }
}
"#;

/// Build-time baker producing `.fpck-v2` / `.sexpkg-zero` VRAM-native game images.
#[derive(Clone, Debug)]
pub struct SexPkgZeroBaker {
    pub base_wgsl_template: String,
}

impl Default for SexPkgZeroBaker {
    fn default() -> Self {
        Self::new()
    }
}

impl SexPkgZeroBaker {
    /// Create a baker using [`DEFAULT_BOBBIN_AOT_WGSL`] for AOT Bobbin `sm_86` specialization.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base_wgsl_template: DEFAULT_BOBBIN_AOT_WGSL.to_string(),
        }
    }

    /// Create a baker with a custom WGSL specialization template.
    #[must_use]
    pub fn with_wgsl_template(base_wgsl_template: impl Into<String>) -> Self {
        Self {
            base_wgsl_template: base_wgsl_template.into(),
        }
    }

    /// Bake an [`IrScene`], indexed triangle meshes `(mesh_id, positions, indices)`, and
    /// [`ShaderSpecializationKey`]s into a `.sexpkg-zero` binary image + [`ZeroParseBuildReceipt`].
    #[must_use]
    pub fn bake(
        &self,
        scene: &IrScene,
        meshes: &[BakeMeshInput],
        shader_keys: &[ShaderSpecializationKey],
    ) -> (Vec<u8>, ZeroParseBuildReceipt) {
        let mut builder = ZeroParseImageBuilder::new();

        // 1. Extract 64-byte cache-line-aligned SceneEntitySoaRecord entries from IrScene.
        let mut records = Vec::with_capacity(scene.nodes.len());
        for node in scene.nodes.values() {
            records.push(extract_entity_soa_record(node));
        }
        builder.set_scene_entities(&records);

        // 2. Bake 64 KiB aligned MeshletPage and 80-byte-per-node Cwbvh8Blas slabs.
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
        }

        // 3. AOT-compile Bobbin sm_86 micro-kernels into 64 KiB aligned BobbinSm86Kernel slabs.
        let mut specializer = BobbinLiveSpecializer::new();
        for (idx, key) in shader_keys.iter().enumerate() {
            let (kernel, _hit) = specializer.specialize_or_get(*key, &self.base_wgsl_template);
            builder.add_slab(
                ZeroParseSlabKind::BobbinSm86Kernel,
                idx as u32,
                kernel.sass_instruction_count,
                kernel.sm86_binary.clone(),
            );
        }

        builder.build()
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
///
/// Layout:
/// - 16-byte page header: `[meshlet_count: u32, vertex_count: u32, index_count: u32, reserved: u32]`
/// - `meshlet_count * 48` bytes of page descriptors, each containing
///   `[center: [f32; 3], radius: f32, axis: [f32; 3], cutoff: f32,
///     index_count: u32, first_index: u32, vert_count: u32, meshlet_id: u32]`
/// - Packed vertex index streams (`u32` LE) and local triangle index streams (`[u8; 3]`, 4-byte padded).
///
/// `first_index` addresses the expanded indices in meshlet order. When drawing
/// with those global indices, replace `vert_count` with a zero base vertex.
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
        // Pad local triangle stream to 4-byte boundary for GPU storage buffers.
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
    use std::time::Instant;

    use foreplay_ir::NodeId;
    use foreplay_player::foreplay_render::{BOBBIN_SM86_MAGIC, ForeplaySatinStage};
    use foreplay_player::{
        VRAM_PAGE_ALIGNMENT, ZERO_PARSE_HEADER_SIZE, ZeroParseError, ZeroParseImageView,
    };

    use super::*;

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
            0, 2, 1, 0, 3, 2, // front
            4, 5, 6, 4, 6, 7, // back
            0, 7, 3, 0, 4, 7, // left
            1, 2, 6, 1, 6, 5, // right
            3, 7, 6, 3, 6, 2, // top
            0, 1, 5, 0, 5, 4, // bottom
        ];
        (positions, indices)
    }

    fn grid_mesh_geometry(divs: u32) -> (Vec<[f32; 3]>, Vec<u32>) {
        let stride = divs + 1;
        let mut positions = Vec::with_capacity((stride * stride) as usize);
        for z in 0..=divs {
            for x in 0..=divs {
                positions.push([x as f32, 0.0, z as f32]);
            }
        }
        let mut indices = Vec::with_capacity((divs * divs * 6) as usize);
        for z in 0..divs {
            for x in 0..divs {
                let tl = z * stride + x;
                let tr = tl + 1;
                let bl = (z + 1) * stride + x;
                let br = bl + 1;
                indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
            }
        }
        (positions, indices)
    }

    #[test]
    fn bake_deduplicates_identical_meshes_to_same_64k_offset() {
        let scene = IrScene::new("DedupBakeTest");
        let (pos, idx) = unit_cube_geometry();
        let meshes = vec![(1, pos.clone(), idx.clone()), (2, pos, idx)];

        let baker = SexPkgZeroBaker::new();
        let (image, receipt) = baker.bake(&scene, &meshes, &[]);

        // Mesh 1 & Mesh 2 produce identical MeshletPage and Cwbvh8Blas payloads -> 2 dedup hits!
        assert_eq!(receipt.dedup_hits, 2);

        let view = ZeroParseImageView::mount(&image).expect("valid baked image");
        assert!(view.verify_vram_page_alignment());

        let m1 = view
            .find_slab(ZeroParseSlabKind::MeshletPage, 1)
            .expect("meshlet 1");
        let m2 = view
            .find_slab(ZeroParseSlabKind::MeshletPage, 2)
            .expect("meshlet 2");
        assert_eq!(m1.byte_offset, m2.byte_offset);
        assert_eq!(m1.byte_offset % VRAM_PAGE_ALIGNMENT as u64, 0);

        let b1 = view
            .find_slab(ZeroParseSlabKind::Cwbvh8Blas, 1)
            .expect("blas 1");
        let b2 = view
            .find_slab(ZeroParseSlabKind::Cwbvh8Blas, 2)
            .expect("blas 2");
        assert_eq!(b1.byte_offset, b2.byte_offset);
        assert_eq!(b1.byte_offset % VRAM_PAGE_ALIGNMENT as u64, 0);
        assert_eq!(b1.byte_len as usize % CWBVH8_NODE_BYTES, 0);
        assert!(b1.byte_len >= CWBVH8_NODE_BYTES as u64);
    }

    #[test]
    fn bake_10k_entities_and_mount_under_100_microseconds() {
        const ENTITY_COUNT: usize = 10_000;

        let mut scene = IrScene::new("ZeroParse10kWorld");
        for i in 0..ENTITY_COUNT {
            let id = NodeId::new(i as u32, 1).expect("non-zero generation");
            let mut props = BTreeMap::new();
            props.insert(
                "position".to_string(),
                IrValue::Vec3([i as f32 * 0.5, (i % 17) as f32, -(i as f32) * 0.25]),
            );
            props.insert(
                "rotation_quat".to_string(),
                IrValue::Quat([0.0, 0.0, 0.0, 1.0]),
            );
            props.insert("scale".to_string(), IrValue::Vec3([1.0, 1.0, 1.0]));
            props.insert(
                "mesh_slab_id".to_string(),
                IrValue::I64(if i % 2 == 0 { 1 } else { 2 }),
            );
            props.insert("material_slab_id".to_string(), IrValue::I64((i % 8) as i64));
            props.insert("flags".to_string(), IrValue::I64(0x03));

            scene.nodes.insert(
                id,
                IrNode {
                    id,
                    name: format!("Entity_{i}"),
                    class_name: "MeshInstance3D".to_string(),
                    parent: None,
                    instance_scene: None,
                    properties: props,
                    groups: Vec::new(),
                },
            );
        }

        let (cube_pos, cube_idx) = unit_cube_geometry();
        let (grid_pos, grid_idx) = grid_mesh_geometry(16);
        let meshes = vec![(1, cube_pos, cube_idx), (2, grid_pos, grid_idx)];

        let shader_keys = vec![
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
        ];

        let baker = SexPkgZeroBaker::new();
        let (image, receipt) = baker.bake(&scene, &meshes, &shader_keys);

        assert_eq!(receipt.entity_count, ENTITY_COUNT);
        assert!(receipt.vram_pages_64k >= 6);
        assert_eq!(receipt.total_bytes, image.len());

        // Warm one mount then measure zero-parse mount latency (< 100 µs).
        let _warmup = ZeroParseImageView::mount(&image).expect("warmup mount");
        let start = Instant::now();
        let view = ZeroParseImageView::mount(&image).expect("timed mount");
        let mount_us = start.elapsed().as_micros();

        assert!(
            mount_us < 100,
            "zero-parse mount for 10,000 entities must complete in < 100 us, took {mount_us} us"
        );
        assert!(view.verify_vram_page_alignment());
        assert_eq!(view.entity_count(), ENTITY_COUNT);

        // O(1) entity lookups across the 10,000-entity SoA column.
        let first = view.read_entity_soa(0).expect("entity 0");
        assert_eq!(first.entity_id, (1u64 << 32));
        assert_eq!(first.position, [0.0, 0.0, 0.0]);
        assert_eq!(first.mesh_slab_id, 1);

        let mid = view.read_entity_soa(4_999).expect("entity 4999");
        assert_eq!(mid.entity_id, (1u64 << 32) | 4_999);
        assert_eq!(mid.mesh_slab_id, 2);
        assert_eq!(mid.material_slab_id, 4_999 % 8);
        assert_eq!(mid.flags, 0x03);

        let last = view.read_entity_soa(9_999).expect("entity 9999");
        assert_eq!(last.entity_id, (1u64 << 32) | 9_999);
        assert_eq!(
            last.position,
            [9_999.0 * 0.5, (9_999 % 17) as f32, -9_999.0 * 0.25]
        );
        assert!(view.read_entity_soa(10_000).is_none());

        // Verify MeshletPage, Cwbvh8Blas (80-byte nodes), and BobbinSm86Kernel slabs.
        let meshlet_slice = view
            .slab_bytes(ZeroParseSlabKind::MeshletPage, 2)
            .expect("grid meshlet slab");
        assert!(meshlet_slice.len() >= 16);

        let blas_slice = view
            .slab_bytes(ZeroParseSlabKind::Cwbvh8Blas, 2)
            .expect("grid cwbvh8 slab");
        assert!(!blas_slice.is_empty());
        assert_eq!(blas_slice.len() % CWBVH8_NODE_BYTES, 0);

        let kernel_0 = view
            .slab_bytes(ZeroParseSlabKind::BobbinSm86Kernel, 0)
            .expect("bobbin kernel 0");
        assert_eq!(&kernel_0[0..4], &BOBBIN_SM86_MAGIC);
        let kernel_1 = view
            .slab_bytes(ZeroParseSlabKind::BobbinSm86Kernel, 1)
            .expect("bobbin kernel 1");
        assert_eq!(&kernel_1[0..4], &BOBBIN_SM86_MAGIC);
        assert_ne!(kernel_0, kernel_1);

        // Verify corrupted checksum rejection.
        let mut corrupted = image;
        corrupted[ZERO_PARSE_HEADER_SIZE + 12] ^= 0x80;
        let err = ZeroParseImageView::mount(&corrupted).unwrap_err();
        assert!(matches!(err, ZeroParseError::ChecksumMismatch { .. }));
    }
}
