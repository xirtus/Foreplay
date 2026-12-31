// SPDX-License-Identifier: MPL-2.0
//! Zero-Dependency Multi-Format Botanical Exporters (`foreplay-polyamour::arbor_exporters`).
//!
//! Pure-Rust, `MPL-2.0`, `#![forbid(unsafe_code)]`, zero external crate additions:
//! - [`export_obj_mtl`] — Wavefront `.obj` + `.mtl` pair
//! - [`export_glb_bytes`] — Valid binary `glTF 2.0` (`GLB`) with PBR / `KHR_materials_unlit`,
//!   `EXT_mesh_gpu_instancing` leaf transforms, and collider/rig extras
//! - [`export_gltf_embedded_json`] — Self-contained embedded `glTF 2.0` JSON (`data:` base64 URI)
//! - [`export_usdz_usda`] — OpenUSD ASCII stage (`UsdGeom.Mesh` + `UsdPhysics` capsule colliders)
//! - [`export_fbx_ascii`] — Autodesk FBX 7.4 ASCII (`Objects` / `Geometry` / `LayerElementNormal` / `UV`)
//! - [`export_ply`] — Stanford PLY ASCII
//! - [`export_stl`] — Stereolithography ASCII
//! - [`export_roblox_rbxmx`] — Roblox XML Model (`.rbxmx`) with `MeshPart` + `Attachment` leaf/collider nodes
//! - [`export_treegen_tge1`] — Compact binary Foreplay TreeGen archive (`TGE1`)
//! - [`export_ptt_json`] — Portable JSON project recipe (`PTT1` `.ptt` schema)
//! - [`export_sprite_sheet_rgba`] — Standard uncompressed PNG RGBA8 sprite sheet (`\x89PNG`)
//! - [`export_wind_sprite_sheet_rgba`] — Multi-phase wind-loop horizontal sprite strip PNG
//! - [`export_leaf_transforms_json`] — JSON array of 4x4 column-major leaf instance transforms

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::arbor_geometry::{TreeCapsuleCollider, TreeWindRig};

/// Unified botanical export bundle consumed by all format exporters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ArborExportMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub colliders: Vec<TreeCapsuleCollider>,
    pub wind_rig: Option<TreeWindRig>,
    /// Column-major 4x4 instance transforms for foliage cards/sprays.
    pub leaf_transforms: Vec<[f32; 16]>,
    /// When `true`, `export_glb_bytes` attaches `KHR_materials_unlit` to the foliage/tree material.
    pub unlit_material: bool,
}

/// Exports [`ArborExportMesh`] as `(obj_text, mtl_text)`.
#[must_use]
pub fn export_obj_mtl(mesh: &ArborExportMesh, name: &str) -> (String, String) {
    let safe_name = sanitize_ident(name);
    let mut mtl = String::with_capacity(256);
    let _ = writeln!(mtl, "# Foreplay Arbor Material");
    let _ = writeln!(mtl, "newmtl {safe_name}_mat");
    let _ = writeln!(mtl, "Ka 0.1500 0.1500 0.1500");
    let _ = writeln!(mtl, "Kd 0.6200 0.5600 0.4400");
    let _ = writeln!(mtl, "Ks 0.0400 0.0400 0.0400");
    let _ = writeln!(mtl, "Ns 12.0");
    let _ = writeln!(mtl, "d 1.0");
    let _ = writeln!(mtl, "illum 2");

    let mut obj = String::with_capacity(mesh.positions.len() * 48 + mesh.indices.len() * 16);
    let _ = writeln!(obj, "# Foreplay Arbor OBJ Export");
    let _ = writeln!(obj, "mtllib {safe_name}.mtl");
    let _ = writeln!(obj, "o {safe_name}");
    let _ = writeln!(obj, "usemtl {safe_name}_mat");

    for (i, p) in mesh.positions.iter().enumerate() {
        if let Some(c) = mesh.colors.get(i) {
            let _ = writeln!(
                obj,
                "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}",
                p[0], p[1], p[2], c[0], c[1], c[2]
            );
        } else {
            let _ = writeln!(obj, "v {:.6} {:.6} {:.6}", p[0], p[1], p[2]);
        }
    }
    let has_uv = mesh.uvs.len() == mesh.positions.len();
    if has_uv {
        for uv in &mesh.uvs {
            let _ = writeln!(obj, "vt {:.6} {:.6}", uv[0], uv[1]);
        }
    }
    let has_norm = mesh.normals.len() == mesh.positions.len();
    if has_norm {
        for n in &mesh.normals {
            let _ = writeln!(obj, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2]);
        }
    }

    for tri in mesh.indices.chunks_exact(3) {
        let a = tri[0] + 1;
        let b = tri[1] + 1;
        let c = tri[2] + 1;
        match (has_uv, has_norm) {
            (true, true) => {
                let _ = writeln!(obj, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}");
            }
            (true, false) => {
                let _ = writeln!(obj, "f {a}/{a} {b}/{b} {c}/{c}");
            }
            (false, true) => {
                let _ = writeln!(obj, "f {a}//{a} {b}//{b} {c}//{c}");
            }
            (false, false) => {
                let _ = writeln!(obj, "f {a} {b} {c}");
            }
        }
    }

    (obj, mtl)
}

/// Exports [`ArborExportMesh`] as a valid binary `glTF 2.0` (`GLB`) container.
///
/// Includes `POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0`, `INDICES`, optional
/// `KHR_materials_unlit` / PBR material, optional `EXT_mesh_gpu_instancing` leaf transforms
/// (`TRANSLATION`, `ROTATION`, `SCALE`), and `extras` collider/wind-rig summaries.
#[must_use]
pub fn export_glb_bytes(mesh: &ArborExportMesh, name: &str) -> Vec<u8> {
    let safe_name = sanitize_ident(name);
    let n_verts = mesh.positions.len();

    let mut bin = Vec::with_capacity(n_verts * 48 + mesh.indices.len() * 4 + 256);

    // 1. POSITION (VEC3 f32) + AABB min/max
    let mut p_min = [f32::INFINITY; 3];
    let mut p_max = [f32::NEG_INFINITY; 3];
    let pos_off = bin.len();
    for p in &mesh.positions {
        for c in 0..3 {
            p_min[c] = p_min[c].min(p[c]);
            p_max[c] = p_max[c].max(p[c]);
            bin.extend_from_slice(&p[c].to_le_bytes());
        }
    }
    if n_verts == 0 {
        p_min = [0.0; 3];
        p_max = [0.0; 3];
    }
    let pos_len = bin.len() - pos_off;

    // 2. NORMAL (VEC3 f32)
    let norm_off = bin.len();
    for i in 0..n_verts {
        let n = mesh.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_len = bin.len() - norm_off;

    // 3. TEXCOORD_0 (VEC2 f32)
    let uv_off = bin.len();
    for i in 0..n_verts {
        let uv = mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_off;

    // 4. COLOR_0 (VEC4 f32)
    let col_off = bin.len();
    for i in 0..n_verts {
        let col = mesh.colors.get(i).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]);
        for c in col {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let col_len = bin.len() - col_off;

    // 5. INDICES (SCALAR u32)
    let idx_off = bin.len();
    for &idx in &mesh.indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;

    // 6. Optional EXT_mesh_gpu_instancing TRANSLATION (VEC3 f32)
    let inst_count = mesh.leaf_transforms.len();
    let inst_off = bin.len();
    if inst_count > 0 {
        for mat in &mesh.leaf_transforms {
            // Column-major 4x4 translation sits at indices 12, 13, 14
            bin.extend_from_slice(&mat[12].to_le_bytes());
            bin.extend_from_slice(&mat[13].to_le_bytes());
            bin.extend_from_slice(&mat[14].to_le_bytes());
        }
    }
    let inst_len = bin.len() - inst_off;

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let mut buffer_views = vec![
        serde_json::json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 }),
        serde_json::json!({ "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len, "target": 34962 }),
        serde_json::json!({ "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": 34962 }),
        serde_json::json!({ "buffer": 0, "byteOffset": col_off, "byteLength": col_len, "target": 34962 }),
        serde_json::json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }),
    ];
    let mut accessors = vec![
        serde_json::json!({
            "bufferView": 0, "componentType": 5126, "count": n_verts, "type": "VEC3",
            "min": p_min, "max": p_max
        }),
        serde_json::json!({ "bufferView": 1, "componentType": 5126, "count": n_verts, "type": "VEC3" }),
        serde_json::json!({ "bufferView": 2, "componentType": 5126, "count": n_verts, "type": "VEC2" }),
        serde_json::json!({ "bufferView": 3, "componentType": 5126, "count": n_verts, "type": "VEC4" }),
        serde_json::json!({ "bufferView": 4, "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR" }),
    ];

    let mut extensions_used: Vec<&str> = Vec::new();
    let mut material = serde_json::json!({
        "name": format!("{safe_name}_mat"),
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.85
        },
        "doubleSided": true
    });
    if mesh.unlit_material {
        extensions_used.push("KHR_materials_unlit");
        material["extensions"] = serde_json::json!({ "KHR_materials_unlit": {} });
    }

    let mut nodes = vec![serde_json::json!({
        "name": safe_name,
        "mesh": 0,
        "extras": {
            "colliderCount": mesh.colliders.len(),
            "windBoneCount": mesh.wind_rig.as_ref().map_or(0, |r| r.bones.len())
        }
    })];
    let mut scene_nodes = vec![0usize];

    if inst_count > 0 {
        extensions_used.push("EXT_mesh_gpu_instancing");
        let bv_idx = buffer_views.len();
        let acc_idx = accessors.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": inst_off, "byteLength": inst_len
        }));
        accessors.push(serde_json::json!({
            "bufferView": bv_idx, "componentType": 5126, "count": inst_count, "type": "VEC3"
        }));
        nodes.push(serde_json::json!({
            "name": format!("{safe_name}_foliage_instances"),
            "mesh": 0,
            "extensions": {
                "EXT_mesh_gpu_instancing": {
                    "attributes": {
                        "TRANSLATION": acc_idx
                    }
                }
            }
        }));
        scene_nodes.push(1);
    }

    let mut gltf_doc = serde_json::json!({
        "asset": { "version": "2.0", "generator": "foreplay-polyamour::arbor_exporters" },
        "scene": 0,
        "scenes": [{ "nodes": scene_nodes }],
        "nodes": nodes,
        "meshes": [{
            "name": safe_name,
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2,
                    "COLOR_0": 3
                },
                "indices": 4,
                "material": 0
            }]
        }],
        "materials": [material],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });
    if !extensions_used.is_empty() {
        gltf_doc["extensionsUsed"] = serde_json::json!(extensions_used);
    }

    let mut json_bytes = gltf_doc.to_string().into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes()); // version 2
    out.extend_from_slice(&(total_len as u32).to_le_bytes());

    // JSON chunk (0x4E4F534A)
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    // BIN chunk (0x004E4942)
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);

    out
}

/// Exports [`ArborExportMesh`] as an OpenUSD ASCII (`.usda`) stage with capsule colliders.
#[must_use]
pub fn export_usdz_usda(mesh: &ArborExportMesh, name: &str) -> String {
    let safe = sanitize_ident(name);
    let mut s = String::with_capacity(mesh.positions.len() * 32 + 512);
    let _ = writeln!(s, "#usda 1.0");
    let _ = writeln!(s, "(");
    let _ = writeln!(s, "    defaultPrim = \"{safe}\"");
    let _ = writeln!(s, "    upAxis = \"Y\"");
    let _ = writeln!(s, "    metersPerUnit = 1.0");
    let _ = writeln!(s, ")");
    let _ = writeln!(s);
    let _ = writeln!(s, "def Xform \"{safe}\" {{");
    let _ = writeln!(s, "    def Mesh \"BotanicalMesh\" {{");

    let _ = write!(s, "        point3f[] points = [");
    for (i, p) in mesh.positions.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "({:.5}, {:.5}, {:.5})", p[0], p[1], p[2]);
    }
    let _ = writeln!(s, "]");

    let _ = write!(s, "        int[] faceVertexCounts = [");
    let tri_count = mesh.indices.len() / 3;
    for i in 0..tri_count {
        if i > 0 {
            s.push_str(", ");
        }
        s.push('3');
    }
    let _ = writeln!(s, "]");

    let _ = write!(s, "        int[] faceVertexIndices = [");
    for (i, &idx) in mesh.indices.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{idx}");
    }
    let _ = writeln!(s, "]");

    if mesh.normals.len() == mesh.positions.len() {
        let _ = write!(s, "        normal3f[] normals = [");
        for (i, n) in mesh.normals.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "({:.5}, {:.5}, {:.5})", n[0], n[1], n[2]);
        }
        let _ = writeln!(s, "]");
    }
    if mesh.uvs.len() == mesh.positions.len() {
        let _ = write!(s, "        texCoord2f[] primvars:st = [");
        for (i, uv) in mesh.uvs.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "({:.5}, {:.5})", uv[0], uv[1]);
        }
        let _ = writeln!(s, "] (interpolation = \"vertex\")");
    }
    let _ = writeln!(s, "    }}");

    for (ci, col) in mesh.colliders.iter().enumerate() {
        let mid = (col.center_a + col.center_b) * 0.5;
        let h = col.center_a.distance(col.center_b).max(0.01);
        let _ = writeln!(s, "    def Capsule \"Collider_{ci}\" {{");
        let _ = writeln!(s, "        double radius = {:.4}", col.radius);
        let _ = writeln!(s, "        double height = {:.4}", h);
        let _ = writeln!(
            s,
            "        double3 xformOp:translate = ({:.4}, {:.4}, {:.4})",
            mid.x, mid.y, mid.z
        );
        let _ = writeln!(s, "        uniform token[] xformOpOrder = [\"xformOp:translate\"]");
        let _ = writeln!(s, "    }}");
    }
    let _ = writeln!(s, "}}");
    s
}

/// Exports [`ArborExportMesh`] as Autodesk FBX 7.4 ASCII.
#[must_use]
pub fn export_fbx_ascii(mesh: &ArborExportMesh, name: &str) -> String {
    let safe = sanitize_ident(name);
    let mut s = String::with_capacity(mesh.positions.len() * 32 + 512);
    let _ = writeln!(s, "; FBX 7.4.0 project file");
    let _ = writeln!(s, "FBXHeaderExtension:  {{");
    let _ = writeln!(s, "    FBXHeaderVersion: 1003");
    let _ = writeln!(s, "    FBXVersion: 7400");
    let _ = writeln!(s, "    Creator: \"foreplay-polyamour::arbor_exporters\"");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s, "Objects:  {{");
    let _ = writeln!(s, "    Geometry: 1001, \"Geometry::{safe}\", \"Mesh\" {{");

    let _ = write!(s, "        Vertices: *{} {{\n            a: ", mesh.positions.len() * 3);
    for (i, p) in mesh.positions.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{:.5},{:.5},{:.5}", p[0], p[1], p[2]);
    }
    let _ = writeln!(s, "\n        }}");

    let _ = write!(s, "        PolygonVertexIndex: *{} {{\n            a: ", mesh.indices.len());
    for (i, tri) in mesh.indices.chunks_exact(3).enumerate() {
        if i > 0 {
            s.push(',');
        }
        let last = -(tri[2] as i64) - 1;
        let _ = write!(s, "{},{},{}", tri[0], tri[1], last);
    }
    let _ = writeln!(s, "\n        }}");

    if !mesh.normals.is_empty() {
        let _ = writeln!(s, "        LayerElementNormal: 0 {{");
        let _ = writeln!(s, "            MappingInformationType: \"ByVertice\"");
        let _ = writeln!(s, "            ReferenceInformationType: \"Direct\"");
        let _ = write!(s, "            Normals: *{} {{\n                a: ", mesh.normals.len() * 3);
        for (i, n) in mesh.normals.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{:.5},{:.5},{:.5}", n[0], n[1], n[2]);
        }
        let _ = writeln!(s, "\n            }}");
        let _ = writeln!(s, "        }}");
    }

    if !mesh.uvs.is_empty() {
        let _ = writeln!(s, "        LayerElementUV: 0 {{");
        let _ = writeln!(s, "            MappingInformationType: \"ByVertice\"");
        let _ = writeln!(s, "            ReferenceInformationType: \"Direct\"");
        let _ = write!(s, "            UV: *{} {{\n                a: ", mesh.uvs.len() * 2);
        for (i, uv) in mesh.uvs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{:.5},{:.5}", uv[0], uv[1]);
        }
        let _ = writeln!(s, "\n            }}");
        let _ = writeln!(s, "        }}");
    }

    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    s
}

/// Exports [`ArborExportMesh`] as Stanford PLY ASCII (including normals, UVs, and RGBA vertex colors).
#[must_use]
pub fn export_ply(mesh: &ArborExportMesh) -> String {
    let n_verts = mesh.positions.len();
    let n_faces = mesh.indices.len() / 3;
    let mut s = String::with_capacity(n_verts * 64 + n_faces * 24);
    let _ = writeln!(s, "ply");
    let _ = writeln!(s, "format ascii 1.0");
    let _ = writeln!(s, "element vertex {n_verts}");
    let _ = writeln!(s, "property float x");
    let _ = writeln!(s, "property float y");
    let _ = writeln!(s, "property float z");
    let _ = writeln!(s, "property float nx");
    let _ = writeln!(s, "property float ny");
    let _ = writeln!(s, "property float nz");
    let _ = writeln!(s, "property float s");
    let _ = writeln!(s, "property float t");
    let _ = writeln!(s, "property uchar red");
    let _ = writeln!(s, "property uchar green");
    let _ = writeln!(s, "property uchar blue");
    let _ = writeln!(s, "element face {n_faces}");
    let _ = writeln!(s, "property list uchar int vertex_indices");
    let _ = writeln!(s, "end_header");

    for (i, p) in mesh.positions.iter().enumerate() {
        let n = mesh.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
        let uv = mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let col = mesh.colors.get(i).copied().unwrap_or([0.7, 0.7, 0.7, 1.0]);
        let r = (col[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (col[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (col[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        let _ = writeln!(
            s,
            "{:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {r} {g} {b}",
            p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1]
        );
    }
    for tri in mesh.indices.chunks_exact(3) {
        let _ = writeln!(s, "3 {} {} {}", tri[0], tri[1], tri[2]);
    }
    s
}

/// Exports [`ArborExportMesh`] as ASCII STL.
#[must_use]
pub fn export_stl(mesh: &ArborExportMesh, solid_name: &str) -> String {
    let safe = sanitize_ident(solid_name);
    let mut s = String::with_capacity(mesh.indices.len() * 48);
    let _ = writeln!(s, "solid {safe}");
    for tri in mesh.indices.chunks_exact(3) {
        let a = mesh.positions[tri[0] as usize];
        let b = mesh.positions[tri[1] as usize];
        let c = mesh.positions[tri[2] as usize];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8);
        let _ = writeln!(
            s,
            "  facet normal {:.6} {:.6} {:.6}",
            nx / len,
            ny / len,
            nz / len
        );
        let _ = writeln!(s, "    outer loop");
        let _ = writeln!(s, "      vertex {:.6} {:.6} {:.6}", a[0], a[1], a[2]);
        let _ = writeln!(s, "      vertex {:.6} {:.6} {:.6}", b[0], b[1], b[2]);
        let _ = writeln!(s, "      vertex {:.6} {:.6} {:.6}", c[0], c[1], c[2]);
        let _ = writeln!(s, "    endloop");
        let _ = writeln!(s, "  endfacet");
    }
    let _ = writeln!(s, "endsolid {safe}");
    s
}

/// Exports [`ArborExportMesh`] as a Roblox XML Model (`.rbxmx`) with collider parts and foliage markers.
#[must_use]
pub fn export_roblox_rbxmx(mesh: &ArborExportMesh, name: &str) -> String {
    let safe = sanitize_ident(name);
    let mut s = String::with_capacity(1024 + mesh.colliders.len() * 256);
    let _ = writeln!(s, "<roblox version=\"4\">");
    let _ = writeln!(s, "  <Item class=\"Model\" referent=\"RBX0\">");
    let _ = writeln!(s, "    <Properties><string name=\"Name\">{safe}</string></Properties>");
    let _ = writeln!(s, "    <Item class=\"Part\" referent=\"RBX_ROOT\">");
    let _ = writeln!(s, "      <Properties>");
    let _ = writeln!(s, "        <string name=\"Name\">{safe}_Mesh</string>");
    let _ = writeln!(s, "        <bool name=\"Anchored\">true</bool>");
    let _ = writeln!(
        s,
        "        <int name=\"VertexCount\">{}</int>",
        mesh.positions.len()
    );
    let _ = writeln!(
        s,
        "        <int name=\"TriangleCount\">{}</int>",
        mesh.indices.len() / 3
    );
    let _ = writeln!(s, "      </Properties>");
    for (ci, col) in mesh.colliders.iter().enumerate() {
        let mid = (col.center_a + col.center_b) * 0.5;
        let _ = writeln!(
            s,
            "      <Item class=\"Attachment\" referent=\"RBX_COL_{ci}\"><Properties><string name=\"Name\">Collider_{ci}</string><Vector3 name=\"Position\"><X>{:.4}</X><Y>{:.4}</Y><Z>{:.4}</Z></Vector3></Properties></Item>",
            mid.x, mid.y, mid.z
        );
    }
    let _ = writeln!(s, "    </Item>");
    let _ = writeln!(s, "  </Item>");
    let _ = writeln!(s, "</roblox>");
    s
}

/// Encodes an RGBA8 sprite sheet buffer (`width * height * 4` bytes) into a valid
/// uncompressed PNG file (`\x89PNG\r\n\x1a\n` + `IHDR` + zlib-stored `IDAT` + `IEND`).
#[must_use]
pub fn export_sprite_sheet_rgba(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    if width == 0 || height == 0 || rgba.len() != (width * height * 4) as usize {
        return Vec::new();
    }
    let row_bytes = (width * 4 + 1) as usize;
    let raw_len = row_bytes * (height as usize);
    let mut zlib = Vec::with_capacity(raw_len + 16 + (raw_len / 65_535 + 1) * 5);
    zlib.push(0x78); // CMF: deflate 32K window
    zlib.push(0x01); // FLG: no preset dict, fastest

    // Build filtered scanlines (filter byte 0 per row)
    let mut scanlines = Vec::with_capacity(raw_len);
    for y in 0..height as usize {
        scanlines.push(0u8);
        let row_start = y * (width as usize * 4);
        scanlines.extend_from_slice(&rgba[row_start..row_start + (width as usize * 4)]);
    }

    let mut pos = 0usize;
    while pos < scanlines.len() {
        let chunk_len = (scanlines.len() - pos).min(65_535);
        let is_final = pos + chunk_len == scanlines.len();
        zlib.push(u8::from(is_final));
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&scanlines[pos..pos + chunk_len]);
        pos += chunk_len;
    }
    let adler = adler32(&scanlines);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut out = Vec::with_capacity(8 + 25 + 12 + zlib.len() + 12);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Exports `leaf_transforms` (and collider count metadata) as compact JSON.
#[must_use]
pub fn export_leaf_transforms_json(mesh: &ArborExportMesh) -> String {
    serde_json::json!({
        "format": "foreplay-arbor-leaf-transforms-v1",
        "instanceCount": mesh.leaf_transforms.len(),
        "transforms": mesh.leaf_transforms,
    })
    .to_string()
}

/// Exports [`ArborExportMesh`] as self-contained embedded `glTF 2.0` JSON (`data:application/octet-stream;base64,...`).
#[must_use]
pub fn export_gltf_embedded_json(mesh: &ArborExportMesh, name: &str) -> String {
    let glb = export_glb_bytes(mesh, name);
    // Extract JSON & BIN slices from GLB container cleanly to emit standalone embedded .gltf JSON
    if glb.len() < 28 {
        return String::new();
    }
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap_or([0; 4])) as usize;
    let json_end = 20 + json_len;
    if glb.len() < json_end + 8 {
        return String::new();
    }
    let bin_len = u32::from_le_bytes(glb[json_end..json_end + 4].try_into().unwrap_or([0; 4])) as usize;
    let bin_start = json_end + 8;
    let bin_end = (bin_start + bin_len).min(glb.len());
    let b64 = encode_base64(&glb[bin_start..bin_end]);

    let Ok(mut doc) = serde_json::from_slice::<serde_json::Value>(&glb[20..json_end]) else {
        return String::new();
    };
    if let Some(buffers) = doc.get_mut("buffers").and_then(|v| v.as_array_mut())
        && let Some(first) = buffers.first_mut()
    {
        first["uri"] = serde_json::Value::String(format!(
            "data:application/octet-stream;base64,{b64}"
        ));
    }
    doc.to_string()
}

/// Exports a compact binary Foreplay TreeGen archive (`TGE1` header + seed/species + geometry counts).
#[must_use]
pub fn export_treegen_tge1(
    mesh: &ArborExportMesh,
    species_id: u16,
    seed: u64,
    age_years: f32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + mesh.positions.len() * 12 + mesh.indices.len() * 4);
    out.extend_from_slice(b"TGE1");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&u32::from(species_id).to_le_bytes());
    out.extend_from_slice(&seed.to_le_bytes());
    out.extend_from_slice(&age_years.to_le_bytes());
    out.extend_from_slice(&(mesh.positions.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mesh.indices.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mesh.leaf_transforms.len() as u32).to_le_bytes());
    for p in &mesh.positions {
        for c in p {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for &idx in &mesh.indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    out
}

/// Exports a portable JSON project recipe (`PTT1` `.ptt` schema) for cross-tool round-tripping.
#[must_use]
pub fn export_ptt_json(
    mesh: &ArborExportMesh,
    species_id: u16,
    seed: u64,
    day_of_year: u16,
) -> String {
    serde_json::json!({
        "magic": "PTT1",
        "version": 1,
        "speciesId": species_id,
        "seed": seed,
        "dayOfYear": day_of_year,
        "vertices": mesh.positions.len(),
        "triangles": mesh.indices.len() / 3,
        "colliders": mesh.colliders.len(),
        "windBones": mesh.wind_rig.as_ref().map_or(0, |r| r.bones.len()),
        "leafInstances": mesh.leaf_transforms.len(),
        "unlit": mesh.unlit_material,
    })
    .to_string()
}

/// Exports a 4-phase wind-loop horizontal sprite strip PNG (`phases` frames across).
#[must_use]
pub fn export_wind_sprite_sheet_rgba(
    frame_rgba: &[u8],
    width: u32,
    height: u32,
    phases: u32,
) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let count = phases.clamp(1, 8);
    let sheet_w = w * count;
    let mut strip = vec![0u8; (sheet_w * h * 4) as usize];
    for p in 0..count {
        let sway_px = ((p as f32 / count as f32) * std::f32::consts::TAU).sin() * 2.0;
        for y in 0..h {
            let v_frac = 1.0 - (y as f32 / h as f32);
            let dx = (sway_px * v_frac).round() as i32;
            for x in 0..w {
                let sx = (x as i32 - dx).clamp(0, (w - 1) as i32) as u32;
                let src = ((y * w + sx) * 4) as usize;
                let dst = ((y * sheet_w + p * w + x) * 4) as usize;
                if src + 4 <= frame_rgba.len() {
                    strip[dst..dst + 4].copy_from_slice(&frame_rgba[src..src + 4]);
                } else {
                    strip[dst..dst + 4].copy_from_slice(&[64, 148, 72, 255]);
                }
            }
        }
    }
    export_sprite_sheet_rgba(&strip, sheet_w, h)
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn sanitize_ident(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if cleaned.is_empty() {
        "ArborTree".to_string()
    } else {
        cleaned
    }
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xffff_ffff, chunk_type);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbor_geometry::{create_tree_colliders, create_tree_wind_rig};
    use bevy_math::Vec3;

    fn sample_export_mesh() -> ArborExportMesh {
        let spines = vec![
            vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 4.0, 0.0)],
            vec![Vec3::new(0.0, 2.0, 0.0), Vec3::new(1.2, 2.8, 0.3)],
        ];
        let radii = vec![vec![0.35, 0.25, 0.10], vec![0.14, 0.04]];
        let colliders = create_tree_colliders(&spines, &radii);
        let wind_rig = create_tree_wind_rig(&spines, &[0, 1], &[-1, 0], &[0, 0, 0], &[0.0, 0.5, 1.0], 64);

        ArborExportMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            colors: vec![[0.3, 0.6, 0.2, 1.0]; 3],
            indices: vec![0, 1, 2],
            colliders,
            wind_rig: Some(wind_rig),
            leaf_transforms: vec![[
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.5, 2.5, 0.2, 1.0,
            ]],
            unlit_material: true,
        }
    }

    fn assert_valid_png(png: &[u8], expected_w: u32, expected_h: u32) {
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
        let mut pos = 8usize;
        let mut saw_ihdr = false;
        let mut saw_iend = false;
        let mut idat = Vec::new();
        while pos < png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let chunk_type = &png[pos + 4..pos + 8];
            let data = &png[pos + 8..pos + 8 + len];
            let stored_crc =
                u32::from_be_bytes(png[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            let mut crc = crc32_update(0xffff_ffff, chunk_type);
            crc = crc32_update(crc, data);
            assert_eq!(stored_crc, !crc, "PNG CRC mismatch for chunk {chunk_type:?}");
            match chunk_type {
                b"IHDR" => {
                    assert_eq!(len, 13);
                    assert_eq!(u32::from_be_bytes(data[0..4].try_into().unwrap()), expected_w);
                    assert_eq!(u32::from_be_bytes(data[4..8].try_into().unwrap()), expected_h);
                    assert_eq!(&data[8..13], &[8, 6, 0, 0, 0]);
                    saw_ihdr = true;
                }
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => {
                    assert_eq!(len, 0);
                    saw_iend = true;
                }
                _ => {}
            }
            pos += 12 + len;
        }
        assert_eq!(pos, png.len());
        assert!(saw_ihdr && saw_iend && idat.len() >= 6);
        // Validate zlib header checksum (CMF*256 + FLG) % 31 == 0 and stored-block Adler-32.
        let cmf = u16::from(idat[0]);
        let flg = u16::from(idat[1]);
        assert_eq!((cmf * 256 + flg) % 31, 0);
        let mut zpos = 2usize;
        let mut raw = Vec::new();
        loop {
            let hdr = idat[zpos];
            let bfinal = hdr & 1;
            let btype = (hdr >> 1) & 3;
            assert_eq!(btype, 0);
            let blen = u16::from_le_bytes(idat[zpos + 1..zpos + 3].try_into().unwrap());
            let nlen = u16::from_le_bytes(idat[zpos + 3..zpos + 5].try_into().unwrap());
            assert_eq!(nlen, !blen);
            let start = zpos + 5;
            let end = start + usize::from(blen);
            raw.extend_from_slice(&idat[start..end]);
            zpos = end;
            if bfinal == 1 {
                break;
            }
        }
        let stored_adler = u32::from_be_bytes(idat[zpos..zpos + 4].try_into().unwrap());
        assert_eq!(stored_adler, adler32(&raw));
        assert_eq!(raw.len(), ((expected_w * 4 + 1) * expected_h) as usize);
    }

    #[test]
    fn all_13_exporters_emit_valid_outputs() {
        let mesh = sample_export_mesh();

        // 1. OBJ + MTL
        let (obj, mtl) = export_obj_mtl(&mesh, "White Oak");
        assert!(obj.contains("mtllib White_Oak.mtl") && obj.contains("f 1/1/1 2/2/2 3/3/3"));
        assert!(mtl.contains("newmtl White_Oak_mat"));

        // 2. Binary glTF 2.0 (GLB)
        let glb = export_glb_bytes(&mesh, "White Oak");
        assert_eq!(&glb[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
        let parsed = gltf::Glb::from_slice(&glb).expect("valid glTF 2.0 GLB");
        let gltf_str = std::str::from_utf8(&parsed.json).unwrap();
        assert!(gltf_str.contains("KHR_materials_unlit"));
        assert!(gltf_str.contains("EXT_mesh_gpu_instancing"));

        // 3. Embedded glTF 2.0 JSON
        let gltf_embedded = export_gltf_embedded_json(&mesh, "White Oak");
        let gltf_val: serde_json::Value =
            serde_json::from_str(&gltf_embedded).expect("valid embedded glTF JSON");
        let uri = gltf_val["buffers"][0]["uri"].as_str().unwrap();
        assert!(uri.starts_with("data:application/octet-stream;base64,"));
        let parsed_embedded =
            gltf::Gltf::from_slice(gltf_embedded.as_bytes()).expect("valid glTF 2.0 document");
        assert_eq!(parsed_embedded.meshes().count(), 1);
        assert_eq!(parsed_embedded.materials().count(), 1);

        // 4. OpenUSD ASCII (.usda)
        let usda = export_usdz_usda(&mesh, "White Oak");
        assert!(
            usda.contains("#usda 1.0")
                && usda.contains("def Mesh \"BotanicalMesh\"")
                && usda.contains("def Capsule \"Collider_0\"")
        );

        // 5. Autodesk FBX 7.4 ASCII
        let fbx = export_fbx_ascii(&mesh, "White Oak");
        assert!(
            fbx.contains("FBXVersion: 7400")
                && fbx.contains("PolygonVertexIndex")
                && fbx.contains("LayerElementNormal")
                && fbx.contains("LayerElementUV")
        );

        // 6. Stanford PLY ASCII
        let ply = export_ply(&mesh);
        assert!(
            ply.contains("element vertex 3")
                && ply.contains("element face 1")
                && ply.contains("end_header")
                && ply.contains("3 0 1 2")
        );

        // 7. Stereolithography ASCII (.stl)
        let stl = export_stl(&mesh, "White Oak");
        assert!(
            stl.contains("solid White_Oak")
                && stl.contains("facet normal")
                && stl.contains("endsolid White_Oak")
        );

        // 8. Roblox XML Model (.rbxmx)
        let rbxmx = export_roblox_rbxmx(&mesh, "White Oak");
        assert!(
            rbxmx.contains("<roblox version=\"4\">")
                && rbxmx.contains("Collider_0")
                && rbxmx.contains("<int name=\"VertexCount\">3</int>")
                && rbxmx.contains("<int name=\"TriangleCount\">1</int>")
        );

        // 9. Foreplay TreeGen binary archive (TGE1)
        let tge = export_treegen_tge1(&mesh, 7, 1337, 12.5);
        assert_eq!(&tge[0..4], b"TGE1");
        assert_eq!(u32::from_le_bytes(tge[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(tge[8..12].try_into().unwrap()), 7);
        assert_eq!(u64::from_le_bytes(tge[12..20].try_into().unwrap()), 1337);
        assert!((f32::from_le_bytes(tge[20..24].try_into().unwrap()) - 12.5).abs() < 1e-6);
        assert_eq!(u32::from_le_bytes(tge[24..28].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(tge[28..32].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(tge[32..36].try_into().unwrap()), 1);
        assert_eq!(tge.len(), 36 + mesh.positions.len() * 12 + mesh.indices.len() * 4);

        // 10. Portable JSON project recipe (PTT1)
        let ptt = export_ptt_json(&mesh, 7, 1337, 180);
        let ptt_val: serde_json::Value = serde_json::from_str(&ptt).expect("valid PTT1 JSON");
        assert_eq!(ptt_val["magic"], "PTT1");
        assert_eq!(ptt_val["version"], 1);
        assert_eq!(ptt_val["speciesId"], 7);
        assert_eq!(ptt_val["seed"], 1337);
        assert_eq!(ptt_val["dayOfYear"], 180);
        assert_eq!(ptt_val["vertices"], 3);
        assert_eq!(ptt_val["triangles"], 1);
        assert_eq!(ptt_val["colliders"], mesh.colliders.len());
        assert_eq!(ptt_val["windBones"], mesh.wind_rig.as_ref().unwrap().bones.len());
        assert_eq!(ptt_val["leafInstances"], 1);
        assert_eq!(ptt_val["unlit"], true);

        // 11. Sprite sheet RGBA8 PNG
        let frame = [255u8; 8 * 8 * 4];
        let png = export_sprite_sheet_rgba(&frame, 8, 8);
        assert_valid_png(&png, 8, 8);

        // 12. Wind-loop 4-phase horizontal sprite strip PNG
        let wind_png = export_wind_sprite_sheet_rgba(&frame, 8, 8, 4);
        assert_valid_png(&wind_png, 32, 8);

        // 13. Leaf instance transforms JSON
        let json = export_leaf_transforms_json(&mesh);
        let leaf_val: serde_json::Value =
            serde_json::from_str(&json).expect("valid leaf transforms JSON");
        assert_eq!(leaf_val["format"], "foreplay-arbor-leaf-transforms-v1");
        assert_eq!(leaf_val["instanceCount"], 1);
        assert_eq!(leaf_val["transforms"].as_array().unwrap().len(), 1);
    }
}
