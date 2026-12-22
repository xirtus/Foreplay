//! Minimal static glTF 2.0 binary reader for the SupraSurfer car and weapon
//! models.
//!
//! `foreplay_assets::glb` (the engine loader, via the `gltf` crate) refuses
//! files that *require* `EXT_meshopt_compression` / `KHR_mesh_quantization` /
//! `EXT_texture_webp`, and most of Andreas's prepared models use all three.
//! This reader handles exactly what those files need: meshopt vertex (v0/v1)
//! and index (v0/v1) codecs with the octahedral / quaternion / exponential
//! filters, quantised and normalised accessors, node hierarchies, rest-pose
//! skinning (first-person weapon rigs), vertex colours, the `_PAINT` mask
//! and PBR textures (PNG / JPEG / WebP) decoded to RGBA8 once per file.
//!
//! Everything comes out flattened into model space: one [`Prim`] per glTF
//! primitive with positions / normals already transformed by its node.

use crate::play::Texture;
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// A PBR metallic-roughness material.
#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    /// `alphaMode: BLEND`.
    pub blend: bool,
    pub albedo: Option<Texture>,
    pub normal: Option<Texture>,
    pub metal_rough: Option<Texture>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color: [1.0; 4],
            metallic: 1.0,
            roughness: 1.0,
            emissive: [0.0; 3],
            blend: false,
            albedo: None,
            normal: None,
            metal_rough: None,
        }
    }
}

/// One triangle primitive in model space.
#[derive(Clone, Debug, Default)]
pub struct Prim {
    /// Index of the node that instanced it.
    pub node: usize,
    /// Names of the node and its ancestors, innermost first (e.g.
    /// `["Tire", "", "Wheel FL", "bronco"]`).
    pub path: Vec<String>,
    pub material: Material,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    /// `COLOR_0` (linear RGBA), if present.
    pub colors: Option<Vec<[f32; 4]>>,
    /// `_PAINT` mask (1 = body paint), if present.
    pub paint: Option<Vec<f32>>,
    pub indices: Vec<u32>,
}

impl Prim {
    /// Is any ancestor (or the node itself) named like `pat` (case-insensitive substring)?
    #[must_use]
    pub fn path_has(&self, pat: &str) -> bool {
        let p = pat.to_ascii_lowercase();
        self.path.iter().any(|n| n.to_ascii_lowercase().contains(&p))
    }
}

/// A node of the scene graph (rest pose).
#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub parent: Option<usize>,
    pub world: Mat4,
}

/// A decoded model.
#[derive(Clone, Debug, Default)]
pub struct Model {
    pub prims: Vec<Prim>,
    pub nodes: Vec<Node>,
}

impl Model {
    /// Model-space bounds of every primitive (min, max).
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for p in &self.prims {
            for v in &p.positions {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        (lo, hi)
    }
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.prims.iter().map(|p| p.indices.len() / 3).sum()
    }
    /// The node named exactly `name`.
    #[must_use]
    pub fn node(&self, name: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.name == name)
    }
}

/// Load (once per path per process) a `.glb` file.
pub fn load_cached(path: &Path) -> Result<Arc<Model>, String> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Model>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(m) = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path) {
        return Ok(m.clone());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let m = Arc::new(parse_glb(&bytes).map_err(|e| format!("{}: {e}", path.display()))?);
    cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(path.to_path_buf(), m.clone());
    Ok(m)
}

fn u32le(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| "truncated".to_string())
}

fn num(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize)
}

fn fnum(v: &Value, k: &str, d: f32) -> f32 {
    v.get(k).and_then(Value::as_f64).map_or(d, |x| x as f32)
}

fn farr<const N: usize>(v: Option<&Value>, d: [f32; N]) -> [f32; N] {
    let mut out = d;
    if let Some(a) = v.and_then(Value::as_array) {
        for (o, x) in out.iter_mut().zip(a) {
            *o = x.as_f64().unwrap_or(0.0) as f32;
        }
    }
    out
}

/// Parse a binary glTF.
pub fn parse_glb(bytes: &[u8]) -> Result<Model, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("not a GLB".into());
    }
    let json_len = u32le(bytes, 12)? as usize;
    if u32le(bytes, 16)? != 0x4E4F_534A {
        return Err("first chunk is not JSON".into());
    }
    let json: Value = serde_json::from_slice(bytes.get(20..20 + json_len).ok_or("truncated JSON")?).map_err(|e| e.to_string())?;
    let mut bin: &[u8] = &[];
    let o = 20 + json_len;
    if bytes.len() >= o + 8 && u32le(bytes, o + 4)? == 0x004E_4942 {
        let l = u32le(bytes, o)? as usize;
        bin = bytes.get(o + 8..o + 8 + l).ok_or("truncated BIN")?;
    }
    Doc::new(&json, bin)?.model()
}

struct Doc<'a> {
    j: &'a Value,
    bin: &'a [u8],
    /// Decoded (meshopt) or borrowed bytes per buffer view.
    views: Vec<Option<Arc<Vec<u8>>>>,
    images: Vec<Option<Texture>>,
}

impl<'a> Doc<'a> {
    fn new(j: &'a Value, bin: &'a [u8]) -> Result<Self, String> {
        let n = j.get("bufferViews").and_then(Value::as_array).map_or(0, Vec::len);
        Ok(Self { j, bin, views: vec![None; n], images: Vec::new() })
    }

    fn arr(&self, k: &str) -> &'a [Value] {
        self.j.get(k).and_then(Value::as_array).map_or(&[], Vec::as_slice)
    }

    fn buffer(&self, i: usize) -> Result<&'a [u8], String> {
        let b = self.arr("buffers").get(i).ok_or("bad buffer")?;
        if b.get("uri").is_some() {
            return Err("external / data-URI buffers are not supported".into());
        }
        if b.pointer("/extensions/EXT_meshopt_compression/fallback").and_then(Value::as_bool) == Some(true) {
            return Ok(&[]);
        }
        Ok(self.bin)
    }

    /// Bytes of a buffer view (meshopt views are decoded).
    fn view(&mut self, i: usize) -> Result<Arc<Vec<u8>>, String> {
        if let Some(v) = &self.views[i] {
            return Ok(v.clone());
        }
        let bv = self.arr("bufferViews").get(i).ok_or("bad bufferView")?;
        let out = if let Some(e) = bv.pointer("/extensions/EXT_meshopt_compression") {
            let buf = self.buffer(num(e, "buffer").unwrap_or(0))?;
            let off = num(e, "byteOffset").unwrap_or(0);
            let len = num(e, "byteLength").ok_or("meshopt: no byteLength")?;
            let src = buf.get(off..off + len).ok_or("meshopt: view out of range")?;
            let stride = num(e, "byteStride").ok_or("meshopt: no byteStride")?;
            let count = num(e, "count").ok_or("meshopt: no count")?;
            let mode = e.get("mode").and_then(Value::as_str).unwrap_or("ATTRIBUTES");
            let mut dst = vec![0u8; stride * count];
            match mode {
                "ATTRIBUTES" => super::meshopt::decode_vertex_buffer(&mut dst, count, stride, src)?,
                "TRIANGLES" => super::meshopt::decode_index_buffer(&mut dst, count, stride, src)?,
                "INDICES" => super::meshopt::decode_index_sequence(&mut dst, count, stride, src)?,
                m => return Err(format!("meshopt mode {m}")),
            }
            match e.get("filter").and_then(Value::as_str).unwrap_or("NONE") {
                "NONE" => {}
                "OCTAHEDRAL" => super::meshopt::filter_oct(&mut dst, count, stride),
                "QUATERNION" => super::meshopt::filter_quat(&mut dst, count, stride),
                "EXPONENTIAL" => super::meshopt::filter_exp(&mut dst, count, stride),
                f => return Err(format!("meshopt filter {f}")),
            }
            dst
        } else {
            let buf = self.buffer(num(bv, "buffer").unwrap_or(0))?;
            let off = num(bv, "byteOffset").unwrap_or(0);
            let len = num(bv, "byteLength").ok_or("bufferView: no byteLength")?;
            buf.get(off..off + len).ok_or("bufferView out of range")?.to_vec()
        };
        let a = Arc::new(out);
        self.views[i] = Some(a.clone());
        Ok(a)
    }

    /// Read an accessor as `n` floats per element (normalised integers mapped to [-1, 1] / [0, 1]).
    fn accessor(&mut self, i: usize) -> Result<(Vec<f32>, usize), String> {
        let a = self.arr("accessors").get(i).ok_or("bad accessor")?.clone();
        let count = num(&a, "count").unwrap_or(0);
        let comps = match a.get("type").and_then(Value::as_str).unwrap_or("SCALAR") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" | "MAT2" => 4,
            "MAT3" => 9,
            "MAT4" => 16,
            t => return Err(format!("accessor type {t}")),
        };
        let ct = num(&a, "componentType").unwrap_or(5126);
        let csize = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            c => return Err(format!("componentType {c}")),
        };
        let norm = a.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        let mut out = vec![0.0f32; count * comps];
        let Some(bvi) = num(&a, "bufferView") else { return Ok((out, comps)) };
        let data = self.view(bvi)?;
        let bv = &self.arr("bufferViews")[bvi];
        let stride = bv
            .pointer("/extensions/EXT_meshopt_compression/byteStride")
            .and_then(Value::as_u64)
            .or_else(|| bv.get("byteStride").and_then(Value::as_u64))
            .map_or(comps * csize, |s| s as usize);
        let base = num(&a, "byteOffset").unwrap_or(0);
        // matrices of 1- and 2-byte components pad each column to 4 bytes; not used here
        for e in 0..count {
            for c in 0..comps {
                let o = base + e * stride + c * csize;
                let s = data.get(o..o + csize).ok_or("accessor out of range")?;
                out[e * comps + c] = match ct {
                    5120 => {
                        let v = f32::from(s[0] as i8);
                        if norm { (v / 127.0).max(-1.0) } else { v }
                    }
                    5121 => {
                        let v = f32::from(s[0]);
                        if norm { v / 255.0 } else { v }
                    }
                    5122 => {
                        let v = f32::from(i16::from_le_bytes([s[0], s[1]]));
                        if norm { (v / 32767.0).max(-1.0) } else { v }
                    }
                    5123 => {
                        let v = f32::from(u16::from_le_bytes([s[0], s[1]]));
                        if norm { v / 65535.0 } else { v }
                    }
                    5125 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32,
                    _ => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                };
            }
        }
        Ok((out, comps))
    }

    fn indices(&mut self, i: usize) -> Result<Vec<u32>, String> {
        // read integer indices exactly (u32 through f32 would lose precision past 2^24)
        let a = self.arr("accessors").get(i).ok_or("bad accessor")?.clone();
        let count = num(&a, "count").unwrap_or(0);
        let ct = num(&a, "componentType").unwrap_or(5125);
        let bvi = num(&a, "bufferView").ok_or("indices without bufferView")?;
        let data = self.view(bvi)?;
        let base = num(&a, "byteOffset").unwrap_or(0);
        let cs = match ct {
            5121 => 1,
            5123 => 2,
            _ => 4,
        };
        (0..count)
            .map(|k| {
                let o = base + k * cs;
                let s = data.get(o..o + cs).ok_or_else(|| "index out of range".to_string())?;
                Ok(match cs {
                    1 => u32::from(s[0]),
                    2 => u32::from(u16::from_le_bytes([s[0], s[1]])),
                    _ => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                })
            })
            .collect()
    }

    fn decode_images(&mut self) -> Result<(), String> {
        let imgs = self.arr("images").to_vec();
        let mut out = Vec::with_capacity(imgs.len());
        for im in imgs {
            let tex = match num(&im, "bufferView") {
                Some(bv) => {
                    let bytes = self.view(bv)?;
                    image::load_from_memory(&bytes).ok().map(|i| {
                        let mut i = i.to_rgba8();
                        if i.width() > 2048 || i.height() > 2048 {
                            let s = 2048.0 / i.width().max(i.height()) as f32;
                            i = image::imageops::resize(&i, (i.width() as f32 * s) as u32, (i.height() as f32 * s) as u32, image::imageops::FilterType::Triangle);
                        }
                        Arc::new(i)
                    })
                }
                None => None,
            };
            out.push(tex);
        }
        self.images = out;
        Ok(())
    }

    fn texture(&self, info: Option<&Value>) -> Option<Texture> {
        let ti = num(info?, "index")?;
        let t = self.arr("textures").get(ti)?;
        let src = t.pointer("/extensions/EXT_texture_webp/source").and_then(Value::as_u64).map(|x| x as usize).or_else(|| num(t, "source"))?;
        self.images.get(src).cloned().flatten()
    }

    fn material(&self, i: Option<usize>) -> Material {
        let Some(m) = i.and_then(|i| self.arr("materials").get(i)) else { return Material::default() };
        let pbr = m.get("pbrMetallicRoughness");
        let get = |k: &str| pbr.and_then(|p| p.get(k));
        let mut emissive = farr(m.get("emissiveFactor"), [0.0; 3]);
        if let Some(s) = m.pointer("/extensions/KHR_materials_emissive_strength/emissiveStrength").and_then(Value::as_f64) {
            emissive = emissive.map(|e| e * s as f32);
        }
        Material {
            name: m.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
            base_color: farr(get("baseColorFactor"), [1.0; 4]),
            metallic: pbr.map_or(1.0, |p| fnum(p, "metallicFactor", 1.0)),
            roughness: pbr.map_or(1.0, |p| fnum(p, "roughnessFactor", 1.0)),
            emissive,
            blend: m.get("alphaMode").and_then(Value::as_str) == Some("BLEND"),
            albedo: self.texture(get("baseColorTexture")),
            normal: self.texture(m.get("normalTexture")),
            metal_rough: self.texture(get("metallicRoughnessTexture")),
        }
    }

    fn model(mut self) -> Result<Model, String> {
        self.decode_images()?;
        let jn = self.arr("nodes").to_vec();
        let mut parent = vec![None; jn.len()];
        for (i, n) in jn.iter().enumerate() {
            for c in n.get("children").and_then(Value::as_array).into_iter().flatten() {
                if let Some(c) = c.as_u64() {
                    if let Some(p) = parent.get_mut(c as usize) {
                        *p = Some(i);
                    }
                }
            }
        }
        let local: Vec<Mat4> = jn
            .iter()
            .map(|n| {
                if let Some(m) = n.get("matrix") {
                    Mat4::from_cols_array(&farr(Some(m), [0.0; 16]))
                } else {
                    let t = farr(n.get("translation"), [0.0; 3]);
                    let r = farr(n.get("rotation"), [0.0, 0.0, 0.0, 1.0]);
                    let s = farr(n.get("scale"), [1.0; 3]);
                    Mat4::from_scale_rotation_translation(Vec3::from(s), Quat::from_array(r).normalize(), Vec3::from(t))
                }
            })
            .collect();
        let mut world = vec![None; jn.len()];
        fn resolve(i: usize, parent: &[Option<usize>], local: &[Mat4], world: &mut [Option<Mat4>], depth: usize) -> Mat4 {
            if let Some(w) = world[i] {
                return w;
            }
            let w = match parent[i] {
                Some(p) if depth < 256 => resolve(p, parent, local, world, depth + 1) * local[i],
                _ => local[i],
            };
            world[i] = Some(w);
            w
        }
        for i in 0..jn.len() {
            resolve(i, &parent, &local, &mut world, 0);
        }
        let world: Vec<Mat4> = world.into_iter().map(|w| w.unwrap_or(Mat4::IDENTITY)).collect();
        let names: Vec<String> = jn.iter().map(|n| n.get("name").and_then(Value::as_str).unwrap_or("").to_string()).collect();
        let nodes: Vec<Node> = (0..jn.len()).map(|i| Node { name: names[i].clone(), parent: parent[i], world: world[i] }).collect();

        let meshes = self.arr("meshes").to_vec();
        let skins = self.arr("skins").to_vec();
        let mut prims = Vec::new();
        for (ni, n) in jn.iter().enumerate() {
            let Some(mi) = num(n, "mesh") else { continue };
            let Some(mesh) = meshes.get(mi) else { continue };
            let mut path = Vec::new();
            let mut cur = Some(ni);
            while let Some(c) = cur {
                path.push(names[c].clone());
                cur = parent[c];
                if path.len() > 64 {
                    break;
                }
            }
            // rest-pose skin matrices
            let skin_mats: Option<Vec<Mat4>> = match num(n, "skin").and_then(|s| skins.get(s)) {
                Some(sk) => {
                    let joints: Vec<usize> = sk.get("joints").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect()).unwrap_or_default();
                    let ibm = match num(sk, "inverseBindMatrices") {
                        Some(a) => self.accessor(a)?.0,
                        None => Vec::new(),
                    };
                    Some(
                        joints
                            .iter()
                            .enumerate()
                            .map(|(k, &j)| {
                                let ib = ibm.get(k * 16..k * 16 + 16).map_or(Mat4::IDENTITY, Mat4::from_cols_slice);
                                world.get(j).copied().unwrap_or(Mat4::IDENTITY) * ib
                            })
                            .collect(),
                    )
                }
                None => None,
            };
            for p in mesh.get("primitives").and_then(Value::as_array).into_iter().flatten() {
                if num(p, "mode").unwrap_or(4) != 4 {
                    continue;
                }
                let at = |k: &str| p.get("attributes").and_then(|a| num(a, k));
                let Some(pa) = at("POSITION") else { continue };
                let (pos, _) = self.accessor(pa)?;
                let nv = pos.len() / 3;
                let nrm = match at("NORMAL") {
                    Some(a) => Some(self.accessor(a)?.0),
                    None => None,
                };
                let uvs = match at("TEXCOORD_0") {
                    Some(a) => self.accessor(a)?.0.chunks(2).map(|c| [c[0], c[1]]).collect(),
                    None => vec![[0.0; 2]; nv],
                };
                let colors = match at("COLOR_0") {
                    Some(a) => {
                        let (c, k) = self.accessor(a)?;
                        Some(c.chunks(k).map(|c| [c[0], c[1], c[2], if k == 4 { c[3] } else { 1.0 }]).collect())
                    }
                    None => None,
                };
                let paint = match at("_PAINT") {
                    Some(a) => Some(self.accessor(a)?.0),
                    None => None,
                };
                let indices = match num(p, "indices") {
                    Some(a) => self.indices(a)?,
                    None => (0..nv as u32).collect(),
                };
                let mut positions: Vec<Vec3> = pos.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
                let mut normals: Vec<Vec3> = match &nrm {
                    Some(nn) => nn.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect(),
                    None => vec![Vec3::Y; nv],
                };
                let skinned = match (&skin_mats, at("JOINTS_0"), at("WEIGHTS_0")) {
                    (Some(sm), Some(ja), Some(wa)) if std::env::var_os("FP_GLB_NOSKIN").is_none() => {
                        let (js, jk) = self.accessor(ja)?;
                        let (ws, wk) = self.accessor(wa)?;
                        for v in 0..nv {
                            let mut m = Mat4::ZERO;
                            let mut tw = 0.0;
                            for k in 0..jk.min(wk) {
                                let w = ws[v * wk + k];
                                if w > 0.0 {
                                    let j = js[v * jk + k] as usize;
                                    m += sm.get(j).copied().unwrap_or(Mat4::IDENTITY) * w;
                                    tw += w;
                                }
                            }
                            if tw > 1e-6 {
                                m *= 1.0 / tw;
                                positions[v] = m.transform_point3(positions[v]);
                                normals[v] = (Mat3::from_mat4(m) * normals[v]).normalize_or(Vec3::Y);
                            }
                        }
                        true
                    }
                    _ => false,
                };
                if !skinned {
                    let m = world[ni];
                    let nm = Mat3::from_mat4(m).inverse().transpose();
                    for v in &mut positions {
                        *v = m.transform_point3(*v);
                    }
                    for v in &mut normals {
                        *v = (nm * *v).normalize_or(Vec3::Y);
                    }
                }
                let mut indices = indices;
                if !skinned && world[ni].determinant() < 0.0 {
                    for t in indices.chunks_exact_mut(3) {
                        t.swap(1, 2);
                    }
                }
                if indices.iter().any(|&i| i as usize >= nv) {
                    return Err("index out of range".into());
                }
                prims.push(Prim {
                    node: ni,
                    path: path.clone(),
                    material: self.material(num(p, "material")),
                    positions,
                    normals,
                    uvs,
                    colors,
                    paint,
                    indices,
                });
            }
        }
        Ok(Model { prims, nodes })
    }
}
