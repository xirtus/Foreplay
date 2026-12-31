//! glTF / GLB import: skinned meshes with their PBR textures, skeletons and
//! raw clips (geometry, skins and animation via `foreplay_assets::glb`;
//! texture images via `gltf`).

use super::skel::{Joint, Skel, Trs};
use crate::mesh::{mat, Mesh, Vertex};
use crate::play::Texture;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_assets::glb::{GlbAlphaMode, GlbAnimationProperty, GlbInterpolation, GlbTrackValues, LoadedGlbAsset};
use std::path::Path;
use std::sync::Arc;

/// Textures and factors of one glTF material.
#[derive(Clone)]
pub struct Material {
    pub name: String,
    pub albedo: Texture,
    pub normal: Option<Texture>,
    pub metal_rough: Option<Texture>,
    pub base: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub blend: bool,
}

impl std::fmt::Debug for Material {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Material")
            .field("name", &self.name)
            .field("albedo", &self.albedo.dimensions())
            .field("normal", &self.normal.as_ref().map(|t| t.dimensions()))
            .field("metal_rough", &self.metal_rough.as_ref().map(|t| t.dimensions()))
            .field("blend", &self.blend)
            .finish()
    }
}

/// Skin weights of one vertex (indices into the model's [`Skel`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Weights {
    pub j: [u16; 4],
    pub w: [f32; 4],
}

/// One draw: a bind-pose mesh (scene space) with its material and weights.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    pub mesh: Arc<Mesh>,
    /// Empty for rigid parts.
    pub weights: Vec<Weights>,
    pub material: usize,
    /// The node's scene transform (already applied to rigid parts).
    pub node_xf: Mat4,
}

/// A raw glTF clip: tracks on node indices.
#[derive(Clone, Debug)]
pub struct RawClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<RawTrack>,
}

#[derive(Clone, Debug)]
pub struct RawTrack {
    /// Joint index in the file's skeleton.
    pub joint: usize,
    pub kind: TrackKind,
    pub times: Vec<f32>,
    /// xyz (translation / scale) or xyzw (rotation).
    pub values: Vec<[f32; 4]>,
    pub step: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    T,
    R,
    S,
}

impl RawTrack {
    /// Linear (slerp for rotations) / step sampling, clamped at the ends.
    pub fn sample(&self, t: f32) -> [f32; 4] {
        let n = self.times.len();
        if n == 0 {
            return [0.0, 0.0, 0.0, 1.0];
        }
        if n == 1 || t <= self.times[0] {
            return self.values[0];
        }
        if t >= self.times[n - 1] {
            return self.values[n - 1];
        }
        let k = self.times.partition_point(|&x| x <= t).clamp(1, n - 1);
        let (t0, t1) = (self.times[k - 1], self.times[k]);
        let u = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
        let (a, b) = (self.values[k - 1], self.values[k]);
        if self.step {
            return a;
        }
        match self.kind {
            TrackKind::R => {
                let qa = Quat::from_array(a).normalize();
                let mut qb = Quat::from_array(b).normalize();
                if qa.dot(qb) < 0.0 {
                    qb = -qb;
                }
                qa.slerp(qb, u).normalize().to_array()
            }
            _ => std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u),
        }
    }
}

/// An imported file.
#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub skel: Option<Arc<Skel>>,
    /// Per skeleton joint: scene-space inverse bind matrix.
    pub inv_bind: Vec<Mat4>,
    pub parts: Vec<Part>,
    pub materials: Vec<Material>,
    pub clips: Vec<RawClip>,
}

/// Import options.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// Longest texture edge kept (4K maps are downscaled for memory).
    pub max_tex: u32,
    /// Decode textures at all (animation-only and test loads skip them).
    pub textures: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Self { max_tex: 2048, textures: true }
    }
}

/// Load a `.glb` file.
pub fn load(path: &Path, opts: Opts) -> Result<Model, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    load_bytes(&name, &bytes, opts)
}

pub fn load_bytes(name: &str, bytes: &[u8], opts: Opts) -> Result<Model, String> {
    let asset = foreplay_assets::glb::load_glb_or_gltf_bytes(bytes).map_err(|e| format!("{name}: {e}"))?;
    let textures = if opts.textures { material_textures(bytes, opts.max_tex)? } else { Vec::new() };
    Ok(build(name, &asset, textures))
}

/// (albedo, normal, metal-rough) images per material, decoded in parallel.
fn material_textures(bytes: &[u8], max_tex: u32) -> Result<Vec<[Option<Texture>; 3]>, String> {
    let g = foreplay_assets::parse_gltf_from_slice_checked(bytes).map_err(|e| e.to_string())?;
    let blob = g.blob.as_deref().unwrap_or(&[]);
    let doc = &g.document;
    let image_bytes = |img: gltf::Image| -> Option<&[u8]> {
        match img.source() {
            gltf::image::Source::View { view, .. } => {
                let o = view.offset();
                blob.get(o..o.checked_add(view.length())?)
            }
            gltf::image::Source::Uri { .. } => None,
        }
    };
    // decode each referenced image once (normal maps and data maps stay linear)
    let mut wanted: Vec<usize> = Vec::new();
    let mut slots: Vec<[Option<usize>; 3]> = Vec::new();
    for m in doc.materials() {
        let pbr = m.pbr_metallic_roughness();
        let a = pbr.base_color_texture().map(|t| t.texture().source().index());
        let n = m.normal_texture().map(|t| t.texture().source().index());
        let r = pbr.metallic_roughness_texture().map(|t| t.texture().source().index());
        for i in [a, n, r].into_iter().flatten() {
            if !wanted.contains(&i) {
                wanted.push(i);
            }
        }
        slots.push([a, n, r]);
    }
    let images: Vec<gltf::Image> = doc.images().collect();
    let srcs: Vec<(usize, Option<&[u8]>)> = wanted.iter().map(|&i| (i, images.get(i).and_then(|im| image_bytes(im.clone())))).collect();
    let decoded: Vec<(usize, Option<Texture>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = srcs
            .iter()
            .map(|&(i, b)| {
                sc.spawn(move || {
                    let img = b.and_then(|b| image::load_from_memory(b).ok()).map(|im| {
                        let mut rgba = im.to_rgba8();
                        let (w, h) = rgba.dimensions();
                        if w.max(h) > max_tex {
                            let k = max_tex as f32 / w.max(h) as f32;
                            rgba = image::imageops::resize(&rgba, ((w as f32 * k) as u32).max(1), ((h as f32 * k) as u32).max(1), image::imageops::FilterType::Triangle);
                        }
                        Arc::new(rgba)
                    });
                    (i, img)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or((usize::MAX, None))).collect()
    });
    let get = |i: Option<usize>| i.and_then(|i| decoded.iter().find(|(k, _)| *k == i).and_then(|(_, t)| t.clone()));
    Ok(slots.into_iter().map(|[a, n, r]| [get(a), get(n), get(r)]).collect())
}

fn white() -> Texture {
    static W: std::sync::OnceLock<Texture> = std::sync::OnceLock::new();
    W.get_or_init(|| Arc::new(image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 255, 255, 255])))).clone()
}

fn build(name: &str, a: &LoadedGlbAsset, textures: Vec<[Option<Texture>; 3]>) -> Model {
    let world = a.compute_node_world_matrices();
    // ---- skeleton: the first skin's joints, else every node under a hips-like node
    let joint_nodes: Vec<usize> = if let Some(s) = a.skins.first() {
        s.joints.clone()
    } else if let Some(h) = a.nodes.iter().position(|n| n.name.as_deref().is_some_and(|nm| super::skel::bone_of(&super::skel::normalise(nm)) == Some(super::skel::Bone::Hips))) {
        let mut v = vec![h];
        let mut k = 0;
        while k < v.len() {
            v.extend(a.nodes[v[k]].children.iter().copied());
            k += 1;
        }
        v
    } else {
        Vec::new()
    };
    let (skel, node_to_joint, inv_bind) = if joint_nodes.is_empty() {
        (None, vec![None; a.nodes.len()], Vec::new())
    } else {
        let mut node_to_joint = vec![None; a.nodes.len()];
        for (k, &n) in joint_nodes.iter().enumerate() {
            node_to_joint[n] = Some(k);
        }
        let joints: Vec<Joint> = joint_nodes
            .iter()
            .map(|&n| {
                let nd = &a.nodes[n];
                Joint {
                    name: nd.name.clone().unwrap_or_else(|| format!("node{n}")),
                    parent: nd.parent.and_then(|p| node_to_joint[p]),
                    rest: Trs { t: Vec3::from_array(nd.translation), r: Quat::from_array(nd.rotation).normalize(), s: Vec3::from_array(nd.scale) },
                }
            })
            .collect();
        let base: Vec<Mat4> = joint_nodes
            .iter()
            .map(|&n| match a.nodes[n].parent {
                Some(p) if node_to_joint[p].is_none() => world[p],
                Some(_) => Mat4::IDENTITY,
                None => Mat4::IDENTITY,
            })
            .collect();
        let skel = Skel::new(joints, base);
        // Skel reorders topologically: remap node -> joint by name+order
        let mut remap = vec![None; a.nodes.len()];
        let mut used = vec![false; skel.len()];
        for &n in &joint_nodes {
            let nm = a.nodes[n].name.clone().unwrap_or_else(|| format!("node{n}"));
            if let Some(k) = (0..skel.len()).find(|&k| !used[k] && skel.joints[k].name == nm) {
                used[k] = true;
                remap[n] = Some(k);
            }
        }
        // inverse binds from the skin (scene space: glTF IBMs are relative to the
        // joints' world transforms, which already include the armature)
        let mut ib = skel.rest_global.iter().map(|m| m.inverse()).collect::<Vec<_>>();
        if let Some(s) = a.skins.first() {
            for (k, m) in s.inverse_bind_mat4s().into_iter().enumerate() {
                if let Some(j) = s.joints.get(k).and_then(|&n| remap[n]) {
                    ib[j] = m;
                }
            }
        }
        (Some(Arc::new(skel)), remap, ib)
    };
    // skin joint index (per skin's joint list) -> skel joint
    let skin_map: Vec<Option<usize>> = a.skins.first().map(|s| s.joints.iter().map(|&n| node_to_joint[n]).collect()).unwrap_or_default();

    // ---- materials
    let mut materials: Vec<Material> = a
        .materials
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let tx = textures.get(i).cloned().unwrap_or([None, None, None]);
            Material {
                name: m.name.clone().unwrap_or_default(),
                albedo: tx[0].clone().unwrap_or_else(white),
                normal: tx[1].clone(),
                metal_rough: tx[2].clone(),
                base: m.base_color_factor,
                metallic: m.metallic_factor,
                roughness: m.roughness_factor,
                blend: matches!(m.alpha_mode, GlbAlphaMode::Blend),
            }
        })
        .collect();
    let default_mat = materials.len();
    materials.push(Material { name: "default".into(), albedo: white(), normal: None, metal_rough: None, base: [0.8, 0.8, 0.8, 1.0], metallic: 0.0, roughness: 0.6, blend: false });

    // ---- parts
    let mut parts = Vec::new();
    for (ni, node) in a.nodes.iter().enumerate() {
        let Some(mi) = node.mesh_index else { continue };
        let Some(gm) = a.meshes.get(mi) else { continue };
        let skinned = node.skin_index.is_some() && skel.is_some();
        let xf = world[ni];
        let nxf = bevy_math::Mat3::from_mat4(xf).inverse().transpose();
        for p in &gm.primitives {
            if p.mode != foreplay_assets::glb::GlbPrimitiveMode::Triangles || p.positions.is_empty() {
                continue;
            }
            let matx = p.material_index.unwrap_or(default_mat).min(default_mat);
            let mt = &materials[matx];
            let mut mesh = Mesh::new();
            mesh.vertices = p
                .positions
                .iter()
                .enumerate()
                .map(|(k, &pos)| {
                    let n = p.normals.get(k).copied().unwrap_or([0.0, 1.0, 0.0]);
                    let (pos, n) = if skinned { (Vec3::from(pos), Vec3::from(n)) } else { (xf.transform_point3(Vec3::from(pos)), (nxf * Vec3::from(n)).normalize_or_zero()) };
                    Vertex {
                        pos: pos.to_array(),
                        normal: n.to_array(),
                        uv: p.uvs.get(k).copied().unwrap_or([0.0, 0.0]),
                        color: mt.base,
                        mat: mat::FABRIC,
                        aux: mt.metallic,
                        wind: mt.roughness,
                        ao: 1.0,
                    }
                })
                .collect();
            mesh.indices = p.indices.clone().unwrap_or_else(|| (0..p.positions.len() as u32).collect());
            if p.normals.is_empty() {
                mesh.recompute_normals();
            }
            let weights = if skinned {
                p.joints_0
                    .iter()
                    .zip(&p.weights_0)
                    .map(|(j, w)| {
                        let mut out = Weights::default();
                        let sum: f32 = w.iter().sum::<f32>().max(1e-6);
                        for k in 0..4 {
                            out.j[k] = skin_map.get(j[k] as usize).copied().flatten().unwrap_or(0) as u16;
                            out.w[k] = w[k] / sum;
                        }
                        out
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // a skinned primitive without weights is rigid
            let weights = if weights.len() == mesh.vertices.len() { weights } else { Vec::new() };
            if skinned && weights.is_empty() {
                for v in &mut mesh.vertices {
                    v.pos = xf.transform_point3(Vec3::from(v.pos)).to_array();
                }
            }
            parts.push(Part { name: node.name.clone().or_else(|| gm.name.clone()).unwrap_or_default(), mesh: Arc::new(mesh), weights, material: matx, node_xf: xf });
        }
    }

    // ---- clips
    let clips = a
        .animations
        .iter()
        .map(|c| RawClip {
            name: c.name.clone(),
            duration: c.duration,
            tracks: c
                .tracks
                .iter()
                .filter_map(|t| {
                    let joint = node_to_joint.get(t.target_node).copied().flatten()?;
                    let (kind, vals): (TrackKind, Vec<[f32; 4]>) = match (&t.property, &t.values) {
                        (GlbAnimationProperty::Translation, GlbTrackValues::Translations(v)) => (TrackKind::T, v.iter().map(|x| [x[0], x[1], x[2], 0.0]).collect()),
                        (GlbAnimationProperty::Rotation, GlbTrackValues::Rotations(v)) => (TrackKind::R, v.clone()),
                        (GlbAnimationProperty::Scale, GlbTrackValues::Scales(v)) => (TrackKind::S, v.iter().map(|x| [x[0], x[1], x[2], 0.0]).collect()),
                        _ => return None,
                    };
                    // cubic spline: (in-tangent, value, out-tangent) per key -> keep values
                    let vals = if t.interpolation == GlbInterpolation::CubicSpline && vals.len() == t.timestamps.len() * 3 { vals.chunks(3).map(|c| c[1]).collect() } else { vals };
                    if vals.len() != t.timestamps.len() {
                        return None;
                    }
                    Some(RawTrack { joint, kind, times: t.timestamps.clone(), values: vals, step: t.interpolation == GlbInterpolation::Step })
                })
                .collect(),
        })
        .collect();
    Model { name: name.to_string(), skel, inv_bind, parts, materials, clips }
}

impl Model {
    /// Scene-space bounds of the bind pose.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for p in &self.parts {
            let (a, b) = p.mesh.bounds();
            lo = lo.min(a);
            hi = hi.max(b);
        }
        (lo, hi)
    }

    pub fn triangle_count(&self) -> usize {
        self.parts.iter().map(|p| p.mesh.indices.len() / 3).sum()
    }

    pub fn clip(&self, name: &str) -> Option<&RawClip> {
        self.clips.iter().find(|c| c.name == name)
    }

    /// All parts merged into one untextured island mesh (props such as the
    /// surfboard): glTF base colours become vertex colours on `material`.
    pub fn merged_mesh(&self, material: u32) -> Mesh {
        self.merged(material, false)
    }

    /// Like [`Self::merged_mesh`] but in the parts' own node space (drops
    /// exporter wrapper rotations such as Sketchfab's root matrix).
    pub fn merged_mesh_local(&self, material: u32) -> Mesh {
        self.merged(material, true)
    }

    fn merged(&self, material: u32, local: bool) -> Mesh {
        let mut m = Mesh::new();
        for p in &self.parts {
            let inv = if local && p.weights.is_empty() { p.node_xf.inverse() } else { Mat4::IDENTITY };
            let ninv = bevy_math::Mat3::from_mat4(inv).inverse().transpose();
            let base = m.vertices.len() as u32;
            let mt = &self.materials[p.material];
            m.vertices.extend(p.mesh.vertices.iter().map(|v| {
                let mut v = *v;
                v.pos = inv.transform_point3(Vec3::from(v.pos)).to_array();
                v.normal = (ninv * Vec3::from(v.normal)).normalize_or_zero().to_array();
                // glTF base colour factors are linear already
                v.color = [mt.base[0], mt.base[1], mt.base[2], 1.0];
                v.mat = material;
                v.aux = 0.0;
                v.wind = 0.0;
                v
            }));
            m.indices.extend(p.mesh.indices.iter().map(|i| i + base));
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::{Opts, load_bytes, material_textures};

    #[test]
    fn hostile_truncated_glb_and_oob_links_return_err_without_panic() {
        let json = br#"{"asset":{"version":"2.0"}}"#;
        let padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + padded_len;
        let mut bad = Vec::with_capacity(total_len);
        bad.extend_from_slice(b"glTF");
        bad.extend_from_slice(&2u32.to_le_bytes());
        bad.extend_from_slice(&8u32.to_le_bytes()); // < 12 header size
        bad.extend_from_slice(&(padded_len as u32).to_le_bytes());
        bad.extend_from_slice(b"JSON");
        bad.extend_from_slice(json);
        bad.resize(total_len, b' ');

        assert!(material_textures(&bad, 64).is_err());
        assert!(load_bytes("hostile", &bad, Opts::default()).is_err());

        let oob_pos = br#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":99}}]}]}"#;
        assert!(material_textures(oob_pos, 64).is_err());
        assert!(load_bytes("oob", oob_pos, Opts::default()).is_err());
    }
}
