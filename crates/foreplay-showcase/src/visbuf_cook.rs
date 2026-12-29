//! The slow half of the static visibility buffer, without a GPU: weld, cluster and simplify. It
//! is kept in a file (see [`crate::cave::file`]), so that only the first start does it.
//!
//! The file holds no vertices: it says which of the mesh's own vertices stay. The corners of a
//! cluster are kept as the cluster's few vertices and one byte a corner.

use super::*;
use crate::cave::file;
use std::collections::HashMap;
use std::path::Path;

/// How the names of these files start.
const NAME: &str = "island-clusters-";

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Cooked {
    /// One bit a vertex of the mesh: it is the first of its kind and stays.
    kept: Vec<u64>,
    /// Vertices made for coarser levels: whose place, whose looks.
    pub made: Vec<[u32; 2]>,
    /// Corners of the triangles that are drawn forward.
    pub forward: Vec<u32>,
    pub clusters: Vec<nc::GpuClusterBounds>,
    pub indices: Vec<u32>,
    pub lod_tris: Vec<u32>,
}

/// The first index and the number of indices of a cluster.
pub(super) fn range(c: &nc::GpuClusterBounds) -> std::ops::Range<usize> {
    let [_, _, first, meta] = c.errors_and_draw;
    first as usize..(first + (meta & 0xffff)) as usize
}

pub(super) fn level(c: &nc::GpuClusterBounds) -> u32 {
    c.errors_and_draw[3] >> 16 & 0xff
}

/// The cluster's own error in metres and its parents'.
pub(super) fn errors(c: &nc::GpuClusterBounds) -> [f32; 2] {
    [f32::from_bits(c.errors_and_draw[0]), f32::from_bits(c.errors_and_draw[1])]
}

#[cfg(any(target_os = "macos", test))]
const LARGE_SCENE: usize = 10_000_000;

#[cfg(any(target_os = "macos", test))]
fn prefer_forward(triangles: usize, bytes: u64) -> bool {
    triangles >= LARGE_SCENE && bytes <= (16_u64 << 30)
}

#[cfg(target_os = "macos")]
fn physical_memory() -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"]).output().ok()?;
    std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()
}

impl Cooked {
    /// From the file if there is one for this mesh, else made now and kept.
    pub fn of(m: &Mesh) -> Option<Self> {
        let cfg = config();
        // tests build it themselves unless a folder is named
        let dir = file::folder().filter(|_| !cfg!(test) || std::env::var_os("FP_CACHE_DIR").is_some());
        let path = dir.map(|d| {
            let mut key = file::hash(nc::cook_id(), include_bytes!("visbuf_cook.rs"));
            key = file::hash(key, include_bytes!("visbuf.rs"));
            key = file::hash(key, format!("{cfg:?}").as_bytes());
            key = file::hash(key, bytemuck::cast_slice(&m.vertices));
            key = file::hash(key, bytemuck::cast_slice(&m.indices));
            d.join(format!("{NAME}{key:016x}.bin"))
        });
        if let Some(c) = path.as_deref().and_then(file::read).and_then(|b| Self::from_bytes(&b, m.vertices.len())) {
            crate::load_log::note("[visbuf] clusters from a file");
            return Some(c);
        }
        if path.as_deref().is_some_and(Path::exists) {
            crate::load_log::note("[visbuf] the kept clusters could not be read");
        }
        // A full island's weld table alone can exceed a gigabyte. On
        // smaller unified-memory Macs draw the original mesh directly when
        // there is no cached DAG. Never override an explicit renderer choice.
        #[cfg(target_os = "macos")]
        if m.triangle_count() >= LARGE_SCENE && std::env::var_os("FP_VISBUF").is_none()
            && !std::env::args().any(|a| a == "--visbuf")
            && let Some(bytes) = physical_memory()
            && prefer_forward(m.triangle_count(), bytes)
        {
            crate::load_log::note("[visbuf] large uncached scene on limited unified memory, using full-resolution forward geometry");
            return None;
        }
        let c = Self::fresh(m, &cfg)?;
        if let Some(Err(e)) = path.map(|p| file::write(&p, NAME, &c.to_bytes())) {
            crate::load_log::note(&format!("[visbuf] clusters not kept: {e}"));
        }
        Some(c)
    }

    fn fresh(m: &Mesh, cfg: &nc::ClusterBuildConfig) -> Option<Self> {
        // weld bit-identical vertices (lossless): generators emit split
        // vertices per quad / strip, which the DAG would see as locked seams
        let (kept, all) = weld(m);
        let own = only(m, &kept);
        let (mut seen, mut forward) = (Vec::with_capacity(all.len()), Vec::new());
        for t in all.chunks_exact(3) {
            if forward_only(own[t[0] as usize].mat) {
                forward.extend_from_slice(t);
            } else {
                seen.extend_from_slice(t);
            }
        }
        drop(all);
        if seen.is_empty() {
            return None;
        }
        let pos: Vec<[f32; 3]> = own.iter().map(|v| v.pos).collect();
        let nrm: Vec<[f32; 3]> = own.iter().map(|v| v.normal).collect();
        let uvs: Vec<[f32; 2]> = own.iter().map(|v| v.uv).collect();
        // material and rough colour: corners of one look may share a vertex on coarser levels
        let looks: Vec<u32> = own.iter().map(|v| v.mat << 24 | (0..3).fold(0, |a, k| a << 8 | (v.color[k].clamp(0.0, 1.0) * 15.0) as u32)).collect();
        drop(own);
        match nc::ClusterDagBuilder::try_build_carrying(cfg, &pos, &nrm, &uvs, &looks, &seen) {
            Ok((d, made)) => Some(Self { kept, made, forward, clusters: d.gpu_clusters, indices: d.indices, lod_tris: d.lod_triangle_counts }),
            Err(e) => {
                crate::load_log::note(&format!("[visbuf] cluster DAG build failed: {e}"));
                None
            }
        }
    }

    /// The vertices that `indices` and `forward` count in.
    pub fn vertices(&self, m: &Mesh) -> Vec<Vertex> {
        let mut out = only(m, &self.kept);
        out.reserve_exact(self.made.len());
        for [place, skin] in &self.made {
            let v = Vertex { pos: out[*place as usize].pos, ..out[*skin as usize] };
            out.push(v);
        }
        out
    }

    fn to_bytes(&self) -> Vec<u8> {
        // every cluster: its vertices in the order they come up, and which of them each corner is
        let (mut sizes, mut verts, mut corners) = (Vec::new(), Vec::new(), Vec::new());
        for c in &self.clusters {
            let from = verts.len();
            let mut at = HashMap::new();
            for &i in &self.indices[range(c)] {
                corners.push(*at.entry(i).or_insert_with(|| {
                    verts.push(i);
                    (verts.len() - from - 1) as u8
                }));
            }
            sizes.push((verts.len() - from) as u32);
        }
        let mut out: Vec<u8> = Vec::new();
        let parts: [&[u8]; 8] = [
            bytemuck::cast_slice(&self.kept),
            bytemuck::cast_slice(&self.made),
            bytemuck::cast_slice(&self.forward),
            bytemuck::cast_slice(&self.clusters),
            bytemuck::cast_slice(&self.lod_tris),
            bytemuck::cast_slice(&sizes),
            bytemuck::cast_slice(&verts),
            &corners,
        ];
        out.reserve_exact(parts.iter().map(|p| p.len() + 16).sum());
        for p in parts {
            out.extend_from_slice(&(p.len() as u64).to_le_bytes());
            out.extend_from_slice(p);
            out.resize(out.len().next_multiple_of(8), 0);
        }
        out
    }

    /// `None` when the bytes don't fit together or belong to a mesh of another size.
    fn from_bytes(all: &[u8], vertices: usize) -> Option<Self> {
        let mut at = 0;
        let mut part = || {
            let len = u64::from_le_bytes(all.get(at..at + 8)?.try_into().ok()?) as usize;
            let bytes = all.get(at + 8..(at + 8).checked_add(len)?)?;
            at = (at + 8 + len).next_multiple_of(8);
            Some(bytes)
        };
        fn list<T: bytemuck::Pod>(b: &[u8]) -> Option<Vec<T>> {
            (b.len() % size_of::<T>() == 0).then(|| bytemuck::pod_collect_to_vec(b))
        }
        let kept: Vec<u64> = list(part()?)?;
        let made: Vec<[u32; 2]> = list(part()?)?;
        let forward: Vec<u32> = list(part()?)?;
        let clusters: Vec<nc::GpuClusterBounds> = list(part()?)?;
        let lod_tris = list(part()?)?;
        let sizes: Vec<u32> = list(part()?)?;
        let verts: Vec<u32> = list(part()?)?;
        let corners = part()?;
        let own = kept.iter().map(|w| w.count_ones() as usize).sum::<usize>();
        let whole = own + made.len();
        let fits = kept.len() == vertices.div_ceil(64)
            && sizes.len() == clusters.len()
            // a made one may take after one made before it
            && made.iter().enumerate().all(|(k, m)| m.iter().all(|&i| (i as usize) < own + k))
            && forward.iter().chain(&verts).all(|&i| (i as usize) < whole);
        if !fits {
            return None;
        }
        let mut indices = vec![0; corners.len()];
        let mut from = 0usize;
        for (c, n) in clusters.iter().zip(&sizes) {
            let mine = verts.get(from..from + *n as usize)?;
            from += *n as usize;
            let to = indices.get_mut(range(c))?;
            for (i, k) in to.iter_mut().zip(&corners[range(c)]) {
                *i = *mine.get(*k as usize)?;
            }
        }
        Some(Self { kept, made, forward, clusters, indices, lod_tris })
    }
}

/// Halve each group of clusters and split it into several parents, so that locked borders don't
/// stop the whole group.
fn config() -> nc::ClusterBuildConfig {
    let num = |k: &str| std::env::var(k).ok().and_then(|s| s.parse().ok());
    nc::ClusterBuildConfig {
        max_lod_levels: num("FP_VISBUF_LEVELS").unwrap_or(16),
        parent_split: std::env::var("FP_VISBUF_SPLIT").map(|v| v != "0").unwrap_or(true),
        group_size: num("FP_VISBUF_GROUP").unwrap_or(8) as _,
        ..Default::default()
    }
}

/// The vertices whose bit is set.
pub(super) fn only(m: &Mesh, kept: &[u64]) -> Vec<Vertex> {
    m.vertices.iter().enumerate().filter(|(i, _)| kept[i / 64] >> (i % 64) & 1 == 1).map(|(_, v)| *v).collect()
}

/// Merge vertices whose 64 bytes are identical: which ones stay, and the mesh's indices into them.
pub(super) fn weld(m: &Mesh) -> (Vec<u64>, Vec<u32>) {
    let mut map: HashMap<[u32; 16], u32> = HashMap::with_capacity(m.vertices.len());
    let mut kept = vec![0u64; m.vertices.len().div_ceil(64)];
    let mut remap = Vec::with_capacity(m.vertices.len());
    for (i, v) in m.vertices.iter().enumerate() {
        let mut key: [u32; 16] = bytemuck::cast(*v);
        // -0.0 == 0.0
        for k in key.iter_mut() {
            if *k == 0x8000_0000 {
                *k = 0;
            }
        }
        let next = map.len() as u32;
        remap.push(*map.entry(key).or_insert_with(|| {
            kept[i / 64] |= 1 << (i % 64);
            next
        }));
    }
    crate::load_log::note(&format!("[visbuf] weld: {} -> {} vertices", m.vertices.len(), map.len()));
    (kept, m.indices.iter().map(|&i| remap[i as usize]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_cold_scene_memory_budget() {
        assert!(prefer_forward(17_139_813, 16 << 30));
        assert!(!prefer_forward(17_139_813, 24 << 30));
        assert!(!prefer_forward(100_000, 16 << 30));
    }

    /// A hilly sheet of split quads.
    fn sheet() -> Mesh {
        let mut m = Mesh::new();
        let at = |i: u32, j: u32| {
            let (x, z) = (i as f32 * 0.5, j as f32 * 0.5);
            Vertex { pos: [x, (x * 0.7).sin() * (z * 0.4).cos(), z], normal: [0.0, 1.0, 0.0], uv: [x, z], color: [(x * 0.8).sin().abs(), (z * 0.9).cos().abs(), 0.5, 1.0], mat: 1, ..bytemuck::Zeroable::zeroed() }
        };
        for j in 0..120 {
            for i in 0..120 {
                let n = m.vertices.len() as u32;
                m.vertices.extend([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
                m.indices.extend([0, 2, 1, 0, 3, 2].map(|k| n + k));
            }
        }
        m
    }

    #[test]
    fn clusters_come_back_from_a_file_as_they_were() {
        let m = sheet();
        let mut c = Cooked::of(&m).expect("clusters");
        // a made vertex may take after one made before it
        let last = (121 * 121 + c.made.len()) as u32;
        c.made.extend([[last - 1, 0], [last, last]]);
        let bytes = c.to_bytes();
        assert_eq!(Cooked::from_bytes(&bytes, m.vertices.len()).as_ref(), Some(&c));
        assert_eq!(c.vertices(&m).len(), 121 * 121 + c.made.len(), "split vertices are welded");
        assert!(c.lod_tris.len() > 1 && c.lod_tris[0] == 28800);
        // half a file, or one of another mesh
        assert!(Cooked::from_bytes(&bytes[..bytes.len() / 2], m.vertices.len()).is_none());
        assert!(Cooked::from_bytes(&bytes, m.vertices.len() + 64).is_none());
    }
}
