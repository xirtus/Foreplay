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

/// On memory-limited Macs an empty folder means the forward path is
/// certain. Only in that case can we skip hashing the entire source mesh.
/// If the directory cannot be listed, attempt the exact file as usual.
#[cfg(any(target_os = "macos", test))]
fn may_have_clusters(dir: Option<&Path>) -> bool {
    let Some(dir) = dir else { return false };
    match std::fs::read_dir(dir) {
        Err(e) => e.kind() != std::io::ErrorKind::NotFound,
        Ok(mut entries) => entries.any(|entry| match entry {
            Err(_) => true,
            Ok(e) => {
                let name = e.file_name();
                let name = name.to_string_lossy();
                name.starts_with(NAME) && name.ends_with(".bin")
            }
        }),
    }
}

impl Cooked {
    /// From the file if there is one for this mesh, else made now and kept.
    pub fn of(m: &Mesh) -> Option<Self> {
        let cfg = config();
        // tests build it themselves unless a folder is named
        let dir = file::folder().filter(|_| !cfg!(test) || std::env::var_os("FP_CACHE_DIR").is_some());
        #[cfg(target_os = "macos")]
        let limited = m.triangle_count() >= LARGE_SCENE && std::env::var_os("FP_VISBUF").is_none()
            && !std::env::args().any(|a| a == "--visbuf")
            && physical_memory().is_some_and(|bytes| prefer_forward(m.triangle_count(), bytes));
        #[cfg(target_os = "macos")]
        if limited && !may_have_clusters(dir.as_deref()) {
            crate::load_log::note("[visbuf] large uncached scene on limited unified memory, using full-resolution forward geometry");
            return None;
        }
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
        #[cfg(target_os = "macos")]
        if limited {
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
        let (kept, mut seen) = weld(m);
        // Fill the builder's final arrays directly from the source mesh.
        // Do not hold another whole Vertex array while the DAG is cooked.
        let n = kept_count(&kept);
        let mut pos = Vec::with_capacity(n);
        let mut nrm = Vec::with_capacity(n);
        let mut uvs = Vec::with_capacity(n);
        let mut looks = Vec::with_capacity(n);
        let mut forward_vertex = Vec::with_capacity(n);
        for v in kept_vertices(m, &kept) {
            pos.push(v.pos);
            nrm.push(v.normal);
            uvs.push(v.uv);
            // Material and rough colour: corners of one look may share a vertex on coarser levels.
            looks.push(v.mat << 24 | (0..3).fold(0, |a, k| a << 8 | (v.color[k].clamp(0.0, 1.0) * 15.0) as u32));
            forward_vertex.push(forward_only(v.mat));
        }
        let forward = separate_forward(&mut seen, &forward_vertex);
        drop(forward_vertex);
        if seen.is_empty() {
            return None;
        }
        match nc::ClusterDagBuilder::try_build_carrying(cfg, &pos, &nrm, &uvs, &looks, &seen) {
            Ok((d, made)) => Some(Self { kept, made, forward, clusters: d.gpu_clusters, indices: d.indices, lod_tris: d.lod_triangle_counts }),
            Err(e) => {
                crate::load_log::note(&format!("[visbuf] cluster DAG build failed: {e}"));
                None
            }
        }
    }

    pub fn vertex_count(&self) -> usize {
        kept_count(&self.kept) + self.made.len()
    }

    /// The vertices that `indices` and `forward` count in.
    pub fn vertices(&self, m: &Mesh) -> Vec<Vertex> {
        let mut out = Vec::with_capacity(self.vertex_count());
        out.extend(kept_vertices(m, &self.kept).copied());
        for [place, skin] in &self.made {
            let v = Vertex { pos: out[*place as usize].pos, ..out[*skin as usize] };
            out.push(v);
        }
        out
    }

    fn to_bytes(&self) -> Vec<u8> {
        // every cluster: its vertices in the order they come up, and which of them each corner is
        let mut sizes = Vec::with_capacity(self.clusters.len());
        let mut verts = Vec::new();
        let mut corners = Vec::with_capacity(self.indices.len());
        let mut at = HashMap::new();
        for c in &self.clusters {
            let from = verts.len();
            at.clear();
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
        // These two large tables are only needed while expanding corners.
        // Use the original bytes when aligned; unaligned callers still work.
        fn words(bytes: &[u8]) -> Option<std::borrow::Cow<'_, [u32]>> {
            match bytemuck::try_cast_slice(bytes) {
                Ok(slice) => Some(std::borrow::Cow::Borrowed(slice)),
                Err(_) => list(bytes).map(std::borrow::Cow::Owned),
            }
        }
        let sizes = words(part()?)?;
        let verts = words(part()?)?;
        let corners = part()?;
        let own = kept.iter().map(|w| w.count_ones() as usize).sum::<usize>();
        let whole = own + made.len();
        let fits = kept.len() == vertices.div_ceil(64)
            && sizes.len() == clusters.len()
            // a made one may take after one made before it
            && made.iter().enumerate().all(|(k, m)| m.iter().all(|&i| (i as usize) < own + k))
            && forward.iter().chain(verts.iter()).all(|&i| (i as usize) < whole);
        if !fits {
            return None;
        }
        let mut indices = vec![0; corners.len()];
        let mut from = 0usize;
        for (c, n) in clusters.iter().zip(sizes.iter()) {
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

/// The vertices whose bit is set, in first-appearance order.
fn kept_vertices<'a>(m: &'a Mesh, kept: &'a [u64]) -> impl Iterator<Item = &'a Vertex> {
    m.vertices.iter().enumerate().filter_map(|(i, v)| (kept[i / 64] >> (i % 64) & 1 == 1).then_some(v))
}

fn kept_count(kept: &[u64]) -> usize {
    kept.iter().map(|word| word.count_ones() as usize).sum()
}

#[cfg(test)]
pub(super) fn only(m: &Mesh, kept: &[u64]) -> Vec<Vertex> {
    kept_vertices(m, kept).copied().collect()
}

/// One pointer per key, rather than a second copy of every 64-byte vertex.
/// Hash and compare all sixteen words including material and wind. Both
/// signed zeros share a key, but even different NaN payloads stay separate.
struct WeldKey<'a>(&'a Vertex);

impl WeldKey<'_> {
    fn words(&self) -> [u32; 16] {
        let mut key: [u32; 16] = bytemuck::cast(*self.0);
        for k in &mut key {
            if *k == 0x8000_0000 { *k = 0; }
        }
        key
    }
}

impl std::hash::Hash for WeldKey<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.words(), state);
    }
}

impl PartialEq for WeldKey<'_> {
    fn eq(&self, other: &Self) -> bool { self.words() == other.words() }
}

impl Eq for WeldKey<'_> {}

/// Merge vertices whose 64 bytes are identical: which ones stay, and the mesh's indices into them.
pub(super) fn weld(m: &Mesh) -> (Vec<u64>, Vec<u32>) {
    let mut map = HashMap::with_capacity(m.vertices.len());
    let mut kept = vec![0u64; m.vertices.len().div_ceil(64)];
    let mut remap = Vec::with_capacity(m.vertices.len());
    for (i, v) in m.vertices.iter().enumerate() {
        let next = map.len() as u32;
        remap.push(*map.entry(WeldKey(v)).or_insert_with(|| {
            kept[i / 64] |= 1 << (i % 64);
            next
        }));
    }
    crate::load_log::note(&format!("[visbuf] weld: {} -> {} vertices", m.vertices.len(), map.len()));
    drop(map);
    (kept, m.indices.iter().map(|&i| remap[i as usize]).collect())
}

/// Preserve triangle order in both passes while reusing the welded index
/// allocation for the DAG. A repeated corner is still an ordinary index.
fn separate_forward(seen: &mut Vec<u32>, forward_vertex: &[bool]) -> Vec<u32> {
    let mut forward = Vec::new();
    let mut written = 0;
    for tri in 0..seen.len() / 3 {
        let start = 3 * tri;
        if forward_vertex[seen[start] as usize] {
            forward.extend_from_slice(&seen[start..start + 3]);
        } else {
            if written != start { seen.copy_within(start..start + 3, written); }
            written += 3;
        }
    }
    seen.truncate(written);
    forward
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weld_keeps_the_first_vertex_and_every_attribute() {
        let a = Vertex { pos: [1., 2., 0.], mat: mat::PLASTER, ..Vertex::default() };
        let vertices = vec![
            a, Vertex { pos: [1., 2., -0.], ..a }, Vertex { wind: 0.125, ..a },
            Vertex { aux: f32::from_bits(0x7fc0_0001), ..a },
            Vertex { aux: f32::from_bits(0x7fc0_0002), ..a },
            Vertex { aux: f32::from_bits(0x7fc0_0001), ..a },
            Vertex { mat: mat::FOLIAGE, ..a },
        ];
        let m = Mesh { vertices, indices: vec![1, 2, 3, 3, 4, 5, 6, 0, 4] };
        let (kept, mut indices) = weld(&m);
        assert_eq!(kept, [0b0101_1101]);
        assert_eq!(indices, [0, 1, 2, 2, 3, 2, 4, 0, 3]);
        let flags: Vec<_> = kept_vertices(&m, &kept).map(|v| forward_only(v.mat)).collect();
        let forward = separate_forward(&mut indices, &flags);
        assert_eq!(forward, [4, 0, 3]);
        assert_eq!(indices, [0, 1, 2, 2, 3, 2]);
        assert_eq!(only(&m, &kept)[0].pos[2].to_bits(), 0);
    }

    #[test]
    fn forward_split_preserves_interleaved_draw_order() {
        let mut seen = vec![1, 0, 3, 0, 0, 0, 2, 3, 1, 3, 1, 2];
        let forward = separate_forward(&mut seen, &[false, true, true, false]);
        assert_eq!(forward, [1, 0, 3, 2, 3, 1]);
        assert_eq!(seen, [0, 0, 0, 3, 1, 2]);
    }

    #[test]
    fn cluster_cache_probe_preserves_file_candidates() {
        let dir = std::env::temp_dir().join(format!("fp-clusters-probe-{}", std::process::id()));
        assert!(!may_have_clusters(None));
        std::fs::create_dir(&dir).unwrap();
        assert!(!may_have_clusters(Some(&dir)));
        std::fs::write(dir.join("island-cave-example.bin"), []).unwrap();
        assert!(!may_have_clusters(Some(&dir)));
        std::fs::write(dir.join(format!("{NAME}0000000000000001.bin")), []).unwrap();
        assert!(may_have_clusters(Some(&dir)));
        std::fs::remove_dir_all(dir).unwrap();
    }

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
        let mut prefixed = vec![0];
        prefixed.extend_from_slice(&bytes);
        assert_eq!(Cooked::from_bytes(&prefixed[1..], m.vertices.len()).as_ref(), Some(&c));
        assert_eq!(c.vertices(&m).len(), 121 * 121 + c.made.len(), "split vertices are welded");
        assert!(c.lod_tris.len() > 1 && c.lod_tris[0] == 28800);
        // half a file, or one of another mesh
        assert!(Cooked::from_bytes(&bytes[..bytes.len() / 2], m.vertices.len()).is_none());
        assert!(Cooked::from_bytes(&bytes, m.vertices.len() + 64).is_none());
    }
}
