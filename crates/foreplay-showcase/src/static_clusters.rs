// SPDX-License-Identifier: GPL-3.0-only
//! Contiguous draw ranges for the forward island and both shadow meshes.
//! Stream the engine's ordered meshlets one run at a time. Keep only culling
//! bounds and original index ranges, including in the on-disk cache.

use super::StaticClusters;
use crate::cave::file;
use crate::mesh::{Mesh, mat};
use bevy_math::Vec3;
use foreplay_render::meshlet::{MAX_MESHLET_TRIANGLES, Meshlet, visit_meshlets_ordered_with_flags};

const MAX_MESHLETS: usize = 24;
const MAX_RADIUS: f32 = 14.0;
const MIN_CACHED_TRIANGLES: usize = 100_000;
const MAX_CACHE_BYTES: usize = 64 << 20;
const TWO_SIDED: [u32; 5] = [
    mat::FOLIAGE,
    mat::FABRIC,
    mat::CLOTH,
    mat::GLASS_DARK,
    mat::GLASS_CLEAR,
];

#[derive(Clone, Copy)]
struct Piece {
    center: Vec3,
    radius: f32,
    axis: Vec3,
    cutoff: f32,
    triangles: usize,
    two_sided: bool,
}

impl Piece {
    fn from_meshlet(q: &Meshlet, two_sided: bool) -> Self {
        Self {
            center: q.center,
            radius: q.radius,
            axis: q.axis,
            cutoff: q.cutoff,
            triangles: q.triangles.len(),
            two_sided,
        }
    }
}

/// No triangle or local vertex buffers are needed for culling. The GPU
/// already holds every original triangle in order.
fn bound(center: Vec3, radius: f32, axis: Vec3, cutoff: f32) -> Meshlet {
    Meshlet {
        center,
        radius,
        axis,
        cutoff,
        vertices: Vec::new(),
        triangles: Vec::new(),
    }
}

/// The same centroid, sphere and averaged cone as the buffered builder.
/// Keep operation order so borderline culls agree bit for bit.
fn combine(run: &[Piece], center: Vec3, cones: bool) -> (Meshlet, u32) {
    let radius = run
        .iter()
        .map(|q| q.center.distance(center) + q.radius)
        .fold(0.0f32, f32::max);
    let tris: usize = run.iter().map(|q| q.triangles).sum();
    let axis = run
        .iter()
        .fold(Vec3::ZERO, |a, q| a + q.axis * q.triangles as f32)
        .normalize_or_zero();
    let mut cutoff = 0.0;
    if cones && axis != Vec3::ZERO && run.iter().all(|q| !q.two_sided && q.cutoff > 0.0) {
        let half = run
            .iter()
            .map(|q| axis.dot(q.axis).clamp(-1.0, 1.0).acos() + q.cutoff.clamp(-1.0, 1.0).acos())
            .fold(0.0f32, f32::max);
        if half < std::f32::consts::FRAC_PI_2 - 0.02 {
            cutoff = half.cos();
        }
    }
    (bound(center, radius, axis, cutoff), tris as u32 * 3)
}

/// The opaque mesh digest is shared by cover, culling and water reflections.
/// A densified or coarsened mesh must use its own content key.
pub(super) fn mesh_key(m: &Mesh) -> Option<u64> {
    (m.triangle_count() >= MIN_CACHED_TRIANGLES
        && (!cfg!(test) || std::env::var_os("FP_CACHE_DIR").is_some())
        && file::folder().is_some())
    .then(|| crate::cooked::mesh_key(m))
}

fn key(mesh: u64, cones: bool) -> u64 {
    let builder = foreplay_render::meshlet::ordered_cook_id();
    let h = file::hash(
        builder ^ u64::from(cones),
        include_bytes!("static_clusters.rs"),
    );
    let limits = [
        foreplay_render::meshlet::MAX_MESHLET_VERTICES as u32,
        MAX_MESHLET_TRIANGLES as u32,
    ];
    let h = file::hash(h, bytemuck::cast_slice(&limits));
    let h = file::hash(h, bytemuck::cast_slice(&TWO_SIDED));
    file::hash(h, &mesh.to_le_bytes())
}

impl StaticClusters {
    pub(super) fn build(m: &Mesh, mesh: Option<u64>, cones: bool, prefix: &'static str) -> Self {
        let t0 = std::time::Instant::now();
        let cache = mesh.and_then(|k| Some((file::folder()?, key(k, cones))));
        if let Some((dir, key)) = &cache
            && let Some(bytes) = crate::cooked::load(dir, prefix, *key, MAX_CACHE_BYTES)
            && let Some(clusters) = Self::decode(&bytes, m.indices.len())
        {
            crate::load_log::note(&format!(
                "[render] static clusters: {} cached clusters ({:?})",
                clusters.bounds.len(),
                t0.elapsed()
            ));
            return clusters;
        }
        let (clusters, count) = Self::fresh(m, cones);
        if let Some((dir, key)) = cache
            && clusters.bounds.len() <= MAX_CACHE_BYTES / Self::ROW
            && let Err(e) = crate::cooked::store(&dir, prefix, key, &clusters.encode())
        {
            crate::load_log::note(&format!("[render] static cluster cache unavailable: {e}"));
        }
        crate::load_log::note(&format!(
            "[render] static clusters: {count} meshlets -> {} clusters ({:?})",
            clusters.bounds.len(),
            t0.elapsed()
        ));
        clusters
    }

    fn fresh(m: &Mesh, cones: bool) -> (Self, usize) {
        let mut count = 0;
        let mut run = Vec::with_capacity(MAX_MESHLETS);
        let (mut lo, mut hi) = (Vec3::ZERO, Vec3::ZERO);
        let mut bounds = Vec::new();
        let mut ranges = Vec::new();
        let mut first = 0u32;
        let mut flush = |run: &[Piece], lo, hi| {
            let (b, n) = combine(run, (lo + hi) * 0.5, cones);
            bounds.push(b);
            ranges.push((first, n));
            first += n;
        };
        visit_meshlets_ordered_with_flags(
            &m.indices,
            |i| {
                let v = &m.vertices[i as usize];
                (v.pos, u32::from(cones && TWO_SIDED.contains(&v.mat)))
            },
            |q, two_sided| {
                count += 1;
                let radius = Vec3::splat(q.radius);
                let (a, b) = (q.center - radius, q.center + radius);
                let (l, h) = (lo.min(a), hi.max(b));
                if !run.is_empty()
                    && (run.len() == MAX_MESHLETS || (h - l).length() * 0.5 > MAX_RADIUS)
                {
                    flush(&run, lo, hi);
                    run.clear();
                }
                (lo, hi) = if run.is_empty() { (a, b) } else { (l, h) };
                run.push(Piece::from_meshlet(q, two_sided != 0));
            },
        );
        if !run.is_empty() {
            flush(&run, lo, hi);
        }
        debug_assert_eq!(first as usize, m.indices.len());
        let enabled =
            std::env::var("FP_NO_CLUSTER_CULL").is_err() && first as usize == m.indices.len();
        (
            Self {
                bounds,
                ranges,
                enabled,
            },
            count,
        )
    }

    // Eight f32 values and a u32 count, stored losslessly in draw order.
    const ROW: usize = 9 * 4;

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bounds.len() * Self::ROW);
        for (b, &(_, count)) in self.bounds.iter().zip(&self.ranges) {
            for f in b
                .center
                .to_array()
                .into_iter()
                .chain([b.radius])
                .chain(b.axis.to_array())
                .chain([b.cutoff])
            {
                out.extend_from_slice(&f.to_le_bytes());
            }
            out.extend_from_slice(&count.to_le_bytes());
        }
        out
    }

    fn decode(bytes: &[u8], indices: usize) -> Option<Self> {
        if bytes.len() % Self::ROW != 0 || bytes.len() / Self::ROW > indices / 3 {
            return None;
        }
        let mut bounds = Vec::with_capacity(bytes.len() / Self::ROW);
        let mut ranges = Vec::with_capacity(bounds.capacity());
        let mut first = 0u32;
        for row in bytes.chunks_exact(Self::ROW) {
            let f = |i: usize| f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
            let c = Vec3::new(f(0), f(1), f(2));
            let radius = f(3);
            let axis = Vec3::new(f(4), f(5), f(6));
            let cutoff = f(7);
            let n = u32::from_le_bytes(row[32..].try_into().unwrap());
            if !c.is_finite()
                || !radius.is_finite()
                || radius < 0.0
                || !axis.is_finite()
                || !(0.0..=1.0).contains(&cutoff)
                || n == 0
                || n % 3 != 0
                || n as usize > MAX_MESHLETS * MAX_MESHLET_TRIANGLES * 3
            {
                return None;
            }
            bounds.push(bound(c, radius, axis, cutoff));
            ranges.push((first, n));
            first = first.checked_add(n)?;
        }
        (first as usize == indices).then_some(Self {
            bounds,
            ranges,
            enabled: std::env::var("FP_NO_CLUSTER_CULL").is_err(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Vertex;

    fn triangles(count: usize) -> Mesh {
        let vertices = [[0.0, 0.0, 0.0], [1., 0., 0.], [0., 0., 1.]]
            .map(|pos| Vertex {
                pos,
                mat: mat::PLASTER,
                ..Vertex::default()
            })
            .to_vec();
        Mesh {
            vertices,
            indices: [0, 1, 2].repeat(count),
        }
    }

    #[test]
    fn streamed_runs_respect_bounds_materials_and_index_ranges() {
        let per_run = MAX_MESHLETS * MAX_MESHLET_TRIANGLES;
        let mut m = triangles(per_run + MAX_MESHLET_TRIANGLES);
        for mut v in m.vertices.clone() {
            v.pos[0] += 100.;
            v.mat = mat::CLOTH;
            m.vertices.push(v);
        }
        m.indices.extend([3, 4, 5]);
        let (clusters, count) = StaticClusters::fresh(&m, true);
        assert_eq!(count, MAX_MESHLETS + 2);
        let span = (per_run * 3) as u32;
        let single = (MAX_MESHLET_TRIANGLES * 3) as u32;
        assert_eq!(
            clusters.ranges,
            [(0, span), (span, single), (span + single, 3)]
        );
        assert_eq!(clusters.bounds[0].axis, Vec3::NEG_Y);
        assert_eq!(clusters.bounds[0].cutoff, 1.0);
        assert_eq!(clusters.bounds[2].cutoff, 0.0);
        let (shadows, _) = StaticClusters::fresh(&m, false);
        assert!(shadows.bounds.iter().all(|b| b.cutoff == 0.0));
        assert_eq!(shadows.ranges, clusters.ranges);
        let bytes = clusters.encode();
        let cached = StaticClusters::decode(&bytes, m.indices.len()).unwrap();
        assert_eq!(cached.encode(), bytes);
        assert_eq!(cached.ranges, clusters.ranges);
    }

    #[test]
    fn cached_clusters_reject_stale_or_invalid_data() {
        let mut m = triangles(1);
        let k = key(crate::cooked::mesh_key(&m), true);
        assert_ne!(k, key(crate::cooked::mesh_key(&m), false));
        m.indices.swap(1, 2);
        assert_ne!(k, key(crate::cooked::mesh_key(&m), true));
        m.indices.swap(1, 2);
        m.vertices[0].mat = mat::FABRIC;
        assert_ne!(k, key(crate::cooked::mesh_key(&m), true));
        let (c, _) = StaticClusters::fresh(&m, true);
        let mut bytes = c.encode();
        assert!(StaticClusters::decode(&bytes, 6).is_none());
        assert!(StaticClusters::decode(&bytes[1..], 3).is_none());
        bytes[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(StaticClusters::decode(&bytes, 3).is_none());
        bytes[12..16].copy_from_slice(&1f32.to_le_bytes());
        bytes[32..36].copy_from_slice(&2u32.to_le_bytes());
        assert!(StaticClusters::decode(&bytes, 2).is_none());
    }
}
