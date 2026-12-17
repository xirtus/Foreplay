// SPDX-License-Identifier: MPL-2.0
//! Semantic Rust port of meshoptimizer cluster LOD construction.
//! Mirrors meshopt_partitionClusters (src/partition.cpp) and classifyVertices,
//! pickEdgeCollapses, hasTriangleFlips (src/simplifier.cpp).
//! https://github.com/zeux/meshoptimizer/tree/67a14bf4845963b35b67f857234ab3baf62260d9
//! Each candidate parent replaces at most two meshlets. Endpoint collapses keep
//! the original vertex buffer, including its attributes, valid at every level.

use super::{
    CLUSTERS_PER_PAGE, MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, Meshlet, MeshletClusterNode,
    MeshletDag, cluster::Topology, finalize_meshlet_bounds, try_add_triangle,
};
use bevy_math::{BVec3, Vec3};
use std::cmp::Reverse;

// One bit per vertex in a pair of hardware meshlets.
const CAP: usize = 2 * MAX_MESHLET_VERTICES;
const _: () = assert!(CAP <= u128::BITS as usize);

struct Face {
    ids: [usize; 3],
    normal: Vec3,
}

// Each component gives the signed area in one coordinate projection. Keep
// every projection with consistent winding across the entire input patch.
// This prevents gradual normal drift over multiple levels from folding a
// height field, even if each local contraction passes the angle test.
struct Winding {
    positive: BVec3,
    negative: BVec3,
}

fn normal(ids: [usize; 3], points: &[Vec3]) -> Vec3 {
    let [a, b, c] = ids.map(|i| points[i]);
    (b - a).cross(c - a)
}

// Both endpoints are interior vertices. Enforce the link condition and
// preserve the orientation of every surviving triangle in the one-ring.
fn can_contract(
    src: usize,
    dst: usize,
    faces: &[Face],
    incident: &[u8],
    points: &[Vec3],
    neighbors: &[u128],
    winding: &Winding,
) -> bool {
    let common = neighbors[src] & neighbors[dst];
    if common.count_ones() != 2 {
        return false;
    }
    // A tetrahedron has two common neighbors but also a common link edge.
    // Collapsing it would leave a double-sided duplicate triangle.
    if neighbors[src].count_ones() == 3 && neighbors[dst].count_ones() == 3 {
        return false;
    }
    for &i in incident {
        let face = &faces[i as usize];
        if face.ids.contains(&dst) {
            continue;
        }
        let next = face.ids.map(|v| if v == src { dst } else { v });
        let n = normal(next, points);
        if (winding.positive & n.cmple(Vec3::ZERO)).any()
            || (winding.negative & n.cmpge(Vec3::ZERO)).any()
        {
            return false;
        }
        // A positive dot alone allows a nearly vertical sliver on gently
        // curved terrain. Limit each patch's cumulative normal drift to 60°.
        if n.normalize_or_zero().dot(face.normal) < 0.5 || n.dot(normal(face.ids, points)) <= 0.0 {
            return false;
        }
    }
    true
}

// Reuse storage across all candidate parents, including rejected pairs.
#[derive(Default)]
struct Scratch {
    globals: Vec<u32>,
    points: Vec<Vec3>,
    faces: Vec<Face>,
    candidates: Vec<u64>,
}

fn simplify(
    scratch: &mut Scratch,
    children: &[u32],
    nodes: &[MeshletClusterNode],
    positions: &[[f32; 3]],
    locked: &[bool],
) -> Option<(Meshlet, f32)> {
    // The local index fits a bitset. Sort by original vertex index for stable
    // tie breaking, independent of hash seeds or thread scheduling.
    let Scratch {
        globals,
        points,
        faces,
        candidates,
    } = scratch;
    globals.clear();
    for &id in children {
        globals.extend_from_slice(&nodes[id as usize].meshlet.vertices);
    }
    globals.sort_unstable();
    globals.dedup();
    let mut frozen = 0u128;
    points.clear();
    for (i, &v) in globals.iter().enumerate() {
        if locked[v as usize] {
            frozen |= 1 << i;
        }
        points.push(Vec3::from_array(positions[v as usize]));
    }
    faces.clear();
    let mut winding = Winding {
        positive: BVec3::TRUE,
        negative: BVec3::TRUE,
    };
    let mut outgoing = [0u128; CAP];
    let mut incoming = [0u128; CAP];
    for &id in children {
        let meshlet = &nodes[id as usize].meshlet;
        let mut local = [0; MAX_MESHLET_VERTICES];
        for (entry, v) in local.iter_mut().zip(&meshlet.vertices) {
            *entry = globals.binary_search(v).unwrap();
        }
        for tri in &meshlet.triangles {
            let ids = tri.map(|v| local[v as usize]);
            let n = normal(ids, points);
            if !n.is_finite() || n.length_squared() == 0.0 {
                return None;
            }
            winding.positive &= n.cmpgt(Vec3::ZERO);
            winding.negative &= n.cmplt(Vec3::ZERO);
            for i in 0..3 {
                let a = ids[i];
                let b = ids[(i + 1) % 3];
                if outgoing[a] & (1 << b) != 0 {
                    return None; // duplicate or inconsistently oriented directed edge
                }
                outgoing[a] |= 1 << b;
                incoming[b] |= 1 << a;
            }
            faces.push(Face {
                ids,
                normal: n.normalize_or_zero(),
            });
        }
    }
    for v in 0..points.len() {
        if outgoing[v] != incoming[v] {
            frozen |= 1 << v;
        }
    }
    if frozen.count_ones() as usize > MAX_MESHLET_VERTICES {
        return None;
    }

    let original_count = faces.len();
    let target = (original_count / 2).max(1);
    let mut live = points.len();
    // Compact vertex-to-face adjacency, no per-vertex heap allocations.
    const _: () = assert!(MAX_MESHLET_TRIANGLES * 2 <= u8::MAX as usize);
    let mut incident = [0u8; MAX_MESHLET_TRIANGLES * 2 * 3];

    let mut displacement = [0.0f32; CAP];
    while faces.len() > target || live > MAX_MESHLET_VERTICES {
        let mut neighbors = [0u128; CAP];
        let mut offsets = [0usize; CAP + 1];
        for face in faces.iter() {
            for v in face.ids {
                offsets[v] += 1;
            }
        }
        for i in 1..=points.len() {
            offsets[i] += offsets[i - 1];
        }
        // Fill each segment backwards, converting end offsets into starts.
        for (i, face) in faces.iter().enumerate() {
            for j in 0..3 {
                let v = face.ids[j];
                offsets[v] -= 1;
                incident[offsets[v]] = i as u8;
                neighbors[v] |= 1 << face.ids[(j + 1) % 3];
            }
        }

        // A directed collapse moves src and its accumulated representatives
        // to dst. Prefer the smallest bound on object-space displacement.
        candidates.clear();
        for src in 0..points.len() {
            if frozen & (1 << src) != 0 {
                continue;
            }
            let mut choices = neighbors[src] & !frozen;
            while choices != 0 {
                let dst = choices.trailing_zeros() as usize;
                choices &= choices - 1;
                let cost = displacement[src] + points[src].distance(points[dst]);
                if cost.is_finite() {
                    // Nonnegative f32 bits sort in cost order. The low two
                    // bytes hold local vertex IDs for deterministic ties.
                    let key = (u64::from(cost.to_bits()) << 16) | ((src as u64) << 8) | dst as u64;
                    candidates.push(key);
                }
            }
        }
        candidates.sort_unstable();
        let mut remap: [usize; CAP] = std::array::from_fn(|i| i);
        let mut blocked = 0u128;
        let mut removed = 0;
        for &key in candidates.iter() {
            let cost = (key >> 16) as u32;
            let src = (key >> 8) as u8 as usize;
            let dst = key as u8 as usize;
            if blocked & ((1 << src) | (1 << dst)) != 0
                || !can_contract(
                    src,
                    dst,
                    faces,
                    &incident[offsets[src]..offsets[src + 1]],
                    points,
                    &neighbors,
                    &winding,
                )
            {
                continue;
            }
            remap[src] = dst;
            displacement[dst] = displacement[dst].max(f32::from_bits(cost));
            // Adjacent endpoints must wait until their links are rebuilt.
            blocked |= neighbors[src] | neighbors[dst];
            live -= 1;
            removed += 2;
            if faces.len() - removed <= target && live <= MAX_MESHLET_VERTICES {
                break;
            }
        }
        if removed == 0 {
            break;
        }
        faces.retain_mut(|face| {
            face.ids = face.ids.map(|v| remap[v]);
            let [a, b, c] = face.ids;
            a != b && b != c && c != a
        });
    }
    if faces.is_empty() || faces.len() == original_count || live > MAX_MESHLET_VERTICES {
        return None;
    }
    let mut parent = Meshlet::new();
    for face in faces.iter() {
        if !try_add_triangle(&mut parent, face.ids.map(|v| globals[v])) {
            return None;
        }
    }
    finalize_meshlet_bounds(&mut parent, positions);
    Some((parent, displacement.into_iter().fold(0.0, f32::max)))
}

fn append_parent(
    scratch: &mut Scratch,
    children: &[u32],
    nodes: &mut Vec<MeshletClusterNode>,
    positions: &[[f32; 3]],
    locked: &[bool],
) -> Option<u32> {
    let (mut meshlet, error) = simplify(scratch, children, nodes, positions, locked)?;
    let id = nodes.len() as u32;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut level = 0;
    let mut inherited = 0.0f32;
    for &c in children {
        let child = &nodes[c as usize];
        min = min.min(child.bounds_min);
        max = max.max(child.bounds_max);
        level = level.max(child.lod_level.checked_add(1)?);
        inherited = inherited.max(child.lod_error);
    }
    // Triangle inequality over levels, in object-space units.
    let lod_error = inherited + error;
    if !lod_error.is_finite() {
        return None;
    }
    let center = (min + max) * 0.5;
    let mut radius = center.distance(max);
    for &c in children {
        let child = &nodes[c as usize];
        radius = radius.max(center.distance(child.meshlet.center) + child.meshlet.radius);
    }
    meshlet.center = center;
    meshlet.radius = radius;
    for &c in children {
        let child = &mut nodes[c as usize];
        child.parent = Some(id);
        child.parent_error = lod_error;
        child.parent_bounds_center = center;
        child.parent_bounds_radius = radius;
    }
    nodes.push(MeshletClusterNode {
        id,
        lod_level: level,
        meshlet,
        bounds_min: min,
        bounds_max: max,
        lod_error,
        parent_error: f32::INFINITY,
        parent_bounds_center: center,
        parent_bounds_radius: radius,
        children: children.to_vec(),
        parent: None,
        page_id: (id as usize / CLUSTERS_PER_PAGE) as u32,
    });
    Some(id)
}

pub(super) fn hierarchy(
    mut nodes: Vec<MeshletClusterNode>,
    positions: &[[f32; 3]],
    Topology { mut shared, locked }: Topology,
) -> MeshletDag {
    let mut scratch = Scratch::default();
    while !shared.is_empty() {
        shared.sort_unstable();
        let mut pairs: Vec<_> = shared
            .chunk_by(|a, b| a == b)
            .map(|group| (Reverse(group.len()), group[0]))
            .collect();
        pairs.sort_unstable();
        let before = nodes.len();
        for (_, (a, b)) in pairs {
            if nodes[a as usize].parent.is_none() && nodes[b as usize].parent.is_none() {
                append_parent(&mut scratch, &[a, b], &mut nodes, positions, &locked);
            }
        }
        if nodes.len() == before {
            break;
        }
        shared.retain_mut(|(a, b)| {
            let x = nodes[*a as usize].parent.unwrap_or(*a);
            let y = nodes[*b as usize].parent.unwrap_or(*b);
            *a = x.min(y);
            *b = x.max(y);
            // A failed pair need only be reconsidered when its geometry changes.
            x != y && y.max(x) as usize >= before
        });
    }
    let mut roots = Vec::new();
    for i in 0..nodes.len() {
        if nodes[i].parent.is_none() {
            let id = i as u32;
            // Isolated patches can still simplify even if they can't merge.
            let root =
                append_parent(&mut scratch, &[id], &mut nodes, positions, &locked).unwrap_or(id);
            roots.push(root);
        }
    }
    MeshletDag {
        max_lod_level: nodes
            .iter()
            .map(|node| node.lod_level)
            .max()
            .unwrap_or_default(),
        total_pages: nodes.len().div_ceil(CLUSTERS_PER_PAGE) as u32,
        nodes,
        roots,
    }
}
