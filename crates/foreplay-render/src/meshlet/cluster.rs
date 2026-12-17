// SPDX-License-Identifier: MPL-2.0
//! Semantic Rust port of meshoptimizer's adjacency-driven cluster growth.
//! Mirrors meshopt_buildMeshletsFlex and getNeighborTriangle (src/clusterizer.cpp)
//! https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/clusterizer.cpp
//! Edge adjacency bounds the growth frontier even at high-valence hubs.

use super::{
    MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, Meshlet, finalize_meshlet_bounds, morton3d_u30,
};
use bevy_math::Vec3;

pub(super) struct Topology {
    pub locked: Vec<bool>,
    pub shared: Vec<(u32, u32)>,
}

// Group undirected edges by the smaller endpoint, then sort each vertex's
// short list by the larger endpoint. Sorting also bounds work at fan hubs.
// Store the matching half-edge in the adjacent triangle, or MAX at open,
// non-manifold and inconsistently wound edges.
fn neighbors(faces: &[[u32; 3]], vertices: usize) -> Vec<[usize; 3]> {
    let mut offsets = vec![0; vertices + 1];
    for &[a, b, c] in faces {
        for lo in [a.min(b), b.min(c), c.min(a)] {
            offsets[lo as usize] += 1;
        }
    }
    for v in 1..=vertices {
        offsets[v] += offsets[v - 1];
    }
    let mut edges = vec![(0u32, 0usize); faces.len() * 3];
    for (i, face) in faces.iter().enumerate() {
        for j in 0..3 {
            let (a, b) = (face[j], face[(j + 1) % 3]);
            let slot = &mut offsets[a.min(b) as usize];
            *slot -= 1;
            edges[*slot] = (a.max(b), i * 3 + j);
        }
    }
    let mut result = vec![[usize::MAX; 3]; faces.len()];
    for pair in offsets.windows(2) {
        let fan = &mut edges[pair[0]..pair[1]];
        if fan.len() < 2 {
            continue;
        }
        fan.sort_unstable_by_key(|e| e.0);
        for group in fan.chunk_by(|a, b| a.0 == b.0) {
            if let &[(_, a), (_, b)] = group
                && a / 3 != b / 3
                && faces[a / 3][a % 3] != faces[b / 3][b % 3]
            {
                result[a / 3][a % 3] = b;
                result[b / 3][b % 3] = a;
            }
        }
    }
    result
}

pub(super) fn cluster(
    positions: &[[f32; 3]],
    indices: &[u32],
    topology: Option<&mut Topology>,
) -> Vec<Meshlet> {
    // If one meshlet is guaranteed to fit, there are no inter-meshlet
    // edges to index. The simplifier still locks the patch perimeter.
    let count = indices.len() / 3;
    if positions.is_empty()
        || count <= MAX_MESHLET_VERTICES / 3
        || (positions.len() <= MAX_MESHLET_VERTICES && count <= MAX_MESHLET_TRIANGLES)
    {
        return super::build_meshlets_ordered(positions, indices);
    }
    let faces = indices.as_chunks::<3>().0;
    let adjacent = neighbors(faces, positions.len());
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let centers: Vec<_> = faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|v| Vec3::from_array(positions[v as usize]));
            let p = (a + b + c) / 3.0;
            min = min.min(p);
            max = max.max(p);
            p
        })
        .collect();
    // A single scale keeps shallow terrain from stretching to a full cube.
    let scale = (max - min).max_element().max(f32::MIN_POSITIVE).recip();
    let mut seeds: Vec<_> = centers
        .iter()
        .enumerate()
        .map(|(i, p)| (morton3d_u30((*p - min) * scale), i))
        .collect();
    seeds.sort_unstable();

    let mut output = Vec::new();
    let mut local = vec![u8::MAX; positions.len()];
    // An unowned triangle can be in the frontier of successive meshlets.
    let mut owner = vec![usize::MAX; faces.len()];
    let mut queued = vec![false; faces.len()];
    struct Candidate {
        face: usize,
        opposite: u32,
        center: Vec3,
        weight: f32,
    }
    let mut frontier: Vec<Candidate> = Vec::new();
    let mut seed = 0;
    while seed < seeds.len() {
        let mut current = Meshlet::new();
        let mut sum = Vec3::ZERO;
        for candidate in frontier.drain(..) {
            queued[candidate.face] = false;
        }
        while current.triangles.len() < MAX_MESHLET_TRIANGLES {
            while seed < seeds.len() && owner[seeds[seed].1] != usize::MAX {
                seed += 1;
            }
            if seed == seeds.len() {
                break;
            }
            // Prefer closing holes (zero new vertices), then compact patches.
            // A shared edge guarantees at most one new vertex.
            let center = sum / current.triangles.len().max(1) as f32;
            let mut best = None;
            for (slot, candidate) in frontier.iter().enumerate() {
                let new = local[candidate.opposite as usize] == u8::MAX;
                if new && current.vertices.len() == MAX_MESHLET_VERTICES {
                    continue;
                }
                let distance = center.distance_squared(candidate.center) * candidate.weight;
                let score = (new, distance.to_bits(), candidate.face, slot);
                if best.is_none_or(|prior| score < prior) {
                    best = Some(score);
                }
            }
            let i = match best {
                Some((_, _, _, slot)) => frontier.swap_remove(slot).face,
                None => seeds[seed].1,
            };
            let triangle = faces[i];
            let mut corners = [0; 3];
            // A disconnected seed can introduce up to three new vertices.
            // Count distinct corners before committing a nearly full cluster.
            if best.is_none() && current.vertices.len() + 3 > MAX_MESHLET_VERTICES {
                let needed = (0..3)
                    .filter(|&j| {
                        local[triangle[j] as usize] == u8::MAX
                            && !triangle[..j].contains(&triangle[j])
                    })
                    .count();
                if current.vertices.len() + needed > MAX_MESHLET_VERTICES {
                    break;
                }
            }
            for (corner, vertex) in corners.iter_mut().zip(triangle) {
                let id = &mut local[vertex as usize];
                if *id == u8::MAX {
                    *id = current.vertices.len() as u8;
                    current.vertices.push(vertex);
                }
                *corner = *id;
            }
            current.triangles.push(corners);
            sum += centers[i];
            owner[i] = output.len();
            for edge in adjacent[i] {
                let other = edge / 3;
                if edge != usize::MAX && owner[other] == usize::MAX && !queued[other] {
                    let opposite = faces[other][(edge % 3 + 2) % 3];
                    // Prefer filling along a completed patch or an open edge.
                    // Leaving narrow gaps creates scattered clusters later.
                    let border = adjacent[other]
                        .iter()
                        .any(|&e| e == usize::MAX || owner[e / 3] < output.len());
                    frontier.push(Candidate {
                        face: other,
                        opposite,
                        center: centers[other],
                        weight: if border { 0.5 } else { 1.0 },
                    });
                    queued[other] = true;
                }
            }
        }
        if !current.triangles.is_empty() {
            for &v in &current.vertices {
                local[v as usize] = u8::MAX;
            }
            finalize_meshlet_bounds(&mut current, positions);
            output.push(current);
        }
    }
    // Reuse the same neighbor table for simplification. Outer edges and
    // split-index seams are locked, paired edges are counted just once.
    if let Some(topology) = topology {
        for (i, neighbors) in adjacent.iter().enumerate() {
            for (j, &edge) in neighbors.iter().enumerate() {
                if edge == usize::MAX {
                    topology.locked[faces[i][j] as usize] = true;
                    topology.locked[faces[i][(j + 1) % 3] as usize] = true;
                } else if owner[i] < owner[edge / 3] {
                    topology
                        .shared
                        .push((owner[i] as u32, owner[edge / 3] as u32));
                }
            }
        }
    }
    output
}
