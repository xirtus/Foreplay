// SPDX-License-Identifier: MPL-2.0
use super::*;
use std::collections::BTreeSet;

fn shuffled_grid(n: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
    let (p, mut idx) = super::tests::make_dense_grid(n);
    let (faces, _) = idx.as_chunks_mut::<3>();
    let mut state = 0x76179u32;
    for i in (1..faces.len()).rev() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        faces.swap(i, state as usize % (i + 1));
    }
    (p, idx)
}

#[test]
fn shuffled_clustering_preserves_oriented_faces_and_draw_offsets() {
    let (p, mut idx) = shuffled_grid(32);
    idx.extend([1, 2, 3, 1, 2, 3, 17, 17, 18]);
    let ordered = build_meshlets_ordered(&p, &idx);
    assert_eq!(pack_meshlet_indices(&ordered), idx);
    let patches = build_meshlets(&p, &idx);
    assert_eq!(patches, build_meshlets(&p, &idx));
    assert!(patches.len() * 2 < ordered.len());
    let mut packed = pack_meshlet_indices(&patches);
    for (meshlet, draw) in patches.iter().zip(pack_gpu_meshlets(&patches)) {
        let [count, start, _, _] = draw.draw_info;
        assert_eq!(
            packed[start as usize..(start + count) as usize],
            pack_meshlet_indices(std::slice::from_ref(meshlet))
        );
    }
    idx.as_chunks_mut::<3>().0.sort_unstable();
    packed.as_chunks_mut::<3>().0.sort_unstable();
    assert_eq!(packed, idx);
}

// Every interior edge must have exactly one reverse. Keep the orientation
// and the original index of each exterior edge, even across collocated seams.
fn check_grid(p: &[[f32; 3]], idx: &[u32]) -> (BTreeSet<(u32, u32)>, f32) {
    let mut edges = BTreeSet::new();
    let mut area = 0.0;
    for face in idx.as_chunks::<3>().0 {
        let [a, b, c] = face.map(|v| Vec3::from_array(p[v as usize]));
        let twice_area = (b - a).cross(c - a).y;
        assert!(twice_area > 0.0);
        area += twice_area * 0.5;
        for i in 0..3 {
            assert!(edges.insert((face[i], face[(i + 1) % 3])));
        }
    }
    let perimeter = edges
        .iter()
        .copied()
        .filter(|&(a, b)| !edges.contains(&(b, a)))
        .collect();
    (perimeter, area)
}

fn unpack(dag: &MeshletDag, ids: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for &id in ids {
        let m = &dag.nodes[id as usize].meshlet;
        out.extend(pack_meshlet_indices(std::slice::from_ref(m)));
    }
    out
}

#[test]
fn mixed_cuts_preserve_split_seams_material_edges_and_coverage() {
    const N: usize = 24;
    let (mut p, mut idx) = shuffled_grid(N);
    // Mild curvature exposes folds with nonzero 3D area and zero projected area.
    for [x, y, z] in &mut p {
        *y = 0.25 * (*x * std::f32::consts::TAU / (N - 1) as f32).sin() * (*z * 0.18).cos();
    }
    for row in p.chunks_mut(N) {
        row[N - 1][1] = row[0][1];
    }
    // Two sheets meet along x = N - 1 with independent vertex IDs.
    let count = p.len() as u32;
    let second: Vec<_> = p
        .iter()
        .map(|[x, y, z]| [x + (N - 1) as f32, *y, *z])
        .collect();
    p.extend(second);
    let indices: Vec<_> = idx.iter().map(|v| v + count).collect();
    idx.extend(indices);
    let locks: Vec<_> = p.iter().map(|v| v[0] == 10.0).collect();
    let dag = build_meshlet_dag_with_locks(&p, &idx, &locks);
    assert_eq!(dag, build_meshlet_dag_with_locks(&p, &idx, &locks));
    assert!(dag.verify_monotonic_error_invariant());
    let expected = check_grid(&p, &idx);
    let far = unpack(&dag, &dag.roots);
    assert!(far.len() * 2 < idx.len());
    let mut mixed = false;
    for distance in [2.0, 40.0, 60.0, 90.0, 120.0, 250.0, 500.0, 10_000.0] {
        let ids = dag.select_lod_cut(Vec3::new(0.0, distance, 0.0), 1.0, 720.0, 10.0);
        let cut = unpack(&dag, &ids);
        let levels: BTreeSet<_> = ids
            .iter()
            .map(|&id| dag.nodes[id as usize].lod_level)
            .collect();
        mixed |= levels.len() > 1 && cut.len() < idx.len() && cut.len() > far.len();
        assert_eq!(check_grid(&p, &cut), expected);
        for y in 0..N - 1 {
            let a = (10 + y * N) as u32;
            let b = a + N as u32;
            assert_eq!(
                cut.as_chunks::<3>()
                    .0
                    .iter()
                    .filter(|t| t.contains(&a) && t.contains(&b))
                    .count(),
                2
            );
        }
    }
    assert!(mixed, "exercise a cut mixing different resolutions");
    for node in &dag.nodes {
        assert!(node.meshlet.vertices.len() <= MAX_MESHLET_VERTICES);
        assert!(node.meshlet.triangles.len() <= MAX_MESHLET_TRIANGLES);
        if !node.children.is_empty() {
            let parent = unpack(&dag, &[node.id]);
            let children = unpack(&dag, &node.children);
            assert_eq!(check_grid(&p, &parent), check_grid(&p, &children));
            assert!(parent.len() < children.len());
            assert!(node.lod_error.is_finite() && node.lod_error > 0.0);
        }
    }
}

#[test]
fn repeated_contractions_do_not_fold_an_uneven_height_field() {
    // This patch retained its boundary but developed a downward-facing
    // triangle after several individually valid contractions.
    const N: u32 = 29;
    let mut seed = 1_932_168_280_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 6
    };
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for z in 0..N {
        for x in 0..N {
            let mut jitter = || (next() % 1001) as f32 / 1000.0 - 0.5;
            points.push([
                x as f32 + jitter() * 0.125,
                jitter() * 0.6,
                z as f32 + jitter() * 0.125,
            ]);
            if x + 1 == N || z + 1 == N || ((5..8).contains(&x) && (3..6).contains(&z)) {
                continue;
            }
            let a = z * N + x;
            let (b, c, d) = (a + 1, a + N, a + N + 1);
            faces.extend(if next() % 2 == 1 {
                [[a, c, b], [b, c, d]]
            } else {
                [[a, c, d], [a, d, b]]
            });
        }
    }
    for i in (1..faces.len()).rev() {
        faces.swap(i, next() as usize % (i + 1));
    }
    let indices = faces.as_flattened();
    let dag = build_meshlet_dag(&points, indices);
    let far = unpack(&dag, &dag.roots);
    assert!(far.len() < indices.len());
    assert_eq!(check_grid(&points, &far).0, check_grid(&points, indices).0);
}

#[test]
fn constrained_or_invalid_patches_keep_original_geometry() {
    let (p, idx) = shuffled_grid(15);
    let dag = build_meshlet_dag_with_locks(&p, &idx, &vec![true; p.len()]);
    assert_eq!(dag.max_lod_level, 0);
    assert_eq!(
        unpack(&dag, &dag.roots),
        pack_meshlet_indices(&build_meshlets(&p, &idx))
    );

    let tetra = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let dag = build_meshlet_dag(&tetra, &faces);
    assert_eq!(unpack(&dag, &dag.roots), faces);
    let invalid = [0, 0, 1, 0, 1, 2, 0, 1, 3];
    let dag = build_meshlet_dag(&tetra, &invalid);
    assert_eq!(unpack(&dag, &dag.roots), invalid);
}

#[test]
fn incomplete_index_tails_are_ignored_by_both_builders() {
    let (p, idx) = shuffled_grid(14);
    let mut tail = idx.clone();
    tail.extend([u32::MAX, u32::MAX]);
    for builder in [build_meshlets, build_meshlets_ordered] {
        assert!(builder(&[], &idx).is_empty());
        assert!(builder(&p, &[u32::MAX]).is_empty());
        assert_eq!(builder(&p, &tail), builder(&p, &idx));
    }
    assert_eq!(build_meshlet_dag(&p, &tail), build_meshlet_dag(&p, &idx));
}

#[test]
fn closed_torus_cuts_retain_two_sided_edge_incidence_and_genus() {
    const N: u32 = 20;
    let mut points = Vec::new();
    let mut indices = Vec::new();
    let step = std::f32::consts::TAU / N as f32;
    for row in 0..N {
        let (s, c) = (row as f32 * step).sin_cos();
        for col in 0..N {
            let (y, r) = (col as f32 * step).sin_cos();
            points.push([(3.0 + r) * c, y, (3.0 + r) * s]);
            let a = row * N + col;
            let b = row * N + (col + 1) % N;
            let d = ((row + 1) % N) * N + col;
            let e = ((row + 1) % N) * N + (col + 1) % N;
            indices.extend([a, b, d, b, e, d]);
        }
    }
    let mut ring = vec![false; points.len()];
    ring[..N as usize].fill(true);
    let dag = build_meshlet_dag_with_locks(&points, &indices, &ring);
    assert!(unpack(&dag, &dag.roots).len() < indices.len());
    for distance in [1.0, 12.0, 60.0, 120.0, 1e6] {
        let cut = dag.select_lod_cut(Vec3::Z * distance, 1.0, 720.0, 6.0);
        let ids = unpack(&dag, &cut);
        let mut edges = BTreeSet::new();
        let mut volume = 0.0;
        for t in ids.as_chunks::<3>().0 {
            for i in 0..3 {
                assert!(edges.insert((t[i], t[(i + 1) % 3])));
            }
            let [a, b, c] = t.map(|v| Vec3::from_array(points[v as usize]));
            assert!((b - a).cross(c - a).length_squared() > 0.0);
            volume += a.dot(b.cross(c)) / 6.0;
        }
        assert!(volume > 0.0);
        for i in 0..N {
            assert!(edges.contains(&(i, (i + 1) % N)));
        }
        assert!(edges.iter().all(|&(a, b)| edges.contains(&(b, a))));
        let vertices = ids.iter().collect::<BTreeSet<_>>().len();
        assert_eq!(
            vertices + ids.len() / 3,
            edges.len() / 2,
            "torus has Euler characteristic zero"
        );
    }
}
