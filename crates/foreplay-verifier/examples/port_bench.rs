// SPDX-License-Identifier: GPL-3.0-only
//! Run with `cargo run --locked --release -p foreplay-verifier --example port_bench`.
//! The same fixtures exercise the public engine entry points before and after a port.

use bevy_math::{Mat4, Vec3};
use foreplay_core::NavMesh3D;
use foreplay_ir::NodeId;
use foreplay_physics::{
    BodyType, CharacterBody3DController, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D,
};
use foreplay_render::meshlet::{
    Meshlet, MeshletDag, build_meshlet_dag, build_meshlets, cull_meshlets,
};
use foreplay_render::{Frustum, GpuVisBufVertex, PerspectiveCamera3D, build_visbuf_meshlets};
use serde_json::json;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::{Duration, Instant};

// Warm up and choose a batch long enough to amortize clock reads even for small queries.
fn median_ns<T>(mut operation: impl FnMut() -> T) -> f64 {
    let mut batch = |count| {
        let start = Instant::now();
        for _ in 0..count {
            black_box(operation());
        }
        start.elapsed()
    };
    let mut count = 1_u32;
    while batch(count) < Duration::from_millis(8) {
        count *= 2;
    }
    let mut samples = [Duration::ZERO; 11];
    for sample in &mut samples {
        *sample = batch(count);
    }
    samples.sort_unstable();
    samples[samples.len() / 2].as_secs_f64() * 1e9 / f64::from(count)
}

fn terrain(side: u32, shuffle: bool, split: bool) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut positions: Vec<_> = (0..side * side)
        .map(|i| {
            let x = (i % side) as f32;
            let z = (i / side) as f32;
            [x, 0.25 * (x * 0.2).sin() * (z * 0.18).cos(), z]
        })
        .collect();
    // Duplicate the middle column on one side to model an authored texture seam.
    if split {
        for row in 0..side {
            positions.push(positions[(row * side + side / 2) as usize]);
        }
    }
    let mut faces = Vec::new();
    for z in 0..side - 1 {
        for x in 0..side - 1 {
            let origin = z * side + x;
            let right = origin + 1;
            let (left, below) = if split && x == side / 2 {
                let seam = side * side + z;
                (seam, seam + 1)
            } else {
                (origin, origin + side)
            };
            faces.push([left, below, right]);
            faces.push([right, below, right + side]);
        }
    }
    if shuffle {
        let mut seed = 27_u32;
        for i in (1..faces.len()).rev() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            faces.swap(i, seed as usize % (i + 1));
        }
    }
    (positions, faces.into_flattened())
}

fn faces(meshlet: &Meshlet) -> impl Iterator<Item = [u32; 3]> + '_ {
    meshlet
        .triangles
        .iter()
        .map(|t| t.map(|v| meshlet.vertices[usize::from(v)]))
}

// Shared, oppositely oriented edges cancel. An open crack changes the resulting boundary.
fn boundary_difference(original: &[[u32; 3]], cut: &[[u32; 3]]) -> usize {
    let mut edges = BTreeMap::new();
    for (triangles, sign) in [(original, 1_i32), (cut, -1)] {
        for &[a, b, c] in triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *edges.entry((u.min(v), u.max(v))).or_insert(0) += if u < v { sign } else { -sign };
            }
        }
    }
    edges.values().filter(|&&balance| balance != 0).count()
}

fn ground_area(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> f32 {
    triangles
        .iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|v| Vec3::from(positions[v as usize]));
            (b - a).cross(c - a).y * 0.5
        })
        .sum()
}

fn geometry() {
    for (label, side, shuffled) in [
        ("grid", 64, false),
        ("shuffled", 64, true),
        ("large_shuffled", 256, true),
    ] {
        let (positions, indices) = terrain(side, shuffled, false);
        let build = || build_meshlets(black_box(&positions), black_box(&indices));
        let meshlets = build();
        let mut packed: Vec<_> = meshlets.iter().flat_map(faces).collect();
        let mut input = indices.as_chunks::<3>().0.to_vec();
        input.sort_unstable();
        packed.sort_unstable();
        assert_eq!(input, packed);
        let vertex_references: usize = meshlets.iter().map(|m| m.vertices.len()).sum();
        let mean_radius = meshlets.iter().map(|m| m.radius).sum::<f32>() / meshlets.len() as f32;
        println!(
            "{}",
            json!({
                "case": format!("cluster_{label}"), "median_ns": median_ns(build),
                "triangles": input.len(), "meshlets": meshlets.len(), "vertex_refs": vertex_references,
                "mean_radius": mean_radius,
            })
        );

        // The terrain faces this camera. Every rejected triangle must be
        // completely outside at least one frustum plane.
        let center = Vec3::new(0.5, 0.0, 0.5) * (side - 1) as f32;
        let camera = center + Vec3::Y * (side as f32 * 0.25);
        let mut view = PerspectiveCamera3D::new(camera, 60.0, 1.0);
        view.look_at(center, Vec3::NEG_Z);
        let frustum = Frustum::from_view_projection(&view.view_projection_matrix());
        let cull = || cull_meshlets(black_box(&meshlets), black_box(&frustum), black_box(camera));
        let visible = cull();
        let mut retained = vec![false; meshlets.len()];
        let mut submitted = 0;
        for &i in &visible {
            retained[i] = true;
            submitted += meshlets[i].triangles.len();
        }
        for (meshlet, keep) in meshlets.iter().zip(retained) {
            if !keep {
                for face in faces(meshlet) {
                    let p = face.map(|i| Vec3::from(positions[i as usize]));
                    assert!(
                        frustum
                            .planes
                            .iter()
                            .any(|plane| p.iter().all(|&v| plane.distance_to(v) < 0.0))
                    );
                }
            }
        }
        println!(
            "{}",
            json!({
                "case": format!("cull_{label}"), "median_ns": median_ns(cull),
                "visible_meshlets": visible.len(), "submitted_triangles": submitted,
            })
        );

        if side == 64 && shuffled {
            // VisBuffer uses six bits per primitive, splitting larger clusters.
            let vertices: Vec<_> = positions
                .iter()
                .map(|&position| GpuVisBufVertex {
                    position,
                    ..Default::default()
                })
                .collect();
            let pack = || {
                build_visbuf_meshlets(
                    black_box(&vertices),
                    black_box(&indices),
                    0,
                    0,
                    Mat4::IDENTITY,
                )
            };
            let (descs, mut stream) = pack();
            let (drawn, tail) = stream.as_chunks_mut::<3>();
            assert!(tail.is_empty());
            drawn.sort_unstable();
            assert_eq!(drawn, input.as_slice());
            println!(
                "{}",
                json!({
                    "case": "visbuf_pack", "median_ns": median_ns(pack), "draws": descs.len(),
                    "descriptor_bytes": std::mem::size_of_val(descs.as_slice()),
                })
            );
        }
    }

    let (positions, indices) = terrain(64, true, true);
    let build = || build_meshlet_dag(black_box(&positions), black_box(&indices));
    let dag = build();
    let input = indices.as_chunks::<3>().0;
    println!(
        "{}",
        json!({
            "case": "lod_bake", "median_ns": median_ns(build),
            "leaves": dag.nodes.iter().filter(|n| n.children.is_empty()).count(),
            "levels": dag.max_lod_level + 1, "nodes": dag.nodes.len(), "triangles": input.len(),
        })
    );
    // Both builders select a mix of leaves and parents at the middle distance.
    for (view, height) in [("near", 3.0), ("mid", 2048.0), ("far", 1e6)] {
        let camera = Vec3::new(32.0, height, 32.0);
        let select = || dag.select_lod_cut(black_box(camera), 1.05, 1080.0, 2.0);
        let cut = select();
        let mut level_counts = BTreeMap::new();
        for &i in &cut {
            *level_counts
                .entry(dag.nodes[i as usize].lod_level)
                .or_insert(0_usize) += 1;
        }
        let max_error = cut
            .iter()
            .map(|&i| {
                let node = &dag.nodes[i as usize];
                MeshletDag::projected_error_px(
                    node.lod_error,
                    node.meshlet.center,
                    node.meshlet.radius,
                    camera,
                    1.05,
                    1080.0,
                )
            })
            .fold(0.0_f32, f32::max);
        let triangles: Vec<_> = cut
            .iter()
            .flat_map(|&i| faces(&dag.nodes[i as usize].meshlet))
            .collect();
        println!(
            "{}",
            json!({
                "case": format!("lod_{view}_cut"), "median_ns": median_ns(select), "meshlets": cut.len(),
                "camera_height": height, "meshlets_per_level": level_counts,
                "triangles": triangles.len(), "boundary_mismatches": boundary_difference(input, &triangles),
                "area_ratio": ground_area(&positions, &triangles) / ground_area(&positions, input),
                "max_estimated_error_px": max_error,
            })
        );
    }
}

fn slab(space: &mut RapierSpace3D, id: u32, position: Vec3, half_extents: Vec3) {
    let node = NodeId::new(id, 1).unwrap();
    space.add_rigid_body(
        node,
        &RigidBodyConfig3D {
            body_type: BodyType::Fixed,
            position,
            ..Default::default()
        },
    );
    space.add_collider(node, ShapeConfig3D::Cuboid { half_extents }, 0.0, 0.0, 1, 1);
}

fn stairs() {
    let capsule = ShapeConfig3D::CapsuleY {
        half_height: 0.25,
        radius: 0.25,
    }
    .to_shared_shape();
    for (label, height, ceiling, ticks) in [
        ("flat", 0.0, false, 1),
        ("curb", 0.3, false, 1),
        ("low_ceiling", 0.3, true, 1),
        ("high_step", 0.5, false, 1),
        ("curb_60hz", 0.3, false, 20),
    ] {
        let mut space = RapierSpace3D::new();
        slab(&mut space, 1, Vec3::ZERO, Vec3::new(10.0, 0.1, 10.0));
        if height > 0.0 {
            slab(
                &mut space,
                2,
                Vec3::new(3.0, 0.1 + height / 2.0, 0.0),
                Vec3::new(1.0, height / 2.0, 2.0),
            );
        }
        if ceiling {
            slab(
                &mut space,
                3,
                Vec3::new(2.0, 1.3, 0.0),
                Vec3::new(2.0, 0.1, 2.0),
            );
        }
        let mut start =
            CharacterBody3DController::new(NodeId::new(4, 1).unwrap(), Vec3::new(1.5, 0.61, 0.0));
        start.step_height = 0.35;
        assert!(start.apply_floor_snap(&space, &capsule));
        let dt = if ticks == 1 { 0.2 } else { 1.0 / 60.0 };
        let walk = || {
            let mut actor = black_box(&start).clone();
            let mut excess = 0.0_f32;
            for _ in 0..ticks {
                let x = actor.position.x;
                actor.velocity = Vec3::X * 3.0;
                actor.move_and_slide(dt, &space, &capsule);
                excess = excess.max(actor.position.x - x - 3.0 * dt);
            }
            (actor.position - start.position, actor.is_on_floor(), excess)
        };
        let (delta, grounded, excess) = walk();
        println!(
            "{}",
            json!({
                "case": format!("walk_{label}"), "median_ns": median_ns(walk), "ticks": ticks,
                "travel_m": delta.x, "rise_m": delta.y, "grounded": grounded, "max_excess_m": excess,
            })
        );
    }
}

fn navigation() {
    for (count, bend) in [(2, false), (32, false), (32, true), (256, false)] {
        let mut mesh = NavMesh3D::new();
        let mut target = [0.0; 3];
        for i in 0..count {
            let (x, z) = if bend && i >= count / 2 {
                (count / 2 - 1, i - count / 2 + 1)
            } else {
                (i, 0)
            };
            let (x, z) = (x as f32, z as f32);
            mesh.add_polygon(vec![
                [x, 0.0, z],
                [x + 1.0, 0.0, z],
                [x + 1.0, 0.0, z + 1.0],
                [x, 0.0, z + 1.0],
            ]);
            target = [x + 0.9, 0.0, z + 0.9];
        }
        let start = [0.1, 0.0, 0.1];
        let query = || mesh.find_path(black_box(start), black_box(target)).unwrap();
        let path = query();
        let length: f32 = path
            .windows(2)
            .map(|p| Vec3::from(p[0]).distance(p[1].into()))
            .sum();
        let corridor = if bend { "bend" } else { "straight" };
        println!(
            "{}",
            json!({
                "case": format!("nav_{corridor}_{count}"), "median_ns": median_ns(query),
                "waypoints": path.len(), "length_m": length,
            })
        );

        // This additional measurement uses the new API for repeated queries.
        let prepared = mesh.prepare();
        let cached = || {
            prepared
                .find_path(black_box(start), black_box(target))
                .unwrap()
        };
        assert_eq!(path, cached());
        println!(
            "{}",
            json!({
                "case": format!("nav_prepared_{corridor}_{count}"),
                "median_ns": median_ns(cached), "prepare_ns": median_ns(|| black_box(&mesh).prepare()),
            })
        );
    }
}

fn main() {
    geometry();
    stairs();
    navigation();
}
