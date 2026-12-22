// SPDX-License-Identifier: GPL-3.0-only

use bevy_math::Vec3;
use foreplay_core::NavMesh3D;
use foreplay_ir::NodeId;
use foreplay_physics::{
    BodyType, CharacterBody3DController, RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D,
};
use foreplay_render::meshlet::{MeshletDag, build_meshlet_dag};
use proptest::prelude::*;
use std::collections::BTreeSet;

#[test]
fn package_draw_ranges_address_the_reordered_faces() {
    use foreplay_export::{
        DEFAULT_BOBBIN_AOT_WGSL, ReleaseOptimizationProfile, SexPkgZeroBaker,
        UniversalPackageProfile, UniversalPackager,
    };
    use foreplay_ir::IrScene;
    use foreplay_player::{ZeroParseImageView, ZeroParseSlabKind};
    use foreplay_render::meshlet::{build_meshlets, pack_gpu_meshlets, pack_meshlet_indices};

    let points: Vec<_> = (0..256)
        .map(|i| [(i % 16) as f32, 0., (i / 16) as f32])
        .collect();
    let indices: Vec<_> = (0..240)
        .rev()
        .filter(|i| i % 16 != 15)
        .flat_map(|i| [i, i + 16, i + 1, i + 1, i + 16, i + 17])
        .collect();
    let clusters = build_meshlets(&points, &indices);
    let draws = pack_gpu_meshlets(&clusters);
    let expected = pack_meshlet_indices(&clusters);
    assert!(draws.len() > 1);
    assert_ne!(expected, indices);

    let scene = IrScene::new("Clustered terrain");
    let meshes = [(1, points, indices)];
    let (zero, _) = SexPkgZeroBaker::new().bake(&scene, &meshes, &[]);
    let (universal, _) = UniversalPackager::package_scene(
        &scene,
        &meshes,
        &[],
        DEFAULT_BOBBIN_AOT_WGSL,
        UniversalPackageProfile::DualUniversal,
        ReleaseOptimizationProfile::default(),
    );
    for image in [zero, universal] {
        let view = ZeroParseImageView::mount(&image).unwrap();
        let page = view.slab_bytes(ZeroParseSlabKind::MeshletPage, 1).unwrap();
        let word = |i: usize| u32::from_le_bytes(page[i..i + 4].try_into().unwrap());
        assert_eq!(word(0) as usize, draws.len());
        assert_eq!(word(8) as usize, expected.len());
        // Each 48-byte descriptor addresses a global draw and an implicit
        // stream of local u8 indices after the vertex lookup table.
        let mut cursor = 16 + 48 * draws.len();
        for (id, draw) in draws.iter().enumerate() {
            let offset = 16 + 48 * id + 32;
            let (count, start, vertices) = (word(offset), word(offset + 4), word(offset + 8));
            assert_eq!([count, start, 0, word(offset + 12)], draw.draw_info);
            let local = cursor + 4 * vertices as usize;
            for i in 0..count {
                let v = page[local + i as usize];
                assert!(u32::from(v) < vertices);
                assert_eq!(
                    word(cursor + 4 * usize::from(v)),
                    expected[(start + i) as usize]
                );
            }
            cursor = (local + count as usize).next_multiple_of(4);
        }
        assert_eq!(cursor, page.len());
    }
}

// Each interior half-edge cancels its reverse. Keep the orientations of
// both loops, so filling the hole cannot pass an outer-perimeter check.
fn boundary(edges: &BTreeSet<(u32, u32)>) -> BTreeSet<(u32, u32)> {
    edges
        .iter()
        .copied()
        .filter(|&(a, b)| !edges.contains(&(b, a)))
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn lod_keeps_interior_holes_and_pixel_budget(
        side in 9_u32..19,
        hole in 1_u32..5,
        diagonals in any::<u64>(),
        height in 5.0_f32..5000.0,
    ) {
        let points: Vec<_> = (0..side*side)
            .map(|i| [(i % side) as f32, 0.0, (i / side) as f32])
            .collect();
        let mut triangles = Vec::new();
        let mut input = BTreeSet::new();
        for z in 0..side - 1 {
            for x in 0..side - 1 {
                if (2..2 + hole).contains(&x) && (2..2 + hole).contains(&z) {
                    continue;
                }
                let a = z * side + x;
                let (b, c, d) = (a + 1, a + side, a + side + 1);
                let pair = if diagonals >> (a % 64) & 1 == 0 {
                    [[a, c, b], [b, c, d]]
                } else {
                    [[a, c, d], [a, d, b]]
                };
                for [p, q, r] in pair {
                    input.extend([(p, q), (q, r), (r, p)]);
                    triangles.extend([p, q, r]);
                }
            }
        }
        let dag = build_meshlet_dag(&points, &triangles);
        let camera = Vec3::Y * height;
        let selected = dag.select_lod_cut(camera, 1.05, 1080.0, 2.0);
        let expected = boundary(&input);
        for (cut, check_error) in [(&selected, true), (&dag.roots, false)] {
            let mut output = BTreeSet::new();
            for &id in cut {
                let node = &dag.nodes[id as usize];
                let m = &node.meshlet;
                if check_error {
                    let px = MeshletDag::projected_error_px(
                        node.lod_error, m.center, m.radius, camera, 1.05, 1080.0,
                    );
                    prop_assert!(px <= 2.0);
                }
                for face in &m.triangles {
                    let [p, q, r] = face.map(|i| m.vertices[i as usize]);
                    let [a, b, c] = [p, q, r].map(|i| Vec3::from(points[i as usize]));
                    prop_assert!((b - a).cross(c - a).y > 0.0);
                    for edge in [(p, q), (q, r), (r, p)] {
                        prop_assert!(output.insert(edge));
                    }
                }
            }
            prop_assert_eq!(&expected, &boundary(&output));
        }
    }
}

// A corridor of trapezoids has a single polygon route. Its shortest path can
// turn only at portal endpoints, so a visibility graph gives an independent
// reference for the funnel, including grazing and collinear contacts.
fn visible(a: Vec3, b: Vec3, gates: &[[f32; 2]]) -> bool {
    b.x > a.x
        && (a.x as usize + 1..b.x as usize).all(|i| {
            let offset = (i as f32 - a.x) * (b.z - a.z);
            let [lo, hi] = gates[i];
            (lo - a.z) * (b.x - a.x) <= offset && offset <= (hi - a.z) * (b.x - a.x)
        })
}

fn shortest_distance(start: Vec3, end: Vec3, gates: &[[f32; 2]]) -> f32 {
    let mut costs = vec![(start, 0.0)];
    for (i, limits) in gates.iter().enumerate().skip(1) {
        for &z in limits {
            let point = Vec3::new(i as f32, 0.0, z);
            let best = costs
                .iter()
                .filter(|&&(prev, _)| visible(prev, point, gates))
                .map(|&(prev, cost)| cost + prev.distance(point))
                .fold(f32::INFINITY, f32::min);
            if point == end {
                return best;
            }
            costs.push((point, best));
        }
    }
    unreachable!("end is on the last gate")
}

proptest! {
    #[test]
    fn funnel_matches_visibility_graph(
        bounds in proptest::collection::vec((-10_i16..10, 1_i16..12, any::<bool>()), 3..18)
    ) {
        let gates: Vec<_> = bounds.iter().map(|&(z, width, _)| [z as f32, (z + width) as f32]).collect();
        let mut mesh = NavMesh3D::new();
        let point = |i: usize, side: usize| [i as f32, 0.0, gates[i][side]];
        for (i, &(_, _, reverse)) in bounds.iter().take(bounds.len() - 1).enumerate() {
            let mut quad = vec![point(i, 0), point(i, 1), point(i + 1, 1), point(i + 1, 0)];
            if reverse {
                quad.reverse();
            }
            mesh.add_polygon(quad);
        }
        let start = point(0, 0);
        let end = point(gates.len() - 1, 1);
        let expected = shortest_distance(start.into(), end.into(), &gates);
        let path = mesh.find_path(start, end).unwrap();
        let mut reverse = mesh.prepare().find_path(end, start).unwrap();
        reverse.reverse();
        for route in [path, reverse] {
            prop_assert_eq!(route.first(), Some(&start));
            prop_assert_eq!(route.last(), Some(&end));
            let mut distance = 0.0;
            for pair in route.windows(2) {
                let (a, b) = (Vec3::from(pair[0]), Vec3::from(pair[1]));
                prop_assert!(visible(a, b, &gates));
                distance += a.distance(b);
            }
            prop_assert!((distance - expected).abs() < 1e-4);
        }
    }
}

#[test]
fn grounded_capsule_traverses_three_risers_under_gravity_at_multiple_rates() {
    let mut space = RapierSpace3D::new();
    for (id, x, width, height) in [
        (1, -1.0, 4.0, 0.0),
        (2, 1.3, 0.6, 0.2),
        (3, 1.9, 0.6, 0.4),
        (4, 3.2, 2.0, 0.6),
    ] {
        let node = NodeId::new(id, 1).unwrap();
        space.add_rigid_body(
            node,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                position: Vec3::new(x, height - 0.5, 0.0),
                ..Default::default()
            },
        );
        let half_extents = Vec3::new(width * 0.5, 0.5, 2.0);
        space.add_collider(node, ShapeConfig3D::Cuboid { half_extents }, 0., 0., 1, 1);
    }
    let shape = ShapeConfig3D::CapsuleY {
        half_height: 0.25,
        radius: 0.25,
    }
    .to_shared_shape();
    for hz in [30, 60, 120] {
        let dt = 1.0 / hz as f32;
        let mut body = CharacterBody3DController::new(NodeId::new(5, 1).unwrap(), Vec3::Y * 0.51);
        body.step_height = 0.25;
        assert!(body.apply_floor_snap(&space, &shape));
        for _ in 0..hz {
            let start = body.position;
            body.velocity = Vec3::new(3., -9.81 * dt, 0.);
            body.move_and_slide(dt, &space, &shape);
            let delta = body.position - start;
            assert!(delta.x <= 3. * dt + 1e-4, "travel {delta:?} at {hz} Hz");
            assert!(delta.y <= body.step_height + 1e-4);
        }
        assert!(
            body.position.x > 2.5 && body.is_on_floor(),
            "{hz} Hz {body:?}"
        );
        assert!(
            (body.position.y - 1.1).abs() < 0.003,
            "{hz} Hz {:?}",
            body.position
        );
    }
}
