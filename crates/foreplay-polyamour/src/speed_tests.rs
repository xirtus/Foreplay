// SPDX-License-Identifier: MPL-2.0
//! Timings and content hashes of the polygon and UV tools. The hashes must stay the same when
//! one of the tools is only made faster.
//!
//! `cargo test --release -p foreplay-polyamour --lib speed_tests -- --ignored --nocapture --test-threads=1`

use bevy_math::Vec3;

use crate::bevel::{BevelParams, BevelProfile, bevel};
use crate::extrude::{ExtrudeDirection, ExtrudeParams, ExtrudeWhat, InsetMode, extrude};
use crate::geo_detail::GeoDetail;
use crate::geo_fingerprint::content_hash;
use crate::mesh::PolyMesh;
use crate::offset_events::StopPolicy;
use crate::primitives::{primitive_cube, primitive_cylinder, primitive_grid};
use crate::sop_modeling::{SubdivideParams, subdivide};
use crate::uv_chain::{AutoUvCharts, UvLayoutNode, auto_uv};

fn cubes(count: usize) -> GeoDetail {
    let mut mesh = PolyMesh::new();
    for i in 0..count {
        let c = primitive_cube(1.0);
        let base = mesh.positions.len() as u32;
        let at = Vec3::new((i % 30) as f32 * 2.0, 0.0, (i / 30) as f32 * 2.0);
        for v in &c.positions {
            mesh.add_vertex(*v + at);
        }
        for f in &c.faces {
            let idx: Vec<u32> = f.verts.iter().map(|k| k + base).collect();
            mesh.add_face(idx, f.uvs.clone(), false, 0);
        }
    }
    GeoDetail::from_polymesh(&mesh)
}

fn bumpy(mut g: GeoDetail) -> GeoDetail {
    for i in 0..g.point_count {
        let p = g.point_position(i);
        let d = Vec3::new(
            (7.0 * p.y + 3.0 * p.z).sin(),
            (5.0 * p.x + 2.0 * p.z).cos(),
            (6.0 * p.x + 4.0 * p.y).sin(),
        );
        g.set_point_position(i, p + d * 0.06);
    }
    g
}

/// Cube-sphere with bumps, `12 n^2` triangles.
fn rock(n: u32) -> GeoDetail {
    let mut ids = std::collections::BTreeMap::new();
    let mut g = GeoDetail::new();
    for axis in 0..3 {
        for side in [0, n] {
            for i in 0..n {
                for j in 0..n {
                    let mut f: Vec<u32> = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                        .iter()
                        .map(|(a, b)| {
                            let mut c = [0; 3];
                            c[axis] = side;
                            c[(axis + 1) % 3] = *a;
                            c[(axis + 2) % 3] = *b;
                            *ids.entry(c).or_insert_with(|| {
                                let v = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
                                let p = (v / n as f32 - 0.5).normalize();
                                let r = 1.0 + 0.1 * (3.0 * p.x).sin() * (2.5 * p.y + p.z).cos();
                                g.add_point(p * r) as u32
                            })
                        })
                        .collect();
                    if side == 0 {
                        f.reverse();
                    }
                    g.add_polygon(&f, &[[0.0; 2]; 4], None, 0, false);
                }
            }
        }
    }
    g
}

fn grouped(mut g: GeoDetail) -> GeoDetail {
    use crate::geo_detail::GroupDomain;
    g.rebuild_edge_table();
    for i in 0..g.edge_table.len() {
        g.set_group_member(GroupDomain::Edge, "some", i, i % 3 == 0);
    }
    for i in 0..g.prim_count {
        g.set_group_member(GroupDomain::Prim, "faces", i, i % 2 == 0);
    }
    for i in 0..g.point_count {
        g.set_group_member(GroupDomain::Point, "dots", i, i % 5 == 0);
    }
    g
}

fn report(name: &str, h: impl std::fmt::Debug, runs: u32, mut f: impl FnMut()) {
    let mut best = f64::MAX;
    for _ in 0..runs {
        let t = std::time::Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("TIME {name}: {best:.1} ms");
    println!("HASH {name}: {h:?}");
}

#[test]
#[ignore = "timing and hashes; run in release"]
fn speed_bevel() {
    let sub = |g: &GeoDetail| subdivide(g, &SubdivideParams::default()).unwrap().0;
    let shapes = [
        ("cubes", cubes(4)),
        ("bumpy", grouped(bumpy(sub(&cubes(2))))),
        (
            "grid",
            grouped(bumpy(GeoDetail::from_polymesh(&primitive_grid(
                2.0, 2.0, 9, 9,
            )))),
        ),
        (
            "tube",
            grouped(GeoDetail::from_polymesh(&primitive_cylinder(0.5, 1.0, 12))),
        ),
    ];
    for (name, g) in &shapes {
        for (k, profile) in [
            BevelProfile::Open,
            BevelProfile::Chamfer,
            BevelProfile::Round,
            BevelProfile::Support,
            BevelProfile::Ramp(vec![0.5, 0.8, 0.2, 0.5]),
        ]
        .into_iter()
        .enumerate()
        {
            let mut line = Vec::new();
            for segments in 1..6 {
                for width in [0.02, 0.09, 0.4] {
                    for stop in [StopPolicy::Pair, StopPolicy::Loop, StopPolicy::Never] {
                        for edge_group in [None, Some("some".to_string())] {
                            if edge_group.is_some() && !g.edge_groups.contains_key("some") {
                                continue;
                            }
                            let p = BevelParams {
                                min_angle_deg: 4.0,
                                width: Some(width),
                                segments,
                                profile: profile.clone(),
                                stop,
                                edge_group,
                                convexity: 1.0 - 0.25 * segments as f32,
                                ..Default::default()
                            };
                            let (out, delta, r) = bevel(g, &p).unwrap();
                            line.push((content_hash(&out), format!("{delta:?}{r:?}")));
                        }
                    }
                }
            }
            println!("HASH bevel {name} {k}: {}", digest(&line));
        }
    }
    let g = cubes(834);
    let p = BevelParams {
        width: Some(0.1),
        segments: 2,
        ..Default::default()
    };
    let (out, delta, r) = bevel(&g, &p).unwrap();
    let h = digest(&(content_hash(&out), delta, r));
    report("bevel 10k edges 2 rows", h, 7, || {
        bevel(&g, &p).unwrap();
    });
    // width drag in a graph; every width is new to the cache
    use crate::sop_dag::{SopCache, SopDag, SopOp};
    let input = std::sync::Arc::new(g);
    let mut dag = SopDag::new();
    let port = dag.add_node("in", SopOp::InputPort { port_index: 0 });
    let node = dag.add_node("bevel", SopOp::Bevel(p.clone()));
    dag.connect(port, 0, node, 0).unwrap();
    dag.set_display_node(node).unwrap();
    let mut cache = SopCache::new();
    let mut width = 0.1;
    let mut cook = |cache: &mut SopCache| {
        width += 0.001;
        let p = BevelParams {
            width: Some(width),
            ..p.clone()
        };
        dag.get_node_mut(node).unwrap().op = SopOp::Bevel(p);
        dag.cook(cache, &[input.clone()], &Default::default())
            .unwrap();
    };
    report("graph bevel cold", "", 7, || cook(&mut SopCache::new()));
    cook(&mut cache);
    report("graph bevel width drag", "", 7, || cook(&mut cache));
}

fn digest(v: &impl std::fmt::Debug) -> String {
    // FNV-1a over the debug text
    let h = format!("{v:?}")
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
    format!("{h:016x}")
}

#[test]
#[ignore = "timing and hashes; run in release"]
fn speed_extrude() {
    let shapes = [
        ("cubes", grouped(cubes(3))),
        (
            "grid",
            grouped(bumpy(GeoDetail::from_polymesh(&primitive_grid(
                2.0, 2.0, 9, 9,
            )))),
        ),
        (
            "flat",
            grouped(GeoDetail::from_polymesh(&primitive_grid(2.0, 2.0, 7, 5))),
        ),
        (
            "tube",
            grouped(GeoDetail::from_polymesh(&primitive_cylinder(0.5, 1.0, 12))),
        ),
    ];
    for (name, g) in &shapes {
        for what in [ExtrudeWhat::EachFace, ExtrudeWhat::Islands] {
            let mut line = Vec::new();
            for direction in [
                ExtrudeDirection::IslandNormal,
                ExtrudeDirection::PointNormals,
                ExtrudeDirection::EvenThickness,
            ] {
                for inset_mode in [
                    InsetMode::Stop,
                    InsetMode::StopTogether,
                    InsetMode::Merge,
                    InsetMode::Unlimited,
                    InsetMode::Roof {
                        slope_deg: 30.0,
                        max_height: 0.05,
                    },
                ] {
                    for inset in [0.0, 0.03, 0.4, -0.02] {
                        for group in [None, Some("faces".to_string())] {
                            let p = ExtrudeParams {
                                what,
                                direction,
                                inset_mode,
                                inset,
                                group,
                                divisions: 1 + (inset > 0.0) as u32,
                                output_back: inset > 0.1,
                                ..Default::default()
                            };
                            line.push(match extrude(g, &p) {
                                Ok((out, delta, r)) => (
                                    format!("{:?}", content_hash(&out)),
                                    format!("{delta:?}{r:?}"),
                                ),
                                Err(e) => (String::new(), e.to_string()),
                            });
                        }
                    }
                }
            }
            println!("HASH extrude {name} {what:?}: {}", digest(&line));
        }
    }
    let g = GeoDetail::from_polymesh(&primitive_grid(100.0, 100.0, 100, 100));
    for what in [ExtrudeWhat::EachFace, ExtrudeWhat::Islands] {
        let p = ExtrudeParams {
            what,
            inset: 0.1,
            ..Default::default()
        };
        let (out, delta, r) = extrude(&g, &p).unwrap();
        let h = digest(&(content_hash(&out), delta, r));
        report(&format!("extrude 10k faces {what:?}"), h, 7, || {
            extrude(&g, &p).unwrap();
        });
    }
}

#[test]
#[ignore = "timing and hashes; run in release"]
fn speed_uv() {
    for (name, g, runs) in [
        ("cubes 40", cubes(34), 3),
        (
            "tube",
            GeoDetail::from_polymesh(&primitive_cylinder(0.5, 1.0, 48)),
            3,
        ),
        ("rock 1k", rock(9), 3),
        ("rock 100k", rock(91), 2),
    ] {
        let mut out = g.clone();
        let r = auto_uv(&mut out, &AutoUvCharts::default()).unwrap();
        let h = digest(&(content_hash(&out), r));
        report(&format!("auto uv {name}"), h, runs, || {
            auto_uv(&mut g.clone(), &AutoUvCharts::default()).unwrap();
        });
    }
}

#[test]
#[ignore = "timing and hashes; run in release"]
fn speed_pack() {
    // 200 rectangles and rings of many sizes
    let mut g = GeoDetail::new();
    for i in 0..200u32 {
        let (w, h) = (
            0.3 + (i * 37 % 17) as f32 * 0.1,
            0.2 + (i * 53 % 23) as f32 * 0.07,
        );
        let at = Vec3::new((i % 20) as f32 * 3.0, 0.0, (i / 20) as f32 * 3.0);
        let q = [[0.0, 0.0], [0.0, h], [w * 0.4, h * 0.7], [w, h], [w, 0.0]];
        let pts: Vec<u32> = q
            .iter()
            .map(|p| g.add_point(at + Vec3::new(p[0], 0.0, p[1])) as u32)
            .collect();
        g.add_polygon(&pts, &q, None, 0, false);
    }
    let mut out = g.clone();
    let node = UvLayoutNode::default();
    let r = crate::uv_chain::uv_layout(&mut out, &node).unwrap();
    let h = digest(&(content_hash(&out), r));
    report("pack 200 charts", h, 5, || {
        crate::uv_chain::uv_layout(&mut g.clone(), &node).unwrap();
    });
}
