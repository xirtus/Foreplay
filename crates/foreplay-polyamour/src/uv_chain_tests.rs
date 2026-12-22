// SPDX-License-Identifier: MPL-2.0
//! Acceptance tests of the UV chain.

use std::collections::BTreeSet;

use bevy_math::{Quat, Vec3};

use crate::geo_detail::{AttrColumn, AttrDomain, GeoDetail, GeoPrimKind, GroupDomain};
use crate::mesh::PolyMesh;
use crate::primitives::*;
use crate::sop_dag::{SopCache, SopDag, SopOp};
use crate::uv_chain::*;
use crate::wrangle_vm::WrangleEvalContext;

fn geo(points: &[Vec3], faces: &[Vec<u32>]) -> GeoDetail {
    let mut g = GeoDetail::new();
    for p in points {
        g.add_point(*p);
    }
    for f in faces {
        g.add_polygon(f, &vec![[0.0; 2]; f.len()], None, 0, false);
    }
    g
}

fn poly(m: &PolyMesh) -> GeoDetail {
    GeoDetail::from_polymesh(m)
}

/// Box of `n` quads per side with shared corner points.
fn cube(size: Vec3, n: u32) -> GeoDetail {
    let mut ids = std::collections::BTreeMap::new();
    let (mut pts, mut faces) = (Vec::new(), Vec::new());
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
                                pts.push((v / n as f32 - 0.5) * size);
                                pts.len() as u32 - 1
                            })
                        })
                        .collect();
                    if side == 0 {
                        f.reverse();
                    }
                    faces.push(f);
                }
            }
        }
    }
    geo(&pts, &faces)
}

fn append(dst: &mut GeoDetail, src: &GeoDetail, place: impl Fn(Vec3) -> Vec3, flip: bool) {
    let base = dst.point_count as u32;
    for i in 0..src.point_count {
        dst.add_point(place(src.point_position(i)));
    }
    for p in &src.primitives {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *p
        {
            let mut f: Vec<u32> = (vert_start..vert_start + vert_count)
                .map(|v| base + src.vertex_point_ref(v as usize))
                .collect();
            if flip {
                f.reverse();
            }
            dst.add_polygon(&f, &vec![[0.0; 2]; f.len()], None, 0, false);
        }
    }
}

fn moved(mut g: GeoDetail, f: impl Fn(Vec3) -> Vec3) -> GeoDetail {
    for i in 0..g.point_count {
        let p = f(g.point_position(i));
        g.set_point_position(i, p);
    }
    g
}

/// Tube along Y without caps.
fn tube(r: f32, h: f32, n: u32, rows: u32, bend: impl Fn(Vec3) -> Vec3) -> GeoDetail {
    let mut pts = Vec::new();
    let mut faces = Vec::new();
    for j in 0..=rows {
        for i in 0..n {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            pts.push(bend(Vec3::new(
                r * a.cos(),
                h * j as f32 / rows as f32,
                r * a.sin(),
            )));
            if j < rows {
                let (k, l) = (j * n + i, j * n + (i + 1) % n);
                faces.push(vec![k, k + n, l + n, l]);
            }
        }
    }
    geo(&pts, &faces)
}

fn chair() -> GeoDetail {
    let mut g = GeoDetail::new();
    let mut slab = |c: Vec3, s: Vec3| {
        append(&mut g, &cube(s, 1), |p| p + c, false);
    };
    slab(Vec3::new(0.0, 0.45, 0.0), Vec3::new(0.45, 0.04, 0.45));
    slab(Vec3::new(0.0, 0.75, -0.2), Vec3::new(0.45, 0.5, 0.03));
    for x in [-0.2, 0.2] {
        for z in [-0.2, 0.2] {
            slab(Vec3::new(x, 0.21, z), Vec3::new(0.04, 0.43, 0.04));
        }
    }
    g
}

fn plate_with_hole() -> GeoDetail {
    let n = 24;
    let mut pts = Vec::new();
    for i in 0..n {
        let a = std::f32::consts::TAU * i as f32 / n as f32;
        let d = Vec3::new(a.cos(), 0.0, a.sin());
        pts.push(d * 0.3);
        pts.push(d / d.x.abs().max(d.z.abs()));
    }
    let faces: Vec<Vec<u32>> = (0..n)
        .map(|i| {
            let k = (i + 1) % n;
            vec![2 * i, 2 * k, 2 * k + 1, 2 * i + 1]
        })
        .collect();
    geo(&pts, &faces)
}

fn capsule() -> GeoDetail {
    moved(poly(&primitive_uv_sphere(0.5, 24, 16)), |p| {
        p + Vec3::Y * if p.y >= 0.0 { 0.6 } else { -0.6 }
    })
}

/// Blobby body with a head and four limbs.
fn figure() -> GeoDetail {
    let limbs = [
        (Vec3::new(0.0, 1.0, 0.0), 0.9),
        (Vec3::new(0.9, -0.2, 0.0), 0.8),
        (Vec3::new(-0.9, -0.2, 0.0), 0.8),
        (Vec3::new(0.4, -1.0, 0.0), 1.1),
        (Vec3::new(-0.4, -1.0, 0.0), 1.1),
    ];
    moved(poly(&primitive_ico_sphere(0.5, 4)), |p| {
        let d = p.normalize();
        let grow: f32 = limbs
            .iter()
            .map(|(l, s)| s * (6.0 * (d.dot(l.normalize()) - 1.0)).exp())
            .sum();
        p * Vec3::new(1.0, 1.0, 0.7) * (1.0 + grow)
    })
}

fn rock(freq: f32, amount: f32) -> GeoDetail {
    moved(poly(&primitive_ico_sphere(1.0, 4)), |p| {
        let q = p * freq;
        let n = (q.x + 1.3 * q.y).sin() * (q.y * 1.7 + q.z).cos() + (2.1 * q.z + q.x).sin();
        p * (1.0 + amount * n)
    })
}

pub(crate) fn assets() -> Vec<(&'static str, GeoDetail)> {
    let hill = |p: Vec3| Vec3::new(p.x, 0.35 * (1.3 * p.x).sin() * (1.1 * p.z).cos(), p.z);
    let coil = |p: Vec3| {
        let a = p.y * 2.0;
        let c = Vec3::new(a.cos(), 0.12 * a, a.sin());
        c + Quat::from_rotation_y(-a) * Vec3::new(p.x, p.z, 0.0)
    };
    vec![
        ("box", cube(Vec3::ONE, 1)),
        ("grid cube", cube(Vec3::ONE, 16)),
        ("plank", cube(Vec3::new(3.0, 0.05, 0.2), 4)),
        ("tube", tube(0.2, 2.0, 32, 4, |p| p)),
        ("bent tube", tube(0.1, 6.0, 16, 96, coil)),
        ("cylinder", poly(&primitive_cylinder(0.5, 1.0, 32))),
        ("cone", poly(&primitive_cone(0.5, 1.0, 32))),
        ("capsule", capsule()),
        ("sphere", poly(&primitive_uv_sphere(1.0, 32, 16))),
        ("ico sphere", poly(&primitive_ico_sphere(1.0, 3))),
        ("low ico sphere", poly(&primitive_ico_sphere(1.0, 1))),
        ("torus", poly(&primitive_torus(1.0, 0.3, 32, 16))),
        ("quarter pipe", poly(&primitive_quarterpipe(1.0, 2.0, 16))),
        ("stairs", poly(&primitive_stair_set(2.0, 1.0, 2.0, 6))),
        ("chair", chair()),
        ("plate with hole", plate_with_hole()),
        (
            "hills",
            moved(poly(&primitive_grid(6.0, 6.0, 32, 32)), hill),
        ),
        ("rock", rock(2.0, 0.12)),
        ("rough rock", rock(5.0, 0.06)),
        ("figure", figure()),
    ]
}

fn uvs(g: &GeoDetail, name: &str) -> Vec<[f32; 2]> {
    match &g.vertex_attrs[name] {
        AttrColumn::Vec2(c) => c.to_vec(),
        _ => panic!("{name} is not Vec2"),
    }
}

#[test]
fn uv_chain_grid_cube_has_six_charts_and_twelve_metres_of_seam() {
    let mut g = cube(Vec3::ONE, 16);
    let r = auto_uv(&mut g, &AutoUvCharts::default()).unwrap();
    println!("{r:?}");
    assert!((1..=6).contains(&r.charts), "{}", r.charts);
    assert!(r.seam_length_m <= 12.0 + 1e-6, "{}", r.seam_length_m);
    assert!(r.density_spread <= 1.05, "{}", r.density_spread);
    assert_eq!(r.quality.flipped, 0);
    assert_eq!(r.quality.overlap, 0.0);
    assert!(r.quality.area_min > 0.999 && r.quality.area_max < 1.001);
    assert_eq!(uvs(&g, "uv0"), uvs(&g, "uv1"));
    assert!(
        uvs(&g, "uv0")
            .iter()
            .flatten()
            .all(|v| (0.0..=1.0).contains(v))
    );
}

#[test]
fn uv_chain_twenty_assets_have_no_flips_no_overlap_and_little_stretch() {
    let list = assets();
    assert_eq!(list.len(), 20);
    let mut bad = Vec::new();
    for (name, mut g) in list {
        // A small map keeps the unoptimised test build quick.
        let mut p = AutoUvCharts::default();
        if cfg!(debug_assertions) {
            p.layout.map_px = 1024;
        }
        let t = std::time::Instant::now();
        let r = auto_uv(&mut g, &p).unwrap();
        let q = &r.quality;
        println!(
            "{name:16} tris {:6} charts {:3} recut {:2} seam {:6.2} m good {:.4} area {:.2}..{:.2} angle {:.3} fill {:.3} spread {:.3} {:4} ms",
            q.triangles,
            r.charts,
            r.recut,
            r.seam_length_m,
            q.good_area_fraction,
            q.area_min,
            q.area_max,
            q.angle_mean,
            r.fill,
            r.density_spread,
            t.elapsed().as_millis()
        );
        if q.flipped > 0
            || q.overlap > 0.0
            || q.good_area_fraction < 0.95
            || r.density_spread > 1.05
            || !r.skipped.is_empty()
        {
            bad.push((name, r));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
fn uv_chain_tube_is_one_chart_with_one_seam() {
    let mut g = tube(0.2, 2.0, 32, 4, |p| p);
    let r = auto_uv(&mut g, &AutoUvCharts::default()).unwrap();
    assert_eq!(r.charts, 1);
    assert!((r.seam_length_m - 2.0).abs() < 1e-5, "{}", r.seam_length_m);
    let mut g = plate_with_hole();
    let r = auto_uv(&mut g, &AutoUvCharts::default()).unwrap();
    assert_eq!((r.charts, r.seam_length_m), (1, 0.0));
}

#[test]
fn uv_chain_nodes_in_a_graph_match_and_repeat() {
    let src = std::sync::Arc::new(rock(2.0, 0.12));
    let cook = |ops: Vec<SopOp>| {
        let mut dag = SopDag::new();
        let mut last = dag.add_node("in", SopOp::InputPort { port_index: 0 });
        for (i, op) in ops.into_iter().enumerate() {
            let n = dag.add_node(format!("n{i}"), op);
            dag.connect(last, 0, n, 0).unwrap();
            last = n;
        }
        dag.set_display_node(last).unwrap();
        dag.cook(
            &mut SopCache::new(),
            &[src.clone()],
            &WrangleEvalContext::default(),
        )
        .unwrap()
    };
    let chain = || {
        vec![
            SopOp::AutoSeam(AutoSeamNode::default()),
            SopOp::UvFlatten(UvFlattenNode::default()),
            SopOp::UvLayout(UvLayoutNode::default()),
        ]
    };
    let one = || {
        vec![SopOp::AutoUv {
            scale: 1.0,
            padding: 0.0,
            mode: AutoUvMode::default(),
        }]
    };
    let (a, b) = (cook(chain()), cook(chain()));
    assert_eq!(a, b);
    let (c, d) = (cook(one()), cook(one()));
    assert_eq!(c, d);
    // Same charts and seams both ways, and the same as the plain call.
    assert_eq!(a.prim_attrs[CHART_ATTR], c.prim_attrs[CHART_ATTR]);
    assert_eq!(a.edge_groups[SEAM_GROUP], c.edge_groups[SEAM_GROUP]);
    let mut e = (*src).clone();
    auto_uv(&mut e, &AutoUvCharts::default()).unwrap();
    assert_eq!(uvs(&e, "uv0"), uvs(&c, "uv0"));
    for name in REPORT_ATTRS {
        assert!(c.detail_attrs.contains_key(*name), "{name}");
    }
}

#[test]
fn uv_chain_old_json_loads_as_charts_and_cells_stay_available() {
    let op: SopOp = serde_json::from_str(r#"{"AutoUv":{"scale":1.0,"padding":0.05}}"#).unwrap();
    assert!(matches!(
        op,
        SopOp::AutoUv {
            mode: AutoUvMode::Charts(_),
            ..
        }
    ));
    let mut dag = SopDag::new();
    let i = dag.add_node("in", SopOp::InputPort { port_index: 0 });
    let n = dag.add_node(
        "uv",
        SopOp::AutoUv {
            scale: 1.0,
            padding: 0.05,
            mode: AutoUvMode::PerFaceCells,
        },
    );
    dag.connect(i, 0, n, 0).unwrap();
    dag.set_display_node(n).unwrap();
    let src = std::sync::Arc::new(cube(Vec3::ONE, 1));
    let g = dag
        .cook(&mut SopCache::new(), &[src], &WrangleEvalContext::default())
        .unwrap();
    let distinct: BTreeSet<[u32; 2]> = uvs(&g, "uv0").iter().map(|p| p.map(f32::to_bits)).collect();
    assert_eq!(distinct.len(), 24);
}

#[test]
fn uv_chain_edge_wishes_are_kept() {
    let mut g = cube(Vec3::ONE, 2);
    g.rebuild_edge_table();
    // One hard edge of the cube (two segments) must stay whole; one flat
    // edge must be cut.
    let (mut keep, mut cut) = (Vec::new(), Vec::new());
    for (i, e) in g.edge_table.clone().iter().enumerate() {
        let (a, b) = (
            g.point_position(e[0] as usize),
            g.point_position(e[1] as usize),
        );
        let m = (a + b) * 0.5;
        if a.x == 0.5 && b.x == 0.5 && a.y == 0.5 && b.y == 0.5 {
            keep.push(i);
        }
        if m.z == -0.5 && m.x == 0.0 {
            cut.push(i);
        }
    }
    assert_eq!((keep.len(), cut.len()), (2, 2));
    for i in &keep {
        g.set_group_member(GroupDomain::Edge, "keep", *i, true);
    }
    for i in &cut {
        g.set_group_member(GroupDomain::Edge, "cut", *i, true);
    }
    let node = AutoSeamNode {
        must_cut: Some("cut".into()),
        never_cut: Some("keep".into()),
        ..AutoSeamNode::default()
    };
    let r = auto_seam(&mut g, &node).unwrap();
    let seams = &g.edge_groups[SEAM_GROUP];
    assert!(keep.iter().all(|i| !seams.contains(*i)));
    assert!(cut.iter().all(|i| seams.contains(*i)));
    assert_eq!((r.never_cut_broken, r.quality.flipped), (0, 0));
    let node = AutoSeamNode {
        must_cut: Some("typo".into()),
        ..AutoSeamNode::default()
    };
    let e = auto_seam(&mut g, &node).unwrap_err();
    assert!(e.to_string().contains("AutoSeam first"));
}

#[test]
fn uv_chain_eight_table_legs_share_one_place() {
    let leg = moved(cube(Vec3::new(0.05, 0.7, 0.05), 2), |p| {
        // Tapered to one side, so a mirrored leg is not a turned one.
        Vec3::new(p.x * (1.0 - 0.4 * p.y) + 0.1 * p.y, p.y, p.z)
    });
    let mut g = GeoDetail::new();
    for i in 0..8 {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        append(
            &mut g,
            &leg,
            |p| Vec3::new(s * p.x + i as f32, p.y, p.z),
            s < 0.0,
        );
    }
    let mut p = AutoUvCharts::default();
    p.layout.stack = true;
    let r = auto_uv(&mut g, &p).unwrap();
    let one = r.charts / 8;
    println!(
        "{} charts, {} stacked, {one} per leg",
        r.charts,
        r.stacked.len()
    );
    assert_eq!(r.charts % 8, 0);
    let mirrored: BTreeSet<u32> = r
        .stacked
        .iter()
        .filter(|s| s.mirrored)
        .map(|s| s.chart)
        .collect();
    // Every chart of legs 2..8 sits on a chart of leg 1.
    assert!(r.stacked.len() as u32 >= 7 * one, "{:?}", r.stacked);
    assert!(!mirrored.is_empty());
    assert_eq!((r.quality.flipped, r.quality.overlap), (0, 0.0));
    let uv = uvs(&g, "uv0");
    let per = g.vertex_count / 8;
    let set = |k: usize| -> BTreeSet<[i32; 2]> {
        uv[k * per..(k + 1) * per]
            .iter()
            .map(|p| p.map(|v| (v * 1e5).round() as i32))
            .collect()
    };
    for k in 1..8 {
        assert_eq!(set(0), set(k), "leg {k}");
    }
}

#[test]
fn uv_chain_fixed_density_pages_and_unplaced_faces() {
    let mut p = AutoUvCharts::default();
    p.layout.map_px = 512;
    p.layout.px_per_m = Some(200.0);
    let mut g = cube(Vec3::ONE, 2);
    let r = auto_uv(&mut g, &p).unwrap();
    assert_eq!(r.unplaced.len(), 2);
    assert_eq!(g.prim_groups[UNPLACED_GROUP].count_ones(), 8);
    p.layout.pages = 2;
    let r = auto_uv(&mut g, &p).unwrap();
    assert!(r.unplaced.is_empty() && !g.prim_groups.contains_key(UNPLACED_GROUP));
    assert!(uvs(&g, "uv0").iter().any(|v| v[0] > 1.0));
    // Box packing honours the same density.
    p.layout.method = UvPackMethod::Boxes;
    let r = auto_uv(&mut g, &p).unwrap();
    assert!((r.density_spread - 1.0).abs() < 1e-3 && r.quality.overlap == 0.0);
    let per_metre = (r.quality.uv_area / r.quality.world_area).sqrt() * 512.0;
    assert!((per_metre - 200.0).abs() < 0.1, "{per_metre}");
}

#[test]
fn uv_chain_bad_input_never_panics() {
    let params = AutoUvCharts::default();
    let mut empty = GeoDetail::new();
    assert_eq!(auto_uv(&mut empty, &params).unwrap().charts, 0);
    // NaN point, zero-area face, repeated point, three faces on one edge,
    // the same face twice, two opposite windings.
    let n = f32::NAN;
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [n, 0.0, 0.0],
        [0.5, 0.5, 1.0],
        [0.5, -0.5, 1.0],
        [2.0, 0.0, 0.0],
    ]
    .map(Vec3::from_array);
    let faces: Vec<Vec<u32>> = vec![
        vec![0, 1, 2, 3],
        vec![0, 1, 4],
        vec![0, 1, 7],
        vec![0, 0, 1],
        vec![0, 1, 1, 5],
        vec![1, 0, 6],
        vec![0, 1, 2, 3],
        vec![2, 3, 5],
    ];
    let mut g = geo(&pts, &faces);
    let r = auto_uv(&mut g, &params).unwrap();
    println!("{r:?}");
    let why: Vec<_> = r.skipped.iter().map(|s| (s.prim, s.reason)).collect();
    assert_eq!(
        why,
        [
            (1, UvSkipReason::BadPosition),
            (2, UvSkipReason::ZeroArea),
            (3, UvSkipReason::TooFewPoints)
        ]
    );
    assert_eq!((r.quality.flipped, r.quality.overlap), (0, 0.0));
    let AttrColumn::I32(c) = &g.prim_attrs[CHART_ATTR] else {
        panic!()
    };
    assert_eq!(c.get(1), Some(-1));
    // Typed errors that say what to do.
    let mut plain = cube(Vec3::ONE, 1);
    let e = uv_layout(&mut plain, &UvLayoutNode::default()).unwrap_err();
    assert_eq!(e, UvChainError::NoUvs);
    let mut tight = params.clone();
    tight.layout.map_px = 64;
    tight.layout.gap_px = 31;
    let e = auto_uv(&mut plain, &tight).unwrap_err();
    assert!(e.to_string().contains("larger map"), "{e}");
}

#[test]
fn uv_chain_closed_mesh_without_seams_is_still_cut() {
    let mut g = poly(&primitive_ico_sphere(1.0, 2));
    g.rebuild_edge_table();
    g.edge_groups.insert(
        SEAM_GROUP.into(),
        crate::geo_detail::GeoGroup::new(GroupDomain::Edge, g.edge_table.len()),
    );
    let r = uv_flatten(&mut g, &UvFlattenNode::default()).unwrap();
    assert_eq!((r.charts, r.quality.flipped), (1, 0));
}

#[test]
fn uv_chain_pin_holds_a_point() {
    let mut g = plate_with_hole();
    auto_seam(&mut g, &AutoSeamNode::default()).unwrap();
    let node = UvFlattenNode {
        pins: vec![PointPin {
            point: 1,
            uv_m: [3.0, 4.0],
            prim: None,
        }],
        ..UvFlattenNode::default()
    };
    uv_flatten(&mut g, &node).unwrap();
    let uv = uvs(&g, "uv0");
    let v = (0..g.vertex_count)
        .find(|v| g.vertex_point_ref(*v) == 1)
        .unwrap();
    assert!((uv[v][0] - 3.0).abs() < 1e-5 && (uv[v][1] - 4.0).abs() < 1e-5);
    assert!(
        g.domain_attrs(AttrDomain::Primitive)
            .contains_key(CHART_ATTR)
    );
}

/// Release: `cargo test --release -p foreplay-polyamour --lib uv_chain_speed -- --ignored --nocapture`
#[test]
#[ignore = "timing"]
fn uv_chain_speed_100k_triangles() {
    for (name, mut g) in [
        ("grid cube", cube(Vec3::ONE, 91)),
        (
            "rock",
            moved(cube(Vec3::ONE, 91), |p| {
                let p = p.normalize();
                p * (1.0 + 0.1 * (3.0 * p.x).sin() * (2.5 * p.y + p.z).cos())
            }),
        ),
    ] {
        let src = g.clone();
        let t = std::time::Instant::now();
        auto_seam(&mut g, &AutoSeamNode::default()).unwrap();
        let seam = t.elapsed().as_millis();
        let mut g = src;
        let t = std::time::Instant::now();
        let r = auto_uv(&mut g, &AutoUvCharts::default()).unwrap();
        println!(
            "{name}: {} tris, {} charts, seams {seam} ms, all {} ms, good {:.4}, fill {:.3}",
            r.quality.triangles,
            r.charts,
            t.elapsed().as_millis(),
            r.quality.good_area_fraction,
            r.fill
        );
    }
}
