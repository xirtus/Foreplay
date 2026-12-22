// SPDX-License-Identifier: MPL-2.0
//! Tests of the solid boolean operator on real geometry containers.

use super::*;
use crate::sop_dag::{SopCache, SopDag, SopError, SopOp, SopPrimitiveKind};
use crate::wrangle_vm::WrangleEvalContext;
use std::collections::BTreeSet;
use std::sync::Arc;

fn shape(kind: SopPrimitiveKind, size: f32, segments: u32, rings: u32) -> GeoDetail {
    let mut dag = SopDag::new();
    let id = dag.add_node(
        "shape",
        SopOp::PrimitiveGen {
            kind,
            size: [size; 3],
            segments,
            rings,
        },
    );
    dag.set_display_node(id).unwrap();
    dag.cook(&mut SopCache::new(), &[], &WrangleEvalContext::default())
        .unwrap()
        .as_ref()
        .clone()
}

fn moved(mut g: GeoDetail, by: Vec3) -> GeoDetail {
    for i in 0..g.point_count {
        let p = g.point_position(i) + by;
        g.set_point_position(i, p);
    }
    g
}

fn cube(size: f32, at: Vec3) -> GeoDetail {
    moved(shape(SopPrimitiveKind::Cube, size, 1, 1), at)
}

fn cook(op: SopOp, a: &GeoDetail, b: &GeoDetail) -> Result<GeoDetail, SopError> {
    let mut dag = SopDag::new();
    let n = dag.add_node("op", op);
    for port in 0..2 {
        let input = dag.add_node("in", SopOp::InputPort { port_index: port });
        dag.connect(input, 0, n, port).unwrap();
    }
    dag.set_display_node(n).unwrap();
    let inputs = [Arc::new(a.clone()), Arc::new(b.clone())];
    dag.cook(
        &mut SopCache::new(),
        &inputs,
        &WrangleEvalContext::default(),
    )
    .map(|g| g.as_ref().clone())
}

/// Volume and area through the triangles that other operators use; panics on open edges.
fn measure(g: &GeoDetail) -> (f64, f64) {
    let mesh = g.to_polymesh();
    let mut edges = BTreeSet::new();
    for f in &mesh.faces {
        for i in 0..f.verts.len() {
            let e = (f.verts[i], f.verts[(i + 1) % f.verts.len()]);
            assert!(edges.insert(e), "edge used twice {e:?}");
        }
    }
    assert!(
        edges.iter().all(|&(a, b)| edges.contains(&(b, a))),
        "open edge"
    );
    // Fans from the first corner, which many operators use, have the same area.
    let fan: f64 = mesh
        .faces
        .iter()
        .flat_map(|f| (1..f.verts.len() - 1).map(|i| [0, i, i + 1].map(|i| f.verts[i])))
        .map(|t| t.map(|i| mesh.positions[i as usize].as_dvec3()))
        .map(|[a, b, c]| (b - a).cross(c - a).length() / 2.0)
        .sum();
    let tri = mesh.triangulate();
    let (mut v, mut s) = (0.0, 0.0);
    for t in tri.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| tri.positions[i as usize].as_dvec3());
        v += a.dot(b.cross(c)) / 6.0;
        s += (b - a).cross(c - a).length() / 2.0;
    }
    assert!((fan - s).abs() < 1e-5 * s, "fan {fan}, ears {s}");
    (v, s)
}

fn piece_of(g: &GeoDetail, prim: usize) -> i32 {
    match g.prim_attrs[PIECE_ATTR].get_value(prim, &g.interner) {
        Some(AttrValue::I32(v)) => v,
        v => panic!("{v:?}"),
    }
}

#[test]
fn fine_sphere_and_box_stay_closed_with_the_right_size() {
    let a = cube(1.0, Vec3::ZERO);
    let b = shape(SopPrimitiveKind::Sphere, 1.3, 80, 51);
    let (vb, _) = measure(&b);
    let r = (measure(&b).1 / (4.0 * std::f64::consts::PI)).sqrt();
    assert!((r - 0.65).abs() < 2e-3, "radius {r}");
    let ops = [
        BooleanOp::Union,
        BooleanOp::Intersect,
        BooleanOp::Difference,
    ];
    let [u, x, d] = ops.map(|op| {
        let g = cook(SopOp::BooleanCsg { op }, &a, &b).unwrap();
        (measure(&g), g.prim_count)
    });
    assert!((u.0.0 + x.0.0 - 1.0 - vb).abs() < 1e-5);
    assert!((d.0.0 + x.0.0 - 1.0).abs() < 1e-5);
    // The wrong result of the old solver had an area of 11.30.
    assert!((u.0.1 - 6.42).abs() < 0.02, "{u:?}");
    println!("faces: union {}, intersect {}, subtract {}", u.1, x.1, d.1);
}

#[test]
fn square_hole_keeps_quads() {
    let a = cube(1.0, Vec3::ZERO);
    let mut b = cube(0.4, Vec3::ZERO);
    for i in 0..b.point_count {
        let p = b.point_position(i) * Vec3::new(1.0, 5.0, 1.0);
        b.set_point_position(i, p);
    }
    let g = solid_boolean(&a, &b, &SolidBooleanParams::default()).unwrap();
    assert!(g.prim_count <= 16, "{}", g.prim_count);
    let (v, s) = measure(&g);
    assert!(
        (v - 0.84).abs() < 1e-6 && (s - (6.0 - 0.32 + 1.6)).abs() < 1e-5,
        "{v} {s}"
    );
}

#[test]
fn shatter_numbers_parts_and_gives_the_contact_graph() {
    let a = cube(1.0, Vec3::ZERO);
    let (b, _) = merge_geo(&[
        &cube(4.0, Vec3::X * 2.0),
        &cube(4.0, Vec3::Y * 2.0),
        &cube(4.0, Vec3::Z * 2.0),
    ]);
    let op = |op| {
        SopOp::SolidBoolean(SolidBooleanParams {
            op,
            ..Default::default()
        })
    };
    let g = cook(op(SolidBooleanOp::Shatter), &a, &b).unwrap();
    assert!((measure(&g).0 - 1.0).abs() < 1e-6);
    let mut count: BTreeMap<i32, usize> = BTreeMap::new();
    for p in 0..g.prim_count {
        *count.entry(piece_of(&g, p)).or_default() += 1;
    }
    assert_eq!(count, (0..8).map(|i| (i, 6)).collect());
    assert_eq!(g.prim_groups[BOOLEAN_GROUP_B].count_ones(), 24);
    let c = cook(op(SolidBooleanOp::ShatterContacts), &a, &b).unwrap();
    assert_eq!((c.point_count, c.prim_count), (8, 12));
    for i in 0..12 {
        for (name, want) in [("area", 0.25f32), ("rest_length", 0.5)] {
            let Some(AttrValue::F32(v)) = c.prim_attrs[name].get_value(i, &c.interner) else {
                panic!("{name}")
            };
            assert!((v - want).abs() < 1e-6, "{name} {v}");
        }
    }
}

#[test]
fn open_input_is_an_error_and_the_bsp_solver_still_takes_it() {
    let a = cube(1.0, Vec3::ZERO);
    let mut mesh = cube(1.0, Vec3::splat(0.5)).to_polymesh();
    mesh.faces.pop();
    let open = GeoDetail::from_polymesh(&mesh);
    let e = cook(
        SopOp::BooleanCsg {
            op: BooleanOp::Union,
        },
        &a,
        &open,
    )
    .unwrap_err();
    let text = e.to_string();
    assert!(
        text.contains("input 1") && text.contains("4 open edges"),
        "{text}"
    );
    let p = SolidBooleanParams {
        solver: BooleanSolver::Bsp,
        ..Default::default()
    };
    assert!(
        cook(SopOp::SolidBoolean(p.clone()), &a, &open)
            .unwrap()
            .prim_count
            > 0
    );
    let p = SolidBooleanParams {
        op: SolidBooleanOp::Shatter,
        ..p
    };
    assert!(cook(SopOp::SolidBoolean(p), &a, &open).is_err());
    // Nothing on one side.
    let none = GeoDetail::new();
    let g = cook(
        SopOp::BooleanCsg {
            op: BooleanOp::Difference,
        },
        &a,
        &none,
    )
    .unwrap();
    assert_eq!(g.prim_count, 6);
    let g = cook(
        SopOp::BooleanCsg {
            op: BooleanOp::Intersect,
        },
        &a,
        &none,
    )
    .unwrap();
    assert_eq!(g.prim_count, 0);
}

#[test]
fn saved_operators_still_load() {
    let old: SopOp = serde_json::from_str(r#"{"BooleanCsg":{"op":"Difference"}}"#).unwrap();
    assert_eq!(
        old,
        SopOp::BooleanCsg {
            op: BooleanOp::Difference
        }
    );
    let short: SopOp = serde_json::from_str(r#"{"SolidBoolean":{"op":"Shatter"}}"#).unwrap();
    let p = SolidBooleanParams {
        op: SolidBooleanOp::Shatter,
        ..Default::default()
    };
    assert_eq!(short, SopOp::SolidBoolean(p));
}
