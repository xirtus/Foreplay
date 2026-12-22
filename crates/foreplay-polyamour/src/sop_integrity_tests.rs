// SPDX-License-Identifier: MPL-2.0
//! Data-integrity tests across the SOP graph: attributes and groups must survive every
//! operator that promises to carry them, inputs bind by port, and fusion is exact.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, AttrValue, GeoDetail, GeoPrimKind,
    GroupDomain, PagedColumn,
};
use crate::mesh::PolyMesh;
use crate::ops::BooleanOp;
use crate::primitives::*;
use crate::sop_dag::{SopCache, SopDag, SopError, SopNodeId, SopOp};
use crate::wrangle_vm::WrangleEvalContext;
use bevy_math::Vec3;
use std::sync::Arc;

const DOMAINS: [AttrDomain; 4] = [
    AttrDomain::Point,
    AttrDomain::Vertex,
    AttrDomain::Primitive,
    AttrDomain::Detail,
];

/// Linear test field.
fn field(p: Vec3) -> f32 {
    0.7 * p.x - 0.4 * p.y + 0.9 * p.z + 0.25
}

fn cube_at(size: f32, at: Vec3) -> GeoDetail {
    let mut m = primitive_cube(size);
    for p in &mut m.positions {
        *p += at;
    }
    GeoDetail::from_polymesh(&m)
}

fn prim_verts(g: &GeoDetail, prim: usize) -> std::ops::Range<usize> {
    match g.primitives[prim] {
        GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        }
        | GeoPrimKind::Polyline {
            vert_start,
            vert_count,
        } => vert_start as usize..(vert_start + vert_count) as usize,
        _ => 0..0,
    }
}

fn vert_pos(g: &GeoDetail, v: usize) -> Vec3 {
    g.point_position(g.vertex_point_ref(v) as usize)
}

/// Adds `field` (point), `vfield` (vertex), `face_id` + `label` (prim), `info` (detail) and a
/// point, edge and prim group, all named with `tag` where they should stay separate.
fn decorate(g: &mut GeoDetail, tag: &str, id_base: i32) {
    use AttrDomain::{Detail, Point, Primitive, Vertex};
    g.ensure_attr(Point, "field", AttrType::F32, AttrInterpRule::Lerp);
    g.ensure_attr(Vertex, "vfield", AttrType::Vec2, AttrInterpRule::Lerp);
    g.ensure_attr(
        Primitive,
        "face_id",
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    g.ensure_attr(
        Primitive,
        "label",
        AttrType::InternedStr,
        AttrInterpRule::CopyParent,
    );
    g.ensure_attr(
        Detail,
        &format!("info_{tag}"),
        AttrType::F32,
        AttrInterpRule::CopyParent,
    );
    g.detail_attrs
        .get_mut(&format!("info_{tag}"))
        .unwrap()
        .set_value(0, AttrValue::F32(id_base as f32));
    for p in 0..g.point_count {
        let v = field(g.point_position(p));
        g.point_attrs
            .get_mut("field")
            .unwrap()
            .set_value(p, AttrValue::F32(v));
    }
    for v in 0..g.vertex_count {
        let f = field(vert_pos(g, v));
        g.vertex_attrs
            .get_mut("vfield")
            .unwrap()
            .set_value(v, AttrValue::Vec2([f, -2.0 * f]));
    }
    // Different interner contents per input, so raw ids would resolve to the wrong text.
    g.interner.intern(&format!("unused_{tag}"));
    for p in 0..g.prim_count {
        let id = g.interner.intern(&format!("{tag}{p}"));
        let label = g.prim_attrs.get_mut("label").unwrap();
        label.set_value(p, AttrValue::U32(id));
        g.prim_attrs
            .get_mut("face_id")
            .unwrap()
            .set_value(p, AttrValue::I32(id_base + p as i32));
    }
    g.set_group_member(GroupDomain::Point, &format!("pts_{tag}"), 0, true);
    g.set_group_member(GroupDomain::Point, "shared", 1, true);
    g.set_group_member(GroupDomain::Prim, &format!("prims_{tag}"), 2, true);
    g.set_group_member(GroupDomain::Edge, &format!("edges_{tag}"), 3, true);
}

fn value(g: &GeoDetail, d: AttrDomain, name: &str, i: usize) -> Option<AttrValue> {
    g.domain_attrs(d).get(name)?.get_value(i, &g.interner)
}

fn f32_at(g: &GeoDetail, d: AttrDomain, name: &str, i: usize) -> f32 {
    match value(g, d, name, i) {
        Some(AttrValue::F32(v)) => v,
        other => panic!("{d:?} {name}[{i}]: {other:?}"),
    }
}

fn text_at(g: &GeoDetail, d: AttrDomain, name: &str, i: usize) -> String {
    match value(g, d, name, i) {
        Some(AttrValue::InternedStr(_, s)) => s,
        other => panic!("{d:?} {name}[{i}]: {other:?}"),
    }
}

fn i32_at(g: &GeoDetail, d: AttrDomain, name: &str, i: usize) -> i32 {
    match value(g, d, name, i) {
        Some(AttrValue::I32(v)) => v,
        other => panic!("{d:?} {name}[{i}]: {other:?}"),
    }
}

/// One node with external inputs wired to the given ports.
fn wired(op: SopOp, ports: &[usize]) -> (SopDag, SopNodeId) {
    let mut dag = SopDag::new();
    let node = dag.add_node("probe", op);
    for (i, &port) in ports.iter().enumerate() {
        let src = dag.add_node(format!("in{i}"), SopOp::InputPort { port_index: i });
        dag.connect(src, 0, node, port).unwrap();
    }
    dag.set_display_node(node).unwrap();
    (dag, node)
}

fn run(op: SopOp, inputs: &[GeoDetail]) -> Result<Arc<GeoDetail>, SopError> {
    let ports: Vec<usize> = (0..inputs.len()).collect();
    let (dag, _) = wired(op, &ports);
    let ext: Vec<_> = inputs.iter().cloned().map(Arc::new).collect();
    dag.cook(&mut SopCache::new(), &ext, &WrangleEvalContext::default())
}

// ------------------------------------------------------------------------------------------
// Merge
// ------------------------------------------------------------------------------------------

#[test]
fn merge_keeps_every_attribute_and_group_from_every_input() {
    let mut a = cube_at(1.0, Vec3::ZERO);
    let mut b = cube_at(2.0, Vec3::X * 5.0);
    decorate(&mut a, "a", 100);
    decorate(&mut b, "b", 16_777_217); // not representable as f32
    b.loose_edges.push([0, 6]);
    b.rebuild_edge_table();
    let out = run(SopOp::Merge, &[a.clone(), b.clone()]).unwrap();

    assert_eq!(out.point_count, a.point_count + b.point_count);
    let (mut pt, mut vt, mut pr) = (0, 0, 0);
    for (g, tag) in [(&a, "a"), (&b, "b")] {
        for d in DOMAINS {
            let base = match d {
                AttrDomain::Point => pt,
                AttrDomain::Vertex => vt,
                AttrDomain::Primitive => pr,
                AttrDomain::Detail => 0,
            };
            for name in g.domain_attrs(d).keys() {
                for i in 0..g.domain_len(d) {
                    if name == "point_ref" {
                        assert_eq!(
                            out.vertex_point_ref(vt + i),
                            pt as u32 + g.vertex_point_ref(i)
                        );
                        continue;
                    }
                    if let Some(AttrValue::InternedStr(..)) = value(g, d, name, i) {
                        assert_eq!(text_at(&out, d, name, base + i), text_at(g, d, name, i));
                        continue;
                    }
                    assert_eq!(
                        value(&out, d, name, base + i),
                        value(g, d, name, i),
                        "input {tag}: {d:?} {name}[{i}]"
                    );
                }
            }
        }
        for (groups, og, base) in [
            (&g.point_groups, &out.point_groups, pt),
            (&g.prim_groups, &out.prim_groups, pr),
        ] {
            for (name, grp) in groups {
                let og = og
                    .get(name)
                    .unwrap_or_else(|| panic!("group {name} of input {tag} lost"));
                for i in 0..grp.len {
                    assert_eq!(og.contains(base + i), grp.contains(i), "{name}[{i}]");
                }
            }
        }
        let eg = &out.edge_groups[&format!("edges_{tag}")];
        let want = g.edge_table[3].map(|p| p + pt as u32);
        assert_eq!(eg.count_ones(), 1);
        assert!(eg.contains(out.edge_index_map[&want]));
        pt += g.point_count;
        vt += g.vertex_count;
        pr += g.prim_count;
    }
    assert_eq!(out.point_groups["shared"].count_ones(), 2);
    assert_eq!(
        out.loose_edges,
        vec![[a.point_count as u32, a.point_count as u32 + 6]]
    );
}

#[test]
fn merge_missing_attributes_and_type_conflicts_follow_the_documented_rule() {
    use AttrDomain::{Point, Primitive};
    let mut a = cube_at(1.0, Vec3::ZERO);
    let mut b = cube_at(1.0, Vec3::X * 5.0);
    let n = a.point_count;
    // Missing on one side: the declared default of the input that has it.
    b.point_attrs.insert(
        "heat".into(),
        AttrColumn::F32(PagedColumn::from_vec(vec![3.0; n], 0.5)),
    );
    b.set_attr_interp_rule(Point, "heat", AttrInterpRule::Max);
    // Exact numeric conflict: one column of the first type.
    a.point_attrs.insert(
        "mask".into(),
        AttrColumn::F32(PagedColumn::from_vec(vec![0.25; n], 0.0)),
    );
    b.point_attrs.insert(
        "mask".into(),
        AttrColumn::I32(PagedColumn::from_vec(vec![7; n], 0)),
    );
    // Lossy numeric conflict: converted, and the original values stay beside it.
    a.prim_attrs.insert(
        "id".into(),
        AttrColumn::F32(PagedColumn::from_vec(vec![1.0; 6], 0.0)),
    );
    b.prim_attrs.insert(
        "id".into(),
        AttrColumn::I32(PagedColumn::from_vec(vec![16_777_217; 6], 0)),
    );
    // Incompatible conflict: the later type gets its own column.
    a.prim_attrs.insert(
        "tint".into(),
        AttrColumn::Vec3(PagedColumn::from_vec(vec![[1.0, 0.0, 0.0]; 6], [0.0; 3])),
    );
    let red = b.interner.intern("red");
    b.prim_attrs.insert(
        "tint".into(),
        AttrColumn::InternedStr(PagedColumn::from_vec(vec![red; 6], 0)),
    );
    let out = run(SopOp::Merge, &[a, b]).unwrap();
    assert_eq!(f32_at(&out, Point, "heat", 0), 0.5);
    assert_eq!(f32_at(&out, Point, "heat", n), 3.0);
    assert_eq!(out.get_attr_interp_rule(Point, "heat"), AttrInterpRule::Max);
    assert_eq!(f32_at(&out, Point, "mask", 0), 0.25);
    assert_eq!(f32_at(&out, Point, "mask", n), 7.0);
    assert!(!out.point_attrs.contains_key("mask_i32"));
    assert_eq!(f32_at(&out, Primitive, "id", 0), 1.0);
    assert_eq!(i32_at(&out, Primitive, "id_i32", 6), 16_777_217);
    assert_eq!(
        value(&out, Primitive, "tint", 0),
        Some(AttrValue::Vec3([1.0, 0.0, 0.0]))
    );
    assert_eq!(text_at(&out, Primitive, "tint_str", 6), "red");
    assert_eq!(text_at(&out, Primitive, "tint_str", 0), "");
}

// ------------------------------------------------------------------------------------------
// Boolean
// ------------------------------------------------------------------------------------------

#[test]
fn boolean_carries_attributes_and_groups_exactly_and_interpolates_cuts() {
    use AttrDomain::{Detail, Point, Primitive, Vertex};
    let a = {
        let mut g = cube_at(2.0, Vec3::ZERO);
        decorate(&mut g, "a", 16_777_217);
        g
    };
    let b = {
        let mut g = cube_at(1.3, Vec3::new(0.9, 0.8, 0.7));
        decorate(&mut g, "b", 500);
        g
    };
    for op in [
        BooleanOp::Union,
        BooleanOp::Difference,
        BooleanOp::Intersect,
    ] {
        let out = run(SopOp::BooleanCsg { op }, &[a.clone(), b.clone()]).unwrap();
        // Whole polygons: three plain and three L-shaped faces per cube outside the overlap.
        let faces = match op {
            BooleanOp::Union => 12,
            BooleanOp::Difference => 9,
            BooleanOp::Intersect => 6,
        };
        assert_eq!(out.prim_count, faces);
        assert_eq!(f32_at(&out, Detail, "info_a", 0), 16_777_216.0);
        assert_eq!(f32_at(&out, Detail, "info_b", 0), 500.0);
        for p in 0..out.point_count {
            let e = (f32_at(&out, Point, "field", p) - field(out.point_position(p))).abs();
            assert!(e < 1e-4, "{op:?}: point field error {e}");
        }
        let (ga, gb) = (&out.prim_groups["boolean_a"], &out.prim_groups["boolean_b"]);
        let cut = &out.prim_groups["boolean_cut"];
        assert!(ga.count_ones() > 0 && gb.count_ones() > 0);
        assert_eq!(cut.count_ones(), 6, "the plain faces do not touch the cut");
        let mut uncut_corners = 0;
        for prim in 0..out.prim_count {
            assert_ne!(ga.contains(prim), gb.contains(prim));
            let (src, tag, base) = if ga.contains(prim) {
                (&a, "a", 16_777_217)
            } else {
                (&b, "b", 500)
            };
            let face = (i32_at(&out, Primitive, "face_id", prim) - base) as usize;
            assert_eq!(
                text_at(&out, Primitive, "label", prim),
                format!("{tag}{face}")
            );
            // The claimed source face really contains this output face.
            let sv = prim_verts(src, face);
            let (o, n) = (
                vert_pos(src, sv.start),
                (vert_pos(src, sv.start + 1) - vert_pos(src, sv.start))
                    .cross(vert_pos(src, sv.start + 2) - vert_pos(src, sv.start))
                    .normalize(),
            );
            for v in prim_verts(&out, prim) {
                let p = vert_pos(&out, v);
                assert!((p - o).dot(n).abs() < 1e-4);
                let Some(AttrValue::Vec2(vf)) = value(&out, Vertex, "vfield", v) else {
                    panic!("vfield lost")
                };
                assert!((vf[0] - field(p)).abs() < 1e-4 && (vf[1] + 2.0 * field(p)).abs() < 2e-4);
                // Corners of the source stay bit-exact.
                if let Some(s) = sv.clone().find(|&s| vert_pos(src, s) == p) {
                    uncut_corners += 1;
                    for name in ["vfield", "uv0"] {
                        assert_eq!(value(&out, Vertex, name, v), value(src, Vertex, name, s));
                    }
                }
                let Some(AttrValue::Vec3(vn)) = value(&out, Vertex, "N", v) else {
                    panic!("N lost")
                };
                let flip = if op == BooleanOp::Difference && tag == "b" {
                    -1.0
                } else {
                    1.0
                };
                assert!(Vec3::from_array(vn).dot(n) * flip > 0.999);
            }
            assert_eq!(
                out.prim_groups[&format!("prims_{tag}")].contains(prim),
                face == 2
            );
        }
        assert!(uncut_corners > 0);
        assert_eq!(
            out.point_groups["pts_a"].count_ones() > 0,
            op != BooleanOp::Intersect
        );
        assert!(out.edge_groups.contains_key("edges_a"));
        // Every cut edge separates an A face from a B face.
        let seam = &out.edge_groups["boolean_cut_edge"];
        assert!(seam.count_ones() >= 6, "{op:?}: {}", seam.count_ones());
    }
}

#[test]
fn boolean_edge_groups_follow_split_edges() {
    let mut a = cube_at(2.0, Vec3::ZERO);
    let e = a.edge_index_map[&[1, 2]]; // x = +1, z = -1, y in -1..1
    a.set_group_member(GroupDomain::Edge, "crease", e, true);
    let b = cube_at(1.0, Vec3::new(1.0, 0.0, -1.0)); // notches the middle of that edge
    let out = run(
        SopOp::BooleanCsg {
            op: BooleanOp::Difference,
        },
        &[a, b],
    )
    .unwrap();
    let g = &out.edge_groups["crease"];
    let mut len = 0.0;
    for i in g.iter_set_bits() {
        let [p, q] = out.edge_table[i].map(|p| out.point_position(p as usize));
        for r in [p, q] {
            assert!((r.x - 1.0).abs() < 1e-4 && (r.z + 1.0).abs() < 1e-4);
        }
        len += p.distance(q);
    }
    assert!((len - 1.0).abs() < 1e-3, "kept length {len}");
}

// ------------------------------------------------------------------------------------------
// Ports
// ------------------------------------------------------------------------------------------

#[test]
fn inputs_bind_by_port_number_for_every_operator() {
    let ext = [
        Arc::new(cube_at(1.0, Vec3::ZERO)),
        Arc::new(cube_at(1.0, Vec3::X)),
    ];
    let ctx = WrangleEvalContext::default();
    for op in crate::sop_manifest::tests::sample_ops() {
        let m = op.manifest();
        if !m.inputs.first().is_some_and(|p| p.required) {
            continue;
        }
        for bypass in [false, true] {
            // Input 0 missing, input 1 wired.
            let (mut dag, node) = wired(op.clone(), &[1]);
            dag.set_bypass(node, bypass).unwrap();
            let err = dag.cook(&mut SopCache::new(), &ext, &ctx).unwrap_err();
            assert_eq!(err, SopError::MissingInput { node, port: 0 }, "{}", m.kind);
        }
        if m.inputs.get(1).is_some_and(|p| p.required) {
            let (dag, node) = wired(op.clone(), &[0]);
            let err = dag.cook(&mut SopCache::new(), &ext, &ctx).unwrap_err();
            assert_eq!(err, SopError::MissingInput { node, port: 1 }, "{}", m.kind);
        }
    }
}

#[test]
fn moving_a_wire_to_another_port_is_not_served_from_the_cache() {
    let op = SopOp::Transform {
        translate: [1.0, 0.0, 0.0],
        rotate_deg: [0.0; 3],
        scale: [1.0; 3],
    };
    let ext = [Arc::new(cube_at(1.0, Vec3::ZERO))];
    let ctx = WrangleEvalContext::default();
    let mut cache = SopCache::new();
    let mut nodes = Vec::new();
    for port in [0, 1] {
        let (mut dag, node) = wired(op.clone(), &[port]);
        let tail = dag.add_node(
            "tail",
            SopOp::AutoUv {
                scale: 1.0,
                padding: 0.0,
                mode: Default::default(),
            },
        );
        dag.connect(node, 0, tail, 0).unwrap();
        dag.set_display_node(tail).unwrap();
        nodes.push(node);
        let r = dag.cook(&mut cache, &ext, &ctx);
        assert_eq!(r.is_ok(), port == 0);
    }
}

#[test]
fn unwired_chain_reports_the_missing_input_instead_of_cooking_nothing() {
    let t = SopOp::Transform {
        translate: [1.0, 0.0, 0.0],
        rotate_deg: [0.0; 3],
        scale: [1.0; 3],
    };
    let mut dag = SopDag::new();
    let a = dag.add_node("a", t.clone());
    let b = dag.add_node("b", t);
    dag.connect(a, 0, b, 0).unwrap();
    dag.set_display_node(b).unwrap();
    let err = dag
        .cook(&mut SopCache::new(), &[], &WrangleEvalContext::default())
        .unwrap_err();
    assert_eq!(err, SopError::MissingInput { node: a, port: 0 });
}

#[test]
fn variadic_operators_keep_wire_order_and_blend_targets_keep_their_weight() {
    let ext: Vec<_> = (0..3)
        .map(|i| Arc::new(cube_at(1.0, Vec3::Y * i as f32)))
        .collect();
    let ctx = WrangleEvalContext::default();
    let blend = SopOp::BlendShapes(crate::sop_blend::BlendShapesParams {
        weights: vec![0.25, 0.5],
        ..Default::default()
    });
    let y = |ports: &[usize], op: &SopOp, cache: &mut SopCache| {
        let (dag, _) = wired(op.clone(), ports);
        dag.cook(cache, &ext, &ctx).unwrap().point_position(0).y + 0.5
    };
    let mut cache = SopCache::new();
    assert!((y(&[0, 1, 2], &blend, &mut cache) - 1.25).abs() < 1e-6);
    // Same two inputs, one wired to target 1 and once to target 2.
    assert!((y(&[0, 1], &blend, &mut cache) - 0.25).abs() < 1e-6);
    assert!((y(&[0, 2], &blend, &mut cache) - 0.5).abs() < 1e-6);
    let seq = SopOp::SequenceBlend(crate::sop_blend::SequenceBlendParams {
        blend: 1.5,
        ..Default::default()
    });
    assert!((y(&[0, 1, 2], &seq, &mut cache) - 1.5).abs() < 1e-6);
    // Merge: several wires on port 0 and wires on other ports, in port then wire order.
    let (dag, _) = wired(SopOp::Merge, &[0, 0, 4]);
    let m = dag.cook(&mut cache, &ext, &ctx).unwrap();
    for i in 0..3 {
        assert_eq!(m.point_position(i * 8).y, i as f32 - 0.5);
    }
}

// ------------------------------------------------------------------------------------------
// Fusion
// ------------------------------------------------------------------------------------------

fn chain(ops: &[SopOp], fused: bool, input: &Arc<GeoDetail>) -> GeoDetail {
    let ctx = WrangleEvalContext::default();
    if !fused {
        // One node per graph: nothing to fuse.
        return ops.iter().fold((**input).clone(), |g, op| {
            (*run(op.clone(), &[g]).unwrap()).clone()
        });
    }
    let mut dag = SopDag::new();
    let mut prev = dag.add_node("in", SopOp::InputPort { port_index: 0 });
    for op in ops {
        let n = dag.add_node("t", op.clone());
        dag.connect(prev, 0, n, 0).unwrap();
        prev = n;
    }
    let (geo, report) = dag
        .cook_node_with_report(
            prev,
            &mut SopCache::new(),
            std::slice::from_ref(input),
            &ctx,
        )
        .unwrap();
    assert_eq!(report.fused_nodes, ops.len());
    (*geo).clone()
}

fn assert_close(a: &GeoDetail, b: &GeoDetail, what: &str) {
    let max = |u: Vec3, v: Vec3| u.abs().max(v.abs()).max_element();
    for p in 0..a.point_count {
        let (u, v) = (a.point_position(p), b.point_position(p));
        assert!(
            (u - v).abs().max_element() <= 1e-6 * max(u, v),
            "{what}: P {u} vs {v}"
        );
    }
    for i in 0..a.vertex_count {
        let n = |g: &GeoDetail| match value(g, AttrDomain::Vertex, "N", i) {
            Some(AttrValue::Vec3(n)) => Vec3::from_array(n),
            _ => panic!(),
        };
        assert!(n(a).distance(n(b)) < 1e-5, "{what}: N {} vs {}", n(a), n(b));
    }
}

#[test]
fn fused_transform_chains_match_unfused_ones() {
    let input = Arc::new(GeoDetail::from_polymesh(&primitive_ico_sphere(1.0, 0)));
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / 16_777_216.0
    };
    for case in 0..1000 {
        let len = 2 + (unit() * 4.0) as usize;
        let ops: Vec<SopOp> = (0..len)
            .map(|_| SopOp::Transform {
                translate: std::array::from_fn(|_| {
                    (unit() - 0.5) * 10f32.powf(unit() * 10.0 - 7.0)
                }),
                rotate_deg: [0.0; 3],
                scale: std::array::from_fn(|_| {
                    let sign = if unit() < 0.25 { -1.0 } else { 1.0 };
                    sign * 10f32.powf(unit() * 8.0 - 4.0)
                }),
            })
            .collect();
        assert_close(
            &chain(&ops, true, &input),
            &chain(&ops, false, &input),
            &format!("chain {case}"),
        );
    }
}

#[test]
fn fused_chain_keeps_tiny_scales_and_mixes_with_wrangles() {
    let t = |scale: [f32; 3], x: f32| SopOp::Transform {
        translate: [x, 0.0, 0.0],
        rotate_deg: [0.0; 3],
        scale,
    };
    let mut g = GeoDetail::new();
    g.add_point(Vec3::X);
    let out = chain(&[t([4e-7; 3], 0.0), t([2.5e6; 3], 0.0)], true, &Arc::new(g));
    assert!((out.point_position(0).x - 1.0).abs() < 1e-6);

    let w = |code: &str| SopOp::AttrWrangle {
        domain: AttrDomain::Point,
        code: code.into(),
    };
    let input = Arc::new(cube_at(2.0, Vec3::ZERO));
    let ops = [
        w("@P.y = @P.y + 1.5; @h = @P.y;"),
        t([4e-7, 3.0, 1.0], 0.0),
        w("@k = @P.y * 2.0;"),
        w("@k = @k + @h;"),
        t([2.5e6, 1.0, 1.0], 0.125),
    ];
    let (a, b) = (chain(&ops, true, &input), chain(&ops, false, &input));
    assert_close(&a, &b, "mixed");
    for p in 0..a.point_count {
        for name in ["h", "k"] {
            assert_eq!(
                value(&a, AttrDomain::Point, name, p),
                value(&b, AttrDomain::Point, name, p)
            );
        }
    }
}

#[test]
fn wgsl_constants_are_not_rounded() {
    let w =
        crate::wrangle_vm::CompiledWrangle::compile("@P.x = @P.x * 0.0000004;", AttrDomain::Point)
            .unwrap()
            .to_wgsl();
    assert!(w.contains("4e-7"), "{w}");
}

// ------------------------------------------------------------------------------------------
// Primitives
// ------------------------------------------------------------------------------------------

#[test]
fn closed_primitives_are_wound_outward_everywhere() {
    let signed_volume = |m: &PolyMesh| -> f32 {
        m.faces
            .iter()
            .map(|f| {
                (1..f.verts.len() - 1)
                    .map(|k| {
                        let [a, b, c] = [f.verts[0], f.verts[k], f.verts[k + 1]]
                            .map(|v| m.positions[v as usize]);
                        a.dot(b.cross(c)) / 6.0
                    })
                    .sum::<f32>()
            })
            .sum()
    };
    for (name, m) in [
        ("cube", primitive_cube(1.0)),
        ("uv_sphere", primitive_uv_sphere(1.0, 12, 8)),
        ("uv_sphere_min", primitive_uv_sphere(1.0, 3, 2)),
        ("ico", primitive_ico_sphere(1.0, 1)),
        ("cylinder", primitive_cylinder(1.0, 2.0, 9)),
        ("cone", primitive_cone(1.0, 2.0, 9)),
        ("torus", primitive_torus(2.0, 0.5, 9, 7)),
    ] {
        let mut directed = std::collections::BTreeSet::new();
        for f in &m.faces {
            for k in 0..f.verts.len() {
                assert!(
                    directed.insert((f.verts[k], f.verts[(k + 1) % f.verts.len()])),
                    "{name}: neighbouring faces wound oppositely"
                );
            }
        }
        assert!(signed_volume(&m) > 0.0, "{name} is inside out");
    }
}

#[test]
fn flat_primitives_face_up_with_unmirrored_uvs() {
    for (name, m) in [
        ("plane", primitive_plane(2.0)),
        ("grid", primitive_grid(2.0, 3.0, 4, 5)),
    ] {
        for f in &m.faces {
            assert!(m.compute_face_normal(f).y > 0.999, "{name} faces down");
            let turn: f32 = (0..4)
                .map(|k| (f.uvs[k], f.uvs[(k + 1) % 4]))
                .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
                .sum();
            assert!(turn > 0.0, "{name}: uv is mirrored");
            for (&v, uv) in f.verts.iter().zip(&f.uvs) {
                let p = m.positions[v as usize];
                assert!((uv[0] - (p.x / 2.0 + 0.5)).abs() < 1e-6);
                let depth = if name == "grid" { 3.0 } else { 2.0 };
                assert!((uv[1] - (0.5 - p.z / depth)).abs() < 1e-6);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// Every operator against its manifest
// ------------------------------------------------------------------------------------------

/// Tags every element of input `port`: per domain one number and one text attribute, per group
/// domain one group holding everything.
fn mark_all(g: &mut GeoDetail, port: usize) {
    // Shift the text ids, so a raw id copy reads the wrong string.
    for i in 0..=port {
        g.interner.intern(&format!("pad{port}_{i}"));
    }
    let id = g.interner.intern(&format!("text{port}"));
    for d in DOMAINS {
        let n = g.domain_len(d);
        for (name, col) in [
            (
                format!("num{port}"),
                AttrColumn::F32(PagedColumn::from_vec(vec![7.0; n], 0.0)),
            ),
            (
                format!("text{port}"),
                AttrColumn::InternedStr(PagedColumn::from_vec(vec![id; n], 0)),
            ),
        ] {
            g.set_attr_interp_rule(d, &name, AttrInterpRule::Lerp);
            g.domain_attrs_mut(d).insert(name, col);
        }
    }
    g.rebuild_edge_table();
    for (d, n) in [
        (GroupDomain::Point, g.point_count),
        (GroupDomain::Edge, g.edge_table.len()),
        (GroupDomain::Prim, g.prim_count),
    ] {
        for i in 0..n {
            g.set_group_member(d, &format!("grp{port}"), i, true);
        }
    }
}

/// What of input `port` is still on `out`. Panics on half-carried data.
fn survivors(out: &GeoDetail, port: usize, kind: &str) -> Vec<crate::sop_manifest::CarriedData> {
    use crate::sop_manifest::CarriedData;
    let mut v = Vec::new();
    for d in DOMAINS {
        let n = out.domain_len(d);
        let num = (0..n).any(|i| {
            value(out, d, &format!("num{port}"), i)
                .is_some_and(|v| matches!(v, AttrValue::F32(x) if (x - 7.0).abs() < 1e-3))
        });
        let text = format!("text{port}");
        let txt = (0..n).any(
            |i| matches!(value(out, d, &text, i), Some(AttrValue::InternedStr(_, s)) if s == text),
        );
        assert_eq!(num, txt, "{kind}: {d:?} numbers and text differ");
        if num {
            v.push(CarriedData::Attrs(d));
        }
    }
    for (d, groups) in [
        (GroupDomain::Point, &out.point_groups),
        (GroupDomain::Edge, &out.edge_groups),
        (GroupDomain::Prim, &out.prim_groups),
    ] {
        if groups
            .get(&format!("grp{port}"))
            .is_some_and(|g| g.count_ones() > 0)
        {
            v.push(CarriedData::Groups(d));
        }
    }
    v
}

/// Input geometry on which `op` does real work.
fn probe_input(kind: &str, port: usize) -> GeoDetail {
    let curve = |x: f32| -> Vec<Vec3> {
        (0..5)
            .map(|i| Vec3::new(x, i as f32 * 0.5, 0.1 * (i * i) as f32))
            .collect()
    };
    let mut g = match (kind, port) {
        ("Resample" | "Sweep" | "Loft" | "CurveAnimate", 0) => {
            let mut g = GeoDetail::new();
            for x in [0.0, 1.0] {
                let ids: Vec<u32> = curve(x).into_iter().map(|p| g.add_point(p)).collect();
                g.add_polyline(&ids);
            }
            g
        }
        ("PolyBridge" | "PolyFill", _) => {
            // Open box: two boundary loops for the bridge, two holes for the fill.
            let mut m = primitive_cube(1.0);
            m.faces.truncate(2);
            if kind == "PolyFill" {
                m = primitive_cube(1.0);
                m.faces.truncate(4);
            }
            GeoDetail::from_polymesh(&m)
        }
        ("LoopCut", _) => GeoDetail::from_polymesh(&primitive_grid(1.0, 1.0, 3, 3)),
        ("BlendShapes" | "SequenceBlend", _) => cube_at(1.0, Vec3::X * port as f32),
        _ => cube_at(1.0, Vec3::splat(0.4 * port as f32)),
    };
    // Attributes the sample operators read.
    for (name, col) in [
        ("moisture", AttrType::F32),
        ("cost", AttrType::F32),
        ("pscale", AttrType::F32),
        ("mask", AttrType::F32),
    ] {
        g.ensure_attr(AttrDomain::Point, name, col, AttrInterpRule::Lerp);
        for p in 0..g.point_count {
            g.point_attrs
                .get_mut(name)
                .unwrap()
                .set_value(p, AttrValue::F32(1.0));
        }
    }
    for name in ["up", "flow"] {
        g.ensure_attr(
            AttrDomain::Point,
            name,
            AttrType::Vec3,
            AttrInterpRule::Lerp,
        );
        for p in 0..g.point_count {
            g.point_attrs
                .get_mut(name)
                .unwrap()
                .set_value(p, AttrValue::Vec3([1.0, 0.2, 0.0]));
        }
    }
    if kind == "RestoreFit" {
        let fit = crate::sop_match_size::FitAlignParams::default();
        crate::sop_match_size::fit_align(&mut g, None, &fit).unwrap();
    }
    mark_all(&mut g, port);
    g.set_group_member(GroupDomain::Edge, "one", 0, true);
    g.set_group_member(GroupDomain::Prim, "one", 0, true);
    g
}

/// Cooks `op` on marked inputs. Volume inputs hold the marked mesh plus its distance field,
/// built inside the graph because external inputs with volumes cannot be hashed.
fn cook_probe(op: &SopOp, kind: &str, ports: usize) -> Result<Arc<GeoDetail>, SopError> {
    let ext: Vec<_> = (0..ports).map(|p| Arc::new(probe_input(kind, p))).collect();
    let (mut dag, node) = wired(op.clone(), &(0..ports).collect::<Vec<_>>());
    for port in 0..ports {
        let volume = matches!(
            kind,
            "VdbCombine" | "VdbAdvect" | "SdfMorph" | "ConvertVdbAdaptive"
        ) || (kind == "ConvertVdb" && port == 0);
        if volume {
            let mesh = dag.add_node("mesh", SopOp::InputPort { port_index: port });
            let sdf = dag.add_node(
                "sdf",
                SopOp::VdbFromPolygons {
                    voxel_size: 0.2,
                    half_band_voxels: 3.0,
                    name: "sdf".into(),
                },
            );
            let both = dag.add_node("both", SopOp::Merge);
            dag.connect(mesh, 0, sdf, 0)?;
            dag.connect(mesh, 0, both, 0)?;
            dag.connect(sdf, 0, both, 0)?;
            dag.connect(both, 0, node, port)?;
        }
    }
    dag.cook(&mut SopCache::new(), &ext, &WrangleEvalContext::default())
}

#[test]
fn every_operator_carries_exactly_what_its_manifest_declares() {
    let mut wrong = Vec::new();
    let mut samples = crate::sop_manifest::tests::sample_ops();
    samples.push(SopOp::CopyToPoints {
        mode: crate::sop_dag::CopyToPointsMode::Realized,
        align_to_normal: false,
    });
    samples.push(SopOp::InstanceCopy(
        crate::sop_instance_copy::InstanceCopyParams {
            mode: crate::sop_dag::CopyToPointsMode::Packed(
                crate::geo_detail::PackedGeoKind::Geometry,
            ),
            ..Default::default()
        },
    ));
    for mut op in samples {
        // Work on one element, so untouched neighbours exist.
        match &mut op {
            SopOp::PolyBevel(p) => {
                p.selection = crate::sop_modeling::BevelSelection::Edges(Some("one".into()));
            }
            SopOp::PolyExtrude(p) => p.group = Some("one".into()),
            SopOp::Bevel(p) => p.edge_group = Some("one".into()),
            SopOp::Extrude(p) => p.group = Some("one".into()),
            SopOp::UvFlatten(p) => p.seam_group = "one".into(),
            // Both probes lie in the same place, so whole-size obstacles would clear it.
            SopOp::ScatterAlign(p) => p.obstacle_scale = 0.001,
            _ => {}
        }
        let m = op.manifest();
        let ports = if m.inputs.iter().any(|p| p.multi) {
            2
        } else {
            m.inputs.len()
        };
        let out = cook_probe(&op, &m.kind, ports).unwrap_or_else(|e| panic!("{}: {e}", m.kind));
        if ports > 0 {
            assert!(out.point_count + out.prim_count > 0, "{} is empty", m.kind);
        }
        for port in 0..ports {
            let real = survivors(&out, port, &m.kind);
            if real != m.carries_from(port) {
                wrong.push(format!(
                    "{} input {port}: carries {real:?}, declares {:?}",
                    m.kind,
                    m.carries_from(port)
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

// ------------------------------------------------------------------------------------------
// Attribute glue, fit, copy with variants, scatter
// ------------------------------------------------------------------------------------------

#[test]
fn layout_operators_cook_the_same_twice_and_survive_empty_and_broken_input() {
    let kinds = [
        "CornerNormals",
        "AttrPromote",
        "SurfaceTransfer",
        "GroupConvert",
        "Fuse",
        "Clean",
        "Measure",
        "FitAlign",
        "RestoreFit",
        "InstanceCopy",
        "ScatterAlign",
    ];
    let mut seen = 0;
    for op in crate::sop_manifest::tests::sample_ops() {
        let kind = op.manifest().kind;
        if !kinds.contains(&kind.as_str()) {
            continue;
        }
        seen += 1;
        let ports = op.manifest().inputs.len();
        let a = cook_probe(&op, &kind, ports).unwrap();
        let b = cook_probe(&op, &kind, ports).unwrap();
        assert!(a == b, "{kind} differs between two cooks");
        // A result or a typed error, never a panic.
        let _ = run(op.clone(), &vec![GeoDetail::new(); ports]);
        let mut broken = probe_input(&kind, 0);
        broken.set_point_position(0, Vec3::NAN);
        for p in 1..broken.point_count {
            broken.set_point_position(p, Vec3::ONE);
        }
        let _ = run(op, &vec![broken; ports]);
    }
    assert_eq!(seen, kinds.len());
}

#[test]
fn stored_scatter_and_copy_nodes_still_load_and_cook() {
    let load = |json: &str| serde_json::from_str::<SopOp>(json).unwrap();
    let scatter = load(
        r#"{"Scatter":{"count":50,"min_radius":0.01,"seed":7,"viability_attr":null,"min_viability":0.0}}"#,
    );
    let copy = load(r#"{"CopyToPoints":{"mode":"Realized","align_to_normal":true}}"#);
    let ground = cube_at(4.0, Vec3::ZERO);
    let points = run(scatter, &[ground]).unwrap();
    assert_eq!(points.point_count, 50);
    let cube = cube_at(0.1, Vec3::ZERO);
    let out = run(copy, &[cube.clone(), (*points).clone()]).unwrap();
    assert_eq!(out.prim_count, 50 * cube.prim_count);
    // New nodes accept a partial record.
    for json in [
        r#"{"InstanceCopy":{}}"#,
        r#"{"ScatterAlign":{}}"#,
        r#"{"FitAlign":{}}"#,
    ] {
        load(json);
    }
}

#[test]
fn attr_transfer_node_works_outside_the_point_class() {
    let (dst, mut src) = (cube_at(1.0, Vec3::ZERO), cube_at(1.0, Vec3::ZERO));
    for (d, n) in [
        (AttrDomain::Primitive, src.prim_count),
        (AttrDomain::Vertex, src.vertex_count),
    ] {
        let v = (0..n).map(|i| i as f32 + 1.0).collect();
        src.domain_attrs_mut(d)
            .insert("tag".into(), AttrColumn::F32(PagedColumn::from_vec(v, 0.0)));
    }
    let node = |domain, name: &str| SopOp::AttrTransfer {
        domain,
        attrs: vec![name.into()],
        radius: 1.0,
        max_samples: 3,
    };
    let out = run(
        node(AttrDomain::Primitive, "tag"),
        &[dst.clone(), src.clone()],
    )
    .unwrap();
    assert!(out.prim_attrs["tag"] == src.prim_attrs["tag"]);
    assert!(!out.vertex_attrs.contains_key("tag"));
    let out = run(node(AttrDomain::Vertex, "tag"), &[dst.clone(), src.clone()]).unwrap();
    assert!(out.vertex_attrs.contains_key("tag"));
    let err = run(node(AttrDomain::Primitive, "nope"), &[dst, src]).unwrap_err();
    assert!(err.to_string().contains("nope"), "{err}");
}
