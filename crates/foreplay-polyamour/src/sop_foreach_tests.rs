// SPDX-License-Identifier: MPL-2.0
//! Tests for [`crate::sop_foreach`].

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GroupDomain};
use crate::geo_fingerprint::content_hash;
use crate::sop_dag::{
    CookReport, MerkleHash, SopCache, SopDag, SopError, SopNodeId, SopOp, SopPrimitiveKind,
};
use crate::sop_foreach::*;
use crate::sop_modeling::{PolyBevelParams, PolyExtrudeParams};
use crate::sop_topology_ops::{ConnectivityBy, connectivity_classes};
use crate::wrangle_vm::WrangleEvalContext;
use bevy_math::Vec3;
use std::sync::Arc;

/// Separate unit quads, one per piece, each with its own `piece` id.
pub(crate) fn quads(n: usize) -> GeoDetail {
    let mut g = GeoDetail::new();
    let side = (n as f64).sqrt().ceil() as usize;
    let ids: Vec<i32> = (0..n as i32).collect();
    for i in 0..n {
        let o = Vec3::new((i % side) as f32 * 2.0, 0.0, (i / side) as f32 * 2.0);
        let c = [Vec3::ZERO, Vec3::Z, Vec3::new(1.0, 0.0, 1.0), Vec3::X];
        let pts = c.map(|c| g.add_point(o + c));
        g.add_polygon(&pts, &[[0.0; 2]; 4], None, 0, false);
    }
    set_ids(&mut g, "piece", &ids);
    g
}

pub(crate) fn set_ids(g: &mut GeoDetail, name: &str, ids: &[i32]) {
    g.ensure_attr(
        AttrDomain::Primitive,
        name,
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    let Some(AttrColumn::I32(c)) = g.prim_attrs.get_mut(name) else {
        panic!("not an integer attribute");
    };
    for (i, &id) in ids.iter().enumerate() {
        c.set(i, id);
    }
}

fn prim_ids(g: &GeoDetail, name: &str) -> Vec<i32> {
    match &g.prim_attrs[name] {
        AttrColumn::I32(c) => c.to_vec(),
        other => panic!("{:?}", other.kind()),
    }
}

/// A chain of operators on body port 0.
fn chain(ops: Vec<SopOp>) -> SopDag {
    let mut dag = SopDag::new();
    let mut prev = dag.add_node("in", SopOp::InputPort { port_index: 0 });
    for (i, op) in ops.into_iter().enumerate() {
        let id = dag.add_node(format!("n{i}"), op);
        dag.connect(prev, 0, id, 0).unwrap();
        prev = id;
    }
    dag.set_display_node(prev).unwrap();
    dag
}

fn extrude_bevel() -> SopDag {
    chain(vec![
        SopOp::PolyExtrude(PolyExtrudeParams {
            distance: 0.5,
            output_back: true,
            ..Default::default()
        }),
        SopOp::PolyBevel(PolyBevelParams {
            distance: 0.05,
            ..Default::default()
        }),
    ])
}

fn looped(p: ForEachParams, inputs: usize) -> (SopDag, SopNodeId) {
    let mut dag = SopDag::new();
    let node = dag.add_node("loop", SopOp::ForEach(Box::new(p)));
    for i in 0..inputs {
        let src = dag.add_node("src", SopOp::InputPort { port_index: i });
        dag.connect(src, 0, node, i).unwrap();
    }
    dag.set_display_node(node).unwrap();
    (dag, node)
}

type Cooked = Result<(Arc<GeoDetail>, LoopReport), SopError>;

fn cook_in(cache: &mut SopCache, p: ForEachParams, inputs: &[Arc<GeoDetail>]) -> Cooked {
    let (dag, node) = looped(p, inputs.len());
    let ctx = WrangleEvalContext::default();
    let (geo, report): (_, CookReport) = dag.cook_node_with_report(node, cache, inputs, &ctx)?;
    let done = report.loops.into_iter().next().map(|l| l.1);
    Ok((geo, done.unwrap_or_default()))
}

fn cook(p: ForEachParams, input: GeoDetail) -> Cooked {
    cook_in(&mut SopCache::new(), p, &[Arc::new(input)])
}

fn by_piece(body: SopDag) -> ForEachParams {
    ForEachParams::pieces(body, AttrDomain::Primitive, "piece")
}

/// A loop over `piece` whose body hands its piece on.
pub(crate) fn empty_body(input: &[Arc<GeoDetail>]) -> (Arc<GeoDetail>, LoopReport) {
    cook_in(&mut SopCache::new(), by_piece(chain(vec![])), input).unwrap()
}

fn on_threads<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f)
}

fn message(r: Cooked) -> String {
    match r.unwrap_err() {
        SopError::Modeling { msg, .. } => msg,
        other => panic!("{other:?}"),
    }
}

#[test]
fn parallel_output_equals_serial_output() {
    let n = 1000;
    let hash = |threads| -> MerkleHash {
        on_threads(threads, || {
            let (g, r) = cook(by_piece(extrude_bevel()), quads(n)).unwrap();
            assert_eq!((r.cooked, r.cached, r.failed), (n, 0, 0));
            content_hash(&g)
        })
    };
    let serial = hash(1);
    assert_eq!(serial, hash(8));
    assert_eq!(serial, hash(3));

    // Same faces per piece as one piece alone, contiguous and in id order.
    let (one, _) = cook(by_piece(extrude_bevel()), quads(1)).unwrap();
    let (all, _) = cook(by_piece(extrude_bevel()), quads(n)).unwrap();
    assert_eq!(all.prim_count, n * one.prim_count);
    let ids = prim_ids(&all, "piece");
    assert!(ids.is_sorted());
    assert_eq!(
        connectivity_classes(&all, ConnectivityBy::Prims, false).1,
        n
    );
}

#[test]
fn editing_one_piece_cooks_one_body() {
    let mut cache = SopCache::new();
    let g = quads(200);
    let p = by_piece(extrude_bevel());
    cook_in(&mut cache, p.clone(), &[Arc::new(g.clone())]).unwrap();

    let mut edited = g.clone();
    edited.set_point_position(4 * 37, Vec3::new(-0.25, 0.0, 8.0));
    let edited = Arc::new(edited);
    let (warm, r) = cook_in(&mut cache, p.clone(), std::slice::from_ref(&edited)).unwrap();
    assert_eq!((r.cooked, r.cached), (1, 199));
    assert!(!r.iterations[37].cached);
    let (cold, _) = cook_in(&mut SopCache::new(), p.clone(), &[edited]).unwrap();
    assert_eq!(content_hash(&warm), content_hash(&cold));

    // Removing a piece shifts the indices but not the pieces: nothing cooks.
    let mut fewer = quads(199);
    set_ids(&mut fewer, "piece", &(0..199).collect::<Vec<_>>());
    for i in 0..4 * 199 {
        fewer.set_point_position(i, g.point_position(i));
    }
    let (_, r) = cook_in(&mut cache, p.clone(), &[Arc::new(fewer)]).unwrap();
    assert_eq!((r.cooked, r.cached), (0, 199));

    // A changed body cooks everything again.
    let mut other = p;
    other.body = chain(vec![SopOp::PolyExtrude(PolyExtrudeParams::default())]);
    let (_, r) = cook_in(&mut cache, other, &[Arc::new(g)]).unwrap();
    assert_eq!(r.cooked, 200);
}

fn wrangle(code: &str) -> SopOp {
    SopOp::AttrWrangle {
        domain: AttrDomain::Primitive,
        code: code.into(),
    }
}

fn prim_f32(g: &GeoDetail, name: &str) -> Vec<f32> {
    match &g.prim_attrs[name] {
        AttrColumn::F32(c) => c.to_vec(),
        other => panic!("{:?}", other.kind()),
    }
}

#[test]
fn metadata_reaches_the_body_and_only_then_the_key() {
    let mut g = quads(4);
    set_ids(&mut g, "piece", &[7, 3, 3, 90]);
    let body = chain(vec![wrangle(
        "f@m = ch(\"loop_index\") * 1000 + ch(\"loop_count\") * 100 + ch(\"loop_value\");",
    )]);
    let (out, r) = cook(by_piece(body), g.clone()).unwrap();
    assert_eq!(prim_ids(&out, "piece"), [3, 3, 7, 90]);
    assert_eq!(prim_f32(&out, "m"), [303.0, 303.0, 1307.0, 2390.0]);
    let values: Vec<&str> = r.iterations.iter().map(|i| i.value.as_str()).collect();
    assert_eq!(values, ["3", "7", "90"]);

    // The metadata geometry on port 1.
    let mut body = SopDag::new();
    let meta = body.add_node("meta", SopOp::InputPort { port_index: 1 });
    body.set_display_node(meta).unwrap();
    let mut p = by_piece(body);
    p.gather = LoopGather::Last;
    let (out, _) = cook(p, g).unwrap();
    let detail = |n: &str| format!("{:?}", out.detail_attrs[n].get_value(0, &out.interner));
    assert_eq!(detail("index"), "Some(I32(2))");
    assert_eq!(detail("count"), "Some(I32(3))");
    assert_eq!(detail("value"), "Some(F32(90.0))");
}

#[test]
fn feedback_doubles_the_tips() {
    // Each round copies the last result to two places: 2^5 tips after 5 rounds.
    let mut body = SopDag::new();
    let last = body.add_node("last", SopOp::InputPort { port_index: 0 });
    let both = body.add_node("both", SopOp::Merge);
    for x in [-1.0, 1.0] {
        let t = body.add_node(
            "branch",
            SopOp::Transform {
                translate: [x, 1.0, 0.0],
                rotate_deg: [0.0; 3],
                scale: [0.5; 3],
            },
        );
        body.connect(last, 0, t, 0).unwrap();
        body.connect(t, 0, both, 0).unwrap();
    }
    body.set_display_node(both).unwrap();
    for (rounds, tips) in [(0, 1), (1, 2), (5, 32)] {
        let (g, r) = cook(ForEachParams::feedback(body.clone(), rounds), quads(1)).unwrap();
        assert_eq!(g.prim_count, tips);
        assert_eq!(r.iterations.len(), rounds as usize);
    }
    // One more round reuses the first five.
    let mut cache = SopCache::new();
    let input = [Arc::new(quads(1))];
    cook_in(&mut cache, ForEachParams::feedback(body.clone(), 5), &input).unwrap();
    let mut six = ForEachParams::feedback(body.clone(), 6);
    let (g, r) = cook_in(&mut cache, six.clone(), &input).unwrap();
    assert_eq!((g.prim_count, r.cooked, r.cached), (64, 1, 5));

    // Stop test: face counts before each round are 1, 2, 4, .., so "> 1000" is first met at
    // round 10 (1024 faces).
    let stop = |value| {
        Some(LoopStop {
            measure: LoopMeasure::Prims,
            above: true,
            value,
        })
    };
    six.over = LoopOver::Count {
        count: 50,
        start: 0.0,
        step: 1.0,
    };
    six.stop = stop(1000.0);
    let (g, r) = cook(six.clone(), quads(1)).unwrap();
    assert_eq!((g.prim_count, r.stopped_at), (1024, Some(10)));
    // Already met: the body never runs and the input comes out.
    six.stop = stop(0.0);
    let (g, r) = cook(six.clone(), quads(1)).unwrap();
    assert_eq!((g.prim_count, r.stopped_at), (1, Some(0)));
    assert_eq!(content_hash(&g), content_hash(&quads(1)));
    six.stop = Some(LoopStop {
        measure: LoopMeasure::Detail("nope".into()),
        above: true,
        value: 0.0,
    });
    assert!(message(cook(six, quads(1))).contains("detail attribute 'nope'"));
}

#[test]
fn piece_and_last_result_together() {
    // result = last + piece, starting empty, gives all pieces in id order.
    let mut body = SopDag::new();
    let piece = body.add_node("piece", SopOp::InputPort { port_index: 0 });
    let last = body.add_node("last", SopOp::InputPort { port_index: 1 });
    let sum = body.add_node("sum", SopOp::Merge);
    body.connect(last, 0, sum, 0).unwrap();
    body.connect(piece, 0, sum, 0).unwrap();
    body.set_display_node(sum).unwrap();
    let mut p = by_piece(body);
    p.ports = vec![LoopPort::Piece, LoopPort::LastResult];
    p.gather = LoopGather::Last;
    p.start = LoopStart::Empty;
    let mut g = quads(5);
    set_ids(&mut g, "piece", &[4, 3, 2, 1, 0]);
    let (out, _) = cook(p, g).unwrap();
    assert_eq!(prim_ids(&out, "piece"), [0, 1, 2, 3, 4]);
}

#[test]
fn split_keeps_everything() {
    // Six faces of a cube share points; the loop must keep attributes, groups, loose points and
    // loose edges, and put odd ids in one last piece.
    let mut dag = SopDag::new();
    dag.add_node(
        "box",
        SopOp::PrimitiveGen {
            kind: SopPrimitiveKind::Cube,
            size: [1.0; 3],
            segments: 1,
            rings: 1,
        },
    );
    let ctx = WrangleEvalContext::default();
    let mut g = (*dag.cook(&mut SopCache::new(), &[], &ctx).unwrap()).clone();
    assert_eq!((g.point_count, g.prim_count), (8, 6));
    set_ids(&mut g, "piece", &[-5, 1, 0, 1, -1, 2_000_000_000]);
    g.add_point(Vec3::splat(9.0));
    g.set_group_member(GroupDomain::Prim, "marked", 5, true);
    g.set_group_member(GroupDomain::Edge, "sharp", 0, true);
    g.ensure_attr(
        AttrDomain::Primitive,
        "label",
        AttrType::InternedStr,
        AttrInterpRule::CopyParent,
    );
    let names = ["", "b", "a", "b", "", "a"].map(|n| g.interner.intern(n));
    if let Some(AttrColumn::InternedStr(c)) = g.prim_attrs.get_mut("label") {
        names.iter().enumerate().for_each(|(i, &n)| c.set(i, n));
    }
    let (out, r) = cook(by_piece(chain(vec![])), g.clone()).unwrap();
    assert_eq!(prim_ids(&out, "piece"), [0, 1, 1, 2_000_000_000, -5, -1]);
    assert_eq!(r.iterations.len(), 4);
    assert_eq!(r.iterations[3].value, "-1");
    let marked: Vec<usize> = out.prim_groups["marked"].iter_set_bits().collect();
    assert_eq!(marked, [3]);
    assert!(out.edge_groups["sharp"].count_ones() >= 1);
    // The loose point follows last.
    assert_eq!(out.point_position(out.point_count - 1), Vec3::splat(9.0));

    // Text ids: first appearance, unnamed last.
    let mut p = by_piece(chain(vec![]));
    p.over = LoopOver::Pieces {
        domain: AttrDomain::Primitive,
        attr: "label".into(),
    };
    let (out, r) = cook(p, g.clone()).unwrap();
    let values: Vec<&str> = r.iterations.iter().map(|i| i.value.as_str()).collect();
    assert_eq!(values, ["b", "a", ""]);
    assert_eq!(prim_ids(&out, "piece"), [1, 1, 0, 2_000_000_000, -5, -1]);

    // Elements: six faces with four points each, plus the loose point.
    let mut p = by_piece(chain(vec![]));
    p.over = LoopOver::Elements {
        domain: AttrDomain::Primitive,
    };
    let (out, _) = cook(p, g).unwrap();
    assert_eq!((out.prim_count, out.point_count), (6, 25));
}

#[test]
fn name_loop_name_again_keeps_the_pieces() {
    let mut g = quads(12);
    // Join quads 0 and 1 by a shared quad.
    g.add_polygon(&[3, 2, 5, 4], &[[0.0; 2]; 4], None, 0, false);
    let classes = |g: &GeoDetail| connectivity_classes(g, ConnectivityBy::Prims, false).1;
    let named = chain(vec![SopOp::Connectivity {
        class_attr: "piece".into(),
        by: ConnectivityBy::Prims,
        use_uv_islands: false,
    }]);
    let ctx = WrangleEvalContext::default();
    let before = Arc::new(g);
    let named = named
        .cook(&mut SopCache::new(), std::slice::from_ref(&before), &ctx)
        .unwrap();
    let (after, r) = cook_in(&mut SopCache::new(), by_piece(chain(vec![])), &[named]).unwrap();
    assert_eq!(
        (classes(&before), r.iterations.len(), classes(&after)),
        (11, 11, 11)
    );
    assert_eq!(after.point_count, before.point_count);
    assert_eq!(after.prim_count, before.prim_count);
}

#[test]
fn failing_pieces_stop_or_pass_through() {
    // The wrangle runs past its step budget on piece 2 only.
    let mut p = by_piece(chain(vec![wrangle(
        "int n = i@piece == 2 ? 20000 : 3; float s = 0; \
         for (int i = 0; i < n; i++) { s += 1; } f@steps = s;",
    )]));
    let msg = message(cook(p.clone(), quads(5)));
    assert!(
        msg.contains("iteration 2 (value 2)") && msg.contains("KeepSource"),
        "{msg}"
    );
    p.on_error = LoopOnError::KeepSource;
    let (out, r) = cook(p, quads(5)).unwrap();
    assert_eq!((out.prim_count, r.cooked, r.failed), (5, 4, 1));
    assert!(r.iterations[2].error.is_some());
    assert_eq!(prim_f32(&out, "steps"), [3.0, 3.0, 0.0, 3.0, 3.0]);
}

#[test]
fn limits_and_bad_settings_are_typed_errors() {
    let p = by_piece(chain(vec![]));
    let with = |f: &dyn Fn(&mut ForEachParams)| {
        let mut q = p.clone();
        f(&mut q);
        message(cook(q, quads(20)))
    };
    let m = with(&|q| q.limits.iterations = 19);
    assert!(m.contains("20 iterations exceed the limit of 19"), "{m}");
    // 5 elements per quad: 25 after iteration 4, 30 after iteration 5.
    let m = with(&|q| q.limits.elements = 25);
    assert!(m.contains("iteration 5 (value 5)"), "{m}");
    let m = with(&|q| q.limits.milliseconds = Some(0));
    assert!(m.contains("time limit"), "{m}");
    let m = with(&|q| q.only = Some(20));
    assert!(m.contains("0 to 19"), "{m}");
    let m = with(&|q| q.ports.clear());
    assert!(m.contains("add an entry to `ports`"), "{m}");
    let m = with(&|q| q.body = SopDag::new());
    assert!(m.contains("no display node"), "{m}");
    for attr in ["pice", "P"] {
        let m = with(&|q| {
            q.over = LoopOver::Pieces {
                domain: AttrDomain::Primitive,
                attr: attr.into(),
            }
        });
        assert!(m.contains("Connectivity") && m.contains("piece"), "{m}");
    }
    let mut q = p.clone();
    q.ports[0] = LoopPort::Input(2);
    assert!(matches!(
        cook(q, quads(2)),
        Err(SopError::MissingInput { port: 2, .. })
    ));
    let mut q = p.clone();
    q.only = Some(3);
    let (g, _) = cook(q, quads(20)).unwrap();
    assert_eq!(prim_ids(&g, "piece"), [3]);
    // Zero iterations return the input.
    let (g, r) = cook(p, GeoDetail::new()).unwrap();
    assert_eq!((g.prim_count, r.iterations.len()), (0, 0));
}

#[test]
fn bodies_may_delete_disagree_and_nest() {
    // A body that deletes everything.
    let (g, _) = cook(
        by_piece(chain(vec![wrangle("remove_prim(@primnum);")])),
        quads(3),
    )
    .unwrap();
    assert_eq!(g.prim_count, 0);

    // Nested: the outer loop runs per piece, the inner one lifts each piece twice.
    let lift = SopOp::Transform {
        translate: [0.0, 1.0, 0.0],
        rotate_deg: [0.0; 3],
        scale: [1.0; 3],
    };
    let inner = SopOp::ForEach(Box::new(ForEachParams::feedback(chain(vec![lift]), 2)));
    let (g, _) = cook(by_piece(chain(vec![inner])), quads(3)).unwrap();
    assert!((0..g.point_count).all(|i| g.point_position(i).y == 2.0));

    // Fixed parts of the body cook once: 1 (whole input moved) + 10 merges.
    let mut body = SopDag::new();
    let piece = body.add_node("piece", SopOp::InputPort { port_index: 0 });
    let whole = body.add_node("whole", SopOp::InputPort { port_index: 1 });
    let moved = body.add_node(
        "uv",
        SopOp::AutoUv {
            scale: 1.0,
            padding: 0.0,
            mode: Default::default(),
        },
    );
    let sum = body.add_node("sum", SopOp::Merge);
    body.connect(whole, 0, moved, 0).unwrap();
    body.connect(piece, 0, sum, 0).unwrap();
    body.connect(moved, 0, sum, 0).unwrap();
    body.set_display_node(sum).unwrap();
    let mut p = by_piece(body);
    p.ports = vec![LoopPort::Piece, LoopPort::Input(1)];
    let inputs = [Arc::new(quads(10)), Arc::new(quads(2))];
    let (g, r) = cook_in(&mut SopCache::new(), p, &inputs).unwrap();
    assert_eq!(g.prim_count, 30);
    // Per iteration only the piece port and the merge run.
    assert_eq!(r.body_nodes, 20);
}

#[test]
fn wrangle_parameters_are_part_of_the_key() {
    let (dag, node) = looped(by_piece(chain(vec![wrangle("f@v = ch(\"lift\");")])), 1);
    let mut cache = SopCache::new();
    let input = [Arc::new(quads(2))];
    for lift in [1.0, 2.0] {
        let mut ctx = WrangleEvalContext::default();
        ctx.params.insert("lift".into(), lift);
        let (g, _) = dag
            .cook_node_with_report(node, &mut cache, &input, &ctx)
            .unwrap();
        assert_eq!(prim_f32(&g, "v"), [lift, lift]);
    }
}

#[test]
#[ignore = "timing; run in release"]
fn timing_loops() {
    let ms = |f: &mut dyn FnMut()| {
        (0..3)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::MAX, f64::min)
    };
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let input = [Arc::new(quads(1000))];
    let full = |threads| {
        on_threads(threads, || {
            ms(&mut || {
                cook_in(&mut SopCache::new(), by_piece(extrude_bevel()), &input).unwrap();
            })
        })
    };
    let (serial, parallel) = (full(1), full(cores));
    let mut cache = SopCache::new();
    cook_in(&mut cache, by_piece(extrude_bevel()), &input).unwrap();
    let mut step = 0.0;
    let edit = ms(&mut || {
        step += 0.01;
        let mut g = (*input[0]).clone();
        g.set_point_position(40, Vec3::new(-step, 0.0, 0.0));
        let (_, r) = cook_in(&mut cache, by_piece(extrude_bevel()), &[Arc::new(g)]).unwrap();
        assert_eq!(r.cooked, 1);
    });
    let tiny = [Arc::new(quads(100_000))];
    let empty = ms(&mut || {
        cook_in(&mut SopCache::new(), by_piece(chain(vec![])), &tiny).unwrap();
    });
    println!(
        "1000 pieces: 1 thread {serial:.1} ms, {cores} threads {parallel:.1} ms ({:.2}x); \
         edit one {edit:.2} ms ({:.1} % of parallel, {:.1} % of serial); \
         100k empty bodies {empty:.0} ms",
        serial / parallel,
        100.0 * edit / parallel,
        100.0 * edit / serial
    );
}
