// SPDX-License-Identifier: MPL-2.0
//! Compares our operators, shape by shape, with measurements of a reference program.
//!
//! `tools/houdini-compare/houdini_probe.py` measures the reference program and writes numbers
//! only. This example builds the same fixtures, takes the same measures, writes them in the same
//! layout and puts both next to each other, with the exact value where a formula gives one:
//!
//! ```text
//! cargo run --release -p foreplay-polyamour --example reference_compare -- \
//!     [--out ours.json] [--against results.json] [--report compare.md]
//! ```
//!
//! Without `--against` our numbers are held against the exact values only.
//!
//! Judged: size (area, volume, extents), topology (parts, open and non-manifold edges), curve
//! length, even spacing and UV quality. Listed but not judged: element counts and timings.
//!
//! Licensed under `MPL-2.0`.

use bevy_math::Vec3;
use foreplay_polyamour::bevel::{BevelParams, BevelProfile};
use foreplay_polyamour::extrude::{ExtrudeParams, ExtrudeWhat};
use foreplay_polyamour::remesh::{RemeshSpec, RemeshTopology};
use foreplay_polyamour::scatter::{OverlapRule, ScatterAlignParams, ScatterAmount};
use foreplay_polyamour::sdf_morph::{SdfMorphSpec, SdfOp};
use foreplay_polyamour::section_loom::{ResampleMode, ResampleParams, SectionShape, SweepParams};
use foreplay_polyamour::sop_foreach::ForEachParams;
use foreplay_polyamour::sop_match_size::{FitAlignParams, FitBy, FitScale};
use foreplay_polyamour::sop_modeling::SubdivideParams;
use foreplay_polyamour::sop_topology_ops::{ConnectivityBy, PathCost};
use foreplay_polyamour::uv_chain::{AutoSeamNode, UvFlattenNode, UvLayoutNode};
use foreplay_polyamour::vdb_mesh::MeshingPolicy;
use foreplay_polyamour::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrValue, BooleanOp, GeoDetail, GeoPrimKind,
    PagedColumn, SopCache, SopDag, SopOp, SopPrimitiveKind, WrangleEvalContext, uv_quality,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};
use std::fmt::Write as _;
use std::sync::Arc;

type Res<T> = Result<T, String>;

// ---------------------------------------------------------------------------------------------
// Running one operator
// ---------------------------------------------------------------------------------------------

/// A result with the time its last operator took.
struct Cooked {
    geo: Arc<GeoDetail>,
    ms: f64,
    op: &'static str,
}

/// Cooks one operator on finished inputs; the time is the median of five uncached cooks.
fn cook(op: SopOp, inputs: &[&Cooked]) -> Res<Cooked> {
    let kind = op.kind_name();
    let text = |e: &dyn std::fmt::Display| format!("{kind}: {e}");
    let mut dag = SopDag::new();
    let ports: Vec<_> = (0..inputs.len())
        .map(|port_index| dag.add_node("in", SopOp::InputPort { port_index }))
        .collect();
    let node = dag.add_node("op", op);
    for (port, from) in ports.into_iter().enumerate() {
        dag.connect(from, 0, node, port).map_err(|e| text(&e))?;
    }
    let ext: Vec<_> = inputs.iter().map(|c| c.geo.clone()).collect();
    let mut times = Vec::new();
    let mut last = None;
    let begin = std::time::Instant::now();
    while times.len() < 5 && (times.is_empty() || begin.elapsed().as_secs() < 20) {
        let (geo, _, trace) = dag
            .cook_node_with_trace(
                node,
                &mut SopCache::new(),
                &ext,
                &WrangleEvalContext::default(),
            )
            .map_err(|e| text(&e))?;
        times.push(trace.event_for(node).map_or(0, |e| e.wall_ns_self) as f64 / 1e6);
        last = Some(geo);
    }
    times.sort_by(f64::total_cmp);
    Ok(Cooked {
        geo: last.ok_or("nothing cooked")?,
        ms: times[times.len() / 2],
        op: kind,
    })
}

/// Geometry that the example makes itself, as an input.
fn made(geo: GeoDetail) -> Cooked {
    Cooked {
        geo: Arc::new(geo),
        ms: 0.0,
        op: "input",
    }
}

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

fn primitive(kind: SopPrimitiveKind, size: [f32; 3], segments: u32, rings: u32) -> Res<Cooked> {
    cook(
        SopOp::PrimitiveGen {
            kind,
            size,
            segments,
            rings,
        },
        &[],
    )
}

fn cube() -> Res<Cooked> {
    primitive(SopPrimitiveKind::Cube, [1.0; 3], 4, 2)
}

fn block(size: [f32; 3], at: [f32; 3]) -> Res<Cooked> {
    let geo = primitive(SopPrimitiveKind::Cube, size, 4, 2)?;
    cook(
        SopOp::Transform {
            translate: at,
            rotate_deg: [0.0; 3],
            scale: [1.0; 3],
        },
        &[&geo],
    )
}

fn torus() -> Res<Cooked> {
    primitive(SopPrimitiveKind::Torus, [2.0; 3], 48, 48)
}

fn sheet(size: f32, points: u32) -> Res<Cooked> {
    primitive(
        SopPrimitiveKind::Grid,
        [size, 1.0, size],
        points - 1,
        points - 1,
    )
}

/// Icosahedron with every edge cut into `freq` parts, on the sphere: 20 freq^2 triangles.
fn ball(freq: u32, radius: f32) -> Cooked {
    let base = foreplay_polyamour::primitive_ico_sphere(1.0, 0);
    let mut geo = GeoDetail::new();
    let mut known: HashMap<[i64; 3], u32> = HashMap::new();
    for f in &base.faces {
        let [a, b, c] = [0, 1, 2].map(|k| base.positions[f.verts[k] as usize].as_dvec3());
        let mut row = Vec::new();
        for i in 0..=freq {
            let mut now = Vec::new();
            for j in 0..=freq - i {
                let (u, v) = (
                    f64::from(i) / f64::from(freq),
                    f64::from(j) / f64::from(freq),
                );
                let p = (a * (1.0 - u - v) + b * u + c * v).normalize();
                let key = p.to_array().map(|x| (x * 1e6).round() as i64);
                now.push(
                    *known
                        .entry(key)
                        .or_insert_with(|| geo.add_point((p * f64::from(radius)).as_vec3())),
                );
            }
            if i > 0 {
                for j in 0..now.len() {
                    geo.add_polygon(&[row[j], now[j], row[j + 1]], &[], None, 0, true);
                    if j + 1 < now.len() {
                        geo.add_polygon(&[now[j], now[j + 1], row[j + 1]], &[], None, 0, true);
                    }
                }
            }
            row = now;
        }
    }
    made(geo)
}

/// Three turns of radius 1, three units high.
fn helix() -> Cooked {
    let mut geo = GeoDetail::new();
    let ids: Vec<u32> = (0..200)
        .map(|i| {
            let t = f64::from(i) / 199.0;
            let a = t * 6.0 * PI;
            geo.add_point(Vec3::new(a.cos() as f32, (3.0 * t) as f32, a.sin() as f32))
        })
        .collect();
    geo.add_polyline(&ids);
    made(geo)
}

/// 0.2 x 2 x 0.2 bar standing on the origin, cut into 40 parts along its length.
fn bar() -> Cooked {
    let mut geo = GeoDetail::new();
    for i in 0..=40 {
        for (x, z) in [(-0.1, -0.1), (-0.1, 0.1), (0.1, 0.1), (0.1, -0.1)] {
            geo.add_point(Vec3::new(x, i as f32 * 0.05, z));
        }
    }
    for i in 0..40 {
        for k in 0..4 {
            let (a, b) = (i * 4 + k, i * 4 + (k + 1) % 4);
            geo.add_polygon(&[a, b, b + 4, a + 4], &[], None, 0, false);
        }
    }
    geo.add_polygon(&[3, 2, 1, 0], &[], None, 0, false);
    geo.add_polygon(&[160, 161, 162, 163], &[], None, 0, false);
    made(geo)
}

fn remeshed(src: &Cooked, target: f32) -> Res<Cooked> {
    cook(
        SopOp::Remesh {
            spec: RemeshSpec {
                target_edge_m: target,
                ..Default::default()
            },
        },
        &[src],
    )
}

fn bevelled(src: &Cooked, width: f32, segments: u32) -> Res<Cooked> {
    cook(
        SopOp::Bevel(BevelParams {
            width: Some(width),
            segments,
            profile: BevelProfile::Round,
            ..Default::default()
        }),
        &[src],
    )
}

fn subdivided(src: &Cooked, levels: u32) -> Res<Cooked> {
    cook(
        SopOp::Subdivide(SubdivideParams {
            levels,
            ..Default::default()
        }),
        &[src],
    )
}

fn level_set(voxel_size: f32) -> Res<Cooked> {
    cook(
        SopOp::VdbFromPolygons {
            voxel_size,
            half_band_voxels: 3.0,
            name: "surface".into(),
        },
        &[&ball(40, 1.0)],
    )
}

fn to_polygons(src: &Cooked, adaptivity: f32) -> Res<Cooked> {
    cook(
        SopOp::ConvertVdbAdaptive {
            policy: MeshingPolicy {
                adaptivity,
                ..Default::default()
            },
        },
        &[src],
    )
}

// ---------------------------------------------------------------------------------------------
// Measures; the same formulas as in the script
// ---------------------------------------------------------------------------------------------

struct Parts(Vec<usize>);

impl Parts {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    fn root(&mut self, mut a: usize) -> usize {
        while self.0[a] != a {
            self.0[a] = self.0[self.0[a]];
            a = self.0[a];
        }
        a
    }
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a] = b;
    }
}

fn edge_stats(mut s: Vec<f64>) -> Value {
    s.sort_by(f64::total_cmp);
    let n = s.len();
    json!({
        "min": s[0], "p05": s[(n - 1) / 20], "median": s[n / 2], "p95": s[(n - 1) * 19 / 20],
        "max": s[n - 1], "mean": s.iter().sum::<f64>() / n as f64,
    })
}

fn stats(geo: &GeoDetail) -> Map<String, Value> {
    let at: Vec<_> = (0..geo.point_count)
        .map(|i| geo.point_position(i).as_dvec3())
        .collect();
    let mut parts = Parts::new(at.len());
    let mut used = BTreeSet::new();
    let mut sides: BTreeMap<usize, usize> = BTreeMap::new();
    let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
    let (mut area, mut volume, mut line, mut other) = (0.0, 0.0, 0.0, 0);
    let mut lengths = Vec::new();
    for prim in &geo.primitives {
        let (start, count, closed) = match *prim {
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } => (vert_start, vert_count, true),
            GeoPrimKind::Polyline {
                vert_start,
                vert_count,
            } => (vert_start, vert_count, false),
            _ => {
                other += 1;
                continue;
            }
        };
        let ids: Vec<u32> = (start..start + count)
            .map(|v| geo.vertex_point_ref(v as usize))
            .collect();
        used.extend(ids.iter().map(|&i| i as usize));
        for w in ids.windows(2) {
            parts.join(w[0] as usize, w[1] as usize);
        }
        let p = |k: usize| at[ids[k] as usize];
        if !closed {
            for k in 1..ids.len() {
                let d = p(k - 1).distance(p(k));
                lengths.push(d);
                line += d;
            }
            continue;
        }
        *sides.entry(ids.len()).or_default() += 1;
        let mut normal = bevy_math::DVec3::ZERO;
        for k in 1..ids.len().saturating_sub(1) {
            normal += (p(k) - p(0)).cross(p(k + 1) - p(0));
            volume += p(0).dot(p(k).cross(p(k + 1))) / 6.0;
        }
        area += normal.length() / 2.0;
        for (k, &a) in ids.iter().enumerate() {
            let b = ids[(k + 1) % ids.len()];
            *directed.entry((a, b)).or_default() += 1;
            let uses = edges.entry((a.min(b), a.max(b))).or_default();
            if *uses == 0 {
                lengths.push(at[a as usize].distance(at[b as usize]));
            }
            *uses += 1;
        }
    }
    let roots: BTreeSet<_> = used.iter().map(|&a| parts.root(a)).collect();
    let open = edges.values().filter(|&&n| n == 1).count();
    let sides: Map<_, _> = sides
        .into_iter()
        .map(|(k, v)| (k.to_string(), json!(v)))
        .collect();
    let mut out = Map::new();
    let mut put = |k: &str, v: Value| {
        out.insert(k.into(), v);
    };
    put("points", json!(at.len()));
    put("prims", json!(geo.primitives.len()));
    put("other_prims", json!(other));
    put("parts", json!(roots.len()));
    put("sides", sides.into());
    put("area", json!(area));
    put("open_edges", json!(open));
    put(
        "nonmanifold_edges",
        json!(edges.values().filter(|&&n| n > 2).count()),
    );
    put(
        "misturned_edges",
        json!(directed.values().filter(|&&n| n > 1).count()),
    );
    if line > 0.0 {
        put("line_length", json!(line));
    }
    if !edges.is_empty() && open == 0 {
        put("volume", json!(volume.abs()));
        put("faces_outward", json!(volume > 0.0));
    }
    if let Some(&first) = at.first() {
        let (lo, hi) = at
            .iter()
            .fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p)));
        let mut extent = (hi - lo).to_array();
        extent.sort_by(f64::total_cmp);
        put("bbox_min", json!(lo.to_array()));
        put("bbox_max", json!(hi.to_array()));
        put("extent", json!(extent));
    }
    if !lengths.is_empty() {
        put("edge_length", edge_stats(lengths));
    }
    out
}

fn report(c: &Cooked) -> Map<String, Value> {
    let mut out = stats(&c.geo);
    out.insert("cook_ms".into(), json!(c.ms));
    out.insert("node".into(), json!(c.op));
    out
}

fn radius_error(geo: &GeoDetail) -> Value {
    let d: Vec<f64> = (0..geo.point_count)
        .map(|i| geo.point_position(i).as_dvec3().length() - 1.0)
        .collect();
    json!({
        "mean": d.iter().sum::<f64>() / d.len().max(1) as f64,
        "max_abs": d.iter().fold(0.0f64, |m, x| m.max(x.abs())),
    })
}

fn on_sphere(c: &Cooked) -> Map<String, Value> {
    let mut out = report(c);
    out.insert("radius_error".into(), radius_error(&c.geo));
    out
}

fn uv_stats(geo: &GeoDetail) -> Res<Value> {
    let column = geo.vertex_attrs.get("uv0").ok_or("no uv0")?;
    let mut parts = Parts::new(geo.primitives.len());
    let mut seen: HashMap<[(u32, i64, i64); 2], usize> = HashMap::new();
    let (mut world, mut uv) = (Vec::new(), Vec::new());
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut faces = Vec::new();
    for (f, prim) in geo.primitives.iter().enumerate() {
        let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        else {
            continue;
        };
        faces.push(f);
        let mut face = Vec::new();
        for v in vert_start..vert_start + vert_count {
            let id = geo.vertex_point_ref(v as usize);
            let Some(AttrValue::Vec2(t)) = column.get_value(v as usize, &geo.interner) else {
                return Err("uv0 is not a Vec2".into());
            };
            let t = t.map(f64::from);
            for k in 0..2 {
                lo[k] = lo[k].min(t[k]);
                hi[k] = hi[k].max(t[k]);
            }
            face.push((id, geo.point_position(id as usize).as_dvec3().to_array(), t));
        }
        let key = |c: &(u32, [f64; 3], [f64; 2])| {
            (
                c.0,
                (c.2[0] * 1e5).round() as i64,
                (c.2[1] * 1e5).round() as i64,
            )
        };
        for k in 0..face.len() {
            let mut e = [key(&face[k]), key(&face[(k + 1) % face.len()])];
            e.sort_unstable();
            let first = *seen.entry(e).or_insert(f);
            parts.join(f, first);
        }
        for k in 1..face.len() - 1 {
            let t = [&face[0], &face[k], &face[k + 1]];
            world.push(t.map(|c| c.1));
            uv.push(t.map(|c| c.2));
        }
    }
    let q = uv_quality::measure(&world, &uv);
    let charts: BTreeSet<_> = faces.into_iter().map(|f| parts.root(f)).collect();
    Ok(json!({
        "charts": charts.len(),
        "flipped": q.flipped,
        "area_stretch_min": q.area_min,
        "area_stretch_max": q.area_max,
        "angle_stretch_mean": q.angle_mean,
        "angle_stretch_max": q.angle_max,
        "fill": q.uv_area,
        "uv_min": lo,
        "uv_max": hi,
    }))
}

/// Distance to the nearest neighbour, in units of the mean gap `sqrt(area / count)`.
fn neighbour_stats(points: &[Vec3], area: f64) -> Value {
    let unit = (area / points.len() as f64).sqrt();
    let mut gaps: Vec<f64> = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let near = points
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, q)| p.as_dvec3().distance_squared(q.as_dvec3()))
                .fold(f64::INFINITY, f64::min);
            near.sqrt() / unit
        })
        .collect();
    gaps.sort_by(f64::total_cmp);
    let n = gaps.len() as f64;
    let mean = gaps.iter().sum::<f64>() / n;
    let var = gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / n;
    json!({"mean": mean, "min": gaps[0], "p05": gaps[(gaps.len() - 1) / 20],
           "variation": var.sqrt() / mean})
}

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

fn failed(e: &str) -> Value {
    json!({ "failed": e })
}

fn case(out: &mut Map<String, Value>, key: impl Into<String>, r: Res<Map<String, Value>>) {
    out.insert(key.into(), r.map_or_else(|e| failed(&e), Value::from));
}

/// Keyed by target length; `f32` prints as in Python, so the names agree.
fn sphere_cases() -> Map<String, Value> {
    let mut out = Map::new();
    for target in [0.1f32, 0.05] {
        case(
            &mut out,
            target.to_string(),
            remeshed(&ball(20, 1.0), target).map(|c| on_sphere(&c)),
        );
    }
    out
}

fn sdf_case(op: Option<SdfOp>, voxel: f32) -> Res<Map<String, Value>> {
    let mut set = level_set(voxel)?;
    if let Some(op) = op {
        let spec = SdfMorphSpec::new(op);
        set = cook(SopOp::SdfMorph { spec }, &[&set])?;
    }
    let mut out = on_sphere(&to_polygons(&set, 0.0)?);
    out.insert("cook_ms".into(), json!(set.ms));
    out.insert("node".into(), json!(set.op));
    Ok(out)
}

fn scatter_case(relaxed: bool) -> Res<Map<String, Value>> {
    let src = ball(20, 1.0);
    let params = ScatterAlignParams {
        amount: ScatterAmount::Count(2000),
        relax_iterations: if relaxed { 10 } else { 0 },
        overlap: OverlapRule::Keep,
        stable: !relaxed,
        ..Default::default()
    };
    let c = cook(SopOp::ScatterAlign(params), &[&src])?;
    let pts: Vec<Vec3> = (0..c.geo.point_count)
        .map(|i| c.geo.point_position(i))
        .collect();
    if pts.len() < 2 {
        return Err("no points".into());
    }
    let mut octants = [0usize; 8];
    for p in &pts {
        octants[(0..3).map(|k| usize::from(p[k] >= 0.0) << k).sum::<usize>()] += 1;
    }
    let share = |n: Option<&usize>| *n.unwrap_or(&0) as f64 / pts.len() as f64;
    let area = stats(&src.geo)["area"].as_f64().unwrap_or(0.0);
    let mut out = Map::new();
    out.insert("points".into(), json!(pts.len()));
    out.insert("radius_error".into(), radius_error(&c.geo));
    out.insert("gap".into(), neighbour_stats(&pts, area));
    out.insert(
        "octant_share".into(),
        json!({"min": share(octants.iter().min()), "max": share(octants.iter().max())}),
    );
    out.insert("cook_ms".into(), json!(c.ms));
    out.insert("node".into(), json!(c.op));
    Ok(out)
}

fn uv_case(src: &Cooked) -> Res<Map<String, Value>> {
    let seams = cook(SopOp::AutoSeam(AutoSeamNode::default()), &[src])?;
    let flat = cook(SopOp::UvFlatten(UvFlattenNode::default()), &[&seams])?;
    let pack = cook(SopOp::UvLayout(UvLayoutNode::default()), &[&flat])?;
    let mut out = report(&pack);
    let uv = |c: &Cooked| uv_stats(&c.geo).unwrap_or_else(|e| failed(&e));
    out.insert("uv".into(), uv(&pack));
    out.insert("uv_flat".into(), uv(&flat));
    out.insert(
        "cook_ms_parts".into(),
        json!({"seams": seams.ms, "flatten": flat.ms, "layout": pack.ms}),
    );
    out.insert("cook_ms".into(), json!(seams.ms + flat.ms + pack.ms));
    out.insert("node".into(), json!("AutoSeam UvFlatten UvLayout"));
    Ok(out)
}

fn boolean(op: BooleanOp) -> Res<Cooked> {
    cook(SopOp::BooleanCsg { op }, &[&cube()?, &ball(20, 0.65)])
}

/// There is no bend operator yet, so a wrangle does it: the length runs along an arc.
fn bent(degrees: f64) -> Res<Cooked> {
    let k = degrees.to_radians() / 2.0;
    let r = 1.0 / k;
    let code = format!(
        "float a = @P.y * {k:.9}; float r = {r:.9} - @P.x; \
         @P.x = {r:.9} - r * cos(a); @P.y = r * sin(a);"
    );
    cook(
        SopOp::AttrWrangle {
            domain: AttrDomain::Point,
            code,
        },
        &[&bar()],
    )
}

fn matched(stand: bool) -> Res<Map<String, Value>> {
    let params = if stand {
        FitAlignParams::on_top_of()
    } else {
        FitAlignParams {
            scale: FitScale::Uniform(FitBy::Smallest),
            ..Default::default()
        }
    };
    let src = block([1.0, 2.0, 3.0], [0.0; 3])?;
    let target = block([2.0; 3], [5.0, 1.0, 0.0])?;
    cook(SopOp::FitAlign(params), &[&src, &target]).map(|c| report(&c))
}

fn extruded_strips() -> Res<Map<String, Value>> {
    let mut geo = (*sheet(10.0, 11)?.geo).clone();
    let strip: Vec<i32> = (0..geo.primitives.len() as i32).map(|i| i / 10).collect();
    geo.set_attr_interp_rule(AttrDomain::Primitive, "strip", AttrInterpRule::CopyParent);
    geo.prim_attrs.insert(
        "strip".into(),
        AttrColumn::I32(PagedColumn::from_vec(strip, 0)),
    );
    let mut body = SopDag::new();
    let piece = body.add_node("piece", SopOp::InputPort { port_index: 0 });
    let extrude = body.add_node(
        "extrude",
        SopOp::Extrude(ExtrudeParams {
            distance: 0.5,
            output_back: true,
            ..Default::default()
        }),
    );
    let text = |e: foreplay_polyamour::SopError| e.to_string();
    body.connect(piece, 0, extrude, 0).map_err(text)?;
    body.set_display_node(extrude).map_err(text)?;
    let params = ForEachParams::pieces(body, AttrDomain::Primitive, "strip");
    cook(SopOp::ForEach(Box::new(params)), &[&made(geo)]).map(|c| report(&c))
}

fn chain() -> Res<Map<String, Value>> {
    let params = ExtrudeParams {
        distance: 0.05,
        ..Default::default()
    };
    let out = cook(SopOp::Extrude(params), &[&bevelled(&cube()?, 0.1, 2)?])?;
    subdivided(&out, 2).map(|c| report(&c))
}

fn each_face(distance: f32, inset: f32, divisions: u32) -> Res<Map<String, Value>> {
    let params = ExtrudeParams {
        what: ExtrudeWhat::EachFace,
        distance,
        inset,
        divisions,
        ..Default::default()
    };
    cook(SopOp::Extrude(params), &[&cube()?]).map(|c| report(&c))
}

/// Every fixture of the script, under the same names.
fn measure_ours() -> Map<String, Value> {
    let mut all = Map::new();
    let mut step = |name: &str, value: Res<Map<String, Value>>| {
        eprintln!("{name}");
        case(&mut all, name, value);
    };

    let mut m = Map::new();
    case(&mut m, "cube", cube().map(|c| report(&c)));
    let ico = primitive(SopPrimitiveKind::IcoSphere, [2.0; 3], 4, 4);
    case(&mut m, "sphere_freq20", ico.map(|c| on_sphere(&c)));
    let lat_long = primitive(SopPrimitiveKind::Sphere, [2.0; 3], 96, 48);
    case(&mut m, "sphere_lat_long", lat_long.map(|c| on_sphere(&c)));
    case(&mut m, "torus", torus().map(|c| report(&c)));
    case(&mut m, "grid", sheet(10.0, 11).map(|c| report(&c)));
    step("primitives", Ok(m));

    let mut m = Map::new();
    for divs in [1, 4] {
        for offset in [0.1f32, 0.2] {
            let r = cube().and_then(|c| bevelled(&c, offset, divs));
            case(
                &mut m,
                format!("divs{divs}_offset{offset}"),
                r.map(|c| report(&c)),
            );
        }
    }
    step("bevel_cube", Ok(m));
    let r = cube().and_then(|c| bevelled(&c, 0.7, 1));
    step("bevel_overlap", r.map(|c| report(&c)));

    let mut m = Map::new();
    case(&mut m, "dist0.2_inset0.1", each_face(0.2, 0.1, 1));
    case(&mut m, "divs3", each_face(0.3, 0.0, 3));
    step("extrude_cube", Ok(m));

    let mut m = Map::new();
    for levels in [1, 2, 4] {
        let r = cube().and_then(|c| subdivided(&c, levels));
        case(&mut m, levels.to_string(), r.map(|c| report(&c)));
    }
    step("subdivide_cube", Ok(m));
    step("bevel_extrude_subdivide", chain());

    step("remesh_sphere", Ok(sphere_cases()));
    let r = remeshed(&ball(64, 1.0), 0.0215);
    step("remesh_82k", r.map(|c| on_sphere(&c)));
    let quads = SopOp::Remesh {
        spec: RemeshSpec {
            topology: RemeshTopology::QuadDominant,
            ..Default::default()
        },
    };
    let r = cook(quads, &[&ball(20, 1.0)]);
    step("quadremesh_sphere", r.map(|c| on_sphere(&c)));

    let mut m = Map::new();
    for voxel in [0.05f32, 0.02] {
        for (label, op) in [
            ("from_polygons", None),
            ("dilate", Some(SdfOp::Dilate { voxels: 1.0 })),
            (
                "smooth",
                Some(SdfOp::Smooth {
                    radius_voxels: 1,
                    iterations: 1,
                }),
            ),
        ] {
            case(&mut m, format!("{label}_{voxel}"), sdf_case(op, voxel));
        }
    }
    step("sdf_ops", Ok(m));
    let mut m = Map::new();
    for (name, adaptivity) in [("0.0", 0.0), ("0.1", 0.1), ("0.5", 0.5)] {
        let r = level_set(0.03).and_then(|c| to_polygons(&c, adaptivity));
        case(&mut m, name, r.map(|c| on_sphere(&c)));
    }
    step("convert_vdb_adaptive", Ok(m));

    let params = ResampleParams {
        mode: ResampleMode::MaxSegment { length: 0.1 },
    };
    let r = cook(SopOp::Resample(params), &[&helix()]);
    step("resample_helix", r.map(|c| report(&c)));
    let params = SweepParams {
        shape: SectionShape::Circle {
            radius: 0.1,
            columns: 12,
        },
        ..Default::default()
    };
    let r = cook(SopOp::Sweep(params), &[&helix()]);
    step("sweep_helix", r.map(|c| report(&c)));

    let shatter = SopOp::VoronoiFracture {
        cell_count: 30,
        seed: 1,
        interior_material_id: 1,
        explode_offset: 0.0,
    };
    let r = cube().and_then(|c| cook(shatter, &[&c]));
    step("fracture_box", r.map(|c| report(&c)));

    step("connectivity", connected());
    let path = SopOp::FindShortestPath {
        start_point: 0,
        end_point: 2499,
        cost: PathCost::EdgeLength,
    };
    let r = sheet(1.0, 50).and_then(|c| cook(path, &[&c]));
    step("shortest_path_grid", r.map(|c| report(&c)));

    let mut m = Map::new();
    case(&mut m, "random", scatter_case(false));
    case(&mut m, "relaxed", scatter_case(true));
    step("scatter_sphere", Ok(m));

    let mut m = Map::new();
    case(&mut m, "cube", cube().and_then(|c| uv_case(&c)));
    case(&mut m, "torus", torus().and_then(|c| uv_case(&c)));
    step("auto_uv", Ok(m));

    let (mut m, mut uniform) = (Map::new(), Map::new());
    for (name, op) in [
        ("union", BooleanOp::Union),
        ("intersect", BooleanOp::Intersect),
        ("subtract", BooleanOp::Difference),
    ] {
        let raw = boolean(op);
        case(&mut m, name, raw.as_ref().map(report).map_err(Clone::clone));
        let even = raw.and_then(|c| remeshed(&c, 0.06));
        case(&mut uniform, name, even.map(|c| report(&c)));
    }
    m.insert("uniform".into(), uniform.into());
    step("boolean_box_sphere", Ok(m));

    let mut m = Map::new();
    for degrees in [90.0, 180.0] {
        case(
            &mut m,
            format!("deg{degrees}"),
            bent(degrees).map(|c| report(&c)),
        );
    }
    step("bend_bar", Ok(m));

    let mut m = Map::new();
    case(&mut m, "fit_inside", matched(false));
    case(&mut m, "stand_on_top", matched(true));
    step("match_size", Ok(m));
    step("foreach_extrude", extruded_strips());
    all
}

fn connected() -> Res<Map<String, Value>> {
    let both = cook(
        SopOp::Merge,
        &[&cube()?, &block([1.0; 3], [3.0, 0.0, 0.0])?],
    )?;
    let op = SopOp::Connectivity {
        class_attr: "class".into(),
        by: ConnectivityBy::Points,
        use_uv_islands: false,
    };
    let c = cook(op, &[&both])?;
    let Some(AttrColumn::I32(class)) = c.geo.point_attrs.get("class") else {
        return Err("no class attribute".into());
    };
    let values: BTreeSet<i32> = class.iter().collect();
    let mut out = Map::new();
    out.insert("classes".into(), json!(values.len()));
    out.insert("cook_ms".into(), json!(c.ms));
    out.insert("node".into(), json!(c.op));
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Exact values
// ---------------------------------------------------------------------------------------------

/// Area, volume and sorted extents of a shape.
struct Solid(f64, f64, [f64; 3]);

fn exact_solid(shape: &str) -> Option<Solid> {
    let sphere = |r: f64| Solid(4.0 * PI * r * r, 4.0 / 3.0 * PI * r.powi(3), [2.0 * r; 3]);
    // Cube of side 1 whose edges are cut back by `o`.
    let chamfer = |o: f64| {
        Solid(
            6.0 * (1.0 - 2.0 * o).powi(2)
                + 12.0 * (1.0 - 2.0 * o) * o * SQRT_2
                + 4.0 * 3f64.sqrt() * o * o,
            1.0 - 6.0 * (1.0 - 2.0 * o) * o * o - 20.0 / 3.0 * o.powi(3),
            [1.0; 3],
        )
    };
    let rounded = |o: f64| {
        Solid(
            6.0 * (1.0 - 2.0 * o).powi(2)
                + 12.0 * (1.0 - 2.0 * o) * FRAC_PI_2 * o
                + 4.0 * PI * o * o,
            1.0 - 12.0 * (1.0 - 2.0 * o) * o * o * (1.0 - PI / 4.0)
                - 8.0 * o.powi(3) * (1.0 - PI / 6.0),
            [1.0; 3],
        )
    };
    let bar = |degrees: f64| {
        let (len, w) = (2.0, 0.2);
        let r = len / degrees.to_radians();
        let mut e = if degrees > 90.0 {
            [w, r + w / 2.0, 2.0 * r + w]
        } else {
            [w, r + w / 2.0, r + w / 2.0]
        };
        e.sort_by(f64::total_cmp);
        Solid(4.0 * w * len + 2.0 * w * w, w * w * len, e)
    };
    // Box of side 1 and sphere of radius 0.65 about the same centre: six caps stick out.
    let (r, h) = (0.65f64, 0.15f64);
    let disc = PI * (r * r - 0.25);
    let (cap, cap_area) = (PI * h * h * (3.0 * r - h) / 3.0, 2.0 * PI * r * h);
    let Solid(ball_area, ball, _) = sphere(r);
    Some(match shape {
        "primitives.cube" | "auto_uv.cube" => Solid(6.0, 1.0, [1.0; 3]),
        "primitives.sphere_freq20"
        | "primitives.sphere_lat_long"
        | "remesh_sphere.0.1"
        | "remesh_sphere.0.05"
        | "remesh_82k"
        | "quadremesh_sphere"
        | "sdf_ops.from_polygons_0.05"
        | "sdf_ops.from_polygons_0.02"
        | "convert_vdb_adaptive.0.0"
        | "convert_vdb_adaptive.0.1"
        | "convert_vdb_adaptive.0.5" => sphere(1.0),
        "sdf_ops.dilate_0.05" => sphere(1.05),
        "sdf_ops.dilate_0.02" => sphere(1.02),
        "primitives.torus" | "auto_uv.torus" => {
            Solid(4.0 * PI * PI * 0.4, 2.0 * PI * PI * 0.16, [0.8, 2.8, 2.8])
        }
        "primitives.grid" => Solid(100.0, f64::NAN, [0.0, 10.0, 10.0]),
        "bevel_cube.divs1_offset0.1" => chamfer(0.1),
        "bevel_cube.divs1_offset0.2" => chamfer(0.2),
        "bevel_cube.divs4_offset0.1" => rounded(0.1),
        "bevel_cube.divs4_offset0.2" => rounded(0.2),
        // The cuts meet in the middle of the faces: an octahedron.
        "bevel_overlap" => chamfer(0.5),
        "extrude_cube.dist0.2_inset0.1" => Solid(
            6.0 * 0.64 + 24.0 * 0.9 * 0.05f64.sqrt(),
            1.0 + 6.0 * 0.2 / 3.0 * (1.0 + 0.64 + 0.8),
            [1.4; 3],
        ),
        "extrude_cube.divs3" => Solid(6.0 + 24.0 * 0.3, 2.8, [1.6; 3]),
        "sweep_helix" => {
            // The section is a regular 12-gon; a tube along a curve has the volume of a straight
            // one, and to first order the same area.
            let len = (36.0 * PI * PI + 9.0).sqrt();
            let around = 24.0 * 0.1 * (PI / 12.0).sin();
            Solid(len * around + 0.06, len * 0.03, [f64::NAN; 3])
        }
        "fracture_box" => Solid(f64::NAN, 1.0, [1.0; 3]),
        "boolean_box_sphere.union" | "boolean_box_sphere.uniform.union" => {
            Solid(6.0 - 6.0 * disc + 6.0 * cap_area, 1.0 + 6.0 * cap, [1.3; 3])
        }
        "boolean_box_sphere.intersect" | "boolean_box_sphere.uniform.intersect" => Solid(
            ball_area - 6.0 * cap_area + 6.0 * disc,
            ball - 6.0 * cap,
            [1.0; 3],
        ),
        "boolean_box_sphere.subtract" | "boolean_box_sphere.uniform.subtract" => Solid(
            6.0 - 6.0 * disc + ball_area - 6.0 * cap_area,
            1.0 - ball + 6.0 * cap,
            [1.0; 3],
        ),
        "bend_bar.deg90" => bar(90.0),
        "bend_bar.deg180" => bar(180.0),
        "match_size.fit_inside" => {
            let k: f64 = 2.0 / 3.0;
            Solid(22.0 * k * k, 6.0 * k.powi(3), [k, 2.0 * k, 2.0])
        }
        "match_size.stand_on_top" => Solid(22.0, 6.0, [1.0, 2.0, 3.0]),
        "foreach_extrude" => Solid(310.0, 50.0, [0.5, 10.0, 10.0]),
        _ => return None,
    })
}

fn exact(shape: &str, measure: &str) -> Option<f64> {
    let k: f64 = 1.0 / 3.0;
    let value = match (shape, measure) {
        ("resample_helix", "line_length") => (36.0 * PI * PI + 9.0).sqrt(),
        ("shortest_path_grid", "line_length") | ("connectivity", "classes") => 2.0,
        ("fracture_box", "parts") => 30.0,
        ("foreach_extrude", "parts") => 10.0,
        ("primitives.grid", "open_edges") => 40.0,
        // Independent random points: the gap follows a Rayleigh law.
        ("scatter_sphere.random", "gap.mean") => 0.5,
        ("scatter_sphere.random", "gap.variation") => (4.0 / PI - 1.0).sqrt(),
        ("auto_uv.cube", m) if m.starts_with("uv") && m.contains("stretch") => 1.0,
        ("match_size.fit_inside", "bbox_min.0") => 5.0 - k,
        ("match_size.fit_inside", "bbox_min.1") => 1.0 - 2.0 * k,
        ("match_size.fit_inside", "bbox_min.2") => -1.0,
        ("match_size.stand_on_top", "bbox_min.0") => 4.5,
        ("match_size.stand_on_top", "bbox_min.1") => 2.0,
        ("match_size.stand_on_top", "bbox_min.2") => -1.5,
        _ => {
            let s = exact_solid(shape)?;
            match measure {
                "area" => s.0,
                "volume" => s.1,
                "extent.0" => s.2[0],
                "extent.1" => s.2[1],
                "extent.2" => s.2[2],
                "parts" if shape != "fracture_box" => 1.0,
                "open_edges" | "nonmanifold_edges" | "misturned_edges"
                    if shape != "primitives.grid" =>
                {
                    0.0
                }
                "faces_outward" => 1.0,
                "radius_error.mean" => (s.2[0] / 2.0) - 1.0,
                _ => return None,
            }
        }
    };
    value.is_finite().then_some(value)
}

// ---------------------------------------------------------------------------------------------
// Comparing
// ---------------------------------------------------------------------------------------------

/// How a measure is held against another value of it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    /// Difference over the larger of the two.
    Ratio,
    /// Difference over a length of 1 (deviations from a unit sphere, and places).
    Length,
    /// Equal or not.
    Same,
    /// Shown only.
    Listed,
    /// Not shown.
    Skip,
}

const MEASURES: [&str; 26] = [
    "area",
    "volume",
    "extent",
    "line_length",
    "parts",
    "classes",
    "open_edges",
    "nonmanifold_edges",
    "misturned_edges",
    "faces_outward",
    "edge_length",
    "radius_error",
    "uv",
    "uv_flat",
    "gap",
    "octant_share",
    "bbox_min",
    "bbox_max",
    "points",
    "prims",
    "other_prims",
    "sides",
    "cook_ms",
    "cook_ms_parts",
    "failed",
    "groups",
];

fn rule(shape: &str, measure: &str) -> Rule {
    let (head, tail) = measure.split_once('.').unwrap_or((measure, ""));
    // Only where the operator is asked for even edges; elsewhere it depends on the cutting.
    let even = ["remesh", "resample", "boolean_box_sphere.uniform"]
        .iter()
        .any(|p| shape.starts_with(p));
    match head {
        "area" | "volume" | "extent" | "line_length" | "octant_share" => Rule::Ratio,
        "gap" if tail == "mean" || tail == "variation" => Rule::Ratio,
        "parts" | "classes" | "open_edges" | "nonmanifold_edges" | "misturned_edges"
        | "faces_outward" => Rule::Same,
        "edge_length" if even && (tail == "mean" || tail == "median") => Rule::Ratio,
        "radius_error" => Rule::Length,
        "bbox_min" | "bbox_max" if shape.starts_with("match_size") => Rule::Length,
        "bbox_min" | "bbox_max" | "groups" => Rule::Skip,
        "uv" if tail.contains("stretch") || tail == "fill" => Rule::Ratio,
        "uv" if tail == "flipped" => Rule::Same,
        "uv" | "uv_flat" if tail.starts_with("uv_") => Rule::Skip,
        _ => Rule::Listed,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Verdict {
    Match,
    Close,
    Differs,
}

impl Verdict {
    fn text(self) -> &'static str {
        match self {
            Self::Match => "match",
            Self::Close => "close",
            Self::Differs => "DIFFERS",
        }
    }
}

fn difference(rule: Rule, a: f64, b: f64) -> f64 {
    let scale = if rule == Rule::Length {
        1.0
    } else {
        a.abs().max(b.abs())
    };
    // Flat shapes have an extent of zero up to rounding.
    if (a - b).abs() < 1e-6 {
        0.0
    } else {
        (a - b).abs() / scale
    }
}

fn judge(rule: Rule, a: f64, b: f64) -> Option<Verdict> {
    let d = difference(rule, a, b);
    match rule {
        Rule::Listed | Rule::Skip => None,
        Rule::Same if d > 0.0 => Some(Verdict::Differs),
        _ if d <= 0.01 => Some(Verdict::Match),
        _ if d <= 0.10 => Some(Verdict::Close),
        _ => Some(Verdict::Differs),
    }
}

/// Shape name, then measure name, then value. Fixtures without a result carry the reason.
#[derive(Default)]
struct Flat {
    values: BTreeMap<String, BTreeMap<String, f64>>,
    failed: BTreeMap<String, String>,
}

impl Flat {
    fn new(root: &Value) -> Self {
        let mut out = Self::default();
        for (name, v) in root.as_object().into_iter().flatten() {
            if !name.starts_with('_') {
                out.shape(name, v);
            }
        }
        out
    }

    fn shape(&mut self, name: &str, v: &Value) {
        let Some(map) = v.as_object() else { return };
        if let Some(why) = map.get("failed") {
            let why = why.as_str().unwrap_or("no reason given").to_string();
            self.failed.insert(name.into(), why);
        }
        for (key, v) in map {
            if MEASURES.contains(&key.as_str()) {
                self.measure(name, key, v);
            } else if v.is_object() {
                self.shape(&format!("{name}.{key}"), v);
            }
        }
    }

    fn measure(&mut self, shape: &str, name: &str, v: &Value) {
        let value = match v {
            Value::Number(n) => n.as_f64(),
            Value::Bool(b) => Some(f64::from(u8::from(*b))),
            Value::Array(a) => {
                for (i, v) in a.iter().enumerate() {
                    self.measure(shape, &format!("{name}.{i}"), v);
                }
                None
            }
            Value::Object(m) => {
                for (k, v) in m {
                    self.measure(shape, &format!("{name}.{k}"), v);
                }
                None
            }
            _ => None,
        };
        if let Some(x) = value {
            self.values
                .entry(shape.into())
                .or_default()
                .insert(name.into(), x);
        }
    }
}

fn number(v: Option<f64>) -> String {
    match v {
        None => "-".into(),
        Some(x) if x == x.trunc() && x.abs() < 1e9 => format!("{x}"),
        Some(x) if x.abs() >= 100.0 => format!("{x:.2}"),
        Some(x) if x.abs() >= 1e-3 => format!("{x:.5}"),
        Some(x) => format!("{x:.2e}"),
    }
}

const TOPOLOGY: [&str; 5] = [
    "parts",
    "classes",
    "open_edges",
    "nonmanifold_edges",
    "misturned_edges",
];

/// Worst verdict over the pairs, as a table cell.
fn worst(items: impl Iterator<Item = (String, Rule, f64, f64)>) -> (Option<Verdict>, String) {
    let mut best: Option<(Verdict, f64, String)> = None;
    for (name, rule, a, b) in items {
        if let Some(v) = judge(rule, a, b) {
            let d = difference(rule, a, b);
            if best.as_ref().is_none_or(|x| (x.0, x.1) < (v, d)) {
                best = Some((v, d, name));
            }
        }
    }
    match best {
        None => (None, "-".into()),
        Some((Verdict::Match, ..)) => (Some(Verdict::Match), "match".into()),
        Some((v, d, name)) => (Some(v), format!("{} ({name} {:.1} %)", v.text(), d * 100.0)),
    }
}

/// The report. With `theirs` the verdicts compare ours with theirs, otherwise with the formulas.
fn markdown(ours: &Value, theirs: Option<&Value>) -> String {
    let (own, other) = (Flat::new(ours), theirs.map(Flat::new));
    let empty = BTreeMap::new();
    let mut shapes: BTreeSet<&String> = own.values.keys().chain(own.failed.keys()).collect();
    if let Some(o) = &other {
        shapes.extend(o.values.keys().chain(o.failed.keys()));
    }
    let versus = |shape: &str, m: &str| match &other {
        Some(o) => o.values.get(shape).and_then(|v| v.get(m)).copied(),
        None => exact(shape, m),
    };
    let mut short = String::from("# Shape comparison\n\n");
    short += if other.is_some() {
        "Verdicts: ours against theirs"
    } else {
        "No reference file given. Verdicts: ours against the exact value"
    };
    short += ". match = within 1 %, close = within 10 %. Counts, chart numbers and timings are \
              listed, not judged.\n\n\
              | shape | same shape | proportions | size and other numbers | ours against exact |\n\
              |---|---|---|---|---|\n";
    let mut long = String::from(
        "\n## All measures\n\n| fixture | measure | theirs | ours | exact | difference | verdict |\n\
         |---|---|---|---|---|---|---|\n",
    );
    for shape in shapes {
        let mine = own.values.get(shape).unwrap_or(&empty);
        let yours = other.as_ref().and_then(|o| o.values.get(shape));
        let why = [
            ("ours", own.failed.get(shape)),
            ("theirs", other.as_ref().and_then(|o| o.failed.get(shape))),
        ];
        let why: Vec<String> = why
            .into_iter()
            .filter_map(|(who, w)| w.map(|w| format!("{who} failed: {}", w.replace('|', "/"))))
            .collect();
        if !why.is_empty() {
            let _ = writeln!(short, "| {shape} | {} | - | - | - |", why.join("; "));
        }
        if !mine.is_empty() && why.is_empty() {
            if other.is_some() && yours.is_none() {
                let _ = writeln!(short, "| {shape} | only ours | - | - | {} |", {
                    worst(mine.iter().filter_map(|(m, &a)| {
                        Some((m.clone(), rule(shape, m), a, exact(shape, m)?))
                    }))
                    .1
                });
            } else {
                let pairs = |keep: fn(&str) -> bool| {
                    mine.iter()
                        .filter(move |(m, _)| keep(m))
                        .filter_map(|(m, &a)| {
                            Some((m.clone(), rule(shape, m), a, versus(shape, m)?))
                        })
                        .collect::<Vec<_>>()
                };
                let same = worst(pairs(|m| TOPOLOGY.contains(&m)).into_iter()).1;
                let largest = |of: &dyn Fn(&str) -> Option<f64>| {
                    of("extent.2").filter(|x| *x > 0.0).unwrap_or(f64::NAN)
                };
                let (la, lb) = (
                    largest(&|m| mine.get(m).copied()),
                    largest(&|m| versus(shape, m)),
                );
                let ratio = worst(
                    pairs(|m| m == "extent.0" || m == "extent.1")
                        .into_iter()
                        .map(|(m, r, a, b)| (m, r, a / la, b / lb))
                        .filter(|p| p.2.is_finite() && p.3.is_finite()),
                )
                .1;
                let size = worst(pairs(|m| !TOPOLOGY.contains(&m)).into_iter()).1;
                let truth =
                    worst(mine.iter().filter_map(|(m, &a)| {
                        Some((m.clone(), rule(shape, m), a, exact(shape, m)?))
                    }))
                    .1;
                let _ = writeln!(short, "| {shape} | {same} | {ratio} | {size} | {truth} |");
            }
        } else if mine.is_empty() && why.is_empty() {
            let _ = writeln!(short, "| {shape} | only theirs | - | - | - |");
        }
        let names: BTreeSet<&String> = mine.keys().chain(yours.unwrap_or(&empty).keys()).collect();
        for m in names {
            let r = rule(shape, m);
            if r == Rule::Skip {
                continue;
            }
            let (a, b) = (mine.get(m).copied(), versus(shape, m));
            let (diff, verdict) = match (a, b) {
                (Some(a), Some(b)) => (
                    format!("{:.2} %", difference(r, a, b) * 100.0),
                    judge(r, a, b).map_or("listed", Verdict::text),
                ),
                _ => ("-".into(), if r == Rule::Listed { "listed" } else { "-" }),
            };
            let _ = writeln!(
                long,
                "| {shape} | {m} | {} | {} | {} | {diff} | {verdict} |",
                number(yours.and_then(|y| y.get(m)).copied()),
                number(a),
                number(exact(shape, m)),
            );
        }
    }
    short + &long
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut out, mut against, mut table) = (
        String::from("ours.json"),
        None,
        String::from("reference_compare.md"),
    );
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a file name"));
        match arg.as_str() {
            "--out" => out = value()?,
            "--against" => against = Some(value()?),
            "--report" => table = value()?,
            _ => return Err(format!("unknown option {arg}; see the top of the file").into()),
        }
    }
    // Read first: a wrong name should not cost a full run.
    let theirs: Option<Value> = match &against {
        Some(path) => Some(serde_json::from_str(&std::fs::read_to_string(path)?)?),
        None => None,
    };
    let mut ours = measure_ours();
    ours.insert(
        "_meta".into(),
        json!({"program": "foreplay-polyamour", "optimised": !cfg!(debug_assertions)}),
    );
    let ours = Value::from(ours);
    std::fs::write(&out, serde_json::to_string_pretty(&ours)?)?;
    let text = markdown(&ours, theirs.as_ref());
    std::fs::write(&table, &text)?;
    println!("{text}");
    eprintln!("wrote {out} and {table}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdicts_follow_the_limits() {
        for (a, b, want) in [
            (1.0, 1.005, Verdict::Match),
            (1.0, 1.05, Verdict::Close),
            (1.0, 2.0, Verdict::Differs),
            (0.0, 1e-8, Verdict::Match),
        ] {
            assert_eq!(judge(Rule::Ratio, a, b), Some(want), "{a} {b}");
        }
        assert_eq!(judge(Rule::Same, 100.0, 101.0), Some(Verdict::Differs));
        assert_eq!(judge(Rule::Listed, 1.0, 9.0), None);
    }

    #[test]
    fn a_reference_file_with_gaps_is_compared_not_refused() {
        let ours = json!({"a": {"area": 1.0, "extent": [1.0, 2.0, 4.0], "prims": 5},
                          "b": {"x": {"area": 2.0}}});
        let theirs = json!({"_meta": {"area": 3}, "a": {"area": 1.05, "extent": [2.0, 2.0, 4.0],
                            "prims": 9, "errors": ["text"], "volume": null},
                            "b": {"x": {"failed": "no such node"}}, "c": {"area": 1}});
        let md = markdown(&ours, Some(&theirs));
        assert!(
            md.contains("| a | area | 1.05000 | 1 | - | 4.76 % | close |"),
            "{md}"
        );
        assert!(md.contains("| a | - | DIFFERS (extent.0 50.0 %)"), "{md}");
        assert!(
            md.contains("| a | prims | 9 | 5 | - | 44.44 % | listed |"),
            "{md}"
        );
        assert!(md.contains("theirs failed: no such node"), "{md}");
        assert!(md.contains("| c | only theirs"), "{md}");
    }
}
