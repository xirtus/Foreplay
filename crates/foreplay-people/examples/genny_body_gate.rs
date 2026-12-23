// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The six-reference Genny body gate, recalculated from saved FPM dumps.
//!
//! `cargo run --release -p foreplay-people --example genny_body_gate -- \
//!      --root RUN_ROOT --out gate.json [--md gate.md]`
//!
//! `RUN_ROOT` must contain one directory per reference (`vicky`, `mandy`,
//! `nicole`, `jason`, `james`, `halloween`) with `source.fpm` (the aligned
//! reference) and `wrapped.fpm` (our wrapped body in the same frame), as
//! written by `body_wrap_metrics`.  Optional `metric-options.txt` supplies
//! `passes=`, `keep_head=`, `keep_hands=` and `face_from=`; the gate reports
//! them verbatim and does not infer a missing flag.
//!
//! Metrics:
//!  * silhouette IoU at a 2 mm common-origin raster, seven views
//!    (front, side, back + held-out 30/60/120/150 degrees about vertical);
//!  * exact vertex-to-triangle-surface distance both ways (mean, p95, max),
//!    symmetric mean and normalized surface similarity
//!    `100 * (1 - symmetric mean / stature)`;
//!  * PASS requires mean IoU >= 0.99 AND every view's IoU >= 0.99.
//!    Surface distance is reported separately and is not hidden by the IoU
//!    pass (a high IoU can still hide millimetres of surface error).
//!
//! The gate never reads the external reference meshes from a fixed path and
//! never invents missing data: a missing `source.fpm` / `wrapped.fpm` is an
//! error naming the exact expected file.
//!
//! `--self-test` runs a synthetic triangle/cube check without any reference
//! data.

use foreplay_people::body_fit::{read_fpm, FitMesh};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const NAMES: [&str; 6] = ["vicky", "mandy", "nicole", "jason", "james", "halloween"];
const VIEWS: [(&str, f32); 7] = [
    ("front", 0.0),
    ("side", 90.0),
    ("back", 180.0),
    ("30deg", 30.0),
    ("60deg", 60.0),
    ("120deg", 120.0),
    ("150deg", 150.0),
];
const IOU_TARGET: f64 = 0.99;
const RASTER_M: f64 = 0.002;

// --------------------------------------------------------------- geometry

#[inline]
fn sub64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn len2(a: [f64; 3]) -> f64 {
    dot64(a, a)
}

/// Squared distance from a point to a triangle (Ericson's closest-point
/// region test, exact).
fn point_tri_dist2(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub64(b, a);
    let ac = sub64(c, a);
    let ap = sub64(p, a);
    let d1 = dot64(ab, ap);
    let d2 = dot64(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return len2(ap);
    }
    let bp = sub64(p, b);
    let d3 = dot64(ab, bp);
    let d4 = dot64(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return len2(bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        return len2(sub64(p, q));
    }
    let cp = sub64(p, c);
    let d5 = dot64(ab, cp);
    let d6 = dot64(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return len2(cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        return len2(sub64(p, q));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub64(c, b);
        let q = [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w];
        return len2(sub64(p, q));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    len2(sub64(p, q))
}

#[derive(Clone, Copy)]
struct Node {
    bb: [f64; 6],
    left: u32,
    right: u32,
    first: u32,
    count: u32,
}
const NONE: u32 = u32::MAX;

/// A bounding-volume hierarchy over one mesh's triangles for exact
/// nearest-surface queries (median split by centroid, leaf <= 8).
struct Bvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
}

fn node_box(nodes: &[Node], i: u32) -> [f64; 6] {
    nodes[i as usize].bb
}

fn box_dist2(bb: &[f64; 6], p: [f64; 3]) -> f64 {
    let mut d = 0.0;
    for k in 0..3 {
        let lo = bb[k];
        let hi = bb[k + 3];
        if p[k] < lo {
            let t = lo - p[k];
            d += t * t;
        } else if p[k] > hi {
            let t = p[k] - hi;
            d += t * t;
        }
    }
    d
}

impl Bvh {
    fn new(mesh: &FitMesh) -> Self {
        let positions: Vec<[f64; 3]> = mesh
            .positions
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        let triangles: Vec<[u32; 3]> = mesh.triangles.clone();
        let mut b = Bvh {
            nodes: Vec::new(),
            order: (0..triangles.len() as u32).collect(),
            positions,
            triangles,
        };
        if !b.triangles.is_empty() {
            b.build(0, b.order.len());
        }
        b
    }

    fn build(&mut self, start: usize, end: usize) -> u32 {
        let mut bb = [f64::INFINITY; 6];
        for &ti in &self.order[start..end] {
            let t = self.triangles[ti as usize];
            for &vi in &t {
                let p = self.positions[vi as usize];
                for k in 0..3 {
                    bb[k] = bb[k].min(p[k]);
                    bb[k + 3] = bb[k + 3].max(p[k]);
                }
            }
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            bb,
            left: NONE,
            right: NONE,
            first: 0,
            count: 0,
        });
        let n = end - start;
        if n <= 8 {
            self.nodes[id as usize] = Node {
                bb,
                left: NONE,
                right: NONE,
                first: start as u32,
                count: n as u32,
            };
            return id;
        }
        // Split at the median triangle centroid along the widest bbox axis.
        let axis = (0..3).max_by(|&a, &b| {
            (bb[a + 3] - bb[a])
                .partial_cmp(&(bb[b + 3] - bb[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        }).unwrap();
        let centroid = |ti: u32, pos: &[[f64; 3]], tris: &[[u32; 3]]| -> f64 {
            let t = tris[ti as usize];
            (pos[t[0] as usize][axis] + pos[t[1] as usize][axis] + pos[t[2] as usize][axis]) / 3.0
        };
        let mid = start + n / 2;
        // select_nth_unstable_by needs the centroid at the exact position.
        self.order[start..end].select_nth_unstable_by(mid - start, |&ia, &ib| {
            centroid(ia, &self.positions, &self.triangles)
                .partial_cmp(&centroid(ib, &self.positions, &self.triangles))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let left = self.build(start, mid);
        let right = self.build(mid, end);
        self.nodes[id as usize].left = left;
        self.nodes[id as usize].right = right;
        id
    }

    /// Squared distance from `p` to the nearest triangle surface.
    fn nearest_d2(&self, p: [f64; 3]) -> f64 {
        if self.nodes.is_empty() {
            return f64::INFINITY;
        }
        let mut best = f64::INFINITY;
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let n = self.nodes[ni as usize];
            if box_dist2(&n.bb, p) >= best {
                continue;
            }
            if n.count > 0 {
                for k in 0..n.count {
                    let ti = self.order[(n.first + k) as usize] as usize;
                    let t = self.triangles[ti];
                    let d = point_tri_dist2(
                        p,
                        self.positions[t[0] as usize],
                        self.positions[t[1] as usize],
                        self.positions[t[2] as usize],
                    );
                    if d < best {
                        best = d;
                    }
                }
            } else {
                let l = n.left;
                let r = n.right;
                let dl = box_dist2(&node_box(&self.nodes, l), p);
                let dr = box_dist2(&node_box(&self.nodes, r), p);
                // Visit the nearer child first so `best` tightens quickly.
                if dl < dr {
                    if dr < best {
                        stack.push(r);
                    }
                    if dl < best {
                        stack.push(l);
                    }
                } else {
                    if dl < best {
                        stack.push(l);
                    }
                    if dr < best {
                        stack.push(r);
                    }
                }
            }
        }
        best
    }

    fn nearest_m(&self, p: [f32; 3]) -> f64 {
        self.nearest_d2([p[0] as f64, p[1] as f64, p[2] as f64]).sqrt()
    }
}

// ------------------------------------------------------------------ raster

fn rasterize(
    mesh: &FitMesh,
    angle_deg: f32,
    origin: [f64; 2],
    res: f64,
    w: usize,
    h: usize,
    y_max: Option<f64>,
) -> Vec<u8> {
    let mut mask = vec![0u8; w * h];
    let (sin, cos) = (angle_deg as f64).to_radians().sin_cos();
    let project = |p: [f32; 3]| [p[0] as f64 * cos + p[2] as f64 * sin, p[1] as f64];
    for t in &mesh.triangles {
        let a = project(mesh.positions[t[0] as usize]);
        let b = project(mesh.positions[t[1] as usize]);
        let c = project(mesh.positions[t[2] as usize]);
        let den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if den.abs() < 1e-24 {
            continue;
        }
        let minx = a[0].min(b[0]).min(c[0]);
        let maxx = a[0].max(b[0]).max(c[0]);
        let miny = a[1].min(b[1]).min(c[1]);
        let maxy = a[1].max(b[1]).max(c[1]);
        let fx0 = ((minx - origin[0]) / res - 0.5).ceil();
        let fx1 = ((maxx - origin[0]) / res - 0.5).floor();
        let fy0 = ((miny - origin[1]) / res - 0.5).ceil();
        let fy1 = ((maxy - origin[1]) / res - 0.5).floor();
        if fx1 < 0.0 || fy1 < 0.0 || fx0 >= w as f64 || fy0 >= h as f64 {
            continue;
        }
        let i0 = fx0.max(0.0) as usize;
        let i1 = (fx1.min(w as f64 - 1.0)).max(-1.0) as isize;
        let j0 = fy0.max(0.0) as usize;
        let j1 = (fy1.min(h as f64 - 1.0)).max(-1.0) as isize;
        if i1 < i0 as isize || j1 < j0 as isize {
            continue;
        }
        for j in j0..=(j1 as usize) {
            let py = origin[1] + (j as f64 + 0.5) * res;
            if let Some(ym) = y_max {
                if py > ym {
                    continue;
                }
            }
            for i in i0..=(i1 as usize) {
                let px = origin[0] + (i as f64 + 0.5) * res;
                let l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den;
                let l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den;
                let l3 = 1.0 - l1 - l2;
                if l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9 {
                    mask[j * w + i] = 1;
                }
            }
        }
    }
    mask
}

fn view_bbox(refm: &FitMesh, our: &FitMesh, angle_deg: f32) -> [f64; 4] {
    let (sin, cos) = (angle_deg as f64).to_radians().sin_cos();
    let mut bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for m in [refm, our] {
        for p in &m.positions {
            let u = p[0] as f64 * cos + p[2] as f64 * sin;
            let v = p[1] as f64;
            bb[0] = bb[0].min(u);
            bb[1] = bb[1].min(v);
            bb[2] = bb[2].max(u);
            bb[3] = bb[3].max(v);
        }
    }
    bb
}

fn iou(refm: &FitMesh, our: &FitMesh, angle_deg: f32, res: f64, y_max: Option<f64>) -> f64 {
    let bb = view_bbox(refm, our, angle_deg);
    // Pad by one pixel on every side so both meshes always share a grid.
    let origin = [bb[0] - res, bb[1] - res];
    let w = ((bb[2] - bb[0]) / res).ceil() as usize + 3;
    let h = ((bb[3] - bb[1]) / res).ceil() as usize + 3;
    let a = rasterize(refm, angle_deg, origin, res, w, h, y_max);
    let b = rasterize(our, angle_deg, origin, res, w, h, y_max);
    let mut inter = 0u64;
    let mut uni = 0u64;
    for (x, y) in a.iter().zip(&b) {
        inter += (x & y) as u64;
        uni += (x | y) as u64;
    }
    if uni == 0 {
        0.0
    } else {
        inter as f64 / uni as f64
    }
}

// -------------------------------------------------------------- statistics

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn p95_sorted(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = (((s.len() as f64 - 1.0) * 0.95).round()) as usize;
    s[idx]
}

fn dist_stats(v: &[f64]) -> (f64, f64, f64) {
    (mean(v), p95_sorted(v), v.iter().cloned().fold(0.0, f64::max))
}

// ------------------------------------------------------------------- main

fn read_options(dir: &Path) -> std::collections::HashMap<String, String> {
    let mut m = std::collections::HashMap::new();
    if let Ok(s) = std::fs::read_to_string(dir.join("metric-options.txt")) {
        for line in s.lines() {
            if let Some((k, v)) = line.split_once('=') {
                m.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    m
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Case {
    name: String,
    keep_head: Option<bool>,
    keep_hands: Option<bool>,
    passes: Option<String>,
    face_from: Option<String>,
    iou: Vec<(String, f64)>,
    mean_iou: f64,
    min_iou: f64,
    body_cut_frac: Option<f64>,
    body_iou: Vec<(String, f64)>,
    body_mean_iou: f64,
    body_min_iou: f64,
    before_mean_iou: Option<f64>,
    before_min_iou: Option<f64>,
    before_our_mean: Option<f64>,
    before_ref_mean: Option<f64>,
    our_mean: f64,
    our_p95: f64,
    our_max: f64,
    ref_mean: f64,
    ref_p95: f64,
    ref_max: f64,
    sym_mean: f64,
    normalized: f64,
    stature_m: f64,
    pass: bool,
}

fn score(
    name: String,
    root: &Path,
    res: f64,
    body_cut_frac: Option<f64>,
) -> Result<Case, String> {
    let dir = root.join(&name);
    let src_path = dir.join("source.fpm");
    let our_path = dir.join("wrapped.fpm");
    for p in [&src_path, &our_path] {
        if !p.is_file() {
            return Err(format!(
                "missing input {}: expected `{}` and `{}` for `{}` (run body_wrap_metrics or \
                 pass --root / GENNY_WRAP_RUNS to a run directory; see docs/people/body-wrap-baseline.md)",
                p.display(),
                src_path.display(),
                our_path.display(),
                name
            ));
        }
    }
    let src = read_fpm(&std::fs::read(&src_path).map_err(|e| format!("{}: {e}", src_path.display()))?)
        .map_err(|e| format!("{}: {e:?}", src_path.display()))?;
    let ours = read_fpm(&std::fs::read(&our_path).map_err(|e| format!("{}: {e}", our_path.display()))?)
        .map_err(|e| format!("{}: {e:?}", our_path.display()))?;
    let opts = read_options(&dir);
    let mut ious = Vec::new();
    for (label, deg) in VIEWS {
        ious.push((label.to_string(), iou(&src, &ours, deg, res, None)));
    }
    let vals: Vec<f64> = ious.iter().map(|x| x.1).collect();
    let mean_iou = mean(&vals);
    let min_iou = vals.iter().cloned().fold(1.0f64, f64::min);

    // Exact surface distances both ways.
    let bvh_src = Bvh::new(&src);
    let bvh_ours = Bvh::new(&ours);
    // Optional unwrapped dump (same fit before any wrap) = the "before"
    // numbers for the before/after table.
    let before: Option<(f64, f64, f64, f64)> = {
        let p = dir.join("unwrapped.fpm");
        if p.is_file() {
            let u = read_fpm(&std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?)
                .map_err(|e| format!("{}: {e:?}", p.display()))?;
            let mut v = Vec::new();
            for (_, deg) in VIEWS {
                v.push(iou(&src, &u, deg, res, None));
            }
            let bu = Bvh::new(&u);
            let ms: Vec<f64> = u
                .positions
                .iter()
                .map(|&q| bvh_src.nearest_m(q) * 1000.0)
                .collect();
            let rs: Vec<f64> = src
                .positions
                .iter()
                .map(|&q| bu.nearest_m(q) * 1000.0)
                .collect();
            Some((mean(&v), v.iter().cloned().fold(1.0f64, f64::min), mean(&ms), mean(&rs)))
        } else {
            None
        }
    };

    let mut a: Vec<f64> = ours
        .positions
        .iter()
        .map(|&p| bvh_src.nearest_m(p) * 1000.0)
        .collect();
    let mut b: Vec<f64> = src
        .positions
        .iter()
        .map(|&p| bvh_ours.nearest_m(p) * 1000.0)
        .collect();
    let (our_mean, our_p95, our_max) = dist_stats(&a);
    let (ref_mean, ref_p95, ref_max) = dist_stats(&b);
    let sym_mean = 0.5 * (our_mean + ref_mean);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &src.positions {
        lo = lo.min(p[1] as f64);
        hi = hi.max(p[1] as f64);
    }
    let stature_m = hi - lo;
    let normalized = 100.0 * (1.0 - sym_mean / (stature_m * 1000.0));
    a.clear();
    b.clear();

    // Supplementary body-only silhouette: everything below a cut fraction of
    // stature. The head/face is judged by the face gate (reference-face-fits)
    // and by keep_head; this is NOT the primary gate, it locates the gap.
    let mut body_iou = Vec::new();
    let mut body_mean_iou = 0.0;
    let mut body_min_iou = 0.0;
    if let Some(frac) = body_cut_frac {
        let y_max = lo + frac * stature_m;
        for (label, deg) in VIEWS {
            body_iou.push((label.to_string(), iou(&src, &ours, deg, res, Some(y_max))));
        }
        let bv: Vec<f64> = body_iou.iter().map(|x| x.1).collect();
        body_mean_iou = mean(&bv);
        body_min_iou = bv.iter().cloned().fold(1.0f64, f64::min);
    }

    let parse_bool = |v: Option<&String>| v.and_then(|s| match s.as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    });
    let pass = mean_iou >= IOU_TARGET && min_iou >= IOU_TARGET;
    Ok(Case {
        name,
        keep_head: parse_bool(opts.get("keep_head")),
        keep_hands: parse_bool(opts.get("keep_hands")),
        passes: opts.get("passes").cloned(),
        face_from: opts.get("face_from").cloned(),
        iou: ious,
        mean_iou,
        min_iou,
        body_cut_frac,
        body_iou,
        body_mean_iou,
        body_min_iou,
        before_mean_iou: before.map(|b| b.0),
        before_min_iou: before.map(|b| b.1),
        before_our_mean: before.map(|b| b.2),
        before_ref_mean: before.map(|b| b.3),
        our_mean,
        our_p95,
        our_max,
        ref_mean,
        ref_p95,
        ref_max,
        sym_mean,
        normalized,
        stature_m,
        pass,
    })
}

fn json_out(cases: &[Case], res: f64) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"schema\": \"genny.body-wrap-gate.v1\",");
    let _ = writeln!(s, "  \"raster_mm\": {:.3},", res * 1000.0);
    let _ = writeln!(s, "  \"iou_target\": {:.3},", IOU_TARGET);
    let _ = writeln!(s, "  \"views\": [\"front\", \"side\", \"back\", \"30deg\", \"60deg\", \"120deg\", \"150deg\"],");
    let _ = writeln!(s, "  \"cases\": [");
    for (ci, c) in cases.iter().enumerate() {
        let _ = writeln!(s, "    {{");
        let _ = writeln!(s, "      \"name\": {},", json_str(&c.name));
        let _ = writeln!(s, "      \"keep_head\": {},", c.keep_head.map(|v| v.to_string()).unwrap_or_else(|| "null".into()));
        let _ = writeln!(s, "      \"keep_hands\": {},", c.keep_hands.map(|v| v.to_string()).unwrap_or_else(|| "null".into()));
        let _ = writeln!(s, "      \"passes\": {},", c.passes.as_deref().map(json_str).unwrap_or_else(|| "null".into()));
        let _ = writeln!(s, "      \"face_from\": {},", c.face_from.as_deref().map(json_str).unwrap_or_else(|| "null".into()));
        let _ = writeln!(s, "      \"iou_by_view\": {{");
        for (vi, (label, v)) in c.iou.iter().enumerate() {
            let _ = writeln!(s, "        {}: {:.6}{}", json_str(label), v, if vi + 1 < c.iou.len() { "," } else { "" });
        }
        let _ = writeln!(s, "      }},");
        let _ = writeln!(s, "      \"mean_iou\": {:.6},", c.mean_iou);
        let _ = writeln!(s, "      \"min_iou\": {:.6},", c.min_iou);
        if let Some(frac) = c.body_cut_frac {
            let _ = writeln!(s, "      \"body_cut_frac\": {:.4},", frac);
            let _ = writeln!(s, "      \"body_iou_by_view\": {{");
            for (vi, (label, v)) in c.body_iou.iter().enumerate() {
                let _ = writeln!(s, "        {}: {:.6}{}", json_str(label), v, if vi + 1 < c.body_iou.len() { "," } else { "" });
            }
            let _ = writeln!(s, "      }},");
            let _ = writeln!(s, "      \"body_mean_iou\": {:.6},", c.body_mean_iou);
            let _ = writeln!(s, "      \"body_min_iou\": {:.6},", c.body_min_iou);
        }
        let _ = writeln!(s, "      \"our_to_ref_mm\": {{\"mean\": {:.4}, \"p95\": {:.4}, \"max\": {:.4}}},", c.our_mean, c.our_p95, c.our_max);
        let _ = writeln!(s, "      \"ref_to_our_mm\": {{\"mean\": {:.4}, \"p95\": {:.4}, \"max\": {:.4}}},", c.ref_mean, c.ref_p95, c.ref_max);
        if let (Some(bm), Some(bn)) = (c.before_mean_iou, c.before_min_iou) {
            let _ = writeln!(s, "      \"before_unwrapped\": {{\"mean_iou\": {:.6}, \"min_iou\": {:.6}, \"our_to_ref_mean_mm\": {:.4}, \"ref_to_our_mean_mm\": {:.4}}},", bm, bn, c.before_our_mean.unwrap_or(0.0), c.before_ref_mean.unwrap_or(0.0));
        }
        let _ = writeln!(s, "      \"symmetric_mean_mm\": {:.4},", c.sym_mean);
        let _ = writeln!(s, "      \"normalized_surface_similarity\": {:.4},", c.normalized);
        let _ = writeln!(s, "      \"stature_m\": {:.5},", c.stature_m);
        let _ = writeln!(s, "      \"iou_pass\": {}", c.pass);
        let _ = writeln!(s, "    }}{}", if ci + 1 < cases.len() { "," } else { "" });
    }
    let _ = writeln!(s, "  ],");
    let mean_iou = mean(&cases.iter().map(|c| c.mean_iou).collect::<Vec<_>>());
    let min_iou = cases.iter().map(|c| c.min_iou).fold(1.0f64, f64::min);
    let _ = writeln!(s, "  \"summary\": {{\"cases\": {}, \"pass\": {}, \"mean_iou\": {:.6}, \"min_iou\": {:.6}}}", cases.len(), cases.iter().all(|c| c.pass), mean_iou, min_iou);
    let _ = writeln!(s, "}}");
    s
}

fn markdown_out(cases: &[Case], _res: f64) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "| ref | passes | keep_head | keep_hands | front | side | back | 30° | 60° | 120° | 150° | mean IoU | min IoU | IoU gate |");
    let _ = writeln!(s, "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");
    for c in cases {
        let v = |i: usize| c.iou.get(i).map(|x| x.1).unwrap_or(0.0);
        let _ = writeln!(
            s,
            "| {} | {} | {} | {} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | **{:.5}** | **{:.5}** | {} |",
            c.name,
            c.passes.as_deref().unwrap_or("?"),
            c.keep_head.map(|x| x.to_string()).unwrap_or_else(|| "?".into()),
            c.keep_hands.map(|x| x.to_string()).unwrap_or_else(|| "?".into()),
            v(0), v(1), v(2), v(3), v(4), v(5), v(6),
            c.mean_iou, c.min_iou,
            if c.pass { "PASS" } else { "FAIL" }
        );
    }
    let _ = writeln!(s);
    let _ = writeln!(s, "2 mm common-origin raster; view order from `body_wrap_metrics`'s standard orthographic projections. `keep_head=?` means the old `metric-options.txt` did not record it.");
    let _ = writeln!(s);
    if cases.iter().any(|c| c.before_mean_iou.is_some()) {
        let _ = writeln!(s, "Before (unwrapped fit) → after (dense wrap), same gate inputs:");
        let _ = writeln!(s);
        let _ = writeln!(s, "| ref | unwrapped mean / min IoU | wrapped mean / min IoU | our→ref mean mm before → after | ref→ours mean mm before → after |");
        let _ = writeln!(s, "|---|---:|---:|---:|---:|");
        for c in cases {
            if let Some(bm) = c.before_mean_iou {
                let _ = writeln!(s, "| {} | {:.5} / {:.5} | {:.5} / {:.5} | {:.2} → {:.2} | {:.2} → {:.2} |",
                    c.name, bm, c.before_min_iou.unwrap_or(0.0), c.mean_iou, c.min_iou,
                    c.before_our_mean.unwrap_or(0.0), c.our_mean, c.before_ref_mean.unwrap_or(0.0), c.ref_mean);
            }
        }
        let _ = writeln!(s);
    }
    if cases.iter().any(|c| c.body_cut_frac.is_some()) {
        let _ = writeln!(s, "Supplementary body-only silhouette (everything below {:.2} x stature; the head/face is judged separately and `keep_head` intentionally keeps our own skull dome):", cases.iter().find_map(|c| c.body_cut_frac).unwrap_or(0.0));
        let _ = writeln!(s);
        let _ = writeln!(s, "| ref | body mean IoU | body min IoU |");
        let _ = writeln!(s, "|---|---:|---:|");
        for c in cases {
            if c.body_cut_frac.is_some() {
                let _ = writeln!(s, "| {} | {:.5} | {:.5} |", c.name, c.body_mean_iou, c.body_min_iou);
            }
        }
        let _ = writeln!(s);
    }
    let _ = writeln!(s, "| ref | our→ref mean / p95 / max (mm) | ref→ours mean / p95 / max (mm) | symmetric mean (mm) | normalized similarity | stature m |");
    let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|");
    for c in cases {
        let _ = writeln!(
            s,
            "| {} | {:.3} / {:.3} / {:.3} | {:.3} / {:.3} / {:.3} | {:.3} | {:.3} % | {:.4} |",
            c.name, c.our_mean, c.our_p95, c.our_max, c.ref_mean, c.ref_p95, c.ref_max, c.sym_mean, c.normalized, c.stature_m
        );
    }
    s
}

fn raster_selftest() {
    // A unit square split into two triangles; the same square shifted by
    // half its width overlaps in exactly one half of the union.
    let sq = |dx: f32| FitMesh {
        positions: vec![
            [dx, 0.0, 0.0],
            [dx + 1.0, 0.0, 0.0],
            [dx + 1.0, 1.0, 0.0],
            [dx, 1.0, 0.0],
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
    };
    let a = sq(0.0);
    let b = sq(0.0);
    assert!((iou(&a, &b, 0.0, 0.01, None) - 1.0).abs() < 1e-12, "identical silhouettes must have IoU 1");
    let c = sq(0.5);
    let v = iou(&a, &c, 0.0, 0.01, None);
    // intersection 0.5, union 1.5 -> IoU 1/3
    assert!((v - 1.0 / 3.0).abs() < 0.02, "half-overlapping squares IoU {v}");
    // Point-to-triangle exact distance.
    let d = point_tri_dist2([0.25, 0.25, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    assert!((d.sqrt() - 1.0).abs() < 1e-12, "distance to plane {d}");
    let d2 = point_tri_dist2([2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    assert!((d2.sqrt() - 1.0).abs() < 1e-12, "distance to vertex {d2}");
    // BVH agrees with brute force on a small grid.
    let grid = FitMesh {
        positions: vec![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
        ],
        triangles: vec![[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7]],
    };
    let bvh = Bvh::new(&grid);
    for p in [[0.3, 0.3, 0.3], [-1.0, 0.5, 0.5], [2.0, 2.0, 2.0], [0.5, 0.5, -0.25]] {
        let mut brute = f64::INFINITY;
        for t in &grid.triangles {
            let d = point_tri_dist2(
                [p[0] as f64, p[1] as f64, p[2] as f64],
                grid.positions[t[0] as usize].map(|x| x as f64),
                grid.positions[t[1] as usize].map(|x| x as f64),
                grid.positions[t[2] as usize].map(|x| x as f64),
            );
            brute = brute.min(d);
        }
        let got = bvh.nearest_d2([p[0] as f64, p[1] as f64, p[2] as f64]);
        assert!((got - brute).abs() < 1e-9, "BVH {got} vs brute {brute}");
    }
    // More than 8 triangles forces internal BVH nodes (a flat 5 x 5 sheet).
    let mut sheet_positions = Vec::new();
    for y in 0..5 {
        for x in 0..5 {
            sheet_positions.push([x as f32 * 0.5, 0.1 * y as f32, (x * 7 + y) as f32 * 0.01]);
        }
    }
    let mut sheet = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            let a = y * 5 + x;
            sheet.push([a, a + 1, a + 6]);
            sheet.push([a, a + 6, a + 5]);
        }
    }
    let mesh = FitMesh { positions: sheet_positions, triangles: sheet };
    let bvh = Bvh::new(&mesh);
    for p in [[0.2, 0.2, 0.4], [-1.0, 0.5, 0.2], [3.0, 3.0, 3.0], [0.7, 0.05, -0.5]] {
        let mut brute = f64::INFINITY;
        for t in &mesh.triangles {
            let d = point_tri_dist2(
                [p[0] as f64, p[1] as f64, p[2] as f64],
                mesh.positions[t[0] as usize].map(|x| x as f64),
                mesh.positions[t[1] as usize].map(|x| x as f64),
                mesh.positions[t[2] as usize].map(|x| x as f64),
            );
            brute = brute.min(d);
        }
        let got = bvh.nearest_d2([p[0] as f64, p[1] as f64, p[2] as f64]);
        assert!((got - brute).abs() < 1e-9, "BVH with internal nodes {got} vs brute {brute}");
    }
    eprintln!("genny_body_gate self-test: OK");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg_val = |flag: &str| -> Option<String> {
        args.iter().position(|x| x == flag).and_then(|i| args.get(i + 1).cloned())
    };
    if args.iter().any(|x| x == "--self-test") {
        raster_selftest();
        return;
    }
    let res = arg_val("--res-mm")
        .and_then(|v| v.parse::<f64>().ok())
        .map(|v| v / 1000.0)
        .unwrap_or(RASTER_M);
    let body_cut_frac = arg_val("--body-cut-frac").and_then(|v| v.parse::<f64>().ok());
    let root = arg_val("--root")
        .or_else(|| std::env::var("GENNY_WRAP_RUNS").ok())
        .map(PathBuf::from);
    let Some(root) = root else {
        eprintln!("genny_body_gate: no run root given");
        eprintln!("  usage: genny_body_gate --root RUN_ROOT [--out gate.json] [--md gate.md]");
        eprintln!("  RUN_ROOT must contain vicky/ mandy/ nicole/ jason/ james/ halloween/ with");
        eprintln!("  source.fpm + wrapped.fpm (written by body_wrap_metrics).");
        exit(2);
    };
    let names: Vec<String> = arg_val("--names")
        .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
        .unwrap_or_else(|| NAMES.iter().map(|s| s.to_string()).collect());
    let mut cases = Vec::new();
    for name in names {
        match score(name.clone(), &root, res, body_cut_frac) {
            Ok(c) => cases.push(c),
            Err(e) => {
                eprintln!("genny_body_gate: {e}");
                exit(2);
            }
        }
    }
    let all_pass = cases.iter().all(|c| c.pass);
    let worst = cases.iter().min_by(|a, b| a.min_iou.partial_cmp(&b.min_iou).unwrap()).unwrap();
    println!();
    print!("{}", markdown_out(&cases, res));
    println!();
    for c in &cases {
        println!(
            "{}: mean {:.5} min {:.5} iou_pass={} surface_sym_mm={:.3} norm={:.3}%",
            c.name, c.mean_iou, c.min_iou, c.pass, c.sym_mean, c.normalized
        );
    }
    println!(
        "GATE {} (6 cases; min of per-view min IoU {:.5} on {})",
        if all_pass { "PASS" } else { "FAIL" }, worst.min_iou, worst.name
    );
    if let Some(out) = arg_val("--out") {
        std::fs::write(&out, json_out(&cases, res)).unwrap_or_else(|e| {
            eprintln!("genny_body_gate: write {out}: {e}");
            exit(2)
        });
        println!("wrote {out}");
    }
    if let Some(md) = arg_val("--md") {
        std::fs::write(&md, markdown_out(&cases, res)).unwrap_or_else(|e| {
            eprintln!("genny_body_gate: write {md}: {e}");
            exit(2)
        });
        println!("wrote {md}");
    }
    if !all_pass {
        exit(1);
    }
}

use std::process::exit;
