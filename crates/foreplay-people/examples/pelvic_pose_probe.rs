// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pose/skinning coupling diagnostic for the external pelvic layer.
//!
//! Runs the real built `Person` mesh: wraps presets when a matching `.fpwrap`
//! is present (or given with `--wrap DIR`), poses through the public
//! `Person::pose`, and measures how the generated layer rides the host skin.
//! No GPU, no screenshot: numbers only.
//!
//! `cargo run --release -p foreplay-people --example pelvic_pose_probe [-- [--wrap DIR] NAME...]`

use foreplay_people::body_fit::BodyPreset;
use foreplay_people::body_wrap::read_wrap;
use foreplay_people::pelvic::PelvicAnatomy;
use foreplay_people::{Motion, Person, PoseSpec};

type V3 = [f32; 3];

const NX: usize = 121;
const NY: usize = 161;
const GRID: usize = NX * NY;

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
fn unit(a: V3) -> V3 {
    let l = len(a).max(1e-30);
    mul(a, 1.0 / l)
}
/// Orthonormal [edge, across, normal] frame of a triangle, None if degenerate.
fn frame(e1: V3, e2: V3) -> Option<[V3; 3]> {
    if len(e1) < 1e-12 {
        return None;
    }
    let e1 = unit(e1);
    let n = cross(e1, e2);
    if len(n) < 1e-12 {
        return None;
    }
    let n = unit(n);
    Some([e1, cross(n, e1), n])
}
#[inline]
fn bary_point(skin: &[V3], t: [u32; 3], b: [f32; 3]) -> V3 {
    [
        skin[t[0] as usize][0] * b[0] + skin[t[1] as usize][0] * b[1] + skin[t[2] as usize][0] * b[2],
        skin[t[0] as usize][1] * b[0] + skin[t[1] as usize][1] * b[1] + skin[t[2] as usize][1] * b[2],
        skin[t[0] as usize][2] * b[0] + skin[t[1] as usize][2] * b[1] + skin[t[2] as usize][2] * b[2],
    ]
}

fn pct(v: &mut [f32], p: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f32 * p).round() as usize]
}
fn summary(v: &mut [f32]) -> (f32, f32, f32) {
    (pct(v, 0.5), pct(v, 0.95), v.iter().cloned().fold(f32::MIN, f32::max))
}

/// Outer grid rim (the flush border) and the introitus boundary loop.
fn loops(p: &PelvicAnatomy) -> (Vec<usize>, Vec<usize>) {
    let mut outer = Vec::new();
    for j in 0..NY {
        for i in 0..NX {
            if i == 0 || i == NX - 1 || j == 0 || j == NY - 1 {
                outer.push(j * NX + i);
            }
        }
    }
    let mut edge_use: std::collections::HashMap<(u32, u32), u32> = Default::default();
    for t in &p.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *edge_use.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
        }
    }
    let mut inner = std::collections::BTreeSet::new();
    let outer_set: std::collections::BTreeSet<u32> = outer.iter().map(|&v| v as u32).collect();
    for (&(a, b), &n) in &edge_use {
        if n != 1 {
            continue;
        }
        if outer_set.contains(&a) && outer_set.contains(&b) {
            continue;
        }
        inner.insert(a as usize);
        inner.insert(b as usize);
    }
    (outer, inner.into_iter().collect())
}

fn loop_area(pts: &[V3]) -> f32 {
    let n = pts.len() as f32;
    let c = pts.iter().fold([0.0f32; 3], |a, p| add3(a, mul(*p, 1.0 / n)));
    let mut area = 0.0f32;
    for i in 0..pts.len() {
        let a = sub(pts[i], c);
        let b = sub(pts[(i + 1) % pts.len()], c);
        area += 0.5 * len(cross(a, b));
    }
    area
}

struct Pose {
    name: &'static str,
    spec: PoseSpec,
}

fn poses() -> Vec<Pose> {
    let mut v = vec![Pose {
        name: "rest",
        spec: PoseSpec::rest(),
    }];
    let mut p = PoseSpec::rest();
    p.rotate_sym("femur", [1.0, 0.0, 0.0], -45.0);
    v.push(Pose {
        name: "hip_flex45",
        spec: p,
    });
    let mut p = PoseSpec::rest();
    p.rotate_sym("femur", [1.0, 0.0, 0.0], -90.0);
    v.push(Pose {
        name: "hip_flex90",
        spec: p,
    });
    let mut p = PoseSpec::rest();
    p.rotate_sym("femur", [0.0, 0.0, 1.0], 30.0);
    v.push(Pose {
        name: "hip_abd30",
        spec: p,
    });
    let mut p = PoseSpec::rest();
    p.rotate("lumbar_1", [0.0, 1.0, 0.0], 30.0);
    v.push(Pose {
        name: "spine_twist30",
        spec: p,
    });
    let mut p = PoseSpec::rest();
    p.rotate("lumbar_1", [1.0, 0.0, 0.0], 25.0);
    v.push(Pose {
        name: "spine_lean25",
        spec: p,
    });
    let mut p = PoseSpec::rest();
    p.rotate_sym("femur", [1.0, 0.0, 0.0], -45.0);
    p.rotate_sym("femur", [0.0, 0.0, 1.0], 25.0);
    p.rotate("lumbar_1", [0.0, 1.0, 0.0], 25.0);
    p.rotate("lumbar_1", [1.0, 0.0, 0.0], 15.0);
    v.push(Pose {
        name: "combined",
        spec: p,
    });
    let mut p = PoseSpec::rest();
    p.rotate_sym("femur", [1.0, 0.0, 0.0], -90.0);
    p.rotate_sym("tibia", [1.0, 0.0, 0.0], 90.0);
    p.rotate("lumbar_1", [1.0, 0.0, 0.0], 10.0);
    v.push(Pose {
        name: "squat90",
        spec: p,
    });
    v
}

struct Metrics {
    rim_off: Vec<f32>,
    grid_off: Vec<f32>,
    stretch: Vec<f32>,
    area_ratio: Vec<f32>,
    inv: usize,
    ntri: usize,
    host_inv: usize,
    host_tri: usize,
    host_area: Vec<f32>,
    open_span: f32,
    open_area: f32,
}

fn measure(
    p: &Person,
    skin: &[V3],
    grid: bool,
    inner: &[usize],
    host_rest: &[V3],
    mats: &[foreplay_anatomy::pose::Affine],
) -> Metrics {
    let (posed, _n) = p.pelvic.place(skin);
    measure_posed(p, &posed, skin, grid, inner, host_rest, mats)
}

fn measure_posed(
    p: &Person,
    posed: &[V3],
    skin: &[V3],
    grid: bool,
    inner: &[usize],
    host_rest: &[V3],
    mats: &[foreplay_anatomy::pose::Affine],
) -> Metrics {
    let tris = p.triangles();
    let rest = &p.pelvic.rest_positions;
    let mut rim_off = Vec::new();
    let mut grid_off = Vec::new();
    if grid {
        for i in 0..GRID {
            let (t, bary, _l) = p.pelvic.host_bind(i);
            let a = bary_point(skin, tris[t as usize], bary);
            let d = len(sub(posed[i], a));
            grid_off.push(d * 1000.0);
            let (ii, jj) = (i % NX, i / NX);
            if ii == 0 || ii == NX - 1 || jj == 0 || jj == NY - 1 {
                rim_off.push(d * 1000.0);
            }
        }
    }
    let mut stretch = Vec::new();
    let mut area_ratio = Vec::new();
    let mut inv = 0usize;
    let mut host_set = std::collections::BTreeSet::new();
    for t in &p.pelvic.triangles {
        let (ti, bi, _li) = p.pelvic.host_bind(t[0] as usize);
        host_set.insert(ti);
        let ht = tris[ti as usize];
        let e1r = sub(host_rest[ht[1] as usize], host_rest[ht[0] as usize]);
        let e2r = sub(host_rest[ht[2] as usize], host_rest[ht[0] as usize]);
        let nr = cross(e1r, e2r);
        let e1p = sub(skin[ht[1] as usize], skin[ht[0] as usize]);
        let e2p = sub(skin[ht[2] as usize], skin[ht[0] as usize]);
        let np = cross(e1p, e2p);
        let lr = len(nr).max(1e-20);
        let lp = len(np).max(1e-20);
        let (mut um, mut vm) = ([0.0f32; 3], [0.0f32; 3]);
        // only valid when grid vertices exist for this triangle
        if t.iter().all(|&i| (i as usize) < GRID) {
            for k in 0..3 {
                let a = t[k] as usize;
                let b = t[(k + 1) % 3] as usize;
                let (lr2, lp2) = (
                    len(sub(rest[b], rest[a])),
                    len(sub(posed[b], posed[a])),
                );
                if lr2 > 1e-9 {
                    stretch.push(lp2 / lr2);
                    um = add3(um, mul(sub(rest[b], rest[a]), 1.0 / lr2));
                    vm = add3(vm, mul(sub(posed[b], posed[a]), 1.0 / lp2));
                }
            }
            let ar = 0.5 * len(cross(sub(rest[t[1] as usize], rest[t[0] as usize]), sub(rest[t[2] as usize], rest[t[0] as usize])));
            let ap = 0.5 * len(cross(sub(posed[t[1] as usize], posed[t[0] as usize]), sub(posed[t[2] as usize], posed[t[0] as usize])));
            if ar > 1e-12 {
                area_ratio.push(ap / ar);
            }
            // inverted relative to the host triangle's own rest normal carried
            // through the host's deformation (positive dot = same side).
            let rest_n = cross(
                sub(rest[t[1] as usize], rest[t[0] as usize]),
                sub(rest[t[2] as usize], rest[t[0] as usize]),
            );
            let posed_n = cross(
                sub(posed[t[1] as usize], posed[t[0] as usize]),
                sub(posed[t[2] as usize], posed[t[0] as usize]),
            );
            // Inverted relative to the host triangle's rotation: rotate the
            // rest layer normal by the host frame's rest->pose rotation.
            // (At rest this is |n|^2, so a steep collar sliver can no longer
            // flip the old sign product through 1e-5 m floating error.)
            let _ = (um, vm, lr, lp);
            let fr = frame(e1r, e2r);
            let fp = frame(e1p, e2p);
            if let (Some(fr), Some(fp)) = (fr, fp) {
                let c0 = dot(fr[0], rest_n);
                let c1 = dot(fr[1], rest_n);
                let c2 = dot(fr[2], rest_n);
                let expected = [
                    fp[0][0] * c0 + fp[1][0] * c1 + fp[2][0] * c2,
                    fp[0][1] * c0 + fp[1][1] * c1 + fp[2][1] * c2,
                    fp[0][2] * c0 + fp[1][2] * c1 + fp[2][2] * c2,
                ];
                if dot(posed_n, expected) < 0.0 {
                    inv += 1;
                }
            }
        }
    }
    let mut host_inv = 0usize;
    let mut host_area = Vec::new();
    for &ti in &host_set {
        let t = tris[ti as usize];
        let r1 = sub(host_rest[t[1] as usize], host_rest[t[0] as usize]);
        let r2 = sub(host_rest[t[2] as usize], host_rest[t[0] as usize]);
        let p1 = sub(skin[t[1] as usize], skin[t[0] as usize]);
        let p2 = sub(skin[t[2] as usize], skin[t[0] as usize]);
        let nr = cross(r1, r2);
        let np = cross(p1, p2);
        if len(nr) > 1e-14 {
            host_area.push(len(np) / len(nr));
        }
        // Dominant bone rotation at the first vertex carried rest normal.
        let v0 = t[0] as usize;
        let mut bk = 0;
        for k in 1..4 {
            if p.body.weights[v0][k] > p.body.weights[v0][bk] {
                bk = k;
            }
        }
        let m = &mats[p.body.bones[v0][bk] as usize];
        let rn = [
            m[0][0] * nr[0] + m[0][1] * nr[1] + m[0][2] * nr[2],
            m[1][0] * nr[0] + m[1][1] * nr[1] + m[1][2] * nr[2],
            m[2][0] * nr[0] + m[2][1] * nr[1] + m[2][2] * nr[2],
        ];
        if dot(np, rn) < 0.0 {
            host_inv += 1;
        }
    }
    // host triangle inversion is filled by the caller using bone rotations.
    let mut pts: Vec<V3> = inner.iter().map(|&i| posed[i]).collect();
    let open_area = loop_area(&pts);
    let mut span = 0.0f32;
    for i in 0..pts.len() {
        for j in i + 1..pts.len() {
            span = span.max(len(sub(pts[i], pts[j])));
        }
    }
    let _ = &mut pts;
    Metrics {
        rim_off,
        grid_off,
        stretch,
        area_ratio,
        inv,
        ntri: p.pelvic.triangles.len(),
        host_inv,
        host_tri: host_set.len(),
        host_area,
        open_span: span,
        open_area,
    }
}

fn print_metrics(tag: &str, m: &mut Metrics) {
    let (rp50, rp95, rmax) = summary(&mut m.rim_off);
    let (gp50, gp95, gmax) = summary(&mut m.grid_off);
    let (sp50, sp95, smax) = summary(&mut m.stretch);
    let smin = m.stretch.iter().cloned().fold(f32::MAX, f32::min);
    let (ap50, ap95, amax) = summary(&mut m.area_ratio);
    let amin = m.area_ratio.iter().cloned().fold(f32::MAX, f32::min);
    let (hp50, hp95, hmax) = summary(&mut m.host_area);
    let hmin = m.host_area.iter().cloned().fold(f32::MAX, f32::min);
    println!(
        "{tag:<16} rim mm p50 {rp50:6.3} p95 {rp95:6.3} max {rmax:6.3} | grid mm p50 {gp50:6.3} p95 {gp95:6.3} max {gmax:6.3} | \
         edge stretch min {smin:5.3} p50 {sp50:5.3} p95 {sp95:5.3} max {smax:5.3} | area min {amin:5.3} p50 {ap50:5.3} p95 {ap95:5.3} max {amax:5.3} | \
         layer inv {}/{} | host area {:.3}/{:.3}/{:.3}/{:.3} host_inv {}/{} | open span x{:.3} area x{:.3}",
        m.inv, m.ntri, hmin, hp50, hp95, hmax, m.host_inv, m.host_tri, m.open_span, m.open_area
    );
}

fn area_ratio(p: &Person, rest: &[V3], skin: &[V3], t: &[u32; 3]) -> f32 {
    let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
    let ar = 0.5 * len(cross(sub(rest[b], rest[a]), sub(rest[c], rest[a])));
    let ap = 0.5 * len(cross(sub(skin[b], skin[a]), sub(skin[c], skin[a])));
    if ar > 1e-14 { ap / ar } else { f32::NAN }
}

fn worst_triangles(p: &Person, rest: &[V3], skin: &[V3], pose: &str, top: usize) {
    let rest_l = &p.pelvic.rest_positions;
    let posed = p.pelvic.place(skin).0;
    let mut ratio: Vec<(f32, usize)> = p
        .pelvic
        .triangles
        .iter()
        .enumerate()
        .filter(|(_, t)| t.iter().all(|&i| (i as usize) < GRID))
        .map(|(ti, t)| (area_ratio(p, rest_l, &posed, t), ti))
        .collect();
    ratio.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let names = p.anatomy.bone_names();
    println!("  [{pose}] worst area-ratio triangles:");
    for &(r, ti) in ratio.iter().take(top) {
        let t = p.pelvic.triangles[ti];
        let c = rest_l[t[0] as usize];
        let (h_tri, _, _) = p.pelvic.host_bind(t[0] as usize);
        let ht = p.triangles()[h_tri as usize];
        let mut w = std::collections::BTreeMap::<String, f32>::new();
        for &hv in ht.iter() {
            let hv = hv as usize;
            for k in 0..4 {
                if p.body.weights[hv][k] > 0.0 {
                    let b = p.body.bones[hv][k] as usize;
                    let n = foreplay_anatomy::soa::fixed_name_str(&names[b])
                        .unwrap_or("?")
                        .to_string();
                    *w.entry(n).or_default() += p.body.weights[hv][k] / 3.0;
                }
            }
        }
        let w: Vec<String> = w
            .into_iter()
            .filter(|(_, v)| *v > 0.02)
            .map(|(k, v)| format!("{k}:{v:.2}"))
            .collect();
        println!(
            "    tri {ti:>5} rest_xy ({:6.1},{:6.1})mm z {:.3} ratio {:.2} host {h_tri} [{}]",
            c[0] * 1000.0, c[1] * 1000.0, c[2], r, w.join(" ")
        );
        // edge lengths of the worst triangle posed vs rest
        for k in 0..3 {
            let a = t[k] as usize;
            let b = t[(k + 1) % 3] as usize;
            eprintln!(
                "      edge {} rest {:.2}mm posed {:.2}mm",
                k,
                len(sub(rest_l[b], rest_l[a])) * 1000.0,
                len(sub(posed[b], posed[a])) * 1000.0
            );
        }
    }
}

fn adjacency(p: &Person) -> Vec<Vec<usize>> {
    let n = p.body.rest_positions.len();
    let mut adj = vec![Vec::new(); n];
    for t in &p.body.triangles {
        for k in 0..3 {
            let a = t[k] as usize;
            let b = t[(k + 1) % 3] as usize;
            if !adj[a].contains(&b) {
                adj[a].push(b);
            }
            if !adj[b].contains(&a) {
                adj[b].push(a);
            }
        }
    }
    adj
}

fn bind_vertex_set(p: &Person) -> std::collections::BTreeSet<usize> {
    let mut s = std::collections::BTreeSet::new();
    for i in 0..p.pelvic.vertex_count() {
        let (ht, _, _) = p.pelvic.host_bind(i);
        for &v in &p.triangles()[ht as usize] {
            s.insert(v as usize);
        }
    }
    s
}

/// Rewrite the four-bone weights of one host vertex to `t` toward sacrum
/// (1 = pelvis only) and (1-t) toward its old blend.
fn blend_to_sacrum(p: &mut Person, v: usize, t: f32, sacrum: usize) {
    let mut w: Vec<(usize, f32)> = (0..4)
        .filter(|&k| p.body.weights[v][k] > 0.0)
        .map(|k| (p.body.bones[v][k] as usize, p.body.weights[v][k] * (1.0 - t)))
        .collect();
    if let Some(e) = w.iter_mut().find(|e| e.0 == sacrum) {
        e.1 += t;
    } else {
        w.push((sacrum, t));
    }
    w.retain(|e| e.1 > 1e-5);
    w.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    w.truncate(4);
    let s: f32 = w.iter().map(|e| e.1).sum();
    let mut bones = [0u32; 4];
    let mut weights = [0.0f32; 4];
    for (k, (b, ww)) in w.into_iter().enumerate() {
        bones[k] = b as u32;
        weights[k] = ww / s;
    }
    p.body.bones[v] = bones;
    p.body.weights[v] = weights;
}

fn apply_weight_scheme(p: &mut Person, scheme: &str) -> bool {
    let sacrum = match foreplay_anatomy::pose::bone_index(&p.anatomy, "sacrum") {
        Some(i) => i,
        None => return false,
    };
    let bind = bind_vertex_set(p);
    let adj = adjacency(p);
    let n = p.body.rest_positions.len();
    match scheme {
        "sacrum_bind" => {
            for &v in &bind {
                blend_to_sacrum(p, v, 1.0, sacrum);
            }
        }
        "sacrum_bind_r1" | "sacrum_bind_r2" | "sacrum_bind_r3" | "feather_a" | "feather_b" | "feather_c" | "feather_wide" => {
            let (rings, ring_t): (usize, &[f32]) = match scheme {
                "sacrum_bind_r1" => (1, &[1.0, 0.5]),
                "sacrum_bind_r2" => (2, &[1.0, 0.5, 0.3333]),
                "sacrum_bind_r3" => (3, &[1.0, 0.5, 0.3333, 0.25]),
                "feather_a" => (3, &[1.0, 0.25, 0.10, 0.04]),
                "feather_b" => (3, &[1.0, 0.33, 0.15, 0.06]),
                "feather_wide" => (7, &[1.0, 0.75, 0.5, 0.32, 0.2, 0.11, 0.05, 0.02]),
                _ => (2, &[1.0, 0.20, 0.08]),
            };
            let mut dist = vec![usize::MAX; n];
            let mut q: std::collections::VecDeque<usize> = Default::default();
            for &v in &bind {
                dist[v] = 0;
                q.push_back(v);
            }
            while let Some(v) = q.pop_front() {
                if dist[v] >= rings {
                    continue;
                }
                for &u in &adj[v] {
                    if dist[u] == usize::MAX {
                        dist[u] = dist[v] + 1;
                        q.push_back(u);
                    }
                }
            }
            for v in 0..n {
                if dist[v] <= rings {
                    let t = ring_t[dist[v].min(ring_t.len() - 1)];
                    blend_to_sacrum(p, v, t, sacrum);
                }
            }
            if scheme == "feather_wide" {
                let (mut xmin, mut xmax, mut ymin, mut ymax) = (f32::MAX, -f32::MAX, f32::MAX, -f32::MAX);
                for v in 0..n {
                    if dist[v] <= rings {
                        let q = p.body.rest_positions[v];
                        xmin = xmin.min(q[0]);
                        xmax = xmax.max(q[0]);
                        ymin = ymin.min(q[1]);
                        ymax = ymax.max(q[1]);
                    }
                }
                let mut bxmin = f32::MAX;
                let mut bxmax = -f32::MAX;
                let mut bymin = f32::MAX;
                let mut bymax = -f32::MAX;
                for &v in &bind {
                    let q = p.body.rest_positions[v];
                    bxmin = bxmin.min(q[0]);
                    bxmax = bxmax.max(q[0]);
                    bymin = bymin.min(q[1]);
                    bymax = bymax.max(q[1]);
                }
                println!(
                    "LAB feather_wide extent: ringed {} verts x {:.1}..{:.1} y {:.1}..{:.1} mm (bind x {:.1}..{:.1} y {:.1}..{:.1})",
                    (0..n).filter(|&v| dist[v] <= rings).count(),
                    xmin * 1000.0, xmax * 1000.0, ymin * 1000.0, ymax * 1000.0,
                    bxmin * 1000.0, bxmax * 1000.0, bymin * 1000.0, bymax * 1000.0
                );
            }
        }
        "smooth1_bind" | "smooth3_bind" => {
            let iters = if scheme == "smooth1_bind" { 1 } else { 3 };
            // Laplacian smooth weights within the bind set + 2 rings only.
            let mut dist = vec![usize::MAX; n];
            let mut q: std::collections::VecDeque<usize> = Default::default();
            for &v in &bind {
                dist[v] = 0;
                q.push_back(v);
            }
            while let Some(v) = q.pop_front() {
                if dist[v] >= 2 {
                    continue;
                }
                for &u in &adj[v] {
                    if dist[u] == usize::MAX {
                        dist[u] = dist[v] + 1;
                        q.push_back(u);
                    }
                }
            }
            let mut cur: Vec<Vec<(usize, f32)>> = (0..n)
                .map(|v| {
                    (0..4)
                        .filter(|&k| p.body.weights[v][k] > 0.0)
                        .map(|k| (p.body.bones[v][k] as usize, p.body.weights[v][k]))
                        .collect()
                })
                .collect();
            for _ in 0..iters {
                let mut next = cur.clone();
                for v in 0..n {
                    if dist[v] == usize::MAX || adj[v].is_empty() {
                        continue;
                    }
                    let mut m: Vec<(usize, f32)> = Vec::new();
                    let mut add = |b: usize, w: f32| {
                        if let Some(e) = m.iter_mut().find(|e| e.0 == b) {
                            e.1 += w;
                        } else {
                            m.push((b, w));
                        }
                    };
                    for &u in &adj[v] {
                        for &(b, w) in &cur[u] {
                            add(b, w / adj[v].len() as f32);
                        }
                    }
                    for &(b, w) in &cur[v] {
                        add(b, 0.5 * w);
                    }
                    for e in m.iter_mut() {
                        e.1 *= 0.5;
                    }
                    m.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    m.truncate(4);
                    let s: f32 = m.iter().map(|e| e.1).sum();
                    for e in m.iter_mut() {
                        e.1 /= s;
                    }
                    next[v] = m;
                }
                cur = next;
            }
            for v in 0..n {
                if dist[v] == usize::MAX {
                    continue;
                }
                let mut bones = [0u32; 4];
                let mut weights = [0.0f32; 4];
                for (k, &(b, w)) in cur[v].iter().take(4).enumerate() {
                    bones[k] = b as u32;
                    weights[k] = w;
                }
                p.body.bones[v] = bones;
                p.body.weights[v] = weights;
            }
        }
        "cap_femur_bind" | "cap_femur_allpelvis" => {
            let names = p.anatomy.bone_names().clone();
            let all = scheme == "cap_femur_allpelvis";
            let mut femur = vec![0.0f32; n];
            for v in 0..n {
                if !all && !bind.contains(&v) {
                    continue;
                }
                for k in 0..4 {
                    if foreplay_anatomy::soa::fixed_name_str(&names[p.body.bones[v][k] as usize])
                        .is_some_and(|s| s.starts_with("femur"))
                    {
                        femur[v] += p.body.weights[v][k];
                    }
                }
            }
            for v in 0..n {
                if femur[v] > 0.05 {
                    blend_to_sacrum(p, v, (femur[v] - 0.05) / femur[v].max(1e-6), sacrum);
                }
            }
        }
        "radius_15" | "radius_20" | "radius_25" | "radius_30" | "radius_35" => {
            let r: f32 = scheme[7..].parse::<f32>().unwrap() * 0.001;
            // Centre of the introitus: the mean of the 58 throat-ring verts.
            let (mut cx, mut cy) = (0.0f32, 0.0f32);
            let gr = &p.pelvic.rest_positions;
            // The throat ring is the open boundary (not the outer grid rim).
            let (_, inner) = {
                let mut edge_use: std::collections::HashMap<(u32, u32), u32> = Default::default();
                for t in &p.pelvic.triangles {
                    for k in 0..3 {
                        let (a, b) = (t[k], t[(k + 1) % 3]);
                        *edge_use.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
                    }
                }
                let mut s = std::collections::BTreeSet::new();
                for (&(a, b), &n) in &edge_use {
                    if n == 1 {
                        let border = |v: u32| {
                            let v = v as usize;
                            v < GRID && {
                                let (i, j) = (v % NX, v / NX);
                                i == 0 || i == NX - 1 || j == 0 || j == NY - 1
                            }
                        };
                        if !border(a) && !border(b) {
                            s.insert(a as usize);
                            s.insert(b as usize);
                        }
                    }
                }
                (Vec::<usize>::new(), s.into_iter().collect::<Vec<usize>>())
            };
            for &i in &inner {
                cx += gr[i][0];
                cy += gr[i][1];
            }
            cx /= inner.len() as f32;
            cy /= inner.len() as f32;
            let mut locked: std::collections::BTreeSet<usize> = Default::default();
            for t in &p.pelvic.triangles {
                let (q0, q1, q2) = (
                    gr[t[0] as usize],
                    gr[t[1] as usize],
                    gr[t[2] as usize],
                );
                let mx = (q0[0] + q1[0] + q2[0]) / 3.0 - cx;
                let my = (q0[1] + q1[1] + q2[1]) / 3.0 - cy;
                if (mx * mx + my * my).sqrt() > r {
                    continue;
                }
                for &lv in t {
                    let (ht, _, _) = p.pelvic.host_bind(lv as usize);
                    for &v in &p.triangles()[ht as usize] {
                        locked.insert(v as usize);
                    }
                }
            }
            for v in locked {
                blend_to_sacrum(p, v, 1.0, sacrum);
            }
        }
        _ => return false,
    }
    true
}

/// Alternative placement: skin each layer vertex with the barycentric blend
/// of its host triangle's own four-bone weights (no per-triangle frame).
fn layer_lbs_pose(p: &Person, mats: &[foreplay_anatomy::pose::Affine]) -> Vec<V3> {
    let tris = p.triangles();
    (0..p.pelvic.vertex_count())
        .map(|i| {
            let (ht, bary, _) = p.pelvic.host_bind(i);
            let t = tris[ht as usize];
            let rest = p.pelvic.rest_positions[i];
            let mut acc = [0.0f32; 3];
            for k in 0..3 {
                let hv = t[k] as usize;
                for s in 0..4 {
                    let w = bary[k] * p.body.weights[hv][s];
                    if w > 0.0 {
                        let q = foreplay_anatomy::pose::affine_point(
                            &mats[p.body.bones[hv][s] as usize],
                            rest,
                        );
                        for a in 0..3 {
                            acc[a] += q[a] * w;
                        }
                    }
                }
            }
            acc
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut wrap_dir = std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/people/presets"
    ));
    let mut preset_dir = wrap_dir.clone();
    let mut lab = false;
    if args.len() >= 2 && args[0] == "--wrap" {
        wrap_dir = std::path::PathBuf::from(args.remove(1));
        args.remove(0);
    }
    if !args.is_empty() && args[0] == "--lab" {
        lab = true;
        args.remove(0);
    }
    if args.len() >= 2 && args[0] == "--presets" {
        preset_dir = std::path::PathBuf::from(args.remove(1));
        args.remove(0);
    }
    if args.is_empty() {
        args = ["vicky", "mandy", "nicole", "halloween"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    }
    for name in args {
        let preset_path = preset_dir.join(format!("{name}.fpbody"));
        let mut preset = BodyPreset::load(&preset_path)?;
        let default_wrap = preset_path.with_extension("fpwrap");
        let wrap_path = if default_wrap.exists() {
            default_wrap
        } else {
            wrap_dir.join(format!("{name}.fpwrap"))
        };
        let mut wrapped = false;
        if wrap_path.exists() {
            if let Ok(bytes) = std::fs::read(&wrap_path) {
                match read_wrap(&bytes) {
                    Ok(w) => {
                        preset.wrap = Some(std::sync::Arc::new(w));
                        wrapped = true;
                    }
                    Err(e) => eprintln!("{name}: bad wrap {}: {e:?}", wrap_path.display()),
                }
            }
        }
        let person = preset.person(1)?;
        let mut plain = preset.clone();
        plain.wrap = None;
        let unwrapped = plain.person(1)?;
        let rest = person.rest_skin();
        if person.pelvic.vertex_count() < GRID {
            println!("\n=== {name} wrap={wrapped} male/other layer ({} verts) - female grid probe skipped",
                person.pelvic.vertex_count());
            continue;
        }
        let (outer, inner) = loops(&person.pelvic);
        println!(
            "\n=== {name} wrap={} verts={} pelvic={} tris={} opening_loop={} outer={}",
            wrapped,
            rest.len(),
            person.pelvic.vertex_count(),
            person.pelvic.triangle_count(),
            inner.len(),
            outer.len()
        );
        // How far did the wrap move the skin the layer is anchored to?
        let mut moved = Vec::new();
        for i in 0..GRID {
            let a = person.pelvic.anchor_vertex(i) as usize;
            moved.push(len(sub(rest[a], unwrapped.rest_skin()[a])) * 1000.0);
        }
        let (m50, m95, mmax) = summary(&mut moved);
        println!("wrap anchor shift on grid: p50 {m50:.2} p95 {m95:.2} max {mmax:.3} mm");
        // Which host skin vertices the layer rides, and how much femur weight
        // they carry at rest. A vulva riding a 40%-femur skin is the bug.
        let names_b = person.anatomy.bone_names();
        let bone_is_femur = |b: usize| {
            foreplay_anatomy::soa::fixed_name_str(&names_b[b]).is_some_and(|n| n.starts_with("femur"))
        };
        let bind_verts = bind_vertex_set(&person);
        let femur_of = |v: usize| -> f32 {
            (0..4)
                .filter(|&k| bone_is_femur(person.body.bones[v][k] as usize))
                .map(|k| person.body.weights[v][k])
                .sum()
        };
        let mut fw: Vec<f32> = bind_verts.iter().map(|&v| femur_of(v)).collect();
        let (f50, f95, fmax) = summary(&mut fw);
        let fpos = fw.iter().filter(|w| **w > 0.05).count();
        let f20 = fw.iter().filter(|w| **w > 0.2).count();
        let (mut bx0, mut bx1, mut by0, mut by1, mut bz0, mut bz1) =
            (f32::MAX, f32::MIN, f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &v in &bind_verts {
            let q = person.body.rest_positions[v];
            bx0 = bx0.min(q[0]); bx1 = bx1.max(q[0]);
            by0 = by0.min(q[1]); by1 = by1.max(q[1]);
            bz0 = bz0.min(q[2]); bz1 = bz1.max(q[2]);
        }
        println!(
            "layer host verts {} (of {} body verts, {:.2}%); bbox x {:.1}..{:.1} y {:.1}..{:.1} z {:.1}..{:.1} mm; femur weight p50 {f50:.3} p95 {f95:.3} max {fmax:.3}; >0.05: {fpos}; >0.2: {f20}",
            bind_verts.len(), person.body.rest_positions.len(),
            100.0 * bind_verts.len() as f32 / person.body.rest_positions.len() as f32,
            bx0 * 1000.0, bx1 * 1000.0, by0 * 1000.0, by1 * 1000.0, bz0 * 1000.0, bz1 * 1000.0
        );
        let pose_specs = poses();
        if lab {
            // No host reweight: just give the layer its own barycentric
            // host-weight LBS (the "weight the separate layer like the skin
            // it sits on" approach).
            for pose in &pose_specs {
                if pose.name != "hip_flex45" && pose.name != "hip_abd30" && pose.name != "combined" {
                    continue;
                }
                let skin = person.pose(&pose.spec)?;
                let mats = person.bone_matrices(&pose.spec)?;
                let posed = layer_lbs_pose(&person, &mats);
                let mut m = measure_posed(&person, &posed, &skin, false, &inner, &rest, &mats);
                println!(
                    "LAB layer_bary_lbs      | {:<12} stretch p95 {:.2} max {:.2} area max {:.1} inv {} span {:.1}mm",
                    pose.name,
                    pct(&mut m.stretch, 0.95),
                    m.stretch.iter().cloned().fold(0.0, f32::max),
                    m.area_ratio.iter().cloned().fold(0.0, f32::max),
                    m.inv,
                    m.open_span * 1000.0
                );
            }
            let schemes = [
                "feather_wide",
                "feather_a",
                "feather_b",
                "feather_c",
                "radius_15",
                "radius_20",
                "radius_25",
                "radius_30",
                "radius_35",
                "sacrum_bind",
                "sacrum_bind_r1",
                "sacrum_bind_r2",
                "sacrum_bind_r3",
                "smooth1_bind",
                "smooth3_bind",
                "cap_femur_bind",
                "cap_femur_allpelvis",
            ];
            for scheme in schemes {
                let mut q = person.clone();
                if !apply_weight_scheme(&mut q, scheme) {
                    continue;
                }
                let mut line = format!("LAB {scheme:<20}");
                // Host skin triangle stretch just around the re-weighted
                // shield boundary, under the worst pose (hip_flex45).
                let bset = bind_vertex_set(&q);
                let skin0 = q.pose(&pose_specs[1].spec)?;
                let mut har: Vec<f32> = q
                    .body
                    .triangles
                    .iter()
                    .filter(|t| t.iter().any(|v| bset.contains(&(*v as usize))))
                    .map(|t| {
                        let a = &q.body.rest_positions;
                        let (a0, b0, c0) = (a[t[0] as usize], a[t[1] as usize], a[t[2] as usize]);
                        let (a1, b1, c1) = (skin0[t[0] as usize], skin0[t[1] as usize], skin0[t[2] as usize]);
                        let r = len(cross(sub(b0, a0), sub(c0, a0)));
                        let s = len(cross(sub(b1, a1), sub(c1, a1)));
                        if r > 1e-14 { s / r } else { 1.0 }
                    })
                    .collect();
                let hmin = har.iter().cloned().fold(f32::MAX, f32::min);
                let hmax = har.iter().cloned().fold(0.0, f32::max);
                let (h50, h95, _) = summary(&mut har);
                line.push_str(&format!(
                    " | hostnbr area min {hmin:.2} p50 {h50:.2} p95 {h95:.2} max {hmax:.2}"
                ));
                for pose in &pose_specs {
                    if pose.name != "hip_flex45" && pose.name != "hip_abd30" && pose.name != "combined" {
                        continue;
                    }
                    let skin = q.pose(&pose.spec)?;
                    let mats = q.bone_matrices(&pose.spec)?;
                    let mut m = measure(&q, &skin, false, &inner, &rest, &mats);
                    // normalisation from the unwrapped rest span/area is not
                    // needed for the lab table; report raw span (mm).
                    line.push_str(&format!(
                        " | {:<12} stretch p95 {:.2} max {:.2} area max {:.1} inv {} span {:.1}mm",
                        pose.name,
                        pct(&mut m.stretch, 0.95),
                        m.stretch.iter().cloned().fold(0.0, f32::max),
                        m.area_ratio.iter().cloned().fold(0.0, f32::max),
                        m.inv,
                        m.open_span * 1000.0
                    ));
                }
                println!("{line}");
            }
            continue;
        }
        let mut rest_span = 0.0f32;
        let mut rest_area = 0.0f32;
        for pose in &pose_specs {
            let skin = match pose.spec == PoseSpec::rest() {
                true => rest.clone(),
                false => person.pose(&pose.spec)?,
            };
            let mats = person.bone_matrices(&pose.spec)?;
            let mut m = measure(&person, &skin, true, &inner, &rest, &mats);
            if pose.name == "rest" {
                rest_span = m.open_span;
                rest_area = m.open_area;
                println!(
                    "rest introitus opening: span {:.2} mm area {:.1} mm2",
                    rest_span * 1000.0,
                    rest_area * 1e6
                );
            }
            if pose.name == "hip_flex45" || pose.name == "hip_abd30" {
                worst_triangles(&person, &rest, &skin, pose.name, 8);
            }
            m.open_span /= rest_span;
            m.open_area /= rest_area;
            print_metrics(pose.name, &mut m);
        }
        // Walk / Run (the lead's gate audit found area collapse there).
        for (motion, mname) in [(Motion::Walk, "walk"), (Motion::Run, "run")] {
            for k in 0..8 {
                let t = motion.period() * k as f32 / 8.0;
                let spec = motion.pose(&person.anatomy, t);
                let skin = person.pose(&spec)?;
                let mats = person.bone_matrices(&spec)?;
                let mut m = measure(&person, &skin, true, &inner, &rest, &mats);
                let tag = format!("{mname}{k}");
                m.open_span /= rest_span;
                m.open_area /= rest_area;
                print_metrics(&tag, &mut m);
            }
        }
    }
    Ok(())
}
