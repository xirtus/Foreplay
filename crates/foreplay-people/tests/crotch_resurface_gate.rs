// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Gate for the crotch resurfacing pass (docs/people/crotch-resurfacing-pass-1.md).
//!
//! Measures the three corrected-frame landmarks against the resurfaced body,
//! closed-manifold preservation, crotch-zone self-intersections (none before,
//! none after), rest-pose sanity and front/side silhouette IoU before/after.

use foreplay_people::{Person, PersonRecipe, PoseSpec};
use std::collections::HashMap;

type V = [f32; 3];
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V, s: f32) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V) -> f32 {
    dot(a, a).sqrt()
}

fn ray_hit(o: V, d: V, a: V, b: V, c: V) -> Option<f32> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let tv = sub(o, a);
    let u = dot(tv, p) * inv;
    if u < 0.0 || u > 1.0 {
        return None;
    }
    let q = cross(tv, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    if t > 1e-6 {
        Some(t)
    } else {
        None
    }
}

fn closest_on_tri(p: V, a: V, b: V, c: V) -> V {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add(a, mul(ab, v));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add(a, mul(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, mul(sub(c, b), w));
    }
    let den = 1.0 / (va + vb + vc);
    let v = vb * den;
    let w = vc * den;
    add(a, add(mul(ab, v), mul(ac, w)))
}

fn seg_tri(p0: V, p1: V, a: V, b: V, c: V) -> bool {
    let d = sub(p1, p0);
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(d, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-14 {
        return false;
    }
    let inv = 1.0 / det;
    let s = sub(p0, a);
    let u = dot(s, h) * inv;
    if u < 1e-6 || u > 1.0 - 1e-6 {
        return false;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 1e-6 || u + v > 1.0 - 1e-6 {
        return false;
    }
    let t = dot(e2, q) * inv;
    t > 1e-7 && t < 1.0 - 1e-7
}

fn tris_cross(t1: &[u32; 3], t2: &[u32; 3], p: &[V]) -> bool {
    for k in 0..3 {
        if t1[k] == t2[0] || t1[k] == t2[1] || t1[k] == t2[2] {
            return false;
        }
    }
    let a = p[t1[0] as usize];
    let b = p[t1[1] as usize];
    let c = p[t1[2] as usize];
    let d = p[t2[0] as usize];
    let e = p[t2[1] as usize];
    let f = p[t2[2] as usize];
    let n1 = cross(sub(b, a), sub(c, a));
    let s = [dot(n1, sub(d, a)), dot(n1, sub(e, a)), dot(n1, sub(f, a))];
    if (s[0] > 1e-12 && s[1] > 1e-12 && s[2] > 1e-12)
        || (s[0] < -1e-12 && s[1] < -1e-12 && s[2] < -1e-12)
    {
        return false;
    }
    let n2 = cross(sub(e, d), sub(f, d));
    let r = [dot(n2, sub(a, d)), dot(n2, sub(b, d)), dot(n2, sub(c, d))];
    if (r[0] > 1e-12 && r[1] > 1e-12 && r[2] > 1e-12)
        || (r[0] < -1e-12 && r[1] < -1e-12 && r[2] < -1e-12)
    {
        return false;
    }
    for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)] {
        if seg_tri(d, e, x, y, z) || seg_tri(e, f, x, y, z) || seg_tri(f, d, x, y, z) {
            return true;
        }
    }
    for (x, y, z) in [(d, e, f), (e, f, d), (f, d, e)] {
        if seg_tri(a, b, x, y, z) || seg_tri(b, c, x, y, z) || seg_tri(c, a, x, y, z) {
            return true;
        }
    }
    false
}

fn self_intersections(p: &[V], tris: &[[u32; 3]]) -> usize {
    let mut sel: Vec<usize> = Vec::new();
    for (i, t) in tris.iter().enumerate() {
        let a = p[t[0] as usize];
        let b = p[t[1] as usize];
        let c = p[t[2] as usize];
        let cx = (a[0] + b[0] + c[0]) / 3.0;
        let cy = (a[1] + b[1] + c[1]) / 3.0;
        let cz = (a[2] + b[2] + c[2]) / 3.0;
        if cx.abs() < 0.075 && cy > 0.70 && cy < 0.92 && cz > -0.06 && cz < 0.11 {
            sel.push(i);
        }
    }
    let mut n = 0;
    for ii in 0..sel.len() {
        for jj in ii + 1..sel.len() {
            let ta = tris[sel[ii]];
            let tb = tris[sel[jj]];
            if ta.iter().any(|u| tb.contains(u)) {
                continue;
            }
            let mut lo1 = [f32::MAX; 3];
            let mut hi1 = [f32::MIN; 3];
            for &u in &ta {
                for k in 0..3 {
                    lo1[k] = lo1[k].min(p[u as usize][k]);
                    hi1[k] = hi1[k].max(p[u as usize][k]);
                }
            }
            let (mut lo2, mut hi2) = ([f32::MAX; 3], [f32::MIN; 3]);
            for &u in &tb {
                for k in 0..3 {
                    lo2[k] = lo2[k].min(p[u as usize][k]);
                    hi2[k] = hi2[k].max(p[u as usize][k]);
                }
            }
            if (0..3).any(|k| hi1[k] < lo2[k] || hi2[k] < lo1[k]) {
                continue;
            }
            if tris_cross(&ta, &tb, p) {
                n += 1;
            }
        }
    }
    n
}

fn inside(q: V, skin: &[V], tris: &[[u32; 3]]) -> bool {
    let mut n = 0;
    for t in tris {
        if ray_hit(
            q,
            [0.37, 0.59, 0.71],
            skin[t[0] as usize],
            skin[t[1] as usize],
            skin[t[2] as usize],
        )
        .is_some()
        {
            n += 1;
        }
    }
    n % 2 == 1
}

/// Silhouette bitmask of a 2D projection (axis pair), 2 mm cells.
fn silhouette(
    skin: &[V],
    tris: &[[u32; 3]],
    a: usize,
    b: usize,
) -> (usize, usize, usize, Vec<bool>) {
    let (x0, y0, x1, y1) = (-0.16f32, 0.70f32, 0.16f32, 0.92f32);
    let cell = 0.002f32;
    let nx = ((x1 - x0) / cell) as usize;
    let ny = ((y1 - y0) / cell) as usize;
    let mut mask = vec![false; nx * ny];
    for t in tris {
        let p0 = skin[t[0] as usize];
        let p1 = skin[t[1] as usize];
        let p2 = skin[t[2] as usize];
        let (p0, p1, p2) = ([p0[a], p0[b]], [p1[a], p1[b]], [p2[a], p2[b]]);
        let minx = p0[0].min(p1[0]).min(p2[0]);
        let maxx = p0[0].max(p1[0]).max(p2[0]);
        let miny = p0[1].min(p1[1]).min(p2[1]);
        let maxy = p0[1].max(p1[1]).max(p2[1]);
        if maxx < x0 || minx > x1 || maxy < y0 || miny > y1 {
            continue;
        }
        let i0 = (((minx - x0) / cell).floor() as isize).max(0) as usize;
        let i1 = (((maxx - x0) / cell).ceil() as isize).min(nx as isize) as usize;
        let j0 = (((miny - y0) / cell).floor() as isize).max(0) as usize;
        let j1 = (((maxy - y0) / cell).ceil() as isize).min(ny as isize) as usize;
        let d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if d.abs() < 1e-16 {
            continue;
        }
        for j in j0..j1 {
            let cy = y0 + (j as f32 + 0.5) * cell;
            for i in i0..i1 {
                let cx = x0 + (i as f32 + 0.5) * cell;
                let l1 = ((p1[1] - p2[1]) * (cx - p2[0]) + (p2[0] - p1[0]) * (cy - p2[1])) / d;
                let l2 = ((p2[1] - p0[1]) * (cx - p2[0]) + (p0[0] - p2[0]) * (cy - p2[1])) / d;
                let l3 = 1.0 - l1 - l2;
                if l1 >= 0.0 && l2 >= 0.0 && l3 >= 0.0 {
                    mask[j * nx + i] = true;
                }
            }
        }
    }
    (nx, ny, 0, mask)
}

fn iou(a: &(usize, usize, usize, Vec<bool>), b: &(usize, usize, usize, Vec<bool>)) -> f32 {
    let mut inter = 0usize;
    let mut union = 0usize;
    for (x, y) in a.3.iter().zip(&b.3) {
        if *x && *y {
            inter += 1;
        }
        if *x || *y {
            union += 1;
        }
    }
    inter as f32 / union as f32
}

#[test]
fn crotch_resurface_puts_the_three_landmarks_on_the_body_surface() {
    let mut p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let before = p.rest_skin();
    let tris = p.triangles().to_vec();
    let pose_before = p.pose(&PoseSpec::rest()).unwrap();
    let moved = p.resurface_crotch();
    let after = p.rest_skin();
    assert!(moved >= 8, "only {moved} vertices moved");
    assert_ne!(before, after, "crotch resurface did nothing");

    let h = p.rest_height();
    let [y_pub, z_pubis] = p.pelvic.pubic_landmark();
    let t = foreplay_people::crotch::targets(y_pub, z_pubis, h);
    eprintln!("targets {t:?} h {h} pubic {y_pub} {z_pubis}");
    // expected woman-12 numbers (visual-review addendum 3, corrected frame)
    assert!((t[0].0 - 0.065).abs() < 1e-4 && (t[0].1 - 0.8362).abs() < 2e-4);
    assert!((t[1].0 - 0.030).abs() < 1e-4 && (t[1].1 - 0.8453).abs() < 2e-4);
    assert!((t[2].0 + 0.006).abs() < 1e-4 && (t[2].1 - 0.8544).abs() < 2e-4);

    let names = ["fourchette", "perineal body", "anus core"];
    let mut dmax = 0.0f32;
    for (name, (z, y)) in names.iter().zip(t.iter()) {
        let q = [0.0f32, *y, *z];
        let mut d = f32::MAX;
        for tr in &tris {
            let a = after[tr[0] as usize];
            let b = after[tr[1] as usize];
            let c = after[tr[2] as usize];
            d = d.min(len(sub(q, closest_on_tri(q, a, b, c))));
        }
        eprintln!(
            "{name:13} target ({:.4}, {:.4}) nearest body surface {:.2} mm",
            y,
            z,
            d * 1000.0
        );
        dmax = dmax.max(d);
        assert!(
            d < 0.0025,
            "{name}: target is {:.2} mm from the body surface",
            d * 1000.0
        );
    }
    assert!(dmax < 0.0025);
    // The fourchette came out of the solid.
    let four = [0.0f32, t[0].1, t[0].0];
    assert!(
        !inside(four, &after, &tris),
        "fourchette still inside the body solid"
    );

    // Closed manifold: every undirected edge is used exactly twice, in
    // opposite directions; no degenerate triangles.
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    let mut und: HashMap<(u32, u32), i32> = HashMap::new();
    for tr in &tris {
        for k in 0..3 {
            let a = tr[k];
            let b = tr[(k + 1) % 3];
            *edges.entry((a, b)).or_insert(0) += 1;
            let key = if a < b { (a, b) } else { (b, a) };
            *und.entry(key).or_insert(0) += 1;
        }
    }
    assert_eq!(
        edges.values().filter(|&&v| v != 1).count(),
        0,
        "orientation broken"
    );
    assert_eq!(
        und.values().filter(|&&v| v != 2).count(),
        0,
        "not a closed manifold"
    );
    let mut tiny = 0;
    for tr in &tris {
        let a = after[tr[0] as usize];
        let b = after[tr[1] as usize];
        let c = after[tr[2] as usize];
        if 0.5 * len(cross(sub(b, a), sub(c, a))) < 1e-8 {
            tiny += 1;
        }
    }
    assert_eq!(tiny, 0, "degenerate triangles after resurface");

    // No self-intersections in the crotch zone (same test before and after).
    assert_eq!(self_intersections(&before, &tris), 0, "baseline crossings");
    assert_eq!(
        self_intersections(&after, &tris),
        0,
        "crossings after resurface"
    );

    // Front (x,y) and side (z,y) silhouettes unchanged.
    let front0 = silhouette(&before, &tris, 0, 1);
    let front1 = silhouette(&after, &tris, 0, 1);
    let side0 = silhouette(&before, &tris, 2, 1);
    let side1 = silhouette(&after, &tris, 2, 1);
    let iou_front = iou(&front0, &front1);
    let iou_side = iou(&side0, &side1);
    eprintln!("silhouette IoU front {iou_front:.5} side {iou_side:.5}");
    {
        let mut n = 0;
        for j in 0..front0.1 {
            for i in 0..front0.0 {
                let a = front0.3[j * front0.0 + i];
                let b = front1.3[j * front1.0 + i];
                if a != b {
                    if n < 10 {
                        eprintln!(
                            "  front diff cell x={:.3} y={:.3} before={a} after={b}",
                            -0.16 + (i as f32 + 0.5) * 0.002,
                            0.70 + (j as f32 + 0.5) * 0.002
                        );
                    }
                    n += 1;
                }
            }
        }
        eprintln!("front diff cells {n}");
    }
    assert!(iou_front > 0.998, "front silhouette changed {iou_front}");
    assert!(iou_side > 0.9999, "side silhouette changed {iou_side}");

    // The rest pose still skins the whole body (it is not exactly the rest
    // mesh: Genny re-fits the skeleton) and only moves where the skin moved.
    let rest = p.pose(&PoseSpec::rest()).unwrap();
    let mut maxd = 0.0f32;
    for (a, b) in rest.iter().zip(&pose_before) {
        maxd = maxd.max(len(sub(*a, *b)));
    }
    assert!(maxd < 0.12, "rest pose changed by {:.1} mm", maxd * 1000.0);
    let walk = p.animate(foreplay_people::Motion::Walk, 0.4).unwrap();
    assert!(walk.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn crotch_resurface_leaves_a_man_alone() {
    let mut p = Person::new(&PersonRecipe::man(12, 1.78, 78.0)).unwrap();
    let before = p.rest_skin();
    assert_eq!(p.resurface_crotch(), 0);
    assert_eq!(before, p.rest_skin());
}
