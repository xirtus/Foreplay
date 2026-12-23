// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Gate for the anterior crotch recess (docs/people/crotch-resurfacing-pass-2.md).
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

/// Row-nearest landmark z at x = 0 (grid column 60, 121 x 161 layer grid).
fn landmark(p: &Person, t: f32) -> (f32, f32, usize) {
    let h = p.rest_height();
    let [yp, _] = p.pelvic.pubic_landmark();
    let y = yp + t * h;
    let nx = 121usize;
    let j = (0..161)
        .min_by(|&a, &b| {
            (p.pelvic.rest_positions[a * nx + 60][1] - y)
                .abs()
                .total_cmp(&(p.pelvic.rest_positions[b * nx + 60][1] - y).abs())
        })
        .unwrap();
    let q = p.pelvic.rest_positions[j * nx + 60];
    (q[1], q[2], j)
}

const TARGET_Z: [f32; 3] = [0.07038, 0.06889, 0.06476];
const TARGET_Y: [f32; 3] = [0.84066, 0.83874, 0.83622];
const T_T: [f32; 3] = [-0.0007, -0.0019, -0.0034];

#[test]
fn anterior_recess_lands_the_three_registered_depths() {
    let mut p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let before = p.rest_skin();
    let tris = p.triangles().to_vec();
    let mut before_lm = Vec::new();
    for t in T_T {
        before_lm.push(landmark(&p, t));
    }
    let moved = p.resurface_crotch_front();
    assert!(moved >= 8, "only {moved} vertices moved");
    let after_skin = p.rest_skin();
    assert!(!after_skin.iter().zip(&before).all(|(a, b)| a == b));
    p.rebuild_pelvic();
    let names = ["glans", "introitus", "fourchette"];
    let mut worst = 0.0f32;
    for i in 0..3 {
        let (y, z, row) = landmark(&p, T_T[i]);
        let (yb, zb, _) = before_lm[i];
        let dz = (z - TARGET_Z[i]) * 1000.0;
        let dy = (y - TARGET_Y[i]) * 1000.0;
        eprintln!(
            "{:11} before y {:.5} z {:.5} -> after y {:.5} z {:.5} (row {row}); target y {:.5} z {:.5}; dy {:+.2} dz {:+.2} mm",
            names[i], yb, zb, y, z, TARGET_Y[i], TARGET_Z[i], dy, dz
        );
        worst = worst.max(dz.abs());
        assert!(
            dz.abs() < 2.05,
            "{} z is {:+.2} mm from target",
            names[i],
            dz
        );
        assert!(
            dy.abs() < 0.6,
            "{} y is {:+.2} mm from target",
            names[i],
            dy
        );
    }
    eprintln!("worst landmark z error {worst:.2} mm");

    // topology: same triangles, closed manifold, no degenerate triangles
    assert_eq!(tris, p.triangles().to_vec());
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
        "orientation"
    );
    assert_eq!(und.values().filter(|&&v| v != 2).count(), 0, "not closed");
    let mut tiny = 0;
    for tr in &tris {
        let a = after_skin[tr[0] as usize];
        let b = after_skin[tr[1] as usize];
        let c = after_skin[tr[2] as usize];
        if 0.5 * len(cross(sub(b, a), sub(c, a))) < 1e-8 {
            tiny += 1;
        }
    }
    assert_eq!(tiny, 0, "degenerate triangles");

    // no self-intersections before or after (crotch zone)
    assert_eq!(self_intersections(&before, &tris), 0, "baseline crossings");
    assert_eq!(self_intersections(&after_skin, &tris), 0, "crossings after");

    // silhouette IoU before/after
    let front0 = silhouette(&before, &tris, 0, 1);
    let front1 = silhouette(&after_skin, &tris, 0, 1);
    let side0 = silhouette(&before, &tris, 2, 1);
    let side1 = silhouette(&after_skin, &tris, 2, 1);
    let ifront = iou(&front0, &front1);
    let iside = iou(&side0, &side1);
    eprintln!("silhouette IoU front {ifront:.5} side {iside:.5}");
    assert!(ifront > 0.999, "front silhouette changed {ifront}");
    assert!(iside > 0.98, "side silhouette changed {iside}");

    // layer coupling: place(rest_skin) is exactly the stored rest positions
    let (placed, _) = p.pelvic.place(&after_skin);
    let mut maxd = 0.0f32;
    for (a, b) in placed.iter().zip(&p.pelvic.rest_positions) {
        maxd = maxd.max(len(sub(*a, *b)));
    }
    assert!(
        maxd < 1e-4,
        "layer rest positions off by {:.3} mm",
        maxd * 1000.0
    );
    let posed = p.pose(&PoseSpec::rest()).unwrap();
    assert!(posed.iter().flatten().all(|x| x.is_finite()));
    let walk = p.animate(foreplay_people::Motion::Walk, 0.4).unwrap();
    assert!(walk.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn anterior_recess_leaves_a_man_alone() {
    let mut p = Person::new(&PersonRecipe::man(12, 1.78, 78.0)).unwrap();
    let before = p.rest_skin();
    assert_eq!(p.resurface_crotch_front(), 0);
    assert_eq!(before, p.rest_skin());
}
