// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Crotch resurfacing probe: landmark surface distance, closed-manifold check,
//! self-intersection count and pose sanity for the woman 12 reference frame.
//! Run: cargo run --release -p foreplay-people --example crotch_resurface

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

/// Closest point on triangle (Ericson, Real-Time Collision Detection).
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

/// Strict segment/triangle crossing (excluding endpoints and shared verts).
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

fn self_intersections(p: &[V], tris: &[[u32; 3]]) -> Vec<([u32; 3], [u32; 3])> {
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
    let mut out = Vec::new();
    for ii in 0..sel.len() {
        for jj in ii + 1..sel.len() {
            let i = sel[ii];
            let j = sel[jj];
            let ta = tris[i];
            let tb = tris[j];
            let mut share = false;
            for &u in &ta {
                if tb.contains(&u) {
                    share = true;
                    break;
                }
            }
            if share {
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
                out.push((ta, tb));
            }
        }
    }
    out
}

fn closest_dist(p: V, skin: &[V], tris: &[[u32; 3]]) -> (f32, usize) {
    let mut best = (f32::MAX, 0usize);
    for (i, t) in tris.iter().enumerate() {
        let a = skin[t[0] as usize];
        let b = skin[t[1] as usize];
        let c = skin[t[2] as usize];
        let q = closest_on_tri(p, a, b, c);
        let d = len(sub(p, q));
        if d < best.0 {
            best = (d, i);
        }
    }
    best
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

fn main() {
    let mut p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let moved = p.resurface_crotch();
    eprintln!("crotch resurface moved {moved} vertices");
    let skin = p.rest_skin();
    let tris = p.triangles();
    let h = p.rest_height();
    let pubic = p.pelvic.pubic_landmark();
    let targets = [
        ("fourchette", [0.0f32, 0.8362, 0.065]),
        ("perineal body", [0.0, 0.845, 0.030]),
        ("anus core", [0.0, 0.8544, -0.006]),
    ];
    eprintln!(
        "h={h:.5} pubic={pubic:?} verts={} tris={}",
        skin.len(),
        tris.len()
    );
    for (name, q) in &targets {
        let (d, ti) = closest_dist(*q, &skin, tris);
        let t = tris[ti];
        let a = skin[t[0] as usize];
        let b = skin[t[1] as usize];
        let c = skin[t[2] as usize];
        let qq = closest_on_tri(*q, a, b, c);
        eprintln!(
            "{name:13} inside={} nearest={:.2}mm at ({:.4},{:.4},{:.4}) tri={ti}",
            inside(*q, &skin, tris),
            d * 1000.0,
            qq[0],
            qq[1],
            qq[2]
        );
    }
    let mut strip = vec![0usize; 7];
    let xs = [-15i32, -12, -8, 0, 8, 12, 15];
    for ti in 0..=10 {
        let f = ti as f32 / 10.0;
        let y = 0.8362 + (0.8544 - 0.8362) * f;
        let z = 0.065 + (-0.006 - 0.065) * f;
        for (k, xi) in xs.iter().enumerate() {
            if inside([*xi as f32 * 0.001, y, z], &skin, tris) {
                strip[k] += 1;
            }
        }
    }
    eprintln!(
        "strip inside per x (-15..15): {:?} total {}/77",
        strip,
        strip.iter().sum::<usize>()
    );
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    let mut und: HashMap<(u32, u32), i32> = HashMap::new();
    for t in tris {
        for k in 0..3 {
            let a = t[k];
            let b = t[(k + 1) % 3];
            *edges.entry((a, b)).or_insert(0) += 1;
            let key = if a < b { (a, b) } else { (b, a) };
            *und.entry(key).or_insert(0) += 1;
        }
    }
    let oriented_bad = edges.values().filter(|&&v| v != 1).count();
    let nonman = und.values().filter(|&&v| v != 2).count();
    eprintln!(
        "edges: {} distinct, nonmanifold={}, oriented-bad={}",
        und.len(),
        nonman,
        oriented_bad
    );
    let mut tiny = 0;
    for t in tris {
        let a = skin[t[0] as usize];
        let b = skin[t[1] as usize];
        let c = skin[t[2] as usize];
        let ar = 0.5 * len(cross(sub(b, a), sub(c, a)));
        if ar < 1e-8 {
            tiny += 1;
        }
    }
    eprintln!("degenerate tris={tiny}");
    let si = self_intersections(&skin, tris);
    eprintln!("self-intersection pairs in crotch zone: {}", si.len());
    for (a, b) in si.iter().take(6) {
        for (label, t) in [("A", a), ("B", b)] {
            let v: Vec<String> = t
                .iter()
                .map(|&i| {
                    let p = skin[i as usize];
                    format!("{}[{:.4},{:.4},{:.4}]", i, p[0], p[1], p[2])
                })
                .collect();
            eprintln!("  {label}: {}", v.join("  "));
        }
    }
    let identity = PoseSpec::default();
    let posed = p.pose(&identity).unwrap();
    let mut maxd = 0.0f32;
    for (a, b) in skin.iter().zip(&posed) {
        maxd = maxd.max(len(sub(*a, *b)));
    }
    eprintln!("identity pose max displacement {:.4} mm", maxd * 1000.0);
}
