// Pass-3 diagnostic: robust bed-vs-kept-body seam crossing count + pucker span.
//
// The pass-2 `anus_body_probe` counted a pair whenever a f32 segment/triangle
// test fell in its epsilon window, and its grid walked a pair once per cell.
// At the welded boundary the dense bed shares a host edge with a kept body
// triangle; that edge is collinear (det ~ 0) and f32 rounding turns it into a
// spurious "crossing" (397).  This probe uses f64, a relative determinant
// guard (skip coplanar / edge-parallel edges) and a small interior margin.
// It also refuses to count pairs that only meet along that shared edge.
use foreplay_people::{Motion, Person, PersonRecipe};
use std::collections::HashSet;

fn main() {
    let p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let b = p.perineum_bed.as_ref().unwrap();
    let skin = p.rest_skin();
    let tris = p.triangles();
    let ab = p.skin_bed.as_ref().unwrap();
    let mut hid = vec![false; tris.len()];
    for &t in &b.hidden { hid[t as usize] = true; }
    for &t in &ab.hidden { hid[t as usize] = true; }
    let mut lo = [f32::MAX; 3]; let mut hi = [f32::MIN; 3];
    for q in &b.rest_positions { for k in 0..3 { lo[k] = lo[k].min(q[k]); hi[k] = hi[k].max(q[k]); } }
    // Kept body triangles in the bed bbox, plus their source vertex ids.
    let mut btris: Vec<[u32; 3]> = vec![];
    let mut bsrc: Vec<u32> = vec![];
    for (ti, t) in tris.iter().enumerate() {
        if hid[ti] { continue; }
        let (a, c, d) = (skin[t[0] as usize], skin[t[1] as usize], skin[t[2] as usize]);
        let mn = [a[0].min(c[0]).min(d[0]), a[1].min(c[1]).min(d[1]), a[2].min(c[2]).min(d[2])];
        let mx = [a[0].max(c[0]).max(d[0]), a[1].max(c[1]).max(d[1]), a[2].max(c[2]).max(d[2])];
        if mn[0] > hi[0] || mx[0] < lo[0] || mn[1] > hi[1] || mx[1] < lo[1] || mn[2] > hi[2] || mx[2] < lo[2] { continue; }
        let k = bsrc.len() as u32;
        btris.push([k, k + 1, k + 2]);
        bsrc.extend_from_slice(t);
    }
    let body: Vec<[f32; 3]> = bsrc.iter().map(|&v| skin[v as usize]).collect();
    let (cross, near) = count_cross(&b.rest_positions, &b.triangles, &body, &btris);
    eprintln!("REST seam: kept body tris {}, robust crossings {}, boundary-edge contacts {}", btris.len(), cross, near);
    let walk = p.animate(Motion::Walk, 0.3).unwrap();
    let (pp, _) = b.place(&walk);
    let wbody: Vec<[f32; 3]> = bsrc.iter().map(|&v| walk[v as usize]).collect();
    let (cw, nw) = count_cross(&pp, &b.triangles, &wbody, &btris);
    eprintln!("WALK0.3 seam: robust crossings {}, boundary-edge contacts {}", cw, nw);

    // Pucker span exactly as the gate bins it (same-radius y spread).
    let c = b.anus_center();
    let mut bins: std::collections::HashMap<i32, Vec<f32>> = Default::default();
    for i in 0..b.vertex_count() {
        let q = b.rest_positions[i];
        let r = ((q[0] - c[0]).powi(2) + (q[2] - c[2]).powi(2)).sqrt();
        if r > 1.6e-3 && r < 3.4e-3 { bins.entry((r * 4000.0).round() as i32).or_default().push(q[1]); }
    }
    let mut span = 0.0f32;
    for v in bins.values() {
        let mx = v.iter().cloned().fold(f32::MIN, f32::max);
        let mn = v.iter().cloned().fold(f32::MAX, f32::min);
        span = span.max(mx - mn);
    }
    eprintln!("PUCKER span {:.3} mm (amplitude {:.3} mm, {} folds)", span * 1000.0,
        foreplay_people::perineum_bed::ANUS_PUCKER_AMPLITUDE * 1000.0,
        foreplay_people::perineum_bed::ANUS_PUCKER_FOLDS);
    let _ = HashSet::<u32>::new();
}

/// f64 segment/triangle crossing count between two triangle sets.
/// Returns (true interior crossings, edge-contact near misses).
pub fn count_cross(pos: &[[f32; 3]], bt: &[[u32; 3]], body: &[[f32; 3]], btris: &[[u32; 3]]) -> (usize, usize) {
    let f = |v: [f32; 3]| [v[0] as f64, v[1] as f64, v[2] as f64];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cr = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let len = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let test = |o: [f64; 3], e: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]| -> Option<bool> {
        let d = sub(e, o); let e1 = sub(b, a); let e2 = sub(c, a);
        let pv = cr(d, e2); let det = dot(e1, pv);
        let scale = len(e1) * len(e2) * len(d);
        if scale < 1e-30 || det.abs() < 1e-7 * scale { return None; } // coplanar / edge-parallel
        let inv = 1.0 / det; let tv = sub(o, a);
        let u = dot(tv, pv) * inv; if !(0.0..=1.0).contains(&u) { return None; }
        let q = cr(tv, e1); let v = dot(d, q) * inv; if v < 0.0 || u + v > 1.0 { return None; }
        let t = dot(e2, q) * inv; if !(0.0..=1.0).contains(&t) { return None; }
        Some(u > 1e-5 && v > 1e-5 && u + v < 1.0 - 1e-5 && t > 1e-5 && t < 1.0 - 1e-5)
    };
    let (mut real, mut near) = (0usize, 0usize);
    for t in bt {
        let ta = [f(pos[t[0] as usize]), f(pos[t[1] as usize]), f(pos[t[2] as usize])];
        for u in btris {
            let tb = [f(body[u[0] as usize]), f(body[u[1] as usize]), f(body[u[2] as usize])];
            let mut hit = false; let mut inside = false;
            for k in 0..3 {
                if let Some(x) = test(ta[k], ta[(k + 1) % 3], tb[0], tb[1], tb[2]) { hit = true; inside |= x; }
                if let Some(x) = test(tb[k], tb[(k + 1) % 3], ta[0], ta[1], ta[2]) { hit = true; inside |= x; }
            }
            if hit { if inside { real += 1; } else { near += 1; } }
        }
    }
    (real, near)
}
