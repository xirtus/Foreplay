// Baseline probe for the dense skin bed's pose bind: how far its per-triangle
// host frames leave the sacrum-rigid placement the pelvic layer uses.
//
// cargo run --release -p foreplay-people --example skin_bed_bind_probe

use foreplay_people::body_fit::BodyPreset;
use foreplay_people::{Person, PoseSpec};

fn preset(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/people/presets")
        .join(format!("{name}.fpbody"))
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn len(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn fit_affine(xs: &[[f32; 3]], ys: &[[f32; 3]]) -> Option<([[f64; 3]; 3], [f64; 3])> {
    let mut nm = [[0.0f64; 4]; 4];
    let mut rhs = [[0.0f64; 3]; 4];
    for (x, y) in xs.iter().zip(ys) {
        let p = [x[0] as f64, x[1] as f64, x[2] as f64, 1.0];
        for i in 0..4 {
            for j in 0..4 { nm[i][j] += p[i] * p[j]; }
            for k in 0..3 { rhs[i][k] += p[i] * y[k] as f64; }
        }
    }
    let mut a = nm;
    let mut b = rhs;
    for c in 0..4 {
        let mut piv = c;
        for r in c + 1..4 { if a[r][c].abs() > a[piv][c].abs() { piv = r; } }
        if a[piv][c].abs() < 1e-18 { return None; }
        a.swap(c, piv); b.swap(c, piv);
        let d = a[c][c];
        for j in 0..4 { a[c][j] /= d; }
        for k in 0..3 { b[c][k] /= d; }
        for r in 0..4 {
            if r == c { continue; }
            let f = a[r][c];
            if f == 0.0 { continue; }
            for j in 0..4 { a[r][j] -= f * a[c][j]; }
            for k in 0..3 { b[r][k] -= f * b[c][k]; }
        }
    }
    let mut m = [[0.0f64; 3]; 3];
    let mut t = [0.0f64; 3];
    for k in 0..3 { m[k][0] = b[0][k]; m[k][1] = b[1][k]; m[k][2] = b[2][k]; t[k] = b[3][k]; }
    Some((m, t))
}
fn apply(m: &[[f64; 3]; 3], t: &[f64; 3], x: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|k| (m[k][0] * x[0] as f64 + m[k][1] * x[1] as f64 + m[k][2] * x[2] as f64 + t[k]) as f32)
}
fn pct(v: &mut [f32], p: f32) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f32 * p).round() as usize]
}

fn main() {
    for name in ["vicky", "mandy"] {
        println!("=== {name} ===");
        let p: Person = BodyPreset::load(&preset(name)).unwrap().person(1).unwrap();
        let bed = p.skin_bed.as_ref().unwrap();
        let tris = p.triangles();
        let rest = p.rest_skin();
        let sacrum = foreplay_anatomy::pose::bone_index(&p.anatomy, "sacrum").unwrap();
        let sw = |v: usize| -> f32 {
            (0..4).filter(|&k| p.body.bones[v][k] as usize == sacrum).map(|k| p.body.weights[v][k]).sum()
        };
        let mut hv = std::collections::BTreeSet::new();
        for i in 0..bed.vertex_count() {
            let (t, _, _) = bed.host_bind(i);
            for &v in &tris[t as usize] { hv.insert(v as usize); }
        }
        let pure: Vec<usize> = hv.iter().copied().filter(|&v| sw(v) >= 1.0 - 1e-6).collect();
        println!("bed verts {}; host verts {}; sacrum-pure {}; non-pure {}", bed.vertex_count(), hv.len(), pure.len(), hv.len() - pure.len());
        let mut bh = std::collections::BTreeSet::new();
        let mut npb = 0usize; let mut bcount = 0usize;
        for i in 0..bed.vertex_count() {
            if !bed.is_boundary(i) { continue; }
            bcount += 1;
            let (t, _, _) = bed.host_bind(i);
            for &v in &tris[t as usize] { bh.insert(v as usize); }
        }
        for &v in &bh { if sw(v) < 1.0 - 1e-6 { npb += 1; } }
        println!("boundary verts {}; boundary host verts {}; non-pure boundary hosts {} min w {:.4}", bcount, bh.len(), npb, bh.iter().map(|&v| sw(v)).fold(1.0f32, f32::min));

        // hop distance from boundary for every bed vertex
        use std::collections::VecDeque;
        let mut adj = vec![Vec::new(); bed.vertex_count()];
        for t in &bed.triangles { for k in 0..3 { adj[t[k] as usize].push(t[(k + 1) % 3] as usize); adj[t[k] as usize].push(t[(k + 2) % 3] as usize); } }
        let mut dist = vec![usize::MAX; bed.vertex_count()];
        let mut q = VecDeque::new();
        for i in 0..bed.vertex_count() { if bed.is_boundary(i) { dist[i] = 0; q.push_back(i); } }
        while let Some(i) = q.pop_front() { for &j in &adj[i] { if dist[j] == usize::MAX { dist[j] = dist[i] + 1; q.push_back(j); } } }
        let mut wdist = vec![Vec::new(); 10];
        for i in 0..bed.vertex_count() {
            let (t, bary, _) = bed.host_bind(i);
            let w: f32 = (0..3).map(|k| bary[k] * sw(tris[t as usize][k] as usize)).sum();
            let d = dist[i].min(9);
            if d < 10 { wdist[d].push(w); }
        }
        for (d, ws) in wdist.iter_mut().enumerate() {
            if ws.is_empty() { continue; }
            ws.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("  hop {d}: n {} sacrum-w min {:.3} max {:.3}", ws.len(), ws[0], ws[ws.len() - 1]);
        }

        let rest_target: Vec<[f32; 3]> = {
            let xs: Vec<[f32; 3]> = pure.iter().map(|&v| rest[v]).collect();
            let ys: Vec<[f32; 3]> = pure.iter().map(|&v| rest[v]).collect();
            let (m, t) = fit_affine(&xs, &ys).unwrap();
            bed.rest_positions.iter().map(|&x| apply(&m, &t, x)).collect()
        };
        let _ = rest_target;
        let mut flex = PoseSpec::rest();
        flex.rotate_sym("femur", [1.0, 0.0, 0.0], -45.0);
        let skin = p.pose(&flex).unwrap();
        let xs: Vec<[f32; 3]> = pure.iter().map(|&v| rest[v]).collect();
        let ys: Vec<[f32; 3]> = pure.iter().map(|&v| skin[v]).collect();
        let (m, t) = fit_affine(&xs, &ys).unwrap();
        let mut resid = 0.0f32;
        for (x, y) in xs.iter().zip(&ys) { resid = resid.max(len(sub(apply(&m, &t, *x), *y))); }
        let (placed, _) = bed.place(&skin);
        let (placed_rest, _) = bed.place(&rest);
        let mut rest_err = 0.0f32;
        for i in 0..bed.vertex_count() { rest_err = rest_err.max(len(sub(placed_rest[i], bed.rest_positions[i]))); }
        let mut all = Vec::new(); let mut bnd = Vec::new(); let mut inn = Vec::new(); let mut innpure = Vec::new();
        for i in 0..bed.vertex_count() {
            let target = apply(&m, &t, bed.rest_positions[i]);
            let e = len(sub(placed[i], target));
            all.push(e);
            if bed.is_boundary(i) { bnd.push(e); } else {
                inn.push(e);
                let (ti, bary, _) = bed.host_bind(i);
                let w: f32 = (0..3).map(|k| bary[k] * sw(tris[ti as usize][k] as usize)).sum();
                if w >= 1.0 - 1e-6 { innpure.push(e); }
            }
        }
        let mut tmp = all.clone();
        println!("hip_flex45: sacrum affine fit residual {:.3e} m; place(rest) err {:.3e} m", resid, rest_err);
        println!("  |bed place - sacrum affine| all n {} p95 {:.3}mm max {:.3}mm", all.len(), pct(&mut tmp, 0.95) * 1000.0, all.iter().cloned().fold(0.0f32, f32::max) * 1000.0);
        let mut tmp = bnd.clone();
        println!("  boundary n {} p95 {:.3}mm max {:.3}mm", bnd.len(), pct(&mut tmp, 0.95) * 1000.0, bnd.iter().cloned().fold(0.0f32, f32::max) * 1000.0);
        let mut tmp = inn.clone();
        println!("  interior n {} p95 {:.3}mm max {:.3}mm", inn.len(), pct(&mut tmp, 0.95) * 1000.0, inn.iter().cloned().fold(0.0f32, f32::max) * 1000.0);
        let mut tmp = innpure.clone();
        println!("  interior sacrum-pure n {} p95 {:.3}mm max {:.3}mm", innpure.len(), pct(&mut tmp, 0.95) * 1000.0, innpure.iter().cloned().fold(0.0f32, f32::max) * 1000.0);
    }
}
