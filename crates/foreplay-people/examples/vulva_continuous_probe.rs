// Probe: is the pelvic layer's host region one rigid (global-affine) motion
// in every gated pose, and does a single global affine rest-space map
// reproduce `place()`? Also measures the same for the dense skin bed.
//
// cargo run --release -p foreplay-people --example vulva_continuous_probe

use foreplay_people::body_fit::BodyPreset;
use foreplay_people::{Motion, Person, PoseSpec};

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

/// Solve the least-squares affine 3x4 map  y = A [x;1]  (f64 normal equations).
/// Returns (M 3x3, t 3) or None.
fn fit_affine(xs: &[[f32; 3]], ys: &[[f32; 3]]) -> Option<([[f64; 3]; 3], [f64; 3])> {
    let mut nm = [[0.0f64; 4]; 4];
    let mut rhs = [[0.0f64; 3]; 4];
    for (x, y) in xs.iter().zip(ys) {
        let p = [x[0] as f64, x[1] as f64, x[2] as f64, 1.0];
        for i in 0..4 {
            for j in 0..4 {
                nm[i][j] += p[i] * p[j];
            }
            for k in 0..3 {
                rhs[i][k] += p[i] * y[k] as f64;
            }
        }
    }
    // Gauss-Jordan with partial pivoting, 4x4.
    let mut a = nm;
    let mut b = rhs;
    for c in 0..4 {
        let mut piv = c;
        for r in c + 1..4 {
            if a[r][c].abs() > a[piv][c].abs() {
                piv = r;
            }
        }
        if a[piv][c].abs() < 1e-18 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        let d = a[c][c];
        for j in 0..4 {
            a[c][j] /= d;
        }
        for k in 0..3 {
            b[c][k] /= d;
        }
        for r in 0..4 {
            if r == c {
                continue;
            }
            let f = a[r][c];
            if f == 0.0 {
                continue;
            }
            for j in 0..4 {
                a[r][j] -= f * a[c][j];
            }
            for k in 0..3 {
                b[r][k] -= f * b[c][k];
            }
        }
    }
    // b[row][k] now holds the k-th coefficient for input coordinate row.
    let mut m = [[0.0f64; 3]; 3];
    let mut t = [0.0f64; 3];
    for k in 0..3 {
        m[k][0] = b[0][k];
        m[k][1] = b[1][k];
        m[k][2] = b[2][k];
        t[k] = b[3][k];
    }
    Some((m, t))
}

fn apply(m: &[[f64; 3]; 3], t: &[f64; 3], x: [f32; 3]) -> [f32; 3] {
    let mut o = [0.0f32; 3];
    for k in 0..3 {
        o[k] =
            (m[k][0] * x[0] as f64 + m[k][1] * x[1] as f64 + m[k][2] * x[2] as f64 + t[k]) as f32;
    }
    o
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = len(a).max(1e-30);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Reproduce the pre-change per-vertex host-triangle frame placement from the
/// public `host_bind` contract (rest area recomputed from the rest skin).
fn legacy_place(p: &Person, skin: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let tris = p.triangles();
    let rest = p.rest_skin();
    (0..p.pelvic.vertex_count())
        .map(|i| {
            let (ti, bary, local) = p.pelvic.host_bind(i);
            let t = tris[ti as usize];
            let a = skin[t[0] as usize];
            let bb = skin[t[1] as usize];
            let c = skin[t[2] as usize];
            let e = sub(bb, a);
            let f = sub(c, a);
            let nn = cross(e, f);
            let area2 = len(nn);
            let n = if area2 > 1e-16 {
                [nn[0] / area2, nn[1] / area2, nn[2] / area2]
            } else {
                [0.0, 0.0, 1.0]
            };
            let e1 = unit(e);
            let e2 = cross(n, e1);
            let base = [
                a[0] * bary[0] + bb[0] * bary[1] + c[0] * bary[2],
                a[1] * bary[0] + bb[1] * bary[1] + c[1] * bary[2],
                a[2] * bary[0] + bb[2] * bary[1] + c[2] * bary[2],
            ];
            let ra = sub(rest[t[1] as usize], rest[t[0] as usize]);
            let rb = sub(rest[t[2] as usize], rest[t[0] as usize]);
            let rest_area2 = len(cross(ra, rb));
            let s = (area2 / rest_area2.max(1e-12)).sqrt().clamp(0.25, 4.0);
            [
                base[0] + s * (local[0] * e1[0] + local[1] * e2[0] + local[2] * n[0]),
                base[1] + s * (local[0] * e1[1] + local[1] * e2[1] + local[2] * n[1]),
                base[2] + s * (local[0] * e1[2] + local[1] * e2[2] + local[2] * n[2]),
            ]
        })
        .collect()
}

fn poses() -> Vec<(&'static str, PoseSpec)> {
    let mut flex = PoseSpec::rest();
    flex.rotate_sym("femur", [1.0, 0.0, 0.0], -45.0);
    let mut flex90 = PoseSpec::rest();
    flex90.rotate_sym("femur", [1.0, 0.0, 0.0], -90.0);
    let mut abd = PoseSpec::rest();
    abd.rotate_sym("femur", [0.0, 0.0, 1.0], 30.0);
    let mut combined = PoseSpec::rest();
    combined.rotate_sym("femur", [1.0, 0.0, 0.0], -45.0);
    combined.rotate_sym("femur", [0.0, 0.0, 1.0], 25.0);
    combined.rotate("lumbar_1", [0.0, 1.0, 0.0], 25.0);
    combined.rotate("lumbar_1", [1.0, 0.0, 0.0], 15.0);
    let mut squat = PoseSpec::rest();
    squat.rotate_sym("femur", [1.0, 0.0, 0.0], -90.0);
    squat.rotate_sym("tibia", [1.0, 0.0, 0.0], 90.0);
    squat.rotate("lumbar_1", [1.0, 0.0, 0.0], 10.0);
    vec![
        ("hip_flex45", flex),
        ("hip_flex90", flex90),
        ("hip_abd30", abd),
        ("combined", combined),
        ("squat90", squat),
    ]
}

fn all_poses(p: &Person) -> Vec<(String, PoseSpec)> {
    let mut v: Vec<(String, PoseSpec)> = poses()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s))
        .collect();
    for (m, name) in [(Motion::Walk, "walk"), (Motion::Run, "run")] {
        for k in 0..8 {
            let t = m.period() * k as f32 / 8.0;
            v.push((format!("{name}{k}"), m.pose(&p.anatomy, t)));
        }
    }
    v
}

/// Weight census of the host vertices of a set of binds.
fn weight_census(p: &Person, bind_indices: &[(u32, [f32; 3])], label: &str) {
    let sacrum = foreplay_anatomy::pose::bone_index(&p.anatomy, "sacrum").unwrap();
    let mut verts = std::collections::BTreeSet::new();
    for (t, _) in bind_indices {
        for &v in &p.triangles()[*t as usize] {
            verts.insert(v as usize);
        }
    }
    let mut pure = 0usize;
    let mut min_w = 1.0f32;
    let mut other = 0usize;
    for &v in &verts {
        let w = p.body.weights[v];
        let b = p.body.bones[v][0] as usize;
        let this_w = if b == sacrum { w[0] } else { 0.0 };
        if b == sacrum && w[0] >= 1.0 - 1e-6 {
            pure += 1;
        } else {
            other += 1;
        }
        min_w = min_w.min(this_w);
    }
    println!(
        "  {label}: {} distinct host verts, sacrum-pure {pure}, other {other}, min sacrum w {min_w:.6}",
        verts.len()
    );
}

fn main() {
    for name in ["vicky", "mandy"] {
        println!("=== {name} ===");
        let p = BodyPreset::load(&preset(name)).unwrap().person(1).unwrap();
        let n = p.pelvic.vertex_count();
        let p_binds: Vec<(u32, [f32; 3])> = (0..n)
            .map(|i| {
                let (t, b, _) = p.pelvic.host_bind(i);
                (t, b)
            })
            .collect();
        weight_census(&p, &p_binds, "layer");
        if let Some(bed) = &p.skin_bed {
            let b_binds: Vec<(u32, [f32; 3])> = (0..bed.vertex_count())
                .map(|i| {
                    let (t, b, _) = bed.host_bind(i);
                    (t, b)
                })
                .collect();
            weight_census(&p, &b_binds, "bed  ");
        }

        // Union of layer host vertices: rest coords and indices.
        let mut host_verts = std::collections::BTreeSet::new();
        for (t, _) in &p_binds {
            for &v in &p.triangles()[*t as usize] {
                host_verts.insert(v as usize);
            }
        }
        let vertex_index: Vec<usize> = host_verts.iter().copied().collect();
        let rest = p.rest_skin();
        let host_rest: Vec<[f32; 3]> = vertex_index.iter().map(|&i| rest[i]).collect();

        let mut worst_fit = 0.0f32;
        let mut worst_place = 0.0f32;
        let mut worst_layer_move = 0.0f32;
        let mut worst_legacy = 0.0f32;
        let rest_legacy = legacy_place(&p, &rest);
        let mut rest_legacy_err = 0.0f32;
        for i in 0..n {
            rest_legacy_err = rest_legacy_err.max(len(sub(rest_legacy[i], p.pelvic.rest_positions[i])));
        }
        println!("  legacy place(rest) error {:.3e} m", rest_legacy_err);

        for (pose_name, spec) in all_poses(&p) {
            let skin = p.pose(&spec).unwrap();
            let host_posed: Vec<[f32; 3]> = vertex_index.iter().map(|&i| skin[i]).collect();
            let (m, t) = fit_affine(&host_rest, &host_posed).expect("affine fit");
            let mut fit_res = 0.0f32;
            for (x, y) in host_rest.iter().zip(&host_posed) {
                fit_res = fit_res.max(len(sub(apply(&m, &t, *x), *y)));
            }
            let (placed, _) = p.pelvic.place(&skin);
            let legacy = legacy_place(&p, &skin);
            let mut vs_legacy = 0.0f32;
            for i in 0..n {
                vs_legacy = vs_legacy.max(len(sub(placed[i], legacy[i])));
            }
            worst_legacy = worst_legacy.max(vs_legacy);
            let mut vs_affine = 0.0f32;
            for i in 0..n {
                let a = apply(&m, &t, p.pelvic.rest_positions[i]);
                vs_affine = vs_affine.max(len(sub(a, placed[i])));
            }
            let mut moved = 0.0f32;
            for i in 0..n {
                moved = moved.max(len(sub(placed[i], p.pelvic.rest_positions[i])));
            }
            worst_fit = worst_fit.max(fit_res);
            worst_place = worst_place.max(vs_affine);
            worst_layer_move = worst_layer_move.max(moved);
            if matches!(
                pose_name.as_str(),
                "hip_flex45"
                    | "hip_flex90"
                    | "hip_abd30"
                    | "combined"
                    | "squat90"
                    | "walk0"
                    | "run0"
            ) {
                println!(
                    "  {pose_name}: host fit residual {:.3e} m; place() vs global affine {:.3e} m; max move {:.2} mm",
                    fit_res,
                    vs_affine,
                    moved * 1000.0
                );
                println!("    new place vs legacy per-triangle place: {:.3e} m", vs_legacy);
            }
        }
        println!(
            "  WORST over {} poses: host affine residual {:.3e} m, place vs affine {:.3e} m, max layer move {:.2} mm, max new-vs-legacy {:.3e} m",
            all_poses(&p).len(),
            worst_fit,
            worst_place,
            worst_layer_move * 1000.0,
            worst_legacy
        );
    }
}
