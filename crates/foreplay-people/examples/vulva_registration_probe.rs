//! Probe: what the crotch resurface did to the anterior skin profile that the
//! vulva height field is ray-cast from, and whether the old layer rebuilds.

use foreplay_people::basis::Basis;
use foreplay_people::{Person, PersonRecipe};

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }

/// Frontmost +Z-facing skin hit looking down -Z at (x, y).
fn front_z(skin: &[[f32; 3]], tris: &[[u32; 3]], x: f32, y: f32) -> Option<f32> {
    let o = [x, y, 4.0f32];
    let d = [0.0f32, 0.0, -1.0];
    let mut best = f32::MAX;
    for t in tris {
        let a = skin[t[0] as usize];
        let b = skin[t[1] as usize];
        let c = skin[t[2] as usize];
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let pv = cross(d, e2);
        let det = dot(e1, pv);
        if det.abs() < 1e-14 { continue; }
        let inv = 1.0 / det;
        let tv = sub(o, a);
        let u = dot(tv, pv) * inv;
        if !(-1e-5..=1.0 + 1e-5).contains(&u) { continue; }
        let qv = cross(tv, e1);
        let v = dot(d, qv) * inv;
        if v < -1e-5 || u + v > 1.0 + 1e-5 { continue; }
        let dist = dot(e2, qv) * inv;
        if dist <= 0.0 { continue; }
        let n = cross(e1, e2);
        if n[2] <= 0.0 { continue; }
        if dist < best { best = dist; }
    }
    if best == f32::MAX { None } else { Some(o[2] - best) }
}

fn main() {
    let mut p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let h = p.rest_height();
    let [yp, zp] = p.pelvic.pubic_landmark();
    let tris = Basis::builtin().triangles.clone();
    println!("h {h:.5} y_pubis {yp:.5} z_pubis {zp:.5}");
    let probe: Vec<f32> = (-34..=34).map(|i| i as f32 * 0.001).collect();
    let before: Vec<(f32, Option<f32>)> = probe.iter().map(|&t| {
        let y = yp + t * h;
        (t, front_z(&p.rest_skin(), &tris, 0.0, y))
    }).collect();
    let n0 = p.pelvic.vertex_count();
    let moved = p.resurface_crotch();
    println!("resurface moved {moved} seeds; layer verts {n0}");
    let after: Vec<(f32, Option<f32>)> = probe.iter().map(|&t| {
        let y = yp + t * h;
        (t, front_z(&p.rest_skin(), &tris, 0.0, y))
    }).collect();
    println!("t        before_z   after_z    (m, x=0)");
    for i in 0..probe.len() {
        if i % 2 == 0 || before[i].1.is_none() != after[i].1.is_none() {
            println!("{:+.4}  {:>8}  {:>8}", before[i].0,
                before[i].1.map(|v| format!("{v:.4}")).unwrap_or("MISS".into()),
                after[i].1.map(|v| format!("{v:.4}")).unwrap_or("MISS".into()));
        }
    }
    // Can the old layer rebuild on the new skin?
    let old = p.pelvic.rest_positions.clone();
    p.rebuild_pelvic();
    println!("rebuild changed layer: {} (verts {})", p.pelvic.rest_positions != old, p.pelvic.vertex_count());
    let new_ok = front_z(&p.rest_skin(), &tris, 0.0, yp - 0.011 * h).is_some();
    println!("old glans row still has front skin hit: {new_ok}");
    // Try the explicit builder around the old pubis on the new skin.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        p.rebuild_pelvic();
        p.pelvic.vertex_count()
    }));
    println!("rebuild after resurface: {:?}", r.map_err(|_| "panic"));
}
