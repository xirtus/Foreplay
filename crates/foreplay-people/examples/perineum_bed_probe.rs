// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Probe the posterior perineum bed: counts, anus centre, pore depth, pucker
//! peak-to-peak, boundary weld, dense edge length.
//! `cargo run --release -p foreplay-people --example perineum_bed_probe`

use foreplay_people::{Person, PersonRecipe};

fn main() {
    let recipe = if std::env::var_os("BED_W3").is_some() {
        PersonRecipe::woman(3, 1.50, 48.0)
    } else {
        PersonRecipe::woman(12, 1.66, 60.0)
    };
    let p = Person::new(&recipe).unwrap();
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    eprintln!("h {h:.5} py {py:.5} pz {pz:.5}");
    let b = p.perineum_bed.as_ref().expect("perineum bed");
    eprintln!(
        "perineum bed: verts {} tris {} hidden {} boundary {} seam_hosts {}",
        b.vertex_count(),
        b.triangles.len(),
        b.hidden.len(),
        (0..b.vertex_count()).filter(|&i| b.is_boundary(i)).count(),
        b.seam_hosts().len()
    );
    let ac = b.anus_center();
    let t = foreplay_people::crotch::targets(py, pz, h);
    eprintln!("anus centre {:?} ref {:?}", ac, t[2]);
    eprintln!(
        "anus centre offset from ref: dx {:.3} dy {:.3} dz {:.3} mm",
        (ac[0] - 0.0) * 1000.0,
        (ac[1] - t[2].1) * 1000.0,
        (ac[2] - t[2].0) * 1000.0
    );
    eprintln!("legacy tet anchor {:?} -> delta {:?}", b.legacy_tet_anchor, [
        ac[0] - b.legacy_tet_anchor[0],
        ac[1] - b.legacy_tet_anchor[1],
        ac[2] - b.legacy_tet_anchor[2]
    ]);
    // radius profile around anus centre (patch vertices)
    let mut rows: Vec<f32> = vec![];
    for i in 0..b.vertex_count() {
        let q = b.rest_positions[i];
        let r = ((q[0] - ac[0]).powi(2) + (q[2] - ac[2]).powi(2)).sqrt();
        rows.push(r);
    }
    for (tag, r0, r1) in [
        ("pore centre r<0.6mm", 0.0f32, 0.0006f32),
        ("pore r<1.7mm", 0.0, 0.0017),
        ("ring 1.7..5.2mm", 0.0017, 0.0052),
        ("rim 4.2..6.5mm", 0.0042, 0.0065),
        ("outside 6.5..12mm", 0.0065, 0.012),
    ] {
        let mut ys: Vec<f32> = (0..b.vertex_count())
            .filter(|&i| rows[i] >= r0 && rows[i] < r1)
            .map(|i| b.rest_positions[i][1])
            .collect();
        ys.sort_by(f32::total_cmp);
        eprintln!(
            "  {tag}: n {} y min {:.4} max {:.4} span {:.2} mm",
            ys.len(),
            ys.first().copied().unwrap_or(f32::NAN),
            ys.last().copied().unwrap_or(f32::NAN),
            (ys.last().copied().unwrap_or(0.0) - ys.first().copied().unwrap_or(0.0)) * 1000.0
        );
    }
    // edge lengths
    let mut emax = 0.0f32;
    let mut esum = 0.0f64;
    let mut ecnt = 0usize;
    for tr in &b.triangles {
        for k in 0..3 {
            let a = b.rest_positions[tr[k] as usize];
            let c = b.rest_positions[tr[(k + 1) % 3] as usize];
            let l = ((a[0] - c[0]).powi(2) + (a[1] - c[1]).powi(2) + (a[2] - c[2]).powi(2)).sqrt();
            emax = emax.max(l);
            esum += l as f64;
            ecnt += 1;
        }
    }
    eprintln!("dense edge max {:.3} mm mean {:.3} mm", emax * 1000.0, esum / ecnt as f64 * 1000.0);
    // mid-line arc from fourchette to anus: sample y(x=0,z) from patch
    eprintln!("midline arc samples (nearest patch vertex to x=0):");
    for zi in 0..14 {
        let z = ac[2] + (t[0].0 - ac[2]) * zi as f32 / 13.0;
        let mut best = (f32::MAX, 0usize);
        for i in 0..b.vertex_count() {
            let q = b.rest_positions[i];
            let d = (q[2] - z).powi(2) + (q[0]).powi(2) * 0.25;
            if d < best.0 {
                best = (d, i);
            }
        }
        let q = b.rest_positions[best.1];
        eprintln!(
            "  z {:.4} (ref arc y {:.4}): v{} x {:.2}mm y {:.4} (dy {:.2}mm) t {:+.4}",
            z,
            foreplay_people::crotch::arc_y(z, t),
            best.1,
            q[0] * 1000.0,
            q[1],
            (q[1] - foreplay_people::crotch::arc_y(z, t)) * 1000.0,
            (q[1] - py) / h
        );
    }
    // boundary weld: boundary vertex == host point (bary on edge, local zero)
    let mut maxwel = 0.0f32;
    for i in 0..b.vertex_count() {
        if !b.is_boundary(i) {
            continue;
        }
        let (ti, bary, local) = b.host_bind(i);
        let tr = p.triangles()[ti as usize];
        let s = p.rest_skin();
        let base = [0, 1, 2].map(|k| bary[0] * s[tr[0] as usize][k] + bary[1] * s[tr[1] as usize][k] + bary[2] * s[tr[2] as usize][k]);
        let q = b.rest_positions[i];
        let d = ((q[0] - base[0]).powi(2) + (q[1] - base[1]).powi(2) + (q[2] - base[2]).powi(2)).sqrt();
        maxwel = maxwel.max(d + local[0].abs() + local[1].abs() + local[2].abs());
        let _ = &tr;
    }
    eprintln!("boundary weld max deviation {:.3e} m", maxwel);
    lateral(&p);
    anus_stats(&p);
    xz_area(&p);
    xz_overlap(&p);
    self_intersections(&p);
}

#[allow(dead_code)]
fn lateral(p: &foreplay_people::Person) {
    let b = p.perineum_bed.as_ref().unwrap();
    for z in [-0.02f32, -0.006, 0.01, 0.02, 0.03, 0.04, 0.05, 0.055] {
        let mut s = format!("lateral z={z:+.3}: ");
        for xmm in [0.0f32, 1.5, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0] {
            let x = xmm * 0.001;
            let mut best = (f32::MAX, 0usize);
            for i in 0..b.vertex_count() {
                let q = b.rest_positions[i];
                let d = (q[0] - x).powi(2) + (q[2] - z).powi(2);
                if d < best.0 { best = (d, i); }
            }
            let q = b.rest_positions[best.1];
            s.push_str(&format!(" x{xmm:.1}:{:.4}", q[1]));
        }
        eprintln!("{s}");
    }
}

#[allow(dead_code)]
fn anus_stats(p: &foreplay_people::Person) {
    let b = p.perineum_bed.as_ref().unwrap();
    let c = b.anus_center();
    let mut floor = 0.0f32; let mut nf = 0usize;
    let mut rim = 0.0f32; let mut nr = 0usize;
    let mut sectors = [false; 12];
    let mut bins: std::collections::BTreeMap<i32, Vec<f32>> = Default::default();
    for i in 0..b.vertex_count() {
        let q = b.rest_positions[i];
        let dx = q[0] - c[0]; let dz = q[2] - c[2];
        let r = (dx * dx + dz * dz).sqrt();
        if r < 1.4e-3 { floor += q[1]; nf += 1; }
        if r > 3.5e-3 && r < 5.2e-3 { rim += q[1]; nr += 1; }
        if r > 1.5e-3 && r < 5.6e-3 {
            let th = dz.atan2(dx);
            let s = (((th + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)) * 12.0).floor() as usize % 12;
            sectors[s] = true;
        }
        if r > 1.6e-3 && r < 3.4e-3 {
            let tt = foreplay_people::crotch::targets(p.pelvic.pubic_landmark()[0], p.pelvic.pubic_landmark()[1], p.rest_height());
            let resid = q[1] - foreplay_people::crotch::arc_y(q[2], tt);
            bins.entry((r * 4000.0).round() as i32).or_default().push(resid);
        }
    }
    let mut maxspan = 0.0f32;
    for (_, v) in &bins {
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let mx = v.iter().cloned().fold(f32::MIN, f32::max); let mn = v.iter().cloned().fold(f32::MAX, f32::min);
        let _ = mean;
        maxspan = maxspan.max(mx - mn);
    }
    eprintln!("anus: floor mean y {:.4} (n {nf}) rim mean y {:.4} (n {nr}) depth {:.2} mm", floor / nf as f32, rim / nr as f32, (floor / nf as f32 - rim / nr as f32) * 1000.0);
    eprintln!("anus: sectors covered {}/12, pucker max angular span per radius bin {:.3} mm", sectors.iter().filter(|s| **s).count(), maxspan * 1000.0);
    eprintln!("anus: max |x| of vertices within 6mm: {:.2} mm", (0..b.vertex_count()).filter(|&i| {let q=b.rest_positions[i]; ((q[0]-c[0]).powi(2)+(q[2]-c[2]).powi(2)).sqrt()<0.006}).map(|i| (b.rest_positions[i][0]-c[0]).abs()).fold(0.0f32,f32::max)*1000.0);
}

#[allow(dead_code)]
fn xz_area(p: &foreplay_people::Person) {
    let b = p.perineum_bed.as_ref().unwrap();
    let (mut pos, mut neg, mut tiny) = (0usize, 0usize, 0usize);
    let mut minabs = f32::MAX;
    for tr in &b.triangles {
        let a = b.rest_positions[tr[0] as usize];
        let c = b.rest_positions[tr[1] as usize];
        let d = b.rest_positions[tr[2] as usize];
        let ar = (c[0] - a[0]) * (d[2] - a[2]) - (d[0] - a[0]) * (c[2] - a[2]);
        if ar > 0.0 { pos += 1 } else if ar < 0.0 { neg += 1 } else { tiny += 1 }
        minabs = minabs.min(ar.abs());
    }
    eprintln!("xz-projection signed area: pos {pos} neg {neg} tiny {tiny} minabs {:.3e}", minabs);
}

#[allow(dead_code)]
fn xz_overlap(p: &foreplay_people::Person) {
    let b = p.perineum_bed.as_ref().unwrap();
    let (mut x0, mut x1, mut z0, mut z1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for q in &b.rest_positions { x0=x0.min(q[0]); x1=x1.max(q[0]); z0=z0.min(q[2]); z1=z1.max(q[2]); }
    let mut hist = [0usize; 8];
    let mut maxc = 0usize;
    let mut inside = 0usize;
    for iz in 0..60 {
        for ix in 0..40 {
            let x = x0 + (x1-x0)*(ix as f32+0.37)/40.0;
            let z = z0 + (z1-z0)*(iz as f32+0.41)/60.0;
            let mut c = 0usize;
            for tr in &b.triangles {
                let a = b.rest_positions[tr[0] as usize]; let bb = b.rest_positions[tr[1] as usize]; let cc = b.rest_positions[tr[2] as usize];
                let den = (bb[0]-a[0])*(cc[2]-a[2]) - (bb[2]-a[2])*(cc[0]-a[0]);
                if den.abs() < 1e-18 { continue; }
                let u = ((x-a[0])*(cc[2]-a[2]) - (z-a[2])*(cc[0]-a[0]))/den;
                let v = ((bb[0]-a[0])*(z-a[2]) - (bb[2]-a[2])*(x-a[0]))/den;
                if u >= 0.0 && v >= 0.0 && u+v <= 1.0 { c += 1; }
            }
            if c >= 1 { inside += 1; hist[c.min(7)] += 1; maxc = maxc.max(c); }
        }
    }
    eprintln!("xz overlap scan: covered {inside}/2400 cells, max hits {maxc}, hist {:?}", hist);
}

#[allow(dead_code)]
fn self_intersections_raw(pos: &[[f32;3]], tris: &[[u32;3]]) -> usize {
    fn seg_tri(o: [f32;3], d: [f32;3], a: [f32;3], b: [f32;3], c: [f32;3]) -> bool {
        let e1 = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
        let e2 = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
        let pv = [d[1]*e2[2]-d[2]*e2[1], d[2]*e2[0]-d[0]*e2[2], d[0]*e2[1]-d[1]*e2[0]];
        let det = e1[0]*pv[0]+e1[1]*pv[1]+e1[2]*pv[2];
        if det.abs() < 1e-16 { return false; }
        let inv = 1.0/det;
        let tv = [o[0]-a[0], o[1]-a[1], o[2]-a[2]];
        let u = (tv[0]*pv[0]+tv[1]*pv[1]+tv[2]*pv[2])*inv;
        if u < 1e-7 || u > 1.0-1e-7 { return false; }
        let q = [tv[1]*e1[2]-tv[2]*e1[1], tv[2]*e1[0]-tv[0]*e1[2], tv[0]*e1[1]-tv[1]*e1[0]];
        let v = (d[0]*q[0]+d[1]*q[1]+d[2]*q[2])*inv;
        if v < 1e-7 || u+v > 1.0-1e-7 { return false; }
        let t = (e2[0]*q[0]+e2[1]*q[1]+e2[2]*q[2])*inv;
        t > 1e-6 && t < 1.0-1e-6
    }
    let cs = 0.003f32;
    let mut grid: std::collections::HashMap<(i32,i32,i32), Vec<u32>> = Default::default();
    let mut boxes = vec![[[0f32;3];2]; tris.len()];
    for (ti, t) in tris.iter().enumerate() {
        let mut lo = [f32::MAX;3]; let mut hi = [f32::MIN;3];
        for &v in t { let q = pos[v as usize]; for k in 0..3 { lo[k]=lo[k].min(q[k]); hi[k]=hi[k].max(q[k]); } }
        boxes[ti] = [lo,hi];
        for ix in (lo[0]/cs).floor() as i32 ..= (hi[0]/cs).floor() as i32 {
            for iy in (lo[1]/cs).floor() as i32 ..= (hi[1]/cs).floor() as i32 {
                for iz in (lo[2]/cs).floor() as i32 ..= (hi[2]/cs).floor() as i32 {
                    grid.entry((ix,iy,iz)).or_default().push(ti as u32);
                }
            }
        }
    }
    let mut pairs = 0usize;
    for (ti, t) in tris.iter().enumerate() {
        let [lo, hi] = boxes[ti];
        for ix in (lo[0]/cs).floor() as i32 ..= (hi[0]/cs).floor() as i32 {
            for iy in (lo[1]/cs).floor() as i32 ..= (hi[1]/cs).floor() as i32 {
                for iz in (lo[2]/cs).floor() as i32 ..= (hi[2]/cs).floor() as i32 {
                    if let Some(v) = grid.get(&(ix,iy,iz)) {
                        for &tj in v {
                            let tj = tj as usize;
                            if tj <= ti { continue; }
                            let u = tris[tj];
                            if t.iter().any(|x| u.contains(x)) { continue; }
                            let [b0,b1] = boxes[tj];
                            if lo[0]>b1[0]||b0[0]>hi[0]||lo[1]>b1[1]||b0[1]>hi[1]||lo[2]>b1[2]||b0[2]>hi[2] { continue; }
                            let a = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
                            let bb = [pos[u[0] as usize], pos[u[1] as usize], pos[u[2] as usize]];
                            let mut hit = false;
                            for k in 0..3 {
                                let o = a[k]; let e = a[(k+1)%3];
                                let d = [e[0]-o[0], e[1]-o[1], e[2]-o[2]];
                                if seg_tri(o, d, bb[0], bb[1], bb[2]) { hit = true; break; }
                                let o = bb[k]; let e = bb[(k+1)%3];
                                let d = [e[0]-o[0], e[1]-o[1], e[2]-o[2]];
                                if seg_tri(o, d, a[0], a[1], a[2]) { hit = true; break; }
                            }
                            if hit { pairs += 1; }
                        }
                    }
                }
            }
        }
    }
    eprintln!("self-intersection pairs: {pairs} (of {} tris)", tris.len());
    pairs
}

#[allow(dead_code)]
fn self_intersections(p: &foreplay_people::Person) {
    fn seg_tri(o: [f32;3], d: [f32;3], a: [f32;3], b: [f32;3], c: [f32;3]) -> bool {
        let e1 = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
        let e2 = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
        let pv = [d[1]*e2[2]-d[2]*e2[1], d[2]*e2[0]-d[0]*e2[2], d[0]*e2[1]-d[1]*e2[0]];
        let det = e1[0]*pv[0]+e1[1]*pv[1]+e1[2]*pv[2];
        if det.abs() < 1e-16 { return false; }
        let inv = 1.0/det;
        let tv = [o[0]-a[0], o[1]-a[1], o[2]-a[2]];
        let u = (tv[0]*pv[0]+tv[1]*pv[1]+tv[2]*pv[2])*inv;
        if u < 1e-7 || u > 1.0-1e-7 { return false; }
        let q = [tv[1]*e1[2]-tv[2]*e1[1], tv[2]*e1[0]-tv[0]*e1[2], tv[0]*e1[1]-tv[1]*e1[0]];
        let v = (d[0]*q[0]+d[1]*q[1]+d[2]*q[2])*inv;
        if v < 1e-7 || u+v > 1.0-1e-7 { return false; }
        let t = (e2[0]*q[0]+e2[1]*q[1]+e2[2]*q[2])*inv;
        t > 1e-6 && t < 1.0-1e-6
    }
    let b = p.perineum_bed.as_ref().unwrap();
    let pos = &b.rest_positions;
    let tris = &b.triangles;
    eprintln!("  (self-intersection of anterior skin bed for calibration:)");
    if let Some(a) = p.skin_bed.as_ref() { self_intersections_raw(&a.rest_positions, &a.triangles); }
    let cs = 0.005f32;
    let mut grid: std::collections::HashMap<(i32,i32,i32), Vec<u32>> = Default::default();
    let mut boxes = vec![[[0f32;3];2]; tris.len()];
    for (ti, t) in tris.iter().enumerate() {
        let mut lo = [f32::MAX;3]; let mut hi = [f32::MIN;3];
        for &v in t { let q = pos[v as usize]; for k in 0..3 { lo[k]=lo[k].min(q[k]); hi[k]=hi[k].max(q[k]); } }
        boxes[ti] = [lo,hi];
        for ix in (lo[0]/cs).floor() as i32 ..= (hi[0]/cs).floor() as i32 {
            for iy in (lo[1]/cs).floor() as i32 ..= (hi[1]/cs).floor() as i32 {
                for iz in (lo[2]/cs).floor() as i32 ..= (hi[2]/cs).floor() as i32 {
                    grid.entry((ix,iy,iz)).or_default().push(ti as u32);
                }
            }
        }
    }
    let mut pairs = std::collections::HashSet::new();
    for (ti, t) in tris.iter().enumerate() {
        let lo = boxes[ti][0]; let hi = boxes[ti][1];
        for ix in (lo[0]/cs).floor() as i32 ..= (hi[0]/cs).floor() as i32 {
            for iy in (lo[1]/cs).floor() as i32 ..= (hi[1]/cs).floor() as i32 {
                for iz in (lo[2]/cs).floor() as i32 ..= (hi[2]/cs).floor() as i32 {
                    if let Some(v) = grid.get(&(ix,iy,iz)) {
                        for &tj in v {
                            let tj = tj as usize;
                            if tj <= ti { continue; }
                            let u = tris[tj];
                            if t.iter().any(|x| u.contains(x)) { continue; }
                            let [a0,a1] = boxes[ti]; let [b0,b1] = boxes[tj];
                            if a0[0]>b1[0]||b0[0]>a1[0]||a0[1]>b1[1]||b0[1]>a1[1]||a0[2]>b1[2]||b0[2]>a1[2] { continue; }
                            // any edge of A through B, or edge of B through A
                            let a = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
                            let bb = [pos[u[0] as usize], pos[u[1] as usize], pos[u[2] as usize]];
                            let mut hit = false;
                            for k in 0..3 {
                                let o = a[k]; let e = a[(k+1)%3];
                                let d = [e[0]-o[0], e[1]-o[1], e[2]-o[2]];
                                if seg_tri(o, d, bb[0], bb[1], bb[2]) { hit = true; break; }
                                let o = bb[k]; let e = bb[(k+1)%3];
                                let d = [e[0]-o[0], e[1]-o[1], e[2]-o[2]];
                                if seg_tri(o, d, a[0], a[1], a[2]) { hit = true; break; }
                            }
                            if hit { pairs.insert((ti, tj)); }
                        }
                    }
                }
            }
        }
    }
    eprintln!("perineum self-intersection pairs: {}", pairs.len());
    let mut near_anus = 0usize;
    let c = b.anus_center();
    for &(ti, tj) in &pairs {
        let t = tris[ti];
        let cent = [0,1,2].map(|k| (pos[t[0] as usize][k]+pos[t[1] as usize][k]+pos[t[2] as usize][k])/3.0);
        if ((cent[0]-c[0]).powi(2)+(cent[2]-c[2]).powi(2)).sqrt() < 0.012 { near_anus += 1; }
    }
    eprintln!("perineum self-intersection pairs within 12mm of anus: {near_anus}");
}
