// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Posterior/underside perineum probe: what does the body surface look like
//! around the corrected anus arc, with and without the midline lift?
//!
//! `cargo run --release -p foreplay-people --example anus_bed_probe`

use foreplay_people::{Person, PersonRecipe};

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn ray_hit(o: [f32; 3], d: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<f32> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-14 {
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
    if t > 1e-6 { Some(t) } else { None }
}
fn closest_on_tri(q: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    // Ericson, Real-Time Collision Detection, 5.1.5
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(q, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(q, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
    }
    let cp = sub(q, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]
}

struct Probe<'a> {
    skin: &'a [[f32; 3]],
    tris: &'a [[u32; 3]],
    h: f32,
    py: f32,
    pz: f32,
}

impl<'a> Probe<'a> {
    fn inside(&self, q: [f32; 3]) -> bool {
        let mut n = 0;
        for t in self.tris {
            if ray_hit(q, [0.37, 0.59, 0.71], self.skin[t[0] as usize], self.skin[t[1] as usize], self.skin[t[2] as usize]).is_some() {
                n += 1;
            }
        }
        n % 2 == 1
    }
    fn nearest(&self, q: [f32; 3]) -> (f32, usize) {
        let mut best = (f32::MAX, 0usize);
        for (ti, t) in self.tris.iter().enumerate() {
            let c = closest_on_tri(q, self.skin[t[0] as usize], self.skin[t[1] as usize], self.skin[t[2] as usize]);
            let d = dot(sub(q, c), sub(q, c)).sqrt();
            if d < best.0 {
                best = (d, ti);
            }
        }
        best
    }
    fn underside(&self, x: f32, z: f32) -> Option<f32> {
        let mut best = f32::MAX;
        for t in self.tris {
            if let Some(tt) = ray_hit([x, 0.0, z], [0.0, 1.0, 0.0], self.skin[t[0] as usize], self.skin[t[1] as usize], self.skin[t[2] as usize]) {
                best = best.min(tt);
            }
        }
        if best < f32::MAX { Some(best) } else { None }
    }
}

fn report(tag: &str, p: &Person) {
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    let skin = p.rest_skin();
    let tris = p.triangles();
    let pr = Probe { skin: &skin, tris, h, py, pz };
    let t = foreplay_people::crotch::targets(py, pz, h);
    eprintln!("==== {tag}: h {h:.5} py {py:.5} pz {pz:.5}");
    let names = ["fourchette", "perineal body", "anus core"];
    for (name, (z, y)) in names.iter().zip(t.iter()) {
        let q = [0.0, *y, *z];
        let (d, ti) = pr.nearest(q);
        let n = cross(sub(skin[tris[ti][1] as usize], skin[tris[ti][0] as usize]), sub(skin[tris[ti][2] as usize], skin[tris[ti][0] as usize]));
        let nl = dot(n, n).sqrt();
        eprintln!(
            "  {name:13} ({:.4},{:.4}) inside={} nearest {:.2} mm tri {ti} normal [{:+.2},{:+.2},{:+.2}]",
            y, z, pr.inside(q), d * 1000.0, n[0] / nl, n[1] / nl, n[2] / nl
        );
    }
    eprintln!("  underside y (x=0) at z:");
    for zi in 0..20 {
        let z = -0.030 + zi as f32 * 0.005;
        let u = pr.underside(0.0, z);
        eprintln!(
            "    z {z:+.4} -> y {} (t {:+.4})",
            u.map(|y| format!("{y:.4}")).unwrap_or("MISS".into()),
            u.map(|y| (y - py) / h).unwrap_or(f32::NAN)
        );
    }
    // body vertices in the anus neighborhood
    let an = t[2];
    let mut ids: Vec<usize> = (0..skin.len()).filter(|&i| {
        let q = skin[i];
        q[0].abs() < 0.035 && (q[1] - an.1).abs() < 0.035 && (q[2] - an.0).abs() < 0.035
    }).collect();
    ids.sort_by(|&a, &b| {
        let (pa, pb) = (skin[a], skin[b]);
        pa[2].partial_cmp(&pb[2]).unwrap().then(pa[1].partial_cmp(&pb[1]).unwrap())
    });
    eprintln!("  body verts near anus (|x|<35mm, |y-an.y|<35mm, |z-an.z|<35mm): {}", ids.len());
    for &i in ids.iter().take(80) {
        let q = skin[i];
        eprintln!(
            "    v{i:>5} x {:>7.2} y {:>8.4} (t {:+.4}) z {:>8.4} (dz_an {:+.2}mm)",
            q[0] * 1000.0, q[1], (q[1] - py) / h, q[2], (q[2] - an.0) * 1000.0
        );
    }
    eprintln!("  ({} more)", ids.len().saturating_sub(80));
}

fn main() {
    let recipe = if std::env::var_os("BED_W3").is_some() {
        PersonRecipe::woman(3, 1.50, 48.0)
    } else {
        PersonRecipe::woman(12, 1.66, 60.0)
    };
    let mut p = Person::new(&recipe).unwrap();
    report("default Person::new", &p);
    block_stats(&p);
    anterior_bed_cov(&p);
    block_d(&p);
    let moved = p.resurface_crotch();
    eprintln!("resurface_crotch moved {moved} vertices");
    report("after resurface_crotch (before rebuild)", &p);
    p.rebuild_pelvic();
    report("after rebuild_pelvic", &p);
    crotch_layout(&p);
    fin_adjacency(&p);
    block_stats(&p);
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    let t = foreplay_people::crotch::targets(py, pz, h);
    eprintln!("anus target {:?}", t[2]);
    if let Some(b) = &p.skin_bed {
        let ay = t[2].1;
        eprintln!("bed at anus-y: surface_z {:?} height_at {:?}", b.surface_z(0.0, ay), b.height_at(0.0, ay));
        let mut ymin = f32::MAX;
        let mut ymax = f32::MIN;
        for q in &b.rest_positions {
            ymin = ymin.min(q[1]);
            ymax = ymax.max(q[1]);
        }
        eprintln!("bed y span t {:.4}..{:.4}", (ymin - py) / h, (ymax - py) / h);
    }
}

#[allow(dead_code)]
fn crotch_layout(p: &Person) {
    let skin = p.rest_skin();
    let tris = p.triangles();
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    eprintln!("--- crotch layout after lift t relative pubis {py:.5} h {h:.5}");
    let win: Vec<usize> = (0..skin.len()).filter(|&i| {
        let q = skin[i];
        q[0].abs() < 0.022 && (q[1] - py).abs() < 0.030 * h && q[2] > -0.035 && q[2] < 0.080
    }).collect();
    let mut ids = win.clone();
    ids.sort_by(|&a, &b| skin[a][2].partial_cmp(&skin[b][2]).unwrap().then(skin[a][0].partial_cmp(&skin[b][0]).unwrap()));
    eprintln!("window verts {}", ids.len());
    for &i in &ids {
        let q = skin[i];
        eprintln!("  v{i:>5} x {:>7.2} y {:>8.4} (t {:+.4}) z {:>8.4}", q[0] * 1000.0, q[1], (q[1] - py) / h, q[2]);
    }
    let ins: std::collections::HashSet<usize> = win.into_iter().collect();
    eprintln!("window tris:");
    for (ti, t) in tris.iter().enumerate() {
        if t.iter().all(|v| ins.contains(&(*v as usize))) {
            eprintln!("  tri {ti:>5} {:?} centroid x {:.2}mm y {:.4} z {:.4}", t,
                (skin[t[0] as usize][0] + skin[t[1] as usize][0] + skin[t[2] as usize][0]) / 3.0 * 1000.0,
                (skin[t[0] as usize][1] + skin[t[1] as usize][1] + skin[t[2] as usize][1]) / 3.0,
                (skin[t[0] as usize][2] + skin[t[1] as usize][2] + skin[t[2] as usize][2]) / 3.0);
        }
    }
    // lateral underside profile
    let pr = Probe { skin: &skin, tris, h, py, pz };
    for z in [-0.015f32, -0.005, 0.005, 0.015, 0.025, 0.035, 0.045, 0.055] {
        let mut s = format!("  z {z:+.3}:");
        for xmm in [0.0f32, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0] {
            match pr.underside(xmm * 0.001, z) {
                Some(y) => s.push_str(&format!(" x{xmm:.0}:{:.4}", y)),
                None => s.push_str(&format!(" x{xmm:.0}:MISS")),
            }
        }
        eprintln!("{s}");
    }
}

#[allow(dead_code)]
fn fin_adjacency(p: &Person) {
    let skin = p.rest_skin();
    let tris = p.triangles();
    let seeds = [5835usize, 5834, 5833, 5728, 5727, 5726, 5725, 5724, 5723, 5722, 5721];
    eprintln!("--- fin adjacency");
    let mut all: std::collections::BTreeSet<usize> = seeds.iter().copied().collect();
    for (ti, t) in tris.iter().enumerate() {
        if t.iter().any(|v| seeds.contains(&(*v as usize))) {
            eprintln!(" tri {ti:>5} {:?} | {} {} {}", t,
                fmtv(skin[t[0] as usize]), fmtv(skin[t[1] as usize]), fmtv(skin[t[2] as usize]));
            for &v in t { all.insert(v as usize); }
        }
    }
    eprintln!("--- all adjacent verts {}", all.len());
    for &v in &all {
        eprintln!("  v{v}: {}", fmtv(skin[v]));
    }
}
fn fmtv(q: [f32; 3]) -> String { format!("x{:.1} y{:.4} z{:.4}", q[0] * 1000.0, q[1], q[2]) }

#[allow(dead_code)]
fn block_stats(p: &Person) {
    let skin = p.rest_skin();
    let tris = p.triangles();
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    for (name, wx, zlo, zhi, ylo, yhi) in [
        ("A", 0.018f32, -0.040f32, 0.067f32, 0.70f32, 0.865f32),
        ("B", 0.013, -0.040, 0.066, 0.70, 0.865),
        ("C", 0.022, -0.045, 0.067, 0.65, 0.865),
    ] {
        let w = wx * h;
        let inset: Vec<bool> = skin.iter().map(|q| q[0].abs() < w && q[2] > zlo && q[2] < zhi && q[1] > ylo && q[1] < yhi).collect();
        let hid: Vec<usize> = tris.iter().enumerate().filter(|(_, t)| t.iter().all(|&v| inset[v as usize])).map(|(i, _)| i).collect();
        let mut eu: std::collections::HashMap<(u32,u32),u32> = Default::default();
        for &ti in &hid { let t = tris[ti]; for k in 0..3 { let (a,b) = (t[k], t[(k+1)%3]); let e = if a<b {(a,b)} else {(b,a)}; *eu.entry(e).or_default() += 1; } }
        let be: Vec<(u32,u32)> = eu.iter().filter(|&(_, &n)| n==1).map(|(&e,_)| e).collect();
        let mut bv: std::collections::BTreeSet<u32> = Default::default();
        for e in &be { bv.insert(e.0); bv.insert(e.1); }
        let (mut xmin, mut xmax, mut zmin, mut zmax, mut ymin, mut ymax) = (f32::MAX,f32::MIN,f32::MAX,f32::MIN,f32::MAX,f32::MIN);
        for &v in &bv { let q = skin[v as usize]; xmin=xmin.min(q[0]); xmax=xmax.max(q[0]); zmin=zmin.min(q[2]); zmax=zmax.max(q[2]); ymin=ymin.min(q[1]); ymax=ymax.max(q[1]); }
        eprintln!("block {name}: hidden tris {} boundary edges {} boundary verts {} | x {:.1}..{:.1}mm z {:.4}..{:.4} y {:.4}..{:.4}", hid.len(), be.len(), bv.len(), xmin*1000.0,xmax*1000.0,zmin,zmax,ymin,ymax);
        // boundary edges that are not also used by a non-hidden triangle? (should be 1 always in closed mesh)
        let mut bvlist: Vec<u32> = bv.into_iter().collect(); bvlist.sort();
        eprintln!("  boundary verts: {:?}", bvlist);
    }
}

#[allow(dead_code)]
fn anterior_bed_cov(p: &Person) {
    let b = p.skin_bed.as_ref().unwrap();
    let skin = p.rest_skin();
    let tris = p.triangles();
    let h = p.rest_height(); let [py,_pz] = p.pelvic.pubic_landmark();
    eprintln!("--- anterior bed: hidden {} verts {} tris {}", b.hidden.len(), b.vertex_count(), b.triangles.len());
    let mut hv: std::collections::BTreeSet<u32> = Default::default();
    for &ti in &b.hidden { for &v in &tris[ti as usize] { hv.insert(v); } }
    let (mut xm, mut xM, mut ym, mut yM, mut zm, mut zM) = (f32::MAX,f32::MIN,f32::MAX,f32::MIN,f32::MAX,f32::MIN);
    for &v in &hv { let q = skin[v as usize]; xm=xm.min(q[0]);xM=xM.max(q[0]);ym=ym.min(q[1]);yM=yM.max(q[1]);zm=zm.min(q[2]);zM=zM.max(q[2]); }
    eprintln!("  hidden verts {} bbox x {:.1}..{:.1} y {:.4}..{:.4} z {:.4}..{:.4}", hv.len(), xm*1000.,xM*1000.,ym,yM,zm,zM);
    eprintln!("  hidden tris whose centroid z<0.06: {}", b.hidden.iter().filter(|&&ti| { let t=tris[ti as usize]; (skin[t[0] as usize][2]+skin[t[1] as usize][2]+skin[t[2] as usize][2])/3.0 < 0.06 }).count());
    // Candidate block A overlap
    let w = 0.018*h;
    let inset: Vec<bool> = skin.iter().map(|q| q[0].abs() < w && q[2] > -0.040 && q[2] < 0.067 && q[1] > 0.70 && q[1] < 0.865).collect();
    let candidate: std::collections::BTreeSet<usize> = tris.iter().enumerate().filter(|(_, t)| t.iter().all(|&v| inset[v as usize])).map(|(i,_)| i).collect();
    let hidden: std::collections::BTreeSet<usize> = b.hidden.iter().map(|&x| x as usize).collect();
    eprintln!("  candidate A tris {} overlap with anterior hidden {}", candidate.len(), candidate.intersection(&hidden).count());
    let mut ov = 0usize;
    for &ti in &candidate { let t = tris[ti]; if t.iter().any(|v| hv.contains(v)) { ov+=1; } }
    eprintln!("  candidate A tris touching an anterior-bed vertex: {ov}");
    // list shared verts
    let mut shared: Vec<u32> = hv.iter().filter(|&&v| inset[v as usize]).cloned().collect(); shared.sort();
    eprintln!("  shared verts (anterior hidden & in candidate predicate) {}: {:?}", shared.len(), shared);
}

#[allow(dead_code)]
fn block_d(p: &Person) {
    let b = p.skin_bed.as_ref().unwrap();
    let skin = p.rest_skin();
    let tris = p.triangles();
    let h = p.rest_height();
    let mut hv: std::collections::HashSet<u32> = Default::default();
    for &ti in &b.hidden { for &v in &tris[ti as usize] { hv.insert(v); } }
    let w = 0.018 * h;
    let inset: Vec<bool> = skin.iter().enumerate().map(|(i, q)| q[0].abs() < w && q[2] > -0.040 && q[2] < 0.067 && q[1] > 0.70 && q[1] < 0.865 && !hv.contains(&(i as u32))).collect();
    let hid: Vec<usize> = tris.iter().enumerate().filter(|(_, t)| t.iter().all(|&v| inset[v as usize])).map(|(i, _)| i).collect();
    let mut eu: std::collections::HashMap<(u32,u32),u32> = Default::default();
    for &ti in &hid { let t=tris[ti]; for k in 0..3 { let (a,b)=(t[k],t[(k+1)%3]); let e=if a<b{(a,b)}else{(b,a)}; *eu.entry(e).or_default()+=1; } }
    let be: Vec<(u32,u32)> = eu.iter().filter(|&(_, &n)| n==1).map(|(&e,_)| e).collect();
    let mut bv: std::collections::BTreeSet<u32> = Default::default();
    for e in &be { bv.insert(e.0); bv.insert(e.1); }
    let (mut xm,mut xM,mut ym,mut yM,mut zm,mut zM)=(f32::MAX,f32::MIN,f32::MAX,f32::MIN,f32::MAX,f32::MIN);
    for &v in &bv { let q=skin[v as usize]; xm=xm.min(q[0]);xM=xM.max(q[0]);ym=ym.min(q[1]);yM=yM.max(q[1]);zm=zm.min(q[2]);zM=zM.max(q[2]); }
    eprintln!("block D: hidden {} boundary edges {} boundary verts {} | x {:.1}..{:.1} z {:.4}..{:.4} y {:.4}..{:.4}", hid.len(), be.len(), bv.len(), xm*1000.,xM*1000.,zm,zM,ym,yM);
    let mut v: Vec<u32> = bv.into_iter().collect(); v.sort();
    eprintln!("  bverts {:?}", v);
    // anterior bed boundary (dense) host edges
    let mut abeu: std::collections::HashMap<(u32,u32),u32> = Default::default();
    for t in &b.triangles { for k in 0..3 { let (a,bw)=(t[k],t[(k+1)%3]); let e=if a<bw{(a,bw)}else{(bw,a)}; *abeu.entry(e).or_default()+=1; } }
    let abe: Vec<(u32,u32)> = abeu.iter().filter(|&(_, &n)| n==1).map(|(&e,_)| e).collect();
    eprintln!("anterior dense boundary edges {}", abe.len());
    // shared boundary verts between D boundary and anterior dense boundary (should be 0 if we excluded hv)
    let abv: std::collections::HashSet<u32> = abe.iter().flat_map(|e| [e.0,e.1]).collect();
    let overlapv = v.iter().filter(|x| abv.contains(x)).count();
    eprintln!("D boundary verts also anterior dense boundary verts: {overlapv}");
}
