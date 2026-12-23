// Probe: quantify rest-surface C0/C1 continuity of the pelvic layer across
// host-triangle bind boundaries.
// cargo run --release -p foreplay-people --example bind_continuity_probe

use foreplay_people::{Person, PersonRecipe};

const NX: usize = 121;
const NY: usize = 161;

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = len(a).max(1e-30);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn main() {
    let recipe = PersonRecipe::woman(12, 1.66, 60.0);
    let p = Person::new(&recipe).unwrap();
    let g = &p.pelvic;
    let v = &g.rest_positions;
    let skin = p.rest_skin();
    let (placed, _) = g.place(&skin);
    let mut emax = 0.0f32;
    for i in 0..v.len() {
        emax = emax.max(len(sub(placed[i], v[i])));
    }
    println!("place(rest) max err {emax:.3e} m, verts {}", v.len());
    println!("skin_bed: {}", p.skin_bed.is_some());

    let mut tris = std::collections::BTreeSet::new();
    let mut anchors = std::collections::BTreeSet::new();
    for i in 0..NX * NY {
        let (t, _, _) = g.host_bind(i);
        tris.insert(t);
        anchors.insert(g.anchor_vertex(i));
    }
    println!("distinct host tris {} anchors {}", tris.len(), anchors.len());

    // Grid sheet triangle orientation: cell (i,j) has corners a=(i,j),b=(i+1,j),c=(i,j+1), d=(i+1,j+1)
    // Use face normals of two triangles per cell, build edge dihedral angles for
    // interior grid edges (horizontal: between row j-1 and j; vertical between col i-1 and i).
    let cell_normal = |i: usize, j: usize| -> Option<[f32; 3]> {
        if i + 1 >= NX || j + 1 >= NY {
            return None;
        }
        // average the two cell triangle normals
        let a = v[j * NX + i];
        let b = v[j * NX + i + 1];
        let c = v[(j + 1) * NX + i];
        let d = v[(j + 1) * NX + i + 1];
        let n1 = cross(sub(b, a), sub(d, a));
        let n2 = cross(sub(d, a), sub(c, a));
        if len(n1) < 1e-18 || len(n2) < 1e-18 {
            return None;
        }
        Some(unit([n1[0] + n2[0], n1[1] + n2[1], n1[2] + n2[2]]))
    };

    let angle = |a: [f32; 3], b: [f32; 3]| -> f32 { dot(a, b).clamp(-1.0, 1.0).acos().to_degrees() };

    let (mut all_v, mut bnd_v, mut all_h, mut bnd_h) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let anchor_at = |i: usize, j: usize| -> u32 { g.anchor_vertex(j * NX + i) };
    let tri_at = |i: usize, j: usize| -> u32 { g.host_bind(j * NX + i).0 };

    for j in 1..NY - 1 {
        for i in 0..NX - 1 {
            // vertical edge between cell (i, j-1)? Simpler: compare cell normals above/below
            // the horizontal edge from (i,j) to (i+1,j): cells (i,j-1) and (i,j)
            if j == 0 {
                continue;
            }
            let (Some(a), Some(b)) = (cell_normal(i, j - 1), cell_normal(i, j)) else {
                continue;
            };
            let ang = angle(a, b);
            let diff_anchor = anchor_at(i, j) != anchor_at(i, j - 1) || anchor_at(i + 1, j) != anchor_at(i + 1, j - 1);
            let diff_tri = tri_at(i, j) != tri_at(i, j - 1) || tri_at(i + 1, j) != tri_at(i + 1, j - 1);
            all_h.push(ang);
            if diff_anchor || diff_tri {
                bnd_h.push(ang);
            }
        }
    }
    for j in 0..NY - 1 {
        for i in 1..NX - 1 {
            let (Some(a), Some(b)) = (cell_normal(i - 1, j), cell_normal(i, j)) else {
                continue;
            };
            let ang = angle(a, b);
            let diff_anchor = anchor_at(i, j) != anchor_at(i - 1, j) || anchor_at(i, j + 1) != anchor_at(i - 1, j + 1);
            let diff_tri = tri_at(i, j) != tri_at(i - 1, j) || tri_at(i, j + 1) != tri_at(i - 1, j + 1);
            all_v.push(ang);
            if diff_anchor || diff_tri {
                bnd_v.push(ang);
            }
        }
    }

    fn pct(v: &mut Vec<f32>, ps: &[f32]) -> Vec<f32> {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ps.iter()
            .map(|&p| v[(((v.len() - 1) as f32 * p).round()) as usize])
            .collect()
    }
    let ps = [0.5, 0.9, 0.95, 0.99, 1.0];
    println!("dihedral deg across horizontal grid edges (top-to-bottom): all n={} p50/p90/p95/p99/max {:?}", all_h.len(), pct(&mut all_h.clone(), &ps));
    println!("  host-boundary horizontal edges n={} {:?}", bnd_h.len(), pct(&mut bnd_h.clone(), &ps));
    println!("dihedral deg across vertical grid edges (left-right): all n={} {:?}", all_v.len(), pct(&mut all_v.clone(), &ps));
    println!("  host-boundary vertical edges n={} {:?}", bnd_v.len(), pct(&mut bnd_v.clone(), &ps));

    // Top crease edges: print vertical-edge angles above 10 deg with i,j and anchor transition.
    let mut top: Vec<(f32, usize, usize)> = Vec::new();
    for (i, j) in (1..NX - 1).flat_map(|i| (0..NY - 1).map(move |j| (i, j))) {
        let (Some(a), Some(b)) = (cell_normal(i - 1, j), cell_normal(i, j)) else {
            continue;
        };
        top.push((angle(a, b), i, j));
    }
    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut shown = 0;
    for &(ang, i, j) in &top {
        if ang < 8.0 || shown >= 20 {
            break;
        }
        shown += 1;
        println!(
            "  crease vert i={i} j={j} ang={ang:.2} anchors {}->{} tris {}->{}",
            anchor_at(i - 1, j), anchor_at(i, j), tri_at(i - 1, j), tri_at(i, j)
        );
    }

    // Column-wise: max vertical-edge angle at each i, count > 5 deg.
    let mut percol = vec![0usize; NX];
    let mut percolmax = vec![0f32; NX];
    let mut percol_change = vec![0usize; NX];
    let mut percol_tri_change = vec![0usize; NX];
    let mut percol_big_bnd = vec![0usize; NX];
    let mut percol_big_nonbnd = vec![0usize; NX];
    let mut percol_ang_bnd = Vec::new();
    let mut percol_ang_nonbnd = Vec::new();
    for i in 1..NX - 1 {
        for j in 0..NY - 1 {
            let ac = anchor_at(i - 1, j) != anchor_at(i, j) || anchor_at(i - 1, j + 1) != anchor_at(i, j + 1);
            let tc = tri_at(i - 1, j) != tri_at(i, j) || tri_at(i - 1, j + 1) != tri_at(i, j + 1);
            if ac {
                percol_change[i] += 1;
            }
            if tc {
                percol_tri_change[i] += 1;
            }
            if let (Some(a), Some(b)) = (cell_normal(i - 1, j), cell_normal(i, j)) {
                let ang = angle(a, b);
                if ang > 5.0 {
                    percol[i] += 1;
                }
                percolmax[i] = percolmax[i].max(ang);
                if ac || tc {
                    percol_ang_bnd.push(ang);
                    if ang > 5.0 {
                        percol_big_bnd[i] += 1;
                    }
                } else {
                    percol_ang_nonbnd.push(ang);
                    if ang > 5.0 {
                        percol_big_nonbnd[i] += 1;
                    }
                }
            }
        }
    }
    println!("per-column: i anchor_changes tri_changes n>5deg max, big@bnd, big@nonbnd:");
    for i in 0..NX {
        if percol[i] > 0 || percolmax[i] > 3.0 || percol_change[i] > 0 {
            println!(
                "  i={i} an={} tri={} n={} max={:.2} bnd={} nonbnd={}",
                percol_change[i], percol_tri_change[i], percol[i], percolmax[i], percol_big_bnd[i], percol_big_nonbnd[i]
            );
        }
    }
    println!(
        "host-boundary vertical edges dihedral all n={} p50/p90/p95/p99/max {:?}",
        percol_ang_bnd.len(),
        pct(&mut percol_ang_bnd.clone(), &ps)
    );
    println!(
        "non-boundary vertical edges dihedral all n={} {:?}",
        percol_ang_nonbnd.len(),
        pct(&mut percol_ang_nonbnd.clone(), &ps)
    );

    // ---- mean dihedral per column/row (blocks stand out as big means) ----
    {
        let mut colsum = vec![0f64; NX];
        let mut coln = vec![0usize; NX];
        let mut rowsum = vec![0f64; NY];
        let mut rown = vec![0usize; NY];
        for i in 1..NX - 1 {
            for j in 0..NY - 1 {
                if let (Some(a), Some(b)) = (cell_normal(i - 1, j), cell_normal(i, j)) {
                    colsum[i] += angle(a, b) as f64;
                    coln[i] += 1;
                }
            }
        }
        for j in 1..NY - 1 {
            for i in 0..NX - 1 {
                if let (Some(a), Some(b)) = (cell_normal(i, j - 1), cell_normal(i, j)) {
                    rowsum[j] += angle(a, b) as f64;
                    rown[j] += 1;
                }
            }
        }
        let mut cols: Vec<(f64, usize)> = (0..NX).map(|i| (if coln[i]>0 {colsum[i]/coln[i] as f64} else {0.0}, i)).collect();
        cols.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap());
        println!("top columns by mean vertical-edge dihedral (deg):");
        for (m,i) in cols.iter().take(24) { println!("  col {i} mean {m:.2}"); }
        let mut rows: Vec<(f64, usize)> = (0..NY).map(|j| (if rown[j]>0 {rowsum[j]/rown[j] as f64} else {0.0}, j)).collect();
        rows.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap());
        println!("top rows by mean horizontal-edge dihedral (deg):");
        for (m,j) in rows.iter().take(24) { println!("  row {j} mean {m:.2}"); }
    }

    // ---- bed footprint coverage across the grid -------------------------
    if let Some(bed) = &p.skin_bed {
        let mut inside = 0usize;
        let mut rowcov = vec![0usize; NY];
        let mut colcov = vec![0usize; NX];
        for j in 0..NY {
            for i in 0..NX {
                let q = v[j * NX + i];
                if bed.surface_z(q[0], q[1]).is_some() {
                    inside += 1;
                    rowcov[j] += 1;
                    colcov[i] += 1;
                }
            }
        }
        println!("bed.surface_z coverage: {inside}/{}", NX*NY);
        println!("  row coverage min/max: {} {}", rowcov.iter().min().unwrap(), rowcov.iter().max().unwrap());
        print!("  rows with partial coverage: ");
        for j in 0..NY { if rowcov[j] > 0 && rowcov[j] < NX { print!("{}:{} ", j, rowcov[j]); } }
        println!();
    }

    // ---- C0 steps: adjacent grid z differences --------------------------
    let mut dz_v = Vec::new();
    let mut dz_h = Vec::new();
    for j in 0..NY {
        for i in 0..NX - 1 {
            let d = (v[j * NX + i + 1][2] - v[j * NX + i][2]).abs();
            dz_v.push((d, i, j));
        }
    }
    for j in 0..NY - 1 {
        for i in 0..NX {
            let d = (v[(j + 1) * NX + i][2] - v[j * NX + i][2]).abs();
            dz_h.push((d, i, j));
        }
    }
    let mut s1: Vec<&(f32, usize, usize)> = dz_v.iter().collect();
    s1.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("top horizontal-neighbour |dz| (i,j):");
    for &&(d, i, j) in s1.iter().take(15) {
        println!("  dc {d:.4} mm i={i} j={j}", d = d * 1000.0);
    }
    let mut s2: Vec<&(f32, usize, usize)> = dz_h.iter().collect();
    s2.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("top vertical-neighbour |dz| (i,j):");
    for &&(d, i, j) in s2.iter().take(15) {
        println!("  dz {d:.4} mm i={i} j={j}", d = d * 1000.0);
    }
    for &j0 in &[100usize, 80, 60, 120] {
        print!("row {j0} z(mm) col 0..45:");
        for i in 0..46 {
            print!(" {:.3}", v[j0 * NX + i][2] * 1000.0);
        }
        println!();
        print!("row {j0} dz step (x1e3 mm):");
        for i in 0..45 {
            let d = (v[j0 * NX + i + 1][2] - v[j0 * NX + i][2]) * 1e6;
            print!(" {:.2}", d);
        }
        println!();
    }

    // ---- row 80 runs and per-edge dihedral around boundaries -----------
    for &j0 in &[40usize, 60, 80, 100, 120] {
        print!("row {j0} anchor runs:");
        let mut a = anchor_at(0, j0);
        for i in 1..NX {
            let b = anchor_at(i, j0);
            if b != a {
                print!(" | {}", i);
                a = b;
            }
        }
        print!("  tri runs:");
        let mut a = tri_at(0, j0);
        for i in 1..NX {
            let b = tri_at(i, j0);
            if b != a {
                print!(" | {}", i);
                a = b;
            }
        }
        println!();
        for i in 1..NX - 1 {
            let ac = anchor_at(i - 1, j0) != anchor_at(i, j0) || anchor_at(i - 1, j0 + 1) != anchor_at(i, j0 + 1);
            let tc = tri_at(i - 1, j0) != tri_at(i, j0) || tri_at(i - 1, j0 + 1) != tri_at(i, j0 + 1);
            if ac || tc {
                if let (Some(a), Some(b)) = (cell_normal(i - 1, j0), cell_normal(i, j0)) {
                    let ang = angle(a, b);
                    if ang > 3.0 {
                        println!("   row {j0} boundary i={i} ang={ang:.2} anchor{} tri{}", ac, tc);
                    }
                }
            }
        }
    }

    for &j0 in &[60usize, 80, 100, 120, 140] {
        print!("ZCROW {j0}");
        for i in 0..NX { print!(" {:.6}", v[j0 * NX + i][2] * 1e6); }
        println!();
    }

    // ---- neutral render surface = place(animate(Idle,0)) -------------
    {
        use foreplay_people::Motion;
        let idle = p.animate(Motion::Idle, 0.0).unwrap();
        let (gp, _) = g.place(&idle);
        let mut dmax = 0.0f32;
        let mut disps = Vec::new();
        for i in 0..v.len() {
            let d = len(sub(gp[i], v[i]));
            dmax = dmax.max(d);
            disps.push(d);
        }
        disps.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "Idle(0) vs rest: max {:.3} mm p50 {:.4} mm p95 {:.4} mm",
            dmax * 1000.0,
            disps[disps.len() / 2] * 1000.0,
            disps[disps.len() * 95 / 100] * 1000.0
        );
        let cn = |pos: &[[f32; 3]], i: usize, j: usize| -> Option<[f32; 3]> {
            if i + 1 >= NX || j + 1 >= NY {
                return None;
            }
            let a = pos[j * NX + i];
            let b = pos[j * NX + i + 1];
            let c = pos[(j + 1) * NX + i];
            let d = pos[(j + 1) * NX + i + 1];
            let n1 = cross(sub(b, a), sub(d, a));
            let n2 = cross(sub(d, a), sub(c, a));
            if len(n1) < 1e-18 || len(n2) < 1e-18 {
                return None;
            }
            Some(unit([n1[0] + n2[0], n1[1] + n2[1], n1[2] + n2[2]]))
        };
        for (name, pos) in [("rest", v.as_slice()), ("idle", gp.as_slice())] {
            let mut vb = Vec::new();
            let mut vn = Vec::new();
            let mut hb = Vec::new();
            let mut hn = Vec::new();
            for i in 1..NX - 1 {
                for j in 0..NY - 1 {
                    let bnd = anchor_at(i - 1, j) != anchor_at(i, j)
                        || anchor_at(i - 1, j + 1) != anchor_at(i, j + 1)
                        || tri_at(i - 1, j) != tri_at(i, j)
                        || tri_at(i - 1, j + 1) != tri_at(i, j + 1);
                    if let (Some(a), Some(b)) = (cn(pos, i - 1, j), cn(pos, i, j)) {
                        let ang = angle(a, b);
                        if bnd { vb.push(ang) } else { vn.push(ang) }
                    }
                }
            }
            for j in 1..NY - 1 {
                for i in 0..NX - 1 {
                    let bnd = anchor_at(i, j - 1) != anchor_at(i, j)
                        || anchor_at(i + 1, j - 1) != anchor_at(i + 1, j)
                        || tri_at(i, j - 1) != tri_at(i, j)
                        || tri_at(i + 1, j - 1) != tri_at(i + 1, j);
                    if let (Some(a), Some(b)) = (cn(pos, i, j - 1), cn(pos, i, j)) {
                        let ang = angle(a, b);
                        if bnd { hb.push(ang) } else { hn.push(ang) }
                    }
                }
            }
            println!("macro[{name}] vertical: bound n={} {:?} | nonbound n={} {:?}",
                vb.len(), pct(&mut vb.clone(), &[0.5,0.95,0.99]), vn.len(), pct(&mut vn.clone(), &[0.5,0.95,0.99]));
            println!("macro[{name}] horiz: bound n={} {:?} | nonbound n={} {:?}",
                hb.len(), pct(&mut hb.clone(), &[0.5,0.95,0.99]), hn.len(), pct(&mut hn.clone(), &[0.5,0.95,0.99]));
            let ngt = |v: &[f32], t: f32| v.iter().filter(|&&a| a > t).count();
            println!("macro[{name}] >10deg bound: v {} h {} | nonbound: v {} h {}",
                ngt(&vb,10.0), ngt(&hb,10.0), ngt(&vn,10.0), ngt(&hn,10.0));
        }
    }

    // ---- posed tangent discontinuity across anchor boundaries ----------
    {
        use foreplay_people::PoseSpec;
        let mut spec = PoseSpec::rest();
        spec.rotate_sym("femur", [1.0, 0.0, 0.0], -45.0);
        let skin = p.pose(&spec).unwrap();
        let (gp, _) = g.place(&skin);
        let cn2 = |pos: &[[f32; 3]], i: usize, j: usize| -> Option<[f32; 3]> {
            if i + 1 >= NX || j + 1 >= NY {
                return None;
            }
            let a = pos[j * NX + i];
            let b = pos[j * NX + i + 1];
            let c = pos[(j + 1) * NX + i];
            let d = pos[(j + 1) * NX + i + 1];
            let n1 = cross(sub(b, a), sub(d, a));
            let n2 = cross(sub(d, a), sub(c, a));
            if len(n1) < 1e-18 || len(n2) < 1e-18 {
                return None;
            }
            Some(unit([n1[0] + n2[0], n1[1] + n2[1], n1[2] + n2[2]]))
        };
        let mut vb = Vec::new();
        let mut vn = Vec::new();
        let mut hb = Vec::new();
        let mut hn = Vec::new();
        for i in 1..NX - 1 {
            for j in 0..NY - 1 {
                let bnd = anchor_at(i - 1, j) != anchor_at(i, j)
                    || anchor_at(i - 1, j + 1) != anchor_at(i, j + 1)
                    || tri_at(i - 1, j) != tri_at(i, j)
                    || tri_at(i - 1, j + 1) != tri_at(i, j + 1);
                if let (Some(a), Some(b)) = (cn2(&gp, i - 1, j), cn2(&gp, i, j)) {
                    let ang = angle(a, b);
                    if bnd { vb.push(ang) } else { vn.push(ang) }
                }
            }
        }
        for j in 1..NY - 1 {
            for i in 0..NX - 1 {
                let bnd = anchor_at(i, j - 1) != anchor_at(i, j)
                    || anchor_at(i + 1, j - 1) != anchor_at(i + 1, j)
                    || tri_at(i, j - 1) != tri_at(i, j)
                    || tri_at(i + 1, j - 1) != tri_at(i + 1, j);
                if let (Some(a), Some(b)) = (cn2(&gp, i, j - 1), cn2(&gp, i, j)) {
                    let ang = angle(a, b);
                    if bnd { hb.push(ang) } else { hn.push(ang) }
                }
            }
        }
        // is the host skin rigid on the layer's bind triangles?
        let mut worst_ratio = (0.0f32, 1.0f32);
        let all_tris = p.triangles();
        let mut seen = std::collections::BTreeSet::new();
        for i in 0..g.vertex_count() {
            let (ht, _, _) = g.host_bind(i);
            seen.insert(ht);
        }
        for &ht in &seen {
            let t = all_tris[ht as usize];
            let hv = [t[0] as usize, t[1] as usize, t[2] as usize];
            for e in [(0, 1), (1, 2), (2, 0)] {
                let r = len(sub(p.body.rest_positions[hv[e.1]], p.body.rest_positions[hv[e.0]]));
                let q = len(sub(skin[hv[e.1]], skin[hv[e.0]]));
                let ra = q / r.max(1e-9);
                worst_ratio.0 = worst_ratio.0.max((ra - 1.0).abs());
                worst_ratio.1 = worst_ratio.1.min(ra);
            }
        }
        println!("host-bind tris: {} edge length ratio min {} worst |ratio-1| {}", seen.len(), worst_ratio.1, worst_ratio.0);
        println!("POSE hip_flex45 vertical: bound n={} {:?} | nonbound n={} {:?}",
            vb.len(), pct(&mut vb, &[0.5,0.9,0.95,0.99]), vn.len(), pct(&mut vn, &[0.5,0.9,0.95,0.99]));
        println!("POSE hip_flex45 horiz: bound n={} {:?} | nonbound n={} {:?}",
            hb.len(), pct(&mut hb, &[0.5,0.9,0.95,0.99]), hn.len(), pct(&mut hn, &[0.5,0.9,0.95,0.99]));
    }

    // Row-wise max horizontal-edge angle
    let mut perrowmax = vec![0f32; NY];
    for j in 1..NY - 1 {
        for i in 0..NX - 1 {
            if let (Some(a), Some(b)) = (cell_normal(i, j - 1), cell_normal(i, j)) {
                perrowmax[j] = perrowmax[j].max(angle(a, b));
            }
        }
    }
    println!("per-row max horizontal-edge angle > 5deg:");
    for (j, &m) in perrowmax.iter().enumerate() {
        if m > 5.0 {
            println!("  j={j} max={:.2}", m);
        }
    }
}

#[allow(dead_code)]
fn unused_marker() {}
