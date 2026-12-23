//! Probe: anterior body lattice around the registered vulva bed.
//! `cargo run --release -p foreplay-people --example vulva_bed_probe`

use foreplay_people::{Person, PersonRecipe};

fn main() {
    let recipe = if std::env::var_os("BED_W3").is_some() {
        PersonRecipe::woman(3, 1.50, 48.0)
    } else {
        PersonRecipe::woman(12, 1.66, 60.0)
    };
    let p = if let Some(name) = std::env::var_os("BED_PRESET") {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/people/presets")
            .join(format!("{}.fpbody", name.to_string_lossy()));
        foreplay_people::body_fit::BodyPreset::load(&path).unwrap().person(1).unwrap()
    } else {
        Person::new(&recipe).unwrap()
    };
    let h = p.rest_height();
    let [py, pz] = p.pelvic.pubic_landmark();
    println!("h {h:.4} y_pubis {py:.5} z_pubis {pz:.5}");
    let v = &p.body.rest_positions;
    let tris = p.triangles();
    println!("verts {} tris {}", v.len(), tris.len());
    let ylo = py - 0.045 * h;
    let yhi = py + 0.045 * h;
    let mut ids: Vec<usize> = (0..v.len())
        .filter(|&i| {
            let q = v[i];
            q[0].abs() < 0.06 && q[1] > ylo && q[1] < yhi && q[2] > pz - 0.05
        })
        .collect();
    ids.sort_by(|&a, &b| {
        let (pa, pb) = (v[a], v[b]);
        pa[1]
            .partial_cmp(&pb[1])
            .unwrap()
            .then(pa[0].partial_cmp(&pb[0]).unwrap())
    });
    println!("--- anterior body verts within |x|<45mm, t in +-20mm ({}):", ids.len());
    print!("{:>6} {:>9} {:>9} {:>9} | ", "id", "x_mm", "t_milli", "z_mm");
    println!("{:>9}", "dz_to_pub");
    for &i in &ids {
        let q = v[i];
        println!(
            "{:>6} {:>9.2} {:>9.3} {:>9.3} | {:>9.2}",
            i,
            q[0] * 1000.0,
            (q[1] - py) / h * 1000.0,
            q[2] * 1000.0,
            (q[2] - pz) * 1000.0
        );
    }
    let ins = |i: usize| ids.contains(&i);
    println!("--- anterior tris (all verts selected):");
    let mut rows = 0;
    for (ti, t) in tris.iter().enumerate() {
        if t.iter().all(|&i| ins(i as usize)) {
            let a = v[t[0] as usize];
            let b = v[t[1] as usize];
            let c = v[t[2] as usize];
            let n = [
                (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
                (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
                (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
            ];
            println!(
                "tri {ti:>5} [{:>5} {:>5} {:>5}] cx {:>7.2} cy_t {:>7.2} cz {:>7.2}  nz {:+.3} area {:>6.2} mm2",
                t[0], t[1], t[2], (a[0] + b[0] + c[0]) / 3.0 * 1000.0,
                ((a[1] + b[1] + c[1]) / 3.0 - py) / h * 1000.0,
                (a[2] + b[2] + c[2]) / 3.0 * 1000.0,
                n[2],
                0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() * 1e6
            );
            rows += 1;
        }
    }
    println!("count {rows}");
    if let Some(b) = &p.skin_bed {
        println!("=== skin_bed: verts {} tris {} hidden {} seam_hosts {}", b.vertex_count(), b.triangles.len(), b.hidden.len(), b.seam_hosts().len());
        let mut nh = 0usize;
        for i in 0..b.vertex_count() { if b.is_boundary(i) { nh += 1; } }
        println!("bed boundary verts {nh}");
        // bbox of patch
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        let (mut xl, mut xh) = (f32::MAX, f32::MIN);
        for q in &b.rest_positions { lo = lo.min(q[1]); hi = hi.max(q[1]); xl=xl.min(q[0]); xh=xh.max(q[0]); }
        println!("bed y t {:.3}..{:.3} x {:.2}..{:.2} mm", (lo-py)/h*1000.0, (hi-py)/h*1000.0, xl*1000.0, xh*1000.0);
        // gap of the 121x161 layer grid to the bed surface
        let g = &p.pelvic;
        let mut mn = f32::MAX; let mut mx = f32::MIN; let mut sum = 0.0f32; let mut cnt = 0; let mut below = 0;
        for j in 0..161 { for i in 0..121 {
            let q = g.rest_positions[j*121+i];
            if let Some(z) = b.height_at(q[0], q[1]) {
                let gap = (q[2] - z) * 1000.0;
                mn = mn.min(gap); mx = mx.max(gap); sum += gap; cnt += 1;
                if gap < -0.01 { below += 1; }
            }
        }}
        println!("layer-bed gap mm: min {mn:.3} max {mx:.3} mean {:.3} below {below} of {cnt}", sum/cnt as f32);
        let mut prev = f32::NAN;
        for k in 0..60 {
            let t = -0.013 + 0.0006 * k as f32;
            let y = py + t * h;
            if let Some(z) = b.height_at(0.0, y) {
                let dz = if prev.is_nan() { 0.0 } else { (z - prev) * 1000.0 };
                println!("   row t {:.4}: z {:.3}mm dz {:.3}mm", t, (z - pz) * 1000.0, dz);
                prev = z;
            }
        }
        // layer z along midline: looking for gradient jumps
        for j in (60..150).step_by(5) {
            let q = g.rest_positions[j*121+60];
            let q2 = g.rest_positions[(j+5)*121+60];
            println!("  layer j {} t {:.4} z {:.3} dz5 {:.3}mm dy {:.3}mm", j, (q[1]-py)/h, (q[2]-pz)*1000.0, (q2[2]-q[2])*1000.0, (q2[1]-q[1])*1000.0);
        }
        {
            let mut emax = 0.0f32; let mut emax_t = 0usize;
            for (ti, t) in b.triangles.iter().enumerate() {
                let a = b.rest_positions[t[0] as usize]; let bb = b.rest_positions[t[1] as usize]; let c = b.rest_positions[t[2] as usize];
                for &(p0, p1) in &[(a, bb), (bb, c), (c, a)] {
                    let mx = 0.5*(p0[0]+p1[0]); let my = 0.5*(p0[1]+p1[1]);
                    if let (Some(h), Some(s)) = (b.height_at(mx, my), b.surface_z(mx, my)) {
                        let e = (h-s).abs();
                        if e > emax { emax = e; emax_t = ti; }
                    }
                }
            }
            println!("max |height_at - surface_z| at dense edge midpoints: {:.4} mm (tri {emax_t})", emax*1000.0);
            // edge length stats
            let mut lmax = 0.0f32;
            for t in &b.triangles { for k in 0..3 { let a=b.rest_positions[t[k] as usize]; let q=b.rest_positions[t[(k+1)%3] as usize]; lmax = lmax.max(((a[0]-q[0]).powi(2)+(a[1]-q[1]).powi(2)+(a[2]-q[2]).powi(2)).sqrt()); } }
            println!("max dense edge length {:.3} mm", lmax*1000.0);
        }
        {
            let mut cnt = 0usize; let mut cmx = 0.0f32; let mut bad = 0usize;
            for i in 0..b.vertex_count() {
                if let Some(sv) = b.surface_z(b.rest_positions[i][0], b.rest_positions[i][1]) {
                    let e = (b.rest_positions[i][2] - sv).abs();
                    if e > 1e-4 { cnt += 1; cmx = cmx.max(e); if !b.is_boundary(i) { bad += 1; } }
                }
            }
            println!("vertex mismatch count {cnt} (non-boundary {bad}) max {:.4} mm", cmx*1000.0);
            // is tri 4189 next to the boundary?
            let t = b.triangles[4189];
            println!("tri 4189 [{},{},{}] boundary flags {:?}", t[0], t[1], t[2], t.map(|v| b.is_boundary(v as usize)));
        }
        for &j in &[0usize, 1, 80, 160] {
            let q = g.rest_positions[j*121+60];
            println!("row {j} q {:?} h_at {:?} surf {:?}", q, b.height_at(q[0], q[1]).map(|z| (z-q[2])*1000.0), b.surface_z(q[0], q[1]).map(|z| (z-q[2])*1000.0));
        }
        for &i in &[23usize, 60, 100] {
            let q = g.rest_positions[i];
            println!("j0 i{i} q {:?} h_at {:?} surf {:?}", q, b.height_at(q[0], q[1]).map(|z| (z-q[2])*1000.0), b.surface_z(q[0], q[1]).map(|z| (z-q[2])*1000.0));
        }
        // depth profile (same probe as the people gate)
        for &zmm in &[0.0f32, 4.0, 8.0, -4.0] {
            let y = py + foreplay_people::pelvic::vulva_t_for_shape(-0.0108 + zmm / (h * 1000.0)) * h;
            let j = (0..161).min_by(|&a, &b| (g.rest_positions[a * 121][1] - y).abs().total_cmp(&(g.rest_positions[b * 121][1] - y).abs())).unwrap();
            let row = &g.rest_positions[j * 121..(j + 1) * 121];
            let i4 = (0..121).min_by(|&a, &b| (row[a][0] - 0.0024 * h).abs().total_cmp(&(row[b][0] - 0.0024 * h).abs())).unwrap();
            println!("depth zmm {zmm}: {:.2} mm (row {j}, t {:.5})", (row[60][2] - row[i4][2]) * 1000.0, (row[60][1]-py)/h);
        }
        // height delta vs coarse at some points
        for &(xmm,tmm) in &[(0.0f32,0.0f32),(0.0,-0.0019),(0.0,-0.0034),(0.0,-0.0007),(0.0,0.005),(0.0,-0.008),(10.0,0.0),(25.0,0.0),(40.0,0.0),(0.0,0.010),(0.0,-0.012)] {
            let x = xmm*0.001; let y = py + tmm*h;
            println!("  h(x={xmm}mm,t={tmm}): {:?}", b.height_at(x,y).map(|z| format!("{:.3}mm", (z-pz)*1000.0)));
        }
    } else { println!("no skin_bed"); }
    // aperture loop membership (non-outer-boundary edges with one use)
    {
        let g = &p.pelvic;
        let nx = 121usize;
        let mut edges: std::collections::HashMap<(u32, u32), u32> = Default::default();
        for t in &g.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
            }
        }
        let border = |v: u32| { let v = v as usize; v < 121*161 && { let (i, j) = (v % nx, v / nx); i == 0 || i == nx-1 || j == 0 || j == 160 } };
        let mut loopv: Vec<u32> = Vec::new();
        for (&(a, b), &n) in &edges {
            if n == 1 && !(border(a) && border(b)) { loopv.push(a); loopv.push(b); }
        }
        loopv.sort_unstable(); loopv.dedup();
        println!("aperture loop verts {} members 1505 {} 1506 {} 1627 {}", loopv.len(), loopv.contains(&1505), loopv.contains(&1506), loopv.contains(&1627)); println!("loopv {:?}", &loopv[..loopv.len().min(60)]);
        for v in [1505usize, 1506, 1627] {
            let q = g.rest_positions[v];
            println!("  v{v} rest {:?} inloop {}", q, loopv.contains(&(v as u32)));
        }
        let (mut amin, mut ati) = (f32::MAX, 0usize);
        for (ti, t) in g.triangles.iter().enumerate() {
            let a = g.rest_positions[t[0] as usize]; let b = g.rest_positions[t[1] as usize]; let cc = g.rest_positions[t[2] as usize];
            let u = [b[0]-a[0], b[1]-a[1], b[2]-a[2]]; let w = [cc[0]-a[0], cc[1]-a[1], cc[2]-a[2]];
            let n = [u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]];
            let ar = (n[0]*n[0]+n[1]*n[1]+n[2]*n[2]).sqrt();
            if ar < amin { amin = ar; ati = ti; }
        }
        println!("min tri area {amin:e} at {ati} {:?}", g.triangles[ati]);
    }
    // Layer grid dump: the first 121*161 are the height field?
    let g = &p.pelvic;
    println!("pelvic verts {} tris {}", g.vertex_count(), g.triangle_count());
    let mut gids: Vec<usize> = (0..g.vertex_count())
        .filter(|&i| {
            let q = g.rest_positions[i];
            q[0].abs() < 0.02 && (q[1] - py).abs() < 0.012 * h
        })
        .collect();
    gids.sort_by(|&a, &b| {
        let (pa, pb) = (g.rest_positions[a], g.rest_positions[b]);
        pa[1]
            .partial_cmp(&pb[1])
            .unwrap()
            .then(pa[0].partial_cmp(&pb[0]).unwrap())
    });
    println!("--- pelvic verts near bed ({}):", gids.len());
    for &i in gids.iter().take(80) {
        let q = g.rest_positions[i];
        println!(
            "{:>6} x {:>8.2} t {:>8.3} z {:>9.3}",
            i,
            q[0] * 1000.0,
            (q[1] - py) / h * 1000.0,
            q[2] * 1000.0
        );
    }
}
