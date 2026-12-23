//! Print the registered vulva landmark table from the built layer.
use foreplay_people::{Person, PersonRecipe};
fn main() {
    let p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let h = p.rest_height();
    let [yp, zp] = p.pelvic.pubic_landmark();
    let v = &p.pelvic.rest_positions;
    let nx = 121usize;
    let grid = v.len().min(nx * 161);
    println!("verts {} tris {} h {h:.5} y_pubis {yp:.5} z_pubis {zp:.5}", v.len(), p.pelvic.triangles.len());
    let (mut ymin, mut ymax) = (f32::MAX, f32::MIN);
    for q in &v[..grid] { ymin = ymin.min(q[1]); ymax = ymax.max(q[1]); }
    println!("grid y {ymin:.5}..{ymax:.5}  t {:.4}..{:.4}", (ymin-yp)/h, (ymax-yp)/h);
    for &(nm, t) in &[("glans", -0.0007f32), ("introitus", -0.0019), ("fourchette", -0.0034), ("top+0.01", 0.01)] {
        let y = yp + t * h;
        let j = (0..161).min_by(|&a, &b| (v[a * nx + 1][1] - y).abs().total_cmp(&(v[b * nx + 1][1] - y).abs())).unwrap();
        let q = v[j * nx + 60];
        println!("{nm:10} t {t:+.4} row {j:3} y {:.5} z {:.5} (t_actual {:.4})", q[1], q[2], (q[1]-yp)/h);
    }
    // boundary count: edges used once
    use std::collections::HashMap;
    let mut e: HashMap<(u32,u32),u32> = HashMap::new();
    for t in &p.pelvic.triangles { for k in 0..3 { let a=t[k]; let b=t[(k+1)%3]; *e.entry(if a<b{(a,b)}else{(b,a)}).or_insert(0)+=1; } }
    println!("boundary edges {}", e.values().filter(|&&n| n==1).count());
    // seam: boundary vertices not on the outer grid rim
    let mut bset = std::collections::BTreeSet::new();
    for (&(a,b),&n) in &e { if n==1 { bset.insert(a); bset.insert(b); } }
    let inner: Vec<u32> = bset.iter().copied().filter(|&i| { let i=i as usize; !(i<grid && (i%nx==0||i%nx==nx-1||i/nx==0||i/nx==160)) }).collect();
    let (mut c, mut n) = ([0f32;3], 0f32);
    let (mut y0,mut y1)=(f32::MAX,f32::MIN); let (mut z0,mut z1)=(f32::MAX,f32::MIN);
    for &i in &inner { let q=v[i as usize]; for k in 0..3 { c[k]+=q[k]; } n+=1.0; y0=y0.min(q[1]); y1=y1.max(q[1]); z0=z0.min(q[2]); z1=z1.max(q[2]); }
    println!("inner boundary verts {} centre ({:.5},{:.5},{:.5}) yspan {:.2}mm zspan {:.2}mm", inner.len(), c[0]/n,c[1]/n,c[2]/n,(y1-y0)*1000.0,(z1-z0)*1000.0);
    println!("expected seam centre y {:.5} (t -0.0019)", yp-0.0019*h);
    let tm = foreplay_people::pelvic::vulva_t_for_shape(-0.0158);
    let ym = yp + tm * h;
    let jm = (0..161).min_by(|&a,&b| (v[a*nx][1]-ym).abs().total_cmp(&(v[b*nx][1]-ym).abs())).unwrap();
    let vid = (jm*nx+60) as u32;
    let used = p.pelvic.triangles.iter().filter(|t| t.contains(&vid)).count();
    let mut usedrow = 0;
    for i in 0..nx { let vv=(jm*nx+i) as u32; usedrow += p.pelvic.triangles.iter().filter(|t| t.contains(&vv)).count(); }
    println!("meatus shape -0.0158 -> t {tm:.5} row {jm} y {:.5} z {:.5}; vertex used by {used} tris, row total {usedrow}", v[jm*nx+60][1], v[jm*nx+60][2]);
}
