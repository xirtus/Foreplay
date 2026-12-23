use foreplay_people::basis::Basis;
use foreplay_people::pelvic::vulva_t_for_shape;
fn cross(a:[f32;3],b:[f32;3])->[f32;3]{[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
fn dot(a:[f32;3],b:[f32;3])->f32{a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}
fn sub(a:[f32;3],b:[f32;3])->[f32;3]{[a[0]-b[0],a[1]-b[1],a[2]-b[2]]}
fn front_z(skin:&[[f32;3]],tris:&[[u32;3]],x:f32,y:f32)->Option<f32>{
    let o=[x,y,4.0f32]; let d=[0.0f32,0.0,-1.0]; let mut best=f32::MAX;
    for t in tris { let (a,b,c)=(skin[t[0] as usize],skin[t[1] as usize],skin[t[2] as usize]);
        let (e1,e2)=(sub(b,a),sub(c,a)); let pv=cross(d,e2); let det=dot(e1,pv); if det.abs()<1e-14{continue;}
        let inv=1.0/det; let tv=sub(o,a); let u=dot(tv,pv)*inv; if !(-1e-5..=1.00001).contains(&u){continue;}
        let qv=cross(tv,e1); let v=dot(d,qv)*inv; if v< -1e-5||u+v>1.00001{continue;}
        let dist=dot(e2,qv)*inv; if dist<=0.0{continue;} let n=cross(e1,e2); if n[2]<=0.0{continue;}
        if dist<best{best=dist;} }
    if best==f32::MAX{None}else{Some(o[2]-best)}
}
use foreplay_people::{Person, PersonRecipe};
fn main() {
    let p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let h = p.rest_height();
    let yp = p.pelvic.pubic_landmark()[0];
    let nx = 121usize;
    let v = &p.pelvic.rest_positions[..161 * nx];
    println!("h {h:.5} yp {yp:.5}");
    for &(zmm, target) in &[(0.0f32, 6.7f32), (4.0, 4.4), (8.0, 1.7), (-4.0, 8.0)] {
        let s = -0.0108 + zmm / (h * 1000.0);
        let t = vulva_t_for_shape(s);
        let y = yp + t * h;
        let j = (0..161).min_by(|&a, &b| (v[a * nx + 1][1] - y).abs().total_cmp(&(v[b * nx + 1][1] - y).abs())).unwrap();
        let row = &v[j * nx..(j + 1) * nx];
        let i4 = (0..nx).min_by(|&a, &b| (row[a][0] - 0.0024 * h).abs().total_cmp(&(row[b][0] - 0.0024 * h).abs())).unwrap();
        let mid = row[60][2];
        let side = row[i4][2];
        // interpolate to the exact registered t between the two bounding rows
        let j2 = if v[j * nx + 60][1] < y { (j + 1).min(160) } else { j.saturating_sub(1) };
        let y1 = v[j * nx + 60][1]; let y2 = v[j2 * nx + 60][1];
        let f = if (y2 - y1).abs() > 1e-9 { ((y - y1) / (y2 - y1)).clamp(0.0, 1.0) } else { 0.0 };
        let row2 = &v[j2 * nx..(j2 + 1) * nx];
        let i42 = (0..nx).min_by(|&a, &b| (row2[a][0] - 0.0024 * h).abs().total_cmp(&(row2[b][0] - 0.0024 * h).abs())).unwrap();
        let mid_i = mid + f * (row2[60][2] - mid);
        let side_i = side + f * (row2[i42][2] - side);
        println!("zmm {zmm:+.1} target {target:.1} s {s:.5} t {t:.5} row {j} y {:.5} mid {:.5} side {:.5} (x {:.5}) diff {:.2}mm = {:.2}mm (interp)", row[60][1], mid, side, row[i4][0], (mid-side)*1000.0, (mid_i-side_i)*1000.0);
    }
    let yp2 = p.pelvic.pubic_landmark()[0];
    let h2 = p.rest_height();
    let mut xs: Vec<f32> = p.body.rest_positions.iter().filter(|q| q[1] > yp2 - 0.004*h2 && q[1] < yp2 + 0.014*h2 && q[2] > 0.04).map(|q| q[0].abs()).collect();
    xs.sort_by(|a,b| a.total_cmp(b)); xs.dedup_by(|a,b| (*a-*b).abs()<1e-6);
    let tris = Basis::builtin().triangles.clone();
    let skin = p.rest_skin();
    for &yy in &[0.84045f32, 0.83983] {
        for &xx in &[0.0f32,0.002,0.003,0.00417,0.005,0.008] {
            println!("skin z at y {yy} x {xx:.5}: {:?}", front_z(&skin,&tris,xx,yy).map(|z| (z*1e5).round()/1e5));
        }
    }
    println!("body verts in recess zone: {} unique |x|: {:?}", xs.len(), xs.iter().map(|x| (x*1000.0).round()).collect::<Vec<_>>());
    let mut pts: Vec<(f32,f32,f32)> = p.body.rest_positions.iter().filter(|q| q[1] > yp2 - 0.004*h2 && q[1] < yp2 + 0.014*h2 && q[2] > 0.04).map(|q| ((q[0]*1000.0).round()/1000.0,(q[1]*10000.0).round()/10000.0,(q[2]*10000.0).round()/10000.0)).collect();
    pts.sort_by(|a,b| b.0.abs().total_cmp(&a.0.abs()).then(a.1.total_cmp(&b.1)));
    for q in pts.iter().take(45) { println!("  body x {:+.3} y {:.4} z {:.4}", q.0, q.1, q.2); }
}
#[allow(dead_code)]
fn xs() {}
