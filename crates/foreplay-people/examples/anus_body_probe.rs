use foreplay_people::{Person, PersonRecipe};
use std::collections::HashMap;
fn main(){
    let p=Person::new(&PersonRecipe::woman(12,1.66,60.0)).unwrap();
    let b=p.perineum_bed.as_ref().unwrap();
    let skin=p.rest_skin();
    let tris=p.triangles();
    let mut hid2:Vec<bool>=vec![false;tris.len()];
    for &t in &b.hidden { hid2[t as usize]=true; }
    if let Some(ab)=p.skin_bed.as_ref() { for &t in &ab.hidden { hid2[t as usize]=true; } }
    // bed bbox
    let mut lo=[f32::MAX;3]; let mut hi=[f32::MIN;3];
    for q in &b.rest_positions { for k in 0..3 { lo[k]=lo[k].min(q[k]); hi[k]=hi[k].max(q[k]); } }
    let mut body:Vec<[u32;3]>=Vec::new();
    let mut base:Vec<[f32;3]>=Vec::new();
    for (ti,t) in tris.iter().enumerate() { if hid2[ti] {continue;} let a=skin[t[0] as usize]; let c=skin[t[1] as usize]; let d=skin[t[2] as usize];
        let mn=[a[0].min(c[0]).min(d[0]), a[1].min(c[1]).min(d[1]), a[2].min(c[2]).min(d[2])];
        let mx=[a[0].max(c[0]).max(d[0]), a[1].max(c[1]).max(d[1]), a[2].max(c[2]).max(d[2])];
        if mn[0]>hi[0]||mx[0]<lo[0]||mn[1]>hi[1]||mx[1]<lo[1]||mn[2]>hi[2]||mx[2]<lo[2] {continue;}
        let n=base.len() as u32; base.push(a); base.push(c); base.push(d); body.push([n,n+1,n+2]); }
    eprintln!("retained body tris near bed bbox: {}", body.len());
    let (pairs,_)=count_self_intersections(&b.rest_positions,&b.triangles);
    eprintln!("bed internal pairs {pairs}");
    // bed vs body: combine lists into one mesh
    let mut pos=b.rest_positions.clone(); let off=pos.len() as u32; pos.extend_from_slice(&base);
    let mut all=b.triangles.clone(); for t in &body { all.push([t[0]+off,t[1]+off,t[2]+off]); }
    // count only cross pairs: do custom quick function:
    let nbed=b.triangles.len();
    // use count_self_intersections on combined (includes internal too)
    let (tot,_)=count_self_intersections(&pos,&all);
    eprintln!("combined pairs {tot} => cross pairs {}", tot as i64 - 2*pairs as i64 + 0);
    // also count body-only
    let (bp,_)=count_self_intersections(&base,&body);
    eprintln!("body-only pairs {bp}");
    eprintln!("cross = {} - {} - {} = {}", tot, pairs, bp, tot as i64 - pairs as i64 - bp as i64);
    // diagnose: which bed tris cross which body tris (bbox prefilter + brute seg-tri via tiny helper)
    fn segtri(o:[f32;3], d:[f32;3], a:[f32;3], b:[f32;3], c:[f32;3])->bool{
        let e1=[b[0]-a[0],b[1]-a[1],b[2]-a[2]]; let e2=[c[0]-a[0],c[1]-a[1],c[2]-a[2]];
        let pv=[d[1]*e2[2]-d[2]*e2[1], d[2]*e2[0]-d[0]*e2[2], d[0]*e2[1]-d[1]*e2[0]];
        let det=e1[0]*pv[0]+e1[1]*pv[1]+e1[2]*pv[2]; if det.abs()<1e-16 {return false;}
        let inv=1.0/det; let tv=[o[0]-a[0],o[1]-a[1],o[2]-a[2]];
        let u=(tv[0]*pv[0]+tv[1]*pv[1]+tv[2]*pv[2])*inv; if !(1e-7..=1.0-1e-7).contains(&u){return false;}
        let q=[tv[1]*e1[2]-tv[2]*e1[1], tv[2]*e1[0]-tv[0]*e1[2], tv[0]*e1[1]-tv[1]*e1[0]];
        let v=(d[0]*q[0]+d[1]*q[1]+d[2]*q[2])*inv; if v<1e-7 || u+v>1.0-1e-7 {return false;}
        let t=(e2[0]*q[0]+e2[1]*q[1]+e2[2]*q[2])*inv; t>1e-6 && t<1.0-1e-6 }
    let mut shown=0; let mut cnt=0;
    for bt in &b.triangles { let ta=[b.rest_positions[bt[0] as usize],b.rest_positions[bt[1] as usize],b.rest_positions[bt[2] as usize]];
        let mut tlo=[f32::MAX;3]; let mut thi=[f32::MIN;3];
        for q in &ta { for k in 0..3 { tlo[k]=tlo[k].min(q[k]); thi[k]=thi[k].max(q[k]); } }
        for (bi,bt2) in body.iter().enumerate() { let tb=[base[bt2[0] as usize],base[bt2[1] as usize],base[bt2[2] as usize]];
            let mut blo=[f32::MAX;3]; let mut bhi=[f32::MIN;3];
            for q in &tb { for k in 0..3 { blo[k]=blo[k].min(q[k]); bhi[k]=bhi[k].max(q[k]); } }
            if tlo[0]>bhi[0]||blo[0]>thi[0]||tlo[1]>bhi[1]||blo[1]>thi[1]||tlo[2]>bhi[2]||blo[2]>thi[2] {continue;}
            let mut hit=false; for k in 0..3 { let o=ta[k]; let e=ta[(k+1)%3]; let d=[e[0]-o[0],e[1]-o[1],e[2]-o[2]]; if segtri(o,d,tb[0],tb[1],tb[2]) {hit=true;break;} let o2=tb[k]; let e2=tb[(k+1)%3]; let d2=[e2[0]-o2[0],e2[1]-o2[1],e2[2]-o2[2]]; if segtri(o2,d2,ta[0],ta[1],ta[2]) {hit=true;break;} }
            if hit { cnt+=1; if shown<50 { shown+=1; let c=[0,1,2].map(|k| (ta[0][k]+ta[1][k]+ta[2][k])/3.0);
                eprintln!("CROSS bed tri ({:.2},{:.4},{:.2}) body tri ({:.2},{:.4},{:.2})", c[0]*1000.0,c[1],c[2]*1000.0, (tb[0][0]+tb[1][0]+tb[2][0])/3.0*1000.0,(tb[0][1]+tb[1][1]+tb[2][1])/3.0,(tb[0][2]+tb[1][2]+tb[2][2])/3.0*1000.0); } } } }
    eprintln!("cross pairs direct count {cnt}");

}
pub fn count_self_intersections(pos: &[[f32; 3]], tris: &[[u32; 3]]) -> (usize, usize) {
    fn seg_tri(o: [f32; 3], d: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let pv = [
            d[1] * e2[2] - d[2] * e2[1],
            d[2] * e2[0] - d[0] * e2[2],
            d[0] * e2[1] - d[1] * e2[0],
        ];
        let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
        if det.abs() < 1e-16 {
            return false;
        }
        let inv = 1.0 / det;
        let tv = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
        let u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) * inv;
        if !(1e-7..=1.0 - 1e-7).contains(&u) {
            return false;
        }
        let q = [
            tv[1] * e1[2] - tv[2] * e1[1],
            tv[2] * e1[0] - tv[0] * e1[2],
            tv[0] * e1[1] - tv[1] * e1[0],
        ];
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        if v < 1e-7 || u + v > 1.0 - 1e-7 {
            return false;
        }
        let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
        t > 1e-6 && t < 1.0 - 1e-6
    }
    let cs = 0.005f32;
    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    let mut boxes = vec![[[0f32; 3]; 2]; tris.len()];
    for (ti, t) in tris.iter().enumerate() {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for &v in t {
            let q = pos[v as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        boxes[ti] = [lo, hi];
        for ix in (lo[0] / cs).floor() as i32..=(hi[0] / cs).floor() as i32 {
            for iy in (lo[1] / cs).floor() as i32..=(hi[1] / cs).floor() as i32 {
                for iz in (lo[2] / cs).floor() as i32..=(hi[2] / cs).floor() as i32 {
                    grid.entry((ix, iy, iz)).or_default().push(ti as u32);
                }
            }
        }
    }
    let mut pairs = 0usize;
    for (ti, t) in tris.iter().enumerate() {
        let [lo, hi] = boxes[ti];
        for ix in (lo[0] / cs).floor() as i32..=(hi[0] / cs).floor() as i32 {
            for iy in (lo[1] / cs).floor() as i32..=(hi[1] / cs).floor() as i32 {
                for iz in (lo[2] / cs).floor() as i32..=(hi[2] / cs).floor() as i32 {
                    let Some(v) = grid.get(&(ix, iy, iz)) else { continue };
                    for &tj in v {
                        let tj = tj as usize;
                        if tj <= ti {
                            continue;
                        }
                        let u = tris[tj];
                        if t.iter().any(|x| u.contains(x)) {
                            continue;
                        }
                        let [b0, b1] = boxes[tj];
                        if lo[0] > b1[0] || b0[0] > hi[0] || lo[1] > b1[1] || b0[1] > hi[1] || lo[2] > b1[2] || b0[2] > hi[2] {
                            continue;
                        }
                        let a = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
                        let bb = [pos[u[0] as usize], pos[u[1] as usize], pos[u[2] as usize]];
                        let mut hit = false;
                        for k in 0..3 {
                            let o = a[k];
                            let e = a[(k + 1) % 3];
                            let d = [e[0] - o[0], e[1] - o[1], e[2] - o[2]];
                            if seg_tri(o, d, bb[0], bb[1], bb[2]) {
                                hit = true;
                                break;
                            }
                            let o = bb[k];
                            let e = bb[(k + 1) % 3];
                            let d = [e[0] - o[0], e[1] - o[1], e[2] - o[2]];
                            if seg_tri(o, d, a[0], a[1], a[2]) {
                                hit = true;
                                break;
                            }
                        }
                        if hit {
                            pairs += 1;
                        }
                    }
                }
            }
        }
    }
    (pairs, tris.len())
}
