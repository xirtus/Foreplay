use foreplay_people::{Person, PersonRecipe};
use std::collections::HashMap;
fn main(){
    let p=Person::new(&PersonRecipe::woman(12,1.66,60.0)).unwrap();
    let b=p.perineum_bed.as_ref().unwrap();
    let (pairs,_)=count_self_intersections(&b.rest_positions,&b.triangles);
    eprintln!("TOTAL PAIRS {pairs}");
    let skin=p.animate(foreplay_people::Motion::Walk,0.3).unwrap();
    let (pp,_)=b.place(&skin);
    let (pairs2,_)=count_self_intersections(&pp,&b.triangles);
    eprintln!("WALK0.3 PAIRS {pairs2}");
    let mut maxd=0f32; for i in 0..pp.len() { if b.is_boundary(i) { let (tri,bary,_)=b.host_bind(i); let t=p.triangles()[tri as usize]; let mut q=[0f32;3]; for k in 0..3 { for c in 0..3 { q[c]+=bary[k]*skin[t[k] as usize][c]; } } let d=((pp[i][0]-q[0]).powi(2)+(pp[i][1]-q[1]).powi(2)+(pp[i][2]-q[2]).powi(2)).sqrt(); if d>maxd {maxd=d;} } }
    eprintln!("WALK boundary max err {:.3} mm", maxd*1000.0);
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
                            if pairs <= 60 {
                                let c0=[0,1,2].map(|k| (pos[t[k] as usize][k] + pos[t[(k+1)%3] as usize][k] + pos[t[(k+2)%3] as usize][k]) / 3.0);
                                let c1=[0,1,2].map(|k| (pos[u[k] as usize][k] + pos[u[(k+1)%3] as usize][k] + pos[u[(k+2)%3] as usize][k]) / 3.0);
                                eprintln!("SI pair {ti} c({:.2},{:.3},{:.2}) vs {tj} c({:.2},{:.3},{:.2})", c0[0]*1000.0, c0[1], c0[2]*1000.0, c1[0]*1000.0, c1[1], c1[2]*1000.0);
                            }
                        }
                    }
                }
            }
        }
    }
    (pairs, tris.len())
}
