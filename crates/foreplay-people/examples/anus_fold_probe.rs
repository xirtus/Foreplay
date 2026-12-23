// Count xz-projection folds in the hidden block.
use foreplay_people::{Person, PersonRecipe};
use std::collections::HashMap;
fn main(){
    let p=Person::new(&PersonRecipe::woman(12,1.66,60.0)).unwrap();
    let skin=p.rest_skin(); let tris=p.triangles();
    let b=p.perineum_bed.as_ref().unwrap();
    let mut em:HashMap<(u32,u32),Vec<u32>>=HashMap::new();
    for &ti in &b.hidden { let t=tris[ti as usize]; for k in 0..3 { let a=t[k]; let c=t[(k+1)%3]; let e=if a<c{(a,c)}else{(c,a)}; em.entry(e).or_default().push(ti); } }
    let mut fold_edges=0; let mut interior=0; let mut fold_area=0f32; let mut folds:Vec<(u32,[f32;3])>=Vec::new();
    for (e,ts) in &em { if ts.len()==2 { interior+=1;
        let (a,c)=(skin[e.0 as usize], skin[e.1 as usize]);
        let side=|tri:u32|->f32 { let t=tris[tri as usize]; let q=(0..3).map(|k| skin[t[k] as usize]).find(|q| q[0]!=a[0]||q[2]!=a[2] && (q[0]!=c[0]||q[2]!=c[2])).unwrap(); (c[0]-a[0])*(q[2]-a[2])-(c[2]-a[2])*(q[0]-a[0]) };
        let s0=side(ts[0]); let s1=side(ts[1]);
        if s0*s1<0.0 { fold_edges+=1; let t=tris[ts[0] as usize]; let q=[(skin[t[0]as usize][0]+skin[t[1]as usize][0]+skin[t[2]as usize][0])/3.0,0.0,(skin[t[0]as usize][2]+skin[t[1]as usize][2]+skin[t[2]as usize][2])/3.0]; folds.push((ts[0],q)); fold_area += s0.abs()*0.25; } } }
    eprintln!("hidden tris {} edges {} interior(2-tri) edges {} fold edges {}", b.hidden.len(), em.len(), interior, fold_edges);
    let mut xs:Vec<f32>=folds.iter().map(|f| f.1[0]).collect(); let mut zs:Vec<f32>=folds.iter().map(|f| f.1[2]).collect();
    if !xs.is_empty() { xs.sort_by(|a,b|a.partial_cmp(b).unwrap()); zs.sort_by(|a,b|a.partial_cmp(b).unwrap());
        eprintln!("fold centroids x {:.1}..{:.1}mm z {:.1}..{:.1}mm", xs[0]*1000.0, xs[xs.len()-1]*1000.0, zs[0]*1000.0, zs[zs.len()-1]*1000.0);
        folds.sort_by(|a,b| a.1[2].partial_cmp(&b.1[2]).unwrap());
        for f in &folds { if f.1[0].abs() < 0.007 { let t=tris[f.0 as usize]; eprintln!("  mid fold tri {} cen x{:.1} z{:.1} : {:?}", f.0, f.1[0]*1000.0, f.1[2]*1000.0, t.iter().map(|&v| {let q=skin[v as usize]; format!("({:.1},{:.4},{:.1})",q[0]*1000.0,q[1],q[2]*1000.0)}).collect::<Vec<_>>()); } }
    }
    // Also: boundary edges induced fold (boundary vertex triangulation?). Print any edge with 3+ hidden tris.
    let mut nonman=0; for (_,ts) in &em { if ts.len()!=2 && ts.len()!=1 { nonman+=1; } }
    eprintln!("edges with weird hidden-incidence: {}", nonman);
    // also open boundary edges not shared by a non-hidden triangle
    let all:HashMap<(u32,u32),u32>=tris.iter().enumerate().flat_map(|(ti,t)| (0..3).map(move |k| { let a=t[k]; let c=t[(k+1)%3]; (if a<c{(a,c)}else{(c,a)}, ti as u32) })).fold(HashMap::new(), |mut m,(e,ti)| { m.entry(e).or_insert(0); m.entry(e).and_modify(|v|{ if *v==0 {*v=ti+1;} }).or_insert(0); m });
    eprintln!("total edges {}", all.len());
}
