use foreplay_people::basis::Basis;
use foreplay_people::{Person, PersonRecipe};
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
fn main(){
    let mut p=Person::new(&PersonRecipe::woman(12,1.66,60.0)).unwrap();
    let h=p.rest_height(); let [yp,_]=p.pelvic.pubic_landmark(); let tris=Basis::builtin().triangles.clone();
    p.resurface_crotch();
    let nx=121; let half_w=0.0215*h;
    for &(bot,top) in &[(0.030f32,0.030f32)] {
        let _=top;
        // old grid: -0.028..0.030
        for &(tb,tt,label) in &[(-0.028f32,0.030f32,"old"),(-0.0034,0.030,"new[-.0034]"),(-0.0042,0.030,"new[-.0042]"),(-0.0050,0.030,"new[-.005]")] {
            let mut miss=0; let mut miss_rows=vec![]; let mut zmin=f32::MAX; let mut zmax=f32::MIN;
            for j in 0..161 { let y=yp+(tb+(tt-tb)*j as f32/160.0)*h;
                let mut rm=0; for i in 0..nx { let x=-half_w+2.0*half_w*i as f32/120.0;
                    match front_z(&p.rest_skin(),&tris,x,y){Some(z)=>{zmin=zmin.min(z);zmax=zmax.max(z);},None=>{rm+=1;}} }
                if rm>0 { miss+=rm; miss_rows.push((j,(tb+(tt-tb)*j as f32/160.0),rm)); }
            }
            println!("{label}: misses {miss} rows {:?} zrange {zmin:.4}..{zmax:.4}", &miss_rows[..miss_rows.len().min(12)]);
            let _=bot;
        }
    }
    // midline profile of resurfaced skin: sample front_z at fine y steps
    println!("midline front_z after resurface:");
    for i in -44..=20 { let t=i as f32*0.0005; let y=yp+t*h;
        println!("  t {:+.4} y {:.4} z {:?}",t,y,front_z(&p.rest_skin(),&tris,0.0,y).map(|z|(z*1000.0).round()/1000.0));
    }
}
