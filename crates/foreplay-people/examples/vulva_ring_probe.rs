use foreplay_people::{Person, PersonRecipe};
fn main() {
    let p = Person::new(&PersonRecipe::woman(12,1.66,60.0)).unwrap();
    let h=p.rest_height();
    let mut yp=0f32; let mut zp=0f32;
    for n in ["pubis.L","pubis.R"] { let i=foreplay_anatomy::pose::bone_index(&p.anatomy,n).unwrap(); yp+=p.anatomy.bones()[i].tail[1]*0.5; zp+=p.anatomy.bones()[i].tail[2]*0.5; }
    let ring=foreplay_anatomy::pelvic_system::female_canal_inner_ring(h,yp,zp,0).unwrap();
    let intro=foreplay_anatomy::pelvic_system::female_canal_intro(h,yp,zp);
    let apex=[0.0, yp+foreplay_anatomy::pelvic_system::FEMALE_CANAL_APEX_OFFSET_Y*h, zp+foreplay_anatomy::pelvic_system::FEMALE_CANAL_APEX_OFFSET_Z*h];
    let aa=[apex[0]-intro[0],apex[1]-intro[1],apex[2]-intro[2]];
    let al=(aa[0]*aa[0]+aa[1]*aa[1]+aa[2]*aa[2]).sqrt();
    let axis=[aa[0]/al,aa[1]/al,aa[2]/al];
    let r0=((ring[0][0]-intro[0]).powi(2)+(ring[0][1]-intro[1]).powi(2)+(ring[0][2]-intro[2]).powi(2)).sqrt();
    let on: Vec<[f32;3]> = p.pelvic.rest_positions.iter().copied().filter(|q|{ let d=[q[0]-intro[0],q[1]-intro[1],q[2]-intro[2]]; let norm=(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt(); (norm-r0).abs()<1e-5 && (d[0]*axis[0]+d[1]*axis[1]+d[2]*axis[2]).abs()<1e-5 }).collect();
    let mut c=[0f32;3]; for q in &on { for k in 0..3 { c[k]+=q[k]/on.len() as f32; } }
    println!("intro {:?} r0 {r0} on_circle {} centroid {:?}", intro, on.len(), c);
    println!("offset {:?}", [c[0]-intro[0],c[1]-intro[1],c[2]-intro[2]]);
    // angles in the ring basis
    let e1=[1.0f32,0.0,0.0];
    let e2=[0.0f32, -0.11746, -0.99307];
    let mut angs: Vec<f32> = on.iter().map(|q| { let d=[q[0]-intro[0],q[1]-intro[1],q[2]-intro[2]]; let a=(d[0]*e1[0]+d[1]*e1[1]+d[2]*e1[2]).atan2(d[0]*e2[0]+d[1]*e2[1]+d[2]*e2[2]); a.to_degrees() }).collect();
    angs.sort_by(|a,b| a.total_cmp(b));
    println!("angles {:?}", angs.iter().map(|a| (a*10.0).round()/10.0).collect::<Vec<_>>());
    for (i,q) in p.pelvic.rest_positions.iter().enumerate() { let d=[q[0]-intro[0],q[1]-intro[1],q[2]-intro[2]]; let norm=(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt(); if (norm-r0).abs()<1e-5 && (d[0]*axis[0]+d[1]*axis[1]+d[2]*axis[2]).abs()<1e-5 { if i < 121*161 || i >= 121*161+42 { println!("  on-circle vertex {i} (grid? {}) pos {:?}", i<121*161, q); } } }
}
