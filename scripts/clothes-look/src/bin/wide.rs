use bevy_math::Vec3;
use foreplay_people::{attire::Attire, *};
use foreplay_people::tailored::Outfit as Wear;
#[path="/home/user/foreplay/crates/foreplay-motion/examples/common/stage.rs"]
mod stage;
fn main(){
 let ev=|k:&str,d:f32|std::env::var(k).map_or(d,|v|v.parse().unwrap());let out=std::env::var("OUT").unwrap();
 let jobs=[("Tunde","cords (colour=0.860 0.006 0.250), hawaiian shirt, canvas high tops"),("Kenji","cords (colour=0.170 0.040 0.530; legs=0.4), t-shirt, runners"),("Leander","dress pants, dress shirt, loafers")];
 std::thread::scope(|s|for (n,w) in jobs{let out=&out;let ev=&ev;s.spawn(move||{
  let mut p=foreplay_persona::face_cast::cast_person(foreplay_persona::face_cast::cast_member(n).unwrap()).unwrap();let b=p.outfit.base_body();p.set_outfit(b);
  let mut at=Attire::new(&p,&Wear::parse(w).unwrap(),0.028,false,&||true).unwrap().unwrap();let st=Attire::stands(&p);
  let mut rest=vec![];
  for (z,(open,front,back,knee)) in [(20.0f32,30.0f32,30.0f32,45.0f32),(ev("OPEN",28.0),55.0,-15.0,50.0),(40.0,60.0,20.0,70.0)].into_iter().enumerate(){
   for i in 0..70{let k=(i as f32/30.0).min(1.0);let k=k*k*(3.0-2.0*k);let mut q=st.clone();
    q.rotate("femur.L",[1.0,0.0,0.0],-front*k);q.rotate("femur.R",[1.0,0.0,0.0],-back*k);q.rotate("femur.L",[0.0,0.0,1.0],open*k);q.rotate("femur.R",[0.0,0.0,1.0],-open*k);q.rotate_sym("tibia",[1.0,0.0,0.0],knee*k);
    let m=p.bone_matrices(&q).unwrap();let mut sk=p.skin(&m);at.step(&m,&mut sk,1.0/60.0);
    if rest.is_empty(){rest=at.draws()[0].at.to_vec();}
    if i==69{let d=at.draws();let g=&d[0];let mut l:Vec<(f32,f32)>=g.tris.iter().flat_map(|t|[[t[0],t[1]],[t[1],t[2]],[t[2],t[0]]]).map(|e|{let[a,b]=e.map(|i|i as usize);(g.at[a].distance(g.at[b]),rest[a].distance(rest[b]))}).collect();l.sort_by(|a,b|b.0.total_cmp(&a.0));
     println!("{n} {z}: longest edges {:?} mm, over 3x: {}",l[..3].iter().map(|x|((x.0*1e3) as i32,(x.1*1e3) as i32)).collect::<Vec<_>>(),l.iter().filter(|x|x.0>3.0*x.1&&x.0>0.02).count());
     let (mut vv,mut tt,mut cc)=(vec![],vec![],vec![]);for (g,d) in d.iter().enumerate(){let o=vv.len() as u32;for q in d.at.iter(){vv.push(q.to_array());cc.push([[0.8,0.02,0.25],[0.02,0.4,0.4],[0.1,0.5,0.1]][g.min(2)]);}tt.extend(d.tris.iter().map(|t|t.map(|i|i+o)));}
     let hid:std::collections::HashSet<u32>=at.hidden().iter().copied().collect();let o=vv.len() as u32;vv.extend(sk.iter());cc.extend(sk.iter().map(|_|[0.0,0.9,0.1]));tt.extend(p.triangles().iter().filter(|t|!t.iter().any(|i|hid.contains(i))).map(|t|t.map(|i|i+o)));
     let mid=(Vec3::from(m[0][0].map(|_|0.0f32).first().map_or([0.0;3],|_|[0.0,0.72,0.0]))).with_y(0.72);
     for yaw in [0.0f32,40.0]{let y=yaw.to_radians();let(w,h)=(480,480);let mut b=vec![0u8;w*h*3];stage::render(&mut b,w,h,&stage::View{eye:mid+Vec3::new(y.sin()*2.6,-0.25,y.cos()*2.6),target:mid,fov_y:0.33},&stage::Actor{positions:&vv,triangles:&tt,colors:&cc},&[]);let mut f=format!("P6 {w} {h} 255\n").into_bytes();f.extend(b);std::fs::write(format!("{out}/{n}_{z}_{yaw}.ppm"),f).unwrap();}}}}
 });});}
