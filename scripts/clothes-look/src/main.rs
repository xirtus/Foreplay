use bevy_math::Vec3;
use foreplay_people::{attire::Attire, *};
use foreplay_people::tailored::Outfit as Wear;
use std::collections::HashMap;
#[path="/home/user/foreplay/crates/foreplay-motion/examples/common/stage.rs"]
mod stage;
fn within(p:Vec3,[a,b,c]:[Vec3;3])->Vec3{let(u,v,d)=(b-a,c-a,p-a);let(uu,uv,vv,du,dv)=(u.dot(u),u.dot(v),v.dot(v),d.dot(u),d.dot(v));let all=(uu*vv-uv*uv).max(1e-14);let(s,t)=((du*vv-dv*uv)/all,(dv*uu-du*uv)/all);let w=Vec3::new(1.0-s-t,s,t).max(Vec3::ZERO);let w=w/w.element_sum();a*w.x+b*w.y+c*w.z}
/// biggest connected part: tris, and distance of its points from an edge
fn main_part(at:&[Vec3],tris:&[[u32;3]])->(Vec<[u32;3]>,Vec<f32>){
 let mut own:Vec<u32>=(0..at.len() as u32).collect();
 fn root(o:&mut Vec<u32>,mut i:u32)->u32{while o[i as usize]!=i{o[i as usize]=o[o[i as usize] as usize];i=o[i as usize];}i}
 for t in tris{for k in 1..3{let(a,b)=(root(&mut own,t[0]),root(&mut own,t[k]));own[a as usize]=b;}}
 let mut n:HashMap<u32,(Vec3,Vec3)>=HashMap::new(); for t in tris{let r=root(&mut own,t[0]);for i in t{let e=n.entry(r).or_insert((Vec3::MAX,Vec3::MIN));e.0=e.0.min(at[*i as usize]);e.1=e.1.max(at[*i as usize]);}}
 let big=*n.iter().max_by(|a,b|(a.1.1-a.1.0).length().total_cmp(&(b.1.1-b.1.0).length())).unwrap().0;
 let tr:Vec<[u32;3]>=tris.iter().copied().filter(|t|root(&mut own,t[0])==big).collect();
 let mut e:HashMap<[u32;2],u32>=HashMap::new(); for t in &tr{for k in 0..3{let(a,b)=(t[k],t[(k+1)%3]);*e.entry([a.min(b),a.max(b)]).or_default()+=1;}}
 let edge:Vec<u32>=e.iter().filter(|x|*x.1==1).flat_map(|x|*x.0).collect();
 let d=at.iter().map(|p|edge.iter().map(|i|at[*i as usize].distance_squared(*p)).fold(f32::MAX,f32::min).sqrt()).collect();
 (tr,d)}
fn t0(i:usize)->f32{i as f32/60.0}
thread_local!{static PMID:std::cell::RefCell<Option<Vec3>>=const{std::cell::RefCell::new(None)};}
fn main(){
 let a:Vec<String>=std::env::args().collect();
 let ev=|k:&str,d:f32|std::env::var(k).map_or(d,|v|v.parse().unwrap());
 let jobs:Vec<(String,String)>=a[1..].chunks(2).map(|c|(c[0].clone(),c[1].clone())).collect();
 std::thread::scope(|s|for (n,w) in &jobs{s.spawn(move||{
  let mut p=foreplay_persona::face_cast::cast_person(foreplay_persona::face_cast::cast_member(n).unwrap()).unwrap();
  let b=p.outfit.base_body();p.set_outfit(b);
  let o=Wear::parse(w).unwrap();
  let tag:String=format!("{n}_{}",w.replace(|c:char|!c.is_alphanumeric(),""));
  let mut at=if let Ok(f)=std::env::var("KEPT"){Attire::from_bytes(&std::fs::read(f).unwrap(),&p,&o).expect("kept")}else{Attire::new(&p,&o,0.028,false,&||true).unwrap().unwrap()};
  let st=Attire::stands(&p);
  let mats=p.bone_matrices(&st).unwrap();let mut sk=p.skin(&mats);if std::env::var("NOSTAND").is_err(){at.step(&mats,&mut sk,0.0);}
  eprintln!("points {:?}",at.draws().iter().map(|d|d.at.len()).collect::<Vec<_>>());let d=at.draws();let(jt,_)=main_part(&d[1].at,&d[1].tris);let(pt,_)=main_part(&d[0].at,&d[0].tris);
  let mut pp:Vec<u32>=pt.iter().flatten().copied().collect();pp.sort();pp.dedup();let mut jp:Vec<u32>=jt.iter().flatten().copied().collect();jp.sort();jp.dedup();{let hip=Vec3::new(0.0,0.0,0.0);let _=hip;jp.retain(|i|d[1].at[*i as usize].x.abs()<ev("ARM",0.23));}drop(d);
  let mut pic=(vec![],vec![],vec![]);let(mut worst,mut sum,mut sp)=((0usize,0.0f32,0.0f32),0usize,0.0f32);
  let mut old:Vec<Vec<Vec3>>=vec![];let still:Vec<Vec3>=at.draws()[0].at.to_vec();let mut spike=(0usize,0.0f32,0.0f32,Vec3::ZERO);let mut shake=(0.0f32,0.0f32,0usize);
  let rec:Option<Vec<f32>>=std::env::var("REC").ok().map(|f|std::fs::read(f).unwrap().chunks_exact(4).map(|c|f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect());let size=1+mats.len()*12+sk.len()*3;let many=rec.as_ref().map_or(150,|r|r.len()/size);
  let mut line=String::new();
  for i in 0..many{let t=i as f32/60.0;
   let k=(t/ev("IN",0.5)).min(1.0).min(((2.3-t)/ev("IN",0.5)).max(0.0));let k=k*k*(3.0-2.0*k);
   let walk=std::env::var("WALK").is_ok();let k=if walk{(t/0.5).min(1.0)}else{k};let mut q=if walk{Motion::Walk.pose(&p.anatomy,t*ev("PACE",1.0))}else{st.clone()};
   if walk{q.rotate("femur.L",[0.0,0.0,1.0],ev("NARROW",0.0));q.rotate("femur.R",[0.0,0.0,1.0],-ev("NARROW",0.0));}
   q.rotate_sym("femur",[1.0,0.0,0.0],-ev("HIP",85.0)*k);q.rotate_sym("tibia",[1.0,0.0,0.0],ev("KNEE",50.0)*k);
   for b in ["lumbar_3","lumbar_1","thoracic_9","thoracic_4"]{q.rotate(b,[1.0,0.0,0.0],ev("BACK",45.0)/4.0*k);}
   let mut mats=p.bone_matrices(&q).unwrap();let mut sk=p.skin(&mats);let mut dt=1.0/60.0;
   if let Some(r)=&rec{let r=&r[i*size..(i+1)*size];dt=r[0];let nm=mats.len();for (k,m) in mats.iter_mut().enumerate(){for a in 0..3{for b in 0..4{m[a][b]=r[1+k*12+a*4+b];}}}for (k,q) in sk.iter_mut().enumerate(){for a in 0..3{q[a]=r[1+nm*12+k*3+a];}}}
   let f=std::time::Instant::now();at.step(&mats,&mut sk,dt);if std::env::var("LONG").is_ok_and(|x|x.parse::<usize>().unwrap()==i){}let d=at.draws();sp+=f.elapsed().as_secs_f32();
   {let g=&d[0];let mut bad=0;for t in g.tris.iter(){for e in 0..3{let(a,b)=(t[e] as usize,t[(e+1)%3] as usize);let(l,l0)=(g.at[a].distance(g.at[b]),still[a].distance(still[b]));if i>12&&l>0.03&&l>3.0*l0{bad+=1;if l>spike.1{spike.1=l;spike.2=t0(i);spike.3=g.at[a];}}}}spike.0+=(bad>0) as usize;}
   if (55..108).contains(&i){old.push(d.iter().take(2).flat_map(|x|x.at.iter().copied()).collect());let n=old.len();if n>2{for ((a,b),c) in old[n-3].iter().zip(&old[n-2]).zip(&old[n-1]){let g=(*a+*c-*b*2.0).length();if g>0.03&&std::env::var("SPOT").is_ok(){println!("{tag} f{i} g{} {:.2} {:.2} {:.2}  {:.0} mm",(shake.2%(d[0].at.len()+d[1].at.len())>=d[0].at.len()) as u8,c.x,c.y,c.z,g*1e3);}shake.0=shake.0.max(g);shake.1+=g;shake.2+=1;}}}
   let fs=ev("FS",0.0) as usize;let ff=fs>0&&i>=ev("F0",236.0) as usize&&(386-i)%fs==0;if fs>0&&!ff{continue}if ev("ONE",0.0)>0.0&&ev("ONE",0.0) as usize!=i{continue}if fs==0&&i%5!=0{continue}
   let j=&d[1];let boxes:Vec<(Vec3,[Vec3;3],Vec3)>=pt.iter().map(|t|{let q=t.map(|i|d[0].at[i as usize]);((q[0]+q[1]+q[2])/3.0,q,(q[1]-q[0]).cross(q[2]-q[0]).normalize_or_zero())}).collect();
   let mut c=0;let mut far=0.0f32;let mut red=vec![false;j.at.len()];
   for i in &jp{let x=j.at[*i as usize];
    let nj=j.normals[*i as usize];let mut hit=0.0f32;
    for (m,q,n) in &boxes{if m.distance_squared(x)>0.0144{continue}let k=n.dot(nj);if k<0.15{continue}let t=(q[0]-x).dot(*n)/k;if !(0.002..0.05).contains(&t){continue}
     let y=x+nj*t;if within(y,*q).distance(y)<1e-4{hit=hit.max(t);}}
    if hit>0.0{c+=1;far=far.max(hit);red[*i as usize]=true;}}
   sum+=c;line+=&format!("{i}:{c} ");
   let film=std::env::var("HOLES").is_ok()&&(ff||fs==0&&i%15==0&&i>50);
   if film||c>worst.0||std::env::var("AT").is_ok_and(|x|x.parse::<usize>().unwrap()==i){worst=(c,far,t);if std::env::var("AT").is_ok(){worst.0=usize::MAX/2}
    let (mut vv,mut tt,mut cc)=(vec![],vec![],vec![]);
    for (g,d) in d.iter().enumerate(){if g!=1&&std::env::var("ONLY").is_ok(){continue}let o=vv.len() as u32;for (k,q) in d.at.iter().enumerate(){vv.push(q.to_array());cc.push(if g==1&&red[k]{[0.9,0.0,0.0]}else{[[0.02,0.17,0.62],[0.9,0.45,0.02],[0.1,0.5,0.1]][g.min(2)]});}tt.extend(d.tris.iter().map(|t|t.map(|i|i+o)));}
    let hid:std::collections::HashSet<u32>=at.hidden().iter().copied().collect();
    let o=vv.len() as u32;vv.extend(sk.iter());cc.extend(sk.iter().map(|_|[0.0,0.9,0.1]));tt.extend(p.triangles().iter().filter(|t|!t.iter().all(|i|hid.contains(i))).map(|t|t.map(|i|i+o)));
    if film{let sz=ev("SZ",300.0) as usize;let(w,h)=(sz,sz);let mid={let q=&at.draws()[0].at;let r:Vec<Vec3>=q.iter().copied().filter(|p|p.y>0.75).collect();r.iter().sum::<Vec3>()/r.len() as f32};
     for yaw in if fs>0{std::env::var("YAWS").map_or((0..8).map(|k|k as f32*45.0).collect(),|y|y.split(",").map(|x|x.parse::<f32>().unwrap()).collect())}else{vec![20.0f32,80.0,110.0,140.0,-90.0,-40.0]}{let mut b=vec![0u8;w*h*3];let y=yaw.to_radians();
      if let Ok(px)=std::env::var("PICK"){let v:Vec<f32>=px.split(',').map(|x|x.parse().unwrap()).collect();if v[0]==yaw{
       let eye=mid+Vec3::new(y.sin()*2.6,ev("EYEY",0.5),y.cos()*2.6);let f=(mid-eye).normalize();let r=f.cross(Vec3::Y).normalize();let u=r.cross(f);let k=(0.11f32).tan();
       let dir=(f+r*((v[1]/300.0*2.0-1.0)*k)+u*((1.0-v[2]/300.0*2.0)*k)).normalize();let why:Vec<u8>=vec![];
       let dd=at.draws();let mut hits=vec![];for (g,d) in dd.iter().enumerate().take(2){for t in d.tris.iter(){let q=t.map(|i|d.at[i as usize]);let n=(q[1]-q[0]).cross(q[2]-q[0]);let c=n.dot(dir);if c.abs()<1e-12{continue}let l=(q[0]-eye).dot(n)/c;let x=eye+dir*l;if (0..3).all(|e|(q[(e+1)%3]-q[e]).cross(x-q[e]).dot(n)>=0.0){hits.push((l,g,*t,n.normalize(),x));}}}
       hits.sort_by(|a,b|a.0.total_cmp(&b.0));println!("frame {i} yaw {yaw}");if let Some(h)=hits.iter().find(|h|h.1==0){let x=h.4;let j=&dd[1];let mut l=vec![];for t in j.tris.iter(){let q=t.map(|i|j.at[i as usize]);let n=(q[1]-q[0]).cross(q[2]-q[0]).normalize_or_zero();let hi=(x-q[0]).dot(n);let y=within(x,q);l.push((y.distance(x)*1e3,hi*1e3,n,*t,at.hem(1,t[0])*1e3,at.hem(1,t[1])*1e3,at.hem(1,t[2])*1e3));}l.sort_by(|a,b|a.0.total_cmp(&b.0));for q in &l[..6]{println!("   near {:.1} high {:.1} n {:.2?} {:?} hem {:.0} {:.0} {:.0}",q.0,q.1,q.2.to_array(),q.3,q.4,q.5,q.6);}for i in h.2{let p=dd[0].at[i as usize];let b=j.tris.iter().map(|t|{let q=t.map(|i|j.at[i as usize]);let n=(q[1]-q[0]).cross(q[2]-q[0]).normalize_or_zero();(within(p,q).distance(p)*1e3,(p-q[0]).dot(n)*1e3)}).min_by(|a,b|a.0.total_cmp(&b.0)).unwrap();println!("   corner {i}: {b:.1?} normal {:.2?} {}",dd[0].normals[i as usize].to_array(),"");}}for (l,g,t,n,x) in hits{println!("  {:.1} mm {} n.dir {:.2} n {:.2?} at {:.3?} v {:?} {}",(l-2.4)*1e3,["trousers","jacket"][g],n.dot(dir),n.to_array(),(x-mid).to_array(),t,if g==0{format!("why {:?}",t.map(|k|why.get(k as usize).copied()))}else{format!("hem {:?}",t.map(|k|0))});}
      }}
      stage::render(&mut b,w,h,&stage::View{eye:mid+Vec3::new(y.sin()*2.6,ev("EYEY",0.5),y.cos()*2.6),target:mid,fov_y:0.22},&stage::Actor{positions:&vv,triangles:&tt,colors:&cc},&[]);
      let mut f=format!("P6 {w} {h} 255\n").into_bytes();f.extend(b);std::fs::write(format!("{}/P_{i}_{yaw}.ppm",std::env::var("OUT").unwrap_or("/tmp/ho".into())),f).unwrap();}}
    pic=(vv,tt,cc);PMID.with(|m|*m.borrow_mut()=Some({let q=&at.draws()[0].at;q.iter().filter(|p|p.y>0.75).sum::<Vec3>()/q.iter().filter(|p|p.y>0.75).count() as f32}));}
  }
  let (vv,tt,cc)=pic;if !vv.is_empty(){let mid=if std::env::var("HIPS").is_ok(){PMID.with(|m|*m.borrow()).unwrap()}else{vv.iter().fold(Vec3::ZERO,|a,p|a+Vec3::from(*p))/vv.len() as f32};
   let (w,h)=(560,640);let mut all=vec![0u8;w*4*h*3];
   for (k,yaw) in [90.0f32+ev("YAW",0.0),35.0+ev("YAW",0.0),150.0+ev("YAW",0.0),-60.0+ev("YAW",0.0)].iter().enumerate(){let mut b=vec![0u8;w*h*3];let y=yaw.to_radians();
    let eye=mid+Vec3::new(y.sin()*2.6,ev("UP",0.9),y.cos()*2.6);
    stage::render(&mut b,w,h,&stage::View{eye,target:mid,fov_y:ev("FOV",0.50)},&stage::Actor{positions:&vv,triangles:&tt,colors:&cc},&[]);
    for r in 0..h{all[(r*w*4+k*w)*3..][..w*3].copy_from_slice(&b[r*w*3..][..w*3]);}}
   let mut f=format!("P6 {} {} 255\n",w*4,h).into_bytes();f.extend(all);std::fs::write(format!("/tmp/w_{tag}.ppm"),f).unwrap();}
  if rec.is_some(){println!("{line}");}
  println!("{tag:30} spikes: {} looks, longest {:.0} mm at {:.2} {:.2?}",spike.0,spike.1*1e3,spike.2,spike.3);
  println!("{tag:50} {} pts, sum {sum}, worst {} ({:.0} mm) at {:.2}, {:.2} ms, shake {:.2} mm most {:.3} mean",jp.len(),worst.0,worst.1*1000.0,worst.2,sp/many as f32*1000.0,shake.0*1e3,shake.1/shake.2 as f32*1e3);
 });});
}
