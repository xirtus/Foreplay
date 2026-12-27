use foreplay_people::{attire::Attire, *};
use foreplay_people::tailored::Outfit as Wear;
use std::collections::HashMap;
fn main(){let jobs=[("Tunde","cords, hawaiian shirt, canvas high tops"),("Leander","dress pants, dress shirt, loafers"),("Kenji","cords (legs=0.4), t-shirt, runners")];
 std::thread::scope(|s|for (n,w) in jobs{s.spawn(move||{
 let mut p=foreplay_persona::face_cast::cast_person(foreplay_persona::face_cast::cast_member(n).unwrap()).unwrap();let b=p.outfit.base_body();p.set_outfit(b);
 let mut at=Attire::new(&p,&Wear::parse(w).unwrap(),0.028,false,&||true).unwrap().unwrap();let m=p.bone_matrices(&Attire::stands(&p)).unwrap();let mut sk=p.skin(&m);at.step(&m,&mut sk,0.0);
 let d=at.draws();let g=&d[0];
 for weld in [false,true]{
 let mut id:HashMap<[i32;3],u32>=HashMap::new();let own:Vec<u32>=g.at.iter().enumerate().map(|(i,q)|if weld{*id.entry([q.x,q.y,q.z].map(|v|(v*1e5).round() as i32)).or_insert(i as u32)}else{i as u32}).collect();
 let mut e:HashMap<(u32,u32),i32>=HashMap::new();for t in g.tris.iter(){let t=t.map(|i|own[i as usize]);for k in 0..3{let(a,b)=(t[k],t[(k+1)%3]);if a!=b{*e.entry((a.min(b),a.max(b))).or_default()+=1;}}}
 let open:Vec<(u32,u32)>=e.iter().filter(|x|*x.1==1).map(|x|*x.0).collect();
 let c:Vec<_>=open.iter().filter(|(a,_)|{let q=g.at[*a as usize];q.x.abs()<0.08&&(0.55..1.0).contains(&q.y)}).map(|(a,b)|{let(q,r)=(g.at[*a as usize],g.at[*b as usize]);format!("({:.0},{:.0},{:.0})-({:.0},{:.0},{:.0})",q.x*1e3,q.y*1e3,q.z*1e3,r.x*1e3,r.y*1e3,r.z*1e3)}).collect();
 println!("{n} weld {weld}: {} open edges, {} near the crotch: {:?}",open.len(),c.len(),&c[..c.len().min(14)]);}
 });});}
