use foreplay_people::{PelvicState, Person, PersonRecipe};
use std::collections::HashMap;
fn boundary(tris: &[[u32;3]]) -> usize {
    let mut e: HashMap<(u32,u32),u32> = HashMap::new();
    for t in tris { for k in 0..3 { let a=t[k]; let b=t[(k+1)%3]; *e.entry(if a<b{(a,b)}else{(b,a)}).or_insert(0)+=1; } }
    e.values().filter(|&&n| n==1).count()
}
fn main() {
    let mut w = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    for &(lab, st) in &[(0f32,0f32),(1f32,1f32)] {
        w.set_pelvic_state(PelvicState { vestibule_open: st, labial_spread: lab, ..Default::default() });
        let bnd = boundary(&w.pelvic.triangles);
        // recompute vertices boundary to count
        let mut e: HashMap<(u32,u32),u32> = HashMap::new();
        for t in &w.pelvic.triangles { for k in 0..3 { let a=t[k]; let b=t[(k+1)%3]; *e.entry(if a<b{(a,b)}else{(b,a)}).or_insert(0)+=1; } }
        let mut bs=std::collections::BTreeSet::new();
        for (&(a,b),&n) in &e { if n==1 { bs.insert(a); bs.insert(b); } }
        let (mut x0,mut x1,mut y0,mut y1)=(f32::MAX,f32::MIN,f32::MAX,f32::MIN);
        let mut n=0;
        for &v in &bs { if v as usize >= 121*161 { let q=w.pelvic.rest_positions[v as usize]; x0=x0.min(q[0]);x1=x1.max(q[0]);y0=y0.min(q[1]);y1=y1.max(q[1]); n+=1; } }
        println!("open {st} spread {lab}: boundary_edges {bnd} ap_tris {} bbox {:.2}x{:.2}mm n={n}", w.pelvic.aperture_triangles.len(), (x1-x0)*1000.0, (y1-y0)*1000.0);
    }
}
