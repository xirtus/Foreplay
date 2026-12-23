use foreplay_people::{Person, PersonRecipe};
use std::collections::HashMap;

fn main() {
    for r in [PersonRecipe::woman(1, 1.68, 59.0), PersonRecipe::man(1, 1.79, 77.0), PersonRecipe::woman(12, 1.66, 60.0)] {
        let p = Person::new(&r).unwrap();
        let h = p.rest_height();
        let [py, _pz] = p.pelvic.pubic_landmark();
        let bed = p.skin_bed.as_ref().unwrap();
        let tris = p.triangles();
        let mut usec: HashMap<(u32,u32),u32> = HashMap::new();
        for &ti in &bed.hidden { let t = tris[ti as usize]; for k in 0..3 { let (a,b)=(t[k],t[(k+1)%3]); let e=if a<b{(a,b)}else{(b,a)}; *usec.entry(e).or_insert(0)+=1; } }
        let mut bverts: Vec<u32> = Vec::new();
        for (&(a,b),&n) in &usec { if n==1 { bverts.push(a); bverts.push(b); } }
        bverts.sort_unstable(); bverts.dedup();
        println!("recipe sex {:.1} h {:.3} hidden {} boundary verts {}", r.sex, h, bed.hidden.len(), bverts.len());
        let verts = &p.body.rest_positions;
        for &v in bverts.iter().take(60) {
            let q = verts[v as usize];
            let t = (q[1]-py)/h; let ax = q[0].abs()/h;
            let inside_support = t > -0.0124 && t < 0.01761 && ax < 0.02803;
            if inside_support { println!("  RECESSED boundary v{v} t {t:.5} ax {ax:.5}"); }
        }
        // ranges
        let mut tlo=f32::MAX; let mut thi=f32::MIN; let mut axm=0f32;
        for &v in &bverts { let q=verts[v as usize]; let t=(q[1]-py)/h; tlo=tlo.min(t); thi=thi.max(t); axm=axm.max(q[0].abs()/h); }
        println!("  boundary t range {tlo:.5}..{thi:.5} axmax {axm:.5}");
    }
}
