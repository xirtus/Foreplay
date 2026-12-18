//! placeholder
#[cfg(test)]
mod tests {
    #[test]
    #[ignore]
    fn probe() {
        let lay = crate::layout::Layout::new();
        println!("bay {:?} plaza {:?}", lay.harbor.bay_center, lay.harbor.plaza);
        println!("lookout {:?} spire {:?}", lay.lookout, lay.spire);
        for z in (-70..=70).step_by(7) {
            let mut row = format!("z{z:5}:");
            for x in (296..=420).step_by(7) {
                let h = lay.h(x as f32, z as f32);
                let m = lay.masks(x as f32, z as f32);
                let c = if m.road > 0.3 { 'R' } else if m.dirt > 0.3 { 'd' } else if m.paved > 0.3 { 'p' } else { ' ' };
                row += &format!("{:4.0}{c}", h);
            }
            println!("{row}");
        }
        for r in &lay.roads { let p = &r.pts; if p.iter().any(|q| q.x > 150.0 && q.z > -120.0 && q.z < 200.0) { println!("road {:?} w {} n {} first {:?} last {:?}", r.kind, r.width, p.len(), p[0], p[p.len()-1]); } }
    }
}
