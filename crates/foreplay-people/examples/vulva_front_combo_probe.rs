use foreplay_people::{Person, PersonRecipe};
fn lm(p: &Person, t: f32) -> (f32, f32) {
    let h = p.rest_height();
    let [yp, _] = p.pelvic.pubic_landmark();
    let y = yp + t * h;
    let nx = 121usize;
    let j = (0..161)
        .min_by(|&a, &b| {
            (p.pelvic.rest_positions[a * nx + 60][1] - y)
                .abs()
                .total_cmp(&(p.pelvic.rest_positions[b * nx + 60][1] - y).abs())
        })
        .unwrap();
    let q = p.pelvic.rest_positions[j * nx + 60];
    (q[1], q[2])
}
fn main() {
    let mut p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    eprintln!("front only: {:?}", p.resurface_crotch_front());
    p.rebuild_pelvic();
    for t in [-0.0007f32, -0.0019, -0.0034] {
        let (y, z) = lm(&p, t);
        println!(" front-only y {:.5} z {:.5}", y, z);
    }
    let mut p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    eprintln!("crotch: {:?}", p.resurface_crotch());
    p.rebuild_pelvic();
    eprintln!(" after crotch: pubic {:?}", p.pelvic.pubic_landmark());
    for t in [-0.0007f32, -0.0019, -0.0034] {
        let (y, z) = lm(&p, t);
        println!(" crotch-only y {:.5} z {:.5}", y, z);
    }
    eprintln!("front on crotched: {:?}", p.resurface_crotch_front());
    p.rebuild_pelvic();
    for t in [-0.0007f32, -0.0019, -0.0034] {
        let (y, z) = lm(&p, t);
        println!(" both y {:.5} z {:.5}", y, z);
    }
}
