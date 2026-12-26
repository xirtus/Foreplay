use bevy_math::*;
use foreplay_rive::*;
#[test]
fn t() {
    let f = |st, h| {
        Sheet::patch(st, [Vec3::Y * h, Vec3::Y, Vec3::X], 0.12, 0.008, |p| {
            Some((p, Vec3::Y))
        })
    };
    let mut r = Rive::new(vec![f(Stuff::HIDE, 0.006), f(Stuff::WALL, 0.)]);
    r.shear(0, vec3(0., 0., -0.05), vec3(0., 0., 0.05));
    for _ in 0..12 {
        r.step(1. / 60., Vec3::NEG_Y * 9.81, &[], &|_| (1., Vec3::Y));
    }
    r.broke();
    let s = &r.sheets[0];
    let held: Vec<(u32, Vec3)> = s
        .grip(vec3(0., 0.003, 0.), Vec3::X, 0.014)
        .into_iter()
        .map(|i| (i, s.at[i as usize]))
        .collect();
    println!("held {}", held.len());
    for step in 1..=90 {
        let t = step as f32 / 90.;
        let h: Vec<Hold> = held
            .iter()
            .map(|&(point, at)| Hold {
                sheet: 0,
                point,
                to: at + vec3(0.05, 0.10, 0.) * t,
            })
            .collect();
        r.step(1. / 60., Vec3::NEG_Y * 9.81, &h, &|_| (1., Vec3::Y));
        let b = r.broke();
        let web = b.iter().filter(|b| b.web).count();
        let s = &r.sheets[0];
        let mut e: Vec<(f32, Vec3)> = s
            .faces
            .iter()
            .map(|t| {
                let m = (0..3)
                    .map(|k| {
                        let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                        s.at[a].distance(s.at[b]) / (0.0072) - 1.
                    })
                    .fold(0., f32::max);
                (m, s.rest[s.root[t[0] as usize] as usize].0)
            })
            .collect();
        e.sort_by(|a, b| b.0.total_cmp(&a.0));
        if step % 6 == 0 || b.iter().any(|b| !b.web) {
            println!(
                "{step} web {web} e {:.2} at {:.3} wallup {:.3} own {:?}",
                e[0].0,
                e[0].1,
                r.sheets[1].at.iter().map(|p| p.y).fold(0., f32::max),
                b.iter()
                    .filter(|b| !b.web)
                    .map(|b| (
                        b.sheet,
                        r.sheets[b.sheet].rest[r.sheets[b.sheet].root[b.point as usize] as usize].0
                    ))
                    .next()
            );
        }
    }
}
