//! Ignored release benchmark harness for `foreplay-rive` hot paths.

use bevy_math::{Vec3, vec3};
use foreplay_rive::{Bit, Blood, Grain, Hold, Meat, Rive, Sheet, Stuff};
use std::hint::black_box;
use std::time::Instant;

const FREE: fn(usize, u32, Vec3) -> (f32, Vec3) = |_, _, _| (1.0, Vec3::Y);

fn measure(name: &str, rounds: usize, mut f: impl FnMut() -> usize) {
    black_box(f());
    let mut ms = Vec::with_capacity(rounds);
    let mut chk = 0;
    for _ in 0..rounds {
        let t0 = Instant::now();
        chk = f();
        ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "BENCH {name}: min={:.2} p50={:.2} p99={:.2} ms chk={chk}",
        ms[0],
        ms[ms.len() / 2],
        ms[(ms.len() * 99 / 100).min(ms.len() - 1)]
    );
}

fn flat(stuff: Stuff, high: f32, radius: f32) -> Sheet {
    Sheet::patch(
        stuff,
        [Vec3::Y * high, Vec3::Y, Vec3::X],
        radius,
        0.008,
        |p| Some((p, Vec3::Y)),
    )
}

fn block(cell: f32, fast: impl Fn(Vec3) -> bool) -> Meat {
    Meat::fill(
        Grain::MUSCLE,
        (vec3(-0.10, -0.03, -0.03), vec3(0.10, 0.03, 0.03)),
        cell,
        |p| {
            Some(Bit {
                at: p,
                fibre: Vec3::X,
                muscle: 0,
                bone: 1.0,
                fast: fast(p),
            })
        },
    )
}

#[test]
#[ignore]
fn bench_rive_hot_paths() {
    measure("flap_peel", 3, || {
        let mut r = Rive::new(vec![
            flat(Stuff::HIDE, 0.006, 0.12),
            flat(Stuff::WALL, 0.0, 0.12),
        ]);
        for [a, b] in [
            [[-0.03, -0.04], [-0.03, 0.04]],
            [[-0.03, 0.04], [0.05, 0.04]],
            [[-0.03, -0.04], [0.05, -0.04]],
        ] {
            r.shear(0, vec3(a[0], 0.0, a[1]), vec3(b[0], 0.0, b[1]));
        }
        for _ in 0..12 {
            r.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &[], &FREE);
        }
        let s = &r.sheets[0];
        let held: Vec<(u32, Vec3)> = s
            .grip(vec3(-0.03, 0.003, 0.0), Vec3::X, 0.014)
            .into_iter()
            .map(|i| (i, s.at[i as usize]))
            .collect();
        for step in 1..=90 {
            let t = step as f32 / 90.0;
            let holds: Vec<Hold> = held
                .iter()
                .map(|&(point, at)| Hold {
                    sheet: 0,
                    point,
                    to: at + vec3(0.05, 0.10, 0.0) * t,
                })
                .collect();
            r.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &holds, &FREE);
        }
        let news = r.broke();
        news.len() * 17 + r.sheets[0].faces.len() + r.sheets[1].faces.len()
    });

    measure("muscle_tear", 3, || {
        let mut s = flat(Stuff::WALL, 0.0, 0.10);
        s.fast.iter_mut().for_each(|f| *f = false);
        let hands: Vec<(u32, Vec3)> = (0..s.at.len())
            .filter(|&i| s.at[i].x.abs() > 0.05)
            .map(|i| (i as u32, s.at[i]))
            .collect();
        let mut r = Rive::new(vec![s]);
        r.yields = 1.0;
        r.shear(0, vec3(0.0, 0.0, -0.02), vec3(0.0, 0.0, 0.02));
        r.broke();
        for step in 1..=90 {
            let t = (step as f32 / 60.0).min(1.0);
            let holds: Vec<Hold> = hands
                .iter()
                .map(|&(point, at)| Hold {
                    sheet: 0,
                    point,
                    to: at + Vec3::X * at.x.signum() * 0.030 * t,
                })
                .collect();
            r.step(1.0 / 60.0, Vec3::ZERO, &holds, &FREE);
        }
        r.broke().len() * 13 + r.sheets[0].at.len()
    });

    measure("blood_run", 3, || {
        let n = vec3(1.0, 0.3, 0.0).normalize();
        let s = Sheet::patch(Stuff::HIDE, [Vec3::Y, n, Vec3::Z], 0.12, 0.008, |p| {
            Some((p, n))
        });
        let mut r = Rive::new(vec![s]);
        let mut b = Blood::new(1.0);
        r.shear(0, vec3(0.0, 1.0, -0.02), vec3(0.0, 1.0, 0.02));
        b.from(&r.broke());
        for _ in 0..240 {
            r.step(1.0 / 60.0, Vec3::NEG_Y * 9.81, &[], &FREE);
            b.step(1.0 / 60.0, &[&r.sheets[0]], Vec3::NEG_Y, &|_| 0.0);
        }
        b.marks.len() * 7 + b.drops.len()
    });

    measure("meat_strip", 3, || {
        let mut m = block(0.01, |p| p.y < -0.018 || p.x.abs() > 0.088);
        let skin = |p: Vec3| 0.03 - p.y;
        let bone = |_: Vec3| 1.0;
        let whole = m.raw(0.004, &skin, &bone);
        m.shear(vec3(0.03, 0.03, 0.0), Vec3::X, Vec3::Z, [0.02, 0.02]);
        let own: Vec<(u32, Vec3)> = m
            .grip(vec3(0.015, 0.027, 0.0), 0.014)
            .into_iter()
            .map(|i| (i, m.at[i as usize]))
            .collect();
        for step in 0..480 {
            let t = step as f32 / 240.0;
            let holds: Vec<_> = own
                .iter()
                .map(|&(i, p)| (i, p + vec3(-0.05, 0.10, 0.0) * t))
                .collect();
            m.step(1.0 / 240.0, Vec3::NEG_Y * 9.81, &holds, &FREE);
        }
        m.crumbs(30, &[own[0].0]);
        let raw = m.raw(0.004, &skin, &bone);
        whole.faces.len() + raw.faces.len() * 11
    });

    measure("meat_haunch_vox", 3, || {
        let mut m = block(0.007, |p| p.y < -0.018 || p.x.abs() > 0.088);
        let skin = |p: Vec3| 0.03 - p.y;
        let bone = |_: Vec3| 1.0;
        let v = m.voxels(black_box(0.003), &skin, &bone);
        let r0 = m.raw_from(&v);
        m.shear(vec3(0.03, 0.03, 0.0), Vec3::X, Vec3::Z, [0.02, 0.02]);
        let r1 = m.raw_from(&v);
        r0.faces.len() + r1.faces.len() * 13
    });

    measure("meat_stretch_x", 3, || {
        let mut m = block(0.01, |p| p.x < -0.10 + 0.012);
        let hands: Vec<(u32, Vec3)> = (0..m.at.len())
            .filter(|&i| m.at[i].x > 0.10 - 0.012)
            .map(|i| (i as u32, m.at[i]))
            .collect();
        let long = 0.20 - 0.024;
        let mut broke = 0;
        for step in 0..600 {
            let far = step as f32 / 600.0 * 1.2 * long;
            let holds: Vec<(u32, Vec3)> = hands
                .iter()
                .map(|&(i, p)| (i, p + Vec3::X * far))
                .collect();
            m.step(1.0 / 240.0, Vec3::ZERO, &holds, &FREE);
            broke += m.broke().len();
            if broke > 400 {
                return step + broke * 3;
            }
        }
        broke
    });
}
