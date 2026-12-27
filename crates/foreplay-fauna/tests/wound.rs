//! A bite at any place of any four-legged animal opens skin, then flesh, and stays with the body.

use foreplay_fauna::unlace::Under;
use foreplay_fauna::wound::{Detail, Tissue, Wound};
use foreplay_fauna::{Body, Plan, Pose, Quat, Vec3, Walker, bone};
use std::time::Instant;

const PLACES: [&str; 5] = ["belly", "throat", "nape", "haunch", "shoulder"];

/// Where teeth come to that place, and from where.
fn place(plan: &Plan, pose: &Pose, name: &str) -> (Vec3, Vec3) {
    let hip = plan.hip;
    let (at, on, way) = {
        let b = &plan.bones;
        let mid = |i: usize| b[i].head.lerp(b[i].tail, 0.5);
        match name {
            "belly" => (mid(bone::LOIN), bone::LOIN, Vec3::new(0.35, -1.0, 0.0)),
            "throat" => (mid(bone::NAPE), bone::NAPE, Vec3::new(0.3, -1.0, 0.5)),
            "nape" => (mid(bone::NAPE), bone::NAPE, Vec3::new(0.3, 1.0, -0.3)),
            "haunch" => (mid(plan.legs[2].upper), plan.legs[2].upper, Vec3::X),
            _ => (mid(plan.legs[0].upper), plan.legs[0].upper, Vec3::X),
        }
    };
    // Out of the flesh along that way.
    let under = plan.under();
    let way = way.normalize();
    let mut far = 0.0;
    while under.deep(at + way * far) > 0.0 && far < hip {
        far += 0.004;
    }
    let (turn, start) = pose.joints[on];
    (start + turn * (at + way * far - plan.bones[on].head), turn * way)
}

struct Went {
    made: f32,
    steps: f32,
    drawn: f32,
    grams: [f32; 3],
    red: usize,
    longest: f32,
    lost: f32,
}

/// Three bites, each pulled off, while the animal is dragged over the ground.
fn eaten(plan: &Plan, under: &Under, body: &Body, name: &str, jaw: f32, detail: Detail) -> Went {
    let walker = Walker::new(plan, Vec3::ZERO, 0.0);
    let start = walker.pose();
    let (at, way) = place(plan, &start, name);
    let t = Instant::now();
    let mut w = Wound::at(plan, under, body, &start, at, jaw, 4.0 * jaw, detail);
    let made = t.elapsed().as_secs_f32();
    let (mut steps, mut drawn, mut n, mut m) = (0.0, 0.0f32, 0, 0);
    let mut grams = [0.0; 3];
    let mut longest = 0.0f32;
    let drag = |k: usize| {
        let mut p = start.clone();
        for j in &mut p.joints {
            j.1 += Vec3::Z * 0.3 * k as f32 / 24.0;
        }
        p
    };
    let mut k = 0;
    for bite in 0..3 {
        let goal = |k: usize| at - way * (0.25 * jaw * bite as f32) + Vec3::Z * 0.3 * k as f32 / 24.0;
        // Where the first two went through a thin fold, the third may close on air.
        assert!(w.bites(goal(k), Quat::IDENTITY) || bite == 2, "{} {name}: bite {bite} holds nothing", plan.name);
        for i in 0..24 {
            k += 1;
            let pull = (way + Vec3::Y * 0.3) * (3.4 * jaw * (i as f32 / 20.0).min(1.0));
            let t = Instant::now();
            w.step(1.0 / 24.0, &drag(k), Some((goal(k) + pull, Quat::IDENTITY)), &|_| 0.0);
            steps += t.elapsed().as_secs_f32();
            n += 1;
            if std::env::var_os("TELL").is_some() && i % 3 == 2 {
                println!("points, made {i} {}", w.told());
            }
            {
                let t = Instant::now();
                let all = w.layers();
                drawn += t.elapsed().as_secs_f32();
                m += 1;
                for l in &all {
                    for f in l.faces.chunks(3) {
                        let p = [f[0], f[1], f[2]].map(|i| l.points[i as usize].pos);
                        assert!(p.iter().all(|p| p.is_finite()), "{} {name}: not a place", plan.name);
                        if std::env::var_os("TELL").is_some() && p[0].distance(p[1]) > 2.0 * jaw {
                            let r = [f[0], f[1]].map(|i| l.points[i as usize].rest);
                            println!("points, made LONG {:?} {:.3} at rest {:.3} {:.3}", l.tissue, p[0].distance(p[1]), r[0].distance(r[1]), r[0]);
                        }
                        longest = longest.max(p[0].distance(p[1])).max(p[1].distance(p[2])).max(p[2].distance(p[0]));
                    }
                }
            }
        }
        grams[bite] = w.eats();
        w.lets_go();
    }
    let red = w.layers().iter().filter(|l| l.tissue == Tissue::Flesh).map(|l| l.faces.len() / 3).sum();
    println!(
        "{:>10} {name:>8}: {:?} points, made in {:.0} ms, a picture {:.1} ms to move and {:.1} to draw, ate {grams:.0?} g, {red} faces of flesh, longest side {:.0} mm, {:.1} ml",
        plan.name,
        w.count(),
        1e3 * made,
        1e3 * steps / n as f32,
        1e3 * drawn / m as f32,
        1e3 * longest,
        1e6 * w.blood.lost
    );
    Went { made, steps, drawn, grams, red, longest, lost: w.blood.lost }
}

#[test]
fn any_animal_tears_anywhere() {
    let only = std::env::var("ANIMAL").ok();
    for (plan, jaw) in [(Plan::deer(5), 0.045), (Plan::zebra(5), 0.06), (Plan::boar(5), 0.045), (Plan::wolf(5), 0.04), (Plan::cow(5), 0.06)] {
        if only.as_ref().is_some_and(|n| !plan.name.contains(n.as_str())) {
            continue;
        }
        let under = plan.under();
        let body = plan.grow(0.012);
        for name in PLACES {
            let went = eaten(&plan, &under, &body, name, jaw, Detail::GAME);
            let _ = (went.made, went.steps, went.drawn, went.lost);
            if std::env::var_os("ANIMAL").is_some() {
                continue;
            }
            assert!(went.grams[0] > 0.5, "{} {name}: no skin came off", plan.name);
            assert!(went.grams[1..].iter().sum::<f32>() > 5.0, "{} {name}: no flesh came off", plan.name);
            assert!(went.red > 100, "{} {name}: nothing to be seen", plan.name);
            assert!(went.longest < 2.5 * jaw, "{} {name}: a strand of {} m", plan.name, went.longest);
        }
    }
}

/// The body of a dead animal sinks a little into soft ground. Its skin stays on it.
#[test]
fn ground_does_not_push_the_skin_off() {
    let plan = Plan::deer(1);
    let start = Walker::new(&plan, Vec3::ZERO, 0.0).pose();
    let (at, _) = place(&plan, &start, "throat");
    let mut w = Wound::at(&plan, &plan.under(), &plan.grow(0.012), &start, at, 0.045, 0.117, Detail::GAME);
    w.holds(at, Quat::IDENTITY);
    w.step(1.0 / 24.0, &start, None, &|_| -9.0);
    w.lets_go();
    let now = |w: &Wound| w.layers().into_iter().find(|l| l.tissue == Tissue::Skin).expect("skin").points;
    let was = now(&w);
    for _ in 0..24 {
        w.step(1.0 / 24.0, &start, None, &|_| at.y + 0.05);
    }
    let far = now(&w).iter().zip(&was).map(|(a, b)| a.pos.distance(b.pos)).fold(0.0, f32::max);
    println!("the skin went {:.1} mm", 1e3 * far);
    // As far as without any ground there: it settles round the holes.
    assert!(far < 0.012, "{far}");
}
