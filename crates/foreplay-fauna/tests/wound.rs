//! A bite at any place of any four-legged animal opens skin, then flesh, and stays with the body.

use foreplay_fauna::unlace::Under;
use foreplay_fauna::wound::{Detail, Tissue, Wound, WoundBite};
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

#[test]
fn eats_conserved_tracks_flesh_mass() {
    let plan = Plan::deer(5);
    let jaw = 0.045;
    let under = plan.under();
    let body = plan.grow(0.012);
    let walker = Walker::new(&plan, Vec3::ZERO, 0.0);
    let start = walker.pose();
    let (at, way) = place(&plan, &start, "haunch");
    let mut w = Wound::at(&plan, &under, &body, &start, at, jaw, 4.0 * jaw, Detail::GAME);

    let initial_flesh_kg = w.flesh_remaining_kg();
    assert!(initial_flesh_kg.is_finite() && initial_flesh_kg > 0.0);
    assert!(!w.loose());
    let noop = |rem: f32| WoundBite { remaining_flesh_kg: rem, ..WoundBite::default() };
    assert_eq!(w.eats_conserved(), noop(initial_flesh_kg));

    let drag = |k: usize| {
        let mut p = start.clone();
        for j in &mut p.joints {
            j.1 += Vec3::Z * 0.3 * k as f32 / 24.0;
        }
        p
    };
    let mut k = 0;
    let mut flesh_removed_kg = 0.0f32;
    let mut skin_removed_kg = 0.0f32;
    for bite in 0..3 {
        let goal = |k: usize| at - way * (0.25 * jaw * bite as f32) + Vec3::Z * 0.3 * k as f32 / 24.0;
        assert!(w.bites(goal(k), Quat::IDENTITY) || bite == 2, "bite {bite} holds nothing");
        if !w.loose() {
            assert_eq!(w.eats_conserved(), noop(w.flesh_remaining_kg()));
        }
        for i in 0..24 {
            k += 1;
            let pull = (way + Vec3::Y * 0.3) * (3.4 * jaw * (i as f32 / 20.0).min(1.0));
            w.step(1.0 / 24.0, &drag(k), Some((goal(k) + pull, Quat::IDENTITY)), &|_| 0.0);
        }
        let b = w.eats_conserved();
        for m in [
            b.skin_swallowed_kg,
            b.skin_dropped_kg,
            b.flesh_swallowed_kg,
            b.flesh_dropped_kg,
            b.remaining_flesh_kg,
            b.total_swallowed_kg(),
            b.total_dropped_kg(),
        ] {
            assert!(m.is_finite() && m >= 0.0, "invalid mass {m} in {b:?}");
        }
        assert_eq!(b.remaining_flesh_kg, w.flesh_remaining_kg());
        flesh_removed_kg += b.flesh_swallowed_kg + b.flesh_dropped_kg;
        skin_removed_kg += b.skin_swallowed_kg + b.skin_dropped_kg;
        w.lets_go();
        assert_eq!(w.eats_conserved(), noop(w.flesh_remaining_kg()));
    }
    // Exercise idle cleanup (> 1.0 s with no grip) and verify zero mass leaks silently.
    for _ in 0..26 {
        k += 1;
        w.step(1.0 / 24.0, &drag(k), None, &|_| 0.0);
    }
    let idle_drop = w.take_dropped();
    assert_eq!(idle_drop.remaining_flesh_kg, w.flesh_remaining_kg());
    flesh_removed_kg += idle_drop.flesh_dropped_kg;
    skin_removed_kg += idle_drop.skin_dropped_kg;

    let residual = (initial_flesh_kg - (flesh_removed_kg + w.flesh_remaining_kg())).abs();
    assert!(skin_removed_kg > 0.0, "expected skin mass removed");
    assert!(flesh_removed_kg > 0.0, "expected flesh mass removed");
    assert!(
        residual < 1e-4,
        "flesh mass not conserved: initial={initial_flesh_kg} removed={flesh_removed_kg} remaining={} residual={residual}",
        w.flesh_remaining_kg()
    );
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
    let faces = |w: &Wound| w.layers().into_iter().find(|l| l.tissue == Tissue::Skin).expect("skin").faces.len();
    let was = faces(&w);
    // The head rolls from side to side, in and out of the ground.
    for n in 0..100 {
        let mut pose = start.clone();
        let turn = Quat::from_rotation_z(1.4 + 0.5 * (n as f32 * 0.4).sin());
        for j in &mut pose.joints {
            *j = (turn * j.0, at + turn * (j.1 - at));
        }
        w.step(1.0 / 24.0, &pose, None, &|_| at.y + 0.06 * (n as f32 * 0.17).sin());
    }
    let now = faces(&w);
    println!("{} faces of skin, {} after that", was / 3, now / 3);
    assert!(now * 20 > was * 19, "{was} {now}");
}

/// Flesh follows other bones than the skin over it does. It stays under that all the same when the
/// neck bends, but for the four holes.
#[test]
fn a_bent_neck_shows_no_flesh() {
    let plan = Plan::deer(1);
    let start = Walker::new(&plan, Vec3::ZERO, 0.0).pose();
    let (at, _) = place(&plan, &start, "throat");
    for bend in [-0.9f32, 0.0, 0.9] {
        let mut w = Wound::at(&plan, &plan.under(), &plan.grow(0.012), &start, at, 0.045, 0.117, Detail::GAME);
        w.holds(at, Quat::IDENTITY);
        w.lets_go();
        let mut pose = start.clone();
        let (turn, foot) = (Quat::from_rotation_x(bend), start.joints[bone::NAPE].1);
        for k in [bone::NAPE, bone::HEAD] {
            let j = &mut pose.joints[k];
            *j = (turn * j.0, foot + turn * (j.1 - foot));
        }
        // Long enough for what the fangs punched out to fall.
        for _ in 0..72 {
            w.step(1.0 / 24.0, &pose, None, &|_| -9.0);
        }
        let all = w.layers();
        let of = |t: Tissue| all.iter().find(|l| l.tissue == t).expect("a layer");
        let (skin, flesh) = (of(Tissue::Skin), of(Tissue::Flesh));
        let out = flesh.faces.iter().filter(|&&i| {
            let p = flesh.points[i as usize].pos;
            let s = skin.points.iter().min_by(|a, b| a.pos.distance_squared(p).total_cmp(&b.pos.distance_squared(p))).expect("skin");
            (p - s.pos).dot(s.normal) > 0.002
        });
        let (out, of) = (out.count(), flesh.faces.len());
        println!("bent by {bend}: {out} of {of} corners of flesh over the skin");
        assert!(out * 50 <= of.max(50), "{bend}: {out} of {of}");
    }
}
