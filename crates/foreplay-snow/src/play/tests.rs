use super::*;

fn wait(p: &mut Play, frames: u32, i: Input) {
    for _ in 0..frames {
        p.update(1.0 / 60.0, &i);
    }
}
fn looking(yaw: f32, pitch: f32) -> Play {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    (p.yaw, p.pitch) = (yaw, pitch);
    p
}

#[test]
fn hands_dig_pack_and_throw() {
    let mut p = looking(-1.6, -0.75);
    let before = p.snow.f.mass();
    wait(
        &mut p,
        120,
        Input {
            scoop: true,
            ..Default::default()
        },
    );
    wait(&mut p, 60, Input::default());
    let (kg, r, pack) = (p.arms.kg, p.arms.r, p.arms.pack);
    println!("{:.0} g, {:.1} cm, packed {pack:.2}", kg * 1e3, r * 200.0);
    assert!(
        kg > 0.08 && r > 0.03,
        "two seconds of scooping make a snowball"
    );
    assert!(
        before - p.snow.f.mass() > kg as f64 * 0.9,
        "the ball came out of the ground"
    );
    wait(
        &mut p,
        40,
        Input {
            pack: true,
            ..Default::default()
        },
    );
    assert!(
        p.arms.pack >= pack && p.arms.r <= r * 1.01 && p.arms.kg <= kg,
        "packing presses it, it does not feed it"
    );
    // into the wall in front: a hole, and empty hands
    p.yaw = 0.0;
    p.pitch = -0.6;
    let built = p.snow.w.volume();
    wait(
        &mut p,
        45,
        Input {
            fire: true,
            ..Default::default()
        },
    );
    wait(&mut p, 5, Input::default());
    assert!(
        !p.arms.has()
            && p.balls.list.len()
                + p.events
                    .iter()
                    .filter(|e| matches!(e, Event::Hit { .. }))
                    .count()
                <= 1
    );
    wait(&mut p, 60, Input::default());
    assert!(
        p.balls.list.is_empty() && p.snow.w.volume() < built,
        "it broke a piece out of the wall"
    );
    assert!(
        p.drift().abs() < 0.02,
        "{} kg of snow unaccounted for",
        p.drift()
    );
}

#[test]
fn a_ball_set_down_becomes_a_wall() {
    let mut p = looking(-1.6, -0.75);
    wait(
        &mut p,
        120,
        Input {
            scoop: true,
            ..Default::default()
        },
    );
    wait(&mut p, 60, Input::default());
    let (kg, built) = (p.arms.kg, p.snow.ledger().built);
    wait(
        &mut p,
        1,
        Input {
            put: true,
            ..Default::default()
        },
    );
    let grown = p.snow.ledger().built - built;
    println!("{kg:.3} kg in hand, {grown:.3} kg more wall");
    assert!(!p.arms.has() && grown > 0.05);
    wait(
        &mut p,
        30,
        Input {
            smooth: true,
            ..Default::default()
        },
    );
    assert!(
        p.drift().abs() < 0.02,
        "{} kg of snow unaccounted for",
        p.drift()
    );
}

/// At steady steps and at the uneven ones of a real window.
#[test]
fn walking_leaves_prints_and_keeps_the_books() {
    for uneven in [false, true] {
        let mut p = looking(1.2, 0.0);
        let from = p.body.pos;
        let deep = |p: &Play, q: Vec2| p.snow.f.depth(q.x, q.y);
        let ahead = from + Vec2::new(-1.2f32.sin(), -1.2f32.cos()) * 1.5;
        let fresh = (0..9)
            .map(|k| deep(&p, ahead + Vec2::new(0.0, k as f32 * 0.08 - 0.32)))
            .fold(9.0, f32::min);
        for k in 0..240 {
            let dt = if uneven {
                [0.008, 0.017, 0.033, 0.012, 0.041][k % 5]
            } else {
                1.0 / 60.0
            };
            p.update(
                dt,
                &Input {
                    walk: Vec2::X,
                    run: k > 120,
                    jump: k == 150,
                    ..Default::default()
                },
            );
        }
        let trodden = (0..9)
            .map(|k| deep(&p, ahead + Vec2::new(0.0, k as f32 * 0.08 - 0.32)))
            .fold(9.0, f32::min);
        println!(
            "walked {:.1} m, snow {fresh:.2} m deep trodden to {trodden:.2} m, drift {:.4} kg",
            p.body.pos.distance(from),
            p.drift()
        );
        assert!(p.body.pos.distance(from) > 4.0 && trodden < fresh - 0.08);
        assert!(
            p.drift().abs() < 0.05,
            "{} kg of snow unaccounted for",
            p.drift()
        );
    }
}

#[test]
fn a_rolled_ball_grows_and_stacks_into_a_snowman() {
    let mut p = Play::new(Detail::BROWSER, -2.0);
    (p.yaw, p.pitch) = (2.4, -0.3);
    let press = Input {
        roll: true,
        ..Default::default()
    };
    wait(&mut p, 1, press);
    assert!(p.roller.on, "a ball starts from the snow ahead");
    let (r0, kg0) = (p.roller.r, p.roller.kg);
    wait(
        &mut p,
        200,
        Input {
            walk: Vec2::new(1.0, 0.0),
            ..Default::default()
        },
    );
    let (r1, kg1) = (p.roller.r, p.roller.kg);
    println!(
        "rolled from {:.1} cm {:.2} kg to {:.1} cm {:.2} kg",
        r0 * 200.0,
        kg0,
        r1 * 200.0,
        kg1
    );
    assert!(
        r1 > r0 * 1.4 && kg1 > kg0 * 2.0,
        "rolling picks up the ground"
    );
    assert!(
        p.drift().abs() < 0.02 * kg1 as f64 + 0.05,
        "the snow it took is booked: drift {:.3} kg",
        p.drift()
    );
    let base = p.roller.p;
    let built = p.snow.w.volume();
    wait(&mut p, 1, press);
    assert!(!p.roller.on);
    let first = p.snow.w.volume() - built;
    assert!(first > 0.5 * kg1 / 400.0, "the ball is now built snow");
    // a smaller ball on top
    let (x, z) = (base.x + 0.9, base.z);
    p.roller.start(&mut p.snow, x, z, 0.09);
    let top = base + Vec3::Y * (r1 * 0.95);
    let mid = p.roller.r;
    p.roller.stack(&mut p.snow, top, 0.11);
    let hit = p
        .snow
        .raycast(c3(top + Vec3::Y * 1.0), v3(0.0, -1.0, 0.0), 2.0)
        .expect("something under the sky above the snowman");
    assert!(hit.built, "the top of the snowman is built snow");
    assert!(
        hit.p.y > top.y + mid,
        "the second ball sits on the first: top at {:.2} m over {:.2} m",
        hit.p.y,
        top.y
    );
}

#[test]
fn both_palms_stay_on_a_rolled_ball() {
    let mut p = Play::new(Detail::BROWSER, -2.0);
    (p.yaw, p.pitch) = (2.4, -0.3);
    let mut i = Input {
        roll: true,
        ..Default::default()
    };
    wait(&mut p, 1, i);
    i.roll = false;
    let mut worst: f32 = 0.0;
    for n in 0..240 {
        // walk, stop, turn, look up and down
        i.walk = Vec2::new(if n % 80 < 60 { 1.0 } else { 0.0 }, 0.0);
        p.yaw += (n as f32 * 0.05).sin() * 0.012;
        p.pitch = -0.3 - 0.4 * (n as f32 * 0.03).sin().abs();
        p.update(1.0 / 60.0, &i);
        if n < 30 {
            continue; // hands on their way to the ball
        }
        for h in [&p.arms.right, &p.arms.left] {
            let gap = (h.palm(glove::SKIN, 0.075) - p.roller.p).length() - p.roller.r;
            worst = worst.max(gap.abs());
        }
    }
    println!("palms within {:.1} cm of the ball's skin", worst * 100.0);
    assert!(worst < 0.03, "palms {:.1} cm off the ball", worst * 100.0);
}
