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

#[test]
fn the_shovel_cuts_heaves_and_lays_a_block() {
    let mut p = Play::new(Detail::BROWSER, -4.0);
    (p.yaw, p.pitch) = (2.4, -0.45);
    let tap = |k: fn(&mut Input)| {
        let mut i = Input::default();
        k(&mut i);
        i
    };
    wait(&mut p, 1, tap(|i| i.shovel = true));
    assert!(p.shovel.out, "the shovel comes out with empty hands");
    let cut = |p: &mut Play| {
        wait(p, 2, tap(|i| i.fire = true));
        wait(p, 45, Input::default());
    };
    cut(&mut p);
    let kg = p.shovel.kg;
    println!("first load {kg:.2} kg, drift {:.4} kg", p.drift());
    assert!(kg > 1.0 && kg <= 7.0, "a cut fills the blade: {kg} kg");
    assert!(p.drift().abs() < 0.01, "the load is booked: {}", p.drift());
    // heave it: it leaves the blade as flowing snow and broken pieces
    wait(&mut p, 2, tap(|i| i.fire = true));
    wait(&mut p, 30, Input::default());
    assert!(p.shovel.kg == 0.0 && p.snow.flowing() > 0, "heaved");
    // another load, laid down as built snow
    cut(&mut p);
    let (kg, built) = (p.shovel.kg, p.snow.w.volume());
    wait(&mut p, 2, tap(|i| i.scoop = true));
    wait(&mut p, 40, Input::default());
    let laid = (p.snow.w.volume() - built) * p.snow.w.rho;
    println!(
        "laid {kg:.2} kg as {laid:.2} kg of built snow, drift {:.4}",
        p.drift()
    );
    assert!(
        p.shovel.kg == 0.0 && (laid - kg).abs() < kg * 0.35,
        "laid as a block of about its own mass"
    );
    assert!(p.drift().abs() < 0.05, "drift {}", p.drift());
    wait(&mut p, 1, tap(|i| i.shovel = true));
    assert!(!p.shovel.out);
}

#[test]
fn an_igloo_goes_up_block_by_block() {
    let mut p = Play::new(Detail::BROWSER, -4.0);
    p.yaw = 2.4;
    let tap = |k: fn(&mut Input)| {
        let mut i = Input::default();
        k(&mut i);
        i
    };
    wait(&mut p, 1, tap(|i| i.igloo = true));
    assert!(p.icing, "an igloo is started in front");
    let n = p.igloo.as_ref().unwrap().blocks.len();
    println!(
        "{n} blocks, drift {:.4} kg after clearing the floor",
        p.drift()
    );
    assert!(
        (30..90).contains(&n),
        "a dome of courses, a keystone and a tunnel: {n}"
    );
    assert!(
        p.drift().abs() < 0.01,
        "the floor dug out is heaped round it"
    );
    for k in 0..3 {
        wait(&mut p, 12, Input::default());
        wait(&mut p, 2, tap(|i| i.fire = true));
        wait(&mut p, 25, Input::default());
        assert_eq!(p.igloo.as_ref().unwrap().placed, k + 1, "block {k} set");
    }
    // every block meets the dome's shell: centres between the inner and outer radius
    let g = p.igloo.as_ref().unwrap();
    for b in &g.blocks[..n - 11] {
        let r = (b.c + Vec3::new(0.0, 0.06, 0.0)).length();
        assert!(r > 1.25 && r < 1.6, "block centre at {r} m");
    }
    // put aside and back: the same igloo goes on
    wait(&mut p, 1, tap(|i| i.igloo = true));
    assert!(!p.icing);
    wait(&mut p, 1, tap(|i| i.igloo = true));
    assert!(p.icing && p.igloo.as_ref().unwrap().placed == 3);
}

#[test]
fn the_snowcat_ploughs_and_lets_you_out() {
    let mut p = Play::new(Detail::BROWSER, -4.0);
    p.yaw = 2.4;
    let mut i = Input {
        cat: true,
        ..Default::default()
    };
    wait(&mut p, 1, i);
    assert!(p.cat.on, "climbed into the cab");
    let (start, field) = (p.cat.p, p.snow.f.mass());
    i.cat = false;
    i.walk.x = 1.0;
    wait(&mut p, 150, i);
    let gone = Vec2::new(p.cat.p.x - start.x, p.cat.p.z - start.z).length();
    let moved = field - p.snow.f.mass();
    println!(
        "drove {gone:.1} m, {moved:.1} kg off the field, pile {:.1}, drift {:.4} kg",
        p.cat.pile,
        p.drift()
    );
    assert!(gone > 3.0, "it drives: {gone} m");
    assert!(
        p.cat.pile > 1.0 || moved.abs() > 1.0,
        "the blade moves snow"
    );
    assert!(p.drift().abs() < 0.05, "drift {}", p.drift());
    wait(&mut p, 60, Input::default());
    wait(
        &mut p,
        1,
        Input {
            cat: true,
            ..Default::default()
        },
    );
    assert!(!p.cat.on, "climbed out");
    let off = Vec2::new(p.cat.p.x, p.cat.p.z).distance(p.body.pos);
    assert!(off > 0.8 && off < 2.0, "beside the cab: {off} m");
}

#[test]
fn rivals_scoop_throw_and_go_down() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    p.set_fight(Some(fight::Level::Hard));
    let (mut thrown, mut struck, mut down) = (0, 0, 0);
    for _ in 0..60 * 25 {
        p.update(1.0 / 60.0, &Input::default());
        thrown += p.balls.list.iter().filter(|b| b.by > 0).count().min(1);
        for e in &p.events {
            match e {
                Event::Struck { .. } => struck += 1,
                Event::Down { .. } => down += 1,
                _ => {}
            }
        }
    }
    let f = &p.fight;
    println!(
        "{thrown} frames with a rival's ball in the air, {struck} hits, {down} down; {}; drift {:.4} kg",
        f.board(),
        p.drift()
    );
    assert!(thrown > 30, "the rivals throw");
    assert!(struck > 3, "and hit someone");
    assert!(down > 0, "someone went down");
    assert!(p.drift().abs() < 0.05, "drift {}", p.drift());
    for r in &f.rivals {
        let d = r.body.pos.length();
        assert!(d < 16.0, "{} stays in the clearing: {d} m", r.name);
    }
    p.set_fight(None);
    assert!(!p.fight.on && p.fight.held() == 0.0);
}

#[test]
fn each_showcase_scene_starts() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    let mut s = show::Show::default();
    for k in 0..show::ACTS.len() {
        s.go(&mut p, k);
        for _ in 0..45 {
            let i = s.step(&mut p, 1.0 / 30.0);
            p.update(1.0 / 30.0, &i);
        }
        assert_eq!(s.act, k);
        assert!(
            p.drift().abs() < 0.05,
            "{}: drift {}",
            show::ACTS[k].name,
            p.drift()
        );
    }
    s.stop(&mut p);
    assert!(p.view.is_none() && !p.fight.on);
}

/// The whole showcase, about two and a half minutes: `cargo test --release -p foreplay-snow
/// --features play -- --ignored showcase`.
#[test]
#[ignore]
fn the_showcase_plays_every_scene() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    let mut s = show::Show::default();
    s.go(&mut p, 0);
    let dt = 1.0 / 30.0;
    let (mut act, mut seen) = (0, vec![]);
    let mut top: f32 = 0.0;
    let mut blocks = 0;
    let (mut throws, mut last) = (0, 0.0);
    for _ in 0..30 * 200 {
        let i = s.step(&mut p, dt);
        if s.act != act {
            seen.push((show::ACTS[act].name, last));

            act = s.act;
            if act == 0 {
                break;
            }
        }
        p.update(dt, &i);
        last = p.drift();
        match show::ACTS[s.act].name {
            "Snowman" => top = top.max(p.roller.p.y),
            "Igloo" => blocks = blocks.max(p.igloo.as_ref().map_or(0, |g| g.placed)),
            "Fight" => throws += p.balls.list.iter().filter(|b| b.by > 0).count().min(1),
            _ => {}
        }
    }
    println!(
        "{seen:?}; snowman top ball at {top:.2} m, {blocks} igloo blocks, {throws} frames of throws"
    );
    assert_eq!(seen.len(), show::ACTS.len(), "every scene ran: {seen:?}");
    // a wall broken in the last seconds of a scene is still in the air as it ends; its lumps are
    // booked again once they land, so allow for some in flight
    for (name, d) in &seen {
        assert!(d.abs() < 0.5, "{name}: {d} kg unaccounted for");
    }
    assert!(top > 0.95, "the snowman got a head: top ball at {top} m");
    assert!(blocks >= 40, "the igloo went up: {blocks} blocks");
    assert!(throws > 10, "the rivals fought");
}
#[test]
fn balls_and_the_igloo_melt_away() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    p.yaw = 2.4;
    p.igloo = Some(igloo::Igloo::new(&mut p.snow, 3.0, 6.0, 0.0));
    let g = p.igloo.as_mut().unwrap();
    g.placed = g.blocks.len();
    let at = p.body.pos;
    p.roller.start(&mut p.snow, at.x + 0.8, at.y, 0.2);
    let (r0, kg0) = (p.roller.r, p.roller.kg);
    let floor = p.snow.f.surf(3.0, 6.0);
    let d0 = p.drift();
    p.weather(4.0, 60.0);
    let thin = p.igloo.as_ref().unwrap().blocks[0].thin;
    println!(
        "rolled ball {r0:.3} m {kg0:.1} kg -> {:.3} m {:.1} kg, blocks {:.0} mm thinner, drift {:.4}",
        p.roller.r,
        p.roller.kg,
        thin * 1e3,
        p.drift() - d0
    );
    assert!(p.roller.r < r0 - 0.02 && p.roller.kg < kg0 * 0.8);
    assert!(thin > 0.01 && thin < 0.03);
    assert!(
        (p.snow.f.surf(3.0, 6.0) - floor).abs() < 1e-3,
        "the floor is in the shade"
    );
    p.weather(6.0, 90.0);
    assert!(p.igloo.is_none(), "too thin to stand");
    let up = p.snow.d.mass();
    assert!(up > 100.0, "it came down in pieces: {up} kg");
    wait(&mut p, 240, Input::default());
    println!("drift {:.4} after it fell", p.drift() - d0);
    let hang = p.snow.d.l.iter().filter(|l| l.kg > 0.1);
    let hang = hang.map(|l| l.x.y - l.r - p.snow.f.surf(l.x.x, l.x.z));
    let hang = hang.fold(f32::MIN, f32::max);
    println!("highest piece {hang:.2} m over the snow under it");
    assert!(hang < 0.1, "nothing hangs in the air");
    let mut top = f32::MIN;
    for i in -20..=20 {
        for j in -20..=20 {
            top = top.max(p.snow.f.surf(3.0 + i as f32 * 0.1, 6.0 + j as f32 * 0.1));
        }
    }
    println!("highest snow {:.2} m over the floor", top - floor);
    assert!(top - floor < 1.0, "a heap, not spikes");
    assert!((p.drift() - d0).abs() < 0.5);
}
#[test]
fn a_ball_in_the_hand_melts() {
    let mut p = looking(-1.6, -0.75);
    wait(
        &mut p,
        1,
        Input {
            scoop: true,
            ..Default::default()
        },
    );
    wait(&mut p, 240, Input::default());
    let (r, kg, d) = (p.arms.r, p.arms.kg, p.drift());
    p.set_temp(5.0);
    wait(&mut p, 600, Input::default());
    println!(
        "{r:.4} m {kg:.3} kg -> {:.4} m {:.3} kg, drift {:.4}",
        p.arms.r,
        p.arms.kg,
        p.drift() - d
    );
    assert!(r > 0.02 && p.arms.r < r - 0.003 && p.arms.kg < kg * 0.8);
    assert!((p.drift() - d).abs() < 0.02);
}

/// Bodies without looks.
struct Plain;
impl folk::Cast for Plain {
    fn build(&self, who: usize) -> Option<(foreplay_motion::duo::Build, &'static str)> {
        Some((foreplay_motion::duo::Build::plain([1.68, 1.80, 1.74, 1.78][who]), ["Signe", "Kenji", "Imani", "Mateo"][who]))
    }
    fn draw(&mut self, _: &[(usize, &foreplay_motion::snowball::Playing)], _: f32) -> Vec<Vec<folk::Surface>> {
        vec![]
    }
}

/// Three rivals with bodies moved by `foreplay_motion` fight each other: they scoop real snow, throw
/// it by hand and hit, nobody jumps or gets hurt, and no snow is lost.
#[test]
fn rivals_with_their_own_bodies_fight() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    p.invite(Box::new(Plain));
    p.set_fight(Some(fight::Level::Normal));
    p.fight.demo = true;
    p.fight.goal = 99;
    assert_eq!(p.fight.rivals[1].name, "Kenji");
    let start = p.drift();
    let (mut threw, mut struck, mut fast, mut pain, mut far) = (0, 0, 0.0f32, (0.0f32, String::new()), 0.0f32);
    let mut last: Vec<Vec3> = vec![];
    let mut room = f32::MAX;
    for n in 0..60 * 60 {
        p.update(1.0 / 60.0, &Input::default());
        for e in &p.events {
            match e {
                Event::Throw(_) => threw += 1,
                Event::Struck { .. } => struck += 1,
                _ => {}
            }
        }
        let now: Vec<Vec3> = p.fight.rivals.iter().flat_map(|f| f.body.joints.into_iter().take(3).chain(f.body.hands)).collect();
        for (a, b) in last.iter().zip(&now) {
            fast = fast.max(a.distance(*b) * 60.0);
        }
        last = now;
        for f in &p.fight.rivals {
            let a = f.actor.as_ref().unwrap();
            let s = a.me.legs.strain(&a.now.wading.body);
            if n > 5 && s.0 > pain.0 {
                pain = s;
            }
            far = far.max(f.body.pos.length());
            // The middle of every wall, where only its snow has room.
            let at = f.body.pos;
            for ((ax, az), (bx, bz), ..) in WALLS {
                let (a, b) = (Vec2::new(ax, az), Vec2::new(bx, bz));
                let on = a + (b - a) * ((at - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                room = room.min(at.distance(on));
            }
        }
    }
    assert!(room > 0.33, "somebody walks through a wall: {room} m from its middle");
    println!("{room:.2} m to the walls, {threw} thrown, {struck} hit somebody, fastest part {fast:.1} m/s, strain {pain:.2?}, furthest out {far:.1} m, snow lost {:.4} kg", p.drift() - start);
    assert!(threw >= 9 && struck >= 2, "{threw} {struck}");
    assert!(fast < 14.0 && pain.0 <= 1.05 && far < 16.0, "{fast} {pain:?} {far}");
    assert!((p.drift() - start).abs() < 0.05, "{}", p.drift() - start);
}

/// The fight stops while somebody has snow in their hands that is no ball yet: it falls back.
#[test]
fn scooped_snow_is_not_lost_when_the_fight_stops() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    p.invite(Box::new(Plain));
    p.set_fight(Some(fight::Level::Normal));
    p.fight.demo = true;
    let start = p.drift();
    let loose = |p: &Play| p.fight.rivals.iter().filter(|f| !f.armed).map(|f| f.kg).sum::<f32>();
    let mut n = 0;
    while loose(&p) < 0.02 && n < 60 * 20 {
        p.update(1.0 / 60.0, &Input::default());
        n += 1;
    }
    assert!(loose(&p) >= 0.02, "nobody scooped");
    let held = loose(&p);
    p.set_fight(None);
    wait(&mut p, 30, Input::default());
    assert!((p.drift() - start).abs() < 0.002, "{held} kg in their hands, {} kg lost", p.drift() - start);
}

/// Without guests the igloo is finished early; it stands until the evening and no other begins.
#[test]
fn a_finished_igloo_stays_in_the_show() {
    let mut p = Play::new(Detail::BROWSER, -8.0);
    let mut s = show::Show::default();
    s.go(&mut p, 6);
    let (dt, mut most, mut done) = (1.0 / 30.0, 0, false);
    while s.act == 6 {
        let i = s.step(&mut p, dt);
        if s.act != 6 {
            break;
        }
        p.update(dt, &i);
        let placed = p.igloo.as_ref().map_or(0, |g| g.placed);
        assert!(placed >= most, "another igloo began: {placed} blocks after {most}");
        assert!(!done || !p.arms.has(), "digs before the finished igloo");
        most = placed;
        done = p.igloo.as_ref().is_some_and(|g| g.done());
    }
    assert!(done, "{most} blocks");
}

/// Whoever takes the shovel while a ball is leaving the hand has still thrown it, and can press the next.
#[test]
fn a_ball_flies_on_when_the_shovel_is_taken_up() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    p.invite(Box::new(Plain));
    p.view = Some(View { p: Vec3::new(3.0, 1.5, 3.0), at: Vec3::Y, fov: 50.0 });
    let dt = 1.0 / 60.0;
    let mut go = |p: &mut Play, i: Input, most: usize, until: &dyn Fn(&Play) -> bool| {
        for k in 0..most {
            p.update(dt, &if k == 0 { i.clone() } else { Input::default() });
            if until(p) {
                return true;
            }
        }
        false
    };
    go(&mut p, Input::default(), 30, &|_| false);
    assert!(go(&mut p, Input { scoop: true, ..Input::default() }, 900, &Play::has_a_ball), "no ball to throw");
    let threw = |p: &Play| p.events.iter().any(|e| matches!(e, Event::Throw(_)));
    assert!(!go(&mut p, Input { fire: true, ..Input::default() }, 6, &threw), "thrown before the shovel is taken");
    assert!(go(&mut p, Input { shovel: true, ..Input::default() }, 180, &threw), "the ball left the hand and was nowhere");
    assert!(p.shovel.out && p.cast.kg == 0.0, "{} kg still in the hands", p.cast.kg);
}

/// The show skips the dull middle of an igloo: whoever stood at the wall does not get the roof through their head.
#[test]
fn no_roof_grows_through_a_head() {
    let mut p = Play::new(Detail::BROWSER, -8.0);
    p.invite(Box::new(Plain));
    p.watch = Some((3.0, 0.5));
    p.warp(Vec2::new(3.4, 5.4), 0.0);
    wait(&mut p, 30, Input::default());
    wait(&mut p, 1, Input { igloo: true, ..Default::default() });
    let g = p.igloo.as_ref().unwrap();
    let (c, inner) = (g.c, g.size.inner);
    // up to the wall, as somebody who has just set a block
    p.body.pos = Vec2::new(c.x + 1.25, c.z);
    p.cast.you = None;
    wait(&mut p, 2, Input::default());
    p.igloo_up_to(12);
    for t in 0..60 {
        wait(&mut p, 1, Input::default());
        let head = p.body.joints[2];
        let d = Vec2::new(head.x - c.x, head.z - c.z).length();
        let room = c.y + 1.10 * (inner * inner - d * d).max(0.0).sqrt() - 0.06 - head.y;
        assert!(room > 0.10, "after {t} steps: {room} over the head, {d} from the middle");
    }
}

/// The walker as others see them does everything of the showcase with a body of their own: wading and
/// rolling a snowman.
#[test]
fn the_walker_has_a_body_too() {
    for act in [0, 1, 2, 3, 4] {
        let mut p = Play::new(Detail::BROWSER, -3.0);
        p.invite(Box::new(Plain));
        let mut s = show::Show::default();
        s.go(&mut p, act);
        let (mut fast, mut pain, mut gap, mut seen) = (0.0f32, (0.0f32, String::new(), 0.0), (0.0f32, 0.0, 0), 0);
        let mut last: Option<Vec<Vec3>> = None;
        let mut n = 0;
        let (mut loads, mut most, mut had) = (0, 0.0f32, 0.0);
        let (mut scoops, mut throws, mut splats) = (0, 0, vec![]);
        while s.act == act && s.on && n < 60 * 60 {
            let i = s.step(&mut p, 1.0 / 60.0);
            p.update(1.0 / 60.0, &i);
            n += 1;
            let t = n as f32 / 60.0;
            most = most.max(p.shovel.kg);
            loads += usize::from(p.shovel.kg == 0.0 && had > 0.4);
            had = p.shovel.kg;
            let Some(a) = &p.cast.you else {
                last = None;
                continue;
            };
            seen += 1;
            scoops += usize::from(a.now.scooped.is_some());
            throws += usize::from(a.now.thrown.is_some());
            splats.extend(p.events.iter().filter_map(|e| if let Event::Hit { p, board, .. } = e { Some((*p, *board, n as f32 / 60.0)) } else { None }));
            let g = &a.now.wading.body;
            let strain = a.me.legs.strain(g);
            if strain.0 > pain.0 {
                pain = (strain.0, strain.1, t);
            }
            if let Some(palms) = a.me.palms {
                for (k, name) in ["LeftHand", "RightHand"].into_iter().enumerate() {
                    let j = a.me.build().sk.find(&[name]).unwrap();
                    let off = (g.pos[j] + g.rot[j] * a.me.build().palms[k].at).distance(palms[k].0);
                    if off > 0.06 {
                        gap.2 += 1;
                    }
                    if off > gap.0 {
                        (gap.0, gap.1) = (off, t);
                    }
                }
            }
            let now: Vec<Vec3> = p.body.joints.iter().take(3).chain(&p.body.hands).copied().collect();
            // a scene may begin its next shot elsewhere
            if let Some(last) = last.as_ref().filter(|l| l[0].distance(now[0]) < 1.0) {
                fast = last.iter().zip(&now).map(|(a, b)| a.distance(*b) * 60.0).fold(fast, f32::max);
            }
            last = Some(now);
        }
        println!("{}: {seen} of {n} frames, fastest {fast:.1} m/s, strain {pain:.2?}, palms off by up to {gap:.2?}", show::ACTS[act].name);
        println!("  {loads} loads, up to {most:.1} kg");
        println!("  {scoops} handfuls, {throws} thrown, {splats:.2?}");
        assert!(act != 1 || scoops == 1, "{scoops} handfuls");
        assert!(act != 2 || scoops == 3 && throws == 3 && splats.iter().any(|s| s.1) && splats.iter().filter(|s| s.0.distance(Vec3::new(0.0, s.0.y, 7.8)) < 0.6).count() >= 2, "{scoops} handfuls, {throws} thrown, {splats:.2?}");
        assert!(act != 3 || loads >= 5 && most > 1.0, "{loads} loads of {most} kg");
        assert!(seen + 2 > n, "always there");
        // turning short with a ball still twists a hip further than is easy, for a moment
        assert!(fast < 8.0 && pain.0 < 2.0, "{fast} {pain:?}");
        assert!(p.drift().abs() < 0.05, "drift {}", p.drift());
    }
}

/// The walker's own body builds an igloo from the inside: low blocks, high ones, the keystone, out
/// through the doorway and the first stones before it. Blocks go with the hands, nobody walks
/// through a wall or gets hurt.
#[test]
fn the_walker_builds_an_igloo_by_hand() {
    let mut p = Play::new(Detail::BROWSER, -8.0);
    p.invite(Box::new(Plain));
    p.watch = Some((3.0, 0.5));
    p.warp(Vec2::new(3.4, 5.4), 0.0);
    wait(&mut p, 30, Input::default());
    wait(&mut p, 1, Input { igloo: true, ..Default::default() });
    let n = p.igloo.as_ref().unwrap().blocks.len();
    println!("{n} blocks");
    assert!((60..150).contains(&n), "{n}");
    let mut last: Option<(usize, Vec3)> = None;
    for (from, count) in [(0, 3), (n / 2, 2), (n - 13, 2), (n - 11, 2)] {
        p.igloo.as_mut().unwrap().placed = from;
        let (mut t, mut pain, mut fast, mut low, mut walls) = (0, (0.0f32, String::new(), 0), 0.0f32, 9.0f32, 9.0f32);
        let mut hands: Option<[Vec3; 2]> = None;
        let mut lowest = (0.0f32, 0.0f32);
        let mut beside = (0.0f32, 0);
        while p.icing && p.igloo.as_ref().unwrap().placed < from + count && t < 60 * 90 {
            p.update(1.0 / 60.0, &Input { fire: p.mason.left == 0, ..Default::default() });
            t += 1;
            let g = p.igloo.as_ref().unwrap();
            let you = p.cast.you.as_ref().unwrap();
            if let Some((q, _)) = g.held {
                if let Some((_, was)) = last.filter(|l| l.0 == g.placed) {
                    fast = fast.max(was.distance(q) * 60.0);
                }
                last = Some((g.placed, q));
            }
            hands = Some(p.body.hands);
            // Both palms on the ice, all the way.
            if let (Some((at, turn)), Some(_)) = (g.held, you.now.load) {
                let (_, yaw, _) = you.me.legs.place();
                let across = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
                let b = &you.now.wading.body;
                for (name, k, d) in [("LeftHand", 0, across), ("RightHand", 1, -across)] {
                    let j = you.me.build().sk.find(&[name]).unwrap();
                    let palm = b.pos[j] + b.rot[j] * you.me.build().palms[k].at;
                    if let Some(end) = g.end(turn, d) {
                        let off = ((palm - at).dot(d) - end).abs();
                        if off > beside.0 {
                            beside = (off, t);
                        }
                    }
                }
            }
            let s = you.me.legs.strain(&you.now.wading.body);
            if s.0 > pain.0 {
                pain = (s.0, s.1, t);
            }
            let head = p.body.joints[2];
            let d = Vec2::new(head.x - g.c.x, head.z - g.c.z).length();
            // Once the wall is up, there is the shell over them, or the doorway.
            if from > n - 14 && d < g.size.outer && g.placed + 11 >= n {
                let shell = 1.10 * (g.size.inner.powi(2) - d * d).max(0.0).sqrt() - 0.06;
                let roof = g.c.y + if d > 1.45 { shell.max(1.22) } else { shell };
                if roof - head.y < low {
                    low = roof - head.y;
                    lowest = (d, head.y - g.c.y);
                }
            }
            walls = walls.min((p.body.pos - Vec2::new(g.c.x, g.c.z)).length() - 1.95);
        }
        let g = p.igloo.as_ref().unwrap();
        println!("from {from}: {} set in {:.1} s, strain {pain:.2?}, a block goes at most {fast:.1} m/s, palms off the ice {beside:.3?}, room over the head {low:.2} {lowest:.2?}, hands {:.2?}, at {:.2} from the wall, stands {:?}", g.placed - from, t as f32 / 60.0, hands.map(|h| h[0].distance(h[1])), walls, p.body.pos - Vec2::new(g.c.x, g.c.z));
        assert!(g.placed == from + count, "{from}: only {}", g.placed);
        assert!(pain.0 < 1.05 && fast < 5.0, "{from}: {pain:?} {fast}");
        assert!(beside.0 < 0.08, "{from}: a palm leaves the ice, {beside:?}");
        assert!(low > 0.10, "{from}: the head goes through the lintel, {low}");
    }
}

/// Rolls the first ball of the snowman with a body of their own, seen from outside: a palm that
/// pushes lies on the snow and goes where that snow goes, there is always one that does, and the ball
/// does not start before.
#[test]
fn hands_push_the_ball_they_roll() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    p.invite(Box::new(Plain));
    let mut s = show::Show::default();
    s.go(&mut p, 4);
    let dt = 1.0 / 60.0;
    let mut was: Option<([Vec3; 2], Vec3, Quat)> = None;
    let (mut worst, mut slips, mut rolled, mut alone) = ((0.0f32, 0.0), (0.0f32, 0.0), 0.0, 0);
    let (mut held, mut all, mut sum, mut slid) = (0, 0, 0.0, 0.0);
    for n in 0..60 * 8 {
        let i = s.step(&mut p, dt);
        p.update(dt, &i);
        let t = n as f32 * dt;
        let Some(you) = p.cast.you.as_ref().filter(|_| p.roller.on) else { continue };
        let (g, b, ball) = (&you.now.wading.body, you.me.build(), &p.roller);
        let palms = [0, 1].map(|k| {
            let j = b.sk.find(&[["LeftHand", "RightHand"][k]]).unwrap();
            g.pos[j] + g.rot[j] * b.palms[k].at
        });
        let on = you.me.palms_on().unwrap_or([(Vec3::Y, false); 2]);
        if let Some((w, bp, bq)) = was {
            let turn = ball.q * bq.inverse();
            let v = (ball.p - bp).with_y(0.0).length() / dt;
            rolled += v * dt;
            let gap = palms.map(|q| q.distance(ball.p) - ball.skin(&p.snow, ball.q.inverse() * (q - ball.p).normalize()) - 0.005);
            let slip = [0, 1].map(|k| (palms[k] - (ball.p + turn * (w[k] - bp))).length() / dt);
            alone += usize::from(v > 0.02 && !on[0].1 && !on[1].1);
            for k in 0..2 {
                all += 1;
                if on[k].1 {
                    held += 1;
                    sum += gap[k].abs();
                    slid += slip[k];
                    if gap[k].abs() > worst.0 { worst = (gap[k].abs(), t); }
                    if slip[k] > slips.0 { slips = (slip[k], t); }
                }
            }
            let jumps = [0, 1].map(|k| (palms[k] - w[k]).length() / dt);
            if (n % 6 == 0 || jumps[0].max(jumps[1]) > 2.5) && std::env::var("SHOW").is_ok() {
                println!("{t:.2} r {:.3} v {v:.2} on {:?} gap {:.1?} slip {slip:.2?} jumps {jumps:.1?} {:.2?}", ball.r, on.map(|o| o.1), gap.map(|g| g * 100.0), on.map(|o| {
                    let n = Quat::from_rotation_y(-you.me.legs.place().1) * (ball.q * o.0);
                    [n.y.atan2(-n.z), n.x]
                }));
            }
        }
        was = Some((palms, ball.p, ball.q));
    }
    println!("rolled {rolled:.2} m to {:.3} m, a palm is on it {:.0}% of the time, {:.1} cm off on average, worst {worst:.3?}, slides {slips:.2?} m/s, rolls alone {alone}", p.roller.r, 100.0 * held as f32 / all as f32, 100.0 * sum / held as f32);
    assert!(rolled > 2.0 && alone == 0, "{rolled} {alone}");
    assert!(sum / (held as f32) < 0.008 && worst.0 < 0.025, "palms off the ball: {worst:?}");
    assert!(slid / (held as f32) < 0.25, "palms slide: {}", slid / held as f32);
}

/// With a body of their own the whole snowman is made by hand: each ball is rolled, lifted, carried over
/// and set on the one below. None jumps there by itself.
#[test]
fn the_walker_builds_a_snowman_by_hand() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    p.invite(Box::new(Plain));
    let mut s = show::Show::default();
    s.go(&mut p, 4);
    let dt = 1.0 / 60.0;
    let (mut was, mut fast, mut off, mut pain): (Option<Vec3>, f32, f32, f32) = (None, 0.0, 0.0, 0.0);
    let (mut set, mut r) = (vec![], 0.0);
    // How head and arms turn, seen from the hips, and the most that changes from one picture to the next.
    let mut turned: Option<([Quat; 5], [Vec3; 5])> = None;
    let mut jumps = [0.0f32; 5];
    for n in 0..60 * 90 {
        let i = s.step(&mut p, dt);
        if s.act != 4 {
            break;
        }
        p.update(dt, &i);
        let you = p.cast.you.as_ref().unwrap();
        let (g, b) = (&you.now.wading.body, you.me.build());
        pain = pain.max(you.me.legs.strain(g).0);
        let now = ["Head", "LeftArm", "LeftForeArm", "RightArm", "RightForeArm"].map(|j| g.rot[0].inverse() * g.rot[b.sk.find(&[j]).unwrap()]);
        let rate = turned.map_or([Vec3::ZERO; 5], |(was, _)| {
            std::array::from_fn(|k| {
                let q = now[k] * was[k].inverse();
                if q.w < 0.0 { -q } else { q }.to_scaled_axis() / dt
            })
        });
        if let Some((_, was)) = turned.filter(|_| n > 1) {
            jumps = std::array::from_fn(|k| jumps[k].max(rate[k].distance(was[k])));
        }
        turned = Some((now, rate));
        if let Some(l) = you.now.load.filter(|_| p.stacks()) {
            for (k, name) in ["LeftHand", "RightHand"].into_iter().enumerate() {
                let j = b.sk.find(&[name]).unwrap();
                off = off.max(((g.pos[j] + g.rot[j] * b.palms[k].at).distance(p.roller.p) - l.radius).abs());
            }
        }
        match (p.roller.on, was) {
            (true, Some(w)) => fast = fast.max(w.distance(p.roller.p) / dt),
            (false, Some(w)) => {
                fast = fast.max(w.distance(p.roller.p) / dt);
                set.push((p.roller.p, r));
                println!("set at {:.1} s", n as f32 * dt);
            }
            (true, None) => println!("starts at {:.1} s", n as f32 * dt),
            _ => {}
        }
        was = p.roller.on.then_some(p.roller.p);
        r = p.roller.r;
    }
    println!("{set:.2?}, a ball goes at most {fast:.1} m/s, palms off by up to {off:.3}, strain {pain:.2}, turning changes by {jumps:.1?} rad/s in a picture");
    // A skater's head changes by 1.5 at most, and the arms by 4; before one movement grew into the next this was 100.
    assert!(jumps[0] < 5.0 && jumps.iter().all(|j| *j < 9.0), "{jumps:?}");
    assert_eq!(set.len(), 3, "{set:?}");
    for w in set.windows(2) {
        let ((a, _), (b, r)) = (w[0], w[1]);
        assert!(b.y > a.y + r && (b - a).with_y(0.0).length() < 0.12, "{b} is not on {a}");
    }
    assert!(set[0].1 > set[1].1 && set[1].1 > set[2].1, "each smaller than the one below: {set:?}");
    assert!(fast < 4.0 && off < 0.08 && pain < 2.0, "{fast} {off} {pain}");
}
/// A tree or a target board between the camera and what that looks at, or right beside the camera
/// and in the picture.
fn before_the_camera(p: &Play) -> Option<Vec2> {
    let v = p.view.as_ref()?;
    let (eye, at) = (Vec2::new(v.p.x, v.p.z), Vec2::new(v.at.x, v.at.z));
    p.env.solids.iter().find_map(|s| {
        // Branches or the board, metres.
        let (c, room) = match s {
            env::Solid::Post { x, z, r, .. } if *r > 0.061 => (Vec2::new(*x, *z), 1.8),
            env::Solid::Board { c, .. } => (Vec2::new(c.x, c.z), 0.8),
            _ => return None,
        };
        let on = (c - eye).dot(at - eye) / (at - eye).length_squared();
        let between = (0.0..0.8).contains(&on) && c.distance(eye.lerp(at, on)) < room;
        let beside = c.distance(eye) < room + 0.7 && (c - eye).angle_to(at - eye).abs() < 0.7;
        (between || beside).then_some(c)
    })
}
#[test]
fn nothing_stands_before_the_camera_that_goes_along() {
    let found: Vec<_> = std::thread::scope(|s| {
        let all: Vec<_> = (0..show::ACTS.len())
            .map(|act| {
                s.spawn(move || {
                    let mut p = Play::new(Detail::BROWSER, -3.0);
                    let mut show = show::Show::default();
                    show.go(&mut p, act);
                    let mut found = vec![];
                    for n in 0..60 * 20 {
                        let i = show.step(&mut p, 1.0 / 60.0);
                        if show.act != act {
                            break;
                        }
                        p.update(1.0 / 60.0, &i);
                        found.extend(before_the_camera(&p).map(|c| (act + 1, n, c)));
                    }
                    found
                })
            })
            .collect();
        all.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    for act in 1..=8 {
        let of: Vec<_> = found.iter().filter(|f| f.0 == act).collect();
        println!("act {act}: {} pictures, {:?} to {:?}", of.len(), of.first(), of.last());
    }
    // The third throws at a board.
    assert!(found.iter().all(|f| f.0 == 3), "{:?}", found.iter().find(|f| f.0 != 3));
}
/// The plough clears a wall as high as its cab: nothing of it passes through whoever drives.
#[test]
fn no_wall_goes_through_the_cab() {
    let mut p = Play::new(Detail::BROWSER, -3.0);
    let mut show = show::Show::default();
    show.go(&mut p, 5);
    let (mut inside, mut trees) = (vec![], vec![]);
    let (from, mut last) = (p.snow.w.volume(), 0.0);
    for n in 0..60 * 15 {
        let i = show.step(&mut p, 1.0 / 60.0);
        if show.act != 5 {
            break;
        }
        assert!(p.cat.on, "nobody drives at {n}");
        p.update(1.0 / 60.0, &i);
        last = p.snow.w.volume();
        let turn = p.cat.turn();
        for k in 0..7 * 7 * 5 {
            let q = Vec3::new((k % 7) as f32 * 0.25 - 0.75, 1.0 + (k / 49) as f32 * 0.25, (k / 7 % 7) as f32 * 0.25 - 0.5);
            if p.snow.w.sample(c3(p.cat.p + turn * q)) < 0.0 {
                inside.push((n, q));
            }
        }
        trees.extend(before_the_camera(&p).map(|t| (n, p.time, t)));
    }
    println!("{} in the cab, {:?}; near trees {} {:?} {:?}; wall {from} to {last}", inside.len(), inside.first(), trees.len(), trees.first(), trees.iter().step_by(40).collect::<Vec<_>>());
    assert!(last < 0.9 * from, "no wall was broken");
    assert!(inside.is_empty() && trees.is_empty());
}
