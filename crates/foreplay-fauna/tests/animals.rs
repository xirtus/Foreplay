use bevy_math::{Quat, Vec2, Vec3, vec3};
use foreplay_fauna::{Body, Breed, Effort, Glance, Head, Intent, Part, Plan, Pose, Walker, bone};
use std::collections::HashMap;

/// Every kind there is.
fn all(seed: u64) -> [Plan; 47] {
    [
        Plan::deer(seed),
        Plan::elk(seed),
        Plan::stag(seed),
        Plan::horse(seed),
        Plan::bear(seed),
        Plan::raccoon(seed),
        Plan::mouse(seed),
        Plan::rat(seed),
        Plan::hare(seed, 0.0),
        Plan::squirrel(seed),
        Plan::wolf(seed),
        Plan::wolf_male(seed),
        Plan::labrador(seed),
        Plan::german_shepherd(seed),
        Plan::husky(seed),
        Plan::dachshund(seed),
        Plan::greyhound(seed),
        Plan::bulldog(seed),
        Plan::coyote(seed),
        Plan::hyena(seed),
        Plan::fox(seed),
        Plan::fox_cartoon(seed),
        Plan::lynx(seed),
        Plan::camel(seed),
        Plan::cow(seed),
        Plan::pig(seed),
        Plan::boar(seed),
        Plan::bison(seed),
        Plan::buffalo(seed),
        Plan::wildebeest(seed),
        Plan::gazelle(seed),
        Plan::bighorn(seed),
        Plan::llama(seed),
        Plan::giraffe(seed),
        Plan::puma(seed),
        Plan::lion(seed),
        Plan::lioness(seed),
        Plan::tiger(seed),
        Plan::leopard(seed),
        Plan::bobcat(seed),
        Plan::house_cat(&(&foreplay_fauna::house::SHORTHAIR).into(), seed),
        Plan::house_cat(&(&foreplay_fauna::house::MAINE_COON).into(), seed),
        Plan::zebra(seed),
        Plan::hippo(seed),
        Plan::elephant(seed),
        Plan::crocodile(seed),
        Plan::alligator(seed),
    ]
}

/// How much slower a small animal does the same thing.
fn pace(plan: &Plan) -> f32 {
    (plan.hip / 0.85).min(1.0).sqrt()
}

fn hills(p: Vec2) -> f32 {
    0.12 * p.y + 0.06 * (p.x * 2.1).sin() * (p.y * 1.7).cos()
}

#[test]
fn a_foot_on_the_ground_stays_there() {
    for plan in all(1).into_iter().chain([Plan::buck(2)]) {
        let k = pace(&plan);
        // A hippopotamus trots with a foot down until it is fast, and a grown
        // giraffe gallops so.
        let hoofed = plan.paws.is_none() && !plan.legs[0].sole && !matches!(plan.name, "hippopotamus" | "elephant" | "giraffe");
        for speed in [0.7, 1.3, 3.0, 5.5, 12.0] {
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.4);
            let want = Intent {
                turn: 0.25,
                ..Intent::go(speed * k)
            };
            let mut air = 0;
            w.step(0.004 * k, &want, hills);
            for _ in 0..3000 {
                let (stood, were) = (w.standing(), w.hooves());
                w.step(0.004 * k, &want, hills);
                for i in 0..4 {
                    if stood[i] && w.standing()[i] {
                        assert_eq!(were[i], w.hooves()[i], "a hoof slid at {speed} m/s");
                    }
                    let h = w.hooves()[i];
                    assert!(
                        h.y > hills(Vec2::new(h.x, h.z)) - 1e-3,
                        "a hoof went into the ground"
                    );
                }
                air += u32::from(w.standing().iter().all(|s| !s));
            }
            // A walk always has a foot down; a trot and a gallop fly a little.
            if hoofed || !(1.0..=9.0).contains(&speed) {
                assert_eq!(
                    air > 0,
                    // An elephant never leaves the ground.
                    speed > 2.0 && plan.name != "elephant",
                    "{air} steps of the {} in the air at {speed} m/s",
                    plan.name
                );
            }
        }
    }
}

#[test]
fn legs_reach_their_feet() {
    for plan in all(4) {
        let k = pace(&plan);
        for speed in [0.0, 1.2, 3.0, 5.5, 9.0, 12.0] {
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            let mut worst = 0.0f32;
            for i in 0..3000 {
                w.step(0.004 * k, &Intent::go(speed * k), hills);
                let pose = w.pose().joints;
                assert!(pose.iter().all(|(q, p)| q.is_finite() && p.is_finite()));
                if i < 1500 {
                    continue;
                }
                for i in (0..4).filter(|&i| w.standing()[i]) {
                    let (leg, toe) = (plan.legs[i], w.hooves()[i]);
                    let b = plan.bones[leg.foot];
                    let (turn, start) = pose[leg.foot];
                    worst = worst.max((start + turn * (b.tail - b.head)).distance(toe));
                }
            }
            println!(
                "{} at {speed} m/s: a foot is at most {:.1} cm from where it should be",
                plan.name,
                worst * 100.0
            );
            assert!(worst < 0.06 * plan.hip);
        }
    }
}

#[test]
fn legs_move_smoothly_and_stand_straight() {
    for plan in all(4) {
        let k = pace(&plan);
        for speed in [1.2, 3.0, 5.5, 12.0] {
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            for _ in 0..2500 {
                w.step(0.004 * k, &Intent::go(speed * k), |_| 0.0);
            }
            let (mut fast, mut bent) = (0.0f32, 0.0f32);
            let mut was = w.pose().joints;
            for _ in 0..500 {
                w.step(0.002 * k, &Intent::go(speed * k), |_| 0.0);
                let now = w.pose().joints;
                for (i, leg) in plan.legs.iter().enumerate() {
                    for k in [leg.upper, leg.lower, leg.cannon] {
                        fast = fast.max(now[k].0.angle_between(was[k].0) / (0.002 * pace(&plan)));
                    }
                    // An animal on its soles has a bent elbow and a flat wrist.
                    if leg.front && !leg.sole && w.standing()[i] {
                        let along = |k: usize| now[k].0 * (plan.bones[k].tail - plan.bones[k].head);
                        bent = bent.max(along(leg.lower).angle_between(along(leg.cannon)));
                    }
                }
                was = now;
            }
            println!(
                "{} at {speed} m/s: bones turn up to {fast:.0} rad/s, the standing knee bends {bent:.2}",
                plan.name
            );
            assert!(
                fast * k < 25.0 + 14.0 * speed,
                "a leg bone jumps: {fast} rad/s"
            );
            assert!(bent < 0.12, "a standing knee buckles: {bent}");
        }
    }
}

#[test]
fn a_grazing_animal_reaches_the_grass() {
    for plan in all(5) {
        let mut w = Walker::new(&plan, Vec3::ZERO, 1.0);
        for _ in 0..1000 {
            w.step(0.005, &Intent::STAND.head(Head::Ground), |_| 0.0);
        }
        let (turn, start) = w.pose().joints[bone::HEAD];
        let mouth = start + turn * (plan.mouth - plan.bones[bone::HEAD].head);
        assert!(
            (0.0..0.05 * pace(&plan).powi(2)).contains(&mouth.y),
            "the lips of the {} are {} m up",
            plan.name,
            mouth.y
        );
    }
}

#[test]
fn a_horse_has_four_gaits() {
    let plan = Plan::horse(1);
    for (speed, gait) in [(1.6, 0.0), (3.6, 1.0), (6.0, 2.0), (13.0, 3.0)] {
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
        for _ in 0..3000 {
            w.step(0.005, &Intent::go(speed), |_| 0.0);
        }
        assert_eq!(w.gait, gait, "at {speed} m/s");
    }
}

#[test]
fn small_animals_change_gait_sooner() {
    let run = |k: f32| {
        let mut plan = Plan::deer(1);
        plan.scale(k);
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
        for _ in 0..2000 {
            w.step(0.005, &Intent::go(1.6), |_| 0.0);
        }
        w.gait
    };
    assert_eq!(run(1.0), 0.0);
    assert_eq!(run(0.5), 1.0);
}

#[test]
fn the_skin_is_closed_and_hangs_on_its_bones() {
    // The last three are laid in nets of several sizes, see below.
    let one =
        |p: &Plan| !["hippopotamus", "elephant", "Nile crocodile", "American alligator"].contains(&p.name);
    for plan in all(2).into_iter().filter(one) {
        closed(plan);
    }
    closed(Plan::calf(2, Breed::Jersey));
    closed(Plan::bull(2, Breed::Hereford));
}

#[test]
fn a_hippopotamus_and_an_elephant_have_no_hole_in_their_skin() {
    held(&Plan::hippo(2), 0.03);
    held(&Plan::elephant(2), 0.05);
}

#[test]
fn a_crocodile_and_an_alligator_have_no_hole_in_their_skin() {
    held(&Plan::crocodile(2), 0.016);
    held(&Plan::alligator(2), 0.014);
}

#[test]
fn a_crocodile_drags_its_tail_and_not_its_belly() {
    for plan in [Plan::crocodile(1), Plan::alligator(1)] {
        let body = plan.grow(0.02);
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.3);
        let lowest = |w: &Walker, on: &dyn Fn(u8) -> bool| {
            let skin = body.posed(&w.pose());
            let mine = body
                .vertices
                .iter()
                .zip(&skin)
                .filter(|(v, _)| on(v.bones[0]));
            mine.map(|(_, p)| p.0.y).fold(f32::MAX, f32::min)
        };
        let tail = |b: u8| usize::from(b) == bone::TAIL || b >= 27;
        let trunk = |b: u8| usize::from(b) <= bone::HEAD;
        for speed in [0.4, 1.0, 3.0] {
            for i in 0..1500 {
                w.step(0.004, &Intent::go(speed), |_| 0.0);
                if i > 1000 && i % 25 == 0 {
                    let (tail, trunk) = (lowest(&w, &tail), lowest(&w, &trunk));
                    assert!(
                        (-0.02..0.03).contains(&tail),
                        "the tail of the {} at {tail}",
                        plan.name
                    );
                    assert!(trunk > 0.02, "the belly of the {} at {trunk}", plan.name);
                }
            }
        }
        for _ in 0..1500 {
            w.step(0.004, &Intent::STAND, |_| 0.0);
        }
        w.rest(true);
        for _ in 0..3000 {
            w.step(0.004, &Intent::STAND, |_| 0.0);
        }
        let low = lowest(&w, &|_| true);
        let trunk = lowest(&w, &trunk);
        assert!(
            (-0.035..0.02).contains(&low),
            "the {} lies at {low}",
            plan.name
        );
        assert!((-0.02..0.03).contains(&trunk), "its belly is at {trunk}");
    }
}

fn held(plan: &Plan, cell: f32) {
    let body = plan.grow(cell);
    for v in &body.vertices {
        assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        assert!(v.normal.is_normalized() && v.pos.is_finite());
    }
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for t in body.indices.chunks(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    // Where one net ends, another has to lie under its edge.
    let mids: Vec<Vec3> = body
        .indices
        .chunks(3)
        .map(|t| {
            t.iter()
                .map(|&i| body.vertices[i as usize].pos)
                .sum::<Vec3>()
                / 3.0
        })
        .collect();
    let mut last = 0;
    for (&(a, b), _) in edges.iter().filter(|(_, n)| **n != 0) {
        let own = |t: &[u32]| t.contains(&a) || t.contains(&b);
        let at = body.vertices[a as usize].pos;
        let held = body
            .indices
            .chunks(3)
            .zip(&mids)
            .any(|(t, m)| m.distance_squared(at) < cell * cell && !own(t));
        assert!(held, "the skin ends at {at}");
        last += 1;
    }
    assert!(last > 0, "it is one net now: test it with the others");
}

fn closed(mut plan: Plan) {
    plan.antlers.clear();
    let body: Body = plan.grow(0.012 * pace(&plan).powi(2));
    for v in &body.vertices {
        assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        assert!(v.normal.is_normalized() && v.pos.is_finite());
    }
    // Ears and eyes are sheets of their own, after the skin. An ear begins half
    // on the head, or, where it has a root down in the cheek, wholly on it.
    let skin = body
        .vertices
        .iter()
        .position(|v| v.bones[0] == bone::EAR_L as u8 && matches!(v.weights[0], 0.5 | 0.0));
    let skin = skin.expect("a deer has ears") as u32;
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for t in body.indices.chunks(3).filter(|t| t[0] < skin) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    assert!(edges.values().all(|&n| n == 0), "the skin has a hole");
}

#[test]
fn a_standing_animal_looks_the_way_it_was_grown() {
    // Muscles at their resting length, with nothing to do, leave the skin alone.
    let plan = Plan::horse(6);
    let body = plan.grow(0.03);
    let pose = Pose {
        joints: body
            .rest
            .iter()
            .map(|&p| (bevy_math::Quat::IDENTITY, p))
            .collect(),
        stream: Vec3::ZERO,
        effort: Effort::default(),
    };
    for (v, p) in body.vertices.iter().zip(body.posed(&pose)) {
        assert!(v.pos.distance(p.0) < 1e-3, "{} moved to {}", v.pos, p.0);
    }
}

#[test]
fn muscles_work_when_it_runs() {
    for plan in all(7) {
        let k = pace(&plan);
        let body = plan.grow(0.04 * k * k);
        assert!(body.muscles.len() >= 80);
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
        for _ in 0..2000 {
            w.step(0.004 * k, &Intent::go(9.0 * k), |_| 0.0);
        }
        let (mut thin, mut thick) = (f32::MAX, 0.0f32);
        for _ in 0..200 {
            w.step(0.004 * k, &Intent::go(9.0 * k), |_| 0.0);
            let pose = w.pose();
            for m in &body.muscles {
                let s = m.state(&body.rest, &pose);
                assert!((0.0..=1.0).contains(&s.effort));
                if ["semitendinosus", "caudofemoralis longus"].contains(&m.name) {
                    (thin, thick) = (thin.min(s.thickness), thick.max(s.thickness));
                }
            }
        }
        assert!(
            thick > thin * 1.15,
            "the {}'s thigh only went from {thin} to {thick}",
            plan.name
        );
    }
}

#[test]
fn the_skeleton_lies_inside_the_skin() {
    for plan in all(8) {
        let bones = plan.skeleton(0.012 * pace(&plan).powi(2));
        let far = |p: Vec3| {
            // Flesh swells a little where two parts melt together.
            let near = |f: &foreplay_fauna::Flesh| {
                let ab = f.b - f.a;
                let t = ((p - f.a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
                p.distance(f.a + ab * t) - f.ra.max(f.rb) * f.wide.max(1.0) - 0.25 * f.soft
            };
            // A head that is one measured skin is no row of capsules.
            let near = plan.flesh.iter().map(near).fold(f32::MAX, f32::min);
            near.min(plan.outside(p))
        };
        for v in &bones.vertices {
            let out = far(v.pos);
            assert!(
                out < 0.03 * plan.hip,
                "bone {} of the {} sticks out {out} m at {}",
                v.bones[0],
                plan.name,
                v.pos
            );
        }
    }
}

/// Shares of the body's weight, in thousandths: heart and liver as published
/// for each kind, with room for how the trunk squeezes them.
#[test]
fn organs_are_inside_and_weigh_what_they_should() {
    let published = [
        (9.0, 17.0),
        // No table for elk and red deer: as for the deer.
        (9.0, 17.0),
        (9.0, 17.0),
        (7.6, 10.5),
        (7.0, 22.0),
        (7.5, 33.0),
        (6.0, 50.0),
        // The rat as the mouse.
        (6.0, 40.0),
        (8.5, 30.0),
        (6.0, 38.0),
        (8.0, 30.0),
        // The male as the female.
        (8.0, 30.0),
        // Six dogs, Brown and others 1997.
        (7.8, 33.0),
        (7.8, 33.0),
        (7.8, 33.0),
        (7.8, 33.0),
        (7.8, 33.0),
        (7.8, 33.0),
        // The wolf's small cousins as the wolf.
        (8.0, 30.0),
        // The hyena as the wolf too: no table was found.
        (8.0, 30.0),
        (8.0, 30.0),
        (8.0, 30.0),
        (5.0, 25.0),
        // The camel is not compared; then cow, pig, boar and the buffaloes.
        (f32::NAN, f32::NAN),
        (4.5, 13.0),
        (3.6, 16.0),
        (6.0, 20.0),
        (4.5, 13.0),
        (4.5, 13.0),
        // No published weights found for the wildebeest, the gazelle,
        // the bighorn and the llama.
        (f32::NAN, f32::NAN),
        (f32::NAN, f32::NAN),
        (f32::NAN, f32::NAN),
        (f32::NAN, f32::NAN),
    ];
    let known = all(9).into_iter().zip(published);
    let crocs = [Plan::crocodile(9), Plan::alligator(9)].map(|p| (p, (1.8, 11.0)));
    let elephant = [(Plan::elephant(9), (4.6, 16.0))];
    let lean = [Plan::wolf_lean(9, false), Plan::fox_lean(9), Plan::coyote_lean(9)];
    let lean = lean.map(|p| (p, (8.0, 30.0)));
    for (plan, (heart, liver)) in known.chain(crocs).chain(elephant).chain(lean).filter(|k| k.1.0.is_finite()) {
        let inside = plan.innards(0.010 * plan.hip);
        for (name, share) in [("heart", heart), ("liver", liver)] {
            let organ = inside.organs.iter().find(|o| o.name == name);
            let organ = organ.expect("every animal has one");
            let got = organ.litres * 1.05 / plan.mass * 1000.0;
            println!("{}: {name} {got:.1} of {share}", plan.name);
            assert!(
                (0.5..1.6).contains(&(got / share)),
                "the {name} of the {} is {got} thousandths, not {share}",
                plan.name
            );
        }
        for v in &inside.body.vertices {
            assert!(v.pos.is_finite() && v.normal.is_finite());
            let near = |f: &foreplay_fauna::Flesh| {
                let ab = f.b - f.a;
                let t = ((v.pos - f.a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
                v.pos.distance(f.a + ab * t) - f.ra.max(f.rb) * f.wide.max(1.0) - 0.25 * f.soft
            };
            let out = plan.flesh.iter().map(near).fold(f32::MAX, f32::min);
            assert!(
                out < 0.03 * plan.hip,
                "something in the {} sticks out {out} m at {}",
                plan.name,
                v.pos
            );
        }
    }
}

#[test]
fn horse_stomach_sits_above_the_dorsal_colon() {
    let plan = Plan::horse(3);
    let cell = 0.006 * plan.hip;
    let inside = plan.innards(cell);
    let organ = |name: &str| inside.organs.iter().find(|o| o.name == name).unwrap();
    // Check the chart's existing weight targets as well. Shrinking an
    // organ out of the way would give a misleadingly clear section.
    for (name, share) in [("stomach", 22.0), ("liver", 10.5), ("spleen", 2.2)] {
        let ratio = organ(name).litres * 1.05 * 1000.0 / plan.mass / share;
        assert!((0.8..1.2).contains(&ratio), "{name} at {ratio} of target");
    }
    // Compare opposing surfaces at the left gastric body. A narrow strip
    // catches a sloping edge, so allow a few cells at each sample.
    for x in [0.04, 0.08, 0.10] {
        let section = |name: &str| {
            inside.body.indices[organ(name).indices.clone()]
                .iter()
                .map(|&i| inside.body.vertices[i as usize].pos)
                .filter(|p| (p.x - x).abs() < 2.0 * cell && p.z.abs() < 2.0 * cell)
                .map(|p| p.y)
                .fold((f32::MAX, f32::MIN), |(lo, hi), y| (lo.min(y), hi.max(y)))
        };
        let (floor, roof) = section("stomach");
        let (low, high) = section("great colon");
        assert!(floor < roof && low < high, "missing surface at {x} m");
        assert!(high - floor < 4.0 * cell, "colon above stomach floor by {} m", high - floor);
    }
}

/// Twelve horses in PMC7341236: skull 53.6 cm long, 22.6 across the cheekbones,
/// jaw 27.2 deep. A live head has skin, lips and muscle on top of that.
#[test]
fn a_horse_has_the_head_of_a_horse() {
    let mut plan = Plan::horse(5);
    // As it is drawn, whatever size this one grew to.
    plan.scale(1.215 / plan.hip);
    let body = plan.grow(0.008);
    let head = plan.bones[bone::HEAD];
    let down = (head.tail - head.head).normalize();
    let up = vec3(0.0, down.z, -down.y);
    let on: Vec<(f32, f32, f32)> = body
        .vertices
        .iter()
        .filter(|v| v.bones[0] as usize == bone::HEAD && v.weights[0] > 0.5 && v.hair > 0.001)
        .map(|v| {
            let d = v.pos - head.head;
            (v.pos.x.abs(), d.dot(down), d.dot(up))
        })
        .collect();
    let span = |t: [f32; 2], f: fn(&(f32, f32, f32)) -> f32| {
        let some = on.iter().filter(|p| p.1 > t[0] && p.1 < t[1]).map(f);
        some.fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)))
    };
    let long = span([-1.0, 1.0], |p| p.1);
    let wide = span([0.12, 0.24], |p| p.0).1 * 2.0;
    let jaw = span([0.13, 0.20], |p| p.2);
    let nose = span([0.47, 0.54], |p| p.0).1 * 2.0;
    println!("long {long:?} wide {wide} jaw {jaw:?} nose {nose}");
    assert!((0.56..0.66).contains(&(long.1 - long.0)));
    assert!((0.21..0.255).contains(&wide));
    assert!((0.26..0.31).contains(&(jaw.1 - jaw.0)));
    assert!((0.11..0.15).contains(&nose));
}

/// The nostrils go in, and the skin still has no hole in it.
#[test]
fn a_horse_breathes_through_its_nose() {
    let plan = Plan::horse(5);
    let deepest = |p: &Plan| {
        let body = p.grow(0.008);
        let nose = p.bones[bone::HEAD].tail;
        body.vertices
            .iter()
            .filter(|v| v.pos.distance(nose) < 0.10 && v.hair == 0.0)
            .map(|v| v.pos.x.abs())
            .fold(f32::MAX, f32::min)
    };
    assert!(deepest(&plan) < 0.035);
}

#[test]
fn a_deer_lies_down_and_gets_up_again() {
    let plan = Plan::deer(3);
    let body = plan.grow(0.03);
    let mut deer = Walker::new(&plan, Vec3::ZERO, 0.4);
    let lowest = |deer: &Walker| {
        let skin = body.posed(&deer.pose());
        let low = skin.iter().map(|v| v.0.y).fold(f32::MAX, f32::min);
        let high = skin.iter().map(|v| v.0.y).fold(f32::MIN, f32::max);
        (low, high)
    };
    for _ in 0..60 {
        deer.step(0.02, &Intent::STAND, |_| 0.0);
    }
    let stood = lowest(&deer).1;
    deer.rest(true);
    for _ in 0..300 {
        deer.step(0.02, &Intent::STAND, |_| 0.0);
        assert!(lowest(&deer).0 > -0.09, "{:?}", lowest(&deer));
    }
    assert_eq!(deer.down(), 1.0);
    let (low, high) = lowest(&deer);
    assert!(low < 0.02 && high < stood - 0.35, "{low} {high} {stood}");
    // It is asked to run: first it gets up, then it goes.
    deer.rest(false);
    let at = deer.at;
    deer.step(0.02, &Intent::go(8.0), |_| 0.0);
    assert!(deer.at.distance(at) < 0.01);
    for _ in 0..200 {
        deer.step(0.02, &Intent::go(8.0), |_| 0.0);
    }
    let far = deer.at.distance(at);
    assert!(deer.down() == 0.0 && far > 4.0, "{} {far}", deer.down());
}

#[test]
fn fur_grows_on_the_skin_and_goes_with_it() {
    let plan = Plan::wolf(2);
    let bare = plan.grow(0.02);
    let furred = bare.furred(3000);
    let old = bare.vertices.len();
    let locks = (furred.vertices.len() - old) / 7;
    assert!((2900..=3000).contains(&locks), "{locks} locks");
    assert_eq!(
        furred.indices.len() - bare.indices.len(),
        locks * 15,
        "five triangles each"
    );
    let mut wolf = Walker::new(&plan, Vec3::ZERO, 0.0);
    for _ in 0..200 {
        wolf.step(0.01, &Intent::go(1.3), |_| 0.0);
    }
    let posed = furred.posed(&wolf.pose());
    for lock in posed[old..].chunks(7).step_by(50) {
        let root = (lock[0].0 + lock[1].0) * 0.5;
        let near = posed[..old].iter().map(|p| p.0.distance(root));
        let near = near.fold(f32::MAX, f32::min);
        assert!(near < 0.035, "a lock {near} m off the skin");
        assert!(lock[6].0.distance(root) < 0.20, "a lock torn apart");
    }
}

/// The head looks into a turn first and the trunk follows; a start puts the
/// weight on the haunches and a stop on the front legs; and going on straight
/// the body is straight again.
#[test]
fn the_body_leads_its_way() {
    for plan in all(4) {
        let k = pace(&plan);
        let dt = 0.004 * k;
        // How far the head and the chest point to the left of the hips, and how
        // far the nose end of the trunk is up, in radians.
        let see = |w: &Walker| {
            let j = w.pose().joints;
            let way = |b: usize| j[b].0 * Vec3::Z;
            let side = |b: usize| {
                let (a, h) = (way(b), way(bone::PELVIS));
                (h.z * a.x - h.x * a.z).atan2(h.x * a.x + h.z * a.z)
            };
            [
                side(bone::HEAD),
                side(bone::CHEST),
                way(bone::LOIN).y.asin(),
            ]
        };
        // Over a whole stride, so that the gait itself is not counted.
        let mean = |w: &mut Walker, want: &Intent, n: usize| {
            let mut all = [0.0f32; 3];
            for _ in 0..n {
                w.step(dt, want, |_| 0.0);
                all.iter_mut()
                    .zip(see(w))
                    .for_each(|(a, s)| *a += s / n as f32);
            }
            all
        };
        // About 500 steps, but whole strides: a crocodile sways far to each side.
        let whole = |w: &Walker| {
            let one = w.stride() / (w.speed * dt);
            ((500.0 / one).round().max(1.0) * one).round() as usize
        };
        let go = Intent::go(2.5 * k);
        let turn = Intent {
            turn: 1.2 / k,
            ..go
        };
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
        let start = mean(&mut w, &go, 60)[2];
        mean(&mut w, &go, 1500);
        let n = whole(&w);
        let on = mean(&mut w, &go, n);
        // Against one that goes straight on, for a part of a stride.
        let same = mean(&mut w.clone(), &go, 60);
        let mut first = mean(&mut w, &turn, 60);
        first.iter_mut().zip(same).for_each(|(f, s)| *f -= s);
        let bent = mean(&mut w, &turn, 500);
        mean(&mut w, &go, 1000);
        let n = whole(&w);
        let after = mean(&mut w, &go, n);
        let stop = mean(&mut w, &Intent::STAND, 60)[2];
        println!(
            "{}: on {on:.2?} first {first:.2?} bent {bent:.2?} start {start:.2} stop {stop:.2}",
            plan.name
        );
        assert!(on[0].abs() < 0.03 && on[1].abs() < 0.03 && after[1].abs() < 0.03);
        // One with hardly a neck turns nearly in one piece, and a giraffe's long
        // one is slow to come round.
        let ahead = if matches!(plan.name, "hippopotamus" | "elephant" | "giraffe") {
            1.2
        } else {
            1.8
        };
        assert!(first[0] > ahead * first[1] && bent[1] > 0.05 && bent[0] > 1.5 * bent[1]);
        assert!(start > on[2] + 0.01 && stop < on[2] - 0.01, "{}", plan.name);
    }
}

/// Down, up, and up again from halfway: no bone jumps, none goes into the
/// ground, and it stands on its feet again.
#[test]
fn lying_down_and_getting_up_never_jerks() {
    let plans = [
        Plan::cow(3),
        Plan::deer(3),
        Plan::horse(3),
        Plan::labrador(3),
        Plan::lion(3),
        Plan::wolf(3),
    ];
    for plan in plans {
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.4);
        let dt = 0.005;
        let mut last: Option<(Vec<Vec3>, Vec<Vec3>)> = None;
        let (g, h) = (9.81f32, plan.hip);
        for i in 0..10_000 {
            // Up from halfway the first time, then all the way.
            let lies = matches!(i, 400..700 | 2200..5000);
            w.rest(lies);
            w.step(dt, &Intent::STAND, |_| 0.0);
            let ends: Vec<Vec3> = plan
                .bones
                .iter()
                .zip(&w.pose().joints)
                .map(|(b, (turn, at))| *at + *turn * (b.tail - b.head))
                .collect();
            for leg in plan.legs {
                let y = ends[leg.foot].y;
                assert!(y > -0.03 * h, "a foot of the {} is at {y}, step {i}", plan.name);
            }
            let mut speed = vec![Vec3::ZERO; ends.len()];
            if let Some((was, before)) = &last {
                // Ears and tails flick as they like.
                let legs = plan.legs.iter().flat_map(|l| [l.upper, l.lower, l.cannon, l.foot]);
                for k in legs.chain([bone::LOIN, bone::PELVIS, bone::CHEST, bone::HEAD]) {
                    speed[k] = (ends[k] - was[k]) / dt;
                    let (v, dv) = (speed[k].length(), speed[k].distance(before[k]));
                    assert!(v < 5.0 * (g * h).sqrt(), "{} bone {k}: {v} m/s, step {i}", plan.name);
                    if i > 5 {
                        assert!(
                            dv < 0.4 * (g * h).sqrt(),
                            "{} bone {k} jumps by {dv} m/s, step {i}",
                            plan.name
                        );
                    }
                }
            }
            last = Some((ends, speed));
        }
        assert!(w.down() == 0.0);
        assert!(w.standing() == [true; 4], "{} stands", plan.name);
    }
}

/// Down on its haunches and up, also from halfway, and a cat washes its face there: no
/// bone jumps, none goes into the ground, no foot is torn from its leg, and it stands on
/// its feet again.
#[test]
fn sitting_down_and_getting_up_never_jerks() {
    let cat = Plan::house_cat(&(&foreplay_fauna::house::SHORTHAIR).into(), 3);
    for plan in [cat, Plan::lynx(3), Plan::lion(3), Plan::wolf(3), Plan::fox(3), Plan::labrador(3)] {
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.4);
        let dt = 0.005;
        let quick = (9.81 * plan.hip).sqrt();
        let mut last: Option<(Vec<Vec3>, Vec<Vec3>)> = None;
        let mut sat = 0.0f32;
        for i in 0..7000 {
            // Up from halfway the first time, then all the way.
            assert!(w.sit(matches!(i, 300..460 | 1400..5000)));
            w.washes(matches!(i, 2400..4400));
            let head = if matches!(i, 1000..1300 | 4500..4900) { Head::Howl } else { Head::Easy };
            w.step(dt, &Intent { head, ..Intent::STAND }, |_| 0.0);
            sat = sat.max(w.sitting());
            let pose = w.pose();
            let ends: Vec<Vec3> = plan.bones.iter().zip(&pose.joints).map(|(b, (turn, at))| *at + *turn * (b.tail - b.head)).collect();
            for (n, leg) in plan.legs.iter().enumerate() {
                for k in [leg.lower, leg.cannon, leg.foot] {
                    let y = ends[k].y;
                    assert!(y > -0.03 * plan.hip, "bone {k} of the {} is at {y}, step {i}", plan.name);
                }
                let off = ends[leg.foot].distance(w.hooves()[n]);
                // A paw at the face is where its leg has it.
                let washes = n == 0 && (2400..4900).contains(&i);
                assert!(washes || off < 0.12 * plan.hip, "foot {n} of the {} is {off} m off, step {i}", plan.name);
            }
            let mut speed = vec![Vec3::ZERO; ends.len()];
            if let Some((was, before)) = &last {
                let legs = plan.legs.iter().flat_map(|l| [l.upper, l.lower, l.cannon, l.foot]);
                for k in legs.chain([bone::LOIN, bone::PELVIS, bone::CHEST, bone::HEAD, bone::TAIL]) {
                    speed[k] = (ends[k] - was[k]) / dt;
                    let (v, dv) = (speed[k].length(), speed[k].distance(before[k]));
                    assert!(v < 3.0 * quick, "{} bone {k}: {v} m/s, step {i}", plan.name);
                    // It lifts its feet a little more briskly than one that lies down.
                    assert!(i < 6 || dv < 0.55 * quick, "{} bone {k} jumps by {dv} m/s, step {i}", plan.name);
                }
            }
            last = Some((ends, speed));
        }
        assert!(sat > 0.99, "the {} sits down", plan.name);
        assert!(w.sitting() == 0.0);
        assert!(w.standing() == [true; 4], "{} stands", plan.name);
    }
    // A cow does not.
    assert!(!Walker::new(&Plan::cow(3), Vec3::ZERO, 0.0).sit(true));
}

/// It curls up once it lies and uncurls before it gets up, whenever it changes its mind,
/// and no part of it goes through the ground or jumps.
#[test]
fn curling_up_and_getting_up_never_jerks() {
    let cat = Plan::house_cat(&(&foreplay_fauna::house::SHORTHAIR).into(), 3).with_jaws();
    for plan in [cat, Plan::lynx(4), Plan::wolf(3), Plan::fox(3), Plan::fox(4), Plan::labrador(3)] {
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.4);
        let dt = 0.005;
        let quick = (9.81 * plan.hip).sqrt();
        let mut last: Option<(Vec<Vec3>, Vec<Vec3>)> = None;
        let mut round = 0.0f32;
        let mut tail = vec![];
        for (k, b) in plan.bones.iter().enumerate() {
            if b.parent.is_some_and(|up| up == bone::TAIL || tail.contains(&up)) {
                tail.push(k);
            }
        }
        for i in 0..5600 {
            // Up from halfway the first time, then all the way.
            w.rest(matches!(i, 300..1050 | 1800..4200));
            assert!(w.curl_up(matches!(i, 300..1050 | 1800..3000 | 3100..4200)));
            w.step(dt, &Intent::STAND, |_| 0.0);
            round = round.max(w.curled());
            assert!(w.curled() < 0.03 || w.down() > 0.95, "{} gets up curled {}", plan.name, w.curled());
            let pose = w.pose();
            let ends: Vec<Vec3> = plan.bones.iter().zip(&pose.joints).map(|(b, (turn, at))| *at + *turn * (b.tail - b.head)).collect();
            let legs = plan.legs.iter().flat_map(|l| [l.upper, l.lower, l.cannon, l.foot]);
            let mut speed = vec![Vec3::ZERO; ends.len()];
            for k in legs.chain([bone::LOIN, bone::PELVIS, bone::CHEST, bone::NECK, bone::HEAD, bone::TAIL]).chain(tail.iter().copied()) {
                assert!(ends[k].y > -0.03 * plan.hip, "bone {k} of the {} is at {}, step {i}", plan.name, ends[k].y);
                let Some((was, before)) = &last else { continue };
                speed[k] = (ends[k] - was[k]) / dt;
                let (v, dv) = (speed[k].length(), speed[k].distance(before[k]));
                assert!(v < 3.0 * quick, "{} bone {k}: {v} m/s, step {i}", plan.name);
                assert!(i < 6 || dv < 0.55 * quick, "{} bone {k} jumps by {dv} m/s, step {i}", plan.name);
            }
            last = Some((ends, speed));
        }
        assert!(round > 0.99, "the {} curls up", plan.name);
        assert!(w.curled() == 0.0 && w.standing() == [true; 4], "{} stands", plan.name);
    }
    // A lion does not.
    assert!(!Walker::new(&Plan::lion(3), Vec3::ZERO, 0.0).curl_up(true));
}

/// A stretch goes smoothly from its bow to its end, also when it breaks off, over feet that
/// stay on the ground, and leaves the animal on its four feet.
#[test]
fn stretching_never_jerks() {
    let cat = Plan::house_cat(&(&foreplay_fauna::house::SHORTHAIR).into(), 3).with_jaws();
    for plan in [cat, Plan::lynx(4), Plan::lion(3), Plan::puma(3), Plan::wolf(3), Plan::fox(3), Plan::labrador(3)] {
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.4);
        let dt = 0.005;
        let quick = (9.81 * plan.hip).sqrt();
        let mut last: Option<(Vec<Vec3>, Vec<Vec3>)> = None;
        let (mut low, mut back) = (f32::MAX, f32::MAX);
        for i in 0..4400 {
            if i == 200 || i == 2000 {
                assert!(w.stretch(), "the {} stretches", plan.name);
                assert!(!w.stretch(), "one at a time");
            }
            // The second one breaks off to walk away.
            let go = if (2500..3400).contains(&i) { 0.5 * plan.hip } else { 0.0 };
            w.step(dt, &Intent::go(go), |_| 0.0);
            // How it sets off and walks is not judged here.
            let walks = (2500..3700).contains(&i) && !w.stretching();
            let pose = w.pose();
            let ends: Vec<Vec3> = plan.bones.iter().zip(&pose.joints).map(|(b, (turn, at))| *at + *turn * (b.tail - b.head)).collect();
            low = low.min(pose.joints[plan.legs[0].upper].1.y / plan.hip);
            back = back.min(pose.joints[plan.legs[2].upper].1.y / plan.hip);
            let mut speed = vec![Vec3::ZERO; ends.len()];
            for (n, leg) in plan.legs.iter().enumerate() {
                let off = ends[leg.foot].distance(w.hooves()[n]);
                assert!(off < 0.12 * plan.hip, "foot {n} of the {} is {off} m off, step {i}", plan.name);
            }
            let legs = plan.legs.iter().flat_map(|l| [l.upper, l.lower, l.cannon, l.foot]);
            for k in legs.chain([bone::LOIN, bone::PELVIS, bone::CHEST, bone::HEAD, bone::TAIL]) {
                assert!(ends[k].y > -0.03 * plan.hip, "bone {k} of the {} is at {}, step {i}", plan.name, ends[k].y);
                let Some((was, before)) = &last else { continue };
                speed[k] = (ends[k] - was[k]) / dt;
                let dv = speed[k].distance(before[k]);
                assert!(i < 6 || walks || dv < 0.55 * quick, "{} bone {k} jumps by {dv} m/s, step {i}", plan.name);
            }
            last = Some((ends, speed));
        }
        assert!(!w.stretching() && w.standing() == [true; 4], "{} stands", plan.name);
        println!("{} shoulders {low:.2} hips {back:.2}", plan.name);
    }
    assert!(!Walker::new(&Plan::cow(3), Vec3::ZERO, 0.0).stretch());
}

/// Its lips keep to the grass from bite to bite, lift a little to tear it off,
/// and go on with it a step at a time.
#[test]
fn a_grazing_animal_crops_and_goes_on() {
    for plan in [Plan::cow(5), Plan::horse(5), Plan::deer(5), Plan::zebra(5)] {
        let mut w = Walker::new(&plan, Vec3::ZERO, 1.0);
        let slow = 0.35 * plan.hip;
        let (mut last, mut low, mut high) = (Vec3::ZERO, f32::MAX, f32::MIN);
        let mut aside = 0.0f32;
        for i in 0..24_000 {
            let speed = if w.moves_on() { slow } else { 0.0 };
            w.step(0.005, &Intent::go(speed).head(Head::Graze), |_| 0.0);
            let (turn, start) = w.pose().joints[bone::HEAD];
            let mouth = start + turn * (plan.mouth - plan.bones[bone::HEAD].head);
            if i > 1000 {
                let fast = mouth.distance(last) / 0.005;
                assert!(fast < 1.5 * plan.hip.max(0.8), "{}: lips at {fast} m/s", plan.name);
                (low, high) = (low.min(mouth.y), high.max(mouth.y));
                let off = Quat::from_rotation_y(-w.yaw) * (mouth - w.at);
                aside = aside.max(off.x.abs());
            }
            last = mouth;
        }
        let gone = w.at.length();
        println!("{} {low:.3} {high:.3} {aside:.2} {gone:.1}", plan.name);
        assert!(low > -0.03 * plan.hip && high < 0.22 * plan.hip, "{} {low} {high}", plan.name);
        assert!(aside > 0.08 * plan.hip && gone > 2.0, "{} {aside} {gone}", plan.name);
    }
}

/// Low, a cat's hips come down as measured, its steps come evenly, its belly
/// stays off the ground and its feet stay where they stand.
#[test]
fn a_cat_creeps_low_and_even() {
    for plan in [Plan::puma(3), Plan::bobcat(3), Plan::lynx(3), Plan::lion(3), Plan::house_cat(&(&foreplay_fauna::house::SHORTHAIR).into(), 3)] {
        let h = plan.hip;
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
        let hips = |w: &Walker| w.pose().joints[bone::PELVIS].1.y;
        let go = Intent::go(0.7 * h.sqrt());
        for _ in 0..2000 {
            w.step(0.005, &go, |_| 0.0);
        }
        let mut mean = |low: f32| {
            for _ in 0..600 {
                w.step(0.005, &go.low(low), |_| 0.0);
            }
            let (mut sum, mut landed, mut was) = (0.0, [None; 4], w.standing());
            for i in 0..800 {
                w.step(0.005, &go.low(low), |_| 0.0);
                sum += hips(&w) / 800.0;
                let now = w.standing();
                for k in 0..4 {
                    if now[k] && !was[k] && (k > 1 || landed[k + 2].is_some()) && landed[k].is_none() {
                        landed[k] = Some(i as f32 * 0.005);
                    }
                }
                was = now;
            }
            let stride = w.stride() / w.speed;
            (sum, (landed[0].unwrap() - landed[2].unwrap()) / stride)
        };
        let (tall, low) = (mean(0.0), mean(1.0));
        let down = 1.0 - low.0 / tall.0;
        assert!((0.20..0.33).contains(&down), "{} goes down by {down}", plan.name);
        assert!((0.14..0.25).contains(&tall.1) && (0.26..0.34).contains(&low.1), "{}: {} {}", plan.name, tall.1, low.1);
    }
}

/// Told to go on, a frog or a toad hops at the speed it was told, with its hind legs thrown
/// straight behind it, sits between, and crawls when it goes slowly.
#[test]
fn a_bullfrog_hops_along() {
    hops_along(&Plan::bullfrog(3), [0.08, 0.3, 1.0], 0.35..1.1);
}

#[test]
fn a_toad_hops_along() {
    hops_along(&Plan::toad(3), [0.05, 0.2, 0.5], 0.14..0.40);
}

fn hops_along(plan: &Plan, speeds: [f32; 3], reach: std::ops::Range<f32>) {
    let dt = 1.0 / 240.0;
    for speed in speeds {
        let mut w = Walker::new(plan, Vec3::ZERO, 0.0);
        let (mut hops, mut from, mut straight, mut sat) = (0, 0.0, 0.0f32, 0);
        let mut last = w.pose();
        for i in 0..1920 {
            let was = w.leaping().is_some();
            w.step(dt, &Intent::go(speed), |_| 0.0);
            let on = w.leaping().is_some();
            if on && !was {
                (hops, from) = (hops + 1, w.at.z);
            } else if was && !on {
                let far = w.at.z - from;
                assert!(reach.contains(&far), "a hop of {far} m at {speed}");
            }
            sat += usize::from(!on);
            let pose = w.pose();
            for leg in &plan.legs[2..] {
                let chain = [leg.upper, leg.lower, leg.cannon, leg.foot];
                let whole: f32 = chain.iter().map(|&k| plan.bones[k].head.distance(plan.bones[k].tail)).sum();
                let foot = &plan.bones[leg.foot];
                let toe = pose.joints[leg.foot].1 + pose.joints[leg.foot].0 * (foot.tail - foot.head);
                straight = straight.max(toe.distance(pose.joints[leg.upper].1) / whole);
                assert!(toe.y > -0.012, "a toe {} m under the ground at {speed}, step {i}", -toe.y);
                for k in chain {
                    let turned = pose.joints[k].0.angle_between(last.joints[k].0).to_degrees();
                    assert!(turned < 18.0, "bone {k} turns {turned} degrees in 1/240 s at {speed}, step {i}");
                }
            }
            last = pose;
        }
        let went = w.at.z / (1920.0 * dt);
        assert!((went / speed - 1.0).abs() < 0.25, "told {speed}, went {went} m/s");
        if speed < 0.1 {
            assert_eq!(hops, 0, "it crawls");
        } else {
            assert!(hops > 3 && sat > 100, "{hops} hops at {speed}, sat {sat}");
            assert!(straight > 0.93, "its legs reach {straight} of their length");
        }
    }
}

/// It leaves the ground, lands with its forefeet where it was told, without a
/// jolt anywhere, and goes on.
#[test]
fn a_cat_leaps_where_it_means_to() {
    for plan in [Plan::puma(3), Plan::bobcat(3), Plan::lynx(3), Plan::lion(3), Plan::fox(3)] {
        let (g, h) = (9.81f32, plan.hip);
        for (speed, low, part) in [(0.0, 1.0, 0.9), (0.0, 0.0, 0.6), (0.7, 1.0, 0.8), (2.2, 0.0, 0.9)] {
            let name = format!("{} at {speed}, {low}, {part}", plan.name);
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            let go = Intent::go(speed * (g * h).sqrt()).low(low);
            let dt = 0.004;
            for _ in 0..2500 {
                w.step(dt, &go, |_| 0.0);
            }
            assert!(!w.leap(w.at + Vec3::Z * 1.3 * w.spring()), "{name}: too far");
            let to = w.at + Vec3::Z * part * w.spring() + Vec3::X * 0.1 * h;
            let soon = w.lands_in(to).expect("it can");
            assert!(w.leap(to) && w.lands_in(to).is_none(), "{name}");
            let (mut last, mut struck, mut aloft): (Option<(Vec<Vec3>, Vec<Vec3>)>, _, _) = (None, false, 0);
            for i in 0..900 {
                let was = w.leaping();
                w.step(dt, &go, |_| 0.0);
                if let (Some(a), Some(b)) = (was, w.leaping()) {
                    assert!(b >= a - 0.35, "{name}: {a} {b}");
                }
                if w.standing() == [false; 4] && w.leaping().is_some() {
                    aloft += 1;
                }
                if w.strikes() && !struck {
                    struck = true;
                    let took = (i + 1) as f32 * dt;
                    assert!((took - soon).abs() < 0.12 * soon + 0.02, "{name}: {took} s, not {soon}");
                    let mid = 0.5 * (w.hooves()[0] + w.hooves()[1]);
                    assert!(mid.distance(to) < 0.06 * h, "{name}: lands {} beside", mid - to);
                }
                let ends: Vec<Vec3> = plan.bones.iter().zip(&w.pose().joints).map(|(b, (turn, at))| *at + *turn * (b.tail - b.head)).collect();
                let mut now = vec![Vec3::ZERO; ends.len()];
                if let Some((was, before)) = &last {
                    let legs = plan.legs.iter().flat_map(|l| [l.upper, l.lower, l.cannon, l.foot]);
                    for k in legs.chain([bone::LOIN, bone::PELVIS, bone::CHEST, bone::HEAD]) {
                        now[k] = (ends[k] - was[k]) / dt;
                        // No more than in the gallop it lands in.
                        let dv = now[k].distance(before[k]) / (g * h).sqrt();
                        assert!(i < 3 || dv < 7.0, "{name}: bone {k} jumps by {dv} in step {i}, {:?}", w.leaping());
                    }
                }
                last = Some((ends, now));
            }
            assert!(struck && w.leaping().is_none() && aloft > 10, "{name}: {struck} {aloft}");
        }
    }
}

#[test]
fn no_foot_snaps_as_it_stops() {
    for plan in [Plan::puma(3), Plan::fox(3), Plan::horse(3), Plan::deer(3), Plan::cow(3), Plan::lion(3), Plan::mouse(3)] {
        for k in 0..40 {
            let speed = 1.0 + 0.1 * k as f32;
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            let mut last = w.hooves();
            for i in 0..2000 {
                w.step(0.004, &Intent::go(if i < 1000 + 7 * k { speed } else { 0.0 }), |_| 0.0);
                let now = w.hooves();
                for (a, b) in now.iter().zip(&last) {
                    let fast = a.distance(*b) / 0.004;
                    assert!(fast < 12.0 * speed, "{} at {speed}: a foot goes {fast} m/s in step {i}", plan.name);
                }
                last = now;
            }
        }
    }
}

#[test]
fn a_hunter_holds_on_and_brings_down_what_it_can() {
    let (dt, g) = (0.004, 9.81f32);
    for (cat, prey, falls) in [
        (Plan::puma(3), Plan::deer(3), true),
        (Plan::lioness(3), Plan::zebra(3), true),
        (Plan::bobcat(3), Plan::hare(3, 0.0), true),
        (Plan::puma(3), Plan::elk(3), false),
    ] {
        let name = format!("{} and {}", cat.name, prey.name);
        let mut a = Walker::new(&cat, vec3(-3.6, 0.0, -4.8) * (cat.hip / 0.61), 0.75f32.atan2(1.0));
        let mut b = Walker::new(&prey, Vec3::ZERO, 0.0);
        let plans = [&cat, &prey];
        let ends = |w: &Walker, plan: &Plan| -> Vec<Vec3> {
            plan.bones.iter().zip(&w.pose().joints).map(|(b, (turn, at))| *at + *turn * (b.tail - b.head)).collect()
        };
        let mut last = [ends(&a, &cat), ends(&b, &prey)];
        let mut speeds = plans.map(|p| vec![Vec3::ZERO; p.bones.len()]);
        let (mut struck, mut off, mut apart) = (None::<f32>, 0.0f32, 9.0f32);
        // When it last took another hold, and how far the head and the body of the other are flung.
        let (mut anew, mut lay) = (0.0f32, false);
        let (mut turned, mut went) = ([0.0f32; 2], 0.0f32);
        for i in 0..2600 {
            let t = i as f32 * dt;
            let since = struck.map_or(0.0, |s| t - s);
            let (paws, bite) = match b.upper().filter(|_| b.fallen() > 0.6) {
                Some(up) => ([b.on(Part::Neck, up), b.on(Part::Shoulder, up)], b.on(Part::Throat, up)),
                None => ([b.on(Part::Shoulder, -1.0), b.on(Part::Withers, 1.0)], b.on(if prey.hip > 1.6 * cat.hip { Part::Neck } else { Part::Nape }, -1.0)),
            };
            if struck.is_none() && a.leaping().is_none() && a.reaches_in(paws).is_some_and(|s| s < 0.62) {
                a.leap_on(paws);
            }
            if a.leaping().is_some() || a.holds() && since < 6.0 {
                a.hold(paws, bite);
                a.beside(b.trunk_of());
            }
            a.step(dt, &Intent::go(if struck.is_none() { 9.0 * cat.hip.sqrt() } else { 0.0 }), |_| 0.0);
            if a.holds() && struck.is_none() {
                struck = Some(t);
                assert_eq!(b.grabbed(a.at, 7.0 * cat.mass / (cat.mass + prey.mass)), falls, "{name}");
            }
            b.fights(1.0 - (since - 1.0) / 2.5);
            if a.holds() {
                b.held_from(a.at);
            }
            // Neither trunk is in the other, once the leap that may carry it over the back is done.
            if a.holds() && since > 0.6 && since < 6.0 {
                let [one, two] = [a.trunk_of(), b.trunk_of()];
                let loin = one.ends[0].lerp(one.ends[1], 0.4);
                let line = two.ends[1] - two.ends[0];
                let near = two.ends[0] + line * ((loin - two.ends[0]).dot(line) / line.length_squared()).clamp(0.0, 1.0);
                apart = apart.min(loin.distance(near) / two.thick);
            }
            // What stays on its feet walks off with it.
            b.step(dt, &Intent::go(if since > 2.0 && since < 4.0 { 1.0 } else { 0.0 }), |_| 0.0);
            if since < 1.0 && struck.is_some() {
                let way = b.pose().joints[bone::HEAD].0 * Vec3::Z;
                let own = b.pose().joints[bone::CHEST].0.inverse() * way;
                turned = [turned[0].min(own.x), turned[1].max(own.x)];
                went = went.max(b.at.with_y(0.0).length());
            }
            if lay != (b.fallen() > 0.6) {
                (lay, anew) = (!lay, since);
            }
            let held = since > 1.5 && since - anew > 0.8 && lay == falls;
            if a.holds() {
                for (paw, at) in a.hooves().iter().zip(paws).filter(|_| held) {
                    assert!(paw.distance(at) < 0.03, "{name}: a paw is {} off after {since} s", paw.distance(at));
                }
                // The head of one that goes down still swings: teeth need a little longer than paws.
                if held && since - anew > 0.9 {
                    off = off.max(a.bite_at().distance(bite));
                }
            }
            for (k, w) in [&a, &b].into_iter().enumerate() {
                let now = ends(w, plans[k]);
                let h = plans[k].hip;
                for (j, p) in now.iter().enumerate() {
                    // An ear gives way.
                    let soft = if j == bone::EAR_L || j == bone::EAR_R { 0.25 } else { 0.05 };
                    assert!(p.y > -soft * h, "{name}: bone {j} of {k} is {} under the ground at {t}, {since}", -p.y);
                    let v = (*p - last[k][j]) / dt;
                    let dv = v.distance(speeds[k][j]) / (g * h).sqrt();
                    // The hit itself, and hooves that kick the ground.
                    let blow = struck.is_some() && since < 0.1;
                    // Those that kick the ground, and a leg that slips in the fight.
                    let most = if k == 1 && b.fallen() > 0.0 { 16.0 } else if k == 1 && struck.is_some() { 10.0 } else { 7.0 };
                    assert!(i < 3 || blow || j == bone::EAR_L || j == bone::EAR_R || dv < most, "{name}: bone {j} of {k} jumps by {dv} at {t}, {since} after");
                    speeds[k][j] = v;
                }
                last[k] = now;
            }
        }
        assert!(struck.is_some(), "{name}: it never got there");
        assert!(apart > 0.95, "{name}: its loins are in the other's trunk, {apart}");
        // It tears its head about and does not stay where it was.
        if prey.hip > 0.5 {
            assert!(turned[1] > 0.6 && turned[1] - turned[0] > 0.6, "{name}: its head only turns {turned:?}");
            assert!(went > 0.5 * prey.hip, "{name}: it stays where it is, {went}");
        }
        // One that stands is hard to reach, and walks.
        assert!(off < if falls { 0.20 } else { 0.43 } * cat.hip, "{name}: its teeth are {off} off");
        assert_eq!(b.fallen() > 0.95, falls, "{name}");
        assert!(!a.holds() && a.standing() == [true; 4], "{name}: it lets go and stands");
    }
}

/// Held for a minute, on its feet or down, it tears about but in one piece: from an elk to
/// a squirrel, at the steps a game takes.
#[test]
fn one_that_is_held_for_long_stays_in_one_piece() {
    for plan in [Plan::elk(3), Plan::deer(3), Plan::hare(3, 0.0), Plan::squirrel(3)] {
        for (dt, hard) in [(0.004, 0.1), (1.0 / 60.0, 0.1), (1.0 / 60.0, 1.0)] {
            let name = format!("{} hit {hard} at {dt}", plan.name);
            let g = (9.81 * plan.hip).sqrt();
            let mut it = Walker::new(&plan, Vec3::ZERO, 0.0);
            it.grabbed(vec3(-1.0, 0.0, 0.0), hard * g);
            let ends = |it: &Walker| -> Vec<Vec3> {
                let pose = it.pose();
                plan.bones.iter().zip(&pose.joints).map(|(b, j)| j.1 + j.0 * (b.tail - b.head) - it.at).collect()
            };
            let (mut last, mut fast, mut far) = (ends(&it), 0.0f32, 0.0f32);
            for _ in 0..(60.0 / dt) as usize {
                it.fights(1.0);
                it.step(dt, &Intent::STAND, |_| 0.0);
                let now = ends(&it);
                assert!(it.at.is_finite() && now.iter().all(|p| p.is_finite()), "{name}: it is nowhere");
                for (a, b) in now.iter().zip(&last) {
                    fast = fast.max(a.distance(*b) / dt / g);
                    far = far.max(a.length() / plan.hip);
                }
                last = now;
            }
            println!("{name}: {fast} fast, {far} far");
            assert!(fast > 0.3 && fast < 12.0, "{name}: it thrashes at {fast}");
            assert!(far < 4.0, "{name}: a bone is {far} hips off");
        }
    }
}

#[test]
fn a_cat_drags_its_prey_away_and_tears_at_it() {
    let (dt, g) = (0.004, 9.81f32);
    for (cat, prey) in [
        (Plan::puma(3).with_jaws().with_toes(), Plan::deer(3)),
        (Plan::lion(3).with_jaws().with_toes(), Plan::zebra(3)),
        (Plan::lynx(3).with_jaws().with_toes(), Plan::hare(3, 0.0)),
    ] {
        let name = format!("{} and {}", cat.name, prey.name);
        let h = cat.hip;
        let mut b = Walker::new(&prey, Vec3::ZERO, 0.0);
        assert!(b.struck(vec3(-1.0, 0.0, 0.0), 6.0), "{name}: it goes down");
        b.fights(0.0);
        for _ in 0..1000 {
            b.step(dt, &Intent::STAND, |_| 0.0);
        }
        let up = b.upper().unwrap();
        let ends = |w: &Walker, plan: &Plan| -> Vec<Vec3> {
            plan.bones.iter().zip(&w.pose().joints).map(|(b, (turn, at))| *at + *turn * (b.tail - b.head)).collect()
        };
        for tears in [false, true] {
            // Beside its back, or before its belly.
            let at = b.on(if tears { Part::Belly } else { Part::Nape }, up);
            let back = b.trunk_of().back.normalize();
            let way = if tears { back } else { -back };
            let mut a = Walker::new(&cat, at - way * 0.8 * h, way.x.atan2(way.z));
            let mut last = [ends(&a, &cat), ends(&b, &prey)];
            let mut speeds = [vec![Vec3::ZERO; cat.bones.len()], vec![Vec3::ZERO; prey.bones.len()]];
            let from = b.at;
            let (mut high, mut hard, mut gapes) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..2000 {
                let t = i as f32 * dt;
                let nape = b.on(Part::Nape, up);
                let drags = !tears && t > 1.6;
                let mut want = Intent::STAND;
                if tears {
                    a.tears(at, Vec3::Y * 1.2 - way);
                    let pull = a.pulls().map_or(0.0, |p| p.hard);
                    if t > 2.0 && pull > 0.9 {
                        a.gives();
                        assert!(a.pulls().is_none(), "{name}: it still pulls at what came off");
                    }
                    (high, hard, gapes) = (if t > 1.0 { high.max(a.bite_at().y - at.y) } else { 0.0 }, hard.max(pull), gapes.max(a.gape()));
                } else if drags {
                    a.drags(nape);
                    want = Intent::go(9.0);
                } else {
                    a.hold([b.on(Part::Neck, up), b.on(Part::Shoulder, up)], nape);
                    a.beside(b.trunk_of());
                }
                a.step(dt, &want, |_| 0.0);
                if drags {
                    b.dragged(nape, a.bite_at(), a.trunk_of());
                }
                b.step(dt, &Intent::STAND, |_| 0.0);
                if drags && t > 2.5 {
                    let off = b.on(Part::Nape, up).distance(a.bite_at());
                    assert!(off < 0.08 * h, "{name}: its teeth are {off} off at {t}, {} {}", b.on(Part::Nape, up), a.bite_at());
                }
                for (k, (w, plan)) in [(&a, &cat), (&b, &prey)].into_iter().enumerate() {
                    let now = ends(w, plan);
                    for (j, p) in now.iter().enumerate() {
                        let soft = if j == bone::EAR_L || j == bone::EAR_R { 0.25 } else { 0.05 };
                        assert!(p.y > -soft * plan.hip, "{name}: bone {j} of {k} is {} under the ground at {t}", -p.y);
                        let v = (*p - last[k][j]) / dt;
                        let dv = v.distance(speeds[k][j]) / (g * plan.hip).sqrt();
                        let ear = j == bone::EAR_L || j == bone::EAR_R;
                        assert!(t < 0.1 || ear || dv < 7.0, "{name}: bone {j} of {k} jumps by {dv} at {t}, tearing: {tears}");
                        speeds[k][j] = v;
                    }
                    last[k] = now;
                }
            }
            let far = b.at.distance(from);
            println!("{name}: dragged {far:.2} m, hauls {high:.2} m up, {hard:.2} hard, jaws {gapes:.2}");
            if tears {
                assert!(high > 0.2 * h && hard > 0.9 && gapes > 0.4, "{name}: it hardly tears");
            } else {
                assert!(far > 4.0 * h, "{name}: it drags it only {far} m");
            }
        }
    }
}

#[test]
fn a_cat_with_jaws_looks_the_same_with_its_mouth_shut() {
    let (plain, jaws) = (Plan::puma(3), Plan::puma(3).with_jaws());
    assert!(plain.jaw().is_none() && jaws.jaw() == Some(jaws.bones.len() - 1));
    assert!(jaws.bones[..plain.bones.len()].iter().zip(&plain.bones).all(|(a, b)| a.head == b.head));
    assert!(Plan::deer(3).with_jaws().jaw().is_none(), "a deer's mouth stays shut");
    let cell = 0.008;
    let (one, two) = (plain.grow(cell), jaws.grow(cell));
    let still = Walker::new(&jaws, Vec3::ZERO, 0.0).pose();
    let (a, b) = (one.posed(&Walker::new(&plain, Vec3::ZERO, 0.0).pose()), two.posed(&still));
    // The skin comes first, and none of it has moved.
    let same = a.iter().zip(&b).take_while(|(a, b)| a.0.distance(b.0) < 1e-4).count();
    assert!(same > a.len() / 2, "only {same} of {} are where they were", a.len());
    // Its edges fit: what is on one side of the lips is on the other too.
    assert!(two.vertices.iter().all(|v| (v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3));
    let mut wide = Walker::new(&jaws, Vec3::ZERO, 0.0);
    for _ in 0..200 {
        wide.opens(0.9);
        wide.step(0.005, &Intent::STAND, |_| 0.0);
    }
    assert!((wide.gape() - 0.9).abs() < 0.02);
}

/// Wolves, coyotes, foxes and bears open their mouths and shut their eyes too, whichever is asked for first. Their
/// fur lies as before, and a howling one opens its mouth.
#[test]
fn wolves_have_jaws() {
    for plan in [Plan::wolf(3), Plan::wolf_male(3), Plan::coyote(3), Plan::coyote_lean(3), Plan::fox(3), Plan::fox_lean(3), Plan::bear(3)] {
        let jaws = plan.with_lids().with_jaws();
        assert!(jaws.jaw() == Some(jaws.bones.len() - 1) && jaws.bones.len() == plan.bones.len() + 17, "{}", plan.name);
        assert_eq!(plan.with_jaws().bones.len(), jaws.with_lids().with_jaws().bones.len());
        let (one, two) = (plan.grow(0.016), jaws.grow(0.016));
        let shut = two.posed(&Walker::new(&jaws, Vec3::ZERO, 0.0).pose());
        let before = one.posed(&Walker::new(&plan, Vec3::ZERO, 0.0).pose());
        // (In boxes of half a millimetre, or it would take a minute to find them.)
        let place = |p: Vec3| (2000.0 * p).round().as_ivec3();
        let there: std::collections::HashSet<_> = shut.iter().map(|b| place(b.0)).collect();
        let near = |p: Vec3| (0..27).any(|k| there.contains(&(place(p) + bevy_math::IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1))));
        let same = before.iter().filter(|a| near(a.0)).count();
        assert!(100 * same > 99 * before.len(), "{}: only {same} of {} are where they were", plan.name, before.len());
        assert!(two.vertices.iter().all(|v| (v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3));
        let mut it = Walker::new(&jaws, Vec3::ZERO, 0.0);
        let howl = Intent { head: Head::Howl, ..Intent::STAND };
        let mut wide = 0.0f32;
        for _ in 0..600 {
            it.step(0.01, &howl, |_| 0.0);
            wide = wide.max(it.gape());
        }
        assert!((0.35..0.5).contains(&wide), "the {} howls with its mouth {wide} open", plan.name);
    }
    for shut in [Plan::fox_cartoon(3), Plan::labrador(3)] {
        assert!(shut.with_jaws().jaw().is_none(), "{}", shut.name);
    }
}

/// A game that draws ten pictures a second wakes a curled animal as smoothly as a fast one:
/// it never bends past its ring or past straight.
#[test]
fn a_slow_game_wakes_a_curled_animal_too() {
    for plan in [Plan::house_cat(&(&foreplay_fauna::house::SHORTHAIR).into(), 3), Plan::fox(3), Plan::puma(3)] {
        for dt in [0.01, 0.05, 0.1, 0.2] {
            let mut it = Walker::new(&plan, Vec3::ZERO, 0.0);
            it.asleep();
            it.rest(false);
            let mut want = Intent::go(0.5 * plan.top());
            want.alarm = 1.0;
            let mut last = it.curled();
            assert!(last == 1.0);
            for _ in 0..(12.0 / dt) as usize {
                it.step(dt, &want, |_| 0.0);
                let now = it.curled();
                assert!((0.0..=last).contains(&now), "{} at {dt} s a step: {last} to {now}", plan.name);
                last = now;
            }
            assert!(last == 0.0, "the {} got up at {dt} s a step, {last}", plan.name);
        }
    }
}

/// However few pictures a second a game draws, a startled animal's head comes up and stays.
#[test]
fn a_slow_game_does_not_shake_a_startled_head() {
    for plan in [Plan::mouse(3), Plan::hare(3, 0.0), Plan::fox(3), Plan::deer(3)] {
        let ends = |dt: f32| {
            let mut it = Walker::new(&plan, Vec3::ZERO, 0.0);
            let mut want = Intent::STAND;
            let mut far = 0.0f32;
            let mut at = Vec3::ZERO;
            for i in 0..(6.0 / dt) as usize {
                let t = i as f32 * dt;
                want.head = if t < 2.0 { Head::Easy } else { Head::Up };
                want.alarm = if t < 2.0 { 0.0 } else { 1.0 };
                it.step(dt, &want, |_| 0.0);
                let now = it.pose().joints[bone::HEAD].0 * Vec3::Z;
                if t > 5.0 {
                    far = far.max(now.distance(at));
                }
                at = now;
            }
            (at, far)
        };
        let (still, _) = ends(0.005);
        for dt in [1.0 / 60.0, 1.0 / 30.0, 0.1] {
            let (at, far) = ends(dt);
            println!("{} at {dt:.3} s a step: {:.3} off, moves {far:.3}", plan.name, at.distance(still));
            assert!(at.distance(still) < 0.12 && far < 0.05, "the head of the {} at {dt} s a step: {at} not {still}, moves {far}", plan.name);
        }
    }
}

/// Awake a wolf or a fox with lids that move looks as it always did; asleep only the skin
/// round its eyes has moved on its skull, further than the lids are apart.
#[test]
fn dogs_shut_their_eyes_to_sleep() {
    for plan in [Plan::wolf(3), Plan::fox(3), Plan::labrador(3)] {
        let lids = plan.with_lids().with_toes();
        assert!(lids.bones.len() > plan.bones.len() && lids.with_lids().bones.len() == lids.bones.len());
        assert!(lids.bones[lids.bones.len() - 10..].iter().all(|b| b.parent == Some(bone::HEAD)), "they stay the last");
        let plain = plan.with_toes();
        let (one, two) = (plain.grow(0.008), lids.grow(0.008));
        let (a, b) = (one.posed(&Walker::new(&plain, Vec3::ZERO, 0.0).pose()), two.posed(&Walker::new(&lids, Vec3::ZERO, 0.0).pose()));
        assert!(a.iter().zip(&b).all(|(a, b)| a.0.distance(b.0) < 1e-4), "the {} looks the same awake", plan.name);
        let mut asleep = Walker::new(&lids, Vec3::ZERO, 0.0);
        asleep.asleep();
        let pose = asleep.pose();
        let (turn, at) = pose.joints[bone::HEAD];
        let mut most = 0.0f32;
        for (v, (now, ..)) in two.vertices.iter().zip(two.posed(&pose)) {
            if v.bones.iter().zip(v.weights).any(|(&b, w)| usize::from(b) < bone::HEAD && w > 0.0) || usize::from(v.bones[0]) == bone::EAR_L || usize::from(v.bones[0]) == bone::EAR_R {
                continue;
            }
            let own = lids.bones[bone::HEAD].head + turn.inverse() * (now - at);
            let near = plan.eyes.iter().map(|e| e.distance(v.pos)).fold(f32::MAX, f32::min) / plan.eye_radius;
            if near < 4.0 {
                most = most.max(own.distance(v.pos) / plan.eye_radius);
            }
        }
        println!("{} lids go {most:.2} eye radii", plan.name);
        assert!((0.4..1.6).contains(&most), "the lids of the {} go {most} eye radii", plan.name);
    }
}

/// How many spots on the front of its left ball can be seen along its gaze, of some 300.
/// What lies `over` the ball by so much of its radius hides it.
fn spots(body: &Body, (head, over): (usize, f32), now: &[(Vec3, Vec3, Vec3)], pose: &Pose) -> usize {
    let ball = &body.eyes[0];
    let (turn, start) = pose.joints[head];
    // (Shut, a ball sinks in.)
    let at = if ball.bone == head { start + turn * (ball.at - body.rest[head]) } else { pose.joints[ball.bone].1 };
    let gaze = turn * ball.gaze;
    let side = gaze.any_orthonormal_vector();
    let up = gaze.cross(side);
    // Every face near by that is not the ball itself.
    let near: Vec<[Vec3; 3]> = body.indices.chunks_exact(3).enumerate().filter(|(k, _)| !ball.indices.contains(&(3 * k))).map(|(_, t)| [0, 1, 2].map(|i| now[t[i] as usize].0)).filter(|t| t[0].distance(at) < 4.0 * ball.radius).collect();
    let mut free = 0;
    for i in 0..21 {
        for k in 0..21 {
            let (x, y) = (0.08 * (i as f32 - 10.0), 0.08 * (k as f32 - 10.0));
            if x.hypot(y) > 0.8 {
                continue;
            }
            let from = at + (side * x + up * y) * ball.radius;
            let rise = (1.0 - x * x - y * y).sqrt() * ball.radius;
            let hidden = near.iter().any(|[a, b, c]| {
                // Where a ray along the gaze goes through the face.
                let (e, f) = (*b - *a, *c - *a);
                let p = gaze.cross(f);
                let det = e.dot(p);
                if det.abs() < 1e-14 {
                    return false;
                }
                let t = from - *a;
                let u = t.dot(p) / det;
                let q = t.cross(e);
                let v = gaze.dot(q) / det;
                u >= 0.0 && v >= 0.0 && u + v <= 1.0 && f.dot(q) / det > rise + over * ball.radius
            });
            free += usize::from(!hidden);
        }
    }
    free
}

/// Lids that move leave every kind's skin where it was as long as its eyes are open. Shut,
/// they meet all along the slit: nothing of the front of the ball looks out between them.
#[test]
fn lids_meet_over_every_eye() {
    let all: Vec<Plan> = vec![Plan::horse(3), Plan::deer(3), Plan::cow(3), Plan::bear(3), Plan::hare(3, 0.0), Plan::wolf(3), Plan::wolf_male(3), Plan::labrador(3), Plan::hippo(3), Plan::elephant(3), Plan::crocodile(3), Plan::alligator(3), Plan::puma(3).with_jaws()];
    std::thread::scope(|each| {
        for plan in &all {
            each.spawn(move || {
                let lids = plan.with_lids();
                // As fine as an eye needs: an elephant's is small on so large a body.
                // A mountain lion's shut lids show 0 spots on this grid, and anything from 1
                // to 32 on coarser ones, by where the corners happen to fall.
                let cell = 0.017 * plan.hip.min(if plan.name == "elephant" { 0.6 } else { 1.0 }) * if plan.name == "mountain lion" { 0.7 } else { 1.0 };
                let body = lids.grow(cell);
                let mut it = Walker::new(&lids, Vec3::ZERO, 0.0);
                it.holds_eyes(Some(Glance::default()));
                let open = it.pose();
                assert!(body.eyes.iter().all(|e| lids.bones[e.bone].head.distance(e.at) < 1e-5), "{}: each ball on a bone of its own", plan.name);
                if plan.jaw().is_none() {
                    let was = plan.grow(cell);
                    let before = was.posed(&Walker::new(plan, Vec3::ZERO, 0.0).pose());
                    // (But for the balls: those of grazing animals roll to stay level.)
                    let balls: std::collections::HashSet<u32> = body.eyes.iter().flat_map(|e| body.indices[e.indices.clone()].iter().copied()).collect();
                    let now = body.posed(&open);
                    let (i, far) = (0..before.len()).filter(|&i| !balls.contains(&(i as u32))).map(|i| (i, now[i].0.distance(before[i].0))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                    // (A corner has four bones at most, so a lid may take the place of the last of the neck.)
                    assert!(far < 1e-3 * plan.hip.max(1.0), "corner {i} of the {} is {far} m from where it was", plan.name);
                }
                it.holds_eyes(Some(Glance { shut: [1.08; 2], ..Glance::default() }));
                let shut = body.posed(&it.pose());
                let open = body.posed(&open);
                // (The flesh between an elephant's lids lies close behind the front of the ball.)
                let over = if plan.name == "elephant" { 0.01 } else { -0.1 };
                let seen = |now: &[(Vec3, Vec3, Vec3)], pose: &Pose| spots(&body, (bone::HEAD, over), now, pose);
                let mut wide = Walker::new(&lids, Vec3::ZERO, 0.0);
                wide.holds_eyes(Some(Glance::default()));
                let (before, after) = (seen(&open, &wide.pose()), seen(&shut, &it.pose()));
                println!("{}: {before} spots of its eye show open, {after} shut", plan.name);
                // (So coarse a skin has gaps of its own round a small eye.)
                assert!(before > 60 && 6 * after <= before, "{}: {before} spots of its eye show open, {after} shut", plan.name);
            });
        }
    });
}

/// The same for apes and monkeys, and a brow that goes up takes the eye along.
#[test]
fn lids_meet_over_the_eyes_of_apes_and_monkeys() {
    use foreplay_fauna::primate::{ALL, game};
    std::thread::scope(|each| {
        for kind in ALL {
            each.spawn(move || {
                let rig = game::Rig::new(kind);
                let body = kind.grow(0.5, 0);
                let stance = (kind.stands)(&rig.build);
                let see = |glance: Glance| {
                    let pose = rig.poses(&stance, &glance);
                    assert_eq!(pose.joints.len(), body.rest.len(), "{}", kind.name);
                    let now = body.posed(&pose);
                    // (Tears fill the slit up to the ball itself.)
                    (spots(&body, (game::HEAD, 0.03), &now, &pose), now)
                };
                let (open, was) = see(Glance::default());
                let (shut, _) = see(Glance { shut: [1.08; 2], ..Glance::default() });
                println!("{}: {open} spots of its eye show open, {shut} shut", kind.name);
                assert!(open > 20 && 6 * shut <= open, "{}: {open} spots of its eye show open, {shut} shut", kind.name);
                // One eye alone leaves the other where it was.
                let (_, winks) = see(Glance { shut: [0.0, 1.08], ..Glance::default() });
                let left = body.rest[body.rest.len() - foreplay_fauna::primate::mouth::BONES - 10];
                let near = |i: &usize| body.vertices[*i].pos.distance(left) < 1.3 * body.eyes[0].radius;
                let most = (0..was.len()).filter(near).map(|i| was[i].0.distance(winks[i].0)).fold(0.0, f32::max);
                assert!(most < 1e-5, "{}: the open eye moves {most} m", kind.name);
            });
        }
    });
}

/// The same for the animals of the sea.
#[test]
fn lids_meet_over_the_eyes_of_seals_whales_and_turtles() {
    use foreplay_fauna::{Lids, dolphin, elephant_seal, humpback, manatee_life, sea_lion, sea_otter, seal, seal_life::Frame, turtle, whale};
    let all: [(&str, fn() -> (Body, Lids)); 11] = [
        ("harbour seal", || Frame::new(seal::HARBOUR).grow_seeing(&seal::SILVER)),
        ("elephant seal cow", || Frame::new(elephant_seal::COW).grow_seeing(&elephant_seal::FAWN)),
        ("elephant seal bull", || Frame::new(elephant_seal::BULL).grow_seeing(&elephant_seal::SCARRED)),
        ("sea lion", || Frame::new(sea_lion::LION).grow_seeing(&sea_lion::WET)),
        ("manatee", manatee_life::grow_seeing),
        ("sea otter", || sea_otter::grow_seeing(0)),
        ("dolphin", || dolphin::BOTTLENOSE.grow_seeing()),
        ("orca", || dolphin::ORCA_BULL.grow_seeing()),
        ("blue whale", || whale::BLUE.grow_seeing(false)),
        ("humpback", || humpback::HUMPBACK.grow_seeing(false)),
        ("turtle", turtle::grow_seeing),
    ];
    std::thread::scope(|each| {
        for (name, grow) in all {
            each.spawn(move || {
                let (body, lids) = grow();
                let see = |glance: Glance| {
                    let still = body.rest.iter().map(|p| (bevy_math::Quat::IDENTITY, *p)).collect();
                    let mut pose = Pose { joints: still, stream: Vec3::ZERO, effort: foreplay_fauna::Effort::default() };
                    lids.glances(&mut pose, &body.rest, &glance);
                    assert_eq!(pose.joints.len(), body.rest.len(), "{name}");
                    let now = body.posed(&pose);
                    // (Seen from the ball, which sinks in behind the lids.)
                    (spots(&body, (body.eyes[0].bone, 0.03), &now, &pose), now)
                };
                let (open, was) = see(Glance::default());
                let far = was.iter().zip(&body.vertices).map(|(p, v)| p.0.distance(v.pos)).fold(0.0, f32::max);
                assert!(far < 1e-4, "{name}: its skin is {far} m off with open eyes");
                let (shut, _) = see(Glance { shut: [1.08; 2], ..Glance::default() });
                println!("{name}: {open} spots of its eye show open, {shut} shut");
                assert!(open > 20 && 6 * shut <= open, "{name}: {open} spots of its eye show open, {shut} shut");
            });
        }
    });
}

/// A sea lion asleep in the water keeps one eye shut and opens the other now and then; a
/// dolphin leaves it open; a seal shuts both.
#[test]
fn animals_of_the_sea_sleep_with_one_eye_open() {
    use foreplay_fauna::{Blinker, Sleep};
    // Of an hour, how long each eye is more shut than open, and how often the right one opens.
    let sleeps = |mut it: Blinker, sleep: Sleep| {
        let (mut shut, mut opens, mut last) = ([0.0f32; 2], 0, true);
        (0..200).for_each(|_| it.step(0.05, 0.0, sleep));
        for _ in 0..72_000 {
            it.step(0.05, 0.0, sleep);
            let now = it.glance().shut.map(|s| s > 0.5);
            (0..2).for_each(|k| shut[k] += f32::from(u8::from(now[k])) / 72_000.0);
            opens += usize::from(last && !now[1]);
            last = now[1];
        }
        (shut, opens)
    };
    let half = Sleep::Half { right: false };
    let (shut, opens) = sleeps(Blinker::sea_lion(3), half);
    println!("sea lion: {shut:?}, {opens} times an hour");
    assert!(shut[0] > 0.99 && (0.68..0.82).contains(&shut[1]) && (420..560).contains(&opens), "{shut:?} {opens}");
    let (shut, _) = sleeps(Blinker::whale(3), half);
    assert!(shut[0] > 0.99 && shut[1] < 0.02, "{shut:?}");
    let (shut, _) = sleeps(Blinker::seal(3), Sleep::Both);
    assert!(shut[0].min(shut[1]) > 0.99, "{shut:?}");
}

/// A crocodile blinks once in a few minutes, mostly with its third lid; a wolf has none that moves.
#[test]
fn a_crocodile_sweeps_its_third_lid_over_its_eyes() {
    let mut it = Walker::new(&Plan::crocodile(3).with_lids(), Vec3::ZERO, 0.0);
    let (mut third, mut lids, mut last) = (0, 0, Glance::default());
    for _ in 0..3 * 60 * 60 * 20 {
        it.step(0.05, &Intent::STAND, |_| 0.0);
        let now = it.glance();
        third += usize::from(last.third == 0.0 && now.third > 0.0);
        lids += usize::from(last.shut[0] == 0.0 && now.shut[0] > 0.0);
        last = now;
    }
    println!("in three hours its third lid sweeps {third} times and its lower one shuts {lids} times");
    assert!((15..45).contains(&third) && lids > 3 && lids < third);
    let mut wolf = Walker::new(&Plan::wolf(3).with_lids(), Vec3::ZERO, 0.0);
    (0..1000).for_each(|_| wolf.step(0.05, &Intent::STAND, |_| 0.0));
    assert!(wolf.glance().third == 0.0);
}

/// Apes and monkeys blink as often as was counted in zoos.
#[test]
fn apes_blink_as_often_as_counted() {
    for (name, often) in [("gorilla", 29.4), ("chimpanzee", 19.4), ("orangutan", 6.8), ("gibbon", 8.5), ("mandrill", 11.1), ("macaque", 15.1), ("capuchin", 8.5)] {
        let mut it = foreplay_fauna::Blinker::ape(name, 5).expect("a kind we have");
        let (mut blinks, mut last) = (0, 0.0);
        for _ in 0..60 * 60 * 50 {
            it.step(0.02, 0.0, foreplay_fauna::Sleep::Awake);
            let now = it.glance().shut[0];
            blinks += usize::from(last == 0.0 && now > 0.0);
            last = now;
        }
        println!("{name}: {:.1} a minute", blinks as f32 / 60.0);
        assert!((blinks as f32 / 60.0 / often - 1.0).abs() < 0.15, "{name} blinks {blinks} times in an hour");
        (0..100).for_each(|_| it.step(0.02, 0.0, foreplay_fauna::Sleep::Both));
        assert!(it.glance().shut[0] >= 1.0, "it shuts its eyes to sleep");
    }
}

/// Horses blink some 19 times a minute, a quarter of that with one eye; dogs lift their
/// inner brow about ten times in two minutes, wolves twice; a cat hardly blinks at all.
#[test]
fn they_blink_as_often_as_counted() {
    let count = |plan: &Plan, minutes: usize| {
        let mut it = Walker::new(&plan.with_jaws().with_lids(), Vec3::ZERO, 0.0);
        let (mut blinks, mut alone, mut brows) = (0, 0, 0);
        let mut last = it.glance();
        for _ in 0..minutes * 60 * 50 {
            it.step(0.02, &Intent::STAND, |_| 0.0);
            let now = it.glance();
            assert!(now.shut.iter().all(|s| (0.0..=1.2).contains(s)));
            if last.shut == [0.0; 2] && now.shut != [0.0; 2] {
                blinks += 1;
                alone += usize::from(now.shut[0] == 0.0 || now.shut[1] == 0.0);
            }
            brows += usize::from(last.brow == 0.0 && now.brow > 0.0);
            last = now;
        }
        println!("{} blinks {blinks} times in {minutes} min, {alone} with one eye, lifts its brow {brows} times", plan.name);
        [blinks, alone, brows].map(|n| n as f32 / minutes as f32)
    };
    let horse = count(&Plan::horse(3), 20);
    assert!((15.0..23.0).contains(&horse[0]) && (0.14..0.32).contains(&(horse[1] / horse[0])), "{horse:?}");
    let (dog, wolf) = (count(&Plan::labrador(3), 20), count(&Plan::wolf(3), 20));
    assert!((16.0..26.0).contains(&dog[0]) && (3.5..6.5).contains(&dog[2]), "{dog:?}");
    assert!((0.4..1.8).contains(&wolf[2]), "{wolf:?}");
    let cat = count(&Plan::puma(3), 40);
    assert!((0.15..0.6).contains(&cat[0]) && cat[2] == 0.0, "{cat:?}");
}

/// X-rays of walking cats (Caliebe and others 1991, 10.1111/j.1460-9568.1991.tb00807.x):
/// from the touch of the paw to the end of its stand the knuckles bend back from 240 to
/// 300 degrees, and they let go just before it leaves the ground.
#[test]
fn a_walking_cat_rolls_over_its_toes() {
    for plan in [Plan::puma(3), Plan::lion(3), Plan::leopard(3), Plan::lynx(3), Plan::wolf(3)] {
        let (name, plan) = (plan.name, plan.with_toes());
        let toe = |leg: usize| (0..plan.bones.len()).find(|&k| k > plan.legs[3].foot && plan.bones[k].parent == Some(plan.legs[leg].foot)).expect("it has toes");
        let mut it = Walker::new(&plan, Vec3::ZERO, 0.0);
        let want = Intent::go(1.7 * plan.hip);
        let dt = 0.004;
        for _ in 0..2000 {
            it.step(dt, &want, |_| 0.0);
        }
        for leg in [0, 2] {
            let (id, l) = (toe(leg), plan.legs[leg]);
            let level = |v: Vec3| v.y.atan2(v.z);
            let (mut first, mut most, mut lifts, mut fast) = (None, 0.0f32, 0.0f32, 0.0f32);
            let mut last = it.pose().joints[id].0;
            let mut stood = true;
            for _ in 0..(3.0 / dt) as usize {
                it.step(dt, &want, |_| 0.0);
                let pose = it.pose().joints;
                let flat = level(pose[id].0 * Vec3::Z);
                fast = fast.max(last.angle_between(pose[id].0) / dt);
                last = pose[id].0;
                let on = it.standing()[leg];
                if on {
                    let b = plan.bones[l.cannon];
                    let knuckles = (flat - level(pose[l.cannon].0 * (b.tail - b.head))).to_degrees().rem_euclid(360.0) + 180.0;
                    if !stood {
                        first = Some(knuckles);
                    }
                    if first.is_some() {
                        most = most.max(knuckles);
                        // The heel of the paw is up while the toes still lie flat.
                        if flat.abs() < 0.1 {
                            lifts = lifts.max(-level(pose[l.foot].0 * Vec3::Z));
                        }
                    }
                }
                stood = on;
            }
            let first = first.expect("it walks");
            println!("{name}, leg {leg}: {first:.0} to {most:.0} degrees, heel up {:.0} over flat toes, {fast:.0} rad/s", lifts.to_degrees());
            assert!(most - first > 25.0 && most < 310.0, "{name}, leg {leg}: knuckles from {first} to {most}");
            assert!(lifts > 0.12, "{name}, leg {leg}: its toes lift with the paw");
            assert!(fast < 22.0 * (0.85 / plan.hip).max(1.0).sqrt(), "{name}, leg {leg}: its toes snap, {fast} rad/s");
        }
    }
}


/// At the pace of a game's pictures, too, no leg is pulled longer than it is while a
/// cat leaps on something and hangs on to it.
#[test]
fn a_cat_that_leaps_on_something_keeps_its_legs() {
    for (cat, prey) in [(Plan::bobcat(3), Plan::hare(3, 0.0)), (Plan::puma(3), Plan::deer(3)), (Plan::puma(3), Plan::elk(3))] {
        for (dt, far) in [(1.0 / 24.0, 5.0), (1.0 / 24.0, 6.3), (1.0 / 60.0, 5.4), (1.0 / 60.0, 7.0)] {
            let mut a = Walker::new(&cat, vec3(0.6, 0.0, -0.8) * far * cat.hip / 0.61, (-0.75f32).atan2(1.0));
            let mut b = Walker::new(&prey, Vec3::ZERO, 0.0);
            let (mut since, mut most) = (0.0, (0.0f32, String::new()));
            for i in 0..(9.0 / dt) as usize {
                let paws = [b.on(Part::Shoulder, -1.0), b.on(Part::Withers, 1.0)];
                if since == 0.0 && a.leaping().is_none() && a.reaches_in(paws).is_some_and(|s| s < 0.62) {
                    a.leap_on(paws);
                }
                if a.leaping().is_some() || a.holds() {
                    a.hold(paws, b.on(Part::Nape, -1.0));
                    a.beside(b.trunk_of());
                }
                a.step(dt, &Intent::go(if since == 0.0 { 9.0 * cat.hip.sqrt() } else { 0.0 }), |_| 0.0);
                if a.holds() {
                    if since == 0.0 {
                        b.grabbed(a.at, 7.0 * cat.mass / (cat.mass + prey.mass));
                    }
                    since += dt;
                }
                b.fights(1.0);
                b.step(dt, &Intent::STAND, |_| 0.0);
                if since == 0.0 && a.leaping().is_none() {
                    continue;
                }
                let pose = a.pose();
                for (n, leg) in cat.legs.iter().enumerate() {
                    let long: f32 = [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&j| cat.bones[j].head.distance(cat.bones[j].tail)).sum();
                    let part = a.hooves()[n].distance(pose.joints[leg.upper].1) / long;
                    if part > most.0 {
                        most = (part, format!("leg {n} in step {i}, {since} after, {:?}", a.leaping()));
                    }
                }
            }
            println!("{} on {} at {dt}, {far}: {most:?}", cat.name, prey.name);
            assert!(since > 1.0, "it never got there");
            assert!(most.0 < 1.18, "a leg of the {} is too long: {most:?}", cat.name);
        }
    }
}

#[test]
fn jaws_keep_their_measure_at_the_pace_of_a_game() {
    for dt in [1.0 / 60.0, 1.0 / 30.0, 1.0 / 20.0] {
        for (cat, prey) in [(Plan::puma(3), Plan::deer(3)), (Plan::lynx(3), Plan::hare(3, 0.0)), (Plan::fox(3), Plan::hare(3, 0.0))] {
            let name = format!("{} at {dt}", cat.name);
            let mut b = Walker::new(&prey, Vec3::ZERO, 0.0);
            assert!(b.struck(vec3(-1.0, 0.0, 0.0), 6.0), "{name}: it goes down");
            b.fights(0.0);
            for _ in 0..(4.0 / dt) as usize {
                b.step(dt, &Intent::STAND, |_| 0.0);
            }
            let up = b.upper().unwrap();
            let way = -b.trunk_of().back.normalize();
            let at = b.on(Part::Nape, up);
            let mut a = Walker::new(&cat, at - way * 0.8 * cat.hip, way.x.atan2(way.z));
            for i in 0..(6.0 / dt) as usize {
                let nape = b.on(Part::Nape, up);
                let drags = i as f32 * dt > 1.6;
                if drags {
                    a.drags(nape);
                } else {
                    a.hold([b.on(Part::Neck, up), b.on(Part::Shoulder, up)], nape);
                    a.beside(b.trunk_of());
                }
                a.step(dt, &if drags { Intent::go(9.0) } else { Intent::STAND }, |_| 0.0);
                if drags {
                    b.dragged(nape, a.bite_at(), a.trunk_of());
                }
                b.step(dt, &Intent::STAND, |_| 0.0);
                assert!(a.gape() < 1.1, "{name}: its jaws are {} open", a.gape());
            }
            // Told to open them, it does, in the middle of what it does too.
            for _ in 0..(1.0 / dt) as usize {
                a.drags(b.on(Part::Nape, up));
                a.opens(0.7);
                a.step(dt, &Intent::STAND, |_| 0.0);
            }
            assert!((a.gape() - 0.7).abs() < 0.03, "{name}: told 0.7, its jaws are {} open", a.gape());
        }
    }
}

#[test]
fn one_that_only_holds_on_again_no_longer_tears() {
    let cat = Plan::puma(3);
    let mut a = Walker::new(&cat, Vec3::ZERO, 0.0);
    let at = vec3(0.0, 0.3, 1.1) * cat.hip;
    let mut hard = 0.0f32;
    for _ in 0..300 {
        a.tears(at, Vec3::Y);
        a.step(0.004, &Intent::STAND, |_| 0.0);
        hard = hard.max(a.pulls().map_or(0.0, |p| p.hard));
    }
    assert!(hard > 0.5, "it tears");
    for _ in 0..900 {
        a.hold([at + Vec3::X * 0.2, at - Vec3::X * 0.2], at);
        a.step(0.004, &Intent::STAND, |_| 0.0);
        assert!(a.pulls().is_none(), "it still pulls");
    }
    assert!(a.gape() < 0.45, "it still chews");
}

#[test]
fn every_foot_comes_along_as_it_turns_on_the_spot() {
    let (mut worst, mut long) = (Vec::new(), 0.0f32);
    for plan in [Plan::bobcat(3), Plan::puma(3), Plan::lion(3), Plan::wolf(3), Plan::fox(3), Plan::deer(3), Plan::horse(3), Plan::cow(3)] {
        for turn in [0.5, -0.9, 1.4] {
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            let mut most = 0.0f32;
            for _ in 0..240 {
                w.step(1.0 / 24.0, &Intent { turn, ..Intent::STAND }, |_| 0.0);
                let pose = w.pose();
                for (leg, hoof) in plan.legs.iter().zip(w.hooves()) {
                    let all: f32 = [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&k| plan.bones[k].head.distance(plan.bones[k].tail)).sum();
                    most = most.max(hoof.distance(pose.joints[leg.upper].1) / all);
                }
            }
            worst.push(format!("{} at {turn}: {most:.3}", plan.name));
            long = long.max(most);
        }
    }
    println!("{worst:#?}");
    assert!(long < 1.08, "a leg is pulled out: {worst:#?}");
}

#[test]
fn a_cat_puts_its_teeth_where_it_is_told() {
    let cat = Plan::lioness(7).with_jaws();
    let mut a = Walker::new(&cat, Vec3::ZERO, 0.0);
    let at = vec3(0.0, 0.40, 0.80);
    let paws = |a: &Walker| a.hooves()[..2].iter().sum::<Vec3>();
    let mut stood = Vec3::ZERO;
    for step in 0..1400 {
        let time = step as f32 * 0.004;
        let teeth = at + vec3(0.0, 0.10, -0.06) * (time * 2.0).sin().max(0.0);
        a.feeds_so(at, teeth, 0.4);
        a.step(0.004, &Intent::STAND, |_| 0.0);
        if step == 700 {
            stood = paws(&a);
        }
        if step > 700 {
            assert!(a.bite_at().distance(teeth) < 0.02, "its teeth are {} m off", a.bite_at().distance(teeth));
            assert!(paws(&a).distance(stood) < 0.02, "its paws go with its teeth");
        }
    }
}
