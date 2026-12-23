use bevy_math::{Vec2, Vec3};
use foreplay_fauna::{Body, Head, Intent, Plan, Walker, bone};
use std::collections::HashMap;

fn hills(p: Vec2) -> f32 {
    0.12 * p.y + 0.06 * (p.x * 2.1).sin() * (p.y * 1.7).cos()
}

#[test]
fn a_foot_on_the_ground_stays_there() {
    for plan in [Plan::deer(1), Plan::buck(2), Plan::horse(3)] {
        for speed in [0.7, 1.3, 3.0, 5.5, 12.0] {
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.4);
            let want = Intent {
                turn: 0.25,
                ..Intent::go(speed)
            };
            let mut air = 0;
            w.step(0.004, &want, hills);
            for _ in 0..3000 {
                let (stood, were) = (w.standing(), w.hooves());
                w.step(0.004, &want, hills);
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
            assert_eq!(
                air > 0,
                speed > 2.0,
                "{air} steps in the air at {speed} m/s"
            );
        }
    }
}

#[test]
fn legs_reach_their_feet() {
    for plan in [Plan::deer(4), Plan::horse(4)] {
        for speed in [0.0, 1.2, 3.0, 5.5, 9.0, 12.0] {
            let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
            let mut worst = 0.0f32;
            for i in 0..3000 {
                w.step(0.004, &Intent::go(speed), hills);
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
fn a_grazing_animal_reaches_the_grass() {
    for plan in [Plan::deer(5), Plan::horse(5)] {
        let mut w = Walker::new(&plan, Vec3::ZERO, 1.0);
        for _ in 0..1000 {
            w.step(0.005, &Intent::STAND.head(Head::Ground), |_| 0.0);
        }
        let (turn, start) = w.pose().joints[bone::HEAD];
        let mouth = start + turn * (plan.mouth - plan.bones[bone::HEAD].head);
        assert!(
            (0.0..0.05).contains(&mouth.y),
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
    closed(Plan::deer(2));
    closed(Plan::horse(2));
}

fn closed(mut plan: Plan) {
    plan.antlers.clear();
    let body: Body = plan.grow(0.012);
    for v in &body.vertices {
        assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        assert!(v.normal.is_normalized() && v.pos.is_finite());
    }
    // Ears and eyes are sheets of their own, after the skin.
    let skin = body
        .vertices
        .iter()
        .position(|v| v.bones[0] == bone::EAR_L as u8 && v.weights[0] == 0.5);
    let skin = skin.expect("a deer has ears") as u32;
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for t in body.indices.chunks(3).filter(|t| t[0] < skin) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    assert!(edges.values().all(|&n| n == 0), "the skin has a hole");
}
