//! Curious and playful beings, and those who are not.

use bevy_math::Vec3;
use foreplay_eris::cast::{Cast, Character, Deed, Noise, Open, Role};
use foreplay_eris::play::{Act, Around, Play, Sight, Sort, Spirit, Wish};
use std::collections::BTreeMap;

const DT: f32 = 1.0 / 30.0;
const SEA: Around = Around {
    deep: true,
    roof: Some(6.0),
    pace: 0.5,
    fear: 0.0,
};

/// A body that simply goes there.
struct One {
    play: Play,
    at: Vec3,
    vel: Vec3,
    acts: BTreeMap<String, f32>,
}

impl One {
    fn new(spirit: Spirit, at: Vec3, luck: u32) -> Self {
        Self {
            play: Play::new(spirit, 2.5, luck),
            at,
            vel: Vec3::Z,
            acts: BTreeMap::new(),
        }
    }

    fn step(&mut self, now: f64, around: &Around, sights: &[Sight]) -> Wish {
        let w = self.play.step(now, self.at, self.vel, around, sights);
        assert!(w.go.is_none_or(Vec3::is_finite) && w.lean.abs() < 1.6);
        *self.acts.entry(format!("{:?}", w.act)).or_default() += DT;
        let fast = if w.hurry { 5.0 } else { 1.8 };
        let want =
            w.go.map_or(self.vel, |g| (g - self.at).clamp_length_max(fast));
        self.vel += (want - self.vel) * (DT * 3.0);
        self.at += self.vel * DT;
        w
    }

    fn time(&self, act: Act) -> f32 {
        self.acts
            .get(&format!("{act:?}"))
            .copied()
            .unwrap_or_default()
    }
}

fn frames(seconds: f32) -> impl Iterator<Item = f64> {
    (0..(seconds / DT) as u32).map(|i| f64::from(i) * f64::from(DT))
}

#[test]
fn a_dolphin_comes_looks_and_gets_bored() {
    let diver = Sight::new(9, Sort::Other, Vec3::X * 18.0, 0.9);
    let mut d = One::new(Spirit::DOLPHIN, Vec3::ZERO, 3);
    let (mut order, mut near) = (vec![], f32::MAX);
    for now in frames(200.0) {
        let w = d.step(now, &SEA, &[diver]);
        near = near.min(d.at.distance(diver.at));
        if w.to == Some(9) && !order.contains(&w.act) {
            order.push(w.act);
        }
        if now > 100.0 && now < 100.0 + f64::from(DT) {
            assert!(d.play.dull(9, now) > 0.5, "{}", d.play.dull(9, now));
        }
    }
    println!("{order:?} {:?}", d.acts);
    assert_eq!(order[0], Act::Come, "{order:?}");
    assert!(order.contains(&Act::Circle) && order.contains(&Act::Inspect));
    assert!((1.5..4.0).contains(&near), "as near as {near} m");
    let busy = d.time(Act::Come) + d.time(Act::Circle) + d.time(Act::Inspect);
    assert!((15.0..110.0).contains(&busy), "{:?}", d.acts);
}

#[test]
fn what_answers_stays_interesting() {
    let busy = |heeds| {
        let s = Sight::new(9, Sort::Other, Vec3::X * 8.0, 0.9).heeding(heeds);
        let mut d = One::new(Spirit::DOLPHIN, Vec3::ZERO, 3);
        for now in frames(90.0) {
            d.step(now, &SEA, &[s]);
        }
        println!("{:?}", d.acts);
        d.time(Act::Circle) + d.time(Act::Inspect)
    };
    let (still, looks_back) = (busy(0.0), busy(1.0));
    assert!(looks_back > 1.2 * still, "{looks_back} s against {still} s");
}

#[test]
fn the_dull_and_the_frightened_do_nothing_of_it() {
    let toy = Sight::new(1, Sort::Toy, Vec3::X * 5.0, 0.3);
    let friend = Sight::new(2, Sort::Friend, Vec3::X * -5.0, 1.2);
    let mut stone = One::new(Spirit::default(), Vec3::ZERO, 1);
    let mut afraid = One::new(Spirit::DOLPHIN, Vec3::ZERO, 1);
    let shark = Around { fear: 0.9, ..SEA };
    for now in frames(40.0) {
        assert_eq!(stone.step(now, &SEA, &[toy, friend]).act, Act::Roam);
        assert_eq!(afraid.step(now, &shark, &[toy, friend]).act, Act::Roam);
    }
}

#[test]
fn a_toy_is_pushed_about() {
    let mut d = One::new(Spirit::DOLPHIN, Vec3::ZERO, 5);
    let (mut at, mut vel, mut pushes) = (Vec3::new(6.0, 0.0, 0.0), Vec3::ZERO, 0);
    let mut far = 0.0f32;
    for now in frames(80.0) {
        let toy = Sight::new(1, Sort::Toy, at, 0.3).moving(vel);
        if let Some(p) = d.step(now, &SEA, &[toy]).push {
            vel = p;
            pushes += 1;
        }
        vel *= 1.0 - DT;
        at += vel * DT;
        far = far.max(at.distance(Vec3::X * 6.0));
    }
    assert!(pushes >= 2 && far > 1.0, "{pushes} pushes, {far} m");
}

/// Five of a kind, alone in the sea for five minutes: they chase and are
/// chased, roll and leap, rest in between, and none is like another.
#[test]
fn a_pod_plays_and_each_in_its_own_way() {
    let run = || {
        let mut pod: Vec<One> = (0..5)
            .map(|k| {
                One::new(
                    Spirit::DOLPHIN.one(k * 31 + 7),
                    Vec3::new(k as f32 * 4.0, 0.0, 0.0),
                    k,
                )
            })
            .collect();
        for now in frames(300.0) {
            for k in 0..pod.len() {
                let after = |o: &One| {
                    if o.play.act() == Act::Chase {
                        o.play.at_it()
                    } else {
                        None
                    }
                };
                let sights: Vec<Sight> = (0..pod.len())
                    .filter(|j| *j != k)
                    .map(|j| {
                        let o = &pod[j];
                        let on = pod.iter().filter(|p| after(p) == Some(j as u32));
                        let mut s = Sight::new(j as u32, Sort::Friend, o.at, 1.2)
                            .moving(o.vel)
                            .taken(on.count() as u8);
                        s.heeds = f32::from(u8::from(after(o) == Some(k as u32)));
                        s
                    })
                    .collect();
                pod[k].step(now, &SEA, &sights);
                // The pod keeps together when nothing else is on.
                if pod[k].play.act() == Act::Roam {
                    let home = (Vec3::X * 8.0 - pod[k].at).clamp_length_max(1.5);
                    pod[k].vel = pod[k].vel.lerp(home, DT);
                }
            }
        }
        pod
    };
    let pod = run();
    for d in &pod {
        println!("{:?} {:?}", d.play.spirit, d.acts);
    }
    let all = |act| pod.iter().map(|d| d.time(act)).sum::<f32>();
    for act in [Act::Chase, Act::Lead, Act::Roll, Act::Leap] {
        assert!(all(act) > 5.0, "{act:?}: {} s", all(act));
    }
    let roams = all(Act::Roam) / 1500.0;
    assert!((0.3..0.9).contains(&roams), "roams {roams} of the time");
    for (i, a) in pod.iter().enumerate() {
        for b in &pod[i + 1..] {
            assert_ne!(a.acts, b.acts);
        }
    }
    // The same again comes out the same.
    let again = run();
    assert!(pod.iter().zip(&again).all(|(a, b)| a.at == b.at));
}

/// Any character can have some of it: four children, a ball and each other,
/// until there is a shot.
#[test]
fn children_play_in_the_street_and_run_when_it_is_no_fun() {
    let mut cast = Cast::new();
    let child = |k: u32| {
        Character::new(Role::Bystander, 0, Vec3::X * k as f32 * 3.0)
            .facing(Vec3::Z)
            .playing(Play::new(Spirit::CHILD.one(k), 1.2, k))
    };
    let all: Vec<_> = (0..4).map(|k| cast.add(child(k))).collect();
    let plain = cast.add(Character::new(Role::Bystander, 0, Vec3::Z * -4.0));
    let ball = Sight::new(Cast::TOYS, Sort::Toy, Vec3::new(4.0, 0.0, 5.0), 0.15);
    cast.toys.push(ball);
    let (mut acts, mut kicks) = (vec![], 0);
    let run = |cast: &mut Cast, seconds: f32, acts: &mut Vec<Act>, kicks: &mut u32| {
        for _ in frames(seconds) {
            cast.step(DT, &Open);
            cast.carry(DT);
            for &who in &all {
                let Some(w) = cast.wish(who) else { continue };
                assert_eq!(cast.order(who).deed, Deed::Play(w.act));
                assert!(w.go.is_none_or(|g| g.y.abs() < 0.01), "{w:?}");
                acts.push(w.act);
                if let Some(p) = w.push {
                    cast.toys[0].vel = p;
                    *kicks += 1;
                }
            }
            let t = &mut cast.toys[0];
            t.vel *= 1.0 - DT;
            t.at += t.vel * DT;
        }
    };
    run(&mut cast, 90.0, &mut acts, &mut kicks);
    assert!(kicks > 0 && acts.contains(&Act::Chase) && acts.contains(&Act::Lead));
    assert!(cast.wish(plain).is_none());
    // a shot nearby
    acts.clear();
    cast.noise(Noise::Bang, Vec3::ZERO, 80.0, None);
    run(&mut cast, 1.0, &mut acts, &mut kicks);
    acts.clear();
    run(&mut cast, 4.0, &mut acts, &mut kicks);
    assert!(acts.is_empty(), "{acts:?}");
}
