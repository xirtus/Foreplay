//! People use what is around them when they need it.

use bevy_math::Vec3;
use foreplay_ai::pulls::{Field, Splat, Thing, ThingId};
use foreplay_eris::cast::{Cast, Character, Deed, Life, Noise, Open, Role, Who};
use std::collections::BTreeMap;

const THIRST: u8 = 0;
const REST: u8 = 1;
const COMPANY: u8 = 2;
const DT: f32 = 1.0 / 20.0;

fn square() -> (Field, [ThingId; 4]) {
    let mut f = Field::default();
    let spot = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let ids = [
        Thing::new("drinking fountain", spot(0.0, 0.0))
            .gives(THIRST, 0.8)
            .seconds(9.0)
            .spots(vec![spot(0.0, -0.4)]),
        Thing::new("bench", spot(10.0, 0.0))
            .gives(REST, 0.7)
            .seconds(40.0)
            .spots(vec![spot(9.6, 0.4), spot(10.4, 0.4)]),
        Thing::new("bar", spot(0.0, 14.0))
            .gives(THIRST, 0.4)
            .gives(COMPANY, 0.9)
            .seconds(60.0)
            .from_age(21.0)
            .at_hour(21.0, 4.0)
            .spots((0..4).map(|i| spot(i as f32 * 0.7, 13.4)).collect()),
        Thing::new("smoke break", spot(-10.0, 6.0))
            .gives(REST, 0.4)
            .gives(COMPANY, 0.4)
            .seconds(30.0)
            .from_age(21.0)
            .spots(vec![spot(-10.0, 5.5), spot(-9.0, 5.5)]),
    ]
    .map(|t| f.add(t));
    (f, ids)
}

fn person(at: Vec3, age: f32, needs: [f32; 3]) -> Character {
    Character::new(Role::Bystander, 0, at).living(Life::new(age, needs.to_vec()))
}

fn run(cast: &mut Cast, seconds: f32, mut each: impl FnMut(&mut Cast)) {
    for _ in 0..(seconds / DT) as usize {
        cast.step(DT, &Open);
        cast.carry(DT);
        each(cast);
    }
}

fn need(cast: &Cast, who: Who, need: u8) -> f32 {
    cast.get(who).life.as_ref().unwrap().needs[need as usize]
}

#[test]
fn the_thirsty_drink_and_go_on() {
    let mut cast = Cast::new();
    let (things, [fountain, ..]) = square();
    cast.things = things;
    cast.hour = 12.0;
    let who = cast.add(person(Vec3::new(5.0, 0.0, 5.0), 30.0, [0.9, 0.0, 0.0]));
    let mut at_it = 0.0;
    run(&mut cast, 25.0, |c| {
        let o = c.order(who);
        if o.deed == Deed::Use(fountain) && o.go.is_none() {
            assert!(c.get(who).at.distance(Vec3::new(0.0, 0.0, -0.4)) < 0.2);
            assert_eq!(o.face, Some(Vec3::ZERO));
            at_it += DT;
        }
    });
    assert!((9.0..10.0).contains(&at_it), "drank for {at_it} s");
    assert!(need(&cast, who, THIRST) < 0.15);
    assert_ne!(cast.order(who).deed, Deed::Use(fountain));
    assert!(
        cast.get(who)
            .life
            .as_ref()
            .unwrap()
            .taste
            .liking(fountain, 25.0)
            > 0.0
    );
    assert!(
        cast.things.free(fountain, 99, Vec3::ZERO).is_some(),
        "the spot is free again"
    );
}

#[test]
fn a_scare_comes_first() {
    let mut cast = Cast::new();
    let (things, [_, bench, ..]) = square();
    cast.things = things;
    cast.hour = 12.0;
    let who = cast.add(person(Vec3::new(8.0, 0.0, 3.0), 30.0, [0.0, 1.0, 0.0]));
    run(&mut cast, 8.0, |_| {});
    assert_eq!(cast.order(who).deed, Deed::Use(bench));
    cast.noise(Noise::Bang, Vec3::new(14.0, 0.0, 0.0), 60.0, None);
    run(&mut cast, 2.0, |_| {});
    assert!(
        !matches!(cast.order(who).deed, Deed::Use(_)),
        "{:?}",
        cast.order(who).deed
    );
    assert_eq!(cast.get(who).life.as_ref().unwrap().using(), None);
}

/// A whole evening: nobody shares a spot, nobody young drinks or smokes, and
/// everything is used by somebody.
#[test]
fn an_evening_in_the_square() {
    let mut cast = Cast::new();
    let (things, ids) = square();
    cast.things = things;
    cast.hour = 20.0;
    let all: Vec<Who> = (0..24)
        .map(|i| {
            let a = i as f32 * 2.4;
            let at = Vec3::new(a.cos(), 0.0, a.sin()) * (4.0 + (i % 5) as f32 * 2.0);
            let needs = [
                i as f32 * 0.37 % 1.0,
                i as f32 * 0.61 % 1.0,
                i as f32 * 0.83 % 1.0,
            ];
            cast.add(person(at, if i % 4 == 0 { 15.0 } else { 34.0 }, needs))
        })
        .collect();
    let mut uses: BTreeMap<ThingId, usize> = BTreeMap::new();
    run(&mut cast, 900.0, |c| {
        c.hour += DT / 3600.0;
        for &w in &all {
            for n in &mut c.get_mut(w).life.as_mut().unwrap().needs {
                *n = (*n + DT / 400.0).min(1.0);
            }
            if let Deed::Use(id) = c.order(w).deed {
                assert!(c.get(w).life.as_ref().unwrap().age >= c.things.thing(id).from_age);
                if c.order(w).go.is_none() {
                    *uses.entry(id).or_default() += 1;
                    let near = all
                        .iter()
                        .filter(|&&o| {
                            o != w
                                && c.order(o).go.is_none()
                                && matches!(c.order(o).deed, Deed::Use(_))
                                && c.get(o).at.distance(c.get(w).at) < 0.3
                        })
                        .count();
                    assert_eq!(near, 0, "two at one spot");
                }
            }
        }
    });
    println!("{uses:?}");
    for id in ids {
        assert!(
            uses.contains_key(&id),
            "nobody used {}",
            cast.things.thing(id).action
        );
    }
}

/// "Not here" painted on the ground keeps people off, and near equals share.
#[test]
fn people_spread_and_mind_what_is_painted() {
    let count = |painted: bool| {
        let mut n = [0; 2];
        for i in 0..60 {
            let mut cast = Cast::new();
            let bench = |x: f32| Thing::new("bench", Vec3::X * x).gives(REST, 0.7);
            let left = cast.things.add(bench(-6.0));
            let right = cast.things.add(bench(6.3));
            if painted {
                cast.things.paint(Splat::new(Vec3::X * -6.0, 4.0, -0.9));
            }
            // Everybody is somebody else.
            for _ in 0..i {
                cast.add(Character::new(Role::Prey, 9, Vec3::X * 900.0));
            }
            let who = cast.add(person(Vec3::ZERO, 30.0, [0.0, 0.9, 0.0]));
            run(&mut cast, 2.0, |_| {});
            match cast.order(who).deed {
                Deed::Use(id) if id == left => n[0] += 1,
                Deed::Use(id) if id == right => n[1] += 1,
                _ => {}
            }
        }
        n
    };
    let (free, painted) = (count(false), count(true));
    println!("{free:?} {painted:?}");
    assert!(free[0] > 12 && free[1] > 12, "{free:?}");
    assert!(painted[0] == 0 && painted[1] > 50, "{painted:?}");
}
