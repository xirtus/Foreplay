//! Characters in any game: they know only what they saw, heard or were told.

use bevy_math::Vec3;
use foreplay_eris::cast::{Cast, Character, Deed, Ground, Noise, Open, Role};

fn run(cast: &mut Cast, seconds: f32, ground: &impl Ground, mut each: impl FnMut(&Cast)) {
    for _ in 0..(seconds * 60.0) as usize {
        cast.step(1.0 / 60.0, ground);
        cast.carry(1.0 / 60.0);
        each(cast);
    }
}

/// A wall along x = 5.
struct Wall;

impl Ground for Wall {
    fn sees(&self, from: Vec3, to: Vec3) -> bool {
        (from.x < 5.0) == (to.x < 5.0)
    }
}

#[test]
fn nobody_sees_through_a_wall_but_a_noise_is_looked_into() {
    let mut cast = Cast::new();
    cast.enemies(1, 2);
    let guard = cast.add(Character::new(Role::Fighter, 1, Vec3::ZERO).facing(Vec3::X));
    let thief = cast.add(Character::new(Role::Player, 2, Vec3::new(12.0, 0.0, 0.0)));
    run(&mut cast, 4.0, &Wall, |_| {});
    assert!(cast.get(guard).foe().is_none());
    cast.noise(Noise::Bang, Vec3::new(12.0, 0.0, 0.0), 40.0, Some(thief));
    run(&mut cast, 8.0, &Wall, |_| {});
    assert!(
        cast.get(guard).at.x > 3.0,
        "stayed at {}",
        cast.get(guard).at
    );
}

#[test]
fn a_crowd_takes_turns() {
    let mut cast = Cast::new();
    cast.enemies(1, 2);
    let hero = cast.add(Character::new(Role::Player, 2, Vec3::ZERO));
    let gang: Vec<_> = (0..10)
        .map(|i| {
            let a = i as f32 * 0.628;
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            cast.add(Character::new(Role::Fighter, 1, out * 9.0).facing(-out))
        })
        .collect();
    let (mut most, mut any) = (0, false);
    run(&mut cast, 12.0, &Open, |c| {
        let at_once = gang
            .iter()
            .filter(|&&g| matches!(c.order(g).deed, Deed::Strike(w) if w == hero))
            .count();
        most = most.max(at_once);
        any |= at_once > 0;
    });
    assert!(any, "nobody dared");
    assert!(most <= 4, "{most} struck at once");
}

#[test]
fn prey_runs_and_a_companion_stays_near() {
    let mut cast = Cast::new();
    cast.enemies(1, 2);
    let wolf = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 9.0)));
    let deer = cast.add(Character::new(Role::Prey, 1, Vec3::ZERO).facing(Vec3::Z));
    let friend =
        cast.add(Character::new(Role::Companion, 2, Vec3::new(-30.0, 0.0, 9.0)).following(wolf));
    run(&mut cast, 8.0, &Open, |_| {});
    let far = |c: &Cast, a, b| c.get(a).at.distance(c.get(b).at);
    assert!(far(&cast, deer, wolf) > 15.0, "{}", far(&cast, deer, wolf));
    assert!(
        far(&cast, friend, wolf) < 10.0,
        "{}",
        far(&cast, friend, wolf)
    );
}

#[test]
fn the_same_start_is_the_same_fight() {
    let fight = || {
        let mut cast = Cast::new();
        cast.enemies(1, 2);
        for i in 0..40 {
            let side = 1 + (i % 2) as u8;
            cast.add(
                Character::new(
                    Role::Fighter,
                    side,
                    Vec3::new((i / 2) as f32 * 2.0, 0.0, f32::from(side) * 12.0),
                )
                .facing(Vec3::Z * if side == 1 { 1.0 } else { -1.0 }),
            );
        }
        run(&mut cast, 6.0, &Open, |_| {});
        (0..40).map(|i| cast.get(i).at).collect::<Vec<_>>()
    };
    assert_eq!(fight(), fight());
}

#[test]
fn the_shot_at_dodge_and_the_winded_hang_back() {
    let mut cast = Cast::new();
    cast.enemies(1, 2);
    let hero =
        cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 14.0)).facing(-Vec3::Z));
    let guard = cast.add(
        Character::new(Role::Fighter, 1, Vec3::ZERO)
            .facing(Vec3::Z)
            .nimble(0.15),
    );
    cast.tell(guard, hero, cast.get(hero).at);
    let dodges = |cast: &mut Cast| {
        let mut any = false;
        for i in 0..240 {
            if i % 40 == 0 {
                cast.noise(Noise::Bang, Vec3::new(0.0, 0.0, 14.0), 90.0, Some(hero));
            }
            cast.step(1.0 / 60.0, &Open);
            any |= matches!(cast.order(guard).deed, Deed::Dodge(w) if w == hero);
        }
        any
    };
    cast.get_mut(guard).stamina = 0.2;
    assert!(!dodges(&mut cast), "rolled without breath");
    cast.get_mut(guard).stamina = 1.0;
    assert!(dodges(&mut cast), "{}", cast.thought(guard));

    // At eight metres the fresh go in and the winded keep their distance.
    let goes_in = |stamina: f32| {
        let mut cast = Cast::new();
        cast.enemies(1, 2);
        let hero = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 10.0)));
        let c = Character::new(Role::Fighter, 1, Vec3::ZERO).facing(Vec3::Z);
        let guard = cast.add(c);
        cast.tell(guard, hero, cast.get(hero).at);
        cast.get_mut(guard).stamina = stamina;
        run(&mut cast, 1.0, &Open, |_| {});
        matches!(cast.order(guard).deed, Deed::Chase(_))
    };
    assert!(goes_in(1.0) && !goes_in(0.05));
}
