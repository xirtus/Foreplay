//! What shows on faces, and that it is only for looking at.

use bevy_math::Vec3;
use foreplay_eris::cast::{Cast, Character, Open, Role};
use foreplay_eris::inner::Feels;
use foreplay_eris::living::{World, life::*, story::What};

#[test]
fn the_face_agrees_with_the_heart() {
    for what in What::ALL {
        let (mine, theirs) = what.felt();
        // What came back feels as it did the first time.
        if what == What::Relived {
            continue;
        }
        for (feel, f) in [mine, theirs].into_iter().zip(what.stirs()) {
            let bad = f
                .sad
                .max(f.angry)
                .max(f.afraid)
                .max(f.disgusted)
                .max(f.pain);
            if feel >= 0.3 {
                assert!(f.happy > 0.0 || bad > 0.0, "{what:?} {feel} shows nothing");
                assert!(f.happy > bad, "{what:?} {feel} {f:?}");
            } else if feel <= -0.3 {
                assert!(
                    bad.max(f.surprised) > 0.0 && f.happy == 0.0,
                    "{what:?} {feel} {f:?}"
                );
            }
        }
    }
}

#[test]
fn a_town_shows_it_and_gets_over_it() {
    let mut w = World::small(3);
    let mut strongest = [0.0_f32; 7];
    let (mut looks, mut calm) = (0, 0);
    for _ in 0..60 * 24 {
        w.advance(HOUR);
        for id in 0..w.beings.len() as Id {
            let f = w.feels(id);
            assert!(f.all().iter().all(|x| (0.0..=1.0).contains(x)), "{f:?}");
            if !w.is_person(id) || !w.beings[id as usize].alive {
                assert_eq!(f, Feels::CALM);
                continue;
            }
            looks += 1;
            calm += usize::from(f.all().iter().all(|x| *x < 0.3));
            for (s, x) in strongest.iter_mut().zip(f.all()) {
                *s = s.max(x);
            }
        }
    }
    println!("strongest {strongest:?}, mostly calm {calm} of {looks}");
    assert!(strongest[..4].iter().all(|s| *s > 0.5), "{strongest:?}");
    assert!(calm * 10 > looks * 7, "a town of masks: {calm} of {looks}");
}

#[test]
fn looking_changes_nothing() {
    let (mut a, mut b) = (World::small(5), World::small(5));
    for _ in 0..20 * 24 {
        a.advance(HOUR);
        b.advance(HOUR);
        for id in 0..b.beings.len() as Id {
            b.feels(id);
        }
    }
    assert_eq!(a.book.events.len(), b.book.events.len());
    for id in (0..a.beings.len() as Id).filter(|&i| a.is_person(i)) {
        assert!(a.pack(id) == b.pack(id));
    }
}

fn meet(role: Role, bold: f32) -> (Cast, u32, u32) {
    let mut cast = Cast::new();
    cast.enemies(1, 2);
    let you = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 9.0)));
    let one = cast.add(Character::new(role, 1, Vec3::ZERO).bold(bold));
    (cast, you, one)
}

#[test]
fn fighters_start_then_glare_and_the_meek_fear() {
    let (mut cast, you, one) = meet(Role::Fighter, 0.9);
    assert!(cast.feels(one).is_calm());
    let mut startled: f32 = 0.0;
    for _ in 0..180 {
        cast.step(1.0 / 60.0, &Open);
        startled = startled.max(cast.feels(one).surprised);
    }
    let f = cast.feels(one);
    assert!(startled > 0.5 && f.surprised < 0.1, "{startled} {f:?}");
    assert!(f.angry > 0.5 && f.angry > 2.0 * f.afraid, "{f:?}");
    assert!(cast.feels(you).angry > 0.2, "the player knows it is hunted");
    // Badly hurt, the same one is afraid.
    cast.get_mut(one).health = 0.1;
    cast.step(1.0 / 60.0, &Open);
    let hurt = cast.feels(one);
    assert!(
        hurt.pain > 0.6 && hurt.surprised > 0.25 && hurt.afraid > 2.0 * f.afraid,
        "{hurt:?}"
    );
    for _ in 0..120 {
        cast.step(1.0 / 60.0, &Open);
    }
    let runs = cast.feels(one);
    assert!(runs.afraid > 2.0 * runs.angry, "it flees: {runs:?}");
    cast.get_mut(one).health = 0.0;
    assert_eq!(cast.feels(one), Feels::CALM);

    let (mut cast, _, one) = meet(Role::Bystander, 0.2);
    for _ in 0..180 {
        cast.step(1.0 / 60.0, &Open);
    }
    let f = cast.feels(one);
    assert!(f.afraid > 0.6 && f.angry < 0.2, "{f:?}");
}

#[test]
fn relief_when_the_enemy_falls() {
    let (mut cast, you, one) = meet(Role::Fighter, 0.6);
    for _ in 0..120 {
        cast.step(1.0 / 60.0, &Open);
    }
    cast.get_mut(you).health = 0.0;
    for _ in 0..40 {
        cast.step(1.0 / 60.0, &Open);
    }
    let f = cast.feels(one);
    assert!(f.happy > 0.25 && f.angry < 0.1, "{f:?}");
}
