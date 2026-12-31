//! What people do about the player: nobody answers by the book, and the police only know what
//! somebody told them.

use foreplay_eris::living::{
    World,
    encounter::*,
    land::PlaceKind,
    life::*,
    player::*,
    story::What,
    wounds::{Blow, How},
};
use std::collections::BTreeMap;

fn town(seed: u64) -> (World, Id) {
    let mut w = World::small(seed);
    w.advance(5 * DAY + 10 * HOUR);
    let p = w.join(0, "Robin Vale", 30);
    (w, p)
}

fn awake(w: &World, p: Id) -> Vec<Id> {
    (0..w.beings.len() as Id)
        .filter(|&i| i != p && w.is_person(i) && w.may_be_spoken_to(i))
        .collect()
}

/// Does `what` to everybody who is awake in a few towns, each time in a fresh copy.
fn ask_the_town(what: impl Fn(Id) -> Vec<Do>) -> BTreeMap<Does, usize> {
    let mut n = BTreeMap::new();
    for seed in 1..=3 {
        let (w0, p) = town(seed);
        for o in awake(&w0, p) {
            let mut w = w0.clone();
            w.player_enters(w0.beings[o as usize].at);
            w.take_reactions();
            for d in what(o) {
                w.choose(d);
            }
            let last = w.take_reactions().into_iter().rfind(|r| r.who == o);
            if let Some(r) = last {
                *n.entry(r.does).or_default() += 1;
            }
        }
    }
    n
}

/// Holds up the first till that is open, and gives the clerk.
fn hold_up(w: &mut World, guise: Guise) -> Option<(u32, Id)> {
    let shops: Vec<u32> = (0..w.land.places.len() as u32).collect();
    let shop = shops
        .into_iter()
        .find(|&x| w.staff(x).is_some() && w.firm(x).is_some_and(|f| !f.public))?;
    let clerk = w.staff(shop)?;
    w.player_enters(shop);
    w.wears(guise);
    w.choose(Do::Gun(true));
    let done = w.choose(Do::HoldUp(shop));
    w.choose(Do::Gun(false));
    done.then_some((shop, clerk))
}

#[test]
fn a_town_does_not_answer_with_one_voice() {
    let threat = ask_the_town(|o| vec![Do::Threaten(o)]);
    assert!(threat.len() >= 4, "{threat:?}");
    let all: usize = threat.values().sum();
    assert!(threat.values().all(|&n| n < all * 2 / 3), "{threat:?}");
    // A gun makes fewer people brave.
    let brave = |n: &BTreeMap<Does, usize>| {
        [Does::Warns, Does::Fights]
            .iter()
            .filter_map(|d| n.get(d))
            .sum::<usize>()
    };
    let gun = ask_the_town(|o| vec![Do::Gun(true), Do::Threaten(o)]);
    assert!(brave(&gun) * 4 < brave(&threat), "{gun:?} {threat:?}");
}

#[test]
fn words_can_make_it_worse_or_better() {
    let once = ask_the_town(|o| vec![Do::Insult(o)]);
    let three = ask_the_town(|o| vec![Do::Insult(o); 3]);
    let fights = |n: &BTreeMap<Does, usize>| n.get(&Does::Fights).copied().unwrap_or(0);
    assert!(fights(&three) > fights(&once) + 5, "{once:?} {three:?}");
    let calmed = ask_the_town(|o| vec![Do::Insult(o), Do::Insult(o), Do::Calm(o)]);
    let settled = calmed.get(&Does::Settles).copied().unwrap_or(0);
    let all: usize = calmed.values().sum();
    assert!(settled * 3 > all && settled * 10 < all * 9, "{calmed:?}");
}

#[test]
fn a_robbed_clerk_knows_the_face_and_says_so() {
    let mut knew = 0;
    let mut tried = 0;
    for seed in 1..=12 {
        let (mut w, p) = town(seed);
        let money = w.all_money();
        let Some((shop, clerk)) = hold_up(&mut w, Guise::default()) else {
            continue;
        };
        assert_eq!(w.all_money(), money, "robbed money comes from the till");
        assert!(
            w.firm(shop).unwrap().shut_until > w.now,
            "closed after a robbery"
        );
        w.advance(12 * DAY);
        if !w.beings[clerk as usize].alive || !w.beings[p as usize].alive {
            continue;
        }
        while !w.may_be_spoken_to(clerk) {
            w.advance(HOUR);
        }
        if w.who(p).jailed_until > w.now {
            continue;
        }
        w.player_enters(w.beings[clerk as usize].at);
        w.take_reactions();
        assert!(w.choose(Do::Greet(clerk)));
        let r = w.take_reactions().pop().unwrap();
        tried += 1;
        assert_ne!(r.does, Does::Greets, "{}", r.says);
        knew += usize::from(r.says.contains("held me up"));
    }
    assert!(tried >= 4 && knew * 3 >= tried * 2, "{knew} of {tried}");
}

#[test]
fn nobody_can_blame_a_mask() {
    let mut told_police = 0;
    for seed in 1..=12 {
        let (mut w, p) = town(seed);
        let guise = Guise {
            mask: true,
            clothes: 1,
            ..Guise::default()
        };
        let Some((_, clerk)) = hold_up(&mut w, guise) else {
            continue;
        };
        if w.beings[clerk as usize].alive {
            assert!(
                w.who(clerk).likes(p) >= 0.0,
                "cross with somebody they never saw"
            );
        }
        if let Some(s) = w.sought() {
            told_police += 1;
            assert!(!s.face && s.clothes.is_none_or(|c| c == 1));
        }
        let e = w
            .book
            .events
            .iter()
            .rposition(|e| e.what == What::HeldUp)
            .unwrap() as u32;
        w.advance(DAY);
        let told = (0..w.beings.len() as Id)
            .filter(|&i| w.is_person(i) && i != p)
            .filter(|&i| w.who(i).hearsay.knows(e).is_some_and(|k| k.about == p))
            .count();
        assert_eq!(told, 0, "the town knows who was under the mask");
    }
    assert!(told_police >= 5, "{told_police}");
}

#[test]
fn the_police_look_for_what_they_were_told() {
    // A mask and another jacket, against a bare face.
    let caught = |mask: bool| {
        let mut n = 0;
        for seed in 1..=20 {
            let (mut w, p) = town(seed);
            w.advance(HOUR);
            let guise = Guise {
                mask,
                clothes: 1,
                ..Guise::default()
            };
            if hold_up(&mut w, guise).is_none() || !w.beings[p as usize].alive {
                continue;
            }
            let woods = w.land.in_town(0, PlaceKind::Woods).next().unwrap();
            w.player_enters(woods);
            w.wears(Guise {
                clothes: if mask { 2 } else { 1 },
                ..Guise::default()
            });
            let park = w.land.in_town(0, PlaceKind::Park).next().unwrap();
            w.player_enters(park);
            w.advance(2 * DAY);
            n += usize::from(
                w.book
                    .events
                    .iter()
                    .any(|e| e.what == What::Arrested && e.who == p),
            );
        }
        n
    };
    let (bare, hidden) = (caught(false), caught(true));
    assert!(bare >= 12 && hidden <= 5, "bare {bare}, hidden {hidden}");
}

#[test]
fn an_officer_says_stop_first_and_running_makes_it_worse() {
    let mut seen = 0;
    for seed in 1..=20 {
        let (mut w, p) = town(seed);
        if hold_up(&mut w, Guise::default()).is_none() || !w.beings[p as usize].alive {
            continue;
        }
        for _ in 0..12 * 60 {
            w.advance(MINUTE);
            if w.told_to_stop().is_some() {
                break;
            }
        }
        if w.told_to_stop().is_none() {
            continue;
        }
        seen += 1;
        let before = w.sought().unwrap().days;
        let mut runs = w.clone();
        let far = runs.land.in_town(0, PlaceKind::Woods).next().unwrap();
        runs.player_enters(far);
        assert!(runs.sought().unwrap().days > before);
        assert_eq!(
            runs.sought().unwrap().place,
            far,
            "the officer saw which way"
        );
        assert!(w.choose(Do::GiveUp));
        assert!(w.sought().is_none());
        let jail = (w.who(p).jailed_until - w.now) as f32 / DAY as f32;
        assert!(jail < before, "standing still counts for something");
    }
    assert!(seen >= 8, "{seen}");
}

#[test]
fn whoever_is_followed_notices() {
    let mut did = BTreeMap::<Does, usize>::new();
    let (mut n, mut minded) = (0, 0);
    for seed in 1..=8 {
        let (w0, p) = town(seed);
        for o in awake(&w0, p) {
            let mut w = w0.clone();
            w.player_enters(w0.beings[o as usize].at);
            w.take_reactions();
            // Passing by is nothing. Half a minute right behind them is something.
            w.trails(o, 8.0, 5.0);
            assert!(w.take_reactions().is_empty());
            w.trails(o, 60.0, 600.0);
            assert!(w.take_reactions().is_empty(), "too far to notice");
            w.trails(o, 8.0, 40.0);
            n += 1;
            for r in w.take_reactions() {
                minded += 1;
                *did.entry(r.does).or_default() += 1;
            }
        }
    }
    assert_eq!(n, minded);
    assert!(did.len() >= 3, "{did:?}");
}

#[test]
fn a_taken_car_is_gone_and_looked_for() {
    let mut n = 0;
    for seed in 1..=6 {
        let (mut w, p) = town(seed);
        let owner = awake(&w, p)
            .into_iter()
            .find(|&o| w.who(o).car == Some(w.beings[o as usize].at) && !w.who(o).car_broken);
        let Some(owner) = owner else { continue };
        w.player_enters(w.beings[owner as usize].at);
        assert!(w.choose(Do::TakeCar(owner)));
        n += 1;
        assert_eq!(w.who(owner).car, None);
        assert!(w.who(p).car.is_some());
        let r = w.take_reactions();
        assert!(r.iter().any(|r| r.who == owner && r.cue == Cue::CarTaken));
        if let Some(s) = w.sought() {
            assert_eq!(s.car, Some(owner));
        }
    }
    assert!(n >= 4);
}

#[test]
fn the_same_seed_gives_the_same_answers() {
    let run = || {
        let (mut w, p) = town(4);
        hold_up(&mut w, Guise::default());
        for o in awake(&w, p).into_iter().take(10) {
            w.player_enters(w.beings[o as usize].at);
            w.choose(Do::Greet(o));
            w.choose(Do::Insult(o));
        }
        w.advance(DAY);
        (w.take_reactions(), w.book.events.len())
    };
    assert_eq!(run(), run());
}

/// A game with bodies says who sees the gun, and does the hitting and arresting itself.
#[test]
fn with_bodies_only_who_sees_the_gun_knows_and_the_game_does_the_rest() {
    let (mut shot, mut hit) = (0, 0);
    for seed in 1..=4 {
        let (w0, p) = town(seed);
        for o in awake(&w0, p) {
            let mut w = w0.clone();
            w.stages_player();
            w.sees_gun(o);
            let r = w.take_reactions();
            assert!(!r.is_empty() && r.iter().all(|r| r.who == o && r.cue == Cue::GunOut));
            assert!(w.guise().gun);
            w.player_threatens(o);
            for r in w.take_reactions() {
                shot += usize::from(r.does == Does::Shoots);
                hit += usize::from(r.does == Does::Fights);
            }
            w.puts_gun_away();
            assert!(!w.guise().gun);
            w.advance(6 * HOUR);
            let me = w.who(p);
            assert!(
                me.injuries.is_empty() && me.jailed_until <= w.now,
                "not by data alone"
            );
        }
    }
    assert!(shot > 0, "{shot} wanted to shoot, {hit} to hit");
}

/// Hit in a game with bodies: people are hurt, know who it was, and each decides for themselves.
#[test]
fn whoever_the_player_hits_knows_it_and_does_what_they_are_like() {
    let mut n: BTreeMap<(bool, Does), usize> = BTreeMap::new();
    for seed in 1..=4 {
        let (w0, p) = town(seed);
        for o in awake(&w0, p) {
            for how in [How::Fist, How::Shot] {
                let mut w = w0.clone();
                w.stages_player();
                let hard = if how == How::Shot { 0.4 } else { 0.06 };
                let e = w.player_strikes(o, Blow::new(how, hard)).unwrap();
                assert!(w.beings[o as usize].health < w0.beings[o as usize].health);
                assert!(w.who(o).tie(p).is_some_and(|t| t.foes && t.sore == e));
                let r = w.take_reactions();
                assert!(
                    r.iter()
                        .any(|r| r.who == o && r.cue == Cue::Struck && !r.says.is_empty())
                );
                *n.entry((how == How::Shot, r[0].does)).or_default() += 1;
            }
        }
    }
    println!("{n:?}");
    assert!(n.get(&(false, Does::Fights)).is_some_and(|&k| k > 5));
    assert!(n.get(&(false, Does::Flees)).is_some_and(|&k| k > 5));
    assert!(
        !n.contains_key(&(true, Does::Fights)),
        "fists against a gun"
    );
}

/// The police still look for the player after the town was put away and opened again.
#[test]
fn what_the_street_knows_is_folded_away_with_the_town() {
    let (mut w, p) = town(2);
    let o = awake(&w, p)[0];
    let (plain, land) = (w.clone().fold(), w.land.clone());
    w.stages_player();
    w.player_strikes(o, Blow::new(How::Shot, 0.3));
    w.wears(Guise {
        clothes: 4,
        ..w.guise()
    });
    let (sought, cross) = (w.sought().copied(), w.is_cross(o));
    assert!(sought.is_some_and(|s| s.days > 0.0) && cross);
    let folded = w.fold();
    assert!(folded.len() < plain.len() + 600);
    let w = World::unfold(land, &folded);
    assert_eq!(w.sought().copied(), sought);
    assert!(w.is_cross(o) && w.guise().clothes == 4);
}

/// In a game with bodies the officer says stop, and the game says how it ends: caught, or away.
#[test]
fn with_bodies_the_game_says_how_a_chase_ends() {
    let (mut w, p) = town(2);
    w.stages_player();
    let officer = loop {
        let on = (0..w.beings.len() as Id).find(|&i| i != p && w.is_person(i) && w.on_duty(i));
        match on {
            Some(o) => break o,
            None => w.advance(30 * MINUTE),
        }
    };
    assert!(!w.officer_sees(officer) && !w.officer_catches(officer));
    assert!(w.take_reactions().is_empty(), "nobody is looked for");
    let anybody = awake(&w, p).into_iter().find(|&o| !w.on_duty(o)).unwrap();

    w.sought_for(1.5);
    assert!(!w.officer_sees(anybody), "only the police");
    assert!(w.officer_sees(officer));
    let r = w.take_reactions();
    assert!(r[0].who == officer && r[0].does == Does::Stops && !r[0].says.is_empty());
    assert!(
        w.officer_sees(officer) && w.take_reactions().is_empty(),
        "said once"
    );

    let mut away = w.clone();
    away.player_got_away();
    assert!(away.told_to_stop().is_none() && away.sought().unwrap().days > 3.0);
    let last = away.book.events[away.book.events.len() - 1];
    assert!(last.what == What::Ran && last.who == p);

    let was = w.who(p).record;
    assert!(w.officer_catches(officer) && w.sought().is_none());
    assert_eq!(w.who(p).record, was + 1);
    assert!(
        w.who(p).jailed_until <= w.now,
        "how long is for the game to say"
    );
    assert!(!w.officer_sees(officer) && !w.officer_catches(officer));
}

/// A thief who already sits in the cell keeps no officer from their round.
#[test]
fn officers_walk_their_round() {
    let mut most = 0.0f32;
    for seed in 1..=4 {
        let mut w = World::small(seed);
        w.advance(5 * DAY);
        let (mut on, mut at_the_station) = (0, 0);
        for _ in 0..(8 * 24 * 4) {
            w.advance(15 * MINUTE);
            for o in 0..w.beings.len() as Id {
                if w.is_person(o) && w.on_duty(o) {
                    let b = &w.beings[o as usize];
                    on += 1;
                    at_the_station +=
                        usize::from(b.trip.is_none() && w.kind(b.at) == PlaceKind::Police);
                }
            }
        }
        let share = at_the_station as f32 / on.max(1) as f32;
        println!(
            "town {seed}: {on} looks, {:.0} % at the station",
            100.0 * share
        );
        most = most.max(share);
    }
    assert!(most < 0.6, "somebody sits at the station all day");
}
