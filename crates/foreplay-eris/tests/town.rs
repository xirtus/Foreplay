//! What must stay true of any town, whatever happens in it.

use bevy_math::Vec2;
use foreplay_ai::living_routines::Chronotype;
use foreplay_eris::living::{World, land::PlaceKind, life::*, story::What};

fn people(w: &World) -> impl Iterator<Item = Id> + '_ {
    (0..w.beings.len() as Id).filter(|&i| w.is_person(i))
}

#[test]
fn the_same_seed_lives_the_same_life() {
    let run = |step: Time| {
        let mut w = World::small(11);
        for _ in 0..20 * DAY / step {
            w.advance(step);
        }
        w.tell()
    };
    let whole = run(DAY);
    assert!(whole.len() > 100);
    // However the time is cut up.
    assert_eq!(whole, run(20 * MINUTE));
}

#[test]
fn money_only_changes_hands() {
    let mut w = World::small(3);
    let all = w.all_money();
    for _ in 0..60 {
        w.advance(DAY);
        assert_eq!(w.all_money(), all);
        assert!(w.folk.iter().all(|p| p.money >= 0));
        assert!(w.firms.iter().all(|f| f.cash >= 0));
    }
}

#[test]
fn a_season_passes_and_the_town_is_still_a_town() {
    for seed in [1, 2, 7] {
        let mut w = World::small(seed);
        let start = w.folk.len();
        w.advance(120 * DAY);
        let alive: Vec<Id> = people(&w).filter(|&i| w.beings[i as usize].alive).collect();
        assert!(
            alive.len() * 10 > start * 8,
            "seed {seed}: {} of {start} left",
            alive.len()
        );
        let grown = alive.iter().filter(|&&i| !w.who(i).pension).count();
        let work = alive.iter().filter(|&&i| w.who(i).job.is_some()).count();
        assert!(
            work * 10 > grown * 6 && work < grown,
            "seed {seed}: {work} of {grown} work"
        );
        for s in [
            Species::Deer,
            Species::Rabbit,
            Species::Coyote,
            Species::Crow,
        ] {
            assert!(
                (0..w.beings.len())
                    .any(|i| w.beings[i].alive && w.beings[i].soul == Soul::Animal(s)),
                "seed {seed}: no {s:?} left"
            );
        }
        let count = |k: What| w.book.events.iter().filter(|e| e.what == k).count();
        for k in [
            What::Hired,
            What::RefusedFull,
            What::Fired,
            What::Fought,
            What::Arrested,
            What::Lent,
            What::Friends,
            What::Killed,
            What::CrashedAlone,
            What::Drunk,
        ] {
            assert!(count(k) > 0, "seed {seed}: never {k:?}");
        }
    }
}

#[test]
fn every_cause_comes_before_what_it_caused() {
    let mut w = World::small(5);
    w.advance(60 * DAY);
    for (i, e) in w.book.events.iter().enumerate().skip(1) {
        assert!((e.cause as usize) < i && w.book.events[e.cause as usize].when <= e.when);
    }
    let stories = w.book.stories(5);
    assert_eq!(stories.len(), 5);
    assert!(stories.iter().all(|s| s.len() >= 3));
}

#[test]
fn nobody_starves_in_a_cell() {
    let mut w = World::small(3);
    for _ in 0..60 * 4 {
        w.advance(6 * HOUR);
        for i in people(&w) {
            let b = &w.beings[i as usize];
            if b.alive && b.act == Act::Jail && b.trip.is_none() {
                assert!(b.hunger < 1.2, "{} is starving in jail", b.name);
            }
        }
    }
}

#[test]
fn the_water_is_shared_by_day_and_night_animals() {
    let mut w = World::small(9);
    // Drinks by night and by day, for night animals and day animals.
    let mut seen = [[0u32; 2]; 2];
    for _ in 0..30 * 24 * 4 {
        w.advance(15 * MINUTE);
        for b in w
            .beings
            .iter()
            .filter(|b| b.alive && b.act == Act::Drink && b.trip.is_none())
        {
            let Soul::Animal(s) = b.soul else { continue };
            let k = match s.nature().hours {
                Chronotype::Nocturnal => 0,
                Chronotype::Diurnal => 1,
                _ => continue,
            };
            seen[k][usize::from(dark(w.now) < 0.5)] += 1;
        }
    }
    assert!(
        seen[0][0] > seen[0][1] * 2,
        "night animals drink at night: {seen:?}"
    );
    assert!(
        seen[1][1] > seen[1][0] * 2,
        "day animals drink by day: {seen:?}"
    );
}

/// Middle of town.
fn centre(w: &World) -> Vec2 {
    let p = w.land.in_town(0, PlaceKind::Bar).next().unwrap();
    w.land.places[p as usize].pos
}

#[test]
fn a_watched_car_gets_where_it_was_going() {
    let mut w = World::small(7);
    w.rules.mishaps = 0.0;
    let spot = centre(&w);
    w.watch(Some((spot, 700.0)));
    let (mut met, mut last) = (0, std::collections::BTreeMap::<Id, Vec2>::new());
    w.advance(5 * HOUR);
    for _ in 0..4 * 3600 {
        w.advance(1);
        let mut now = std::collections::BTreeMap::new();
        for c in &w.street.cars {
            let p = w.position(c.id);
            if let Some(q) = last.get(&c.id) {
                assert!(p.distance(*q) < 32.0, "a car jumped {} m", p.distance(*q));
                met += 1;
            }
            now.insert(c.id, p);
        }
        last = now;
    }
    assert!(met > 200, "{met}");
    // Looking away hands the drives back, and they all end.
    let on_the_way: Vec<Id> = w.street.cars.iter().map(|c| c.id).collect();
    w.watch(None);
    assert!(w.street.cars.is_empty());
    w.advance(HOUR);
    for id in on_the_way {
        assert!(w.beings[id as usize].trip.as_ref().is_none_or(|t| !t.held));
    }
}

#[test]
fn watching_does_not_make_people_miss_work() {
    let missed = |watch: bool| {
        let mut w = World::small(4);
        if watch {
            let spot = centre(&w);
            w.watch(Some((spot, 600.0)));
        }
        w.advance(6 * DAY);
        w.book
            .events
            .iter()
            .filter(|e| e.what == What::MissedWork)
            .count()
    };
    let (with, without) = (missed(true), missed(false));
    assert!(
        with <= without + 8,
        "{with} missed when watched, {without} when not"
    );
}

#[test]
fn a_blocked_road_is_not_a_queue_for_ever() {
    let mut w = World::small(7);
    w.rules.mishaps = 0.0;
    let spot = centre(&w);
    w.watch(Some((spot, 700.0)));
    w.advance(7 * HOUR + 20 * MINUTE);
    // Steps out in front of the first car that has a way to go.
    let mut went = false;
    let mut honked = false;
    for second in 0..3 * 3600 {
        w.advance(1);
        // That car turned off before it got there: try another one.
        if second % 180 == 0 && !w.street.cars.iter().any(|c| c.speed < 0.5) {
            w.street.player = None;
        }
        if w.street.player.is_none()
            && let Some(c) = w.street.cars.iter().find(|c| c.speed > 6.0)
            && let Some((p, h)) = w.street.place_of(c.id, &w.land)
        {
            w.street.player = Some(p + h * 45.0);
        }
        honked |= w.street.cars.iter().any(|c| c.horn);
        went |= w.book.events.iter().any(|e| e.what == What::WentRound);
        if went {
            break;
        }
    }
    assert!(honked, "nobody honked");
    assert!(went, "nobody went round");
}

#[test]
fn careless_drivers_crash_by_themselves() {
    // A game day of one hour, so that journeys take a fitting part of it.
    let crashes = |mishaps: f32| {
        let mut w = World::county(7, 1, 240);
        w.rules.pace = 24.0;
        w.rules.mishaps = mishaps;
        let spot = centre(&w);
        w.watch(Some((spot, 1500.0)));
        w.advance(3 * DAY);
        w.book
            .events
            .iter()
            .filter(|e| e.what == What::Crashed)
            .count()
    };
    let (careful, careless) = (crashes(0.0), crashes(20.0));
    assert!(
        careless > careful + 6,
        "{careful} careful, {careless} careless"
    );
}

#[test]
fn a_county_is_cheap() {
    let mut w = World::county(1, 12, 60);
    let beings = w.beings.len();
    assert!(beings > 2000);
    w.advance(DAY);
    // A being thinks about twice an hour, not every frame.
    assert!(
        w.tally.decisions < beings as u64 * 40,
        "{} decisions for {beings}",
        w.tally.decisions
    );
}

#[test]
fn everybody_drives_for_a_reason() {
    use foreplay_eris::living::driving::Reason;
    let (mut hated, mut late) = (Vec::new(), Vec::new());
    for seed in 1..7 {
        let mut w = World::county(seed, 1, 60);
        for _ in 0..60 * 200 {
            w.advance(7 * MINUTE + 12);
            for i in people(&w).collect::<Vec<_>>() {
                if w.beings[i as usize]
                    .trip
                    .as_ref()
                    .is_some_and(|t| t.mode == Mode::Drive)
                {
                    let (r, d) = (w.driving_reasons(i), w.driver(i));
                    if r.first() == Some(&Reason::HatesTheJob) {
                        hated.push(d.haste);
                    } else if r.first() == Some(&Reason::Late) {
                        late.push(d.haste);
                    }
                }
            }
        }
    }
    // Rare, and rarer where there is work: a few times a year in all of these.
    let staged: usize = (1..25)
        .map(|seed| {
            let mut w = World::county(seed, 1, 60);
            w.advance(60 * DAY);
            let staged = w.book.events.iter().filter(|e| e.what == What::Staged);
            staged.count()
        })
        .sum();
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    println!(
        "{} hate it at {:.2}, {} late at {:.2}, {staged} staged",
        hated.len(),
        mean(&hated),
        late.len(),
        mean(&late)
    );
    assert!(hated.len() > 5 && late.len() > 5);
    assert!(mean(&late) > mean(&hated) + 0.15);
    assert!(staged > 0 && staged < 60);
}

#[test]
fn a_staged_crash_happens_in_plain_sight() {
    // Everybody is broke and would do it. Somebody gets hit, and is paid.
    let paid = (1..6).any(|seed| {
        let mut w = World::county(seed, 1, 90);
        w.rules.pace = 24.0;
        w.watch(Some((bevy_math::Vec2::ZERO, 1.0e5)));
        for step in 0..60_000 {
            if step % 600 == 0 {
                for p in &mut w.folk {
                    (p.nature.honest, p.nature.kind, p.nature.bold) = (0.1, 0.2, 0.7);
                    (p.staged, p.car_broken) = (0, false);
                    p.money = p.money.min(3_000);
                }
            }
            w.frame(10.0);
        }
        let count = |k| w.book.events.iter().filter(|e| e.what == k).count();
        println!(
            "{} crashes, {} of them staged",
            count(What::Crashed),
            count(What::Staged)
        );
        count(What::Staged) > 0
    });
    assert!(paid);
}

#[test]
fn a_wreck_brings_the_next_crash() {
    let piled = (1..6).any(|seed| {
        let mut w = World::county(seed, 1, 120);
        w.rules.pace = 24.0;
        w.rules.mishaps = 12.0;
        w.watch(Some((bevy_math::Vec2::ZERO, 1.0e5)));
        for _ in 0..40_000 {
            w.frame(10.0);
        }
        let crash = |k| matches!(k, What::Crashed | What::CrashedAlone);
        let all = w.book.events.iter().filter(|e| crash(e.what)).count();
        let chained = w
            .book
            .events
            .iter()
            .filter(|e| crash(e.what) && crash(w.book.events[e.cause as usize].what))
            .count();
        println!("{all} crashes, {chained} because of a wreck");
        chained > 0
    });
    assert!(piled);
}
