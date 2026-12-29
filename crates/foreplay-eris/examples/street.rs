//! What the people in the street do about the player, measured over many towns.
use foreplay_eris::living::{
    World, encounter::*, land::PlaceKind, life::*, player::*, story::What,
};

fn town(seed: u64) -> (World, Id) {
    let mut w = World::small(seed);
    w.advance(5 * DAY + 10 * HOUR);
    let p = w.join(0, "Robin Vale", 30);
    (w, p)
}
fn grown(w: &World, p: Id) -> Vec<Id> {
    (0..w.beings.len() as Id)
        .filter(|&i| i != p && w.is_person(i) && w.beings[i as usize].alive)
        .collect()
}

/// Follows everybody for a week: where they sleep, whether they work, how alike two days are.
fn lives() {
    let (mut own_bed, mut nights, mut jobs, mut shifts, mut people, mut why) = (0, 0, 0, 0, 0, 0);
    let mut acts = 0;
    for seed in 1..=10 {
        let (mut w, p) = town(seed);
        let all = grown(&w, p);
        people += all.len();
        jobs += all.iter().filter(|&&i| w.who(i).job.is_some()).count();
        let mut worked = vec![false; w.beings.len()];
        for h in 0..7 * 24 {
            w.advance(HOUR);
            for &i in &all {
                let b = &w.beings[i as usize];
                if !b.alive {
                    continue;
                }
                acts += 1;
                why += usize::from(!w.thinking(i).is_empty());
                if matches!(b.act, Act::Work | Act::Patrol) {
                    worked[i as usize] = true
                }
                if h % 24 == 17 && b.act == Act::Sleep {
                    nights += 1;
                    own_bed += usize::from(w.who(i).home == Some(b.at));
                }
            }
        }
        shifts += all.iter().filter(|&&i| worked[i as usize]).count();
    }
    println!(
        "lives: {people} people, asleep at 3 am in their own home {:.0}%, with a job {jobs}, seen at work in the week {shifts}, can say why {:.0}%",
        100.0 * own_bed as f32 / nights as f32,
        100.0 * why as f32 / acts as f32
    );
}

/// The player robs somebody and comes back later.
fn memory() {
    for days in [1u32, 7, 30, 90] {
        let (mut n, mut minds, mut knows, mut told, mut arrested) = (0, 0, 0, 0, 0);
        for seed in 1..=40 {
            let (mut w, p) = town(seed);
            let Some(place) = w
                .land
                .in_town(0, PlaceKind::Bar)
                .chain(w.land.in_town(0, PlaceKind::Diner))
                .chain(w.land.in_town(0, PlaceKind::Park))
                .find(|&x| {
                    (1..=5).contains(
                        &w.land.places[x as usize]
                            .here
                            .iter()
                            .filter(|&&i| w.is_person(i))
                            .count(),
                    )
                })
            else {
                continue;
            };
            w.player_enters(place);
            let Some(d) = w
                .choices()
                .into_iter()
                .find(|d| matches!(d, Do::Act(Act::Mug, _)))
            else {
                continue;
            };
            w.choose(d);
            w.advance(20 * MINUTE);
            let Some(e) = w.book.events.iter().rposition(|e| {
                matches!(e.what, What::Mugged | What::FoughtOffMugger)
                    && (e.who == p || e.other == Some(p))
            }) else {
                continue;
            };
            let ev = w.book.events[e];
            let v = if ev.who == p {
                ev.other.unwrap()
            } else {
                ev.who
            };
            w.advance(days * DAY);
            if !w.beings[v as usize].alive {
                continue;
            }
            n += 1;
            minds += usize::from(w.who(v).likes(p) < -0.1);
            let k = grown(&w, p)
                .into_iter()
                .filter(|&i| {
                    i != v
                        && w.who(i)
                            .hearsay
                            .knows(e as u32)
                            .is_some_and(|x| x.about == p)
                })
                .count();
            knows += k;
            told += usize::from(w.cases.iter().any(|c| c.who == p));
            arrested += usize::from(
                w.book
                    .events
                    .iter()
                    .any(|e| e.what == What::Arrested && e.who == p),
            );
        }
        println!(
            "robbed, {days} days later: {n} cases, victim still holds it against the player {minds}, others who know it was the player {:.1} each, police told {told}, player arrested {arrested}",
            knows as f32 / n.max(1) as f32
        );
    }
}

/// The player walks behind one person all day. Does that person ever do anything about it?
fn followed() {
    let (mut tries, mut same) = (0, 0);
    for seed in 1..=20 {
        let day = |follow: bool| {
            let (mut w, p) = town(seed);
            let who = *grown(&w, p)
                .iter()
                .find(|&&i| w.who(i).job.is_some())
                .unwrap();
            let mut seen = 0;
            for _ in 0..16 * 12 {
                if follow {
                    let at = w.beings[who as usize].at;
                    w.player_enters(at);
                }
                w.advance(5 * MINUTE);
                seen += 1;
            }
            let told = w
                .take_reactions()
                .iter()
                .filter(|r| r.cue == Cue::Followed)
                .map(|r| format!("{:?}", r.does))
                .collect::<Vec<_>>();
            (seen, told)
        };
        tries += 1;
        let (yes, no) = (day(true).1, day(false).1);
        println!("  {yes:?} {no:?}");
        same += usize::from(yes.is_empty());
    }
    println!("followed all day: {tries} people, {same} did nothing at all about it");
}

/// What can the player say or do to a stranger in the street?
fn verbs() {
    let mut kinds = std::collections::BTreeSet::new();
    for seed in 1..=10 {
        let (mut w, _) = town(seed);
        for place in 0..w.land.places.len() as u32 {
            w.player_enters(place);
            for d in w.choices() {
                let s = format!("{d:?}");
                let head = if s.starts_with("Act") {
                    s.split(',').next()
                } else {
                    s.split('(').next()
                };
                kinds.insert(head.unwrap().to_string());
            }
        }
    }
    println!(
        "what the player can do: {}",
        kinds
            .into_iter()
            .filter(|k| !k.starts_with("Go"))
            .collect::<Vec<_>>()
            .join("; ")
    );
}

/// What happens in a month when the player does nothing.
fn alone() {
    let mut n = std::collections::BTreeMap::<String, usize>::new();
    for seed in 1..=10 {
        let mut w = World::small(seed);
        w.advance(30 * DAY);
        for e in &w.book.events {
            *n.entry(format!("{:?}", e.what)).or_default() += 1;
        }
    }
    let pick = [
        "Mugged",
        "FoughtOffMugger",
        "Stole",
        "Burgled",
        "Fought",
        "Arrested",
        "Crashed",
        "ToldWrong",
        "Friends",
        "FellInLove",
        "Married",
        "Mauled",
    ];
    println!(
        "a month without the player, per town: {}",
        pick.iter()
            .map(|k| format!("{k} {:.1}", *n.get(*k).unwrap_or(&0) as f32 / 10.0))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

/// How a whole town answers the same thing.
fn street() {
    type Try = (&'static str, fn(Id, u32) -> Vec<Do>);
    let tries: [Try; 9] = [
        ("greeted", |o, _| vec![Do::Greet(o)]),
        ("insulted once", |o, _| vec![Do::Insult(o)]),
        ("insulted three times", |o, _| {
            vec![Do::Insult(o), Do::Insult(o), Do::Insult(o)]
        }),
        ("insulted twice, then calmed", |o, _| {
            vec![Do::Insult(o), Do::Insult(o), Do::Calm(o)]
        }),
        ("threatened", |o, _| vec![Do::Threaten(o)]),
        ("threatened with a gun", |o, _| {
            vec![Do::Gun(true), Do::Threaten(o)]
        }),
        ("sees a gun", |_, _| vec![Do::Gun(true)]),
        ("till, no gun", |_, p| vec![Do::HoldUp(p)]),
        ("till, with a gun", |_, p| {
            vec![Do::Gun(true), Do::HoldUp(p)]
        }),
    ];
    for (what, does) in tries {
        let mut n = std::collections::BTreeMap::<String, usize>::new();
        let (mut all, mut line) = (0, std::collections::BTreeSet::new());
        for seed in 1..=12 {
            let (w0, p) = town(seed);
            for o in grown(&w0, p) {
                if !w0.may_be_spoken_to(o) {
                    continue;
                }
                let at = w0.beings[o as usize].at;
                let till = what.starts_with("till");
                if till && w0.staff(at) != Some(o) {
                    continue;
                }
                let mut w = w0.clone();
                w.player_enters(at);
                w.take_reactions();
                for d in does(o, at) {
                    if w.choices().contains(&d) {
                        w.choose(d);
                    }
                }
                let got = w.take_reactions();
                let Some(r) = got.iter().rev().find(|r| r.who == o) else {
                    continue;
                };
                all += 1;
                *n.entry(format!("{:?}", r.does)).or_default() += 1;
                line.insert(r.says.clone());
            }
        }
        let share = n
            .iter()
            .map(|(k, v)| format!("{k} {:.0}%", 100.0 * *v as f32 / all.max(1) as f32))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "{what}: {all} people, {} different answers: {share}",
            line.len()
        );
    }
}

/// Robs a till and then does one of five things. How often do the police get them within two days?
fn police() {
    let ways = [
        "stays there",
        "goes to the park",
        "goes to the park in another jacket, face bare",
        "wore a mask, changes the jacket",
        "wore a mask, keeps the jacket",
    ];
    for (k, way) in ways.iter().enumerate() {
        let (mut n, mut caught, mut passed, mut cold) = (0, 0, 0, 0);
        for seed in 1..=60 {
            let (mut w, p) = town(seed);
            w.advance(HOUR);
            let Some(shop) = (0..w.land.places.len() as u32).find(|&x| {
                w.staff(x).is_some()
                    && w.firm(x).is_some_and(|f| !f.public)
                    && w.kind(x) != PlaceKind::Office
            }) else {
                continue;
            };
            w.player_enters(shop);
            w.wears(Guise {
                mask: k >= 3,
                clothes: 1,
                gun: false,
                car: None,
            });
            w.choose(Do::Gun(true));
            if !w.choose(Do::HoldUp(shop)) {
                continue;
            }
            if !w.beings[p as usize].alive {
                continue;
            }
            w.choose(Do::Gun(false));
            n += 1;
            if k > 0 {
                let woods = w.land.in_town(0, PlaceKind::Woods).next().unwrap();
                w.player_enters(woods);
            }
            w.wears(Guise {
                mask: false,
                clothes: if k == 2 || k == 3 { 2 } else { 1 },
                gun: false,
                car: None,
            });
            if k > 0 {
                let park = w.land.in_town(0, PlaceKind::Park).next().unwrap();
                w.player_enters(park);
            }
            w.wears(Guise {
                mask: false,
                clothes: if k == 2 || k == 3 { 2 } else { 1 },
                gun: false,
                car: None,
            });
            for _ in 0..2 * 48 {
                w.advance(30 * MINUTE);
                passed += w
                    .take_reactions()
                    .iter()
                    .filter(|r| r.does == Does::PassesBy)
                    .count();
            }
            caught += usize::from(
                w.book
                    .events
                    .iter()
                    .any(|e| e.what == What::Arrested && e.who == p),
            );
            cold += usize::from(w.sought().is_none());
        }
        println!(
            "robbed a till and {way}: {n} times, caught {caught}, an officer walked past {passed} times, nobody looking any more {cold}"
        );
    }
}

/// One day of a bad guest, in words.
fn talk() {
    let (mut w, p) = town(3);
    let say = |w: &mut World| {
        for r in w.take_reactions() {
            println!("  {} {:?}: \"{}\"", w.name(r.who), r.does, r.says);
        }
    };
    let people = grown(&w, p);
    for o in people.iter().copied().take(14) {
        if !w.may_be_spoken_to(o) {
            continue;
        }
        w.player_enters(w.beings[o as usize].at);
        w.take_reactions();
        println!("{} is {}", w.name(o), w.thinking(o));
        w.choose(Do::Greet(o));
        say(&mut w);
    }
    let shop = (0..w.land.places.len() as u32)
        .find(|&x| w.staff(x).is_some() && w.firm(x).is_some_and(|f| !f.public));
    if let Some(shop) = shop {
        println!("The player holds up {}.", w.land.places[shop as usize].name);
        w.player_enters(shop);
        w.choose(Do::Gun(true));
        w.choose(Do::HoldUp(shop));
        w.choose(Do::Gun(false));
        say(&mut w);
    }
    let park = w.land.in_town(0, PlaceKind::Park).next().unwrap();
    w.player_enters(park);
    for _ in 0..10 * 60 {
        w.advance(MINUTE);
        say(&mut w);
        if w.told_to_stop().is_some() {
            w.choose(Do::GiveUp);
            break;
        }
    }
    for _ in 0..20 * 6 {
        w.advance(4 * HOUR);
        // Somebody brings the player something to eat.
        w.beings[p as usize].hunger = 0.0;
    }
    println!("Twenty days later:");
    for o in people {
        if w.may_be_spoken_to(o) {
            w.player_enters(w.beings[o as usize].at);
            w.take_reactions();
            w.choose(Do::Greet(o));
            say(&mut w);
        }
    }
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_default();
    let on = |s: &str| which.is_empty() || which == s;
    if on("lives") {
        lives();
    }
    if on("memory") {
        memory();
    }
    if on("followed") {
        followed();
    }
    if on("verbs") {
        verbs();
    }
    if on("alone") {
        alone();
    }
    if on("street") {
        street();
    }
    if which == "talk" {
        talk();
    }
    if on("police") {
        police();
    }
}
