//! Who wears makeup, and that it agrees with what real people say.

use foreplay_eris::living::makeup::{For, LOOKS};
use foreplay_eris::living::{World, life::*};
use std::collections::BTreeMap;

fn towns(seeds: std::ops::Range<u64>, homes: usize) -> impl Iterator<Item = World> {
    seeds.map(move |s| {
        let mut w = World::county(s, 1, homes);
        w.advance(3 * DAY);
        w
    })
}

fn people(w: &World) -> Vec<Id> {
    (0..w.beings.len() as Id)
        .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
        .collect()
}

#[test]
fn women_wear_it_as_often_as_they_say() {
    // By age: women, those who had it on at some time in three weeks, days with it on.
    let mut by_age = [[0.0_f32; 3]; 4];
    let (mut out, mut looks): (BTreeMap<&str, [u32; 2]>, BTreeMap<&str, u32>) = Default::default();
    let mut why = BTreeMap::<String, u32>::new();
    let days = 21;
    for mut w in towns(0..6, 150) {
        let mut ever = BTreeMap::<Id, (u32, u32)>::new();
        for day in 0..days {
            for _ in 0..24 {
                w.advance(HOUR);
                for id in people(&w) {
                    let act = w.beings[id as usize].act;
                    let m = w.made_up(id, false);
                    if let Some(m) = m {
                        assert!(
                            (0.5..1.4).contains(&m.strength) && (0.0..=1.0).contains(&m.worn),
                            "{m:?}"
                        );
                        assert!(!w.made_up_for(&m).is_empty());
                        assert_ne!(act, Act::Sleep);
                        assert!(LOOKS.contains(&m.style), "{}", m.style);
                        let e = ever.entry(id).or_insert((u32::MAX, 0));
                        if e.0 != day {
                            *e = (day, e.1 + 1);
                            *looks.entry(m.style).or_default() += 1;
                            let k = format!("{:?}", m.why);
                            *why.entry(k.split('(').next().unwrap_or("").to_string())
                                .or_default() += 1;
                        }
                    }
                    let k = match act {
                        Act::Date(_) => "date",
                        Act::Party(_) => "party",
                        Act::Bar if dark(w.now) > 0.3 => "bar",
                        _ => continue,
                    };
                    let o = out.entry(k).or_default();
                    o[0] += 1;
                    o[1] += u32::from(m.is_some());
                }
            }
        }
        for id in people(&w) {
            let a = match w.who(id).age {
                0..=29 => 0,
                30..=44 => 1,
                45..=64 => 2,
                _ => 3,
            };
            let n = ever.get(&id).map_or(0, |e| e.1);
            by_age[a][0] += 1.0;
            by_age[a][1] += f32::from(n > 0);
            by_age[a][2] += n as f32 / days as f32;
        }
    }
    println!("{out:?}\n{looks:?}\n{why:?}");
    let (mut all, mut wears, mut on) = (0.0, 0.0, 0.0);
    for ([n, ever, d], never) in by_age.into_iter().zip([0.16, 0.22, 0.36, 0.26]) {
        // Few towns have anybody over 65 when they begin.
        if n < 50.0 {
            continue;
        }
        println!(
            "{n} women, ever {:.2} (at most {:.2}), a day {:.2}",
            ever / n,
            1.0 - never,
            d / n
        );
        // Nobody who never wears it does, but some who do had no reason in three weeks.
        assert!(ever / n < 1.0 - never + 0.06, "{never}");
        assert!(ever / n > (1.0 - never) * 0.5, "{never}");
        (all, wears, on) = (all + n, wears + ever, on + d);
    }
    assert!(all > 1000.0, "{all}");
    assert!((0.45..0.80).contains(&(wears / all)), "{}", wears / all);
    assert!((0.22..0.48).contains(&(on / all)), "on a day: {}", on / all);
    for (k, [n, yes]) in &out {
        let s = *yes as f32 / *n as f32;
        assert!(*n < 40 || (0.45..0.80).contains(&s), "{k} {s}");
    }
    assert!(looks.len() >= 12, "{looks:?}");
    assert!(
        looks["Goth"] * 12 < looks.values().sum::<u32>(),
        "{looks:?}"
    );
}

#[test]
fn hardly_any_man_wears_it() {
    let (mut men, mut ever) = (0, 0);
    for mut w in towns(20..32, 260) {
        let mut yes = std::collections::BTreeSet::new();
        for _ in 0..10 * 24 {
            w.advance(HOUR);
            yes.extend(
                people(&w)
                    .into_iter()
                    .filter(|&i| w.made_up(i, true).is_some()),
            );
        }
        men += people(&w).len();
        ever += yes.len();
    }
    println!("{ever} of {men} men");
    assert!(men > 4000, "{men}");
    assert!(ever > 0 && ever * 100 <= men, "{ever} of {men}");
}

#[test]
fn it_is_for_adults_and_only_looks() {
    let (mut a, mut b) = (World::small(5), World::small(5));
    for _ in 0..20 * 24 {
        a.advance(HOUR);
        b.advance(HOUR);
        for id in 0..b.beings.len() as Id {
            let m = b.made_up(id, false);
            assert_eq!(m, b.made_up(id, false));
            if !b.is_person(id) || !b.beings[id as usize].alive {
                assert_eq!(m, None);
            }
            if let Some(For::Date(x)) = m.map(|m| m.why) {
                assert_ne!(x, id);
            }
        }
    }
    let id = people(&b)
        .into_iter()
        .find(|&i| b.made_up(i, false).is_some());
    if let Some(id) = id {
        b.who_mut(id).age = 17;
        assert_eq!(b.made_up(id, false), None);
        b.who_mut(id).age = a.who(id).age;
    }
    assert_eq!(a.book.events.len(), b.book.events.len());
    for id in people(&a) {
        assert!(a.pack(id) == b.pack(id));
    }
}
