//! Walks through towns like a detective: looks at every sign of a wrong, asks
//! the neighbors what happened, goes where they send it, and believes whom most of them name.
//!
//! `detective [TOWNS] [QUESTIONS]`
use foreplay_eris::clues::{self, Answer};
use foreplay_eris::living::{World, life::*};
use std::collections::{BTreeMap, BTreeSet};

fn main() {
    let number = |i: usize, or: u64| {
        let given = std::env::args().nth(i);
        given.and_then(|a| a.parse().ok()).unwrap_or(or)
    };
    let (towns, most) = (number(1, 12), number(2, 10) as usize);
    let mut counts: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let (mut shown, mut known) = (0, 0);
    for seed in 1..=towns {
        let mut w = World::small(seed);
        w.advance(60 * DAY);
        for _ in 0..10 {
            w.advance(5 * DAY);
            for c in clues::all(&w) {
                let e = w.book.events[c.event as usize];
                let Some((guilty, worth)) = e.what.judged(e.who, e.other) else {
                    continue;
                };
                if worth >= 0.0 || w.now - e.when > 5 * DAY {
                    continue;
                }
                // Those who live nearest are asked first.
                let spot = w.land.places[c.place as usize].pos;
                let far = |i: Id| {
                    let home = w.who(i).home.unwrap_or(w.beings[i as usize].at);
                    w.land.places[home as usize].pos.distance(spot)
                };
                let mut near: Vec<Id> = (0..w.beings.len() as Id)
                    .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
                    .collect();
                near.sort_by(|&a, &b| far(a).total_cmp(&far(b)).then(a.cmp(&b)));
                let anybody = near.iter().any(|&p| {
                    !matches!(
                        clues::ask(&w, p, None, c.event),
                        Answer::Nothing | Answer::Denies
                    )
                });
                known += u32::from(anybody);
                let mut names: BTreeMap<Id, u32> = BTreeMap::new();
                let mut lines = Vec::new();
                let mut asked: BTreeSet<Id> = BTreeSet::new();
                let mut next: Vec<Id> = Vec::new();
                let mut doors = near.into_iter();
                while asked.len() < most {
                    let Some(p) = next.pop().or_else(|| doors.next()) else {
                        break;
                    };
                    if !w.beings[p as usize].alive || !asked.insert(p) {
                        continue;
                    }
                    let a = clues::ask(&w, p, None, c.event);
                    match a {
                        Answer::Saw { about } => *names.entry(about).or_default() += 2,
                        Answer::Heard { about, by } => {
                            *names.entry(about).or_default() += 1;
                            next.push(by);
                        }
                        Answer::Part => *names.entry(guilty).or_default() += 3,
                        Answer::Nothing => next.extend(clues::lead(&w, p, c.place)),
                        Answer::Denies => {}
                    }
                    lines.push(format!("   {}: {}", w.name(p), clues::tell(&w, a, c.event)));
                }
                let believed = names.iter().max_by_key(|n| n.1).map(|n| *n.0);
                let row = counts.entry(format!("{:?}", c.sign)).or_default();
                row[0] += 1;
                row[match believed {
                    Some(b) if b == guilty => 1,
                    Some(_) => 2,
                    None => 3,
                }] += 1;
                if names.len() > 1 && shown < 3 {
                    shown += 1;
                    let place = &w.land.places[c.place as usize].name;
                    println!("{place}. {}", clues::look(&c));
                    println!("{}", lines.join("\n"));
                    println!("   (What happened: {}.)\n", w.say(c.event));
                }
            }
        }
    }
    println!("Somebody in town knew about {known} of them.");
    println!("sign: seen, right person, wrong person, nobody knew");
    for (sign, n) in counts {
        println!("{sign}: {}, {}, {}, {}", n[0], n[1], n[2], n[3]);
    }
}
