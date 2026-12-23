//! Runs a town and tells what happened.
//!
//! `eris [--days 30] [--seed 7] [--towns 1] [--homes 42] [--log] [--stories 6] [--who NAME] [--quiet]`

use foreplay_eris::living::{World, life::*};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let number = |name: &str, or: u64| value(name).and_then(|v| v.parse().ok()).unwrap_or(or);
    let flag = |name: &str| args.iter().any(|a| a == name);
    let days = number("--days", 30) as u32;
    let mut w = World::county(
        number("--seed", 7),
        number("--towns", 1) as usize,
        number("--homes", 42) as usize,
    );
    let people = w.folk.len();
    println!("{} people and {} animals.", people, w.beings.len() - people);
    let t = Instant::now();
    for d in 0..days {
        w.advance(DAY);
        if flag("--table") {
            let alive = |s: Species| {
                (0..w.land.towns.len() as u16)
                    .map(|t| w.count(t, s))
                    .sum::<usize>()
            };
            let folk: Vec<_> = w
                .beings
                .iter()
                .filter_map(|b| {
                    if let (Soul::Person(i), true) = (b.soul, b.alive) {
                        Some(&w.folk[i as usize])
                    } else {
                        None
                    }
                })
                .collect();
            println!(
                "day {:3} people {:3} looking for work {:3} homeless {:2} broke {:2} jailed {:2} | {}",
                d + 1,
                folk.len(),
                folk.iter()
                    .filter(|p| p.job.is_none() && p.can_work())
                    .count(),
                folk.iter().filter(|p| p.home.is_none()).count(),
                folk.iter().filter(|p| p.money < 1000).count(),
                folk.iter().filter(|p| p.jailed_until > w.now).count(),
                Species::ALL
                    .iter()
                    .map(|s| format!("{} {}", s.nature().name, alive(*s)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    let took = t.elapsed();
    if flag("--log") {
        for line in w.tell() {
            println!("{line}");
        }
    }
    if let Some(name) = value("--who")
        && let Some(id) = w.beings.iter().position(|b| b.name.contains(&name))
    {
        println!("\n{}, now: {}", w.beings[id].name, w.thinking(id as Id));
        for line in w.life_of(id as Id) {
            println!("  {line}");
        }
    }
    if !flag("--quiet") {
        for (i, s) in w
            .book
            .stories(number("--stories", 6) as usize)
            .iter()
            .enumerate()
        {
            println!("\nStory {}", i + 1);
            for line in w.tell_story(s) {
                println!("  {line}");
            }
        }
    }
    if flag("--firms") {
        for f in &w.firms {
            println!(
                "{} {} staff {}",
                w.land.places[f.place as usize].name,
                f.cash / 100,
                w.jobs
                    .iter()
                    .filter(|j| j.place == f.place && j.holder.is_some())
                    .count()
            );
        }
    }
    if flag("--tally") {
        let mut kinds = std::collections::BTreeMap::new();
        for e in &w.book.events[1..] {
            *kinds.entry(e.what).or_insert(0) += 1;
        }
        println!("\n{kinds:?}");
    }
    let t = w.tally;
    println!(
        "\n{days} days in {:.2} s: {} decisions, {} journeys, {} meals, {} visits to the water, {} events.",
        took.as_secs_f32(),
        t.decisions,
        t.trips,
        t.meals,
        t.drinks,
        w.book.events.len() - 1
    );
}
