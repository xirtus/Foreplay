//! Hunts for accidents nobody wrote.
//!
//! `accidents [--towns 24] [--days 120] [--from 1] [--most 10] [--seen FILE]`
//!
//! With `--seen`, what was shown before is not shown again.

use foreplay_eris::hunt::{Find, hunt};
use std::collections::BTreeSet;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let number = |name: &str, or: u64| value(name).and_then(|v| v.parse().ok()).unwrap_or(or);
    let from = number("--from", 1);
    let seeds: Vec<u64> = (from..from + number("--towns", 24)).collect();
    let days = number("--days", 120) as u32;
    let mut seen = BTreeSet::new();
    if let Some(file) = value("--seen") {
        match std::fs::read_to_string(file) {
            Ok(text) => seen.extend(text.lines().map(str::to_owned)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }

    let report = hunt(&seeds, days, number("--most", 10) as usize, &seen);
    println!(
        "{} towns, {days} days, {} events, {} of them without a cause.",
        seeds.len(),
        report.events,
        report.uncaused
    );
    for (i, f) in report.finds.iter().enumerate() {
        println!("\n{}. Town {}: {}", i + 1, f.seed, f.mark());
        for line in &f.told {
            println!("   {line}");
        }
    }
    println!("\nCame from nowhere, with no cause:");
    for (what, none, all) in report.and_then().into_iter().take(15) {
        println!("   {what:?}: {none} of {all}");
    }
    println!("\nNever led to each other:");
    let none = report.untouched();
    for a in foreplay_eris::hunt::Area::ALL {
        let to: Vec<_> = none
            .iter()
            .filter(|p| p.0 == a)
            .map(|p| format!("{:?}", p.1))
            .collect();
        if !to.is_empty() {
            println!("   {a:?} to {}", to.join(", "));
        }
    }
    if let Some(file) = value("--seen") {
        seen.extend(report.finds.iter().map(Find::mark));
        std::fs::write(file, seen.into_iter().collect::<Vec<_>>().join("\n"))?;
    }
    Ok(())
}
