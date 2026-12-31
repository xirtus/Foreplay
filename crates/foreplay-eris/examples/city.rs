//! A whole city: how fast it lives, how big it is, and how its quarters fare.
//! Usage:
//!   city [QUARTERS] [HOMES] [DAYS]
//!   city --two-tier [TARGET_PEOPLE] [HOMES] [DAYS] [WATCHED_QUARTERS]
use foreplay_eris::living::{city::City, life::*, story::What};
use std::time::Instant;

fn run_two_tier(nums: &[usize]) {
    let target_people = nums.first().copied().unwrap_or(1_000_000);
    let homes = nums.get(1).copied().unwrap_or(150);
    let days = nums.get(2).copied().unwrap_or(4).max(1);
    let want_watched = nums.get(3).copied().unwrap_or(4);

    let t0 = Instant::now();
    let mut c = City::two_tier(1, target_people, homes);
    if want_watched > 0 && !c.quarters.is_empty() {
        let spot = if want_watched >= 4 && c.quarters.len() >= 4 {
            let mid = (c.quarters[0].centre + c.quarters[2].centre) * 0.5;
            (mid, 1.0)
        } else {
            (c.quarters[0].centre, 0.0)
        };
        c.watch(Some(spot));
    }
    let founded = t0.elapsed();
    let init = c.conservation_invariants();
    println!(
        "{} people across {} quarters ({} Tier-0 open, {} Tier-1 cohort), founded+watched in {:.1?}",
        init.total_living,
        c.quarters.len(),
        c.open_quarters(),
        c.cohort_quarters(),
        founded,
    );

    let mut total_ms = 0.0f64;
    for _ in 0..days {
        let td = Instant::now();
        c.advance(DAY);
        let day_ms = td.elapsed().as_secs_f64() * 1_000.0;
        total_ms += day_ms;
        let chk = c.conservation_invariants();
        let bpp = c.tier1_bytes() as f64 / chk.total_living.max(1) as f64;
        println!(
            "day {}: {} people ({} open / {} cohort), tier1 {:.2} B/person, {:.2} ms/day | pop_err={} money_err={}",
            c.now / DAY,
            chk.total_living,
            c.open_quarters(),
            c.cohort_quarters(),
            bpp,
            day_ms,
            chk.pop_err,
            chk.money_err_cents,
        );
    }
    let chk = c.conservation_invariants();
    let avg_ms = total_ms / days as f64;
    let bpp = c.tier1_bytes() as f64 / chk.total_living.max(1) as f64;
    println!(
        "summary ({days}d): avg {:.2} ms/day | pop={} (births={} newcomers={} deaths={} pop_err={} ledger_ok={}) | money_err={} | tier1 {:.2} B/person ({} B)",
        avg_ms,
        chk.total_living,
        chk.total_births,
        chk.total_newcomers,
        chk.total_deaths,
        chk.pop_err,
        chk.ledger_balanced,
        chk.money_err_cents,
        bpp,
        c.tier1_bytes(),
    );
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.iter().any(|a| a == "--two-tier") {
        let nums: Vec<usize> = raw.iter().filter_map(|a| a.parse().ok()).collect();
        run_two_tier(&nums);
        return;
    }
    let mut args = raw.iter().filter_map(|a| a.parse().ok());
    let (quarters, homes) = (args.next().unwrap_or(16), args.next().unwrap_or(150));
    let days = args.next().unwrap_or(60);
    let t = Instant::now();
    let mut c = City::new(1, quarters, homes);
    println!("{} people, founded in {:.1?}", c.people(), t.elapsed());
    for _ in 0..4 {
        let t = Instant::now();
        c.advance(days as Time * DAY / 4);
        let spent = t.elapsed().as_secs_f32() / (days as f32 / 4.0);
        let n = c.people();
        println!(
            "day {}: {n} people, {} bytes each, {spent:.2} s for a day",
            c.now / DAY,
            c.bytes() / n
        );
    }
    let (mut house, mut away, mut here) = (0, 0, 0);
    for (i, q) in c.quarters.iter().enumerate().take(24) {
        let w = c.read(i);
        let count = |k: What| w.book.events.iter().filter(|e| e.what == k).count();
        let r = q.report;
        println!(
            "{:<18} worth {:.2} rough {:.2}  rent ${:<4} free {:<3} idle {:<3} people {:<4} moved in it {} away {} here {}",
            q.name,
            r.worth,
            r.rough,
            r.rent / 100,
            r.rooms,
            r.idle,
            r.people,
            count(What::MovedHouse),
            count(What::MovedAway),
            count(What::MovedHere)
        );
        house += count(What::MovedHouse);
        away += count(What::MovedAway);
        here += count(What::MovedHere);
        if i < 4 {
            for (id, e) in w
                .book
                .events
                .numbered()
                .filter(|e| {
                    matches!(
                        e.1.what,
                        What::MovedAway | What::MovedHouse | What::MovedHere
                    )
                })
                .take(3)
            {
                let because = w.say(e.cause);
                println!(
                    "    {}{}",
                    w.say(id),
                    if because.is_empty() {
                        String::new()
                    } else {
                        format!(", because {because}")
                    }
                );
            }
        }
    }
    println!(
        "{house} moved within, {away} away, {here} here, that anybody remembers; {} to another quarter in all",
        c.moves
    );
}
