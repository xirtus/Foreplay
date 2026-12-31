//! Runs a town and tells what happened, or executes deterministic macro society forecasts.
//!
//! Default mode:
//! `eris [--days 30] [--seed 7] [--towns 1] [--homes 42] [--log] [--stories 6] [--who NAME] [--quiet]`
//!
//! Society mode:
//! `eris --society [--seed 42] [--city-quarters 4] [--homes 16] [--forecast 4]`
//! `               [--wage-delta USD] [--rent-delta USD] [--food-delta UNITS]`
//! `               [--stimulus USD] [--events N] [--json]`

use foreplay_eris::living::city::City;
use foreplay_eris::living::{World, life::*};
use foreplay_eris::society::{
    CitySocietyBridge, CounterfactualShock, EventSchedule, MemeKind, OutletKind, RareEvent,
    RareEventKind, TimeCrystalCity, TownMedia, town_crowd_acoustic_profile,
};
use std::time::Instant;

const DAYS_PER_QUARTER: u32 = 90;
const NO_EDGE: u32 = u32::MAX;
const MAX_DOLLAR_MAGNITUDE_CENTS: f64 = 1.0e15;
const MAX_CLI_QUARTERS: u32 = 100_000;
const MAX_CLI_FORECAST_QUARTERS: u32 = 100_000;

#[derive(Clone, Copy, Debug)]
struct SocietyConfig {
    seed: u64,
    city_quarters: u32,
    homes: u32,
    forecast: u32,
    wage_delta: f32,
    rent_delta: f32,
    food_delta: f32,
    stimulus: f32,
    events: u32,
    json: bool,
}

impl Default for SocietyConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            city_quarters: 4,
            homes: 16,
            forecast: 4,
            wage_delta: 0.0,
            rent_delta: 0.0,
            food_delta: 0.0,
            stimulus: 0.0,
            events: 0,
            json: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CityTotals {
    day: u32,
    population: i128,
    households_cents: i128,
    merchants_cents: i128,
    food_stock: i128,
    shortages: i128,
    incidents: i128,
}

impl CityTotals {
    fn from_city(city: &TimeCrystalCity) -> Self {
        let mut t = Self::default();
        for q in &city.quarters {
            if q.day > t.day {
                t.day = q.day;
            }
            t.population = t.population.saturating_add(i128::from(q.population));
            t.households_cents = t
                .households_cents
                .saturating_add(i128::from(q.households_cents));
            t.merchants_cents = t
                .merchants_cents
                .saturating_add(i128::from(q.merchants_cents));
            t.food_stock = t.food_stock.saturating_add(i128::from(q.food_stock));
            t.shortages = t.shortages.saturating_add(i128::from(q.shortages));
            t.incidents = t.incidents.saturating_add(i128::from(q.incidents));
        }
        t
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }
    if args
        .iter()
        .skip(1)
        .any(|a| a == "--society" || a.starts_with("--society="))
    {
        if let Err(msg) = run_society(&args[1..]) {
            eprintln!("error: {msg}");
            std::process::exit(2);
        }
        return;
    }
    run_default(&args);
}

fn print_help() {
    println!(
        "\
eris - Run a living town or a deterministic macro society forecast

USAGE (default living-town mode):
  eris [OPTIONS]

  --days <u32>            Simulated days (default: 30)
  --seed <u64>            World seed (default: 7)
  --towns <usize>         Town count (default: 1)
  --homes <usize>         Homes per town (default: 42)
  --table                 Print daily summary table
  --log                   Print full chronicle log
  --stories <usize>       Number of stories to print (default: 6)
  --who <name>            Print thought and life history for matching person
  --firms                 Print firm cash and staffing
  --tally                 Print event kind counts
  --quiet                 Omit stories

USAGE (macro society forecast mode):
  eris --society [OPTIONS]

  --society               Enable zero-unfold macro society forecast mode
  --seed <u64>            Deterministic seed (default: 42)
  --city-quarters <u32>   City quarters to found (default: 4)
  --homes <u32>           Homes per quarter, must be > 0 (default: 16)
  --forecast <u32>        Forecast quarters, 90 days each (default: 4)
  --wage-delta <f32>      Daily wage shock in dollars/day (default: 0)
  --rent-delta <f32>      Daily rent shock in dollars/day (default: 0)
  --food-delta <f32>      Daily food production shock in units/day (default: 0)
  --stimulus <f32>        Zero-sum transfer per quarter in dollars (default: 0)
  --events <u32>          Scheduled deterministic rare events (default: 0)
  --json                  Emit strict RFC-8259 JSON summary

GENERAL:
  -h, --help              Print this help message and exit"
    );
}

fn run_default(args: &[String]) {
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

fn next_arg_value<'a>(
    args: &'a [String],
    index: &mut usize,
    inline: Option<&'a str>,
    flag: &str,
) -> Result<&'a str, String> {
    if let Some(val) = inline {
        if val.is_empty() {
            return Err(format!("missing value for {flag}"));
        }
        return Ok(val);
    }
    let next = args
        .get(*index + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *index += 1;
    Ok(next.as_str())
}

fn parse_u64(raw: &str, flag: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: \"{raw}\""))
}

fn parse_u32(raw: &str, flag: &str) -> Result<u32, String> {
    raw.parse::<u32>()
        .map_err(|_| format!("invalid integer for {flag}: \"{raw}\""))
}

fn parse_finite_f32(raw: &str, flag: &str) -> Result<f32, String> {
    let val = raw
        .parse::<f32>()
        .map_err(|_| format!("invalid float for {flag}: \"{raw}\""))?;
    if !val.is_finite() {
        return Err(format!("non-finite float for {flag}: \"{raw}\""));
    }
    Ok(val)
}

fn parse_society_args(args: &[String]) -> Result<SocietyConfig, String> {
    let mut cfg = SocietyConfig::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (arg, None),
        };
        match flag {
            "--society" => {
                if inline.is_some() {
                    return Err("--society does not take a value".to_string());
                }
            }
            "--json" => {
                if inline.is_some() {
                    return Err("--json does not take a value".to_string());
                }
                cfg.json = true;
            }
            "--seed" => {
                let raw = next_arg_value(args, &mut i, inline, "--seed")?;
                cfg.seed = parse_u64(raw, "--seed")?;
            }
            "--city-quarters" => {
                let raw = next_arg_value(args, &mut i, inline, "--city-quarters")?;
                cfg.city_quarters = parse_u32(raw, "--city-quarters")?;
            }
            "--homes" => {
                let raw = next_arg_value(args, &mut i, inline, "--homes")?;
                cfg.homes = parse_u32(raw, "--homes")?;
            }
            "--forecast" => {
                let raw = next_arg_value(args, &mut i, inline, "--forecast")?;
                cfg.forecast = parse_u32(raw, "--forecast")?;
            }
            "--wage-delta" => {
                let raw = next_arg_value(args, &mut i, inline, "--wage-delta")?;
                cfg.wage_delta = parse_finite_f32(raw, "--wage-delta")?;
            }
            "--rent-delta" => {
                let raw = next_arg_value(args, &mut i, inline, "--rent-delta")?;
                cfg.rent_delta = parse_finite_f32(raw, "--rent-delta")?;
            }
            "--food-delta" => {
                let raw = next_arg_value(args, &mut i, inline, "--food-delta")?;
                cfg.food_delta = parse_finite_f32(raw, "--food-delta")?;
            }
            "--stimulus" => {
                let raw = next_arg_value(args, &mut i, inline, "--stimulus")?;
                cfg.stimulus = parse_finite_f32(raw, "--stimulus")?;
            }
            "--events" => {
                let raw = next_arg_value(args, &mut i, inline, "--events")?;
                cfg.events = parse_u32(raw, "--events")?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag: {other}"));
            }
            other => {
                return Err(format!("unexpected positional argument: {other}"));
            }
        }
        i += 1;
    }

    if cfg.homes == 0 {
        return Err("--homes must be greater than 0".to_string());
    }
    if cfg.city_quarters > MAX_CLI_QUARTERS {
        return Err(format!(
            "--city-quarters exceeds maximum {MAX_CLI_QUARTERS}: {}",
            cfg.city_quarters
        ));
    }
    if cfg.forecast > MAX_CLI_FORECAST_QUARTERS {
        return Err(format!(
            "--forecast exceeds maximum {MAX_CLI_FORECAST_QUARTERS}: {}",
            cfg.forecast
        ));
    }
    Ok(cfg)
}

fn dollars_to_cents(v: f32, flag: &str) -> Result<i64, String> {
    let cents = f64::from(v) * 100.0;
    if !cents.is_finite() || cents.abs() > MAX_DOLLAR_MAGNITUDE_CENTS {
        return Err(format!("{flag} out of range: {v}"));
    }
    Ok(cents.round() as i64)
}

fn float_to_i32_units(v: f32, flag: &str) -> Result<i32, String> {
    let units = f64::from(v);
    if !units.is_finite() || units < f64::from(i32::MIN) || units > f64::from(i32::MAX) {
        return Err(format!("{flag} out of range: {v}"));
    }
    Ok(units.round() as i32)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn build_event_schedule(seed: u64, count: u32, forecast_days: u32) -> EventSchedule {
    if count == 0 || forecast_days == 0 {
        return EventSchedule::default();
    }
    let horizon = u64::from(forecast_days);
    let total = u64::from(count);
    let mut events = Vec::with_capacity(count as usize);
    for i in 0..total {
        let day = ((i * horizon) / total + 1).min(horizon) as u32;
        let h = splitmix64(seed ^ i.wrapping_mul(0x517c_c1b7_2722_0a95));
        let kind = match i % 6 {
            0 => RareEventKind::MajorCrash,
            1 => RareEventKind::Birth,
            2 => RareEventKind::Shortage {
                units: 1 + (h % 5) as u32,
            },
            3 => RareEventKind::MigrationIn {
                people: 1 + (h % 3) as u32,
            },
            4 => RareEventKind::Death,
            _ => RareEventKind::MigrationOut {
                people: 1 + (h % 2) as u32,
            },
        };
        events.push(RareEvent { day, kind });
    }
    EventSchedule::from_vec(events)
}

/// Maps a schedule event index to a road-edge ID while reserving `NO_EDGE`
/// (`u32::MAX`) as `TownMedia`'s town-wide sentinel so overflowing indices
/// never alias the sentinel.
fn event_edge_id(idx: usize) -> Option<u32> {
    u32::try_from(idx).ok().filter(|&edge| edge != NO_EDGE)
}

fn build_town_media(schedule: &EventSchedule) -> (TownMedia, u32) {
    let mut media = TownMedia::new();
    let mut dropped = 0u32;
    for (idx, ev) in schedule.as_slice().iter().enumerate() {
        let (kind, outlet, edge, headline) = match ev.kind {
            RareEventKind::MajorCrash => {
                let Some(edge) = event_edge_id(idx) else {
                    dropped = dropped.saturating_add(1);
                    continue;
                };
                (
                    MemeKind::TrafficAlert,
                    OutletKind::Radio,
                    edge,
                    format!("Major crash on day {} - emergency units dispatched", ev.day),
                )
            }
            RareEventKind::Shortage { units } => {
                let Some(edge) = event_edge_id(idx) else {
                    dropped = dropped.saturating_add(1);
                    continue;
                };
                (
                    MemeKind::SupplyAlert,
                    OutletKind::Radio,
                    edge,
                    format!("Supply shortage of {units} units on day {}", ev.day),
                )
            }
            RareEventKind::Birth => (
                MemeKind::News,
                OutletKind::Newspaper,
                NO_EDGE,
                format!("Birth recorded in town on day {}", ev.day),
            ),
            RareEventKind::MigrationIn { people } => (
                MemeKind::News,
                OutletKind::Newspaper,
                NO_EDGE,
                format!("{people} newcomers arrived on day {}", ev.day),
            ),
            RareEventKind::Death => (
                MemeKind::Rumor,
                OutletKind::Eristagram,
                NO_EDGE,
                format!("Community mourns loss on day {}", ev.day),
            ),
            RareEventKind::MigrationOut { people } => (
                MemeKind::Rumor,
                OutletKind::Eristagram,
                NO_EDGE,
                format!("{people} residents moved away on day {}", ev.day),
            ),
        };
        if media.broadcast(0, kind, outlet, edge, headline).is_none() {
            dropped = dropped.saturating_add(1);
        }
    }
    (media, dropped)
}

fn fmt_json_f64(v: f64, decimals: usize) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    let s = format!("{v:.decimals$}");
    if let Some(rest) = s.strip_prefix('-')
        && rest.bytes().all(|b| b == b'0' || b == b'.')
    {
        return rest.to_string();
    }
    s
}

fn run_society(args: &[String]) -> Result<(), String> {
    let cfg = parse_society_args(args)?;
    let wage_delta_cents = dollars_to_cents(cfg.wage_delta, "--wage-delta")?;
    let rent_delta_cents = dollars_to_cents(cfg.rent_delta, "--rent-delta")?;
    let food_delta_units = float_to_i32_units(cfg.food_delta, "--food-delta")?;
    let stimulus_cents = dollars_to_cents(cfg.stimulus, "--stimulus")?;

    let quarters = usize::try_from(cfg.city_quarters)
        .map_err(|_| format!("--city-quarters exceeds platform capacity: {}", cfg.city_quarters))?;
    let homes = usize::try_from(cfg.homes)
        .map_err(|_| format!("--homes exceeds platform capacity: {}", cfg.homes))?;

    let city = City::new(cfg.seed, quarters, homes);
    let folded_bytes = city.bytes();
    let resident = city.is_resident();
    let bridge = CitySocietyBridge::from_city(&city);
    let bridge_checksum = bridge.timeline().checksum();
    let total_population = bridge.total_population();
    let ambient = bridge.mean_ambient_mood();

    let forecast_days = cfg.forecast.saturating_mul(DAYS_PER_QUARTER);
    let schedule = build_event_schedule(cfg.seed, cfg.events, forecast_days);
    let (media, media_dropped) = build_town_media(&schedule);
    let active_memes = media.total_active();
    let barge_in_count = u32::try_from(media.barge_in_count(0)).unwrap_or(u32::MAX);
    let people_u32 = u32::try_from(total_population).unwrap_or(u32::MAX);
    let acoustics = town_crowd_acoustic_profile(&ambient, 0.0, barge_in_count, people_u32, 45.0);

    let mut shocks = Vec::new();
    if wage_delta_cents != 0 {
        shocks.push(CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: wage_delta_cents,
        });
    }
    if rent_delta_cents != 0 {
        shocks.push(CounterfactualShock::RentDelta {
            quarter_mod: 0,
            delta_cents: rent_delta_cents,
        });
    }
    if food_delta_units != 0 {
        shocks.push(CounterfactualShock::FoodProductionDelta {
            quarter_mod: 0,
            delta_units: food_delta_units,
        });
    }
    if stimulus_cents != 0 {
        shocks.push(CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: stimulus_cents,
        });
    }

    let (baseline_city, fork_city, diff) =
        bridge
            .timeline()
            .simulate_counterfactual(forecast_days, &schedule, &shocks);
    let base = CityTotals::from_city(&baseline_city);
    let fork = CityTotals::from_city(&fork_city);
    let cash_conserved = diff.is_cash_conserved();

    if cfg.json {
        let channels_json = ambient
            .channels
            .iter()
            .map(|&c| fmt_json_f64(f64::from(c), 4))
            .collect::<Vec<_>>()
            .join(",");
        let out = format!(
            concat!(
                "{{",
                "\"seed\":{},",
                "\"city_quarters\":{},",
                "\"homes\":{},",
                "\"forecast_quarters\":{},",
                "\"forecast_days\":{},",
                "\"total_population\":{},",
                "\"folded_bytes\":{},",
                "\"resident\":{},",
                "\"bridge_checksum\":\"0x{:016x}\",",
                "\"cash_conserved\":{},",
                "\"baseline_cash_drift\":{},",
                "\"fork_cash_drift\":{},",
                "\"shocks\":{{",
                "\"wage_delta_cents\":{},",
                "\"rent_delta_cents\":{},",
                "\"food_delta_units\":{},",
                "\"stimulus_cents\":{},",
                "\"scheduled_events\":{}",
                "}},",
                "\"baseline\":{{",
                "\"day\":{},",
                "\"population\":{},",
                "\"households_cents\":{},",
                "\"merchants_cents\":{},",
                "\"food_stock\":{},",
                "\"shortages\":{},",
                "\"incidents\":{}",
                "}},",
                "\"fork\":{{",
                "\"day\":{},",
                "\"population\":{},",
                "\"households_cents\":{},",
                "\"merchants_cents\":{},",
                "\"food_stock\":{},",
                "\"shortages\":{},",
                "\"incidents\":{}",
                "}},",
                "\"diff\":{{",
                "\"delta_population\":{},",
                "\"delta_households_cents\":{},",
                "\"delta_merchants_cents\":{},",
                "\"delta_food_stock\":{},",
                "\"delta_shortages\":{},",
                "\"delta_incidents\":{}",
                "}},",
                "\"dual_culture\":{{",
                "\"active_load\":{},",
                "\"mean_freshness\":{},",
                "\"interrupt_ratio\":{},",
                "\"channels\":[{}]",
                "}},",
                "\"media\":{{",
                "\"active_memes\":{},",
                "\"barge_in_count\":{},",
                "\"ambient_db_spl\":{},",
                "\"media_dropped\":{}",
                "}}",
                "}}"
            ),
            cfg.seed,
            bridge.quarter_count(),
            cfg.homes,
            cfg.forecast,
            forecast_days,
            total_population,
            folded_bytes,
            resident,
            bridge_checksum,
            cash_conserved,
            diff.baseline_cash_drift,
            diff.fork_cash_drift,
            wage_delta_cents,
            rent_delta_cents,
            food_delta_units,
            stimulus_cents,
            schedule.len(),
            base.day,
            base.population,
            base.households_cents,
            base.merchants_cents,
            base.food_stock,
            base.shortages,
            base.incidents,
            fork.day,
            fork.population,
            fork.households_cents,
            fork.merchants_cents,
            fork.food_stock,
            fork.shortages,
            fork.incidents,
            diff.delta_population,
            diff.delta_households_cents,
            diff.delta_merchants_cents,
            diff.delta_food_stock,
            diff.delta_shortages,
            diff.delta_incidents,
            fmt_json_f64(f64::from(ambient.active_load()), 4),
            fmt_json_f64(f64::from(ambient.mean_freshness()), 4),
            fmt_json_f64(f64::from(ambient.interrupt_ratio()), 4),
            channels_json,
            active_memes,
            barge_in_count,
            fmt_json_f64(f64::from(acoustics.ambient_db_spl), 2),
            media_dropped,
        );
        println!("{out}");
    } else {
        println!(
            "Society Forecast: seed={} quarters={} homes={} forecast={}q ({}d) population={}",
            cfg.seed,
            bridge.quarter_count(),
            cfg.homes,
            cfg.forecast,
            forecast_days,
            total_population
        );
        println!(
            "  bridge: folded_bytes={} resident={} checksum=0x{:016x} cash_conserved={}",
            folded_bytes, resident, bridge_checksum, cash_conserved
        );
        println!(
            "  shocks: wage_cents={} rent_cents={} food_units={} stimulus_cents={} events={}",
            wage_delta_cents, rent_delta_cents, food_delta_units, stimulus_cents, schedule.len()
        );
        println!(
            "  diff:   pop={} households_cents={} merchants_cents={} food={} shortages={} incidents={}",
            diff.delta_population,
            diff.delta_households_cents,
            diff.delta_merchants_cents,
            diff.delta_food_stock,
            diff.delta_shortages,
            diff.delta_incidents
        );
        println!(
            "  media:  active_memes={} barge_in={} dropped={} active_load={} ambient_db={}",
            active_memes,
            barge_in_count,
            media_dropped,
            fmt_json_f64(f64::from(ambient.active_load()), 4),
            fmt_json_f64(f64::from(acoustics.ambient_db_spl), 2)
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_eris::society::MAX_ACTIVE_MEMES;

    #[test]
    fn build_town_media_reports_dropped_mixed_events() {
        // Fill all MAX_ACTIVE_MEMES (32) slots with breaking interrupts, then
        // append 8 non-interrupt rumors that cannot evict active alerts.
        let mut events = Vec::with_capacity(40);
        for i in 0..32u32 {
            let kind = match i % 4 {
                0 => RareEventKind::MajorCrash,
                1 => RareEventKind::Birth,
                2 => RareEventKind::Shortage { units: 1 + (i % 5) },
                _ => RareEventKind::MigrationIn {
                    people: 1 + (i % 3),
                },
            };
            events.push(RareEvent { day: i + 1, kind });
        }
        for i in 0..8u32 {
            let kind = if i % 2 == 0 {
                RareEventKind::Death
            } else {
                RareEventKind::MigrationOut {
                    people: 1 + (i % 2),
                }
            };
            events.push(RareEvent { day: 33 + i, kind });
        }
        let schedule = EventSchedule::from_vec(events);
        let (media, dropped) = build_town_media(&schedule);
        assert_eq!(media.total_active(), MAX_ACTIVE_MEMES);
        assert_eq!(dropped, 8);
        assert_eq!(media.barge_in_count(0), MAX_ACTIVE_MEMES);

        // Also confirm a dense deterministic schedule drops overflow rumors.
        let dense = build_event_schedule(42, 60, 360);
        let (dense_media, dense_dropped) = build_town_media(&dense);
        assert_eq!(dense_media.total_active(), MAX_ACTIVE_MEMES);
        assert!(dense_dropped > 0);
    }

    #[test]
    fn event_edge_id_never_aliases_no_edge_sentinel() {
        assert_eq!(event_edge_id(0), Some(0));
        assert_eq!(event_edge_id((NO_EDGE - 1) as usize), Some(NO_EDGE - 1));
        #[cfg(target_pointer_width = "64")]
        assert_eq!(event_edge_id(NO_EDGE as usize), None);
        assert_eq!(event_edge_id(usize::MAX), None);
    }
}
