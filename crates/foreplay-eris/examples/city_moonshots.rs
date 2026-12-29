//! Unified `--release` falsification runner for all five `#1057` Day-7 moonshots:
//! - M1 (`resident`): Resident flat RAM quarters vs daily `unfold -> advance -> fold`
//! - M2 (`wheel`): `RoutineTemplate8` + analytic need skipping + O(1) `PhaseWheel`
//! - M3 (`rumor`): Venue-level `RumorRing` (128 B / venue) vs pairwise `gossip`
//! - M4 (`lod`): Two-tier causal LOD + lazy materialization at 1.2M & 10M people
//! - M5 (`batch`): Branchless SoA `feel()` sweep + zero-alloc `DirtyVenueCsr` `meet`
//!
//! Run: `cargo run --release --offline -p foreplay-eris --example city_moonshots`

use foreplay_eris::living::{
    batch::{M5Report, bench_m5_suite},
    lod::{M4Report, bench_m4},
    resident::{M1Report, bench_m1},
    rumor::{M3Report, bench_m3},
    wheel::{M2Report, bench_m2},
};
use std::io::Write;

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn print_m1(r: &M1Report) {
    println!(
        "[M1 RESIDENT]   [{:<4}] q={}x{} {}d {}t | folded={:.1}ms resident={:.1}ms (adv={:.1}ms ckpt={:.1}ms) saved={:.1}ms speedup={:.2}x | living_ok={} money_ok={} events_ok={} max_hunger_diff={:.5} | cold={:.1} B/p",
        r.verdict,
        r.quarters,
        r.pop_per_q,
        r.days,
        r.threads,
        r.folded_total_ms,
        r.resident_total_ms,
        r.resident_advance_ms,
        r.resident_checkpoint_ms,
        r.saved_fold_ms,
        r.speedup,
        r.living_match,
        r.money_match,
        r.events_match,
        r.max_hunger_diff,
        r.cold_bytes_per_person,
    );
}

fn print_m2(r: &M2Report) {
    println!(
        "[M2 WHEEL]      [{:<4}] agents={} {}d | heap={:.2}ms ({:.2} w/p/d) wheel={:.2}ms ({:.2} w/p/d) speedup={:.2}x reduction={:.2}x | missed_crit={} missed_disrupt={}",
        r.verdict.as_str(),
        r.agents,
        r.days,
        r.heap_ms,
        r.heap_wakes_per_person_day,
        r.wheel_ms,
        r.wheel_wakes_per_person_day,
        r.speedup,
        r.wake_reduction_ratio,
        r.missed_critical_events,
        r.missed_disruptions,
    );
}

fn print_m3(r: &M3Report) {
    println!(
        "[M3 RUMOR_RING] [{:<4}] venues={} citizens={} meets/d={} {}d | pairwise={:.2}ms ring={:.2}ms speedup={:.2}x | evt_lookups {} -> {} | reach {:.1}% -> {:.1}% (ratio={:.2}x) | topk_sal={:.3} bloom_skips={}",
        r.verdict,
        r.venues,
        r.citizens,
        r.meets_per_day,
        r.days,
        r.pairwise_ms,
        r.ring_ms,
        r.speedup,
        r.pairwise_event_lookups,
        r.ring_event_lookups,
        r.pairwise_reach_pct,
        r.ring_reach_pct,
        r.reach_ratio,
        r.top_k_salience_preservation,
        r.ring_bloom_skips,
    );
}

fn print_m4(r: &M4Report) {
    let s1 = &r.scale_1_2m;
    let s2 = &r.scale_10m;
    println!(
        "[M4 CAUSAL_LOD] [{:<4}] summary={}B delta={}B {}t | 1.2M: {:.2}ms/d (bg={:.2} t0={:.2}) {:.2} B/p ok={} | 10M: {:.2}ms/d (bg={:.2} t0={:.2}) {:.2} B/p ok={} | hydrate={:.2}ms unvisit={:.2}ms | pop_err={} money_err={} det={}",
        r.verdict,
        r.summary_bytes,
        r.delta_bytes,
        r.threads,
        s1.ms_per_day,
        s1.bg_ms_per_day,
        s1.tier0_ms_per_day,
        s1.bytes_per_person,
        s1.pass,
        s2.ms_per_day,
        s2.bg_ms_per_day,
        s2.tier0_ms_per_day,
        s2.bytes_per_person,
        s2.pass,
        r.hydrate_visit_ms,
        r.roundtrip_unvisit_ms,
        r.pop_conservation_err,
        r.money_conservation_err_cents,
        r.determinism_match,
    );
}

fn print_m5(label: &str, r: &M5Report) {
    println!(
        "[M5 {:<10}] [{:<4}] n={} venues={} it={} | feel_aos={:.3}/{:.3}/{:.3}ms feel_soa={:.3}/{:.3}/{:.3}ms ({:.2}x) | meet_naive={:.3}/{:.3}/{:.3}ms meet_csr={:.3}/{:.3}/{:.3}ms ({:.2}x) | mood_diff={:.2e} pairs={}/{}",
        label,
        r.verdict,
        r.citizens,
        r.venues,
        r.iterations,
        r.feel_aos_ms.min_ms,
        r.feel_aos_ms.p50_ms,
        r.feel_aos_ms.p99_ms,
        r.feel_soa_ms.min_ms,
        r.feel_soa_ms.p50_ms,
        r.feel_soa_ms.p99_ms,
        r.feel_speedup,
        r.meet_naive_ms.min_ms,
        r.meet_naive_ms.p50_ms,
        r.meet_naive_ms.p99_ms,
        r.meet_csr_ms.min_ms,
        r.meet_csr_ms.p50_ms,
        r.meet_csr_ms.p99_ms,
        r.meet_speedup,
        r.max_mood_diff,
        r.pairs_emitted,
        r.naive_pairs_emitted,
    );
}

fn write_json(
    path: &str,
    m1: &M1Report,
    m2: &M2Report,
    m3: &M3Report,
    m4: &M4Report,
    m5_120k: &M5Report,
    m5_1200k: &M5Report,
) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "{{")?;
    writeln!(
        f,
        "  \"m1\": {{\"verdict\":\"{}\",\"quarters\":{},\"pop_per_q\":{},\"days\":{},\"folded_ms\":{:.3},\"resident_adv_ms\":{:.3},\"resident_ckpt_ms\":{:.3},\"resident_total_ms\":{:.3},\"speedup\":{:.3},\"saved_fold_ms\":{:.3},\"cold_b_per_p\":{:.2},\"living_match\":{},\"money_match\":{},\"events_match\":{},\"max_hunger_diff\":{:.6}}},",
        escape_json(m1.verdict),
        m1.quarters,
        m1.pop_per_q,
        m1.days,
        m1.folded_total_ms,
        m1.resident_advance_ms,
        m1.resident_checkpoint_ms,
        m1.resident_total_ms,
        m1.speedup,
        m1.saved_fold_ms,
        m1.cold_bytes_per_person,
        m1.living_match,
        m1.money_match,
        m1.events_match,
        m1.max_hunger_diff,
    )?;
    writeln!(
        f,
        "  \"m2\": {{\"verdict\":\"{}\",\"agents\":{},\"days\":{},\"heap_ms\":{:.3},\"wheel_ms\":{:.3},\"speedup\":{:.3},\"heap_wpd\":{:.2},\"wheel_wpd\":{:.2},\"reduction\":{:.2},\"missed_crit\":{},\"missed_disrupt\":{}}},",
        escape_json(m2.verdict.as_str()),
        m2.agents,
        m2.days,
        m2.heap_ms,
        m2.wheel_ms,
        m2.speedup,
        m2.heap_wakes_per_person_day,
        m2.wheel_wakes_per_person_day,
        m2.wake_reduction_ratio,
        m2.missed_critical_events,
        m2.missed_disruptions,
    )?;
    writeln!(
        f,
        "  \"m3\": {{\"verdict\":\"{}\",\"venues\":{},\"citizens\":{},\"meets_per_day\":{},\"days\":{},\"pairwise_ms\":{:.3},\"ring_ms\":{:.3},\"speedup\":{:.3},\"pairwise_lookups\":{},\"ring_lookups\":{},\"pairwise_reach_pct\":{:.2},\"ring_reach_pct\":{:.2},\"reach_ratio\":{:.3},\"topk_salience\":{:.4},\"bloom_skips\":{}}},",
        escape_json(m3.verdict),
        m3.venues,
        m3.citizens,
        m3.meets_per_day,
        m3.days,
        m3.pairwise_ms,
        m3.ring_ms,
        m3.speedup,
        m3.pairwise_event_lookups,
        m3.ring_event_lookups,
        m3.pairwise_reach_pct,
        m3.ring_reach_pct,
        m3.reach_ratio,
        m3.top_k_salience_preservation,
        m3.ring_bloom_skips,
    )?;
    writeln!(
        f,
        "  \"m4\": {{\"verdict\":\"{}\",\"summary_bytes\":{},\"delta_bytes\":{},\"m12_ms_per_day\":{:.3},\"m12_bg_ms\":{:.3},\"m12_t0_ms\":{:.3},\"m12_b_per_p\":{:.2},\"m10_ms_per_day\":{:.3},\"m10_bg_ms\":{:.3},\"m10_t0_ms\":{:.3},\"m10_b_per_p\":{:.2},\"hydrate_ms\":{:.3},\"unvisit_ms\":{:.3},\"pop_err\":{},\"money_err\":{},\"det\":{}}},",
        escape_json(m4.verdict),
        m4.summary_bytes,
        m4.delta_bytes,
        m4.scale_1_2m.ms_per_day,
        m4.scale_1_2m.bg_ms_per_day,
        m4.scale_1_2m.tier0_ms_per_day,
        m4.scale_1_2m.bytes_per_person,
        m4.scale_10m.ms_per_day,
        m4.scale_10m.bg_ms_per_day,
        m4.scale_10m.tier0_ms_per_day,
        m4.scale_10m.bytes_per_person,
        m4.hydrate_visit_ms,
        m4.roundtrip_unvisit_ms,
        m4.pop_conservation_err,
        m4.money_conservation_err_cents,
        m4.determinism_match,
    )?;
    writeln!(
        f,
        "  \"m5_120k\": {{\"verdict\":\"{}\",\"feel_aos_p50\":{:.4},\"feel_soa_p50\":{:.4},\"feel_speedup\":{:.2},\"meet_naive_p50\":{:.4},\"meet_csr_p50\":{:.4},\"meet_speedup\":{:.2},\"mood_diff\":{:.8}}},",
        escape_json(m5_120k.verdict),
        m5_120k.feel_aos_ms.p50_ms,
        m5_120k.feel_soa_ms.p50_ms,
        m5_120k.feel_speedup,
        m5_120k.meet_naive_ms.p50_ms,
        m5_120k.meet_csr_ms.p50_ms,
        m5_120k.meet_speedup,
        m5_120k.max_mood_diff,
    )?;
    writeln!(
        f,
        "  \"m5_1200k\": {{\"verdict\":\"{}\",\"feel_aos_p50\":{:.4},\"feel_soa_p50\":{:.4},\"feel_speedup\":{:.2},\"meet_naive_p50\":{:.4},\"meet_csr_p50\":{:.4},\"meet_speedup\":{:.2},\"mood_diff\":{:.8}}}",
        escape_json(m5_1200k.verdict),
        m5_1200k.feel_aos_ms.p50_ms,
        m5_1200k.feel_soa_ms.p50_ms,
        m5_1200k.feel_speedup,
        m5_1200k.meet_naive_ms.p50_ms,
        m5_1200k.meet_csr_ms.p50_ms,
        m5_1200k.meet_speedup,
        m5_1200k.max_mood_diff,
    )?;
    writeln!(f, "}}")?;
    Ok(())
}

fn main() {
    let mut json_out: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--json-out" {
            json_out = args.next();
        }
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    println!("=== Eris #1057 Day-7 Moonshot Falsification Suite (threads={threads}) ===");
    println!("Host caveat: Apple Silicon macOS (--release); Linux x86_64 4-core server gates final shipping.");

    let m1 = bench_m1(200, 150, 4, threads);
    print_m1(&m1);

    let m2 = bench_m2(120_000, 2);
    print_m2(&m2);

    let m3 = bench_m3(2_000, 120_000, 960_778, 2);
    print_m3(&m3);

    let m4 = bench_m4(threads);
    print_m4(&m4);

    let (m5_120k, m5_1200k) = bench_m5_suite(21);
    print_m5("120K", &m5_120k);
    print_m5("1.2M", &m5_1200k);

    if let Some(path) = json_out {
        if let Err(e) = write_json(&path, &m1, &m2, &m3, &m4, &m5_120k, &m5_1200k) {
            eprintln!("failed writing {path}: {e}");
            std::process::exit(2);
        }
        println!("JSON receipt written: {path}");
    }

    let passes = [
        m1.verdict == "PASS",
        m2.verdict.as_str() == "PASS",
        m3.verdict == "PASS",
        m4.verdict == "PASS",
        m5_120k.verdict == "PASS",
        m5_1200k.verdict == "PASS",
    ];
    let n_pass = passes.iter().filter(|&&p| p).count();
    println!("=== SUMMARY: {n_pass}/6 Moonshot checks PASS ===");
}
