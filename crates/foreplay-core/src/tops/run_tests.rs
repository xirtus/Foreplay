// SPDX-License-Identifier: MPL-2.0
//! Failure, retry, stealing, cache and cancel tests of the cook loop.

use super::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn seeds(n: i64) -> TopNodeKind {
    TopNodeKind::Wedge {
        attribute: "seed".into(),
        values: (0..n).map(TopAttrValue::Int).collect(),
    }
}

fn sop(name: &str) -> TopNodeKind {
    TopNodeKind::SopCook {
        op_name: name.into(),
        params: BTreeMap::new(),
    }
}

fn seed(item: &WorkItem) -> i64 {
    match item.attributes.get("seed") {
        Some(TopAttrValue::Int(v)) => *v,
        _ => -1,
    }
}

fn output(item: &WorkItem) -> Result<Vec<TopWorkOutput>, String> {
    Ok(vec![TopWorkOutput {
        attributes: BTreeMap::new(),
        payload: TopWorkPayload {
            digest: item.input_hash,
            bytes: seed(item).to_le_bytes().to_vec(),
            tags: item.attributes.clone(),
        },
    }])
}

fn options(max_workers: usize) -> TopCookOptions {
    TopCookOptions {
        max_workers,
        ..TopCookOptions::default()
    }
}

fn count(g: &TopScheduler, n: TopNodeId, f: impl Fn(&WorkItemState) -> bool) -> usize {
    g.node_work_items(n).iter().filter(|w| f(&w.state)).count()
}

#[test]
fn ten_bad_items_of_a_thousand_block_only_their_dependants() {
    let broken = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let runs = Arc::new(AtomicUsize::new(0));
    let mut g = TopScheduler::new();
    let w = g.add_node("seeds", seeds(1000));
    let a = g.add_node("rocks", sop("rock"));
    let b = g.add_node("lods", sop("lod"));
    let pack = g.add_node(
        "pack",
        TopNodeKind::PackFpck {
            archive_name: "rocks.fpck".into(),
        },
    );
    let groups = g.add_node(
        "by seed",
        TopNodeKind::PartitionByAttribute {
            attribute: "seed".into(),
        },
    );
    g.add_edge(w, a).unwrap();
    g.add_edge(a, b).unwrap();
    g.add_edge(b, pack).unwrap();
    g.add_edge(a, groups).unwrap();
    let (flag, n) = (Arc::clone(&broken), Arc::clone(&runs));
    g.set_custom_handler(
        a,
        Arc::new(move |_, item, _| {
            n.fetch_add(1, Ordering::Relaxed);
            let s = seed(item);
            if s % 100 == 7 && flag.load(Ordering::Relaxed) {
                if s == 507 {
                    panic!("rock {s} exploded");
                }
                return Err(format!("rock {s} has no volume"));
            }
            output(item)
        }),
    )
    .unwrap();

    let r = g.cook(&options(8)).unwrap();
    assert_eq!(r.failures.len(), 10);
    assert_eq!(count(&g, a, |s| *s == WorkItemState::Cooked), 990);
    assert_eq!(count(&g, a, |s| matches!(s, WorkItemState::Failed(_))), 10);
    // 10 lod items, the pack and 10 of the 1000 partitions.
    assert_eq!(count(&g, b, |s| *s == WorkItemState::Cooked), 990);
    assert_eq!(count(&g, b, |s| matches!(s, WorkItemState::Blocked(_))), 10);
    assert_eq!(count(&g, groups, |s| *s == WorkItemState::Cooked), 990);
    assert_eq!(r.blocked.len(), 21);
    let indices: Vec<usize> = r.failures.iter().map(|f| f.index).collect();
    assert_eq!(indices, (0..10).map(|k| k * 100 + 7).collect::<Vec<_>>());
    assert_eq!(r.failures[0].message, "rock 7 has no volume");
    assert_eq!(r.failures[0].node_name, "rocks");
    assert_eq!(r.failures[0].attributes["seed"], TopAttrValue::Int(7));
    assert_eq!(r.failures[5].kind, TopFailureKind::Panic);
    assert_eq!(r.failures[5].message, "rock 507 exploded");

    // `cook_all` reports the same as an error, after the rest has cooked.
    assert!(matches!(g.cook_all(4), Err(TopError::CookFailed(m)) if m.contains("rock 7")));

    broken.store(false, Ordering::Relaxed);
    runs.store(0, Ordering::Relaxed);
    let r = g.cook(&options(8)).unwrap();
    assert_eq!(runs.load(Ordering::Relaxed), 10);
    assert!(r.failures.is_empty() && r.blocked.is_empty());
    assert_eq!(count(&g, pack, |s| *s == WorkItemState::Cooked), 1);

    // The repaired graph equals one that never failed, ids included.
    let r = g.cook(&options(3)).unwrap();
    assert_eq!((r.stats.items_cooked, r.stats.nodes_evaluated), (0, 0));
}

#[test]
fn a_partition_can_leave_failed_items_out() {
    let mut g = TopScheduler::new();
    let w = g.add_node("seeds", seeds(10));
    let a = g.add_node("rocks", sop("rock"));
    let pack = g.add_node(
        "pack",
        TopNodeKind::PackFpck {
            archive_name: "a".into(),
        },
    );
    g.add_edge(w, a).unwrap();
    g.add_edge(a, pack).unwrap();
    g.set_custom_handler(
        a,
        Arc::new(|_, item, _| {
            if seed(item) < 3 {
                Err("no".into())
            } else {
                output(item)
            }
        }),
    )
    .unwrap();
    g.set_policy(
        pack,
        TopNodePolicy {
            ignore_failed_inputs: true,
            ..TopNodePolicy::default()
        },
    )
    .unwrap();
    let r = g.cook(&options(2)).unwrap();
    assert_eq!((r.failures.len(), r.blocked.len()), (3, 0));
    let p = g.node_work_items(pack);
    assert_eq!(p[0].attributes["packed_item_count"], TopAttrValue::Int(7));
}

#[test]
fn retry_time_limit_and_accept() {
    // Fails twice, then works.
    let mut g = TopScheduler::new();
    let a = g.add_node("flaky", sop("flaky"));
    let calls = Arc::new(AtomicUsize::new(0));
    let n = Arc::clone(&calls);
    g.set_task_handler(
        a,
        Arc::new(move |ctx, _, item, _| {
            assert_eq!(n.fetch_add(1, Ordering::Relaxed) as u32 + 1, ctx.attempt);
            if ctx.attempt < 3 {
                Err("not yet".into())
            } else {
                output(item)
            }
        }),
    )
    .unwrap();
    g.set_policy(
        a,
        TopNodePolicy {
            retries: 5,
            ..TopNodePolicy::default()
        },
    )
    .unwrap();
    assert!(g.cook(&options(1)).unwrap().failures.is_empty());
    assert_eq!(g.node_work_items(a)[0].attempts, 3);
    assert_eq!(g.cook(&options(1)).unwrap().stats.items_cached, 1);
    assert_eq!(calls.load(Ordering::Relaxed), 3);

    // A hung job that polls stops soon after its limit; accepted, its dependant still cooks.
    for accept in [false, true] {
        let mut g = TopScheduler::new();
        let a = g.add_node("hung", sop("hung"));
        let b = g.add_node("after", sop("after"));
        g.add_edge(a, b).unwrap();
        g.set_task_handler(
            a,
            Arc::new(|ctx, _, _, _| {
                while !ctx.should_stop() {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err("stopped".into())
            }),
        )
        .unwrap();
        g.set_policy(
            a,
            TopNodePolicy {
                time_limit: Some(Duration::from_millis(200)),
                on_failure: if accept {
                    TopOnFailure::AcceptWithWarning
                } else {
                    TopOnFailure::Fail
                },
                ..TopNodePolicy::default()
            },
        )
        .unwrap();
        let t = Instant::now();
        let r = g.cook(&options(1)).unwrap();
        let ms = t.elapsed().as_millis();
        assert!((200..250).contains(&ms), "{ms} ms");
        let (list, state) = if accept {
            (&r.warnings, WorkItemState::Cooked)
        } else {
            let why = format!("upstream item {} failed", g.node_work_items(a)[0].id.0);
            (&r.failures, WorkItemState::Blocked(why))
        };
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].kind, TopFailureKind::TimeLimit);
        assert_eq!(g.node_work_items(b)[0].state, state);
    }
}

/// Sleeping tasks on 8 workers: 99 of 4 ms and number 10 of 200 ms, each followed by a second
/// task. Returns the wall time and the start and end of every task.
#[allow(clippy::type_complexity)]
fn long_item_cook() -> (Duration, BTreeMap<(char, i64), (Duration, Duration)>) {
    let mut g = TopScheduler::new();
    let w = g.add_node("seeds", seeds(100));
    let a = g.add_node("a", sop("a"));
    let b = g.add_node("b", sop("b"));
    g.add_edge(w, a).unwrap();
    g.add_edge(a, b).unwrap();
    let start = Instant::now();
    let log: Arc<Mutex<BTreeMap<(char, i64), (Duration, Duration)>>> = Arc::default();
    for (n, name) in [(a, 'a'), (b, 'b')] {
        let log = Arc::clone(&log);
        g.set_custom_handler(
            n,
            Arc::new(move |_, item, _| {
                let s = seed(item);
                let t0 = start.elapsed();
                match (name, s) {
                    ('a', 10) => std::thread::sleep(Duration::from_millis(200)),
                    ('a', _) => std::thread::sleep(Duration::from_millis(4)),
                    _ => {}
                }
                log.lock().unwrap().insert((name, s), (t0, start.elapsed()));
                output(item)
            }),
        )
        .unwrap();
    }
    let t = Instant::now();
    let r = g.cook(&options(8)).unwrap();
    let wall = t.elapsed();
    assert_eq!(r.stats.items_cooked, 300);
    // Order and indices do not depend on timing.
    let order: Vec<i64> = g.node_work_items(b).iter().map(|w| seed(w)).collect();
    assert_eq!(order, (0..100).collect::<Vec<_>>());
    assert!(
        g.node_work_items(b)
            .iter()
            .enumerate()
            .all(|(i, w)| w.index == i)
    );
    let log = log.lock().unwrap().clone();
    (wall, log)
}

#[test]
fn one_long_item_does_not_hold_up_the_others() {
    let (_, log) = long_item_cook();
    let long_end = log[&('a', 10)].1;
    // No other task waits behind the long one, and the next node has started meanwhile.
    assert!((0..100).all(|s| s == 10 || log[&('a', s)].1 < long_end));
    assert!((0..10).all(|s| log[&('b', s)].0 < long_end));
}

#[test]
#[ignore = "timing; run in release on a quiet machine"]
fn timing_long_item_wall_time() {
    let (wall, _) = long_item_cook();
    eprintln!("wall {wall:?}, bound 200 ms");
    assert!(wall < Duration::from_millis(220), "{wall:?}");
}

#[test]
fn custom_results_survive_a_restart() {
    let dir = std::env::temp_dir().join(format!("fp-top-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let calls = Arc::new(AtomicUsize::new(0));
    let run = |values: &[i64], version: &str| {
        let mut g = TopScheduler::new();
        let w = g.add_node(
            "seeds",
            TopNodeKind::Wedge {
                attribute: "seed".into(),
                values: values.iter().map(|&v| TopAttrValue::Int(v)).collect(),
            },
        );
        let a = g.add_node("rock", sop("rock"));
        let b = g.add_node("lod", sop("lod"));
        g.add_edge(w, a).unwrap();
        g.add_edge(a, b).unwrap();
        for n in [a, b] {
            let calls = Arc::clone(&calls);
            g.set_custom_handler(
                n,
                Arc::new(move |_, item, parents| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    assert!(!parents.is_empty());
                    output(item)
                }),
            )
            .unwrap();
            g.set_policy(
                n,
                TopNodePolicy {
                    cache_version: Some(version.into()),
                    ..TopNodePolicy::default()
                },
            )
            .unwrap();
        }
        let mut o = options(4);
        o.disk_cache = Some(TopDiskCache::open(&dir).unwrap());
        let r = g.cook(&o).unwrap();
        assert!(r.failures.is_empty());
        let items: Vec<WorkItem> = g.node_work_items(b).into_iter().cloned().collect();
        (calls.swap(0, Ordering::Relaxed), items)
    };
    let (n, cold) = run(&[1, 2, 3, 4], "v1");
    assert_eq!(n, 8);
    let (n, warm) = run(&[1, 2, 3, 4], "v1");
    assert_eq!(n, 0);
    assert_eq!(cold, warm);
    // One changed value: its chain of two items.
    assert_eq!(run(&[1, 2, 30, 4], "v1").0, 2);
    assert_eq!(run(&[1, 2, 3, 4], "v2").0, 8);
    // A cut or damaged file is cooked again.
    for (i, f) in std::fs::read_dir(&dir).unwrap().enumerate() {
        let path = f.unwrap().path();
        let mut bytes = std::fs::read(&path).unwrap();
        if i % 2 == 0 {
            bytes.truncate(bytes.len() / 2);
        } else {
            *bytes.last_mut().unwrap() ^= 1;
        }
        std::fs::write(&path, bytes).unwrap();
    }
    let (n, again) = run(&[1, 2, 3, 4], "v1");
    assert_eq!((n, again), (8, cold));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cancel_returns_quickly_and_keeps_finished_work() {
    let mut g = TopScheduler::new();
    let w = g.add_node("seeds", seeds(400));
    let a = g.add_node("slow", sop("slow"));
    let b = g.add_node("after", sop("after"));
    g.add_edge(w, a).unwrap();
    g.add_edge(a, b).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let n = Arc::clone(&calls);
    g.set_custom_handler(
        a,
        Arc::new(move |_, item, _| {
            std::thread::sleep(Duration::from_millis(5));
            n.fetch_add(1, Ordering::Relaxed);
            output(item)
        }),
    )
    .unwrap();
    let o = options(4);
    let cancel = o.cancel.clone();
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        cancel.cancel();
        Instant::now()
    });
    let r = g.cook(&o).unwrap();
    let returned = Instant::now();
    let late = returned.duration_since(stopper.join().unwrap());
    eprintln!("cancel took {late:?}");
    assert!(late < Duration::from_millis(100), "{late:?}");
    assert!(r.cancelled && r.failures.is_empty());
    let first = calls.load(Ordering::Relaxed);
    assert!(first > 0 && first < 400);
    let r = g.cook(&options(8)).unwrap();
    assert!(!r.cancelled);
    assert_eq!(calls.load(Ordering::Relaxed), 400);
    assert_eq!(count(&g, b, |s| *s == WorkItemState::Cooked), 400);
}

#[test]
fn ids_stay_when_siblings_are_added() {
    let ids = |values: i64| {
        let mut g = TopScheduler::new();
        let w = g.add_node("seeds", seeds(values));
        let a = g.add_node("rock", sop("rock"));
        g.add_edge(w, a).unwrap();
        g.cook_all(4).unwrap();
        g.node_work_items(a)
            .iter()
            .map(|w| w.id)
            .collect::<Vec<_>>()
    };
    let (small, large) = (ids(50), ids(60));
    assert_eq!(small[..], large[..50]);
    assert_eq!(
        large
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        60
    );
}

#[test]
#[ignore = "timing; run in release"]
fn timing_short_items() {
    let mut g = TopScheduler::new();
    let w = g.add_node("seeds", seeds(20_000));
    let a = g.add_node("rock", sop("rock"));
    g.add_edge(w, a).unwrap();
    let t = Instant::now();
    g.cook_all(4).unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / 40_000.0;
    let t = Instant::now();
    g.cook_all(4).unwrap();
    eprintln!("{us:.2} us per item, clean recook {:?}", t.elapsed());
}
