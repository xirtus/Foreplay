// SPDX-License-Identifier: MPL-2.0
use foreplay_rpg::hyper_items::Workshop;
use foreplay_rpg::{
    Inventory,
    hyper_items::play::{Event, Hero, Play, Quantity, Task, Trade},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

fn mount(w: &Workshop) -> Result<Play, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite/play.json");
    Play::from_json(
        w,
        &std::fs::read_to_string(path).map_err(|_| "missing private play overlay")?,
    )
}
fn fresh() -> Hero {
    Hero::new(Inventory::new(8192, 1e12))
}

fn give(w: &Workshop, h: &mut Hero, id: &str, n: u32) -> Result<(), String> {
    h.bag.add_item(id, n, &w.catalog).map_err(|e| e.to_string())
}

/// Local stimulus. Supply tagged events for external world actors, drive actual
/// collection, queue, delivery and loadout operations for item-linked objectives.
fn replay(w: &Workshop, p: &Play) -> Result<Value, String> {
    let mut h = fresh();
    let (mut tasks, mut stages, mut gifts, mut gated, mut added) = (0, 0, 0, 0, 0);
    let mut delivered = 0;
    let mut reward_xp = 0.0;
    loop {
        let prev = stages;
        for (id, q) in &p.quests {
            if h.completed(id) {
                continue;
            }
            if !q.levels.is_empty() && q.required.iter().all(|k| h.completed(k)) {
                let before = h.clone();
                assert!(p.start(&mut h, id).is_err());
                assert_eq!(h, before);
                h.levels.extend(q.levels.clone());
                gated += 1;
            }
            if p.start(&mut h, id).is_err() {
                continue;
            }
            if q.abandon {
                p.abandon(&mut h, id)?;
                p.start(&mut h, id)?;
            }
            for (index, stage) in q.stages.iter().enumerate() {
                assert_eq!(h.progress(id).unwrap().stage, index);
                let mut todo = stage.objectives.iter().collect::<Vec<_>>();
                todo.sort_by_key(|o| !o.optional);
                for o in todo {
                    let matches = |tag: &str| {
                        w.items
                            .iter()
                            .filter(|(_, v)| v.tags.iter().any(|t| t == tag))
                            .map(|(k, _)| k.as_str())
                            .collect::<Vec<_>>()
                    };
                    let amount = o.amount.max(1);
                    let mut source = None;
                    match o.kind {
                        Task::Collect => {
                            if let [k] = matches(&o.target).as_slice() {
                                give(w, &mut h, k, amount)?;
                                added += amount;
                            }
                        }
                        Task::Craft => {
                            let (recipe, r) = w
                                .recipes
                                .iter()
                                .find(|(_, r)| {
                                    r.output
                                        .id
                                        .as_ref()
                                        .is_some_and(|k| w.items[k].tags.contains(&o.target))
                                })
                                .ok_or("missing objective recipe")?;
                            let bench = r
                                .stations
                                .iter()
                                .find(|s| p.benches.contains_key(*s))
                                .ok_or("missing station")?;
                            h.craft(w, recipe, Quantity::One, Some(bench), r.seconds)?;
                        }
                        Task::Deliver => {
                            let ids = matches(o.source.as_ref().ok_or("missing delivery")?);
                            assert_eq!(ids.len(), 1);
                            assert_eq!(h.bag.count(ids[0]), amount);
                            source = Some(ids[0]);
                            delivered += amount;
                        }
                        Task::Equip => {
                            let ids = matches(&o.target);
                            assert_eq!(ids.len(), 1);
                            give(w, &mut h, ids[0], 1)?;
                            h.outfit(
                                w,
                                p,
                                &BTreeMap::from([(0, BTreeSet::new())]),
                                &BTreeMap::from([(0, ids[0].into())]),
                            )?;
                        }
                        _ => {}
                    }
                    let before = h.clone();
                    let e = Event {
                        kind: o.kind,
                        target: &o.target,
                        source,
                        amount,
                    };
                    assert!(
                        p.event(
                            w,
                            &mut h,
                            id,
                            Event {
                                target: "wrong",
                                ..e
                            }
                        )
                        .is_err()
                    );
                    assert_eq!(before, h);
                    let xp_before = h.xp.values().sum::<f64>();
                    let units_before = h.bag.slots.iter().map(|s| s.quantity).sum::<u32>();
                    p.event(w, &mut h, id, e)?;
                    reward_xp += h.xp.values().sum::<f64>() - xp_before;
                    gifts += h
                        .bag
                        .slots
                        .iter()
                        .map(|s| s.quantity)
                        .sum::<u32>()
                        .saturating_sub(units_before);
                    if let Some(item) = source {
                        assert_eq!(h.bag.count(item), 0);
                    }
                    tasks += 1;
                }
                stages += 1;
            }
            assert!(h.completed(id));
            assert!(p.start(&mut h, id).is_err());
        }
        if stages == prev {
            break;
        }
    }
    assert!(p.quests.keys().all(|q| h.completed(q)));
    Ok(
        json!({"quests":p.quests.len(),"tasks":tasks,"stages":stages,"levels_checked":gated,"collected_units":added,
        "delivered_units":delivered,"gift_units":gifts,"stage_xp":reward_xp,"total_xp":h.xp.values().sum::<f64>()}),
    )
}

fn economy(w: &Workshop, p: &Play) -> Result<Value, String> {
    let (mut traded, mut learned, mut consumed, mut changes, mut equipped, mut inverted) =
        (0, 0, 0, 0, 0, 0);
    for (id, policy) in &p.items {
        let item = &w.items[id];
        if policy.sell && !item.trade.is_empty() {
            let mut h = fresh();
            let mut shop = fresh();
            let (buy, sell) = (&item.trade["buy"], &item.trade["sell"]);
            let cash = buy.id.as_ref().ok_or("unbound price")?;
            assert_eq!(buy.id, sell.id);
            give(w, &mut shop, id, 1)?;
            let prev = shop.clone();
            assert!(h.trade(w, p, &mut shop.bag, id, Trade::Buy, 1).is_err());
            assert_eq!(shop, prev);
            give(w, &mut h, cash, buy.quantity)?;
            if sell.quantity > buy.quantity {
                give(w, &mut shop, cash, sell.quantity - buy.quantity)?;
                inverted += 1;
            }
            h.trade(w, p, &mut shop.bag, id, Trade::Buy, 1)?;
            assert_eq!((h.bag.count(id), h.bag.count(cash)), (1, 0));
            h.trade(w, p, &mut shop.bag, id, Trade::Sell, 1)?;
            assert_eq!((h.bag.count(id), h.bag.count(cash)), (0, sell.quantity));
            traded += 1;
        }
        if item.equipment {
            let mut h = fresh();
            give(w, &mut h, id, 1)?;
            let mut slots = BTreeMap::from([(
                0,
                policy.categories.iter().cloned().collect::<BTreeSet<_>>(),
            )]);
            let mut outfit = BTreeMap::from([(0, id.clone())]);
            if !policy.levels.is_empty() {
                assert!(h.outfit(w, p, &slots, &outfit).is_err());
            }
            h.levels.extend(policy.levels.clone());
            h.outfit(w, p, &slots, &outfit)?;
            assert_eq!(h.bag.count(id), 0);
            let before = h.clone();
            slots.insert(1, BTreeSet::new());
            outfit.insert(1, id.clone());
            assert!(h.outfit(w, p, &slots, &outfit).is_err());
            assert_eq!(h, before);
            h.outfit(w, p, &slots, &BTreeMap::new())?;
            assert_eq!(h.bag.count(id), 1);
            equipped += 1;
        }
        if policy.learn.is_some() {
            let mut h = fresh();
            give(w, &mut h, id, 1)?;
            let before = h.clone();
            match h.learn(w, p, id) {
                Ok(k) => {
                    assert!(h.knows(w, &k));
                    assert_eq!(h.bag.count(id), 0);
                    learned += 1;
                }
                Err(_) => assert_eq!(h, before),
            }
        }
        if policy.consume {
            let mut h = fresh();
            give(w, &mut h, id, 1)?;
            h.consume(w, p, id)?;
            for line in &item.consume_outputs {
                assert_eq!(h.bag.count(line.id.as_ref().unwrap()), line.quantity);
                changes += 1;
            }
            consumed += 1;
        }
    }
    Ok(
        json!({"roundtrips":traded,"inverted_quotes":inverted,"lessons_unlocked":learned,"consume":consumed,"outputs":changes,"loadouts":equipped}),
    )
}

fn queues(w: &Workshop) -> Result<Value, String> {
    let mut cases = 0;
    let mut rejected = 0;
    for (id, r) in &w.recipes {
        if !r.known || r.inputs.is_empty() || r.output.id.is_none() {
            continue;
        }
        for station in r
            .stations
            .iter()
            .map(|k| Some(k.as_str()))
            .chain(r.stations.is_empty().then_some(None))
        {
            for (kind, n) in [
                (Quantity::One, 1),
                (Quantity::Five, 5),
                (Quantity::Ten, 10),
                (Quantity::Custom(2), 2),
                (Quantity::All, r.queue),
            ] {
                let mut h = fresh();
                for line in &r.inputs {
                    give(
                        w,
                        &mut h,
                        line.id.as_ref().ok_or("unknown input")?,
                        line.quantity * r.queue,
                    )?;
                }
                let before = h.clone();
                let result = h.craft(w, id, kind, station, f64::from(r.queue) * r.seconds);
                if n <= r.queue {
                    assert_eq!(result?, n);
                    assert_eq!(
                        h.bag.count(r.output.id.as_ref().unwrap()),
                        n * r.output.quantity
                    );
                    cases += 1;
                } else {
                    assert!(result.is_err());
                    assert_eq!(h, before);
                    rejected += 1;
                }
            }
        }
    }
    Ok(json!({"accepted":cases,"refused":rejected}))
}

fn main() -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite/items.json");
    let raw = std::fs::read_to_string(path).map_err(|_| "missing local Hyper item mount")?;
    let workshop = Workshop::from_json(&raw)?;
    let p = mount(&workshop)?;
    println!(
        "{}",
        json!({"catalog":workshop.verify_all()?,"campaign":replay(&workshop,&p)?,"economy":economy(&workshop,&p)?,"queues":queues(&workshop)?})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires verified private Hyper item mount"]
    fn mounted_workshop() {
        let raw = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/hyper-gamedev-suite/items.json"),
        )
        .unwrap();
        let w = Workshop::from_json(&raw).unwrap();
        let r = w.verify_all().unwrap();
        assert_eq!((r.items, r.equipment, r.stack_splits), (243, 87, 243));
        assert_eq!(
            (
                r.recipes,
                r.crafted,
                r.insufficient_checks,
                r.missing_output,
                r.empty_or_zero_yield
            ),
            (116, 111, 111, 1, 4)
        );
        assert_eq!((r.output_units, r.consumed_units, r.xp), (180, 604, 662.5));
        assert_eq!(w.verify_all().unwrap(), r);
        let p = mount(&w).unwrap();
        let q = replay(&w, &p).unwrap();
        assert_eq!(q, replay(&w, &p).unwrap());
        assert_eq!(q["tasks"], 30);
        assert_eq!(q["stages"], 22);
        assert_eq!(q["quests"], 8);
        assert_eq!(q["stage_xp"], 650.0);
        assert_eq!(q["gift_units"], 3001);
        let e = economy(&w, &p).unwrap();
        assert_eq!(e["loadouts"], 87);
        assert_eq!(e["roundtrips"], 238);
        assert_eq!(e["lessons_unlocked"], 1);
        assert_eq!(e["inverted_quotes"], 1);
        assert_eq!(e["consume"], 60);
        assert_eq!(e["outputs"], 10);
        assert_eq!(q["total_xp"], 657.5);
        assert_eq!(q["delivered_units"], 4);
        assert_eq!(queues(&w).unwrap(), queues(&w).unwrap());
    }
}
