// SPDX-License-Identifier: MPL-2.0
//! Manufacture a wooden wall from LI_Crafting's own workbench supplies.
//! Commands alone enter menus, debit inputs, cancel one order and collect.
use super::workshop::{choose, wait};
use super::*;
use crate::hyper::session::{ALTERNATE, CONFIRM, CRAFT, NEXT, SPRINT};

pub fn production_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1867 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Crafting".into());
    }
    let mut tape = Vec::new();
    let r = &mut |cmd| tape.push(cmd);
    let i = approach(c, r, 129)?;
    press(c, r, ALTERNATE, 0)?;
    let logs = c
        .play
        .choices()
        .into_iter()
        .find(|k| c.play.label(k) == "Wooden Log")
        .ok_or("Missing station logs")?;
    if c.play.chests[&i].count(&logs) != 10 {
        return Err("Unexpected workbench stock".into());
    }
    inspect(c, "supplies");
    wait(c, r, 110)?;
    press(c, r, BACK, 0)?;
    press(c, r, INTERACT, 0)?;
    press(c, r, CRAFT | SPRINT, 0)?;
    if !c.play.station_stock(Some(i))
        || c.play.rows()[0].0 != "Station crafting"
        || !c.play.rows()[0].1.starts_with("Store")
    {
        return Err("Shift+K did not select station stock".into());
    }
    let recipe = |label: &str| {
        c.play
            .choices()
            .into_iter()
            .find(|k| {
                c.play.book.recipes[k]
                    .output
                    .id
                    .as_ref()
                    .is_some_and(|id| c.play.label(id) == label)
            })
            .ok_or_else(|| format!("Missing {label}"))
    };
    let saw = recipe("Wooden Plank")?;
    let wall = recipe("Defence Wooden Wall")?;
    let boards = c.play.book.recipes[&saw]
        .output
        .id
        .clone()
        .ok_or("Missing planks")?;
    let panel = c.play.book.recipes[&wall]
        .output
        .id
        .clone()
        .ok_or("Missing wall")?;
    choose(c, r, &saw)?;
    if !c
        .play
        .recipe_inspection()
        .is_some_and(|card| card.detail.contains("Ready 5/5"))
    {
        return Err("Preview did not see the ten stored logs".into());
    }
    inspect(c, "workshop");
    wait(c, r, 120)?;
    for _ in 0..3 {
        press(c, r, CONFIRM, 0)?;
    }
    if c.play.chests[&i].count(&logs) != 4 || c.play.work_slots().count() != 3 {
        return Err("Reserve six logs at queue entry".into());
    }
    press(c, r, SPRINT | ALTERNATE, 0)?;
    press(c, r, NEXT, 0)?;
    inspect(c, "reserved");
    wait(c, r, 135)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.chests[&i].count(&logs) != 6 || c.play.work_slots().count() != 2 {
        return Err("Missing station refund".into());
    }
    inspect(c, "refunded");
    wait(c, r, 95)?;
    press(c, r, BACK, 0)?;
    for (n, label) in [(1, "first-run"), (2, "second-run")] {
        let ticks = c.play.work.as_ref().ok_or("Lost board job")?.ticks;
        wait(c, r, ticks - 1)?;
        if c.play.chests[&i].count(&boards) != 4 * (n - 1) {
            return Err("Early station payment".into());
        }
        wait(c, r, 1)?;
        if c.play.chests[&i].count(&boards) != 4 * n || !c.play.hero.bag.slots.is_empty() {
            return Err("Boards did not reach the workbench".into());
        }
        inspect(c, label);
        wait(c, r, 85)?;
    }
    choose(c, r, &wall)?;
    press(c, r, CONFIRM, 0)?;
    let ticks = c.play.work.as_ref().ok_or("No wall order")?.ticks;
    wait(c, r, ticks / 2)?;
    inspect(c, "wall");
    wait(c, r, ticks - ticks / 2)?;
    if c.play.chests[&i].count(&panel) != 1
        || c.play.chests[&i].count(&boards) != 3
        || c.play.chests[&i].count(&logs) != 6
        || !c.play.hero.bag.slots.is_empty()
    {
        return Err("Station inventory mismatch".into());
    }
    press(c, r, BACK, 0)?;
    press(c, r, ALTERNATE, 0)?;
    choose(c, r, &panel)?;
    inspect(c, "finished");
    wait(c, r, 125)?;
    press(c, r, SPRINT | CONFIRM, 0)?;
    if c.play.chests[&i].count(&panel) != 0 || c.play.hero.bag.count(&panel) != 1 {
        return Err("Station withdrawal failed".into());
    }
    inspect(c, "withdrawn");
    wait(c, r, 100)?;
    press(c, r, BACK, 0)?;
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper mount"]
fn production_tour_replays_refund_and_delivery() -> Result<(), String> {
    verify_stops(
        "1867",
        &[
            "workshop",
            "reserved",
            "refunded",
            "first-run",
            "wall",
            "finished",
            "withdrawn",
        ],
        |c, f| production_tour(c, f),
    )
}

#[test]
#[ignore = "requires mounted project"]
fn partial_batch_walk_restores_and_refunds_only_unfinished_work() -> Result<(), String> {
    verify_stops(
        "1867",
        &["paid-batches", "first-release", "partial-refund"],
        |c, inspect| {
            let mut tape = vec![];
            let r = &mut |cmd| tape.push(cmd);
            let i = approach(c, r, 129)?;
            press(c, r, INTERACT, 0)?;
            press(c, r, CRAFT | SPRINT, 0)?;
            let log = c.play.chests[&i]
                .slots
                .iter()
                .find(|v| c.play.label(&v.item_id) == "Wooden Log")
                .ok_or("Missing stored logs")?
                .item_id
                .clone();
            let recipe = c
                .play
                .choices()
                .into_iter()
                .find(|k| {
                    c.play.book.recipes[k]
                        .output
                        .id
                        .as_ref()
                        .is_some_and(|id| c.play.label(id) == "Wooden Plank")
                })
                .ok_or("Missing recipe")?;
            let row = &c.play.book.recipes[&recipe];
            let output = row.output.id.clone().ok_or("Missing output")?;
            let expected_xp = row.xp.iter().map(|v| v.value).sum::<f64>();
            let xp = |c: &Campaign| c.play.hero.xp.values().sum::<f64>();
            let before = xp(c);
            choose(c, r, &recipe)?;
            press(c, r, SPRINT | CONFIRM, 0)?;
            press(c, r, 0, 4)?;
            assert_eq!(c.play.chests[&i].count(&log), 0);
            inspect(c, "paid-batches");
            press(c, r, SPRINT | ALTERNATE, 0)?;
            wait(c, r, 598)?;
            assert_eq!(c.play.chests[&i].count(&output), 0);
            assert_eq!(xp(c), before);
            wait(c, r, 1)?;
            assert_eq!(c.play.chests[&i].count(&output), 4);
            assert_eq!(xp(c), before + expected_xp);
            assert!(c.play.rows()[1].1.contains("x16 · next 5.0s"));
            inspect(c, "first-release");
            wait(c, r, 100)?;
            press(c, r, CONFIRM, 0)?;
            assert!(c.play.work.is_none());
            assert_eq!(c.play.chests[&i].count(&output), 4);
            assert_eq!(c.play.chests[&i].count(&log), 8);
            assert_eq!(xp(c), before + expected_xp);
            inspect(c, "partial-refund");
            wait(c, r, 60)?;
            assert_eq!(c.verify_replay(&c.export_replay()?)?.digest(), c.digest());
            Ok(tape)
        },
    )
}
