// SPDX-License-Identifier: MPL-2.0
//! From ten station logs, queue sawing and a downstream wall order. A single
//! cancellation must leave precisely enough materials for the later slot.
use super::workshop::{choose, wait};
use super::*;
use crate::hyper::session::{ALTERNATE, CONFIRM, NEXT, SPRINT};

pub fn queue_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1867 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Crafting".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    approach(c, r, 129)?;
    press(c, r, ALTERNATE, 0)?;
    let logs = c
        .play
        .choices()
        .into_iter()
        .find(|id| c.play.label(id) == "Wooden Log")
        .ok_or("No stock")?;
    choose(c, r, &logs)?;
    press(c, r, CONFIRM, 0)?;
    press(c, r, BACK, 0)?;
    press(c, r, INTERACT, 0)?;
    let recipe = |label: &str| {
        c.play
            .choices()
            .into_iter()
            .find(|k| {
                c.play.book.recipes[k]
                    .output
                    .id
                    .as_ref()
                    .is_some_and(|i| c.play.label(i) == label)
            })
            .ok_or_else(|| format!("Missing {label}"))
    };
    let saw = recipe("Wooden Plank")?;
    let wall = recipe("Defence Wooden Wall")?;
    let planks = c.play.book.recipes[&saw]
        .output
        .id
        .clone()
        .ok_or("Planks")?;
    let finished = c.play.book.recipes[&wall].output.id.clone().ok_or("Wall")?;
    let before = c.play.hero.bag.clone();
    let xp = c.play.hero.xp.clone();
    choose(c, r, &saw)?;
    for _ in 0..5 {
        press(c, r, CONFIRM, 0)?;
    }
    choose(c, r, &wall)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.work_slots().count() != 6 {
        return Err(format!("No chain: {}", c.play.feedback_text()));
    }
    press(c, r, CONFIRM, 0)?;
    if c.play.feedback != "Crafting queue full" {
        return Err("Capacity not enforced".into());
    }
    press(c, r, SPRINT | ALTERNATE, 0)?;
    if c.play.menu != Menu::Queue(false) {
        return Err("Queue panel missing".into());
    }
    inspect(c, "six-orders");
    wait(c, r, 130)?;
    press(c, r, NEXT, 0)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.work_slots().count() != 5 || c.play.hero.bag != before || c.play.hero.xp != xp {
        return Err("Cancellation changed resources".into());
    }
    inspect(c, "one-cancelled");
    wait(c, r, 120)?;
    press(c, r, SPRINT | CONFIRM, 0)?;
    if c.play.menu != Menu::Queue(true) {
        return Err("Clear was not armed".into());
    }
    inspect(c, "clear-prompt");
    wait(c, r, 110)?;
    press(c, r, BACK, 0)?;
    if c.play.menu != Menu::Queue(false) {
        return Err("Prompt not cancelled".into());
    }
    for n in 1..=4 {
        let ticks = c
            .play
            .work
            .as_ref()
            .filter(|w| w.recipe == saw)
            .ok_or("Lost saw order")?
            .ticks;
        wait(c, r, ticks)?;
        if c.play.hero.bag.count(&planks) != 4 * n || c.play.hero.bag.count(&logs) != 10 - 2 * n {
            return Err("Bad order payment".into());
        }
        if n == 1 {
            inspect(c, "first-batch");
        }
    }
    let ticks = c
        .play
        .work
        .as_ref()
        .filter(|w| w.recipe == wall)
        .ok_or("Missing dependent job")?
        .ticks;
    inspect(c, "wall-ready");
    wait(c, r, ticks)?;
    if c.play.hero.bag.count(&planks) != 11
        || c.play.hero.bag.count(&finished) != 1
        || c.play.work.is_some()
        || c.play.hero.xp == xp
    {
        return Err("Wrong queue outcome".into());
    }
    inspect(c, "wall-made");
    wait(c, r, 150)?;
    Ok(tape)
}
#[test]
#[ignore = "requires local Hyper mount"]
fn queue_tour_reloads_at_confirmation_and_rollover() -> Result<(), String> {
    verify_stops(
        "1867",
        &[
            "six-orders",
            "clear-prompt",
            "first-batch",
            "wall-ready",
            "wall-made",
        ],
        |c, i| queue_tour(c, i),
    )
}
