// SPDX-License-Identifier: MPL-2.0
//! Walk LI_Vendors buying one wearable container and placed stock. Only
//! Campaign commands modify the inventory, equipment and clocks.
use super::field::{item, markets};
use super::workshop::{choose, wait};
use super::*;
use crate::hyper::session::{ALTERNATE, CONFIRM, INVENTORY, SPRINT};

pub fn pack_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0
        || c.arrival().level != 1873
        || !c.play.hero.bag.slots.is_empty()
        || c.play.pack_source() == 0
    {
        return Err("Start at LI_Vendors with the backpack mount".into());
    }
    let mut tape = Vec::new();
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    let limit = c.play.hero.bag.max_weight;
    markets(
        c,
        r,
        &mut inspect,
        &[
            (124, "tanner", &[("Backpack", "equipped")]),
            (119, "general", &[("Wooden_Log", "")]),
            (117, "fisher", &[("Raw_Fish", "")]),
            (126, "woodcutter", &[("Wooden_Log", "")]),
        ],
    )?;
    let bag = item(c, "Backpack")?;
    let log = item(c, "Wooden_Log")?;
    let fish = item(c, "Raw_Fish")?;
    let capacity = c.play.hero.bag.max_weight;
    let stocked = c.play.hero.bag.current_weight(&c.play.book.catalog);
    let age = c.play.food.carried_condition(&fish);
    if capacity != limit + 100. || c.play.hero.bag.count(&log) != 2 || age >= 1. {
        return Err("Missing supplies".into());
    }
    press(c, r, INVENTORY, 0)?;
    choose(c, r, &bag)?;
    press(c, r, ALTERNATE, 0)?;
    if c.play.shortcut(&bag) != Some(1) {
        return Err("Pin failed".into());
    }
    press(c, r, ALTERNATE | SPRINT, 0)?;
    choose(c, r, &log)?;
    if !c
        .play
        .backpack_panel()
        .is_some_and(|p| p.deposit && p.cells.is_empty())
    {
        return Err("Pack did not open".into());
    }
    inspect(c, "open");
    wait(c, r, 85)?;
    press(c, r, CONFIRM | SPRINT, 0)?;
    if c.play.pack.stock.count(&log) != 1 || c.play.hero.bag.count(&log) != 1 {
        return Err("One log failed".into());
    }
    inspect(c, "timber");
    wait(c, r, 90)?;
    choose(c, r, &log)?;
    press(c, r, CONFIRM, 0)?;
    choose(c, r, &fish)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.hero.bag.count(&fish) != 0
        || c.play.pack.stock.count(&log) != 2
        || c.play.pack.stock.count(&fish) != 1
        || !c
            .play
            .backpack_panel()
            .is_some_and(|p| p.cells.len() == 2 && p.cells.iter().any(|c| c.freshness.is_some()))
    {
        return Err("Pack did not receive both products".into());
    }
    inspect(c, "packed");
    wait(c, r, 180)?;
    press(c, r, BACK, 0)?;
    press(c, r, INVENTORY, 0)?;
    choose(c, r, &bag)?;
    press(c, r, CONFIRM, 0)?;
    if !c.play.hero.equipped().values().any(|id| *id == bag)
        || c.play.shortcut(&bag) != Some(1)
        || !c.play.status().contains("Empty the backpack")
    {
        return Err(format!("Filled pack guard: {}", c.play.status()));
    }
    inspect(c, "guarded");
    wait(c, r, 125)?;
    press(c, r, ALTERNATE | SPRINT, 0)?;
    press(c, r, ALTERNATE, 0)?;
    press(c, r, ALTERNATE, 0)?;
    choose(c, r, &fish)?;
    inspect(c, "take");
    wait(c, r, 115)?;
    press(c, r, CONFIRM, 0)?;
    choose(c, r, &log)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.pack.packed()
        || c.play.hero.bag.count(&log) != 2
        || c.play.hero.bag.count(&fish) != 1
        || c.play.food.carried_condition(&fish) >= age
        || c.play.hero.bag.current_weight(&c.play.book.catalog) != stocked
        || c.play.hero.bag.max_weight != capacity
    {
        return Err("Weight, freshness or stack mismatch".into());
    }
    press(c, r, BACK, 0)?;
    press(c, r, INVENTORY, 0)?;
    choose(c, r, &bag)?;
    inspect(c, "returned");
    wait(c, r, 90)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.hero.bag.count(&bag) != 1 || c.play.hero.bag.max_weight != limit {
        return Err("Could not take off empty backpack".into());
    }
    inspect(c, "stowed");
    wait(c, r, 120)?;
    press(c, r, BACK, 0)?;
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper"]
fn pack_walk_with_mid_transfer_checkpoints() -> Result<(), String> {
    verify_stops(
        "1873",
        &[
            "open", "timber", "packed", "guarded", "take", "returned", "stowed",
        ],
        |c, i| pack_tour(c, i),
    )
}
