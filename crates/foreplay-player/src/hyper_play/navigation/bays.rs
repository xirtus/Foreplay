// SPDX-License-Identifier: MPL-2.0
//! LI_Storage, LI_LootChests and the item yard. Every inventory edit uses
//! ordinary inputs. The acceptance paths follow the mounted sign lessons.
use super::field::{item, visit};
use super::workshop::{choose, open_station, stop_station, wait};
use super::*;
use crate::hyper::session::CONFIRM;

fn start(c: &Campaign, id: u32) -> Result<(), String> {
    if c.arrival().level != id || c.tick != 0 || !c.play.hero.bag.slots.is_empty() {
        return Err(format!("Need fresh arrival {id}"));
    }
    Ok(())
}
fn open(
    c: &mut Campaign,
    r: &mut dyn FnMut(Command),
    pkg: i64,
    export: i64,
) -> Result<usize, String> {
    let i = visit(c, r, pkg, export)?;
    press(c, r, INTERACT, 0)?;
    if !matches!(c.play.menu,Menu::Storage(k,_) if k==i) {
        return Err(format!("Unable to open {pkg}/{export}"));
    }
    Ok(i)
}
fn leave(c: &mut Campaign, r: &mut dyn FnMut(Command)) -> Result<(), String> {
    wait(c, r, 95)?;
    press(c, r, BACK, 0)
}
fn move_stack(
    c: &mut Campaign,
    r: &mut dyn FnMut(Command),
    id: &str,
    count: u32,
    deposit: bool,
) -> Result<(), String> {
    let Menu::Storage(i, side) = c.play.menu else {
        return Err("Expected container".into());
    };
    if side != deposit {
        press(c, r, crate::hyper::session::ALTERNATE, 0)?;
    }
    let pair = |c: &Campaign| (c.play.chests[&i].count(id), c.play.hero.bag.count(id));
    let (before, held) = pair(c);
    choose(c, r, id)?;
    wait(c, r, 45)?;
    press(c, r, CONFIRM, 0)?;
    let (after, bag) = pair(c);
    if before + held != after + bag
        || (if deposit {
            after.checked_sub(before)
        } else {
            before.checked_sub(after)
        }) != Some(count)
    {
        return Err(format!(
            "Transfer mismatch, {} / {before} + {held} -> {after} + {bag}",
            c.play.status()
        ));
    }
    Ok(())
}

pub fn larder_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    start(c, 1872)?;
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    for (e, label, size) in [(58, "small", 12), (53, "medium", 24), (51, "large", 36)] {
        let i = open(c, r, 1872, e)?;
        if c.play.chests[&i].max_slots != size {
            return Err(format!("Invalid {label} capacity"));
        }
        inspect(c, label);
        leave(c, r)?;
    }
    let straw = item(c, "Thatch")?;
    for (e, label, store) in [
        (60, "supply", false),
        (59, "return", true),
        (55, "dynamic", true),
    ] {
        let i = open(c, r, 1872, e)?;
        if e == 55 && c.play.chests[&i].max_slots <= 24 {
            return Err("Missing dynamic creation".into());
        }
        move_stack(c, r, &straw, 20, store)?;
        inspect(c, label);
        if e == 59 {
            wait(c, r, 84)?;
            move_stack(c, r, &straw, 20, false)?;
        }
        leave(c, r)?;
    }
    let food = item(c, "Raw_Meat")?;
    let age = |c: &Campaign, i: usize| c.play.food.stored_age(c.play.objects[i].node, &food);
    let normal = open(c, r, 1872, 56)?;
    inspect(c, "fresh");
    leave(c, r)?;
    let cool = open(c, r, 1872, 49)?;
    inspect(c, "slow");
    let a = age(c, normal);
    let b = age(c, cool);
    wait(c, r, 360)?;
    if age(c, normal) != a + 1440 || age(c, cool) != b + 360 {
        return Err("Decay mismatch".into());
    }
    move_stack(c, r, &food, 1, false)?;
    leave(c, r)?;
    let dest = open(c, r, 1872, 48)?;
    if c.play.chests[&dest].max_slots != 6 || !c.play.chests[&dest].slots.is_empty() {
        return Err("Invalid inherited bin".into());
    }
    inspect(c, "bin");
    move_stack(c, r, &food, 1, true)?;
    let held = age(c, dest);
    wait(c, r, 240)?;
    if held < b + 360
        || age(c, dest) != held + 240
        || age(c, cool) != 0
        || c.play.chests[&normal].count(&food) != 1
    {
        return Err("Food clock changed during transfer".into());
    }
    inspect(c, "kept");
    leave(c, r)?;
    Ok(tape)
}

pub fn salvage_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    start(c, 1870)?;
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let currency = item(c, "Coins")?;
    let mut previous = None;
    let mut spent = None;
    for (e, label) in [
        (45, "low"),
        (46, "common"),
        (51, "medium"),
        (52, "second"),
        (48, "high"),
        (49, "coins"),
    ] {
        let i = open(c, r, 1870, e)?;
        let stock = &c.play.chests[&i];
        if stock.max_slots != 24 || previous.as_ref() == Some(stock) {
            return Err(format!("Loot mismatch {e}"));
        }
        previous = Some(stock.clone());
        let n = stock.count(&currency);
        if n > 0 {
            move_stack(c, r, &currency, n, false)?;
            spent = Some(e);
        }
        inspect(c, label);
        leave(c, r)?;
    }
    let e = spent.ok_or("No currency available")?;
    let i = open(c, r, 1870, e)?;
    if c.play.chests[&i].count(&currency) != 0 {
        return Err("Spent loot replenished".into());
    }
    press(c, r, BACK, 0)?;
    let shop = visit(c, r, 1873, 116)?;
    press(c, r, INTERACT, 0)?;
    if c.play.menu != Menu::Market(shop, false) {
        return Err("Missing farmer".into());
    }
    let seed = item(c, "Potato")?;
    choose(c, r, &seed)?;
    let price = c.play.unit_price(&seed, false);
    let held = c.play.hero.bag.count(&currency);
    let stock = c.play.shops[&shop].count(&seed);
    inspect(c, "market");
    wait(c, r, 120)?;
    press(c, r, CONFIRM, 0)?;
    if price == 0
        || c.play.hero.bag.count(&currency) + price != held
        || c.play.shops[&shop].count(&seed) + 1 != stock
        || c.play.hero.bag.count(&seed) != 1
    {
        return Err("Loot-funded trade failed".into());
    }
    inspect(c, "paid");
    leave(c, r)?;
    Ok(tape)
}

pub fn yard_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    start(c, 1866)?;
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    for (e, label, name, n) in [
        (216, "fuel", "Coal_Ore", 1),
        (217, "ore", "Iron_Ore", 1),
        (252, "timber", "Wooden_Log", 5),
    ] {
        let i = visit(c, r, 1866, e)?;
        press(c, r, INTERACT, 0)?;
        if !c.play.taken(c.play.objects[i].node) || c.play.hero.bag.count(&item(c, name)?) != n {
            return Err(format!("Missing yard pickup {label}"));
        }
        inspect(c, label);
        wait(c, r, 80)?;
    }
    // A sample ore and coal each are short of the ingot recipe (3 + 1)
    // and burner cost. Collect the placed workshop supply stacks en route.
    for (e, name, count) in [(150, "Coal_Ore", 8), (151, "Iron_Ore", 9)] {
        let id = item(c, name)?;
        let i = visit(c, r, 1867, e)?;
        let before = c.play.hero.bag.count(&id);
        press(c, r, INTERACT, 0)?;
        if !c.play.taken(c.play.objects[i].node) || c.play.hero.bag.count(&id) != before + count {
            return Err(format!("Missing workshop stock {e}"));
        }
        wait(c, r, 60)?;
    }
    for (e, label, output, complete) in [
        (127, "furnace", "Iron_Ingot", "ingot"),
        (129, "mill", "Wooden_Plank", "planks"),
    ] {
        let station = visit(c, r, 1867, e)?;
        open_station(c, r, station, true)
            .map_err(|err| format!("1867/{e}: {err}, {}", c.play.action()))?;
        let id = item(c, output)?;
        let recipe = c
            .play
            .choices()
            .into_iter()
            .find(|k| c.play.book.recipes[k].output.id.as_ref() == Some(&id))
            .ok_or("Missing workshop recipe")?;
        choose(c, r, &recipe)?;
        inspect(c, label);
        wait(c, r, 80)?;
        press(c, r, CONFIRM, 0)?;
        let ticks = c
            .play
            .work
            .as_ref()
            .ok_or_else(|| format!("Work failed {output}: {}", c.play.status()))?
            .ticks;
        wait(c, r, ticks)?;
        if c.play.hero.bag.count(&id) != c.play.book.recipes[&recipe].output.quantity {
            return Err(format!("Missing {output}"));
        }
        inspect(c, complete);
        stop_station(c, r)?;
        leave(c, r)?;
    }
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn inventory_bays_larder() -> Result<(), String> {
    verify_stops(
        "1872",
        &["supply", "dynamic", "slow", "bin", "kept"],
        |c, i| larder_tour(c, i),
    )
}
#[test]
#[ignore = "requires mounted Hyper"]
fn inventory_bays_salvage() -> Result<(), String> {
    verify_stops("1870", &["low", "second", "coins", "paid"], |c, i| {
        salvage_tour(c, i)
    })
}
#[test]
#[ignore = "requires mounted Hyper"]
fn inventory_bays_yard() -> Result<(), String> {
    verify_stops("1866", &["timber", "furnace", "ingot", "planks"], |c, i| {
        yard_tour(c, i)
    })
}
