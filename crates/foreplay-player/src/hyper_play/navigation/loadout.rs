// SPDX-License-Identifier: MPL-2.0
//! Two outfits and their shortcut bars, bought at real LI_Vendors stalls.
use super::*;
use super::{
    field::{item, markets},
    workshop::{choose, wait},
};
use crate::hyper::session::{ALTERNATE, CONFIRM, INVENTORY, SPRINT};

pub fn loadout_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1873 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Vendors with empty pockets".into());
    }
    let mut tape = Vec::new();
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    markets(
        c,
        r,
        &mut inspect,
        &[
            (124, "tanner", &[("Cowboy_Hat", "")]),
            (116, "farmer", &[("Watering_Can", "")]),
            (117, "fisher", &[("Fishing_Rod", "")]),
        ],
    )?;
    let hat = item(c, "Cowboy_Hat")?;
    let can = item(c, "Watering_Can")?;
    let rod = item(c, "Fishing_Rod")?;
    let water = |c: &Campaign| {
        c.play.hero.equipped().values().any(|k| k == &can)
            && c.play.hero.equipped().values().any(|k| k == &hat)
            && c.play.shortcuts.get(&1) == Some(&can)
            && c.play.hero.bag.count(&rod) == 1
    };
    let inlet = |c: &Campaign| {
        c.play.hero.equipped().values().any(|k| k == &rod)
            && c.play.hero.bag.count(&hat) == 1
            && c.play.hero.bag.count(&can) == 1
            && c.play.shortcuts.get(&1) == Some(&rod)
    };
    press(c, r, INVENTORY, 0)?;
    choose(c, r, &hat)?;
    press(c, r, CONFIRM, 0)?;
    choose(c, r, &can)?;
    press(c, r, ALTERNATE, 0)?;
    press(c, r, CONFIRM, 0)?;
    press(c, r, SPRINT | INVENTORY, 0)?;
    press(c, r, ALTERNATE, 0)?;
    if !water(c) || c.play.active_loadout() != Some(0) {
        return Err(format!("Garden set: {}", c.play.status()));
    }
    inspect(c, "garden");
    wait(c, r, 135)?;
    press(c, r, BACK, 0)?;
    press(c, r, INVENTORY, 0)?;
    choose(c, r, &hat)?;
    press(c, r, CONFIRM, 0)?;
    choose(c, r, &can)?;
    press(c, r, ALTERNATE, 0)?;
    choose(c, r, &rod)?;
    press(c, r, ALTERNATE, 0)?;
    press(c, r, CONFIRM, 0)?;
    press(c, r, SPRINT | INVENTORY, 0)?;
    press(c, r, 0, 2)?;
    press(c, r, ALTERNATE, 0)?;
    if !inlet(c) || c.play.active_loadout() != Some(1) {
        return Err(format!("Inlet set: {}", c.play.status()));
    }
    inspect(c, "inlet");
    wait(c, r, 135)?;
    press(c, r, 0, 1)?;
    press(c, r, CONFIRM, 0)?;
    if !water(c) || c.play.active_loadout() != Some(0) {
        return Err("Lost gardening references".into());
    }
    inspect(c, "recall");
    wait(c, r, 135)?;
    press(c, r, 0, 2)?;
    press(c, r, CONFIRM, 0)?;
    press(c, r, 0, 1)?;
    press(c, r, SPRINT | ALTERNATE, 0)?;
    if !inlet(c)
        || c.play.active_loadout() != Some(1)
        || c.play.loadout_panel().is_none_or(|v| v.rows[0].saved)
    {
        return Err("Loadout clear moved items".into());
    }
    inspect(c, "clear");
    wait(c, r, 120)?;
    press(c, r, BACK, 0)?;
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn loadout_waypoint_replay() -> Result<(), String> {
    verify_stops("1873", &["garden", "inlet", "recall", "clear"], |c, i| {
        loadout_tour(c, i)
    })
}
