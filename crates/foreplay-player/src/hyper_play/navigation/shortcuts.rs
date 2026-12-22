// SPDX-License-Identifier: MPL-2.0
//! Mirrors the LI_Hotbar example chest / AC_Inventory_Advanced, export
//! 12 and the inventory shortcut actions. Begin with an empty campaign.
use super::*;
use crate::hyper::session::{ALTERNATE, CONFIRM, INVENTORY};
use workshop::wait;

pub fn shortcuts_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1868 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Hotbar".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let chest = approach(c, emit, 12)?;
    press(c, emit, INTERACT, 0)?;
    let id = c
        .play
        .choices()
        .first()
        .ok_or("Empty shortcut chest")?
        .clone();
    if c.play.chests[&chest].count(&id) != 8 || !c.play.play.items[&id].consume {
        return Err("Changed hotbar supplies".into());
    }
    inspect(c, "contents");
    wait(c, emit, 148)?;
    press(c, emit, CONFIRM, 0)?;
    press(c, emit, BACK, 0)?;
    press(c, emit, INVENTORY, 0)?;
    if c.play.hero.bag.count(&id) != 8 || c.play.inspection().is_none_or(|x| x.0 != id) {
        return Err("Cannot inspect the withdrawn stack".into());
    }
    inspect(c, "redberry");
    wait(c, emit, 124)?;
    press(c, emit, ALTERNATE, 0)?;
    if c.play.shortcut(&id) != Some(1) {
        return Err("Unable to pin an inventory item".into());
    }
    inspect(c, "pinned");
    wait(c, emit, 106)?;
    press(c, emit, BACK, 0)?;
    wait(c, emit, 145)?;
    inspect(c, "eight");
    for remaining in (0..8).rev() {
        press(c, emit, 0, 1)?;
        wait(c, emit, 88)?;
        if c.play.hero.bag.count(&id) != remaining
            || c.play.shortcut(&id) != (remaining > 0).then_some(1)
        {
            return Err(format!("Expected {remaining} berries, {}", c.play.status()));
        }
        match remaining {
            7 => inspect(c, "used"),
            1 => inspect(c, "last-berry"),
            0 => inspect(c, "all-eaten"),
            _ => {}
        }
    }
    press(c, emit, 0, 1)?;
    if c.play.hero.bag.count(&id) != 0
        || !c.play.quick_slots().is_empty()
        || !c.play.status().contains("Slot 1 empty")
    {
        return Err("Stale quick slot after consumption".into());
    }
    inspect(c, "empty-slot");
    Ok(tape)
}
#[test]
#[ignore = "requires the local project mount"]
fn hotbar_chest_and_shortcut_restores() -> Result<(), String> {
    verify_stops(
        "1868",
        &[
            "contents",
            "redberry",
            "pinned",
            "eight",
            "used",
            "last-berry",
            "all-eaten",
            "empty-slot",
        ],
        |c, check| shortcuts_tour(c, check),
    )
}
