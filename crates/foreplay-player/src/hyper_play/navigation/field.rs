// SPDX-License-Identifier: MPL-2.0
//! LI_Vendors to LI_Crafting. Walk, trade, equip, cook and saw with the same
//! 120 Hz commands as the player. The script never grants inventory or warps.
use super::workshop::{choose, open_station, stop_station, wait};
use super::*;
use crate::hyper::session::{CONFIRM, INVENTORY};
use foreplay_ir::IrValue;

pub(super) fn visit(
    c: &mut Campaign,
    record: &mut dyn FnMut(Command),
    level: i64,
    export: i64,
) -> Result<usize, String> {
    let index = c
        .play
        .objects
        .iter()
        .position(|o| {
            let n = &c.world.scene.nodes[&o.node].properties;
            n.get("package_id") == Some(&IrValue::I64(level))
                && n.get("export_id") == Some(&IrValue::I64(export))
        })
        .ok_or_else(|| format!("missing field stop {level}/{export}"))?;
    let o = &c.play.objects[index];
    walk(c, record, o.pos, Some(o.node)).map_err(|e| format!("{level}/{export}: {e}"))?;
    if c.play.near != Some(index) {
        return Err(format!("wrong prompt at {level}/{export}"));
    }
    Ok(index)
}

pub(super) fn item(c: &Campaign, name: &str) -> Result<String, String> {
    c.play
        .bindings
        .labels
        .iter()
        .find_map(|(k, v)| (v == name).then(|| k.clone()))
        .ok_or_else(|| format!("missing field resource {name}"))
}

pub(super) type Stop<'a> = (i64, &'a str, &'a [(&'a str, &'a str)]);
pub(super) fn markets(
    c: &mut Campaign,
    r: &mut dyn FnMut(Command),
    inspect: &mut impl FnMut(&Campaign, &str),
    visits: &[Stop<'_>],
) -> Result<u32, String> {
    let coin = approach(c, r, 106)?;
    let Kind::Pickup(currency, mut cash) = c.play.objects[coin].kind.clone() else {
        return Err("currency missing".into());
    };
    press(c, r, INTERACT, 0)?;
    if cash != 3000 || c.play.hero.bag.count(&currency) != cash {
        return Err("invalid funding".into());
    }
    inspect(c, "coins");
    wait(c, r, 72)?;
    let mut budget = 0u32;
    for (_, _, purchases) in visits {
        for (name, _) in *purchases {
            budget += c.play.unit_price(&item(c, name)?, false);
        }
    }
    if budget > cash {
        // The adjacent smaller purse in LI_Vendors funds the full set.
        let second = approach(c, r, 108)?;
        let Kind::Pickup(ref id, amount) = c.play.objects[second].kind else {
            return Err("missing additional purse".into());
        };
        if *id != currency || amount != 2000 {
            return Err("unexpected additional purse".into());
        }
        press(c, r, INTERACT, 0)?;
        cash += amount;
        if c.play.hero.bag.count(&currency) != cash {
            return Err("additional purse not collected".into());
        }
    }
    let mut previous: Option<String> = None;
    for &(export, label, purchases) in visits {
        let shop = visit(c, r, 1873, export)?;
        press(c, r, INTERACT, 0)?;
        if c.play.menu != Menu::Market(shop, false) {
            return Err(format!("missing {label} market"));
        }
        inspect(c, label);
        wait(c, r, 75)?;
        for &(name, _) in purchases {
            let id = item(c, name)?;
            choose(c, r, &id)?;
            let count = c.play.hero.bag.count(&id);
            let stock = c.play.shops[&shop].count(&id);
            let price = c.play.unit_price(&id, false);
            cash = cash.checked_sub(price).ok_or("insufficient currency")?;
            wait(c, r, 40)?;
            press(c, r, CONFIRM, 0)?;
            if c.play.hero.bag.count(&id) != count + 1
                || c.play.hero.bag.count(&currency) != cash
                || c.play.shops[&shop].count(&id) + 1 != stock
            {
                return Err(format!("{label} sale failed: {}", c.play.status()));
            }
        }
        press(c, r, BACK, 0)?;
        for &(name, stamp) in purchases {
            if stamp.is_empty() {
                continue;
            }
            let id = item(c, name)?;
            press(c, r, INVENTORY, 0)?;
            choose(c, r, &id)?;
            wait(c, r, 55)?;
            press(c, r, CONFIRM, 0)?;
            press(c, r, BACK, 0)?;
            if let Some(tool) = c.play.field_tools.get(&id) {
                if c.play.field_tool().is_none_or(|t| t.mesh != tool.mesh)
                    || c.play.hero.equipped().len() != 1
                    || previous
                        .as_ref()
                        .is_some_and(|k| c.play.hero.bag.count(k) != 1)
                {
                    return Err(format!("tool swap failed at {stamp}"));
                }
                previous = Some(id);
            } else if !c.play.accessories.contains_key(&id)
                || !c.play.hero.equipped().values().any(|k| k == &id)
            {
                return Err(format!("accessory failed at {stamp}"));
            }
            wait(c, r, 35)?;
            inspect(c, stamp);
            wait(c, r, 124)?;
        }
    }
    Ok(cash)
}

/// LI_Vendors. Collect enough placed coins to pay both merchants.
pub fn outfitter_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0
        || c.arrival().level != 1873
        || !c.play.hero.bag.slots.is_empty()
        || c.play.accessories.len() != 7
    {
        return Err("requires fresh LI_Vendors and the accessories overlay".into());
    }
    let mut tape = vec![];
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    let weight = c.play.hero.bag.max_weight;
    let cash = markets(
        c,
        r,
        &mut inspect,
        &[
            (
                124,
                "tanner",
                &[("Backpack", "pack"), ("Cowboy_Hat", "hat")],
            ),
            (
                122,
                "jeweler",
                &[("Silver_Ring", "ring"), ("Silver_Necklace", "necklace")],
            ),
        ],
    )?;
    let expected = if c.play.market_active() { 735 } else { 157 };
    if cash != expected
        || c.play.worn_accessories().count() != 4
        || c.play.hero.bag.max_weight != weight + 100.
    {
        return Err(format!("outfitter balance or loadout mismatch: {cash}"));
    }
    walk(c, r, c.arrival().position, None)?;
    inspect(c, "outfit");
    wait(c, r, 110)?;
    Ok(tape)
}

pub fn field_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0
        || c.arrival().level != 1873
        || !c.play.hero.bag.slots.is_empty()
        || c.play.field_tools.len() != 4
    {
        return Err("requires fresh LI_Vendors and the field-tools overlay".into());
    }
    let mut tape = vec![];
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    markets(
        c,
        r,
        &mut inspect,
        &[
            (
                116,
                "farmer",
                &[
                    ("Watering_Can", "can"),
                    ("Fertilizer", "fertilizer"),
                    ("Plant_Cure", "cure"),
                ][..],
            ),
            (119, "general", &[("Wooden_Log", "")][..]),
            (
                117,
                "fisher",
                &[("Fishing_Rod", "rod"), ("Raw_Fish", "")][..],
            ),
            (126, "woodcutter", &[("Wooden_Log", "")][..]),
        ],
    )?;
    for (station, label, output, stamp, input, quantity) in [
        (119, "campfire", "Cooked_Fish", "cooked", "Raw_Fish", 1),
        (129, "workbench", "Wooden_Plank", "planks", "Wooden_Log", 4),
    ] {
        let bench = visit(c, r, 1867, station)?;
        open_station(c, r, bench, false)?;
        if c.play.menu != Menu::Craft(Some(bench)) {
            return Err(format!("expected {label}"));
        }
        let src = item(c, input)?;
        let dst = item(c, output)?;
        let recipe = c
            .play
            .choices()
            .into_iter()
            .find(|k| c.play.book.recipes[k].output.id.as_ref() == Some(&dst))
            .ok_or("missing field recipe")?;
        choose(c, r, &recipe)?;
        wait(c, r, 64)?;
        press(c, r, CONFIRM, 0)?;
        if c.play.work.as_ref().map(|w| w.ticks) != Some(600) {
            return Err(format!("{label} refused: {}", c.play.status()));
        }
        let held = c.play.hero.bag.clone();
        wait(c, r, 300)?;
        inspect(c, label);
        wait(c, r, 299)?;
        if held != c.play.hero.bag {
            return Err("early field payment".into());
        }
        wait(c, r, 1)?;
        if c.play.hero.bag.count(&src) != 0 || c.play.hero.bag.count(&dst) != quantity {
            return Err(format!("{label} order failed"));
        }
        stop_station(c, r)?;
        press(c, r, BACK, 0)?;
        press(c, r, INVENTORY, 0)?;
        choose(c, r, &dst)?;
        inspect(c, stamp);
        wait(c, r, 95)?;
        if station == 119 {
            press(c, r, CONFIRM, 0)?;
            if c.play.hero.bag.count(&dst) != 0 {
                return Err("meal not consumed".into());
            }
            press(c, r, BACK, 0)?;
            inspect(c, "meal");
            wait(c, r, 95)?;
        } else {
            press(c, r, BACK, 0)?;
        }
    }
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper showcase, field tools and collisions"]
fn field_route_survives_mid_order_restore() -> Result<(), String> {
    replay_route(false)
}

#[test]
#[ignore = "requires local Hyper showcase, accessories and collisions"]
fn outfitter_route_restores_worn_gear() -> Result<(), String> {
    replay_route(true)
}

#[cfg(test)]
fn replay_route(outfit: bool) -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let start = project.resolve("LI_Vendors")?.to_string();
    let open = || Campaign::open(&dir, &project, project.showcase, Some(&start));
    let mut run = open()?;
    let mut checkpoints = vec![];
    let record =
        |c: &Campaign, label: &str| checkpoints.push((c.tick, label.to_owned(), c.digest()));
    let tape = if outfit {
        outfitter_tour(&mut run, record)?
    } else {
        field_tour(&mut run, record)?
    };
    assert_eq!(checkpoints.len(), if outfit { 8 } else { 14 });
    assert_eq!(run.tick as usize, tape.len());
    assert!(run.play.walking());
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("fp-field-{nonce}")),
        "route",
    )
    .map_err(|e| e.to_string())?;
    let mut replay = open()?;
    let mut stops = checkpoints.iter().peekable();
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        replay.step(cmd)?;
        if let Some((_, label, expected)) = stops.next_if(|p| p.0 == replay.tick) {
            assert_eq!(replay.digest(), *expected, "{label}");
            if label == if outfit { "necklace" } else { "campfire" } {
                if outfit {
                    assert_eq!(replay.play.worn_accessories().count(), 4);
                } else {
                    assert_eq!(replay.play.work.as_ref().unwrap().ticks, 300);
                    assert!(replay.play.field_tool().is_some());
                }
                let held = replay.play.hero.equipped().clone();
                replay.save(&slot)?;
                let (loaded, backup) = replay.load(&slot)?;
                assert!(!backup);
                assert_eq!(loaded.digest(), replay.digest());
                assert_eq!(loaded.play.hero.equipped(), &held);
                assert_eq!(loaded.play.hero.bag, replay.play.hero.bag);
                replay = loaded;
            }
        }
    }
    assert!(stops.next().is_none());
    assert_eq!(run.digest(), replay.digest());
    println!("{} field ticks / {:016x}", run.tick, run.digest());
    Ok(())
}
