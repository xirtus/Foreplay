// SPDX-License-Identifier: MPL-2.0
//! An empty-bag trip through the LI_Crafting station store and two new surface types.
use super::workshop::{choose, open_station, stop_station, wait};
use super::*;
use crate::hyper::session::{ALTERNATE, BUILD, CONFIRM};

pub fn builder_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1867 || !c.play.hero.bag.slots.is_empty() {
        return Err("requires new LI_Crafting campaign".into());
    }
    let mut tape = vec![];
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    inspect(c, "arrival");
    for (e, label) in [(144, "fiber"), (137, "bundle")] {
        let i = approach(c, r, e)?;
        press(c, r, INTERACT, 0)?;
        if !c.play.taken(c.play.objects[i].node) {
            return Err("fiber unavailable".into());
        }
        inspect(c, label);
        wait(c, r, 75)?;
    }
    approach(c, r, 129)?;
    press(c, r, ALTERNATE, 0)?;
    let logs = c
        .play
        .choices()
        .into_iter()
        .find(|id| c.play.label(id) == "Wooden Log")
        .ok_or_else(|| format!("workbench supplies {:?}", c.play.rows()))?;
    choose(c, r, &logs)?;
    inspect(c, "supplies");
    wait(c, r, 150)?;
    press(c, r, CONFIRM, 0)?;
    press(c, r, BACK, 0)?;
    press(c, r, INTERACT, 0)?;
    let key = c
        .play
        .choices()
        .into_iter()
        .find(|id| {
            c.play.book.recipes[id]
                .output
                .id
                .as_ref()
                .is_some_and(|k| c.play.label(k) == "Wooden Plank")
        })
        .ok_or("missing plank recipe")?;
    choose(c, r, &key)?;
    press(c, r, ALTERNATE, 0)?;
    let work = c
        .play
        .work
        .as_ref()
        .ok_or_else(|| format!("work order: {}", c.play.status()))?;
    let ticks = work.ticks;
    inspect(c, "batch");
    wait(c, r, ticks)?;
    press(c, r, BACK, 0)?;
    let origin = c.arrival().position;
    walk(c, r, origin, None)?;
    // Approach the exposed collision face near the entrance using normal walking inputs.
    let wall = origin + Vec3::new(1.53, 0., 0.455);
    for _ in 0..300 {
        let dir = (wall - c.player.position).with_y(0.);
        if dir.length() < 0.04 {
            break;
        }
        let f = c.player.forward().with_y(0.).normalize();
        let v = dir.clamp_length_max(0.36);
        tick(
            c,
            r,
            Command {
                movement: [v.dot(f.cross(Vec3::Y)), 0., v.dot(f)],
                ..Default::default()
            },
        )?;
    }
    wait(c, r, 25)?;
    for (name, yaw, label, stop) in [
        (
            "Picture Frame",
            std::f32::consts::FRAC_PI_3,
            "mount",
            "frame",
        ),
        (
            "Defence Wooden Wall",
            std::f32::consts::PI,
            "curve",
            "fence",
        ),
    ] {
        let plan = c
            .play
            .build_choices()
            .into_iter()
            .find(|k| c.play.build_row(k).0 == name)
            .ok_or("missing plan")?;
        let before = c.play.hero.bag.clone();
        let a = yaw - c.player.yaw;
        tick(
            c,
            r,
            Command {
                look: [a.sin().atan2(a.cos()), 0.],
                ..Default::default()
            },
        )?;
        press(c, r, BUILD, 0)?;
        choose(c, r, &plan)?;
        if stop == "fence" {
            for _ in 0..2 {
                press(c, r, ALTERNATE, 0)?;
            }
        }
        for _ in 0..48 {
            if c.play.can_place(&plan) {
                break;
            }
            tick(
                c,
                r,
                Command {
                    look: [std::f32::consts::TAU / 48., 0.],
                    ..Default::default()
                },
            )?;
        }
        if !c.play.can_place(&plan) {
            return Err(format!(
                "{} {:?} {:?}",
                name,
                c.player.position,
                c.play.build_row(&plan)
            ));
        }
        inspect(c, label);
        wait(c, r, 120)?;
        press(c, r, CONFIRM, 0)?;
        if c.play.build_draws().len() != if stop == "frame" { 1 } else { 7 } {
            return Err(format!("build failed {}", c.play.status()));
        }
        for cost in &c.play.book.building[&plan] {
            let id = cost.id.as_deref().ok_or("unresolved cost")?;
            if before.count(id) != c.play.hero.bag.count(id) + cost.quantity {
                return Err("incorrect cost".into());
            }
        }
        inspect(c, stop);
        wait(c, r, 180)?;
    }
    Ok(tape)
}
#[test]
#[ignore = "requires private Hyper mount"]
fn builder_tour_controls_and_resume() -> Result<(), String> {
    verify_stops(
        "1867",
        &["batch", "frame", "curve", "fence"],
        |c, inspect| builder_tour(c, inspect),
    )
}

/// Produce the next station's materials using the first one just built.
/// Both stations begin empty. No direct world edits or resource grants.
pub fn foundry_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use crate::hyper::session::SPRINT;
    if c.tick != 0 || c.arrival().level != 1867 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Crafting".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    for (e, label) in [(144, "fiber"), (150, "fuel"), (151, "ore")] {
        let i = approach(c, r, e)?;
        press(c, r, INTERACT, 0)?;
        if !c.play.taken(c.play.objects[i].node) {
            return Err("Resource unavailable".into());
        }
        inspect(c, label);
        wait(c, r, 70)?;
    }
    approach(c, r, 129)?;
    press(c, r, ALTERNATE, 0)?;
    inspect(c, "materials");
    wait(c, r, 105)?;
    for _ in 0..2 {
        press(c, r, CONFIRM, 0)?;
    }
    press(c, r, BACK, 0)?;
    let origin = c.arrival().position;
    walk(c, r, origin, None)?;
    for (stage, (name, product, label, finish)) in [
        ("Workbench", "Wooden Plank", "workbench", "planks"),
        ("Smelter", "Iron Ingot", "smelter", "ingot"),
    ]
    .into_iter()
    .enumerate()
    {
        if stage != 0 {
            tick(
                c,
                r,
                Command {
                    look: [std::f32::consts::PI, 0.],
                    ..Default::default()
                },
            )?;
        }
        let plan = c
            .play
            .build_choices()
            .into_iter()
            .find(|k| c.play.build_row(k).0 == name)
            .ok_or("Missing plan")?;
        press(c, r, BUILD, 0)?;
        choose(c, r, &plan)?;
        for _ in 0..48 {
            if c.play.can_place(&plan) {
                break;
            }
            tick(
                c,
                r,
                Command {
                    look: [std::f32::consts::TAU / 48., 0.],
                    ..Default::default()
                },
            )?;
        }
        if !c.play.can_place(&plan) {
            return Err(format!("{name}: {:?}", c.play.build_row(&plan)));
        }
        let i = c.play.generated_index();
        inspect(c, if stage == 0 { "plan" } else { "second-plan" });
        wait(c, r, 120)?;
        press(c, r, CONFIRM, 0)?;
        wait(c, r, 15)?;
        if !matches!(c.play.objects.get(i).map(|o| &o.kind), Some(Kind::Bench(_))) {
            return Err(format!("No generated bench: {}", c.play.status()));
        }
        for _ in 0..70 {
            if c.play.near == Some(i) {
                break;
            }
            tick(
                c,
                r,
                Command {
                    movement: [0., 0., 0.45],
                    ..Default::default()
                },
            )?;
        }
        wait(c, r, 25)?;
        if c.play.near != Some(i) {
            return Err(format!(
                "Aim failed {name} {:?} {:?}",
                c.player.position, c.play.objects[i].pos
            ));
        }
        inspect(c, label);
        wait(c, r, 130)?;
        open_station(c, r, i, true)?;
        if c.play.menu != Menu::Craft(Some(i)) {
            return Err("Wrong station".into());
        }
        let recipe = c
            .play
            .choices()
            .into_iter()
            .find(|id| {
                c.play.book.recipes[id]
                    .output
                    .id
                    .as_ref()
                    .is_some_and(|k| c.play.label(k) == product)
            })
            .ok_or("Product unavailable")?;
        let id = c.play.book.recipes[&recipe]
            .output
            .id
            .clone()
            .ok_or("Output")?;
        choose(c, r, &recipe)?;
        press(c, r, CONFIRM, 0)?;
        let work = c
            .play
            .work
            .as_ref()
            .ok_or_else(|| format!("No work: {}", c.play.status()))?;
        let ticks = work.ticks;
        wait(c, r, ticks / 2)?;
        inspect(c, if stage == 0 { "saw" } else { "smelt" });
        wait(c, r, ticks - ticks / 2)?;
        if c.play.hero.bag.count(&id) != c.play.book.recipes[&recipe].output.quantity {
            return Err("Wrong product".into());
        }
        inspect(c, finish);
        wait(c, r, 125)?;
        stop_station(c, r)?;
        press(c, r, BACK, 0)?;
        if stage == 1 {
            press(c, r, ALTERNATE, 0)?;
            if c.play.menu != Menu::Storage(i, true)
                || !c.play.chests[&i].slots.is_empty()
                || c.play.chests[&i].max_slots != 6
            {
                return Err("Wrong station store".into());
            }
            choose(c, r, &id)?;
            press(c, r, SPRINT | CONFIRM, 0)?;
            press(c, r, ALTERNATE, 0)?;
            if c.play.chests[&i].count(&id) != 1 || c.play.hero.bag.count(&id) != 0 {
                return Err("Deposit failed".into());
            }
            inspect(c, "stocked");
            wait(c, r, 150)?;
            press(c, r, BACK, 0)?;
        }
    }
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn built_stations_keep_orders_and_stores() -> Result<(), String> {
    verify_stops("1867", &["saw", "planks", "smelt", "stocked"], |c, i| {
        foundry_tour(c, i)
    })
}

/// Compare two portions from the same cooking batch in a backpack and a
/// newly built preserving bin. No clock skipping or material grants.
pub fn pantry_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use crate::hyper::session::{NEXT, SPRINT};
    if c.tick != 0 || c.arrival().level != 1867 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Crafting".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let i = approach(c, r, 133)?;
    press(c, r, INTERACT, 0)?;
    if !c.play.taken(c.play.objects[i].node) {
        return Err("Food unavailable".into());
    }
    inspect(c, "provisions");
    wait(c, r, 110)?;
    approach(c, r, 129)?;
    press(c, r, ALTERNATE, 0)?;
    let logs = c
        .play
        .choices()
        .into_iter()
        .find(|id| c.play.label(id) == "Wooden Log")
        .ok_or("No logs")?;
    choose(c, r, &logs)?;
    press(c, r, CONFIRM, 0)?;
    press(c, r, BACK, 0)?;
    for (name, label) in [("Wooden Plank", "sawing"), ("Cooked Meat", "cooking")] {
        if name == "Cooked Meat" {
            let i = approach(c, r, 119)?;
            open_station(c, r, i, false)?;
        } else {
            press(c, r, INTERACT, 0)?;
        }
        let key = c
            .play
            .choices()
            .into_iter()
            .find(|k| {
                c.play.book.recipes[k]
                    .output
                    .id
                    .as_ref()
                    .is_some_and(|id| c.play.label(id) == name)
            })
            .ok_or_else(|| format!("Missing {name}: {:?}", c.play.rows()))?;
        choose(c, r, &key)?;
        press(c, r, CONFIRM | SPRINT, 0)?;
        press(c, r, NEXT | SPRINT, 0)?;
        press(c, r, CONFIRM, 0)?;
        let ticks = c
            .play
            .work
            .as_ref()
            .filter(|w| w.batches == 2)
            .ok_or_else(|| format!("Batch {name}: {}", c.play.status()))?
            .ticks;
        wait(c, r, ticks / 2)?;
        inspect(c, label);
        wait(c, r, ticks - ticks / 2)?;
        stop_station(c, r)?;
        press(c, r, BACK, 0)?;
    }
    let origin = c.arrival().position;
    walk(c, r, origin, None)?;
    let plan = c
        .play
        .build_choices()
        .into_iter()
        .find(|k| c.play.build_row(k).0 == "Preserving Bin")
        .ok_or("No preserving plan")?;
    press(c, r, BUILD, 0)?;
    choose(c, r, &plan)?;
    for _ in 0..48 {
        if c.play.can_place(&plan) {
            break;
        }
        tick(
            c,
            r,
            Command {
                look: [std::f32::consts::TAU / 48., 0.],
                ..Default::default()
            },
        )?;
    }
    if !c.play.can_place(&plan) {
        return Err(format!("Bin placement: {:?}", c.play.build_row(&plan)));
    }
    inspect(c, "pantry-plan");
    wait(c, r, 120)?;
    press(c, r, CONFIRM, 0)?;
    wait(c, r, 15)?;
    let node = *c
        .play
        .supplies
        .built_bins
        .first()
        .ok_or_else(|| format!("No bin: {}", c.play.status()))?;
    let i = c
        .play
        .objects
        .iter()
        .position(|o| o.node == node)
        .ok_or("Bin interaction missing")?;
    for _ in 0..70 {
        if c.play.near == Some(i) {
            break;
        }
        tick(
            c,
            r,
            Command {
                movement: [0., 0., 0.45],
                ..Default::default()
            },
        )?;
    }
    press(c, r, INTERACT, 0)?;
    if c.play.menu != Menu::Storage(i, true) {
        return Err(format!("Bin unreachable: {}", c.play.action()));
    }
    let id = c
        .play
        .choices()
        .into_iter()
        .find(|k| c.play.label(k) == "Cooked Meat")
        .ok_or("No food")?;
    choose(c, r, &id)?;
    press(c, r, SPRINT | CONFIRM, 0)?;
    if c.play.hero.bag.count(&id) != 1 || c.play.chests[&i].count(&id) != 1 {
        return Err("Split not committed".into());
    }
    wait(c, r, 2100)?;
    inspect(c, "carried");
    wait(c, r, 185)?;
    press(c, r, ALTERNATE, 0)?;
    let bag = c
        .play
        .food
        .freshness(None, &id)
        .ok_or("No backpack timer")?;
    let stored = c
        .play
        .food
        .freshness(Some(node), &id)
        .ok_or("No bin timer")?;
    if stored <= bag {
        return Err(format!("No preservation benefit {stored} vs {bag}"));
    }
    inspect(c, "preserved");
    wait(c, r, 210)?;
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn pantry_tour_restores_both_ages() -> Result<(), String> {
    verify_stops(
        "1867",
        &["cooking", "pantry-plan", "carried", "preserved"],
        |c, i| pantry_tour(c, i),
    )
}
