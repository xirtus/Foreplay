// SPDX-License-Identifier: MPL-2.0
//! Campaign control tapes. The only world queries are navigation, authored
//! actor references, menu entries and results of submitted commands.
use super::*;
use crate::hyper::session::{INVENTORY, VAULT};
use foreplay_ir::IrValue;
use foreplay_physics::expedition::Mode;
type Record<'a> = &'a mut dyn FnMut(Command);

fn completed(c: &Campaign) -> usize {
    c.play
        .play
        .quests
        .keys()
        .filter(|q| c.play.hero.completed(q))
        .count()
}
fn assert_count(c: &Campaign, count: usize) -> Result<(), String> {
    if completed(c) != count {
        return Err(format!(
            "expected {count} quests, got {} at {:?}: {}",
            completed(c),
            c.player.position,
            c.play.status()
        ));
    }
    Ok(())
}
fn owner(c: &Campaign, i: usize, level: i64) -> bool {
    c.world.scene.nodes[&c.play.objects[i].node]
        .properties
        .get("package_id")
        == Some(&IrValue::I64(level))
}
fn visit(c: &mut Campaign, r: Record, i: usize) -> Result<(), String> {
    let o = &c.play.objects[i];
    let target = o.pos;
    let node = o.node;
    walk(c, r, target, Some(node))?;
    if c.play.near != Some(i) {
        return Err(format!(
            "ambiguous interaction at {target:?}: {}",
            c.play.action()
        ));
    }
    press(c, r, INTERACT, 0)
}
fn steer(c: &mut Campaign, r: Record, d: Vec3, buttons: u32) -> Result<(), String> {
    let f = c.player.forward().with_y(0.).normalize();
    tick(
        c,
        r,
        Command {
            movement: [d.dot(f.cross(Vec3::Y)), 0., d.dot(f)],
            buttons,
            ..Default::default()
        },
    )
}
fn settle(c: &mut Campaign, r: Record, n: u32) -> Result<(), String> {
    for _ in 0..n {
        tick(c, r, Command::default())?;
    }
    Ok(())
}
/// Extend the delivery walk to all five starter quests. No map travel.
pub fn expedition_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    let mut tape = delivery_tour(c, |c, label| {
        inspect(
            c,
            if label == "end" {
                "shipment-paid"
            } else {
                label
            },
        )
    })?;
    let r: Record = &mut |cmd| tape.push(cmd);
    press(c, r, BACK, 0)?;
    for (e, label) in [
        (113, "training"),
        (83, "marker-one"),
        (84, "marker-two"),
        (112, "traverse"),
    ] {
        approach(c, r, e)?;
        inspect(c, label);
        press(c, r, INTERACT, 0)?;
        settle(c, r, 90)?;
    }
    assert_count(c, 3)?;

    // Approach the low obstacle beside the information stand. Leave a real
    // run-up and perform the vault through Expedition's normal clearance test.
    let p = c.arrival().position;
    let runup = p + Vec3::new(-12.59, -1.10, 8.51);
    walk(c, r, runup, None)?;
    for _ in 0..260 {
        let d = (runup - c.player.position).with_y(0.);
        if d.length() < 0.10 {
            break;
        }
        steer(c, r, d.normalize() * 0.30, 0)?;
    }
    settle(c, r, 30)?;
    steer(c, r, Vec3::NEG_Z, VAULT)?;
    if c.player.mode != Mode::Vaulting {
        return Err(format!("vault not accepted at {:?}", c.player.position));
    }
    inspect(c, "vault");
    settle(c, r, 110)?;
    if c.player.mode != Mode::Grounded {
        return Err("vault failed to land".into());
    }
    steer(c, r, Vec3::NEG_Z * 0.75, crate::hyper::session::JUMP)?;
    for _ in 0..100 {
        steer(c, r, Vec3::NEG_Z * 0.75, 0)?;
    }
    settle(c, r, 40)?;
    let beach = p + Vec3::new(11., -5.52, -57.);
    walk(c, r, beach, None)?;
    for _ in 0..1200 {
        steer(c, r, Vec3::NEG_Z * 0.85, 0)?;
        if c.player.mode == Mode::Swimming {
            break;
        }
    }
    if c.player.mode != Mode::Swimming {
        return Err(format!("did not reach water at {:?}", c.player.position));
    }
    assert_count(c, 4)?;
    inspect(c, "swim");
    settle(c, r, 150)?;
    for _ in 0..1200 {
        steer(c, r, Vec3::Z * 0.85, 0)?;
        if c.player.position.z >= beach.z {
            break;
        }
    }
    settle(c, r, 30)?;
    approach(c, r, 112)?;
    press(c, r, INTERACT, 0)?;
    let target = &c
        .play
        .play
        .quests
        .values()
        .flat_map(|q| &q.stages[0].objectives)
        .find(|o| o.kind == Task::Equip)
        .ok_or("no equip quest")?
        .target;
    let (i, key) = c
        .play
        .objects
        .iter()
        .enumerate()
        .find_map(|(i, o)| {
            if let Kind::Pickup(id, _) = &o.kind
                && owner(c, i, 9444)
                && c.play.bindings.tags[id].contains(target)
            {
                Some((i, id.clone()))
            } else {
                None
            }
        })
        .ok_or("missing quest pickup")?;
    visit(c, r, i)?;
    settle(c, r, 90)?;
    press(c, r, INVENTORY, 0)?;
    settle(c, r, 120)?;
    select(c, r, &key)?;
    if !c.play.hero.equipped().values().any(|id| id == &key) {
        return Err("equip failed".into());
    }
    assert_count(c, 5)?;
    inspect(c, "equipped");
    settle(c, r, 180)?;
    press(c, r, BACK, 0)?;
    Ok(tape)
}

fn travel(c: &mut Campaign, r: Record, title: &str) -> Result<(), String> {
    let arrival = c
        .atlas
        .as_ref()
        .and_then(|atlas| atlas.items.iter().find(|a| a.name == title))
        .ok_or("missing authored waypoint")?
        .arrival;
    let cmd = Command {
        arrival: Some(arrival as u32),
        ..Default::default()
    };
    c.step(cmd)?;
    r(cmd);
    if c.current != arrival {
        return Err(format!("failed arrival {title}"));
    }
    Ok(())
}

fn stock(
    c: &mut Campaign,
    r: Record,
    id: &str,
    inspect: &mut impl FnMut(&Campaign, &str),
) -> Result<(), String> {
    use crate::hyper::session::{CONFIRM, NEXT};
    let orders = c.play.play.quests[id].stages[0]
        .objectives
        .iter()
        .map(|o| (o.target.clone(), o.amount))
        .collect::<Vec<_>>();
    if orders.len() != 3 {
        return Err("expected three purchase groups".into());
    }
    for ((tag, count), label) in orders
        .into_iter()
        .zip(["order-one", "order-two", "order-three"])
    {
        for unit in 0..count {
            let (i, key) = c
                .play
                .shops
                .iter()
                .filter(|(i, _)| owner(c, **i, 1873))
                .flat_map(|(i, bag)| bag.slots.iter().map(|s| (*i, s.item_id.clone())))
                .filter(|(_, k)| {
                    c.play.bindings.tags[k].contains(&tag)
                        && c.play.play.items[k].sell
                        && c.play.book.items[k].trade.contains_key("buy")
                })
                .min_by_key(|(_, k)| c.play.unit_price(k, false))
                .ok_or("no matching stock")?;
            if c.play.menu != Menu::Market(i, false) {
                press(c, r, BACK, 0)?;
                visit(c, r, i)?;
            }
            let row = c
                .play
                .choices()
                .iter()
                .position(|k| k == &key)
                .ok_or("stock missing from menu")?;
            for _ in 0..c.play.choices().len() {
                if c.play.cursor == row {
                    break;
                }
                press(c, r, NEXT, 0)?;
            }
            if unit == 0 {
                inspect(c, label);
                settle(c, r, 180)?;
            }
            let price = &c.play.book.items[&key].trade["buy"];
            let currency = price.id.clone().ok_or("bad price")?;
            let after = c
                .play
                .hero
                .bag
                .count(&currency)
                .checked_sub(c.play.unit_price(&key, false))
                .ok_or("insufficient earnings")?;
            let before = c.play.shops[&i].count(&key);
            let held = c.play.hero.bag.count(&key);
            press(c, r, CONFIRM, 0)?;
            if c.play.hero.bag.count(&currency) != after
                || c.play.shops[&i].count(&key) + 1 != before
                || c.play.hero.bag.count(&key) != held + 1
            {
                return Err(format!("invalid trade: {}", c.play.status()));
            }
            settle(c, r, 12)?;
        }
        settle(c, r, 90)?;
    }
    press(c, r, BACK, 0)?;
    if c.play.hero.progress(id).is_none_or(|p| p.stage != 1) {
        return Err("purchases failed to satisfy collect group".into());
    }
    Ok(())
}
fn stop(c: &mut Campaign, r: Record, export: i64) -> Result<(), String> {
    let i = c
        .play
        .objects
        .iter()
        .enumerate()
        .position(|(i, o)| {
            owner(c, i, 5699)
                && c.world.scene.nodes[&o.node].properties.get("export_id")
                    == Some(&IrValue::I64(export))
        })
        .ok_or_else(|| format!("missing marker {export}"))?;
    let o = &c.play.objects[i];
    if matches!(o.kind, Kind::Area(_) | Kind::Discover(_)) {
        walk(c, r, o.pos, None)?;
    } else {
        visit(c, r, i)?;
        if !c.play.walking() {
            settle(c, r, 135)?;
            press(c, r, BACK, 0)?;
        }
    }
    Ok(())
}

/// Start at LI_Quests. Complete the discovery and chest branches, then pay
/// for the third branch at LI_Vendors via two player-visible map transfers.
pub fn quest_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5699 || !c.play.hero.bag.slots.is_empty() {
        return Err("requires fresh quest start".into());
    }
    let mut tape = vec![];
    let r: Record = &mut |cmd| tape.push(cmd);
    for (export, label) in [
        (172, "trail"),
        (168, "optional"),
        (169, "chain"),
        (148, "door"),
        (215, "guard"),
        (218, "watch"),
        (183, "court"),
        (182, "gate"),
        (184, "passage"),
        (181, "keep"),
        (208, "report"),
        (171, "search"),
        (210, "first"),
        (216, "second"),
        (217, "third"),
        (166, "chest"),
    ] {
        stop(c, r, export).map_err(|e| format!("{label}: {e}"))?;
        if export == 148 {
            settle(c, r, 320)?;
        }
        inspect(c, label);
        settle(c, r, 75)?;
        if export == 208 {
            assert_count(c, 1)?;
        }
    }
    assert_count(c, 2)?;
    let id = c
        .play
        .play
        .quests
        .iter()
        .find(|(_, q)| q.stages[0].objectives.len() == 3)
        .ok_or("market quest missing")?
        .0
        .clone();
    press(c, r, QUESTS, 0)?;
    select(c, r, &id)?;
    inspect(c, "accepted");
    settle(c, r, 200)?;
    press(c, r, BACK, 0)?;
    if c.play.hero.progress(&id).is_none() {
        return Err("could not accept purchase quest".into());
    }
    inspect(c, "earnings");
    settle(c, r, 100)?;
    travel(c, r, "Item Management")?;
    inspect(c, "market");
    stock(c, r, &id, &mut inspect)?;
    inspect(c, "paid");
    settle(c, r, 100)?;
    travel(c, r, "Exploration and Narrative")?;
    inspect(c, "return");
    for (export, label) in [
        (209, "contact"),
        (214, "group-one"),
        (220, "group-two"),
        (212, "group-three"),
        (213, "group-four"),
        (219, "group-five"),
        (211, "group-six"),
        (208, "finish"),
    ] {
        stop(c, r, export).map_err(|e| format!("{label} {export}: {e}"))?;
        inspect(c, label);
        settle(c, r, 90)?;
    }
    assert_count(c, 3)?;
    Ok(tape)
}

/// Exercise the third stage reward as a non-consuming door key.
pub fn key_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5699 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Quests".into());
    }
    let mut tape = vec![];
    let r: Record = &mut |cmd| tape.push(cmd);
    let key = c
        .play
        .book
        .items
        .keys()
        .find(|id| c.play.label(id) == "Key Ancient")
        .ok_or("Missing key row")?
        .clone();
    let mut entry = None;
    for (id, label) in [
        (172, "start"),
        (169, "latch"),
        (148, "threshold"),
        (215, "first"),
        (218, "second"),
        (149, "locked"),
        (183, "key"),
        (149, "opening"),
        (184, "passage"),
    ] {
        if id == 149 {
            let index = approach(c, r, id)?;
            let held = c.play.hero.bag.count(&key);
            let lead = if held == 0 {
                "Locked gate"
            } else {
                "Unlock gate"
            };
            if !c.play.action().starts_with(lead) || !c.play.action().contains(&c.play.label(&key))
            {
                return Err("No key guidance".into());
            }
            if held != 0 {
                inspect(c, "unlock");
                settle(c, r, 120)?;
                let p = &c.world.scene.nodes[&c.play.objects[index].node].properties;
                let normal = super::super::social::matrix(p)?
                    .y_axis
                    .truncate()
                    .with_y(0.)
                    .normalize();
                entry = Some((normal, c.player.position));
            }
            press(c, r, INTERACT, 0)?;
        } else {
            stop(c, r, id).map_err(|err| format!("{label}: {err}"))?;
        }
        let gate = c
            .play
            .fixtures()
            .find(|v| {
                let p = &c.world.scene.nodes[&v.node].properties;
                p.get("package_id") == Some(&IrValue::I64(5699))
                    && p.get("export_id") == Some(&IrValue::I64(149))
            })
            .ok_or("Missing keyed gate")?;
        let held = u32::from(entry.is_some() || id == 183);
        if c.play.hero.bag.count(&key) != held
            || gate.locked != entry.is_none()
            || gate.active != entry.is_some()
        {
            return Err(format!("Incorrect key or gate state at {label}"));
        }
        if id == 184 {
            let (normal, start) = entry.ok_or("Gate not approached")?;
            if gate.phase < 1.
                || (start - gate.pos).dot(normal) * (c.player.position - gate.pos).dot(normal) >= 0.
            {
                return Err("Did not cross opened gate".into());
            }
        }
        inspect(c, label);
        settle(c, r, if id == 148 || id == 149 { 320 } else { 90 })?;
    }
    Ok(tape)
}
#[test]
#[ignore = "requires mounted LI_Quests"]
fn key_walk() -> Result<(), String> {
    verify_stops("5699", &["locked", "key", "opening"], |c, i| key_tour(c, i))
}
