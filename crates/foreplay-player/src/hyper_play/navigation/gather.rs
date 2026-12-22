// SPDX-License-Identifier: MPL-2.0
//! LI_Save placed resource harvest + mounted fast travel to personal crafting.
use super::workshop::{choose, wait};
use super::*;
#[cfg(test)]
use crate::hyper::session::INVENTORY;
use crate::hyper::session::{CONFIRM, CRAFT};

pub fn gathering_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 8875 || c.play.gathering_nodes().count() != 9 {
        return Err("Start at LI_Save with gathering enabled".into());
    }
    let mut tape = Vec::new();
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    let key = |name: &str| {
        c.play
            .bindings
            .labels
            .iter()
            .find_map(|(k, n)| (n == name).then(|| k.clone()))
            .ok_or_else(|| format!("Missing {name}"))
    };
    let (stick, stone, fiber, camp) = (
        key("Stick")?,
        key("Stone")?,
        key("Fiber")?,
        key("Campfire")?,
    );
    for (e, id, label) in [
        (76, &stick, "stick"),
        (74, &stick, "bundle"),
        (71, &stone, "stone"),
        (72, &stone, "pair"),
    ] {
        let i = approach(c, r, e).map_err(|e| format!("{label}: {e}"))?;
        let node = c.play.objects[i].node;
        let before = c.play.hero.bag.count(id);
        press(c, r, INTERACT, 0)?;
        if c.play.hero.bag.count(id) != before + 1
            || !c.play.taken(node)
            || c.play.pickup_seconds(node).is_some()
        {
            return Err(format!("Resource collection failed at {label}"));
        }
        inspect(c, label);
        wait(c, r, 46)?;
    }
    let arrival = c
        .atlas
        .as_ref()
        .and_then(|a| a.items.iter().find(|i| i.name == "Item Management"))
        .ok_or("Missing item waypoint")?
        .arrival;
    let travel = Command {
        arrival: Some(arrival as u32),
        ..Default::default()
    };
    c.step(travel)?;
    r(travel);
    let (i, node, pos) = c
        .play
        .objects
        .iter()
        .enumerate()
        .filter_map(|(i, o)| {
            matches!(&o.kind,Kind::Pickup(id,_) if id==&fiber).then_some((i, o.node, o.pos))
        })
        .min_by(|a, b| {
            a.2.distance(c.player.position)
                .total_cmp(&b.2.distance(c.player.position))
        })
        .ok_or("No Fiber")?;
    walk(c, r, pos, Some(node))?;
    if c.play.near != Some(i) {
        return Err("Fiber not in reach".into());
    }
    press(c, r, INTERACT, 0)?;
    if c.play.hero.bag.count(&fiber) != 1 {
        return Err("Fiber payout".into());
    }
    inspect(c, "fiber");
    press(c, r, CRAFT, 0)?;
    choose(c, r, &camp)?;
    inspect(c, "recipe");
    wait(c, r, 60)?;
    press(c, r, CONFIRM, 0)?;
    wait(c, r, 599)?;
    if c.play.hero.bag.count(&camp) != 0 {
        return Err("Craft finished early".into());
    }
    wait(c, r, 1)?;
    if c.play.hero.bag.count(&camp) != 1
        || [&fiber, &stick, &stone]
            .iter()
            .any(|id| c.play.hero.bag.count(id) != 0)
    {
        return Err(format!("Campfire production failed: {}", c.play.status()));
    }
    inspect(c, "campfire");
    wait(c, r, 90)?;
    press(c, r, BACK, 0)?;
    Ok(tape)
}

#[test]
#[ignore = "requires local GDS project and gathering.json"]
fn gathering_replay() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = crate::hyper::Project::mount(&dir)?;
    let mut c = Campaign::open(&dir, &project, project.showcase, Some("8875"))?;
    let tape = gathering_tour(&mut c, |c, s| println!("{} {s}", c.tick))?;
    assert_eq!(tape.len(), c.tick as usize);
    assert_eq!(c.verify_replay(&c.export_replay()?)?.digest(), c.digest());
    Ok(())
}

#[test]
#[ignore = "requires local GDS project and gathering.json"]
fn renewable_pickup() -> Result<(), String> {
    verify_stops("1708", &["picked", "relocated"], |c, inspect| {
        let mut tape = vec![];
        let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
        let i = approach(c, r, 92)?;
        let node = c.play.objects[i].node;
        let Kind::Pickup(key, 1) = c.play.objects[i].kind.clone() else {
            return Err("Resource unavailable".into());
        };
        assert!(c.pickup_parts.iter().any(|&(_, n)| n == node));
        press(c, r, INTERACT, 0)?;
        assert_eq!(c.play.pickup_seconds(node), Some(120.));
        inspect(c, "picked");
        press(c, r, INVENTORY, 0)?;
        select(c, r, &key)?;
        press(c, r, BACK, 0)?;
        assert_eq!(c.play.hero.bag.count(&key), 0);
        wait(c, r, 600)?;
        assert!(c.play.attribute_values("Health").unwrap().0 < 95.);
        wait(c, r, 14400 - 604)?;
        assert!(c.play.taken(node));
        wait(c, r, 1)?;
        let offset = c.play.pickup_offset(node);
        assert!((1.0..=10.).contains(&offset.length()));
        assert!(!c.play.taken(node));
        inspect(c, "relocated");
        approach(c, r, 92)?;
        press(c, r, INTERACT, 0)?;
        assert_eq!(c.play.hero.bag.count(&key), 1);
        assert_eq!(c.play.pickup_seconds(node), Some(120.));
        Ok(tape)
    })
}
