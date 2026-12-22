// SPDX-License-Identifier: MPL-2.0
//! Walk the mounted crafting district, produce resources on both stations,
//! construct an empty store, and exercise both directions of stack transfer.
use super::*;
use crate::hyper::session::{BUILD, CONFIRM, INVENTORY, NEXT};

pub(super) fn wait(
    c: &mut Campaign,
    record: &mut dyn FnMut(Command),
    ticks: u32,
) -> Result<(), String> {
    for _ in 0..ticks {
        tick(c, record, Command::default())?;
    }
    Ok(())
}

pub(super) fn choose(
    c: &mut Campaign,
    record: &mut dyn FnMut(Command),
    id: &str,
) -> Result<(), String> {
    let choices = c.play.choices();
    if !choices.iter().any(|k| k == id) {
        return Err("selection unavailable".into());
    }
    for _ in 0..choices.len() {
        if choices[c.play.cursor] == id {
            return Ok(());
        }
        press(c, record, NEXT, 0)?;
    }
    Err("unreachable menu entry".into())
}

/// Deposit precisely one coal from LI_Crafting, or use the log already in
/// the campfire. Reached through the ordinary storage and craft controls.
pub(super) fn open_station(
    c: &mut Campaign,
    r: &mut dyn FnMut(Command),
    i: usize,
    coal: bool,
) -> Result<(), String> {
    use crate::hyper::session::{ALTERNATE, CRAFT, SPRINT};
    if c.play.requires_fuel(i) && coal {
        let bypass = if c.play.story.prompt().is_some() {
            SPRINT
        } else {
            0
        };
        press(c, r, ALTERNATE | bypass, 0)?;
        if c.play.menu != Menu::Storage(i, true) {
            return Err("Expected empty station".into());
        }
        let id = c
            .play
            .choices()
            .into_iter()
            .find(|k| c.play.label(k) == "Coal Ore")
            .ok_or("Missing fuel")?;
        let before = c.play.hero.bag.count(&id);
        choose(c, r, &id)?;
        press(c, r, SPRINT | CONFIRM, 0)?;
        if c.play.chests[&i].count(&id) != 1 || c.play.hero.bag.count(&id) + 1 != before {
            return Err("Fuel deposit failed".into());
        }
        press(c, r, BACK, 0)?;
    }
    press(c, r, INTERACT, 0)?;
    if c.play.requires_fuel(i) {
        press(c, r, CRAFT, 0)?;
        if c.play.station_fuel() != Some((true, 1., 60.)) {
            return Err(format!("Ignition failed: {}", c.play.status()));
        }
    }
    Ok(())
}

pub(super) fn stop_station(c: &mut Campaign, r: &mut dyn FnMut(Command)) -> Result<(), String> {
    if let Some((true, _, _)) = c.play.station_fuel() {
        press(c, r, crate::hyper::session::CRAFT, 0)?;
        if !matches!(c.play.station_fuel(), Some((false, _, _))) {
            return Err("Failed to conserve fuel".into());
        }
    }
    Ok(())
}

pub fn workshop_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1867 || !c.play.hero.bag.slots.is_empty() {
        return Err("requires new LI_Crafting campaign".into());
    }
    let mut tape = vec![];
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    inspect(c, "arrival");
    for (e, label) in [(162, "timber"), (150, "fuel"), (151, "ore")] {
        let i = approach(c, r, e).map_err(|err| format!("{label} {err}"))?;
        press(c, r, INTERACT, 0)?;
        if !c.play.taken(c.play.objects[i].node) {
            return Err(format!("Missing material {label}"));
        }
        inspect(c, label);
        wait(c, r, 65)?;
    }
    let empty = c.play.bottle(false)?;
    let full = c.play.bottle(true)?;
    approach(c, r, 160)?;
    press(c, r, INTERACT, 0)?;
    if c.play.hero.bag.count(&empty) != 1 {
        return Err("missing bottle".into());
    }
    inspect(c, "bottle");
    wait(c, r, 90)?;
    approach(c, r, 131)?;
    press(c, r, INTERACT, 0)?;
    if c.play.hero.bag.count(&empty) != 0 || c.play.hero.bag.count(&full) != 1 {
        return Err("refill failed".into());
    }
    inspect(c, "refill");
    wait(c, r, 90)?;
    press(c, r, INVENTORY, 0)?;
    choose(c, r, &full)?;
    if c.play.inspection().is_none_or(|(id, _)| id != full) {
        return Err("inspection item changed".into());
    }
    inspect(c, "drink");
    wait(c, r, 130)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.hero.bag.count(&empty) != 1 || c.play.hero.bag.count(&full) != 0 {
        return Err("consumption failed".into());
    }
    press(c, r, BACK, 0)?;
    let plan = c
        .play
        .build_choices()
        .into_iter()
        .find(|k| c.play.build_row(k).0 == "Storage Chest Small")
        .ok_or("No chest blueprint")?;
    let mut planks = None;
    for (e, name, label) in [(127, "Iron Ingot", "smelt"), (129, "Wooden Plank", "cut")] {
        let station = approach(c, r, e)?;
        open_station(c, r, station, true)?;
        let item = c.play.book.building[&plan]
            .iter()
            .filter_map(|cost| cost.id.as_ref())
            .find(|k| c.play.label(k) == name)
            .ok_or("missing blueprint material")?
            .clone();
        let key = c
            .play
            .choices()
            .into_iter()
            .find(|k| c.play.book.recipes[k].output.id.as_ref() == Some(&item))
            .ok_or("missing station recipe")?;
        choose(c, r, &key)?;
        inspect(c, if e == 127 { "smelter" } else { "bench" });
        wait(c, r, 120)?;
        press(c, r, CONFIRM, 0)?;
        let ticks = c
            .play
            .work
            .as_ref()
            .ok_or_else(|| format!("order refused: {}", c.play.status()))?
            .ticks;
        let held = c.play.hero.bag.clone();
        wait(c, r, ticks / 2)?;
        if c.play.hero.bag != held {
            return Err("premature payment".into());
        }
        inspect(c, label);
        wait(c, r, ticks - ticks / 2)?;
        if c.play.hero.bag.count(&item) != c.play.book.recipes[&key].output.quantity {
            return Err("order failed".into());
        }
        if e == 129 {
            planks = Some(item);
        }
        wait(c, r, 70)?;
        stop_station(c, r)?;
        press(c, r, BACK, 0)?;
    }
    let planks = planks.ok_or("missing planks")?;
    let p = c.arrival().position;
    walk(c, r, p, None)?;
    press(c, r, BUILD, 0)?;
    choose(c, r, &plan)?;
    for _ in 0..24 {
        tick(
            c,
            r,
            Command {
                look: [std::f32::consts::TAU / 24., 0.],
                ..Default::default()
            },
        )?;
        if c.play.build_row(&plan).1.starts_with("Ready") {
            break;
        }
    }
    inspect(c, "plan");
    wait(c, r, 120)?;
    let index = c.play.generated_index();
    let objects = c.play.objects.len();
    press(c, r, CONFIRM, 0)?;
    if !c.play.chests.contains_key(&index) || c.play.hero.bag.count(&planks) != 1 {
        return Err(format!("build failed {}", c.play.status()));
    }
    inspect(c, "built");
    // Walk directly to the front of the new chest. The terrain-only
    // planner does not contain dynamic buildings, so let physics brake.
    for _ in 0..100 {
        tick(
            c,
            r,
            Command {
                movement: [0., 0., 0.5],
                ..Default::default()
            },
        )?;
        if c.play.near == Some(index) && c.player.position.distance(c.play.objects[index].pos) < 1.6
        {
            break;
        }
    }
    wait(c, r, 30)?;
    press(c, r, INTERACT, 0)?;
    if c.play.menu != Menu::Storage(index, true) {
        return Err(format!("storage unavailable {}", c.play.action()));
    }
    choose(c, r, &planks)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.chests[&index].count(&planks) != 1 || c.play.hero.bag.count(&planks) != 0 {
        return Err("deposit failed".into());
    }
    inspect(c, "stored");
    wait(c, r, 120)?;
    press(c, r, BACK, 0)?;
    press(c, r, BUILD, 0)?;
    press(c, r, INTERACT, 0)?;
    if c.play.menu != Menu::Build || c.play.chests[&index].count(&planks) != 1 {
        return Err("occupied chest unprotected".into());
    }
    inspect(c, "protected");
    wait(c, r, 120)?;
    press(c, r, BACK, 0)?;
    press(c, r, INTERACT, 0)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.chests[&index].count(&planks) != 0 || c.play.hero.bag.count(&planks) != 1 {
        return Err("withdrawal failed".into());
    }
    inspect(c, "withdrawn");
    wait(c, r, 90)?;
    press(c, r, BACK, 0)?;
    press(c, r, BUILD, 0)?;
    press(c, r, INTERACT, 0)?;
    press(c, r, INTERACT, 0)?;
    if c.play.menu != Menu::Reclaim(0, false) {
        return Err("repeat bypassed preview".into());
    }
    wait(c, r, 150)?;
    inspect(c, "preview");
    wait(c, r, 150)?;
    let mut expected = c.play.hero.bag.clone();
    for (id, n) in c.play.refund(0)? {
        expected
            .add_item(id, n, &c.play.book.catalog)
            .map_err(|e| e.to_string())?;
    }
    press(c, r, INTERACT, 0)?;
    if c.play.hero.bag != expected
        || !c.play.build_draws().is_empty()
        || c.play.objects.len() != objects
        || c.play.chests.contains_key(&index)
    {
        return Err("reclaim failed".into());
    }
    inspect(c, "returned");
    wait(c, r, 140)?;
    Ok(tape)
}

fn known(c: &Campaign) -> usize {
    c.play
        .book
        .recipes
        .keys()
        .filter(|k| c.play.hero.knows(&c.play.book, k))
        .count()
}

/// LI_Vendors. Pay with local currency, compare all four authored lesson
/// rows and consume just the one which teaches an unknown valid output.
pub fn scholar_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0
        || c.arrival().level != 1873
        || !c.play.hero.bag.slots.is_empty()
        || known(c) != 91
    {
        return Err("requires new LI_Vendors campaign".into());
    }
    let mut tape = vec![];
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    let drop = approach(c, r, 106)?;
    let Kind::Pickup(currency, amount) = c.play.objects[drop].kind.clone() else {
        return Err("missing currency pickup".into());
    };
    inspect(c, "coins");
    wait(c, r, 100)?;
    press(c, r, INTERACT, 0)?;
    if c.play.hero.bag.count(&currency) != amount {
        return Err("currency not received".into());
    }
    inspect(c, "funded");
    wait(c, r, 120)?;
    let shop = approach(c, r, 123)?;
    inspect(c, "scholar");
    wait(c, r, 110)?;
    press(c, r, INTERACT, 0)?;
    let lessons = c
        .play
        .choices()
        .into_iter()
        .filter_map(|k| Some((c.play.lesson_status(&k)?, k)))
        .collect::<Vec<_>>();
    if lessons.len() != 4 {
        return Err("incomplete lesson list".into());
    }
    for ((state, id), label) in
        lessons
            .iter()
            .zip(["offer-one", "offer-two", "offer-three", "offer-four"])
    {
        choose(c, r, id)?;
        let index = c.play.cursor % 9 + 1;
        if !c
            .play
            .rows()
            .get(index)
            .is_some_and(|row| row.1.ends_with(state))
        {
            return Err("lesson not visible".into());
        }
        inspect(c, label);
        wait(c, r, 150)?;
        press(c, r, CONFIRM, 0)?;
        if c.play.shops[&shop].count(id) != 0 || c.play.hero.bag.count(id) != 1 {
            return Err("lesson purchase failed".into());
        }
        wait(c, r, 55)?;
    }
    let total = lessons
        .iter()
        .map(|(_, id)| c.play.unit_price(id, false))
        .sum::<u32>();
    if c.play.hero.bag.count(&currency).checked_add(total) != Some(amount) {
        return Err("incorrect balance".into());
    }
    press(c, r, BACK, 0)?;
    press(c, r, INVENTORY, 0)?;
    let mut counts = BTreeMap::new();
    for (state, id) in &lessons {
        let count = counts.entry(*state).or_insert(0);
        *count += 1;
        choose(c, r, id)?;
        if c.play
            .inspection()
            .is_none_or(|(selected, _)| selected != *id)
        {
            return Err("lesson cursor moved".into());
        }
        wait(c, r, 125)?;
        let before = c.play.hero.clone();
        press(c, r, CONFIRM, 0)?;
        if *state == "Learn" {
            if c.play.hero.bag.count(id) != 0 || c.play.lesson_status(id) != Some("Known") {
                return Err("learning failed".into());
            }
        } else if before != c.play.hero {
            return Err("refusal consumed resources".into());
        }
        let label = match (*state, *count) {
            ("Learn", _) => "learned",
            ("Known", 1) => "known-one",
            ("Known", _) => "known-two",
            _ => "unavailable",
        };
        inspect(c, label);
        wait(c, r, 135)?;
    }
    if counts != BTreeMap::from([("Learn", 1), ("Known", 2), ("No recipe", 1)]) || known(c) != 92 {
        return Err("incorrect lesson coverage".into());
    }
    press(c, r, BACK, 0)?;
    inspect(c, "reviewed");
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper vendor inventory and a desktop journal"]
fn scholar_uses_placed_currency_and_only_consumes_a_new_lesson() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let level = p.resolve("LI_Vendors")?.to_string();
    let mut c = Campaign::open(&dir, &p, p.showcase, Some(&level))?;

    let tape = scholar_tour(&mut c, |c, label| println!("{} {label}", c.tick))?;
    let mut active = Campaign::open(&dir, &p, p.showcase, Some(&level))?;
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        active.step(cmd)?;
    }
    assert_eq!(active.digest(), c.digest());
    let currency = c
        .play
        .hero
        .bag
        .slots
        .iter()
        .find(|s| s.quantity == 2280)
        .ok_or("missing balance")?
        .item_id
        .clone();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("foreplay-scholar-{nonce}")),
        "lessons",
    )
    .map_err(|e| e.to_string())?;
    let digest = c.digest();
    c.save(&slot)?;
    let (restored, backup) = c.load(&slot)?;
    assert!(!backup);
    assert_eq!(restored.digest(), digest);
    assert_eq!(known(&restored), 92);
    println!(
        "{} ticks / {} currency / 92 recipes",
        c.tick,
        c.play.hero.bag.count(&currency)
    );
    Ok(())
}

#[test]
#[ignore = "requires private Hyper mount"]
fn mounted_supplies_live_transfers() -> Result<(), String> {
    use crate::hyper::{
        Project,
        session::{ALTERNATE, SPRINT},
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let mut r = |_: Command| {};
    let mut c = Campaign::open(&dir, &p, p.showcase, Some("1869"))?;
    let i = approach(&mut c, &mut r, 51)?;
    press(&mut c, &mut r, INTERACT, 0)?;
    let id = c.play.choices().first().ok_or("empty starter")?.clone();
    assert_eq!(c.play.chests[&i].count(&id), 50);
    press(&mut c, &mut r, SPRINT | CONFIRM, 0)?;
    assert_eq!(c.play.chests[&i].count(&id), 49);
    assert_eq!(c.play.hero.bag.count(&id), 1);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("foreplay-stores-{nonce}")),
        "stocks",
    )
    .map_err(|e| e.to_string())?;
    c.save(&slot)?;
    let (mut game, backup) = c.load(&slot)?;
    assert!(!backup);
    assert_eq!(game.digest(), c.digest());
    press(&mut game, &mut r, BACK, 0)?;
    press(&mut game, &mut r, INTERACT, 0)?;
    press(&mut game, &mut r, CONFIRM, 0)?;
    assert_eq!(game.play.hero.bag.count(&id), 50);
    assert_eq!(game.play.chests[&i].count(&id), 0);
    press(&mut game, &mut r, BACK, 0)?;
    let j = approach(&mut game, &mut r, 53)?;
    press(&mut game, &mut r, INTERACT, 0)?;
    assert!(game.play.rows()[0].1.contains("dynamic"));
    press(&mut game, &mut r, CONFIRM, 0)?;
    assert_eq!(game.play.chests[&j].count(&id), 50);
    println!("{} ticks / 50 moved", game.tick);
    let mut c = Campaign::open(&dir, &p, p.showcase, Some("1867"))?;
    let i = approach(&mut c, &mut r, 129)?;
    press(&mut c, &mut r, ALTERNATE, 0)?;
    assert_eq!(c.play.menu, Menu::Storage(i, false));
    assert_eq!(c.play.chests[&i].slots.len(), 2);
    let id = c.play.choices()[0].clone();
    press(&mut c, &mut r, SPRINT | CONFIRM, 0)?;
    assert_eq!(c.play.hero.bag.count(&id), 1);
    press(&mut c, &mut r, BACK, 0)?;
    press(&mut c, &mut r, INTERACT, 0)?;
    assert_eq!(c.play.menu, Menu::Craft(Some(i)));
    println!("{} ticks / station access", c.tick);
    Ok(())
}

/// Purchase a custom quantity and sell the whole stack using only bound controls.
pub fn barter_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use crate::hyper::session::{ALTERNATE, SPRINT};
    if c.tick != 0 || c.arrival().level != 1873 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Vendors".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let drop = approach(c, r, 106)?;
    let Kind::Pickup(currency, amount) = c.play.objects[drop].kind.clone() else {
        return Err("No funds".into());
    };
    press(c, r, INTERACT, 0)?;
    inspect(c, "funded");
    let i = approach(c, r, 120)?;
    press(c, r, INTERACT, 0)?;
    let item = c
        .play
        .choices()
        .into_iter()
        .find(|id| c.play.label(id) == "Aloe Vera")
        .ok_or("No offer")?;
    let stock = c.play.shops[&i].count(&item);
    let buy = c.play.unit_price(&item, false);
    let sell = c.play.unit_price(&item, true);
    if stock != 2 {
        return Err("Unexpected initial stock".into());
    }
    choose(c, r, &item)?;
    inspect(c, "offer");
    wait(c, r, 100)?;
    press(c, r, CONFIRM | SPRINT, 0)?;
    let before = c.play.hero.bag.clone();
    let old = c.play.shops[&i].clone();
    if !matches!(c.play.menu, Menu::Order(_)) {
        return Err("Quantity chooser unavailable".into());
    }
    for n in [2, 3] {
        press(c, r, 0, n)?;
        if c.play.hero.bag != before || c.play.shops[&i] != old {
            return Err("Insufficient stock committed".into());
        }
    }
    if !c.play.status().contains("Aloe Vera") || c.play.status().contains(&item) {
        return Err("Trade feedback lost the item label".into());
    }
    inspect(c, "refused");
    wait(c, r, 130)?;
    press(c, r, NEXT | SPRINT, 0)?;
    inspect(c, "custom");
    wait(c, r, 160)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.hero.bag.count(&item) != 2
        || c.play.hero.bag.count(&currency) != amount - 2 * buy
        || c.play.shops[&i].count(&item) != 0
    {
        return Err(format!("Purchase mismatch {}", c.play.status()));
    }
    inspect(c, "bought");
    wait(c, r, 120)?;
    press(c, r, ALTERNATE, 0)?;
    choose(c, r, &item)?;
    press(c, r, CONFIRM | SPRINT, 0)?;
    for _ in 0..4 {
        press(c, r, NEXT, 0)?;
    }
    inspect(c, "resale");
    wait(c, r, 160)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.hero.bag.count(&item) != 0
        || c.play.hero.bag.count(&currency) != amount - 2 * buy + 2 * sell
        || c.play.shops[&i].count(&item) != stock
    {
        return Err(format!("Resale mismatch {}", c.play.status()));
    }
    inspect(c, "sold");
    wait(c, r, 120)?;
    press(c, r, BACK, 0)?;
    Ok(tape)
}
#[test]
#[ignore = "requires private Hyper mount"]
fn trade_quantities_resume() -> Result<(), String> {
    verify_stops("1873", &["custom", "resale"], |c, inspect| {
        barter_tour(c, inspect)
    })
}

#[test]
#[ignore = "requires mounted LI_Crafting"]
fn batch_menu_rejects_queue_overflow_and_restores_custom_work() -> Result<(), String> {
    use crate::hyper::session::{ALTERNATE, SPRINT};
    verify_stops("1867", &["selection", "working", "ready"], |c, inspect| {
        let mut tape = vec![];
        let r = &mut |cmd| tape.push(cmd);
        approach(c, r, 129)?;
        press(c, r, ALTERNATE, 0)?;
        let logs = c
            .play
            .choices()
            .into_iter()
            .find(|id| c.play.label(id) == "Wooden Log")
            .ok_or("logs")?;
        choose(c, r, &logs)?;
        press(c, r, CONFIRM, 0)?;
        assert_eq!(c.play.hero.bag.count(&logs), 10);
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
            .ok_or("plank recipe")?;
        let output = c.play.book.recipes[&key].output.id.clone().unwrap();
        choose(c, r, &key)?;
        let bag = c.play.hero.bag.clone();
        assert!(c.play.action().contains("Shift+Enter"));
        press(c, r, SPRINT | CONFIRM, 0)?;
        assert_eq!(c.play.rows().len(), 6);
        press(c, r, 0, 3)?;
        assert!(c.play.work.is_none());
        assert_eq!(c.play.hero.bag, bag);
        press(c, r, SPRINT | NEXT, 0)?;
        inspect(c, "selection");
        press(c, r, CONFIRM, 0)?;
        let job = c.play.work.as_ref().ok_or("expected 2 batches")?;
        assert_eq!(job.batches, 2);
        let ticks = job.ticks;
        wait(c, r, ticks - 1)?;
        assert_eq!(c.play.hero.bag, bag);
        inspect(c, "working");
        wait(c, r, 1)?;
        assert_eq!(c.play.hero.bag.count(&logs), 6);
        assert_eq!(c.play.hero.bag.count(&output), 8);
        assert_eq!(c.play.choices()[c.play.cursor], key);
        inspect(c, "ready");
        Ok(tape)
    })
}

/// Leave part of a supplied stack, then move only a custom portion of
/// the withdrawn goods into another container. Both containers persist.
pub fn storage_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use crate::hyper::session::SPRINT;
    if c.tick != 0 || c.arrival().level != 1869 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_InventorySlot".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let i = approach(c, r, 51)?;
    press(c, r, INTERACT, 0)?;
    let id = c
        .play
        .choices()
        .first()
        .ok_or("Empty supplied chest")?
        .clone();
    if c.play.chests[&i].count(&id) != 50 {
        return Err("Unexpected starting supply".into());
    }
    inspect(c, "supply");
    wait(c, r, 110)?;
    press(c, r, SPRINT | INTERACT, 0)?;
    press(c, r, NEXT, 0)?;
    press(c, r, NEXT, 0)?;
    inspect(c, "withdraw");
    wait(c, r, 140)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.chests[&i].count(&id) != 40 || c.play.hero.bag.count(&id) != 10 {
        return Err("No split".into());
    }
    inspect(c, "held");
    wait(c, r, 125)?;
    press(c, r, BACK, 0)?;
    let j = approach(c, r, 53)?;
    press(c, r, INTERACT, 0)?;
    if c.play.menu != Menu::Storage(j, true) {
        return Err("No deposit".into());
    }
    press(c, r, SPRINT | INTERACT, 0)?;
    for _ in 0..2 {
        press(c, r, SPRINT | NEXT, 0)?;
    }
    inspect(c, "deposit");
    wait(c, r, 135)?;
    press(c, r, CONFIRM, 0)?;
    if c.play.chests[&j].count(&id) != 3 || c.play.hero.bag.count(&id) != 7 {
        return Err("Deposit failed".into());
    }
    inspect(c, "stored");
    wait(c, r, 120)?;
    press(c, r, SPRINT | INTERACT, 0)?;
    press(c, r, 0, 3)?;
    if c.play.chests[&i].count(&id) != 40
        || c.play.chests[&j].count(&id) != 3
        || c.play.hero.bag.count(&id) != 7
    {
        return Err("Insufficient split not refused".into());
    }
    inspect(c, "short");
    wait(c, r, 140)?;
    press(c, r, BACK, 0)?;
    press(c, r, BACK, 0)?;
    Ok(tape)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn split_stacks_restore_both_owners() -> Result<(), String> {
    verify_stops("1869", &["withdraw", "held", "deposit", "short"], |c, i| {
        storage_tour(c, i)
    })
}
