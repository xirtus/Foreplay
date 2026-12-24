// SPDX-License-Identifier: MPL-2.0
//! LI_Attributes. All stock comes from placed pickups and is spent by the bag.
use super::workshop::{choose, wait};
use super::*;
use crate::hyper::session::{CONFIRM, INVENTORY};

fn condition(c: &Campaign, label: &str) -> Option<crate::hyper_play::ConditionView> {
    c.play
        .conditions()
        .into_iter()
        .find(|row| row.label == label)
}

fn treat(
    c: &mut Campaign,
    r: &mut dyn FnMut(Command),
    item: &str,
    label: &str,
) -> Result<(), String> {
    let count = c.play.hero.bag.count(item);
    let row = condition(c, label).ok_or_else(|| format!("{label} missing"))?;
    if row.remedy.as_deref() != Some(&c.play.label(item)) {
        return Err(format!(
            "remedy mismatch {row:?} expected {}",
            c.play.label(item)
        ));
    }
    press(c, r, INVENTORY, 0)?;
    choose(c, r, item)?;
    wait(c, r, 80)?;
    press(c, r, CONFIRM, 0)?;
    if !c.play.walking() {
        press(c, r, BACK, 0)?;
    }
    if c.play.hero.bag.count(item) + 1 != count || condition(c, label).is_some() {
        return Err(format!(
            "Failed to clear {label} via bag {}",
            c.play.status()
        ));
    }
    Ok(())
}

pub fn infirmary_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0
        || c.arrival().level != 136
        || !c.play.hero.bag.slots.is_empty()
        || c.play.recovery_source() == 0
    {
        return Err("Start at LI_Attributes with recovery policy".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let mut collect = |id| -> Result<String, String> {
        let i = approach(c, r, id)?;
        let Kind::Pickup(item, _) = c.play.objects[i].kind.clone() else {
            return Err(format!("Missing item {id}"));
        };
        press(c, r, INTERACT, 0)?;
        if c.play.hero.bag.count(&item) == 0 {
            return Err(format!("Missing pickup {id}"));
        }
        Ok(item)
    };
    let antidote = collect(255)?;
    let bandage = collect(258)?;
    let kit = collect(264)?;
    inspect(c, "supplies");
    wait(c, r, 90)?;
    let touch = |c: &mut Campaign, r: &mut dyn FnMut(Command), id| {
        approach(c, r, id)?;
        press(c, r, INTERACT, 0)
    };
    touch(c, r, 231)?;
    let poisoned = condition(c, "Poisoned").ok_or("Poison pad inactive")?;
    if poisoned.duration != Some(60.) || poisoned.pulse != -9. || poisoned.next_pulse != Some(5.) {
        return Err(format!("Unexpected poison {poisoned:?}"));
    }
    let hp = |c: &Campaign| c.play.survival.meter("Health").unwrap().0;
    let before = hp(c);
    inspect(c, "poison");
    wait(c, r, 599)?;
    if hp(c) < before {
        return Err("Early pulse".into());
    }
    wait(c, r, 1)?;
    if hp(c) >= before {
        return Err("Poison did not pulse".into());
    }
    inspect(c, "pulse");
    wait(c, r, 90)?;
    treat(c, r, &antidote, "Poisoned")?;
    inspect(c, "antidote");
    wait(c, r, 75)?;
    touch(c, r, 207)?;
    if condition(c, "Bleeding").and_then(|e| e.duration) != Some(120.) {
        return Err("Expected long recovery".into());
    }
    wait(c, r, 155)?;
    touch(c, r, 208)?;
    if condition(c, "Bleeding").is_some() {
        return Err("Pad did not cancel long recovery".into());
    }
    wait(c, r, 85)?;
    touch(c, r, 207)?;
    let bleeding = condition(c, "Bleeding").ok_or("Recovery pad inactive")?;
    if bleeding.duration != Some(10.) || bleeding.pulse != -2. {
        return Err(format!("Unexpected recovery {bleeding:?}"));
    }
    wait(c, r, 603)?;
    inspect(c, "bleeding");
    wait(c, r, 596)?;
    if condition(c, "Bleeding").is_none() {
        return Err("Early recovery".into());
    }
    wait(c, r, 1)?;
    if condition(c, "Bleeding").is_some() {
        return Err("Recovery deadline".into());
    }
    inspect(c, "recovered");
    wait(c, r, 60)?;
    touch(c, r, 233)?;
    inspect(c, "wound");
    wait(c, r, 85)?;
    treat(c, r, &bandage, "Wounded")?;
    inspect(c, "bandage");
    wait(c, r, 75)?;
    touch(c, r, 205)?;
    wait(c, r, 841)?;
    inspect(c, "infection");
    wait(c, r, 75)?;
    treat(c, r, &kit, "Infected")?;
    if hp(c) < before || condition(c, "Healthy").is_none() {
        return Err("Kit did not restore health".into());
    }
    inspect(c, "healthy");
    wait(c, r, 95)?;
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_infirmary() -> Result<(), String> {
    verify_stops(
        "136",
        &[
            "poison",
            "pulse",
            "bleeding",
            "recovered",
            "infection",
            "healthy",
        ],
        |c, i| infirmary_tour(c, i),
    )
}
