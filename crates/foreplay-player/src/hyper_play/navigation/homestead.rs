// SPDX-License-Identifier: MPL-2.0
//! An original Wayfarer working day using only real purchases, movement and
//! campaign inputs. LI_Vendors provides all seven items, including the seed.
use super::field::{item, markets};
use super::workshop::{choose, wait};
use super::*;
use crate::hyper::session::{CONFIRM, FieldKind, INVENTORY};

fn equip(c: &mut Campaign, r: &mut dyn FnMut(Command), name: &str) -> Result<(), String> {
    let id = item(c, name)?;
    press(c, r, INVENTORY, 0)?;
    choose(c, r, &id)?;
    press(c, r, CONFIRM, 0)?;
    press(c, r, BACK, 0)?;
    if !c.play.hero.equipped().values().any(|v| *v == id) {
        return Err(format!("Missing {name}"));
    }
    Ok(())
}
fn reach(c: &mut Campaign, r: &mut dyn FnMut(Command), kind: FieldKind) -> Result<(), String> {
    let site = c
        .field_sites()
        .find(|s| s.kind == kind)
        .ok_or("Missing natural site")?;
    walk(c, r, site.position, None)
        .map_err(|e| format!("{kind:?} from {:?}: {e}", c.player.position))?;
    if c.field_hint()
        .is_none_or(|h| h.title != site.label || h.meters > 2.6)
    {
        return Err(format!(
            "Out of reach at {:?}: {:?}",
            c.player.position,
            c.field_hint()
        ));
    }
    Ok(())
}
fn work(c: &mut Campaign, r: &mut dyn FnMut(Command)) -> Result<(), String> {
    if !c.field_hint().is_some_and(|h| h.ready) {
        return Err(format!("Not a field action: {:?}", c.field_hint()));
    }
    press(c, r, 0, 19)
}

pub fn homestead_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0
        || c.arrival().level != 1873
        || !c.play.hero.bag.slots.is_empty()
        || c.field_sites().count() != 3
    {
        return Err("Start Wayfarer at LI_Vendors".into());
    }
    let mut tape = vec![];
    let r: &mut dyn FnMut(Command) = &mut |cmd| tape.push(cmd);
    press(c, r, 0, 10)?;
    markets(
        c,
        r,
        &mut inspect,
        &[
            (
                116,
                "farmer",
                &[
                    ("Potato", ""),
                    ("Watering_Can", ""),
                    ("Fertilizer", ""),
                    ("Plant_Cure", ""),
                ],
            ),
            (119, "general", &[("Stick", "")]),
            (117, "fisher", &[("Fishing_Rod", "")]),
        ],
    )?;
    let potato = item(c, "Potato")?;
    let stick = item(c, "Stick")?;
    let log = item(c, "Wooden_Log")?;
    let fish = item(c, "Raw_Fish")?;
    let before = c.play.hero.xp.values().sum::<f64>();
    // The pavement ends in a short, one-way drop. Leave the conservative
    // flat-ground path planner at the lip and let Expedition handle the fall.
    let lip = c.arrival().position + Vec3::new(0., 0., -39.);
    walk(c, r, c.arrival().position, None)?;
    walk(c, r, lip, None)?;
    let mut vault = false;
    for _ in 0..850 {
        let to = (lip - Vec3::Z * 16. - c.player.position).with_y(0.);
        if to.length() < 0.23 {
            break;
        }
        // A 75 cm rail separates the lane and the north rim. Use an
        // ordinary player jump once the character reaches the rail.
        let jump = !vault && c.player.position.z <= lip.z + 0.63;
        vault |= jump;
        let dir = to.normalize() * 0.97;
        let f = c.player.forward().with_y(0.).normalize();
        tick(
            c,
            r,
            Command {
                buttons: if jump { crate::hyper::session::JUMP } else { 0 },
                movement: [dir.dot(f.cross(Vec3::Y)), 0., dir.dot(f)],
                ..Default::default()
            },
        )?;
    }
    wait(c, r, 40)?;
    reach(c, r, FieldKind::Garden)?;
    work(c, r)?;
    if c.play.hero.bag.count(&potato) != 0 {
        return Err("Seed still in bag".into());
    }
    inspect(c, "seed");
    wait(c, r, 90)?;
    equip(c, r, "Watering_Can")?;
    work(c, r)?;
    inspect(c, "watered");
    wait(c, r, 110)?;
    equip(c, r, "Fertilizer")?;
    work(c, r)?;
    wait(c, r, 175)?;
    inspect(c, "fed");
    reach(c, r, FieldKind::Willow)?;
    work(c, r)?;
    if c.play.hero.bag.count(&stick) != 0 {
        return Err("Cutting debit failed".into());
    }
    wait(c, r, 190)?;
    inspect(c, "cutting");
    equip(c, r, "Fishing_Rod")?;
    reach(c, r, FieldKind::Shore)?;
    work(c, r)?;
    wait(c, r, 82)?;
    inspect(c, "cast");
    let until = |c: &mut Campaign, r: &mut dyn FnMut(Command), max: u32| -> Result<(), String> {
        for _ in 0..max {
            if c.field_hint().is_some_and(|h| h.ready) {
                return Ok(());
            }
            wait(c, r, 1)?;
        }
        Err(format!("Timeout at {:?}", c.field_hint()))
    };
    until(c, r, 500)?;
    wait(c, r, 25)?;
    inspect(c, "bite");
    wait(c, r, 45)?;
    work(c, r)?;
    until(c, r, 180)?;
    inspect(c, "settled");
    wait(c, r, 65)?;
    work(c, r)?;
    if c.play.hero.bag.count(&fish) != 1 {
        return Err("Catch missed".into());
    }
    inspect(c, "landed");
    wait(c, r, 130)?;
    reach(c, r, FieldKind::Willow)?;
    until(c, r, 2500)?;
    inspect(c, "willow");
    wait(c, r, 115)?;
    work(c, r)?;
    if c.play.hero.bag.count(&stick) != 1 || c.play.hero.bag.count(&log) != 1 {
        return Err("Coppice payout".into());
    }
    work(c, r)?;
    if c.play.hero.bag.count(&stick) != 0 {
        return Err("Replant debit failed".into());
    }
    reach(c, r, FieldKind::Garden)?;
    until(c, r, 2000)?;
    wait(c, r, 96)?;
    inspect(c, "harvest");
    work(c, r)?;
    if c.play.hero.bag.count(&potato) != 3
        || c.field_hint().is_none_or(|h| h.mastery != 3)
        || c.play.hero.xp.values().sum::<f64>() != before + 10.
    {
        return Err("Yield or skill mismatch".into());
    }
    inspect(c, "yield");
    wait(c, r, 150)?;
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn homestead_walk_and_restore() -> Result<(), String> {
    verify_stops(
        "wayfarer-1873",
        &[
            "seed", "fed", "cutting", "cast", "bite", "settled", "willow", "yield",
        ],
        |c, i| homestead_tour(c, i),
    )
}

#[test]
#[ignore = "requires mounted Hyper"]
fn homestead_leave_bank_swim_and_return() -> Result<(), String> {
    use foreplay_physics::expedition::Mode;
    let root = std::env::var_os("FOREPLAY_HYPER_ARCHIVE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        });
    let p = crate::hyper::Project::mount(&root)?;
    let fresh = || -> Result<Campaign, String> {
        let mut c = Campaign::open(&root, &p, p.showcase, Some("1873"))?;
        c.enable_wayfarer(&p)?;
        Ok(c)
    };
    let mut record = fresh()?;
    let mut end = 0;
    let tape = homestead_tour(&mut record, |c, label| {
        if label == "cast" {
            end = c.tick as usize;
        }
    })?;
    let mut c = fresh()?;
    for cmd in &tape[..end] {
        c.step(*cmd)?;
    }
    let shore = |c: &Campaign| {
        c.field_sites()
            .find(|s| s.kind == FieldKind::Shore)
            .unwrap()
    };
    assert!(shore(&c).planted);
    let bank = c.player.position;
    let swim = |c: &mut Campaign, dir: Vec3| {
        let f = c.player.forward().with_y(0.).normalize();
        tick(
            c,
            &mut |_| {},
            Command {
                movement: [dir.dot(f.cross(Vec3::Y)), 0., dir.dot(f)],
                ..Default::default()
            },
        )
    };
    for _ in 0..950 {
        swim(&mut c, Vec3::NEG_Z * 0.95)?;
        if c.player.mode == Mode::Swimming {
            break;
        }
    }
    assert_eq!(
        c.player.mode,
        Mode::Swimming,
        "{:?} from {bank:?}",
        c.player.position
    );
    assert!(!shore(&c).planted);
    press(&mut c, &mut |_| {}, 0, 19)?;
    assert!(!shore(&c).planted);
    for _ in 0..1200 {
        let scale = ((bank.z - c.player.position.z) * 0.56).clamp(0.08, 0.95);
        swim(&mut c, Vec3::Z * scale)?;
        if c.player.position.distance(bank) < 0.15 {
            break;
        }
    }
    wait(&mut c, &mut |_| {}, 36)?;
    assert_eq!(c.player.mode, Mode::Grounded);
    assert!(
        c.field_hint().is_some_and(|h| h.ready),
        "{:?} from {bank:?}",
        c.player.position
    );
    work(&mut c, &mut |_| {})?;
    assert!(shore(&c).planted);
    Ok(())
}
