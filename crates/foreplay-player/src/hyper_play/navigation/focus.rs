// SPDX-License-Identifier: MPL-2.0
//! Walk to the tagged LI_Attributes guide. The optional Wayfarer walk
//! follows LI_Ping's animated backpack and plays a rhythm game.
use super::*;
use foreplay_ir::IrValue;

pub fn focus_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 136 {
        return Err("Start at LI_Attributes".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let guide = c
        .world
        .scene
        .nodes
        .values()
        .find_map(|n| {
            let IrValue::Vec3(p) = n.properties.get("position")? else {
                return None;
            };
            (n.class_name == "CH_AttributeManager_C"
                && n.properties.get("export_id") == Some(&IrValue::I64(294)))
            .then_some(Vec3::from_array(*p))
        })
        .ok_or("Missing attribute guide")?;
    workshop::wait(c, r, 55)?;
    let base = guide.with_y(c.player.position.y);
    let near = base + (c.player.position - base).normalize_or_zero() * 3.;
    walk(c, r, near, None)?;
    let initial = c.focus_view().ok_or("No nearby guide")?;
    if initial.practice || initial.position.distance(guide) > 1. {
        return Err("Incorrect guide selected".into());
    }
    inspect(c, "approach-guide");
    workshop::wait(c, r, 90)?;
    press(c, r, 0, 17)?;
    if c.focus_view().is_none_or(|v| !v.locked) {
        return Err("Focus rejected".into());
    }
    inspect(c, "focus-guide");
    let start = c.player.position;
    for _ in 0..90 {
        tick(
            c,
            r,
            Command {
                movement: [0.45, 0., 0.],
                ..Default::default()
            },
        )?;
    }
    let held = c.focus_view().ok_or("Lost guide")?;
    if !held.locked
        || start.distance(c.player.position) < 0.3
        || (held.position - c.player.position)
            .with_y(0.)
            .normalize_or_zero()
            .dot(c.player.forward().with_y(0.).normalize_or_zero())
            < 0.99
    {
        return Err("Guide did not stay in focus".into());
    }
    inspect(c, "hold-guide");
    workshop::wait(c, r, 150)?;
    press(c, r, 0, 17)?;
    if c.focus_view().is_none_or(|v| v.locked) {
        return Err("Did not release guide".into());
    }
    inspect(c, "clear-guide");
    workshop::wait(c, r, 120)?;
    Ok(tape)
}
pub fn chime_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5650 || !c.play.wayfarer_enabled() {
        return Err("Start Wayfarer at LI_Ping".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 62)?;
    let marker = |game: &Campaign| {
        game.focus_view().filter(|v| v.practice).ok_or_else(|| {
            format!(
                "No courier by {:?} / {:?}",
                game.player.position,
                game.ping_focus()
            )
        })
    };
    let start = marker(c)?;
    inspect(c, "courier");
    workshop::wait(c, r, 57)?;
    press(c, r, 0, 17)?;
    if !marker(c)?.locked {
        return Err("Courier focus missing".into());
    }
    inspect(c, "listen");
    let mut pulse =
        |c: &mut Campaign, at: u32, score: u32, chain: u32, label: &str| -> Result<(), String> {
            while c.tick + 1 < at {
                tick(c, r, Command::default())?;
            }
            let before = marker(c)?;
            press(c, r, 0, 18)?;
            let after = marker(c)?;
            if after.score != score
                || after.chain != chain
                || after.mana >= before.mana
                || after.cooldown != 72
                || !after.locked
            {
                return Err(format!("Unexpected pulse {label}: {before:?} -> {after:?}"));
            }
            inspect(c, label);
            press(c, r, 0, 18)?;
            let rejected = marker(c)?;
            if rejected.mana + 0.001 < after.mana
                || rejected.cooldown != 71
                || rejected.score != after.score
            {
                return Err("Cooldown bypass".into());
            }
            Ok(())
        };
    pulse(c, 240, 1, 1, "resonate")?;
    pulse(c, 360, 1, 0, "off-beat")?;
    pulse(c, 480, 2, 1, "harmony")?;
    workshop::wait(c, r, 156)?;
    if start.position.distance(marker(c)?.position) < 0.05 {
        return Err("Stationary courier".into());
    }
    press(c, r, 0, 17)?;
    if marker(c)?.locked {
        return Err("Courier still held".into());
    }
    inspect(c, "release");
    workshop::wait(c, r, 120)?;
    Ok(tape)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn focus_tour_restores_guide() -> Result<(), String> {
    verify_stops(
        "136",
        &["approach-guide", "focus-guide", "hold-guide", "clear-guide"],
        |c, i| focus_tour(c, i),
    )
}
#[test]
#[ignore = "requires mounted Hyper"]
fn chime_tour_restores_timing() -> Result<(), String> {
    verify_stops(
        "wayfarer-5650",
        &[
            "courier", "listen", "resonate", "off-beat", "harmony", "release",
        ],
        |c, i| {
            let tape = chime_tour(c, i)?;
            let replay = c.verify_replay(&c.export_replay()?)?;
            assert_eq!(replay.digest(), c.digest());
            assert_eq!(replay.focus_view(), c.focus_view());
            Ok(tape)
        },
    )
}

/// A second response to the moving practice target. Guarding consumes
/// movement stamina and has its own narrower timing and recovery.
pub fn guard_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5650 || !c.play.wayfarer_enabled() {
        return Err("Start Wayfarer at LI_Ping".into());
    }
    let mut tape = vec![];
    let record = &mut |cmd| tape.push(cmd);
    workshop::wait(c, record, 119)?;
    press(c, record, 0, 17)?;
    let read = |c: &Campaign| {
        c.focus_view()
            .filter(|p| p.locked && p.practice)
            .ok_or("Focus lost")
    };
    read(c)?;
    inspect(c, "guard-watch");
    for (at, expected, stage) in [
        (240, 1, "guard-hit"),
        (360, 1, "guard-miss"),
        (480, 2, "guard-return"),
    ] {
        workshop::wait(c, record, at - c.tick - 1)?;
        let stamina = c.player.stamina;
        let mana = read(c)?.mana;
        press(c, record, 0, 21)?;
        let v = read(c)?;
        if v.guarded != expected
            || v.guard_recovery != 56
            || c.player.stamina > stamina - 11.
            || (v.mana - mana).abs() > 0.1
            || v.score != 0
        {
            return Err(format!("Wrong guard outcome at {stage}"));
        }
        inspect(c, stage);
        let stamina = c.player.stamina;
        press(c, record, 0, 21)?;
        if c.player.stamina < stamina || read(c)?.guard_recovery != 55 {
            return Err("Recovery rejection spent stamina".into());
        }
    }
    workshop::wait(c, record, 65)?;
    press(c, record, 0, 17)?;
    inspect(c, "guard-clear");
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn guard_tour_restores_stamina_and_gate() -> Result<(), String> {
    verify_stops(
        "wayfarer-5650",
        &[
            "guard-watch",
            "guard-hit",
            "guard-miss",
            "guard-return",
            "guard-clear",
        ],
        |c, i| guard_tour(c, i),
    )
}
