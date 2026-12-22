// SPDX-License-Identifier: MPL-2.0
//! Visit the two introductory sites on foot, then revisit a discovered
//! passage from the native journal without starting another encounter.
use super::*;
use crate::hyper::session::{ALTERNATE, CONFIRM, SPRINT};
use foreplay_ir::IrValue;

fn hold(c: &mut Campaign, emit: &mut dyn FnMut(Command), ticks: u32) -> Result<(), String> {
    for _ in 0..ticks {
        tick(c, emit, Command::default())?;
    }
    Ok(())
}
pub fn library_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 9444 {
        return Err("Start at LI_GDS-C".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    hold(c, emit, 35)?;
    press(c, emit, ALTERNATE, 0)?;
    if c.play.discovery_count() != 1 {
        return Err(format!("First guide missing / {}", c.play.action()));
    }
    inspect(c, "orientation");
    hold(c, emit, 420)?;
    press(c, emit, BACK, 0)?;
    let target = c
        .world
        .scene
        .nodes
        .values()
        .find_map(|n| {
            let IrValue::Vec3(p) = n.properties.get("position")? else {
                return None;
            };
            (n.class_name == "BP_Overlap_StartVisualNovel_C").then_some(Vec3::from_array(*p))
        })
        .ok_or("No mounted introduction")?;
    walk(c, emit, target, None)?;
    press(c, emit, INTERACT, 0)?;
    for (name, image) in [("prologue", 9438), ("opening", 9438), ("horizon", 9437)] {
        if c.play
            .narrative_panel()
            .is_none_or(|p| p.background != Some(image))
        {
            return Err(format!("Missing {name} / {}", c.play.action()));
        }
        inspect(c, name);
        hold(c, emit, 420)?;
        press(c, emit, CONFIRM, 0)?;
    }
    press(c, emit, ALTERNATE, 0)?;
    if c.play.discovery_count() != 5 {
        return Err(format!("Guide count {}", c.play.discovery_count()));
    }
    inspect(c, "welcome");
    hold(c, emit, 300)?;
    press(c, emit, BACK, 0)?;
    press(c, emit, SPRINT | QUESTS, 0)?;
    if c.play
        .narrative_panel()
        .is_none_or(|p| p.options.len() != 5)
    {
        return Err("Expected five discoveries".into());
    }
    inspect(c, "index");
    hold(c, emit, 300)?;
    press(c, emit, 0, 4)?;
    if c.play
        .narrative_panel()
        .is_none_or(|p| p.background != Some(9437))
        || c.play.narrative_line().is_some()
    {
        return Err("Missing silent review".into());
    }
    inspect(c, "reread");
    hold(c, emit, 300)?;
    press(c, emit, SPRINT | QUESTS, 0)?;
    if !c.play.walking() {
        return Err("Journal did not close".into());
    }
    Ok(tape)
}

#[test]
#[ignore = "requires private Hyper mount"]
fn library_replay_walk() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &p, p.showcase, Some("9444"));
    let mut c = open()?;
    let mut checkpoints = vec![];
    let tape = library_tour(&mut c, |c, label| {
        println!("{} {label}", c.tick);
        if matches!(label, "opening" | "reread") {
            checkpoints.push((c.tick, c.digest()))
        }
    })?;
    let mut replay = open()?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("foreplay-journal-{nonce}")),
        "book",
    )
    .map_err(|e| e.to_string())?;
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        replay.step(cmd)?;
        if let Some((_, h)) = checkpoints.iter().find(|(t, _)| *t == replay.tick) {
            replay.save(&slot)?;
            let (loaded, backup) = replay.load(&slot)?;
            assert!(!backup);
            assert_eq!(*h, loaded.digest());
            replay = loaded;
        }
    }
    assert_eq!(checkpoints.len(), 2);
    assert_eq!(c.digest(), replay.digest());
    println!("{} ticks / {:016x}", c.tick, c.digest());
    Ok(())
}

/// Visit the welcome volume, custom widget and all nine anchors in the
/// information exhibit. Each pause allows the previous prompt to expire.
pub fn prompt_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1717 {
        return Err("Start at LI_Information".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    for (id, row, col, label) in [
        (50, 0, 1, "notice"),
        (49, 0, 0, "custom"),
        (46, 0, 2, "top-right"),
        (47, 1, 2, "right"),
        (48, 2, 2, "bottom-right"),
        (42, 2, 1, "bottom"),
        (41, 1, 1, "center"),
        (40, 0, 1, "top"),
        (43, 0, 0, "top-left"),
        (44, 1, 0, "left"),
        (45, 2, 0, "bottom-left"),
    ] {
        let target = c
            .world
            .scene
            .nodes
            .values()
            .find_map(|n| {
                let p = &n.properties;
                let IrValue::Vec3(pos) = p.get("position")? else {
                    return None;
                };
                (p.get("package_id") == Some(&IrValue::I64(1717))
                    && p.get("export_id") == Some(&IrValue::I64(id)))
                .then_some(Vec3::from_array(*pos))
            })
            .ok_or("Missing prompt marker")?;
        let aim = target.with_y(c.player.position.y)
            + (target - c.player.position).with_y(0.).normalize_or_zero() * 1.95;
        walk(c, emit, aim, None)?;
        if !c
            .play
            .information_prompts()
            .any(|v| v.row == row && v.column == col && v.custom == (id == 49) && v.remaining > 0.)
        {
            return Err(format!(
                "Missed {label} at {:?} / {target:?}",
                c.player.position
            ));
        }
        inspect(c, label);
        hold(c, emit, 150)?;
    }
    hold(c, emit, 240)?;
    if c.play.information_prompts().next().is_some() {
        return Err("Stale prompt".into());
    }
    Ok(tape)
}
#[test]
#[ignore = "requires private Hyper mount"]
fn information_walk() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let mut c = Campaign::open(&dir, &p, p.showcase, Some("1717"))?;
    let mut labels = vec![];
    let tape = prompt_tour(&mut c, |c, label| {
        println!("{} {label}", c.tick);
        labels.push((c.tick, label.to_string()))
    })?;
    assert_eq!(labels.len(), 11);
    assert!(tape.iter().all(|cmd| cmd.arrival.is_none()));
    assert_eq!(c.verify_replay(&c.export_replay()?)?.digest(), c.digest());
    println!("{} ticks / {:016x}", c.tick, c.digest());
    Ok(())
}

pub fn landmark_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5534 {
        return Err("Start at LI_MapAndTravel".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let mut targets = vec![];
    for n in c.world.scene.nodes.values() {
        if n.class_name != "BP_POI_Discoverable_C" {
            continue;
        }
        let Some(&IrValue::Vec3(pos)) = n.properties.get("position") else {
            return Err("POI position".into());
        };
        targets.push(Vec3::from_array(pos));
    }
    targets.sort_by(|a, b| {
        a.distance_squared(c.player.position)
            .total_cmp(&b.distance_squared(c.player.position))
    });
    if targets.len() != 3 {
        return Err("POI markers".into());
    }
    for (i, target) in targets.into_iter().enumerate() {
        let heading = (target - c.player.position).with_y(0.).normalize_or_zero();
        if i == 0 {
            walk(
                c,
                emit,
                target.with_y(c.player.position.y) - heading * 1.25,
                None,
            )?;
            if !c
                .play
                .discovered_places()
                .any(|v| v.position == target && v.label.is_none())
            {
                return Err(format!("No unknown marker {:?}", c.player.position));
            }
            inspect(c, "unknown");
            hold(c, emit, 120)?;
        }
        walk(
            c,
            emit,
            target.with_y(c.player.position.y) + heading * 1.1,
            None,
        )?;
        if !c
            .play
            .discovered_places()
            .any(|v| v.position == target && v.label.is_some())
        {
            return Err(format!("No named marker {:?}", c.player.position));
        }
        inspect(c, ["first", "second", "third"][i]);
        hold(c, emit, 180)?;
    }
    Ok(tape)
}
#[test]
#[ignore = "requires private Hyper mount"]
fn landmarks_walk_and_resume() -> Result<(), String> {
    verify_stops("5534", &["unknown", "second"], |c, inspect| {
        landmark_tour(c, inspect)
    })
}

pub fn marker_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5534 {
        return Err("Start at LI_MapAndTravel".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    for (export, n, label) in [
        (188, 1, "mark"),
        (190, 2, "pair"),
        (191, 1, "clear"),
        (189, 0, "done"),
    ] {
        let target = c
            .world
            .scene
            .nodes
            .values()
            .find_map(|node| {
                let props = &node.properties;
                let IrValue::Vec3(pos) = props.get("position")? else {
                    return None;
                };
                (props.get("package_id") == Some(&IrValue::I64(5534))
                    && props.get("export_id") == Some(&IrValue::I64(export)))
                .then_some(Vec3::from_array(*pos))
            })
            .ok_or("Quest trigger")?;
        let aim = target.with_y(c.player.position.y)
            + (target - c.player.position).with_y(0.).normalize_or_zero() * 1.55;
        walk(c, emit, aim, None)?;
        if c.play.quest_markers().count() != n {
            return Err(format!(
                "{label} missing at {:?} aiming at {target:?}",
                c.player.position
            ));
        }
        inspect(c, label);
        hold(c, emit, 150)?;
    }
    Ok(tape)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn markers_on_off() -> Result<(), String> {
    verify_stops("5534", &["pair", "clear", "done"], |c, i| marker_tour(c, i))
}

pub fn input_hint_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1725 {
        return Err("Start at LI_InputPrompt".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let target = c
        .world
        .scene
        .nodes
        .values()
        .find_map(|node| {
            let IrValue::Vec3(pos) = node.properties.get("position")? else {
                return None;
            };
            (node.class_name == "BP_TriggerBox_InputPrompt_C").then_some(Vec3::from_array(*pos))
        })
        .ok_or("input marker")?;
    let heading = (target - c.player.position).with_y(0.).normalize();
    for (direction, label) in [(1., "exit"), (-1., "reentry")] {
        let aim = target.with_y(c.player.position.y) + heading * direction * 3.6;
        walk(c, emit, aim, None)?;
        if target.with_y(0.).distance(c.player.position.with_y(0.)) <= 0.92 {
            return Err("Still inside input trigger".into());
        }
        let hint = c
            .play
            .information_prompts()
            .find(|p| p.interact)
            .ok_or_else(|| format!("No input prompt {:?} {target:?}", c.player.position))?;
        if hint.duration != 4. || hint.remaining <= 0. {
            return Err("Wrong input hint duration".into());
        }
        let remaining = (120. * hint.remaining).round() as u32;
        inspect(c, label);
        hold(c, emit, remaining - 1)?;
        if !c.play.information_prompts().any(|p| p.interact) {
            return Err("Input cue ended early".into());
        }
        hold(c, emit, 1)?;
        if c.play.information_prompts().any(|p| p.interact) {
            return Err("Input hint did not expire".into());
        }
        inspect(c, if direction > 0. { "expired" } else { "cleared" });
    }
    let (node, point) = super::social::subject(c, 1725, 20)?;
    walk(c, emit, point, None)?;
    press(c, emit, INTERACT, 0)?;
    if c.play.narrative_actor() != Some(node) {
        return Err("Missing input guide".into());
    }
    inspect(c, "binding");
    hold(c, emit, 300)?;
    press(c, emit, BACK, 0)?;
    Ok(tape)
}
#[test]
#[ignore = "requires mounted LI_InputPrompt"]
fn input_hint_retains_expiry_on_exit_and_rearms() -> Result<(), String> {
    verify_stops(
        "1725",
        &["exit", "expired", "reentry", "cleared", "binding"],
        |c, inspect| input_hint_tour(c, inspect),
    )
}
