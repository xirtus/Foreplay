// SPDX-License-Identifier: MPL-2.0
//! Controller-only gate approach. The UI owns the explicit confirmation
//! boundary, so none of these commands invokes indexed travel.
use super::*;

pub fn transfer_leg(
    c: &mut Campaign,
    destination: u32,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    let label = match (c.map, destination) {
        (8872, 8875) => "cave-return",
        (8873, 8875) => "partition-return",
        (_, 8872) => "cave-gate",
        (_, 8873) => "partition-gate",
        _ => return Err("Not a transfer route".into()),
    };
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let gate = c
        .transfer_point(destination)
        .ok_or("Transfer gate not placed")?;
    if c.map == 8872 && destination == 8875 {
        let item = c
            .play
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| matches!(o.kind, Kind::Pickup(_, _)) && !c.play.taken(o.node))
            .min_by(|(_, a), (_, b)| {
                a.pos
                    .distance_squared(c.player.position)
                    .total_cmp(&b.pos.distance_squared(c.player.position))
            });
        if let Some((i, object)) = item {
            let (node, pos) = (object.node, object.pos);
            walk(c, r, pos, Some(node))?;
            if c.play.near != Some(i) {
                return Err(format!(
                    "Missed cave item {pos:?} at {:?}",
                    c.player.position
                ));
            }
            press(c, r, INTERACT, 0)?;
            if !c.play.taken(node) {
                return Err("Cave pickup failed".into());
            }
            inspect(c, "cave-log");
            workshop::wait(c, r, 125)?;
        }
    }
    if c.transfer_target().is_none() {
        walk(c, r, gate.with_y(c.player.position.y), None)?;
    }
    for _ in 0..180 {
        if c.transfer_target()
            .is_some_and(|v| v.destination == destination)
        {
            break;
        }
        let delta = (gate - c.player.position).with_y(0.).normalize_or_zero() * 0.38;
        let f = c.player.forward().with_y(0.).normalize_or_zero();
        tick(
            c,
            r,
            Command {
                movement: [delta.dot(f.cross(Vec3::Y)), 0., delta.dot(f)],
                ..Default::default()
            },
        )?;
    }
    let delta = gate - c.player.position;
    let yaw = delta.x.atan2(-delta.z) - c.player.yaw;
    tick(
        c,
        r,
        Command {
            look: [yaw.sin().atan2(yaw.cos()), 0.],
            ..Default::default()
        },
    )?;
    workshop::wait(c, r, 70)?;
    if c.transfer_target().map(|t| t.destination) != Some(destination) {
        return Err(format!(
            "Missed {label} at {:?} toward {gate:?}",
            c.player.position
        ));
    }
    inspect(c, label);
    Ok(tape)
}

/// Approach the nearest mounted save box, observe its initial material,
/// then send one ordinary interaction and hold the changed view.
pub fn color_leg(
    game: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    let (first, next) = match game.map {
        8872 => ("cave-before", "cave-color"),
        8873 => ("partition-before", "partition-color"),
        _ => ("box-before", "box-color"),
    };
    let (index, _) = game
        .color_boxes()
        .min_by(|a, b| {
            let distance = |i: usize| {
                game.placements[i]
                    .matrix
                    .w_axis
                    .truncate()
                    .distance_squared(game.player.position)
            };
            distance(a.0).total_cmp(&distance(b.0))
        })
        .ok_or("Missing box")?;
    let pos = game.placements[index].matrix.w_axis.truncate();
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    walk(game, r, pos, None)?;
    for _ in 0..115 {
        if game.color_target().is_some() {
            break;
        }
        tick(
            game,
            r,
            Command {
                movement: [0., 0., 0.36],
                ..Default::default()
            },
        )?;
    }
    let index = game.color_target().ok_or_else(|| {
        format!(
            "No target {pos:?} from {:?} {}",
            game.player.position,
            game.play.action()
        )
    })?;
    let color = |game: &Campaign| {
        game.color_boxes()
            .find(|p| p.0 == index)
            .map(|p| p.1)
            .ok_or("Missing colored part")
    };
    let before = color(game)?;
    workshop::wait(game, r, 50)?;
    inspect(game, first);
    workshop::wait(game, r, 75)?;
    press(game, r, INTERACT, 0)?;
    workshop::wait(game, r, 32)?;
    let after = color(game)?;
    if [before[1], before[2], before[0]] != after {
        return Err("No color change".into());
    }
    inspect(game, next);
    workshop::wait(game, r, 115)?;
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_transfer_legs() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let proj = Project::mount(&dir)?;
    let mut home = Campaign::open(&dir, &proj, proj.showcase, Some("8875"))?;
    let walk_leg = |game: &mut Campaign, id| -> Result<(), String> {
        let tape = transfer_leg(game, id, |c, name| {
            println!("{name} {} {:?}", c.tick, c.player.position)
        })?;
        assert!(tape.iter().all(|cmd| cmd.arrival.is_none()));
        Ok(())
    };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("foreplay-travel-{nonce}")),
        "transfer",
    )
    .map_err(|e| e.to_string())?;
    assert!(home.open_transfer(&proj).is_err());
    for target in [8872, 8873] {
        walk_leg(&mut home, target)?;
        let start = home.digest();
        let mut away = home.open_transfer(&proj)?;
        assert!(away.visiting());
        assert_eq!(away.arrival().tag, home.transfer_target().unwrap().arrival);
        assert_eq!(away.play.hero.bag, home.play.hero.bag);
        assert!(away.save_to(&slot, None).is_err() && away.export_replay().is_err());
        assert!(
            away.step(Command {
                buttons: crate::hyper::session::GUEST,
                ..Default::default()
            })
            .is_err()
        );
        walk_leg(&mut away, 8875)?;
        assert_eq!(home.digest(), start);
        home.return_transfer(&away)?;
        assert_eq!(home.play.hero.bag, away.play.hero.bag);
        assert!(home.return_transfer(&away).is_err());
        assert!(home.export_replay().is_err());
        home.save(&slot)?;
        let (reloaded, backup) = home.load(&slot)?;
        assert!(!backup);
        assert_eq!(reloaded.digest(), home.digest());
        home = reloaded;
        println!("Returned {target} {:016x}", home.digest());
    }
    walk_leg(&mut home, 8872)?;
    let away = home.open_transfer(&proj)?;
    assert_eq!(away.play.taken_nodes().count(), 1);
    assert_eq!(away.play.hero.bag, home.play.hero.bag);
    Ok(())
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_color_boxes_persist_after_travel() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let proj = Project::mount(&dir)?;
    let mut home = Campaign::open(&dir, &proj, proj.showcase, Some("8875"))?;
    let color =
        |game: &Campaign, index: usize| game.color_boxes().find(|row| row.0 == index).unwrap().1;
    let change = |game: &mut Campaign| -> Result<(usize, [f32; 3]), String> {
        let mut changed = None;
        let tape = color_leg(game, |game, label| {
            println!("{} {} {label}", game.map, game.tick);
            changed = game.color_target();
        })?;
        assert_eq!(
            tape.iter()
                .filter(|cmd| cmd.buttons & INTERACT != 0)
                .count(),
            1
        );
        let index = changed.ok_or("No visible color stop")?;
        Ok((index, color(game, index)))
    };
    assert_eq!(home.color_boxes().count(), 3);
    let (main_index, main_color) = change(&mut home)?;
    assert_eq!(
        home.verify_replay(&home.export_replay()?)?.digest(),
        home.digest()
    );
    for (target, count) in [(8872, 3), (8873, 3580)] {
        transfer_leg(&mut home, target, |_, _| {})?;
        let mut away = home.open_transfer(&proj)?;
        assert_eq!(away.color_boxes().count(), count);
        let (index, after) = change(&mut away)?;
        transfer_leg(&mut away, 8875, |_, _| {})?;
        home.return_transfer(&away)?;
        assert_eq!(color(&home, main_index), main_color);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let slot = SaveSlot::in_directory(
            std::env::temp_dir().join(format!("foreplay-paint-{nonce}")),
            "paint",
        )
        .map_err(|e| e.to_string())?;
        home.save_to(&slot, None)?;
        let (restored, backup) = home.load(&slot)?;
        assert!(!backup);
        home = restored;
        transfer_leg(&mut home, target, |_, _| {})?;
        let mut again = home.open_transfer(&proj)?;
        assert_eq!(color(&again, index), after);
        transfer_leg(&mut again, 8875, |_, _| {})?;
        home.return_transfer(&again)?;
    }
    Ok(())
}
