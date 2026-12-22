// SPDX-License-Identifier: MPL-2.0
//! Walk a dry surface lane, compare the wet lane and enter shallow water.
use super::super::StepSurface::{Cloth, Grass, Rock, Sand, Snow, Water, Wood};
use super::*;

pub fn footsteps_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1689 {
        return Err("Start at LI_Footsteps".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    for (id, kind, label) in [
        (411, Grass, "wet-grass"),
        (399, Grass, "dry-grass"),
        (400, Rock, "rock"),
        (401, Snow, "snow"),
        (402, Wood, "wood"),
        (69, Water, "shallow"),
        (398, Sand, "sand"),
        (405, Cloth, "cloth"),
        (76, Water, "water"),
    ] {
        let target = c
            .play
            .walkway
            .target(id)
            .ok_or("Missing surface")?
            .with_y(c.player.position.y);
        walk(c, r, target, None)?;
        for _ in 0..180 {
            let delta = (target - c.player.position).with_y(0.);
            if delta.length() < 0.45 {
                break;
            }
            let forward = c.player.forward().with_y(0.).normalize_or_zero();
            let wish = delta.normalize_or_zero() * 0.5;
            tick(
                c,
                r,
                Command {
                    movement: [wish.dot(forward.cross(Vec3::Y)), 0., wish.dot(forward)],
                    ..Default::default()
                },
            )?;
        }
        workshop::wait(c, r, 18)?;
        let contact = c.play.footing(c.player.position);
        if contact
            .is_none_or(|f| f.surface != kind || f.splash != (id == 411) || f.shallow != (id == 69))
        {
            return Err(format!(
                "Missed {label}: {contact:?} at {:?} vs {target:?}",
                c.player.position
            ));
        }
        inspect(c, label);
        workshop::wait(c, r, 65)?;
    }
    Ok(tape)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn footsteps_tour_checks_wet_and_dry() -> Result<(), String> {
    verify_stops(
        "1689",
        &["wet-grass", "wood", "shallow", "water"],
        |c, i| footsteps_tour(c, i),
    )
}
