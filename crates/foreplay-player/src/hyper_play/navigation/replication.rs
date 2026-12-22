// SPDX-License-Identifier: MPL-2.0
use super::*;
pub fn replication_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5729 {
        return Err("Start at LI_Replication".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 70)?;
    for (slot, name, hold) in [
        (1, "montage", 655),
        (0, "animation", 701),
        (2, "sound", 190),
        (3, "attached", 185),
    ] {
        let target = c
            .replica_triggers()
            .nth(slot)
            .ok_or("Missing replication pad")?
            .1;
        let initial = c.replica().counters()[slot];
        walk(c, r, target.with_y(c.player.position.y), None)?;
        for _ in 0..180 {
            if c.replica().counters()[slot] > initial {
                break;
            }
            tick(
                c,
                r,
                Command {
                    movement: [0., 0., 0.5],
                    ..Default::default()
                },
            )?;
        }
        if c.replica().counters()[slot] != initial + 1 {
            return Err(format!(
                "Failed {name} {target:?} from {:?} {:?}",
                c.player.position,
                c.replica()
            ));
        }
        inspect(c, name);
        workshop::wait(c, r, hold)?;
    }
    if !c.replica().spawned() {
        return Err("Missing attachment".into());
    }
    for (sign, n) in [(-1., 180), (1., 350)] {
        for _ in 0..n {
            tick(
                c,
                r,
                Command {
                    movement: [0., 0., sign * 0.42],
                    ..Default::default()
                },
            )?;
            if !c.replica().spawned() {
                break;
            }
        }
    }
    if c.replica().spawned() {
        return Err("Attachment not removed".into());
    }
    inspect(c, "detached");
    workshop::wait(c, r, 125)?;
    Ok(tape)
}
#[test]
#[ignore = "requires local Hyper mount"]
fn replication_tour_restores() -> Result<(), String> {
    verify_stops(
        "5729",
        &["montage", "animation", "sound", "attached", "detached"],
        |c, i| replication_tour(c, i),
    )
}
