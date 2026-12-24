// SPDX-License-Identifier: MPL-2.0
//! Physical walks through LI_Network and LI_OMF_Session_Manager.
use super::*;
use crate::hyper::session::exhibits::Phase;
fn boards(
    c: &mut Campaign,
    clock: bool,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != if clock { 8900 } else { 5567 } {
        return Err("Wrong display entrance".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 75)?;
    let order: &[(usize, &str)] = if clock {
        &[
            (0, "countdown"),
            (5, "timed"),
            (2, "paused"),
            (3, "resumed"),
            (4, "unlimited"),
            (1, "finished"),
        ]
    } else {
        &[(1, "single"), (2, "trio"), (0, "five"), (3, "reset")]
    };
    for &(i, label) in order {
        let target = c
            .exhibit_control(clock, i)
            .ok_or("Missing exhibit")?
            .with_y(c.player.position.y);
        let changed = |game: &Campaign| {
            if clock {
                match (i, game.clock_phase()) {
                    (0, Some((Phase::Preparing, _)))
                    | (2, Some((Phase::Paused, _)))
                    | (4, Some((Phase::Running, 0)))
                    | (1, Some((Phase::Finished, 0))) => true,
                    (5, Some((Phase::Running, n))) => n > 3450,
                    (3, Some((Phase::Running, n))) => n > 0,
                    _ => false,
                }
            } else {
                game.cube_label().is_some_and(|(_, n)| n == [5, 1, 3, 0][i])
            }
        };
        // Stop outside the trigger, then continue under movement controls
        // until the intended event fires. A neighbouring pad is not sufficient.
        walk(c, r, target, None)?;

        for _ in 0..210 {
            if changed(c) {
                break;
            }
            let f = c.player.forward().with_y(0.).normalize_or_zero();
            let wish = (target - c.player.position).with_y(0.).normalize_or_zero() * 0.48;
            tick(
                c,
                r,
                Command {
                    movement: [wish.dot(f.cross(Vec3::Y)), 0., wish.dot(f)],
                    ..Default::default()
                },
            )?;
        }
        if !changed(c) {
            return Err(format!("Missed {label} {:?}", c.clock_phase()));
        }
        let focus = if clock {
            c.session_label().ok_or("Missing session display")?.0
        } else {
            c.cube_label().ok_or("Missing cube display")?.0
        };
        let d = focus - c.player.position;
        let a = d.x.atan2(-d.z) - c.player.yaw;
        tick(
            c,
            r,
            Command {
                look: [a.sin().atan2(a.cos()), 0.],
                ..Default::default()
            },
        )?;
        workshop::wait(c, r, 30)?;
        if !changed(c) || !clock && c.cube_parts().filter(|p| p.1).count() != [5, 1, 3, 0][i] {
            return Err(format!("Display did not settle at {label}"));
        }
        inspect(c, label);
        workshop::wait(c, r, if clock { 155 } else { 145 })?;
    }
    Ok(tape)
}
pub fn network_tour(
    c: &mut Campaign,
    inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    boards(c, false, inspect)
}
pub fn clock_tour(
    c: &mut Campaign,
    inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    boards(c, true, inspect)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn network_tour_restores() -> Result<(), String> {
    verify_stops("5567", &["single", "trio", "five", "reset"], |c, i| {
        network_tour(c, i)
    })
}
#[test]
#[ignore = "requires mounted Hyper"]
fn clock_tour_restores() -> Result<(), String> {
    verify_stops(
        "8900",
        &[
            "countdown",
            "timed",
            "paused",
            "resumed",
            "unlimited",
            "finished",
        ],
        |c, i| clock_tour(c, i),
    )
}

#[test]
#[ignore = "requires mounted Hyper and its gallery receipt"]
fn mounted_exhibit_playback_receipts() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("port_mounts/port-archives/hyper-gamedev-suite");
    let project = crate::hyper::Project::mount(&dir)?;
    // Retain the original showcase acceptance points independently of
    // rolling gallery generations. Include both the intro and terminal hold.
    let clock = [
        (0, 0x9c86eeb40abe0a8d_u64),
        (882, 0xf0faac1ed6f85cfd),
        (1191, 0xd8f43b80a83d206e),
        (1559, 0xa84ecbed7a4e01a6),
        (1924, 0x87e502e9d4820c55),
        (2290, 0x3aebe347e61c0939),
        (2656, 0xabff15985f402ae3),
        (2996, 0xf85e955c611e935f),
    ];
    let network = [
        (0, 0x604c6cd7d7080122_u64),
        (667, 0xcfd92499ea4372da),
        (1150, 0x4d133898dfb60d83),
        (1997, 0x1dd909979f01aed1),
        (2414, 0xcc202e0028666dbf),
        (2744, 0x43f6f0efb7c105f1),
    ];
    for (arrival, name, expected) in [
        ("8900", "clock", &clock[..]),
        ("5567", "network", &network[..]),
    ] {
        let mut c = Campaign::open(&dir, &project, project.showcase, Some(arrival))?;
        let mut stops = vec![(c.tick, c.digest())];
        let mut record = |game: &Campaign, _: &str| stops.push((game.tick, game.digest()));
        let commands = if arrival == "8900" {
            clock_tour(&mut c, &mut record)?
        } else {
            network_tour(&mut c, &mut record)?
        };
        assert_eq!(commands.len(), c.tick as usize);
        // Tour::complete appends the gallery hold and aligns at four ticks.
        let end = (c.tick + 184).next_multiple_of(4);
        while c.tick < end {
            c.step(Command::default())?
        }
        stops.push((c.tick, c.digest()));
        assert_eq!(stops, expected);
        println!(
            "{name} {} points, {} ticks, {:016x}",
            expected.len(),
            c.tick,
            c.digest()
        );
    }
    Ok(())
}
