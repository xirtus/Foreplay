// SPDX-License-Identifier: MPL-2.0
//! LI_Distance. Wait inside the stationary range for the mobile sensor's
//! entire pass, then leave both. The display continues moving during waits.
use super::*;
pub fn distance_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5691 {
        return Err("Start at LI_Distance".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let start = c.player.position;
    let center = c.proximity_displays().ok_or("No active display")?[0].center;
    let axis = (start - center).with_y(0.).normalize();
    workshop::wait(c, emit, 72)?;
    inspect(c, "distant");
    walk(c, emit, center + axis * 3., None)?;
    let get = |c: &Campaign| c.proximity_displays().unwrap().map(|p| p.state);
    if get(c)[0] != Some(true) {
        return Err(format!(
            "Outside the fixed radius at {:?}",
            c.player.position
        ));
    }
    inspect(c, "entered");
    if c.tick > 1400 {
        return Err("Missed orbit".into());
    }
    for (at, flag, name) in [
        (1440, None, "halfway"),
        (2064, Some(true), "together"),
        (2520, Some(false), "departing"),
    ] {
        workshop::wait(c, emit, at - c.tick)?;
        if get(c) != [Some(true), flag] {
            return Err(format!(
                "Expected {name} at {at}, observed {:?} / {:?}",
                get(c),
                c.player.position
            ));
        }
        inspect(c, name);
    }
    walk(c, emit, start, None)?;
    let dir = center - c.player.position;
    let yaw = dir.x.atan2(-dir.z) - c.player.yaw;
    tick(
        c,
        emit,
        Command {
            look: [yaw.sin().atan2(yaw.cos()), 0.],
            ..Default::default()
        },
    )?;
    workshop::wait(c, emit, 180)?;
    if get(c) != [Some(false), Some(false)] {
        return Err("Failed to clear displays".into());
    }
    inspect(c, "vacant");
    Ok(tape)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn distance_trip_reloads_both_proximity_sensors() -> Result<(), String> {
    verify_stops(
        "5691",
        &[
            "distant",
            "entered",
            "halfway",
            "together",
            "departing",
            "vacant",
        ],
        |c, i| distance_tour(c, i),
    )
}
