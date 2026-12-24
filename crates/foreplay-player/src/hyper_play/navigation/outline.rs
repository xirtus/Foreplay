// SPDX-License-Identifier: MPL-2.0
//! Walk the four attached overlap sensors in LI_Outliner. Steering uses
//! ordinary campaign input and the same capsule support as interactive play.
use super::*;
pub fn outline_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5634 {
        return Err("Start at LI_Outliner".into());
    }
    let handles = c.outline_controls().collect::<Vec<_>>();
    if handles.len() != 4 || c.symbol_motion().count() < 2 {
        return Err("Missing outline controls or gallery".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let axis = (handles[0].0 - handles[0].1).with_y(0.).normalize();
    let floor = c.player.position.y;
    workshop::wait(c, emit, 60)?;
    inspect(c, "gallery");
    for (i, name) in ["amber", "scarlet", "indigo", "through", "screened"]
        .into_iter()
        .enumerate()
    {
        let (p, look, _) = handles[i.min(3)];
        let near = p.with_y(floor) + Vec3::Z * 0.43;
        precise_approach(c, emit, near + Vec3::Z * 0.36 + axis * 0.32, look)?;
        precise_approach(c, emit, near, look)?;
        let actual = c
            .outline_controls()
            .enumerate()
            .fold(0, |mask, (j, x)| mask | ((x.2 as usize) << j));
        if actual != [1, 3, 7, 15, 7][i] {
            return Err(format!(
                "At {name} sensor {p:?} with feet {:?}, got mask {actual}",
                c.player.position
            ));
        }
        inspect(c, name);
    }
    let focus = c
        .symbol_motion()
        .nth(2)
        .ok_or("Missing gallery symbol")?
        .1
        .w_axis
        .truncate();
    precise_approach(c, emit, focus.with_y(floor) + axis * 3.5, focus)?;
    workshop::wait(c, emit, 72)?;
    inspect(c, "symbols");
    Ok(tape)
}
#[test]
#[ignore = "needs local Hyper"]
fn outline_trip_reloads_all_switches() -> Result<(), String> {
    verify_stops(
        "5634",
        &[
            "gallery", "amber", "scarlet", "indigo", "through", "screened", "symbols",
        ],
        |c, i| outline_tour(c, i),
    )
}
