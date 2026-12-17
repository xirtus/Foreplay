// SPDX-License-Identifier: MPL-2.0
use super::*;

pub fn village_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1907 {
        return Err("Start at LI_Level_Instance_Manager".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 90)?;
    let original = c.village_parts().collect::<Vec<_>>();
    if original.len() != 32 || original.iter().filter(|p| p.1).count() != 16 {
        return Err("No paired village".into());
    }
    inspect(c, "village");
    for (export, label) in [
        (36, "ruins"),
        (34, "restore"),
        (35, "greeting"),
        (33, "unload"),
    ] {
        let target = c.village_pad(export).ok_or("Missing pad")?;
        let changed = |c: &Campaign| match export {
            35 => c.instance_label().is_some(),
            33 => c.instance_label().is_none(),
            _ => c
                .village_parts()
                .zip(&original)
                .all(|(now, start)| now.0 == start.0 && (now.1 != start.1) == (export == 36)),
        };
        walk(c, r, target.with_y(c.player.position.y), None)?;
        for _ in 0..170 {
            if changed(c) {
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
        if !changed(c) {
            return Err(format!(
                "Failed {label} at {:?}, pad {target:?}",
                c.player.position
            ));
        }
        let focus = c
            .village_focus(matches!(export, 33 | 35))
            .ok_or("Missing anchor")?;
        let delta = focus - c.player.position;
        let angle = delta.x.atan2(-delta.z) - c.player.yaw;
        tick(
            c,
            r,
            Command {
                look: [angle.sin().atan2(angle.cos()), 0.],
                ..Default::default()
            },
        )?;
        workshop::wait(c, r, 70)?;
        inspect(c, label);
        workshop::wait(c, r, 150)?;
    }
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper mount"]
fn village_tour_restores() -> Result<(), String> {
    verify_stops(
        "1907",
        &["village", "ruins", "restore", "greeting", "unload"],
        |c, i| village_tour(c, i),
    )
}
