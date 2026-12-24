// SPDX-License-Identifier: MPL-2.0
//! A standalone Player Manager level with authored starts, not a category jump.
use super::*;
pub fn roster_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5661 {
        return Err("Start on LI_OMF_Player_Manager".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    for (export, label) in [
        (93, "create-third"),
        (93, "create-fourth"),
        (93, "limit"),
        (96, "roster-one"),
        (97, "roster-two"),
        (98, "roster-three"),
        (99, "roster-four"),
        (89, "balance"),
        (110, "toggle"),
        (109, "waiting"),
        (84, "active"),
        (88, "team-point"),
        (85, "player-point"),
        (86, "deduction"),
        (87, "assist"),
        (104, "remove-point"),
        (94, "round-end"),
    ] {
        let center = c.play.roster.target(export).ok_or("Missing team pad")?;
        let goal = center.with_y(c.player.position.y);
        if c.play.roster.at(export) {
            walk(c, r, goal - Vec3::X * 5., None)?;
        }
        walk(c, r, goal, None)?;
        for _ in 0..105 {
            let delta = (center - c.player.position).with_y(0.);
            if delta.length() < 0.6 {
                break;
            }
            let forward = c.player.forward().with_y(0.).normalize_or_zero();
            let wish = delta.normalize_or_zero() * 0.40;
            tick(
                c,
                r,
                Command {
                    movement: [wish.dot(forward.cross(Vec3::Y)), 0., wish.dot(forward)],
                    ..Default::default()
                },
            )?;
        }
        workshop::wait(c, r, 20)?;
        let score = c.play.roster.scores().ok_or_else(|| {
            format!(
                "No roster {:?} {center:?} {:?}",
                c.player.position,
                c.arrival().position
            )
        })?;
        if !c.play.roster.at(export) {
            return Err(format!(
                "Missed {label}, at {:?}, target {center:?}, score {score:?}",
                c.player.position
            ));
        }
        let expected = match export {
            93 | 96 => (Some(0), 0, 0),
            97 => (Some(1), 0, 0),
            98 => (Some(2), 0, 0),
            88 => (Some(3), 0, 1),
            85 | 87 => (Some(3), 2, 1),
            86 => (Some(3), 1, 1),
            104 | 94 => (Some(3), 2, 0),
            _ => (Some(3), 0, 0),
        };
        if score != expected {
            return Err(format!("{label} {score:?} expected {expected:?}"));
        }
        inspect(c, label);
        workshop::wait(c, r, 144)?;
    }
    Ok(tape)
}
#[test]
#[ignore = "requires local Hyper mount"]
fn roster_walk_resumes_at_pad() -> Result<(), String> {
    verify_stops(
        "map-LI_OMF_Player_Manager",
        &[
            "roster-two",
            "active",
            "team-point",
            "deduction",
            "round-end",
        ],
        |c, i| roster_tour(c, i),
    )
}
