// SPDX-License-Identifier: MPL-2.0
//! Local practice by the LI_Guide chest. Walks and input only.
use super::*;
use crate::hyper::session::{CONFIRM, LIFT, SPRINT};

pub fn starwheel_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1708 || !c.play.wayfarer_enabled() {
        return Err("Start Wayfarer in LI_Guide".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    inspect(c, "starwheel-start");
    guides::approach(c, r, 91)?;
    if !c.starwheel_ready() {
        return Err(format!(
            "Practice unavailable near guide: {}",
            c.play.action()
        ));
    }
    let before = c.play.hero().clone();
    let at = c.player.position;
    press(c, r, SPRINT | INTERACT, 0)?;
    let view = |g: &Campaign| g.starwheel().ok_or("Lost starwheel");
    inspect(c, "starwheel");
    press(c, r, CONFIRM, 0)?;
    workshop::wait(c, r, 130)?;
    if view(c)?.cooldown <= 0. {
        return Err("Miss did not cool down".into());
    }
    inspect(c, "starwheel-reset");
    press(c, r, BACK, 0)?;
    if !c.starwheel_ready() || c.starwheel().is_some() {
        return Err("Cancel left a wheel".into());
    }
    press(c, r, SPRINT | INTERACT, 0)?;
    for stage in 0..4 {
        for _ in 0..140 {
            let v = view(c)?;
            let delta = (v.target - v.phase + 0.5).rem_euclid(1.) - 0.5;
            if delta.abs() < 0.003 {
                break;
            }
            tick(
                c,
                r,
                Command {
                    movement: [delta.signum(), 0., 0.],
                    ..Default::default()
                },
            )?;
        }
        if !view(c)?.aligned {
            return Err("Unreachable target".into());
        }
        for i in 0..120 {
            let input = if stage % 2 == 0 {
                LIFT
            } else if i == 0 {
                CONFIRM
            } else {
                0
            };
            press(c, r, input, 0)?;
            if stage == 0 && i == 76 {
                inspect(c, "starwheel-align");
            }
        }
        if view(c)?.complete != stage + 1 {
            return Err("Star was not lit".into());
        }
        if stage == 1 {
            inspect(c, "starwheel-next");
        }
        workshop::wait(c, r, 25)?;
    }
    inspect(c, "starwheel-solve");
    workshop::wait(c, r, 144)?;
    press(c, r, BACK, 0)?;
    press(c, r, INTERACT, 0)?;
    if !c.play.guide_prompt().is_some_and(|g| g.denied)
        || !c.starwheel_ready()
        || c.play.hero().bag != before.bag
        || c.play.hero().xp != before.xp
        || at.distance(c.player.position) > 0.05
    {
        return Err("Training changed the exhibit".into());
    }
    inspect(c, "starwheel-end");
    Ok(tape)
}

#[test]
#[ignore = "requires local guide and Wayfarer timing profile"]
fn mounted_starwheel_tour_restores() -> Result<(), String> {
    verify_stops(
        "wayfarer-1708",
        &[
            "starwheel",
            "starwheel-reset",
            "starwheel-align",
            "starwheel-next",
            "starwheel-solve",
            "starwheel-end",
        ],
        |c, show| starwheel_tour(c, show),
    )
}
