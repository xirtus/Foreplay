// SPDX-License-Identifier: MPL-2.0
//! Authored world event, information and ambient dialogue walks.
use super::*;
use super::{social::subject, workshop::wait};
use crate::hyper::session::CONFIRM;

pub fn relay_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1650 {
        return Err("Start at LI_Event_Manager".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    let listener = |g: &Campaign, export| {
        let node = subject(g, 1650, export)?.0;
        g.play
            .fixtures()
            .find(|v| v.node == node)
            .ok_or_else(|| format!("Missing event listener {export}"))
    };
    let face = listener(c, 29)?.pos;
    let bulbs = |g: &Campaign| -> Result<_, String> {
        Ok([
            listener(g, 38)?.color,
            listener(g, 39)?.color,
            listener(g, 40)?.color,
        ])
    };
    let mut colors = vec![];
    wait(c, r, 60)?;
    for (i, label) in [(45, "evening"), (46, "daylight"), (45, "repeat")] {
        let goal = listener(c, i)?.pos.with_y(c.player.position.y);
        precise_approach(c, r, goal, face)?;
        let wide = i == 46;
        if !listener(c, i)?.active
            || c.play.environment_request() != Some(if wide { -115. } else { -1. })
        {
            return Err(format!(
                "Missing {label} time event {:?}",
                c.play.environment_request()
            ));
        }
        for id in [28, 29, 30] {
            let f = listener(c, id)?;
            let open = id != 29 || wide;
            if f.active != open || f.phase != if open { 1. } else { 0. } {
                return Err(format!("Door {id} did not settle: {f:?}"));
            }
        }
        colors.push(bulbs(c)?);
        inspect(c, label);
        wait(c, r, 165)?;
    }
    if colors[0] != colors[2] || colors[0].iter().zip(colors[1]).any(|(a, b)| *a == b) {
        return Err("Relay colors did not cycle".into());
    }
    Ok(tape)
}

pub fn bubbles_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 7156 {
        return Err("Start at LI_InformationBubbles".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    wait(c, r, 60)?;
    if c.play.information_beacons(c.player.position).count() != 1 {
        return Err("Expected one near board".into());
    }
    inspect(c, "nearby");
    let mut seen = std::collections::BTreeSet::new();
    for (i, steps) in [
        (23, ["bubble", "overview", "details"]),
        (22, ["media", "caption", "example"]),
    ] {
        let (node, p) = subject(c, 7156, i)?;
        walk(c, r, p, None)?;
        if !c
            .play
            .information_beacons(c.player.position)
            .any(|v| v.in_range && !v.title.is_empty())
        {
            return Err("Missing nearby information board".into());
        }
        press(c, r, INTERACT, 0)?;
        for stage in steps {
            if c.play.narrative_actor() != Some(node)
                || c.play.narrative_panel().is_none_or(|p| p.body.is_empty())
                || c.play
                    .information_beacons(c.player.position)
                    .next()
                    .is_some()
            {
                return Err(format!(
                    "Board did not open at {stage} {:?}",
                    c.player.position
                ));
            }
            if !seen.insert(
                c.play
                    .narrative_line()
                    .ok_or("Missing information page")?
                    .0
                    .to_owned(),
            ) {
                return Err("Duplicate information page".into());
            }
            inspect(c, stage);
            wait(c, r, 315)?;
            press(c, r, CONFIRM, 0)?;
        }
        if !c.play.walking() {
            return Err("Information board remained open".into());
        }
    }
    Ok(tape)
}

pub fn world_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1061 {
        return Err("Start at LI_WorldDialogue".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    wait(c, r, 60)?;
    let (speaker, p) = subject(c, 1061, 148)?;
    precise_approach(
        c,
        r,
        p.with_y(c.player.position.y),
        p + (p - c.player.position),
    )?;
    if c.play.narrative_actor() != Some(speaker) {
        return Err(format!("Greeting missing {:?}", c.player.position));
    }
    inspect(c, "greeting");
    wait(c, r, 620)?;
    press(c, r, CONFIRM, 0)?;
    let (node, trigger) = subject(c, 1061, 125)?;
    let point = trigger.with_y(c.player.position.y);
    let leave = point + (p - point).with_y(0.).normalize_or_zero() * 4.;
    let mut previous = None;
    for label in ["discover", "rediscover"] {
        precise_approach(c, r, point, leave)?;
        if c.play.narrative_actor() != Some(node) {
            return Err(format!(
                "Missing world overlap at {label} {:?}",
                c.player.position
            ));
        }
        let (_, line, visit) = c.play.narrative_line().ok_or("Missing world line")?;
        if previous == Some(line) {
            return Err("Discovery line did not change".into());
        }
        previous = Some(line);
        inspect(c, label);
        wait(c, r, 620)?;
        if c.play.narrative_line().is_none_or(|l| l.2 != visit) {
            return Err("Continuous overlap repeated".into());
        }
        press(c, r, CONFIRM, 0)?;
        wait(c, r, 60)?;
        if !c.play.walking() {
            return Err("Repeated in place".into());
        }
        if label == "discover" {
            precise_approach(c, r, leave, point)?;
            inspect(c, "outside");
        }
    }
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn relay_tour_restores() -> Result<(), String> {
    verify_stops("1650", &["evening", "daylight", "repeat"], |c, i| {
        relay_tour(c, i)
    })
}
#[test]
#[ignore = "requires mounted Hyper"]
fn bubbles_tour_restores() -> Result<(), String> {
    verify_stops(
        "7156",
        &[
            "nearby", "bubble", "overview", "details", "media", "caption", "example",
        ],
        |c, i| bubbles_tour(c, i),
    )
}
#[test]
#[ignore = "requires mounted Hyper"]
fn world_tour_restores() -> Result<(), String> {
    verify_stops(
        "1061",
        &["greeting", "discover", "outside", "rediscover"],
        |c, i| world_tour(c, i),
    )
}
