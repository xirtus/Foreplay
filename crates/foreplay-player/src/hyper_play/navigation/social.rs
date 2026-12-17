// SPDX-License-Identifier: MPL-2.0
//! Walks for the three BasicAI behaviors and the affiliation demonstration.
//! The controls go through the same steering and overlap handlers as live play.
use super::*;
use crate::hyper::session::SPRINT;
use foreplay_ir::{IrValue, NodeId};

pub(super) fn subject(c: &Campaign, level: i64, export: i64) -> Result<(NodeId, Vec3), String> {
    c.world
        .scene
        .nodes
        .iter()
        .find_map(|(&id, n)| {
            let p = &n.properties;
            let IrValue::Vec3(pos) = p.get("position")? else {
                return None;
            };
            (p.get("package_id") == Some(&IrValue::I64(level))
                && p.get("export_id") == Some(&IrValue::I64(export)))
            .then_some((id, Vec3::from_array(*pos)))
        })
        .ok_or_else(|| format!("Missing resident exhibit {level}/{export}"))
}
pub fn affiliation_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 8931 {
        return Err("Start at LI_TeamAffiliation".into());
    }
    let mut tape = Vec::new();
    let out = &mut |cmd| tape.push(cmd);
    let neutral = subject(c, 8931, 44)?.0;
    let chaos = subject(c, 8931, 45)?.0;
    let order = subject(c, 8931, 46)?.0;
    workshop::wait(c, out, 60)?;
    for (id, label, flags) in [
        (53, "join-order", 1),
        (45, "different", 1),
        (57, "order-query", 1),
        (58, "chaos-query", 1),
        (44, "neutral", 1),
        (54, "join-chaos", 3),
        (46, "both", 3),
        (56, "leave-chaos", 1),
        (55, "leave-order", 0),
        (45, "unaffiliated", 0),
    ] {
        let (node, p) = subject(c, 8931, id)?;
        if id < 50 {
            walk(c, out, p, None)?;
            if c.play.social.focus != Some(node) {
                return Err(format!("Incorrect affiliation contact at {label}"));
            }
            let label = match id {
                44 => "Unaffiliated",
                45 => "Chaos",
                _ => "Order",
            };
            if !c.play.action().ends_with(label) {
                return Err("Affiliation prompt missing".into());
            }
            press(c, out, INTERACT, 0)?;
        } else {
            let face = subject(c, 8931, if id % 2 == 0 { 45 } else { 46 })?.1;
            precise_approach(c, out, p.with_y(c.player.position.y), face)?;
        }
        let check = [order, chaos, neutral].map(|n| c.play.resident_affinity(n));
        let expected = [Some(flags & 1 != 0), Some(flags & 2 != 0), Some(false)];
        let feedback = match id {
            53 => "Joined Order",
            54 => "Joined Chaos",
            55 => "Left Order",
            56 => "Left Chaos",
            57 => "Order · Affiliated",
            58 => "Chaos · No affiliation",
            44 => "Unaffiliated · No shared affiliation",
            45 => "Chaos · No shared affiliation",
            46 => "Order · Shared affiliation",
            _ => return Err("Unknown affiliation station".into()),
        };
        if c.play.feedback != feedback || c.play.age == 0 {
            return Err(format!("No visible response for {label}"));
        }
        if check != expected {
            return Err(format!("Membership mismatch at {label}"));
        }
        inspect(c, label);
        workshop::wait(c, out, 65)?;
    }
    Ok(tape)
}
pub fn residents_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 91 {
        return Err("Start at LI_BasicAI".into());
    }
    let mut tape = Vec::new();
    let out = &mut |cmd| tape.push(cmd);
    let (a, b, d) = (
        subject(c, 91, 81)?.0,
        subject(c, 91, 82)?.0,
        subject(c, 91, 83)?.0,
    );
    let home = c.resident(a).ok_or("No observing resident")?.position;
    let origin = c.player.position;
    let state = |g: &Campaign, id| g.resident(id).ok_or("Missing BasicAI resident");
    let gaze = |c: &mut Campaign,
                out: &mut dyn FnMut(Command),
                node,
                ticks,
                label: &str,
                ins: &mut dyn FnMut(&Campaign, &str)|
     -> Result<(), String> {
        super::escort::watch(c, out, node, ticks)?;
        let mut separation = f32::INFINITY;
        for (x, y) in [(a, b), (b, d), (a, d)] {
            let one = state(c, x)?;
            let two = state(c, y)?;
            separation = separation.min(one.position.distance(two.position));
        }
        if separation < 0.84 || state(c, d)?.target_player() || state(c, d)?.retreating() {
            return Err(format!("Resident separation or muted sense at {label}"));
        }
        ins(c, label);
        Ok(())
    };
    gaze(c, out, b, 100, "observe", &mut inspect)?;
    if state(c, b)?.target_player() || state(c, b)?.travel < 0.25 {
        return Err("Expected quiet roaming on arrival".into());
    }
    for _ in 0..99 {
        tick(
            c,
            out,
            Command {
                movement: [0., 0., 1.],
                buttons: SPRINT,
                ..Default::default()
            },
        )?
    }
    gaze(c, out, b, 60, "noticed", &mut inspect)?;
    let alarm = state(c, b)?;
    if !alarm.target_player() || !alarm.retreating() {
        return Err("Approach did not trigger the alert resident".into());
    }
    gaze(c, out, b, 130, "retreat", &mut inspect)?;
    let away = state(c, b)?;
    if away.position.distance(c.player.position) < alarm.position.distance(c.player.position) + 1. {
        return Err("Resident did not gain separation".into());
    }
    let remote = c.resident(d).ok_or("No quiet resident")?.position;
    walk(c, out, remote, None)?;
    gaze(c, out, d, 76, "wander", &mut inspect)?;
    if state(c, d)?.travel < 5. {
        return Err("Quiet resident did not wander".into());
    }
    let toward = (home - c.player.position).with_y(0.).normalize_or_zero();
    walk(c, out, home - toward * 9., None)?;
    for _ in 0..66 {
        tick(
            c,
            out,
            Command {
                movement: [0., 0., 1.],
                buttons: SPRINT,
                ..Default::default()
            },
        )?
    }
    gaze(c, out, a, 65, "notice", &mut inspect)?;
    let initial = state(c, a)?;
    if !initial.target_player() {
        return Err("No acknowledgement from resident".into());
    }
    for _ in 0..99 {
        tick(
            c,
            out,
            Command {
                movement: [0., 0., -1.],
                buttons: SPRINT,
                ..Default::default()
            },
        )?
    }
    gaze(c, out, a, 112, "follow", &mut inspect)?;
    let follow = state(c, a)?;
    if !follow.approaching()
        || follow.position.distance(initial.position) < 2.
        || follow.position.distance(c.player.position)
            >= initial.position.distance(c.player.position) - 1.
    {
        return Err("Resident did not follow the player".into());
    }
    #[cfg(test)]
    eprintln!(
        "retreat displacement {:.2}m; tracked displacement {:.2}m",
        away.position.distance(alarm.position),
        follow.position.distance(initial.position)
    );
    walk(c, out, origin, None)?;
    gaze(c, out, a, 80, "rest", &mut inspect)?;
    let rested = state(c, a)?;
    if rested.target_player() || rested.position.distance(home) > 1. {
        return Err("Resident did not return".into());
    }
    Ok(tape)
}
/// Steering is a visual state outside the general gameplay digest.
/// Check its precise serialized values separately after each restore.
#[cfg(test)]
pub(super) fn verify_social(arrival: &str, a: &Campaign, b: &Campaign) -> Result<(), String> {
    match arrival {
        "91" => {
            for i in 81..=83 {
                let id = subject(a, 91, i)?.0;
                let ai = |game: &Campaign| {
                    serde_json::to_vec(&game.resident(id).expect("steering")).unwrap()
                };
                assert_eq!(ai(a), ai(b));
            }
        }
        "8931" => {
            assert_eq!(a.play.action(), b.play.action());
            assert_eq!(a.play.status(), b.play.status());
            assert_eq!(a.play.social.focus, b.play.social.focus);
            assert_eq!(a.play.feedback, b.play.feedback);
            for i in 44..=46 {
                let id = subject(a, 8931, i)?.0;
                assert_eq!(a.play.resident_affinity(id), b.play.resident_affinity(id));
            }
        }
        _ => {}
    }
    Ok(())
}
#[test]
#[ignore = "requires Hyper"]
fn route_affiliation_restores() -> Result<(), String> {
    verify_stops(
        "8931",
        &[
            "join-order",
            "different",
            "order-query",
            "chaos-query",
            "neutral",
            "join-chaos",
            "both",
            "leave-chaos",
            "leave-order",
            "unaffiliated",
        ],
        |c, i| {
            let tape = affiliation_tour(c, i)?;
            let full = c.verify_replay(&c.export_replay()?)?;
            verify_social("8931", c, &full)?;
            assert_eq!(full.digest(), c.digest());
            Ok(tape)
        },
    )
}
#[test]
#[ignore = "requires Hyper"]
fn route_residents_restores() -> Result<(), String> {
    verify_stops(
        "91",
        &[
            "observe", "noticed", "retreat", "wander", "notice", "follow", "rest",
        ],
        |c, i| {
            let tape = residents_tour(c, i)?;
            let full = c.verify_replay(&c.export_replay()?)?;
            verify_social("91", c, &full)?;
            assert_eq!(full.digest(), c.digest());
            Ok(tape)
        },
    )
}
