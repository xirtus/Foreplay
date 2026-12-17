// SPDX-License-Identifier: MPL-2.0
//! Wayfarer walk with a mounted roaming resident. No character repositioning.
use super::*;

pub(super) fn watch(
    c: &mut Campaign,
    out: &mut dyn FnMut(Command),
    id: foreplay_ir::NodeId,
    ticks: usize,
) -> Result<(), String> {
    for _ in 0..ticks {
        let target = c.resident(id).ok_or("Missing leader")?.position;
        let v = target - c.player.position;
        let angle = v.x.atan2(-v.z) - c.player.yaw;
        tick(
            c,
            out,
            Command {
                look: [
                    angle.sin().atan2(angle.cos()).clamp(-0.044, 0.044),
                    (-0.13 - c.player.pitch).clamp(-0.025, 0.025),
                ],
                ..Default::default()
            },
        )?;
    }
    Ok(())
}

pub fn escort_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5534 || !c.play.wayfarer_enabled() {
        return Err("Start Wayfarer at LI_MapAndTravel".into());
    }
    let mut tape = Vec::new();
    let out = &mut |cmd| tape.push(cmd);
    workshop::wait(c, out, 40)?;
    let spawn = c.player.position;
    let nearest = c
        .world
        .scene
        .nodes
        .iter()
        .filter_map(|(&id, node)| {
            if node.class_name != "CH_AI_Light_Base_C" {
                return None;
            }
            Some(c.resident(id)?.position)
        })
        .min_by(|a, b| {
            a.distance_squared(spawn)
                .total_cmp(&b.distance_squared(spawn))
        })
        .ok_or("No map leaders")?;
    walk(c, out, nearest, None)?;
    let first = c.leader_hint().ok_or("Out of greeting range")?;
    watch(c, out, first.node, 60)?;
    inspect(c, "greet");
    watch(c, out, first.node, 60)?;
    press(c, out, 0, 20)?;
    let view = |g: &Campaign| {
        g.leader_hint()
            .filter(|v| v.node == first.node)
            .ok_or("Leader lost")
    };
    let start = view(c)?;
    if !start.following {
        return Err("No invite".into());
    }
    inspect(c, "invite");
    let dir = (spawn - start.position).with_y(0.).normalize_or_zero();
    let goal = |d| start.position.with_y(spawn.y) + dir * d;
    walk(c, out, goal(8.), None)?;
    watch(c, out, first.node, 115)?;
    let walked = view(c)?;
    if start.position.distance(walked.position) < 1. || walked.distance > 3. {
        return Err("No tracking".into());
    }
    inspect(c, "alongside");
    press(c, out, 0, 20)?;
    let stay = view(c)?;
    if !stay.waiting {
        return Err("No hold".into());
    }
    walk(c, out, goal(13.), None)?;
    watch(c, out, first.node, 99)?;
    let held = view(c)?;
    if held.position != stay.position || held.distance < 4. {
        return Err("Wait did not hold".into());
    }
    inspect(c, "wait");
    press(c, out, 0, 20)?;
    watch(c, out, first.node, 145)?;
    let again = view(c)?;
    if !again.following || again.distance > 3. || again.position.distance(held.position) < 1. {
        return Err("Leader did not resume".into());
    }
    inspect(c, "resume");
    walk(c, out, goal(20.), None)?;
    if c.leader_hint().is_some() {
        return Err("Leader not released".into());
    }
    watch(c, out, first.node, 90)?;
    inspect(c, "return");
    watch(c, out, first.node, 600)?;
    let home = c.resident(first.node).ok_or("Lost guide")?.position;
    if home.distance(start.position) > 2.6 {
        return Err(format!("Guide left home {home:?} / {:?}", start.position));
    }
    inspect(c, "home");
    Ok(tape)
}
#[test]
#[ignore = "requires Hyper + Wayfarer"]
fn escort_tour_resumes_guide() -> Result<(), String> {
    verify_stops(
        "wayfarer-5534",
        &[
            "greet",
            "invite",
            "alongside",
            "wait",
            "resume",
            "return",
            "home",
        ],
        |c, i| {
            let tape = escort_tour(c, i)?;
            let copy = c.verify_replay(&c.export_replay()?)?;
            assert_eq!(c.digest(), copy.digest());
            Ok(tape)
        },
    )
}
