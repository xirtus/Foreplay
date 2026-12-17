// SPDX-License-Identifier: MPL-2.0
//! Player-only inputs for LI_Memory, LI_ActorHealth, LI_AvatarContext,
//! and LI_Ragdoll. Each stop has a behavioral check before capture.
use super::*;
use foreplay_physics::expedition::Mode;

fn start(c: &Campaign, id: u32) -> Result<(), String> {
    if c.tick == 0 && c.arrival().level == id {
        Ok(())
    } else {
        Err(format!("Open arrival {id} at tick 0"))
    }
}
fn aim(c: &mut Campaign, emit: &mut dyn FnMut(Command), at: Vec3) -> Result<(), String> {
    for _ in 0..92 {
        let d = at - c.player.position;
        let yaw = d.x.atan2(-d.z) - c.player.yaw;
        tick(
            c,
            emit,
            Command {
                look: [yaw.sin().atan2(yaw.cos()).clamp(-0.04, 0.04), 0.],
                ..Default::default()
            },
        )?;
    }
    Ok(())
}

fn steer(
    c: &mut Campaign,
    emit: &mut dyn FnMut(Command),
    goal: Vec3,
    speed: f32,
) -> Result<(), String> {
    let d = (goal - c.player.position).with_y(0.).normalize_or_zero() * speed;
    let f = c.player.forward().with_y(0.).normalize_or_zero();
    tick(
        c,
        emit,
        Command {
            movement: [d.dot(f.cross(Vec3::Y)), 0., d.dot(f)],
            ..Default::default()
        },
    )
}

pub fn memory_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    start(c, 5549)?;
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let [add, forget, query, spring] = c.play.memory_pads().ok_or("No memory fixture")?;
    if c.play.has_seen_player() {
        return Err("Memory already attributed".into());
    }
    for (goal, face, expected, stage) in [
        (query, add, false, "unseen"),
        (add, query, true, "remember"),
        (query, spring, true, "recall"),
    ] {
        precise_approach(c, emit, goal, face)?;
        if c.play.has_seen_player() != expected {
            return Err(format!("Bad memory flag on {stage}"));
        }
        inspect(c, stage);
    }
    for _ in 0..420 {
        steer(c, emit, spring, 0.66)?;
        if c.player.velocity.y > 9.5 {
            break;
        }
    }
    if (c.player.velocity.y - 10.).abs() > 0.001 {
        return Err(format!(
            "No conditional lift at {:?} toward {spring:?}",
            c.player.position
        ));
    }
    inspect(c, "rise");
    let base = c.player.position.y;
    for _ in 0..36 {
        steer(c, emit, forget, 0.85)?;
    }
    if c.player.position.y < base + 1. || c.player.mode == Mode::Grounded {
        return Err("No vertical travel".into());
    }
    inspect(c, "above");
    for _ in 0..360 {
        if c.player.mode == Mode::Grounded {
            break;
        }
        steer(c, emit, forget, 0.85)?;
    }
    if c.player.mode != Mode::Grounded {
        return Err("Missed landing".into());
    }
    inspect(c, "return");
    precise_approach(c, emit, forget, query)?;
    if c.play.has_seen_player() {
        return Err("Failed to clear memory".into());
    }
    inspect(c, "forget");
    precise_approach(c, emit, query, spring)?;
    precise_approach(c, emit, spring, query)?;
    if c.play.has_seen_player() || c.player.mode != Mode::Grounded {
        return Err("Stale launch".into());
    }
    inspect(c, "still");
    Ok(tape)
}

pub fn counters_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    start(c, 100)?;
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let origin = c.player.position;
    for (id, hp, stage) in [
        (5, (400, 1000), "west"),
        (4, (50, 500), "north"),
        (3, (25, 100), "east"),
        (6, (75, 100), "south"),
        (3, (0, 100), "empty"),
    ] {
        let pad = c.play.avatar.pads.get(&id).ok_or("Missing meter")?;
        let (node, goal) = (pad.node, pad.center.with_y(origin.y));
        let toward = (goal - c.player.position).normalize_or_zero();
        walk(c, emit, goal + toward * 1.95, None)?;
        workshop::wait(c, emit, 42)?;
        if c.play.actor_health(node) != Some(hp) {
            return Err(format!(
                "Meter {id} gave {:?}, expected {hp:?}",
                c.play.actor_health(node)
            ));
        }
        let back = (origin - goal).with_y(0.).normalize_or_zero();
        let vantage = goal + back * 4.;
        walk(c, emit, vantage + back * 1.85, None)?;
        aim(c, emit, goal)?;
        if c.play.actor_health(node) != Some(hp) {
            return Err("Meter repeated on exit".into());
        }
        inspect(c, stage);
    }
    Ok(tape)
}

pub fn readout_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    start(c, 141)?;
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let home = c.player.position;
    let pad = c
        .play
        .avatar
        .pads
        .get(&7)
        .ok_or("Missing readout")?
        .center
        .with_y(home.y);
    let direction = (pad - home).normalize_or_zero();
    aim(c, emit, pad)?;
    inspect(c, "before");
    walk(c, emit, pad + direction * 1.95, None)?;
    if !c.play.tracking_avatar() {
        return Err(format!(
            "Failed to activate at {:?} / {pad:?}",
            c.player.position
        ));
    }
    inspect(c, "active");
    walk(c, emit, home - direction * 2., None)?;
    aim(c, emit, pad)?;
    if !c.play.tracking_avatar() {
        return Err("Lost readout early".into());
    }
    inspect(c, "nearby");
    walk(c, emit, pad - direction * 19.2, None)?;
    aim(c, emit, pad)?;
    if c.play.tracking_avatar() {
        return Err("Readout remained active outside range".into());
    }
    inspect(c, "outside");
    walk(c, emit, home + direction * 1.55, None)?;
    aim(c, emit, pad)?;
    if c.play.tracking_avatar() {
        return Err("Readout reactivated before contact".into());
    }
    inspect(c, "cleared");
    Ok(tape)
}

pub fn doe_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    start(c, 5722)?;
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let actor = c.play.exhibit_doe().ok_or("Exhibit animal missing")?;
    walk(c, emit, actor, None)?;
    aim(c, emit, actor)?;
    if !c.play.ragdoll_focus() || c.play.ragdoll_age().is_some() {
        return Err("Animal out of reach".into());
    }
    inspect(c, "standing");
    press(c, emit, INTERACT, 0)?;
    if c.play.ragdoll_age() != Some(0) {
        return Err("Physics toggle missed".into());
    }
    workshop::wait(c, emit, 29)?;
    inspect(c, "blend");
    workshop::wait(c, emit, 360)?;
    if c.play.ragdoll_age() != Some(360) {
        return Err("Unbounded age".into());
    }
    inspect(c, "rest");
    press(c, emit, INTERACT, 0)?;
    workshop::wait(c, emit, 96)?;
    if c.play.ragdoll_age().is_some() {
        return Err("Pose did not reset".into());
    }
    inspect(c, "reset");
    Ok(tape)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_memory_stations() -> Result<(), String> {
        verify_stops(
            "5549",
            &[
                "unseen", "remember", "recall", "rise", "above", "return", "forget", "still",
            ],
            |c, i| memory_tour(c, i),
        )
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_meter_stations() -> Result<(), String> {
        verify_stops(
            "100",
            &["west", "north", "east", "south", "empty"],
            |c, i| counters_tour(c, i),
        )
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_avatar_stations() -> Result<(), String> {
        verify_stops(
            "141",
            &["before", "active", "nearby", "outside", "cleared"],
            |c, i| readout_tour(c, i),
        )
    }
    #[test]
    #[ignore = "requires mounted Hyper"]
    fn mounted_doe_stations() -> Result<(), String> {
        verify_stops("5722", &["standing", "blend", "rest", "reset"], |c, i| {
            doe_tour(c, i)
        })
    }
}
