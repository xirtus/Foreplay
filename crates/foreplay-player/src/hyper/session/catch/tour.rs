// SPDX-License-Identifier: MPL-2.0
use super::*;

/// Same takeoff twice. Releasing jump lands on the approach. Holding until
/// the descending arc contacts the lip enters a verified climb.
pub fn catch_tour(
    c: &mut Campaign,
    mut mark: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5434 || c.catch.is_none() {
        return Err("Start at LI_Locomotion with the jump catch profile".into());
    }
    let mut t = Trail {
        game: c,
        tape: Vec::new(),
    };
    t.wait(60)?;
    let block = t.block(245)?;
    let ledge = block.transform_point3(Vec3::new(50., 0., 0.));
    let dir = block.y_axis.truncate().normalize();
    t.walk(ledge - dir * 0.78)?;
    t.face(dir)?;
    let start = t.game.player.position;
    mark(t.game, "edge");
    let jump = Command {
        buttons: JUMP | LIFT,
        ..Default::default()
    };
    t.send(jump)?;
    t.wait(48)?;
    if t.game.player.mode != Mode::Airborne || t.game.player.velocity.y >= 0. {
        return Err("Jump did not descend".into());
    }
    mark(t.game, "released");
    t.wait(77)?;
    if t.game.player.mode != Mode::Grounded || t.game.player.position.distance(start) > 0.08 {
        return Err("Released jump caught a ledge".into());
    }
    mark(t.game, "miss");
    t.send(jump)?;
    let held = Command {
        buttons: LIFT,
        ..Default::default()
    };
    for _ in 0..29 {
        t.send(held)?
    }
    if t.game.player.velocity.y <= 0. || t.game.player.ascent().is_some() {
        return Err("Premature grab".into());
    }
    mark(t.game, "hold");
    let mut descending = false;
    for _ in 0..44 {
        let before = t.game.player.velocity.y;
        let wants = before < 0.;
        t.send(Command {
            movement: [0., 0., if wants { 1. } else { 0. }],
            ..held
        })?;
        if t.game.player.ascent().is_some() {
            descending = wants;
            break;
        }
    }
    let (rise, heading) = t
        .game
        .player
        .ascent()
        .ok_or_else(|| format!("No catch at {:?}, start {start:?}", t.game.player.position))?;
    if !descending || heading.dot(dir) < 0.98 || !(1.2..=1.8).contains(&rise) {
        return Err("Invalid catch direction or height".into());
    }
    t.wait(31)?;
    mark(t.game, "grip");
    for _ in 0..240 {
        if t.game.player.vault_progress().is_none_or(|p| p >= 0.7) {
            break;
        }
        t.wait(1)?;
    }
    mark(t.game, "pull");
    t.wait(116)?;
    if t.game.player.mode != Mode::Grounded
        || (t.game.player.position.y - start.y - 2.5).abs() > 0.1
    {
        return Err("Missed top landing".into());
    }
    mark(t.game, "top");
    Ok(t.tape)
}
