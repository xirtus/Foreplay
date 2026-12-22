// SPDX-License-Identifier: MPL-2.0
use super::*;

/// Walk to the open sprint lane, demonstrate first-person gating and roll
/// once along the lane and once at right angles to the camera.
pub fn roll_tour(
    c: &mut Campaign,
    mut mark: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5434 || c.roll.signature == 0 {
        return Err("Start at LI_Locomotion with the native roll".into());
    }
    let mut t = Trail {
        game: c,
        tape: Vec::new(),
    };
    t.wait(60)?;
    let strip = t.block(690)?;
    let dir = strip.y_axis.truncate().normalize();
    let p = strip.transform_point3(Vec3::new(0., -15., 50.));
    t.walk(p.with_y(t.game.floor.floor(p.x, p.z, p.y + 0.25)))?;
    t.face(dir)?;
    let buttons = |buttons| Command {
        buttons,
        ..Default::default()
    };
    let forward = Command {
        movement: [0., 0., 1.],
        buttons: VAULT,
        ..Default::default()
    };
    mark(t.game, "lane");
    t.send(buttons(CAMERA))?;
    t.wait(32)?;
    t.send(forward)?;
    if !t.game.player.first_person || t.game.rolling() {
        return Err("Camera exclusion".into());
    }
    t.wait(33)?;
    mark(t.game, "first");
    t.send(buttons(CAMERA))?;
    t.wait(48)?;
    let start = t.game.player.position;
    t.send(forward)?;
    if !t.game.rolling() || t.game.roll_pose().is_some() {
        return Err("Missing preparation".into());
    }
    t.wait(28)?;
    mark(t.game, "launch");
    t.wait(36)?;
    if !t
        .game
        .roll_pose()
        .is_some_and(|p| (0.47..=0.56).contains(&p))
    {
        return Err("Roll clock".into());
    }
    mark(t.game, "roll");
    t.wait(75)?;
    let travel = t.game.player.position - start;
    if !(3.05..=3.3).contains(&travel.dot(dir)) || t.game.rolling() {
        return Err(format!("Roll travel {travel:?}, expected along {dir:?}"));
    }
    mark(t.game, "land");
    let start = t.game.player.position;
    let right = dir.cross(Vec3::Y);
    t.send(Command {
        movement: [1., 0., 0.],
        ..forward
    })?;
    t.wait(63)?;
    if !t.game.rolling() {
        return Err("Missing lateral roll".into());
    }
    mark(t.game, "side");
    t.wait(106)?;
    let travel = t.game.player.position - start;
    if !(3.05..=3.3).contains(&travel.dot(right)) || t.game.rolling() {
        return Err(format!(
            "Lateral travel {travel:?}, expected along {right:?}"
        ));
    }
    mark(t.game, "done");
    Ok(t.tape)
}
