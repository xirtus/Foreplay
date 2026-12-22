// SPDX-License-Identifier: MPL-2.0
use super::*;

/// Sprint, knee slide to a crouch, turn and cancel a second slide on the
/// authored straightaway. Every movement and camera turn is a regular input.
pub fn sliding_tour(
    c: &mut Campaign,
    mut mark: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5434 || c.slide.signature == 0 {
        return Err("Start at LI_Locomotion with the local slide profile".into());
    }
    let mut t = Trail {
        game: c,
        tape: Vec::new(),
    };
    t.wait(60)?;
    let strip = t.block(690)?;
    let dir = strip.y_axis.truncate().normalize();
    let point = strip.transform_point3(Vec3::new(0., -40., 50.));
    let dest = point.with_y(t.game.floor.floor(point.x, point.z, point.y + 0.25));
    t.walk(dest)?;
    t.face(dir)?;
    mark(t.game, "approach");
    // Leave room for the chase camera to clear the sign before the sprint.
    t.walk(dest + dir * 3.6)?;
    t.face(dir)?;
    let key = |buttons| Command {
        movement: [0., 0., 1.],
        buttons,
        ..Default::default()
    };
    for _ in 0..93 {
        t.send(key(SPRINT))?
    }
    let before = t.game.play.slide_stamina();
    let start = t.game.player.position;
    mark(t.game, "sprint");
    t.send(key(CROUCH))?;
    if !t.game.sliding() || before - t.game.play.slide_stamina() < 4.5 {
        return Err(format!(
            "Slide entry failed at {start:?} speed {:?} stamina {before} -> {}",
            t.game.player.velocity,
            t.game.play.slide_stamina()
        ));
    }
    for _ in 1..22 {
        t.send(key(CROUCH))?
    }
    mark(t.game, "boost");
    for _ in 22..70 {
        t.send(key(CROUCH))?
    }
    if !t.game.sliding() || t.game.player.position.distance(start) < 3.0 {
        return Err("Short slide".into());
    }
    mark(t.game, "slide");
    for _ in 0..170 {
        if !t.game.sliding() {
            break;
        }
        t.send(key(CROUCH))?;
    }
    if t.game.sliding() {
        return Err("Flat-ground slowdown".into());
    }
    for _ in 0..64 {
        t.send(key(CROUCH))?
    }
    mark(t.game, "crouch");
    t.wait(54)?;
    t.face(-dir)?;
    for _ in 0..82 {
        t.send(key(SPRINT))?
    }
    for _ in 0..59 {
        t.send(key(CROUCH))?
    }
    if !t.game.sliding() {
        return Err("Return slide".into());
    }
    for _ in 0..32 {
        t.send(key(SPRINT))?
    }
    if t.game.sliding() || t.game.slide_pose().map(|p| p.0) != Some("sprint") {
        return Err("Sprint recovery".into());
    }
    mark(t.game, "recover");
    t.wait(86)?;
    if t.game.slide_pose().is_some() {
        return Err("Stale slide pose".into());
    }
    mark(t.game, "finish");
    Ok(t.tape)
}
