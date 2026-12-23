// SPDX-License-Identifier: MPL-2.0
//! End-to-end reference route through the same fixed-tick entry point as play.

use super::{Game, Mode, gameflow::RouteStage, traversal};

pub(super) fn run(
    game: &mut Game,
    mut visit: impl FnMut(&str, &Game) -> Result<(), String>,
) -> Result<(), String> {
    let vertices = &game.geometry.vertices;
    if vertices.is_empty()
        || game.geometry.indices.len() % 3 != 0
        || vertices.iter().any(|v| {
            v.position
                .into_iter()
                .chain(v.normal)
                .chain(v.color)
                .any(|x| !x.is_finite())
        })
    {
        return Err("Boughward mesh contains invalid geometry".into());
    }
    let triangles = game.geometry.indices.len() / 3;
    let bytes = game.geometry.bytes();
    visit("01-house-hearth", game)?;
    game.input(winit::keyboard::KeyCode::Tab, true);
    if !game.flow.is_open() {
        return Err("The astrolabe did not open".into());
    }
    visit("02-wrist-astrolabe", game)?;
    game.input(winit::keyboard::KeyCode::Tab, true);
    game.third_person = game.traveler.is_some();
    let branch_mid_z = game.course.branch_start.lerp(game.course.branch_end, 0.5).z;
    let mut time = 0usize;
    let mut stages = [false; 4];
    let mut last_result = Ok(());
    let reference = traversal::route_replay_with(&game.course.clone(), |p, input| {
        game.step(input);
        time += 1;
        if game.player.feet != p.feet || game.player.progress != p.progress {
            last_result = Err(format!("Player replay diverged at tick {time}"));
        }
        if last_result.is_err() {
            return;
        }
        let shot = if !stages[0] && p.mode == Mode::Branch && p.feet.z > branch_mid_z {
            Some((0, "03-bough-crossing"))
        } else if !stages[1] && p.progress.windway_crossed {
            Some((1, "04-windway"))
        } else if !stages[2] && p.mode == Mode::Grind && p.progress.grind_distance > 4.0 {
            Some((2, "05-vine-grind"))
        } else if !stages[3] && p.progress.reached_house {
            Some((3, "06-lantern-house"))
        } else {
            None
        };
        if let Some((i, name)) = shot {
            stages[i] = true;
            last_result = visit(name, game);
            if i == 0 && game.third_person && last_result.is_ok() {
                game.third_person = false;
                last_result = visit("03a-boughward-first-person", game);
                if last_result.is_ok() {
                    // Look down the pilot bough at the original oracle's pitch.
                    // The original camera position belongs to its larger layout.
                    let playing_look = game.look;
                    game.look.y = (-0.40598116f32).asin();
                    game.clean_capture = true;
                    last_result = visit("03b-oracle-framing", game);
                    game.clean_capture = false;
                    game.look = playing_look;
                }
                game.third_person = true;
            }
        }
    })?;
    last_result?;
    if !stages.into_iter().all(|stage| stage)
        || game.flow.stage() != RouteStage::Complete
        || !game.flow.completed_once()
    {
        return Err(format!(
            "The lantern route did not complete in order: {:?}, {stages:?}",
            game.flow.stage()
        ));
    }
    println!(
        "Fantasia verified · {time} ticks · {:.1} m grind · one windway and one house arrival",
        reference.progress.grind_distance
    );
    println!(
        "Mesh · {triangles} triangles · {bytes} indexed bytes · {} solids · {} support platforms",
        game.course.solids.len(),
        game.course.platforms.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn furnished_boughward_route_completes_through_live_game_state() {
        let mut game = Game::new(super::super::Settings::load(None).unwrap(), false);
        run(&mut game, |_, _| Ok(())).unwrap();
    }
}
