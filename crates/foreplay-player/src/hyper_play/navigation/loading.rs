// SPDX-License-Identifier: MPL-2.0
use super::*;

pub fn loading_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 9113 {
        return Err("Start at LI_LoadingScreens".into());
    }
    let (center, _) = c.play.portal.volume.ok_or("Missing portal")?;
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 90)?;
    if c.play.loading_request().is_some() {
        return Err("Already inside preview".into());
    }
    inspect(c, "approach");
    walk(c, r, center.with_y(c.player.position.y), None)?;
    for _ in 0..150 {
        if c.play.loading_request().is_some() {
            break;
        }
        tick(
            c,
            r,
            Command {
                movement: [0., 0., 0.5],
                ..Default::default()
            },
        )?;
    }
    if c.play.loading_request() != Some(14008) {
        return Err(format!(
            "Missed portal {center:?} from {:?}",
            c.player.position
        ));
    }
    inspect(c, "overview");
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper mount"]
fn loading_tour_restores() -> Result<(), String> {
    verify_stops("9113", &["approach", "overview"], |c, i| loading_tour(c, i))
}
