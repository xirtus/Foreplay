// SPDX-License-Identifier: MPL-2.0
//! Cross both LI_Sequences pads and follow the Core map's two camera overrides.
use super::*;
use crate::hyper::session::CONFIRM;

pub fn cinema_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 8882 {
        return Err("Start at LI_Sequences".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    inspect(c, "court");
    for (id, sequence, skip) in [(32, 9458, false), (31, 9459, true)] {
        let target = c.play.cinema.target(id).ok_or("No Core sequence pad")?;
        walk(c, r, target.with_y(c.player.position.y), None)?;
        for _ in 0..180 {
            if c.play.showing_sequence() {
                break;
            }
            let forward = c.player.forward().with_y(0.).normalize_or_zero();
            let wish = (target - c.player.position).with_y(0.).normalize_or_zero() * 0.48;
            tick(
                c,
                r,
                Command {
                    movement: [wish.dot(forward.cross(Vec3::Y)), 0., wish.dot(forward)],
                    ..Default::default()
                },
            )?;
        }
        let first = c
            .play
            .cinematic()
            .ok_or_else(|| format!("No shot {id} at {:?} / {target:?}", c.player.position))?;
        if first.sequence != sequence || first.skippable != skip || first.elapsed > 100 {
            return Err("Unexpected shot".into());
        }
        inspect(c, if skip { "reverse" } else { "overview" });
        workshop::wait(c, r, 290)?;
        let middle = c.play.cinematic().ok_or("Shot ended early")?;
        if first.eye.distance(middle.eye) < 30. {
            return Err("Static camera".into());
        }
        inspect(c, if skip { "skip-ready" } else { "orbit" });
        tick(
            c,
            r,
            Command {
                buttons: CONFIRM,
                ..Default::default()
            },
        )?;
        if c.play.showing_sequence() == skip {
            return Err("Invalid skip gate".into());
        }
        if !skip {
            inspect(c, "protected");
            workshop::wait(c, r, middle.duration - middle.elapsed - 1)?;
            if c.play.showing_sequence() {
                return Err("Shot did not finish".into());
            }
        }
        inspect(c, if skip { "skipped" } else { "landed" });
        workshop::wait(c, r, 152)?;
    }
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper mount"]
fn cinema_tour_resumes_active_shots() -> Result<(), String> {
    verify_stops(
        "8882",
        &["orbit", "protected", "landed", "skip-ready", "skipped"],
        |c, i| cinema_tour(c, i),
    )
}

#[test]
#[ignore = "requires local Hyper mount"]
fn cinema_input_gate_keeps_raw_tape_and_lens() -> Result<(), String> {
    use crate::hyper::{
        Project,
        session::{INVENTORY, JUMP},
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &p, p.showcase, Some("8882"));
    let mut pass = open()?;
    let mut start = 0;
    let tape = cinema_tour(&mut pass, |c, label| {
        if label == "overview" {
            start = c.tick
        }
    })?;
    assert!(start > 0);
    let mut idle = open()?;
    let mut blocked = open()?;
    for &cmd in &tape[..start as usize] {
        idle.step(cmd)?;
        blocked.step(cmd)?;
    }
    let mut attempted = Command {
        look: [1., -0.5],
        movement: [0., 0., 1.],
        buttons: INVENTORY | JUMP | CONFIRM,
        ..Default::default()
    };
    for _ in 0..72 {
        idle.step(Command::default())?;
        blocked.step(attempted)?;
        attempted.buttons = 0;
    }
    assert_eq!(idle.digest(), blocked.digest());
    let tape = blocked.export_replay()?;
    assert_ne!(idle.export_replay()?, tape);
    let restored = blocked.verify_replay(&tape)?;
    assert_eq!(restored.play.cinematic(), blocked.play.cinematic());
    assert_eq!(restored.digest(), blocked.digest());
    Ok(())
}
