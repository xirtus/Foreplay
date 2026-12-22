// SPDX-License-Identifier: MPL-2.0
//! Continuous light-paint gallery walk using only ordinary Wayfarer controls.
use super::*;

pub fn palette_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 179 || !c.play.wayfarer_enabled() {
        return Err("Start Wayfarer at gallery 179".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 54)?;
    for (index, id) in [8, 7].into_iter().enumerate() {
        let (p, n) = c.palette_anchor(id).ok_or("Missing gallery board")?;
        let mut goal = p + n * 3.1;
        goal.y = c.floor.floor(goal.x, goal.z, p.y);
        precise_approach(c, r, goal, p)
            .map_err(|e| format!("Board {id} at {p:?} facing {n:?}: {e}"))?;
        if index == 0 {
            inspect(c, "palette-row");
            workshop::wait(c, r, 120)?;
        }
        press(c, r, 0, 17)?;
        let v = c
            .palette_view()
            .filter(|v| v.id == id && v.locked && v.total == 8)
            .ok_or_else(|| {
                format!(
                    "Lost board {id} at {p:?}, feet {:?}, view {:?}",
                    c.player.position,
                    c.palette_view()
                )
            })?;
        if index == 0 {
            inspect(c, "palette-focus");
        }
        workshop::wait(c, r, 90)?;
        let mana = c.palette_view().ok_or("Lost board")?.mana;
        press(c, r, 0, 18)?;
        let after = c.palette_view().ok_or("Lost light")?;
        if !after.painted
            || after.score != index as u8 + 1
            || after.flash != 48
            || after.cooldown != 72
            || after.mana > mana - 3.8
            || v.score != index as u8
        {
            return Err("Light application failed".into());
        }
        inspect(c, ["palette-gold", "palette-blue"][index]);
        workshop::wait(c, r, 120)?;
        let mana = c.palette_view().ok_or("Lost painted board")?.mana;
        press(c, r, 0, 18)?;
        if c.palette_view()
            .is_none_or(|v| v.score != after.score || v.cooldown != 0 || v.mana + 0.01 < mana)
        {
            return Err("Repeated paint charged twice".into());
        }
        press(c, r, 0, 17)?;
    }
    workshop::wait(c, r, 48)?;
    inspect(c, "palette-finish");
    workshop::wait(c, r, 128)?;
    Ok(tape)
}

#[test]
#[ignore = "requires mounted project"]
fn palette_tour_restores_light() -> Result<(), String> {
    verify_stops(
        "wayfarer-179",
        &[
            "palette-row",
            "palette-focus",
            "palette-gold",
            "palette-blue",
            "palette-finish",
        ],
        |c, i| {
            let tape = palette_tour(c, i)?;
            let replay = c.verify_replay(&c.export_replay()?)?;
            assert_eq!(replay.digest(), c.digest());
            assert_eq!(replay.palette_view(), c.palette_view());
            println!("palette {} ticks hash {:016x}", c.tick, c.digest());
            Ok(tape)
        },
    )
}

#[test]
#[ignore = "requires mounted project"]
fn palette_all_eight_are_reachable() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let mut c = Campaign::open(&dir, &project, project.showcase, Some("179"))?;
    c.enable_wayfarer(&project)?;
    let mut r = |_| {};
    workshop::wait(&mut c, &mut r, 54)?;
    for id in (1..=8).rev() {
        let (p, n) = c.palette_anchor(id).ok_or("Missing board")?;
        let mut goal = p + n * 1.85;
        goal.y = c.floor.floor(goal.x, goal.z, p.y);
        precise_approach(&mut c, &mut r, goal, p).map_err(|e| format!("Board {id} {e}"))?;
        press(&mut c, &mut r, 0, 17)?;
        press(&mut c, &mut r, 0, 18)?;
        let v = c
            .palette_view()
            .ok_or_else(|| format!("Missing board {id}"))?;
        assert!(v.locked && v.painted);
        assert_eq!((v.id, v.score), (id, 9 - id));
        assert!(c.painted_boards().any(|(key, _)| key == id));
        press(&mut c, &mut r, 0, 17)?;
    }
    let replay = c.verify_replay(&c.export_replay()?)?;
    assert_eq!(replay.digest(), c.digest());
    println!("full palette {} ticks hash {:016x}", c.tick, c.digest());
    Ok(())
}
