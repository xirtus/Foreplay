// SPDX-License-Identifier: MPL-2.0
//! Mirrors LI_Guide's nine pads and the shared welcome trigger. Drive the
//! same controller as live play. A chest preview is outside the campaign.
use super::*;
use crate::hyper::session::CONFIRM;
use foreplay_ir::IrValue;

fn site(c: &Campaign, id: i64) -> Result<Vec3, String> {
    c.world
        .scene
        .nodes
        .values()
        .find_map(|n| {
            let p = &n.properties;
            if p.get("package_id") != Some(&IrValue::I64(1708))
                || p.get("export_id") != Some(&IrValue::I64(id))
            {
                return None;
            }
            let IrValue::Vec3(pos) = p.get("position")? else {
                return None;
            };
            Some(Vec3::from_array(*pos))
        })
        .ok_or_else(|| format!("Missing guide site {id}"))
}

pub(super) fn approach(
    c: &mut Campaign,
    r: &mut dyn FnMut(Command),
    id: i64,
) -> Result<(), String> {
    let target = site(c, id)?.with_y(c.player.position.y);
    walk(c, r, target, None).map_err(|e| format!("Guide {id}: {e}"))?;
    for _ in 0..210 {
        let delta = (target - c.player.position).with_y(0.);
        if delta.length() < if id == 91 || id == 90 { 1.20 } else { 0.85 } || !c.play.walking() {
            break;
        }
        let f = c.player.forward().with_y(0.).normalize_or_zero();
        let wish = delta.normalize_or_zero() * 0.42;
        tick(
            c,
            r,
            Command {
                movement: [wish.dot(f.cross(Vec3::Y)), 0., wish.dot(f)],
                ..Default::default()
            },
        )?;
    }
    workshop::wait(c, r, 20)
}
pub fn guide_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1708 {
        return Err("Start at LI_Guide".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    inspect(c, "trailhead");
    for (id, name) in [
        (77, "movement"),
        (78, "quiet"),
        (71, "greeting"),
        (75, "marathon"),
        (76, "health"),
        (79, "points"),
        (97, "shared"),
        (72, "mushroom"),
        (92, "harvest"),
        (74, "safe-keeping"),
        (90, "locker"),
        (73, "locked-note"),
        (91, "sealed"),
    ] {
        approach(c, r, id)?;
        let at = c.player.position;
        match id {
            71 | 74 => {
                let panel = c
                    .play
                    .narrative_panel()
                    .ok_or_else(|| format!("Missing confirmation {id} at {at:?}"))?;
                let (title, _) = c.play.story.guide_text_for_site(id)?;
                if title != panel.title {
                    return Err(format!("Wrong confirmation at {id}"));
                }
                inspect(c, name);
                workshop::wait(c, r, 330)?;
                press(c, r, CONFIRM, 0)?;
            }
            97 => {
                if !c.play.walking() {
                    return Err("Welcome repeated".into());
                }
                inspect(c, name);
            }
            92 => {
                let count = c.play.hero().bag.slots.len();
                press(c, r, INTERACT, 0)?;
                if c.play.hero().bag.slots.len() != count + 1 {
                    return Err(format!("Missing mushroom at {at:?} / {}", c.play.action()));
                }
                inspect(c, name);
            }
            90 => {
                press(c, r, INTERACT, 0)?;
                if !matches!(c.play.menu, Menu::Storage(..)) {
                    return Err(format!("Missing storage at {at:?} / {}", c.play.action()));
                }
                inspect(c, name);
                workshop::wait(c, r, 172)?;
                press(c, r, BACK, 0)?;
            }
            91 => {
                let held = c.play.hero().bag.clone();
                if !c.play.near_treasure() {
                    return Err(format!(
                        "Chest out of reach at {at:?}, target {:?}",
                        site(c, id)?
                    ));
                }
                press(c, r, INTERACT, 0)?;
                let prompt = c.play.guide_prompt().ok_or("Missing chest response")?;
                if !prompt.denied
                    || prompt.duration != 3.
                    || !c.play.walking()
                    || c.play.hero().bag != held
                {
                    return Err("Sealed chest modified items".into());
                }
                inspect(c, name);
            }
            _ => {
                let (title, _) = c.play.story.guide_text_for_site(id)?;
                let note = c.play.guide_prompt();
                if note.as_ref().is_none_or(|n| n.title != title) {
                    return Err(format!(
                        "Expected guide {id} at {at:?}, target {:?} received {:?}",
                        site(c, id)?,
                        note.map(|n| n.title)
                    ));
                }
                inspect(c, name);
            }
        }
        workshop::wait(
            c,
            r,
            if id == 91 {
                244
            } else if matches!(id, 71 | 74 | 90 | 97) {
                48
            } else {
                188
            },
        )?;
    }
    Ok(tape)
}

#[test]
#[ignore = "requires local Hyper mount"]
fn all_guide_controls_and_sealed_chest_resume() -> Result<(), String> {
    verify_stops(
        "1708",
        &[
            "movement",
            "greeting",
            "marathon",
            "shared",
            "harvest",
            "safe-keeping",
            "locker",
            "sealed",
        ],
        |c, show| guide_tour(c, show),
    )
}
