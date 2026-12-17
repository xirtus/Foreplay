// SPDX-License-Identifier: MPL-2.0
//! LI_Precache. The four BP_InformationPoint records explain startup. The
//! display reads the live renderer separately. The signs never compile work.
use super::*;
use crate::hyper::session::CONFIRM;
use foreplay_ir::IrValue;

pub fn precache_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5642 {
        return Err("Start at LI_Precache".into());
    }
    let mut tape = Vec::new();
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 60)?;
    for (id, label) in [
        (26, "primer"),
        (27, "prepare"),
        (25, "present"),
        (24, "continue"),
    ] {
        let (owner, position) = c
            .world
            .scene
            .nodes
            .iter()
            .find_map(|(node, n)| {
                let p = &n.properties;
                let IrValue::Vec3(pos) = p.get("position")? else {
                    return None;
                };
                (n.class_name == "BP_InformationPoint_C"
                    && p.get("package_id") == Some(&IrValue::I64(5642))
                    && p.get("export_id") == Some(&IrValue::I64(id)))
                .then_some((*node, Vec3::from_array(*pos)))
            })
            .ok_or("Missing preparation station")?;
        walk(c, r, position, Some(owner))?;
        press(c, r, INTERACT, 0)?;
        if c.play.narrative_actor() != Some(owner) {
            return Err(format!("Missing {label} station"));
        }
        let page = c
            .play
            .narrative_line()
            .ok_or("Station has no introduction")?
            .0
            .to_owned();
        inspect(c, label);
        workshop::wait(c, r, 320)?;
        press(c, r, CONFIRM, 0)?;
        if c.play.narrative_actor() != Some(owner)
            || c.play.narrative_line().is_none_or(|p| p.0 == page)
        {
            return Err(format!("Missing second page at {label}"));
        }
        workshop::wait(c, r, 420)?;
        press(c, r, CONFIRM, 0)?;
        if c.play.narrative_actor().is_some() {
            return Err("Preparation board remained active".into());
        }
    }
    inspect(c, "prepared");
    workshop::wait(c, r, 120)?;
    Ok(tape)
}
#[test]
#[ignore = "requires local Hyper mount"]
fn precache_tour_restores_boards() -> Result<(), String> {
    verify_stops(
        "5642",
        &["primer", "prepare", "present", "continue", "prepared"],
        |c, i| precache_tour(c, i),
    )
}
